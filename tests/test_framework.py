import copy
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from hns.data import aggregate, make_splits, read_index, validate_splits
from hns.evaluate import evaluate, metrics, prediction_band
from hns.model import Detector, losses
from hns.rollout import commands, convert
from hns.train import candidates, read_config, train, validate_config


torch.set_num_threads(1)


class MethodTests(unittest.TestCase):
    def test_loss_values_and_masked_gradients(self):
        scores = torch.tensor([[.1, .2, .8, 99.], [.2, .3, .1, 99.]], requires_grad=True)
        mask = torch.tensor([[True, True, True, False]] * 2)
        inter, intra = losses(scores, mask, torch.tensor([False, True]), 1, .7)
        self.assertAlmostEqual(inter.item(), .5, places=6)
        self.assertAlmostEqual(intra.item(), .05, places=6)
        (inter + intra).backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertTrue((scores.grad[:, -1] == 0).all())

    def test_topk_tie_gradient_selects_one_peak(self):
        scores = torch.full((2, 4), .5, requires_grad=True)
        mask = torch.ones_like(scores, dtype=torch.bool)
        inter, _ = losses(scores, mask, torch.tensor([False, True]))
        inter.backward()
        self.assertEqual((scores.grad[0] != 0).sum().item(), 1)
        self.assertEqual((scores.grad[1] != 0).sum().item(), 1)

    def test_padded_scores_and_common_horizon(self):
        scores = np.array([[.1, .8, .8, .8], [.1, .1, .1, .1]])
        band = np.array([.5, .5, .05, .05])
        result = metrics(scores, [0, 1], band)
        self.assertEqual(result["TNR"], 0.)
        self.assertEqual(result["TWA"], .375)

    def test_class_weights_are_explicit(self):
        scores = np.array([[.1], [.1], [.8], [.8]])
        result = metrics(scores, [1, 1, 1, 0], [.5])
        self.assertEqual(result["wACC"], .75)
        self.assertAlmostEqual(result["wACC_reverse"], 11 / 12)
        self.assertEqual(result["accuracy"], .75)

    def test_causal_history(self):
        model = Detector(4, 8, 3).eval()
        x = torch.randn(2, 12, 4)
        changed = x.clone()
        changed[:, 6:] += 20
        with torch.no_grad():
            original, altered = model(x), model(changed)
        torch.testing.assert_close(original[:, :7], altered[:, :7])
        self.assertFalse(torch.allclose(original[:, 7:], altered[:, 7:]))

    def test_full_history_causality(self):
        model = Detector(4, 8, "all").eval()
        x = torch.randn(2, 12, 4)
        changed = x.clone()
        changed[:, 6:] += 20
        with torch.no_grad():
            expected = model.fc(model.lstm(x)[0]).sigmoid().squeeze(-1)
            torch.testing.assert_close(model(x), expected)
            torch.testing.assert_close(model(x)[:, :6], model(changed)[:, :6])

    def test_window_boundaries(self):
        torch.testing.assert_close(aggregate(torch.arange(10.).reshape(-1, 1), 4), torch.tensor([[1.5], [5.5]]))
        torch.testing.assert_close(aggregate(torch.tensor([[1.], [3.]]), 4), torch.tensor([[2.]]))

    def test_metrics_class_weights_and_timing(self):
        scores = np.array([[.1, .1], [.1, .1], [.1, .8], [.8, .8]])
        result = metrics(scores, [1, 1, 1, 0], np.array([.5, .5]))
        self.assertAlmostEqual(result["bACC"], 5 / 6)
        self.assertAlmostEqual(result["wACC"], .75)
        self.assertAlmostEqual(result["TWA"], 5 / 6)
        self.assertIsNone(metrics(scores, [1, 1, 1, 1], [.5, .5])["bACC"])
        late = metrics(np.array([[.1, .8], [.1, .1]]), [0, 1], [.5, .5])
        self.assertAlmostEqual(late["TWA"], .75)

    def test_functional_band(self):
        scores = np.tile(np.arange(10.)[:, None] / 10, (1, 4))
        np.testing.assert_allclose(prediction_band(scores, .2), np.full(4, .78))
        for alpha in [.15, .2, .25]:
            band = prediction_band(np.full((8, 3), .4), alpha)
            self.assertTrue(np.isfinite(band).all())
        with self.assertRaises(ValueError):
            prediction_band(scores[:3], .2)

    def test_config_and_backend_contract(self):
        for policy in ["openvla", "pi0"]:
            cfg = read_config(Path(__file__).parents[1] / "configs" / f"{policy}.yaml")
            invalid = dict(cfg, window=0)
            with self.assertRaises(ValueError):
                validate_config(invalid)
        planned = commands("pi0", "/backend", "/raw", "/server/python", "/env/python")
        self.assertEqual(planned[0][planned[0].index("--policy.config") + 1], "pi0_libero")
        self.assertEqual(planned[1][planned[1].index("--args.replan_steps") + 1], "8")
        self.assertEqual(planned[1][planned[1].index("--args.host") + 1], "127.0.0.1")
        for policy in ["openvla", "pi0"]:
            planned = commands(policy, "/backend", "/raw", "/server/python", "/env/python",
                               checkpoint="/weights", smoke_test=True)
            run = planned[-1]
            trials = "--num_trials_per_task" if policy == "openvla" else "--args.num_trials_per_task"
            self.assertEqual(run[run.index(trials) + 1], "1")
            self.assertIn("/weights", planned[0])
        with tempfile.TemporaryDirectory() as folder:
            interpreter = Path(folder) / "python"
            interpreter.symlink_to("/usr/bin/python3")
            planned = commands("pi0", "/backend", "/raw", str(interpreter), str(interpreter))
            self.assertEqual(planned[0][0], str(interpreter))
            self.assertEqual(planned[1][0], str(interpreter))


class DataTests(unittest.TestCase):
    def test_openvla_layer_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "raw"
            source.mkdir()
            hidden = torch.tensor([0., 2., 10.])[None, :, None, None].expand(2, 3, 2, 4).clone()
            hidden[:, :, 1] += 2
            hidden[1] += 100
            record = dict(hidden_states=hidden, task_id=0, episode_idx=0, episode_success=True)
            path = source / "task0--ep0--succ1.pkl"
            with path.open("wb") as stream:
                pickle.dump(record, stream)
            for layer, expected in [("final", [11., 111.]), ("mean", [5., 105.])]:
                convert("openvla", source, root / layer, feature_layer=layer)
                with np.load(root / layer / "task0--ep0.npz") as saved:
                    np.testing.assert_allclose(saved["features"], np.repeat(np.array(expected)[:, None], 4, axis=1))
                self.assertEqual(read_index(root / layer)["episodes"][0]["feature_layer"], layer)
            record["hidden_states"] = hidden[:, -1]
            with path.open("wb") as stream:
                pickle.dump(record, stream)
            with self.assertRaisesRegex(ValueError, "Layer averaging requires"):
                convert("openvla", source, root / "invalid", feature_layer="mean")
            with self.assertRaises(ValueError):
                convert("pi0", source, root / "invalid-pi0", feature_layer="mean")

    def test_import_both_policies(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ov = root / "ov"
            ov.mkdir()
            hidden = torch.arange(48.).reshape(4, 3, 4).to(torch.bfloat16)
            with (ov / "task0--ep0--succ1.pkl").open("wb") as stream:
                pickle.dump({"hidden_states": hidden, "task_id": 0, "eposide_idx": 0, "episode_success": True}, stream)
            convert("openvla", ov, root / "ov-data")
            with np.load(root / "ov-data/task0--ep0.npz") as saved:
                np.testing.assert_allclose(saved["features"], hidden.float().numpy().mean(1))
            self.assertEqual(read_index(root / "ov-data")["episodes"][0]["success"], 1)
            pi = root / "pi"
            (pi / "env_records").mkdir(parents=True)
            (pi / "policy_records").mkdir()
            with (pi / "env_records/task0--ep0--succ0.pkl").open("wb") as stream:
                pickle.dump({"task_id": 0, "episode_idx": 0, "episode_success": False,
                             "replan_steps": 8, "model_infer_times": 2}, stream)
            expected = []
            for step in [10, 18]:
                feature = np.arange(10 * 50 * 4, dtype=np.float32).reshape(10, 50, 4) + step
                expected.append(feature[-1, :8])
                with (pi / f"policy_records/step_{step}--hns--task_0--ep_0--t_{step}--meta.pkl").open("wb") as stream:
                    pickle.dump({"run/task_id": 0, "run/episode_idx": 0, "pre_velocity": feature}, stream)
            convert("pi0", pi, root / "pi-data")
            with np.load(root / "pi-data/task0--ep0.npz") as saved:
                np.testing.assert_allclose(saved["features"], np.concatenate(expected))
            packed = pi / "policy_records/policy_records_by_episode"
            packed.mkdir()
            with (packed / "task0--ep0--meta.pkl").open("wb") as stream:
                pickle.dump({"pre_velocity": np.stack([np.repeat(x[None], 10, axis=0) for x in expected])}, stream)
            convert("pi0", pi, root / "pi-packed")
            with np.load(root / "pi-packed/task0--ep0.npz") as saved:
                np.testing.assert_allclose(saved["features"], np.concatenate(expected))
            with self.assertRaises(FileExistsError):
                convert("pi0", pi, root / "pi-data")

    def test_split_integrity(self):
        records = [{"id": f"task{task}--ep{episode}", "task": task, "episode": episode,
                    "success": int(episode % 5 != 0), "length": 12, "dim": 4}
                   for task in range(10) for episode in range(50)]
        index = {"version": 1, "policy": "openvla", "episodes": records}
        manifest = make_splits(index)
        self.assertEqual(manifest, make_splits(index, seed=0))
        self.assertNotEqual(manifest["splits"], make_splits(index, seed=1)["splits"])
        self.assertEqual(manifest["splits"]["train"][:3], ["task2--ep44", "task2--ep39", "task2--ep7"])
        self.assertEqual({k: len(v) for k, v in manifest["splits"].items()},
                         {"train": 210, "calibration": 35, "seen": 105, "unseen": 150})
        bad = copy.deepcopy(manifest)
        bad["splits"]["unseen"][0] = bad["splits"]["train"][0]
        with self.assertRaises(ValueError):
            validate_splits(index, bad)


class PipelineTests(unittest.TestCase):
    def test_training_uses_only_train_and_evaluation_repeats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = []
            for task in range(10):
                for episode in range(50):
                    key = f"task{task}--ep{episode}"
                    success = int(episode % 5 != 0)
                    feature = np.ones((12 + episode % 3, 4), dtype=np.float32) * (1 - success)
                    feature[:, 1] = np.arange(len(feature)) / 20
                    np.savez_compressed(root / f"{key}.npz", features=feature)
                    records.append(dict(id=key, task=task, episode=episode, success=success,
                                        length=len(feature), dim=4))
            index = dict(version=1, policy="pi0", episodes=records)
            manifest = make_splits(index, seed=2)
            (root / "index.json").write_text(json.dumps(index))
            (root / "splits.json").write_text(json.dumps(manifest))
            cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/pi0.yaml").read_text())
            cfg.update(epochs=1, batch_size=16, hidden_dim=8, history=3, window=4, warmup_epochs=50)
            (root / "config.yaml").write_text(yaml.safe_dump(cfg))
            from hns.data import load_episodes
            reads = []
            def observed_load(data, meta, ids, window):
                reads.extend(ids)
                return load_episodes(data, meta, ids, window)
            with patch("hns.train.load_episodes", side_effect=observed_load):
                train(root, root / "splits.json", root / "config.yaml", root / "run", warmup_epochs=0)
            self.assertEqual(reads, manifest["splits"]["train"])
            first = evaluate(root, root / "run/detector.pt", root / "evaluation.json")
            np.random.seed(19)
            np.random.rand(100)
            second = evaluate(root, root / "run/detector.pt", root / "evaluation-repeat.json")
            self.assertEqual(first, second)
            self.assertEqual(first["splits"]["seen"]["count"], 105)
            self.assertEqual(first["splits"]["unseen"]["count"], 150)
            for group in first["splits"].values():
                for metric in ["wACC", "wACC_reverse"]:
                    self.assertAlmostEqual(group["mean"][metric],
                                           np.mean([row[metric] for row in group["by_alpha"]]))
            train(root, root / "splits.json", root / "config.yaml", root / "repeat", warmup_epochs=0)
            first = torch.load(root / "run/detector.pt", weights_only=True)
            second = torch.load(root / "repeat/detector.pt", weights_only=True)
            self.assertEqual(first["config"]["warmup_epochs"], 0)
            self.assertEqual(yaml.safe_load((root / "config.yaml").read_text())["warmup_epochs"], 50)
            self.assertEqual(first["calibration_rng_state"], second["calibration_rng_state"])
            for key in first["state_dict"]:
                self.assertTrue(torch.equal(first["state_dict"][key], second["state_dict"][key]))

            index["policy"] = cfg["policy"] = "openvla"
            (root / "index.json").write_text(json.dumps(index))
            manifest = make_splits(index, seed=2)
            (root / "splits.json").write_text(json.dumps(manifest))
            cfg["grid"] = {"shared": {"hidden_dim": [4, 8]},
                           "policy": {"window": [2, 4]}}
            (root / "config.yaml").write_text(yaml.safe_dump(cfg))
            checkpoint = train(root, root / "splits.json", root / "config.yaml",
                               root / "search", search=True)
            search = json.loads((root / "search/search.json").read_text())
            self.assertEqual([r["stage"] for r in search["trials"]],
                             ["shared", "shared", "policy", "policy"])
            for stage in ["shared", "policy"]:
                trials = [r for r in search["trials"] if r["stage"] == stage]
                best = max(trials, key=lambda r: r["mean_bacc"])
                filename = "shared-detector.pt" if stage == "shared" else "detector.pt"
                saved = torch.load(root / "search" / filename, weights_only=True)
                self.assertEqual(saved["config"], best["config"])
                for trial in trials:
                    self.assertAlmostEqual(trial["mean_bacc"],
                                           (trial["seen_bacc"] + trial["unseen_bacc"]) / 2)
            report = evaluate(root, checkpoint, root / "search/evaluation.json")
            self.assertEqual(report["mean_bacc"], search["mean_bacc"])
            index["policy"] = cfg["policy"] = "pi0"
            (root / "index.json").write_text(json.dumps(index))
            (root / "splits.json").write_text(json.dumps(make_splits(index, seed=2)))
            (root / "config.yaml").write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "shared-config"):
                train(root, root / "splits.json", root / "config.yaml", root / "invalid", search=True)
            train(root, root / "splits.json", root / "config.yaml", root / "pi0-search",
                  search=True, shared_config=root / "search/shared.yaml")
            pi0_search = json.loads((root / "pi0-search/search.json").read_text())
            self.assertEqual([r["stage"] for r in pi0_search["trials"]], ["policy", "policy"])

    def test_search_grid(self):
        cfg = read_config(Path(__file__).parents[1] / "configs/openvla.yaml")
        cfg["grid"] = {"shared": {"hidden_dim": [4, 8]},
                       "policy": {"window": [1, 4], "intra_weight": [.01, .1]}}
        self.assertEqual(len(candidates(cfg, True, "shared")), 2)
        self.assertEqual(len(candidates(cfg, True, "policy")), 4)
        self.assertEqual(len(candidates(cfg, False)), 1)
        cfg["grid"]["policy"] = {"epochs": [1]}
        with self.assertRaises(ValueError):
            candidates(cfg, True)


if __name__ == "__main__":
    unittest.main()
