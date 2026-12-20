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

from hns.data import aggregate, make_splits, read_index, validate_splits, write_json
from hns.evaluate import evaluate, metrics, prediction_band
from hns.model import Detector, losses
from hns.rollout import commands, convert
from hns.train import SHARED_PARAMETERS, candidates, fit, train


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

    def test_grid_and_backend_contract(self):
        for policy in ["openvla", "pi0"]:
            cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / f"{policy}.yaml").read_text())
            self.assertEqual(len(candidates(cfg, True)), 625)
            self.assertEqual(len(candidates(cfg, False)), 1)
            if policy == "openvla":
                shared = candidates(cfg, True, "shared")
                self.assertEqual(len(shared), 18000)
                self.assertEqual(set(cfg["grid"]["shared"]), set(SHARED_PARAMETERS))
                self.assertEqual({c["history"] for c in shared}, {1, 4, 8, 16, "all"})
            invalid = copy.deepcopy(cfg)
            invalid["grid"]["policy"]["window"] = [0]
            with self.assertRaises(ValueError):
                candidates(invalid, True)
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
        self.assertEqual({k: len(v) for k, v in manifest["splits"].items()},
                         {"train": 210, "calibration": 35, "seen": 105, "unseen": 150})
        bad = copy.deepcopy(manifest)
        bad["splits"]["unseen"][0] = bad["splits"]["train"][0]
        with self.assertRaises(ValueError):
            validate_splits(index, bad)


class PipelineTests(unittest.TestCase):
    def test_training_selection_checkpoint_and_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records, split = [], {k: [] for k in ["train", "calibration", "seen", "unseen"]}
            for task in range(10):
                for episode in range(50):
                    key = f"task{task}--ep{episode}"
                    success = int(episode % 5 != 0)
                    feature = np.ones((12 + episode % 3, 4), dtype=np.float32) * (1 - success)
                    feature[:, 1] = np.arange(len(feature)) / 20
                    np.savez_compressed(root / f"{key}.npz", features=feature)
                    records.append({"id": key, "task": task, "episode": episode, "success": success,
                                    "length": len(feature), "dim": 4})
                    group = "unseen" if task >= 7 else "train" if episode < 30 else "calibration" if episode < 35 else "seen"
                    split[group].append(key)
            index = {"version": 1, "policy": "openvla", "episodes": records}
            manifest = {**index, "splits": split}
            write_json(root / "index.json", index)
            write_json(root / "splits.json", manifest)
            cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/openvla.yaml").read_text())
            cfg.update(epochs=1, batch_size=16, hidden_dim=8, history=3, warmup_epochs=0,
                       grid={"shared": {"optimizer": ["Adam", "AdamW", "SGD"], "history": [3, "all"]},
                             "policy": {"window": [1, 4], "intra_margin": [.2, .5]}})
            (root / "config.yaml").write_text(yaml.safe_dump(cfg))
            from hns.data import load_episodes
            reads, training_lengths = [], []
            def observed_load(data, meta, ids, window):
                reads.extend(ids)
                return load_episodes(data, meta, ids, window)
            def observed_fit(episodes, params, device):
                self.assertEqual(len(episodes), len(split["train"]))
                training_lengths.append((params["window"], len(episodes[0][0])))
                return fit(episodes, params, device)
            with patch("hns.train.load_episodes", side_effect=observed_load), patch("hns.train.fit", side_effect=observed_fit):
                bacc = train(root, root / "splits.json", root / "config.yaml", root / "run", search=True)
            self.assertEqual(set(reads), {r["id"] for r in records})
            self.assertEqual(set(training_lengths), {(1, 12), (4, 3)})
            selection = json.loads((root / "run/search.json").read_text())
            self.assertEqual(selection["selection"], "mean_bacc")
            self.assertEqual(len(selection["trials"]), 10)
            self.assertEqual(bacc, max(t["mean_bacc"] for t in selection["trials"] if t["stage"] == "policy"))
            shared = yaml.safe_load((root / "run/shared.yaml").read_text())
            for trial in selection["trials"]:
                self.assertEqual(trial["mean_bacc"], (trial["seen_bacc"] + trial["unseen_bacc"]) / 2)
                if trial["stage"] == "policy":
                    self.assertEqual({key: trial["config"][key] for key in SHARED_PARAMETERS}, shared)
            report = evaluate(root, root / "run/detector.pt", root / "evaluation.json")
            self.assertEqual(report["mean_bacc"], bacc)
            for name in ["seen", "unseen"]:
                self.assertEqual(report["splits"][name]["mean"]["bACC"], selection[f"{name}_bacc"])
            self.assertEqual(report["splits"]["seen"]["count"], 105)
            self.assertEqual(report["splits"]["unseen"]["count"], 150)
            repeated = evaluate(root, root / "run/detector.pt", root / "repeated.json")
            self.assertEqual(report, repeated)
            for result in report["splits"].values():
                self.assertEqual(len(result["by_alpha"]), 3)
                self.assertTrue(all(0 <= value <= 1 for value in result["mean"].values()))
            with self.assertRaises(FileExistsError):
                evaluate(root, root / "run/detector.pt", root / "evaluation.json")
            with self.assertRaises(FileExistsError):
                train(root, root / "splits.json", root / "config.yaml", root / "run", search=True)

            def controlled_fit(episodes, params, device):
                model = Detector(4, params["hidden_dim"], params["history"])
                model.candidate = params["intra_margin"]
                return model
            def controlled_predict(model, episodes, device):
                if len(episodes) == 35:
                    return [np.array([.5]) for _ in episodes]
                if len(episodes) == 105:
                    values = [.1 if success else .8 for _, success in episodes]
                    if model.candidate == .5:
                        success_ids = [i for i, (_, success) in enumerate(episodes) if success]
                        for i in success_ids[len(success_ids) // 2:]:
                            values[i] = .9
                else:
                    values = [.2 if success else .95 for _, success in episodes]
                return [np.array([value]) for value in values]
            cfg["grid"]["policy"] = {"intra_margin": [.2, .5]}
            (root / "rank-config.yaml").write_text(yaml.safe_dump(cfg))
            with patch("hns.train.fit", side_effect=controlled_fit), patch("hns.train.predict", side_effect=controlled_predict):
                selected = train(root, root / "splits.json", root / "rank-config.yaml", root / "rank-run",
                                 search=True, shared_config=root / "run/shared.yaml")
            ranking = json.loads((root / "rank-run/search.json").read_text())
            self.assertEqual([t["seen_bacc"] for t in ranking["trials"]], [1., .75])
            self.assertEqual([t["unseen_bacc"] for t in ranking["trials"]], [.5, 1.])
            self.assertEqual(selected, .875)
            self.assertEqual(ranking["selected_config"]["intra_margin"], .5)

            index["policy"] = manifest["policy"] = cfg["policy"] = "pi0"
            (root / "index.json").write_text(json.dumps(index))
            (root / "pi0-splits.json").write_text(json.dumps(manifest))
            cfg["grid"] = {"policy": {"intra_weight": [.005, .1]}}
            (root / "pi0-config.yaml").write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "shared-config"):
                train(root, root / "pi0-splits.json", root / "pi0-config.yaml", root / "pi0-missing", search=True)
            pi0_bacc = train(root, root / "pi0-splits.json", root / "pi0-config.yaml", root / "pi0-run",
                             search=True, shared_config=root / "run/shared.yaml")
            pi0_cfg = yaml.safe_load((root / "pi0-run/config.yaml").read_text())
            self.assertEqual({key: pi0_cfg[key] for key in SHARED_PARAMETERS}, shared)
            pi0_report = evaluate(root, root / "pi0-run/detector.pt", root / "pi0-evaluation.json")
            self.assertEqual(pi0_report["mean_bacc"], pi0_bacc)

if __name__ == "__main__":
    unittest.main()
