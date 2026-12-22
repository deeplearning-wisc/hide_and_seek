import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import aggregate, collate, load_episodes, read_index, restore_rng, rng_state, validate_splits, write_json
from .evaluate import score_splits
from .model import Detector, losses, predict


SHARED_PARAMETERS = ("optimizer", "learning_rate", "l2", "epochs", "warmup_epochs", "hidden_dim", "history")

POLICY_PARAMETERS = ("window", "inter_margin", "intra_margin", "intra_weight")


def validate_config(cfg):
    positive = ["window", "hidden_dim", "epochs", "batch_size", "learning_rate"]
    nonnegative = ["l2", "weight_decay", "inter_margin", "intra_margin", "intra_weight", "warmup_epochs"]
    for key in positive + nonnegative:
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid configuration: {key}")
        if value < 0 or (key in positive and value == 0):
            raise ValueError(f"Invalid configuration: {key}")
    for key in ["window", "hidden_dim", "epochs", "batch_size", "warmup_epochs"]:
        if not isinstance(cfg[key], int):
            raise ValueError(f"{key} must be an integer")
    if cfg["batch_size"] < 2 or cfg["batch_size"] % 2:
        raise ValueError("Batch size must be positive and even")
    history = cfg["history"]
    if history != "all" and (type(history) is not int or history < 1):
        raise ValueError("History must be a positive integer or 'all'")
    if cfg["optimizer"] not in {"Adam", "AdamW", "SGD"}:
        raise ValueError("Optimizer must be Adam, AdamW or SGD")
    if cfg["policy"] not in {"openvla", "pi0"}:
        raise ValueError("Unsupported policy")
    if not cfg["alphas"] or not all(isinstance(alpha, (int, float)) and 0 < alpha < 1 for alpha in cfg["alphas"]):
        raise ValueError("Alphas must lie strictly between zero and one")


def read_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    validate_config(cfg)
    return cfg


def candidates(cfg, search, stage="policy"):
    base = {k: v for k, v in cfg.items() if k != "grid"}
    if not search:
        return [base]
    if set(cfg.get("grid", {})) - {"shared", "policy"}:
        raise ValueError("Grid stages must be shared or policy")
    grid = cfg.get("grid", {}).get(stage, {})
    allowed = SHARED_PARAMETERS if stage == "shared" else POLICY_PARAMETERS
    if not grid or not set(grid) <= set(allowed) or not all(isinstance(v, list) and v for v in grid.values()):
        raise ValueError(f"Invalid {stage} grid; supported parameters: {', '.join(allowed)}")
    result = []
    for values in itertools.product(*grid.values()):
        trial = dict(base, **dict(zip(grid, values)))
        validate_config(trial)
        result.append(trial)
    return result


def fit(train, cfg, device, rng=None):
    rng = np.random.RandomState(0) if rng is None else rng
    success_ids = np.array([i for i, (_, success) in enumerate(train) if success])
    failure_ids = np.array([i for i, (_, success) in enumerate(train) if not success])
    if min(len(success_ids), len(failure_ids)) == 0:
        raise ValueError("Training requires both successful and failed rollouts")
    model = Detector(train[0][0].shape[-1], cfg["hidden_dim"], cfg["history"]).to(device)
    optimizer_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW, "SGD": torch.optim.SGD}[cfg["optimizer"]]
    decay = cfg["weight_decay"] if cfg["optimizer"] == "AdamW" else 0.0
    optimizer = optimizer_class(model.parameters(), lr=cfg["learning_rate"], weight_decay=decay)
    half = cfg["batch_size"] // 2
    batches = math.ceil(len(train) / cfg["batch_size"])
    features, masks, labels = collate(train, "cpu")
    for epoch in range(cfg["epochs"]):
        model.train()
        epoch_loss = 0.0
        for _ in range(batches):
            ids = np.concatenate([rng.choice(failure_ids, half, replace=True),
                                  rng.choice(success_ids, half, replace=True)])
            rng.shuffle(ids)
            x, mask, success = (values[ids].to(device) for values in (features, masks, labels))
            optimizer.zero_grad(set_to_none=True)
            inter, intra = losses(model(x), mask, success, cfg["inter_margin"], cfg["intra_margin"])
            weight = cfg["intra_weight"] if epoch >= cfg["warmup_epochs"] else 0.0
            regularization = sum(p.square().sum() for name, p in model.named_parameters() if "bias" not in name)
            loss = inter + weight * intra + cfg["l2"] * regularization
            if not torch.isfinite(loss):
                raise ValueError("Training produced a non-finite loss")
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == cfg["epochs"]:
            print(f"epoch {epoch + 1}/{cfg['epochs']} loss={epoch_loss / batches:.6f}", flush=True)
    return model


def train(data, splits, config, output, device="cpu", search=False, shared_config=None, warmup_epochs=None):
    cfg = read_config(config)
    if shared_config is not None:
        shared = yaml.safe_load(Path(shared_config).read_text())
        if not isinstance(shared, dict) or set(shared) != set(SHARED_PARAMETERS):
            raise ValueError("Shared configuration must contain exactly the shared parameters")
        cfg.update(shared)
        validate_config(cfg)
    if warmup_epochs is not None:
        cfg["warmup_epochs"] = warmup_epochs
        validate_config(cfg)
    index = read_index(data)
    manifest = json.loads(Path(splits).read_text())
    validate_splits(index, manifest)
    if manifest.get("version") != 2:
        raise ValueError("Expected a version-2 split manifest; generate it with 'hns split --seed N'")
    if index["policy"] != cfg["policy"]:
        raise ValueError("Configuration policy does not match the dataset")
    if search:
        return search_parameters(data, index, manifest, cfg, output, device, shared_config)
    cfg.pop("grid", None)
    episodes = load_episodes(data, index, manifest["splits"]["train"], cfg["window"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(manifest["seed"])
    torch.set_rng_state(torch.tensor(manifest["torch_state"], dtype=torch.uint8))
    rng = restore_rng(manifest["numpy_state"])
    model = fit(episodes, cfg, device, rng)
    saved = {"version": 2, "input_dim": index["episodes"][0]["dim"], "config": cfg,
             "manifest": manifest, "calibration_rng_state": rng_state(rng),
             "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    torch.save(saved, output / "detector.pt")
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    write_json(output / "splits.json", manifest)
    write_json(output / "training.json", {"selection": "fixed_config", "seed": manifest["seed"],
                                         "config": cfg, "epochs": cfg["epochs"]})
    return output / "detector.pt"


def search_parameters(data, index, manifest, cfg, output, device, shared_config):
    if cfg["policy"] == "pi0" and shared_config is None:
        raise ValueError("For pi0 search, pass --shared-config from an OpenVLA search")
    stages = ["shared", "policy"] if shared_config is None else ["policy"]
    for stage in stages:
        candidates(cfg, True, stage)
    raw = {name: load_episodes(data, index, manifest["splits"][name], 1)
           for name in ["train", "calibration", "seen", "unseen"]}
    for name in ["train", "seen", "unseen"]:
        if len({success for _, success in raw[name]}) != 2:
            raise ValueError(f"{name} requires both successful and failed rollouts")
    for name in ["calibration", "seen"]:
        if sum(success for _, success in raw[name]) < 4:
            raise ValueError(f"{name} calibration requires at least four successful rollouts")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(manifest["seed"])
    torch.set_rng_state(torch.tensor(manifest["torch_state"], dtype=torch.uint8))
    initial_state = torch.get_rng_state()
    initial_cuda = torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else None
    results, current_window, episodes = [], None, None
    for stage in stages:
        trials, best = candidates(cfg, True, stage), None
        for number, params in enumerate(trials):
            if params["window"] != current_window:
                current_window = params["window"]
                episodes = {name: [(aggregate(x, current_window), success) for x, success in group]
                            for name, group in raw.items()}
            torch.set_rng_state(initial_state)
            if initial_cuda is not None:
                torch.cuda.set_rng_state_all(initial_cuda)
            print(f"{stage} trial {number + 1}/{len(trials)} {json.dumps(params)}", flush=True)
            rng = restore_rng(manifest["numpy_state"])
            model = fit(episodes["train"], params, device, rng)
            calibration_state = rng_state(rng)
            scores = {name: predict(model, episodes[name], device, params["batch_size"]) for name in ["calibration", "seen", "unseen"]}
            success = {name: [s for _, s in group] for name, group in episodes.items()}
            report = score_splits(scores, success, params["alphas"], rng)
            selection = {"mean_bacc": report["mean_bacc"],
                         **{f"{name}_bacc": report["splits"][name]["mean"]["bACC"] for name in ["seen", "unseen"]}}
            result = {"stage": stage, "trial": number + 1, **selection,
                      "by_alpha": {name: group["by_alpha"] for name, group in report["splits"].items()}, "config": params}
            results.append(result)
            with (output / "trials.jsonl").open("a") as stream:
                stream.write(json.dumps(result, allow_nan=False) + "\n")
            print(" ".join(f"{key}={value:.6f}" for key, value in selection.items()), flush=True)
            if best is None or selection["mean_bacc"] > best["mean_bacc"]:
                best = {"version": 2, "input_dim": index["episodes"][0]["dim"], "config": params,
                        "manifest": manifest, "calibration_rng_state": calibration_state, **selection,
                        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                torch.save(best, output / ("shared-detector.pt" if stage == "shared" else "detector.pt"))
            del model
        if stage == "shared":
            cfg.update({key: best["config"][key] for key in SHARED_PARAMETERS})
        (output / "shared.yaml").write_text(yaml.safe_dump({key: cfg[key] for key in SHARED_PARAMETERS}, sort_keys=False))
    (output / "config.yaml").write_text(yaml.safe_dump(best["config"], sort_keys=False))
    write_json(output / "splits.json", manifest)
    write_json(output / "search.json", {"selection": "mean_bacc", "trials": results,
                                       "selected_config": best["config"],
                                       **{key: best[key] for key in ["mean_bacc", "seen_bacc", "unseen_bacc"]}})
    return output / "detector.pt"
