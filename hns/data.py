import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_index(root):
    index = json.loads((Path(root) / "index.json").read_text())
    if index.get("policy") not in {"openvla", "pi0"} or index.get("version") != 1:
        raise ValueError("Unsupported rollout format")
    records = index["episodes"]
    ids = [r["id"] for r in records]
    if not records or len(set(ids)) != len(ids):
        raise ValueError("Rollout IDs must be nonempty and unique")
    for r in records:
        if Path(r["id"]).name != r["id"] or r["id"] in {".", ".."}:
            raise ValueError("Invalid rollout ID")
        if r["success"] not in [0, 1] or r["length"] < 1 or r["dim"] < 1:
            raise ValueError("Invalid rollout metadata")
    if len({r["dim"] for r in records}) != 1:
        raise ValueError("All features must have the same dimension")
    return index


def rng_state(rng):
    kind, keys, position, gaussian, cached = rng.get_state()
    return [kind, keys.tolist(), position, gaussian, cached]


def restore_rng(state):
    rng = np.random.RandomState()
    kind, keys, position, gaussian, cached = state
    rng.set_state((kind, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    return rng


def make_splits(index, seen_tasks=None, seed=0):
    records = sorted(index["episodes"], key=lambda r: (r["task"], r["episode"]))
    rng = np.random.RandomState(seed)
    generator = torch.Generator().manual_seed(seed)
    tasks = sorted({r["task"] for r in records})
    if len(tasks) != 10:
        raise ValueError("LIBERO-10 requires all 10 tasks")
    rng.shuffle(tasks)
    seen_tasks = tasks[:7] if seen_tasks is None else seen_tasks
    if len(set(seen_tasks)) != 7 or not set(seen_tasks) <= set(tasks):
        raise ValueError("Provide exactly seven distinct seen task IDs")
    splits = {k: [] for k in ["train", "calibration", "seen", "unseen"]}
    for task in seen_tasks:
        ids = [r["id"] for r in records if r["task"] == task]
        ids = [ids[i] for i in torch.randperm(len(ids), generator=generator).tolist()]
        n_train, n_cal = int(0.6 * len(ids)), int(0.1 * len(ids))
        if min(n_train, n_cal, len(ids) - n_train - n_cal) < 1:
            raise ValueError("Each seen task needs at least ten rollouts")
        splits["train"].extend(ids[:n_train])
        splits["calibration"].extend(ids[n_train:n_train + n_cal])
        splits["seen"].extend(ids[n_train + n_cal:])
    splits["unseen"] = [r["id"] for r in records if r["task"] not in seen_tasks]
    manifest = {"version": 2, "policy": index["policy"], "episodes": index["episodes"],
                "seed": seed, "seen_tasks": seen_tasks, "splits": splits,
                "numpy_state": rng_state(rng), "torch_state": generator.get_state().tolist()}
    validate_splits(index, manifest)
    return manifest


def validate_splits(index, manifest):
    if manifest["policy"] != index["policy"] or manifest["episodes"] != index["episodes"]:
        raise ValueError("Split manifest does not match this dataset")
    splits = manifest["splits"]
    if set(splits) != {"train", "calibration", "seen", "unseen"}:
        raise ValueError("Expected train, calibration, seen and unseen splits")
    all_ids = [key for group in splits.values() for key in group]
    records = {r["id"]: r for r in index["episodes"]}
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(records):
        raise ValueError("Splits must cover every rollout exactly once")
    tasks = {k: {records[i]["task"] for i in v} for k, v in splits.items()}
    if tasks["train"] != tasks["seen"] or tasks["train"] != tasks["calibration"]:
        raise ValueError("Seen tasks must appear in all three seen-task splits")
    if tasks["train"] & tasks["unseen"]:
        raise ValueError("Seen and unseen tasks must be disjoint")
    if len(tasks["train"]) != 7 or len(tasks["unseen"]) != 3:
        raise ValueError("Expected seven seen and three unseen tasks")


def aggregate(features, window):
    if window < 1:
        raise ValueError("Window must be positive")
    if window == 1:
        return features
    starts = range(0, len(features) - window + 1, window)
    return torch.stack([features[s:s + window].mean(0) for s in starts] or [features.mean(0)])


def load_episodes(root, index, ids, window):
    metadata = {r["id"]: r for r in index["episodes"]}
    episodes = []
    for key in ids:
        info = metadata[key]
        with np.load(Path(root) / f"{key}.npz", allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.float32)
        if features.shape != (info["length"], info["dim"]) or not np.isfinite(features).all():
            raise ValueError(f"Invalid features: {key}")
        episodes.append((aggregate(torch.from_numpy(features), window), info["success"]))
    return episodes


def collate(episodes, device):
    features, success = zip(*episodes)
    lengths = torch.tensor([len(x) for x in features], device=device)
    x = pad_sequence(features, batch_first=True).to(device)
    mask = torch.arange(x.shape[1], device=device)[None] < lengths[:, None]
    return x, mask, torch.tensor(success, device=device, dtype=torch.bool)
