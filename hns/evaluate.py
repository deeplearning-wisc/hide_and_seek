from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import load_episodes, read_index, restore_rng, validate_splits, write_json
from .model import Detector, predict


def pad_scores(scores, horizon):
    return np.stack([np.pad(s, (0, horizon - len(s)), mode="edge") for s in scores])


def prediction_band(success_scores, alpha):
    if len(success_scores) < 4:
        raise ValueError("Functional calibration requires at least four successful rollouts")
    n_fit = int(len(success_scores) * 0.3)
    fitting, calibration = success_scores[:n_fit], success_scores[n_fit:]
    center = fitting.mean(0)
    residuals = np.abs(fitting - center)
    maximum = residuals.max(1)
    rank = min(int(np.ceil((n_fit + 1) * (1 - alpha))), n_fit)
    cutoff = np.sort(maximum)[rank - 1]
    scale = residuals[maximum <= cutoff].max(0) + 1e-8
    nonconformity = ((calibration - center) / scale).max(1)
    width = np.quantile(nonconformity, 1 - alpha)
    return center + width * scale


def metrics(scores, success, band, lengths=None, protocol="episode"):
    if protocol not in {"episode", "historical"}:
        raise ValueError("Unknown evaluation protocol")
    lengths = np.full(len(scores), scores.shape[1]) if lengths is None else np.asarray(lengths)
    if lengths.shape != (len(scores),) or np.any(lengths < 1) or np.any(lengths > scores.shape[1]):
        raise ValueError("Invalid episode lengths")
    success = np.asarray(success, dtype=bool)
    failure = ~success
    crossings = scores >= band
    if protocol == "episode":
        crossings &= np.arange(scores.shape[1])[None] < lengths[:, None]
    else:
        lengths = np.full(len(scores), scores.shape[1])
    detected = crossings.any(1)
    time = np.where(detected, crossings.argmax(1), lengths) / lengths
    tpr = float(detected[failure].mean()) if failure.any() else None
    tnr = float((~detected[success]).mean()) if success.any() else None
    both = tpr is not None and tnr is not None
    accuracy = float((detected == failure).mean())
    reverse_weighted = float(success.mean() * tpr + failure.mean() * tnr) if both else None
    return {"bACC": (tpr + tnr) / 2 if both else None,
            "wACC": accuracy, "wACC_reverse": reverse_weighted,
            "accuracy": accuracy,
            "TWA": float(((1 - time[failure]).mean() + tnr) / 2) if both else None,
            "TPR": tpr, "TNR": tnr}


def score_group(scores, success, calibration_scores, calibration_success, alphas, rng, protocol):
    horizon = max(map(len, scores + calibration_scores))
    calibration = pad_scores(calibration_scores, horizon)[np.asarray(calibration_success, dtype=bool)]
    rng.shuffle(calibration)
    test = pad_scores(scores, horizon)
    by_alpha, bands = [], {}
    for alpha in alphas:
        band = prediction_band(calibration, alpha)
        by_alpha.append({"alpha": alpha, **metrics(test, success, band, [len(s) for s in scores], protocol)})
        bands[str(alpha)] = band.tolist()
    means = {key: float(np.mean([r[key] for r in by_alpha])) if by_alpha[0][key] is not None else None
             for key in ["bACC", "wACC", "wACC_reverse", "TWA"]}
    auc = float(roc_auc_score(1 - np.array(success), test.max(1))) if len(set(success)) == 2 else None
    return {"count": len(success), "successes": sum(success), "horizon": horizon,
            "ROC_AUC": auc, "mean": means, "by_alpha": by_alpha, "bands": bands}


def score_splits(scores, success, alphas, rng, protocol="episode"):
    results = {}
    for name, calibration_name in [("unseen", "seen"), ("seen", "calibration")]:
        result = score_group(scores[name], success[name], scores[calibration_name],
                             success[calibration_name], alphas, rng, protocol)
        results[name] = {"calibration_split": calibration_name, **result}
    bacc = [results[name]["mean"]["bACC"] for name in ["seen", "unseen"]]
    return {"splits": results, "mean_bacc": float(np.mean(bacc)) if all(v is not None for v in bacc) else None}


def evaluate(data, checkpoint, output, device="cpu", protocol="episode"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("version") != 2:
        raise ValueError("Expected a version-2 detector checkpoint")
    cfg, manifest = saved["config"], saved["manifest"]
    index = read_index(data)
    validate_splits(index, manifest)
    model = Detector(saved["input_dim"], cfg["hidden_dim"], cfg["history"]).to(device)
    model.load_state_dict(saved["state_dict"])
    episodes = {name: load_episodes(data, index, manifest["splits"][name], cfg["window"])
                for name in ["calibration", "seen", "unseen"]}
    scores = {name: predict(model, group, device, cfg["batch_size"]) for name, group in episodes.items()}
    success = {name: [s for _, s in group] for name, group in episodes.items()}
    report = {"policy": cfg["policy"], "seed": manifest["seed"],
              "alphas": cfg["alphas"], "protocol": protocol,
              **score_splits(scores, success, cfg["alphas"],
                             restore_rng(saved["calibration_rng_state"]), protocol)}
    write_json(output, report)
    for name, result in report["splits"].items():
        print(name, result["mean"])
    return report
