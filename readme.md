<div align="center">

# Hide-and-Seek in Trajectories:<br>Discovering Failure Signals for VLA Runtime Monitoring

### NeurIPS 2026

Seongheon Park ·
Wendi Li ·
Changdae Oh ·
Samuel Yeh<br>
Zsolt Kira ·
Michael Hagenow ·
Sharon Li

[![Venue: NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-6842C2)](https://neurips.cc/)
[![arXiv: 2605.30834](https://img.shields.io/badge/arXiv-2605.30834-b31b1b)](https://arxiv.org/abs/2605.30834)



</div>

## Overview

Hide-and-Seek learns a runtime failure score from VLA features and trajectory-level success labels.

## Installation

Use Python 3.10 for the detector. Install the rollout backends in their own environments following [the setup guide](docs/setup.md).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

The detector supports CPU and CUDA. VLA rollout generation requires a compatible NVIDIA GPU, the policy weights, and LIBERO assets.

## 1. Generate rollouts

After setting up the backend environments, run one of the following commands from this repository. Replace the interpreter arguments with the executables of those environments.

```bash
hns rollout --policy openvla \
  --backend external/openvla --python OPENVLA_PYTHON \
  --output data/openvla
```

```bash
hns rollout --policy pi0 \
  --backend external/openpi --python PI0_PYTHON --env-python LIBERO_PYTHON \
  --output data/pi0
```

Each command collects 50 rollouts per task, saves raw records beside the output directory, and converts features to a common NumPy format. π₀ executes eight actions per policy inference. Add `--dry-run` to inspect the backend commands before launching them.

For an initial execution check, add `--smoke-test` and choose a fresh output directory. This runs one complete episode of LIBERO-10 task 1, including policy inference, simulation, raw recording and feature conversion. Use `--checkpoint LOCAL_CHECKPOINT` to load an existing policy checkpoint. A single smoke episode is insufficient for detector training or evaluation.

Existing rollout records can be imported directly:

```bash
hns prepare --policy openvla --source OPENVLA_RECORDS --output data/openvla
hns prepare --policy pi0 --source PI0_RECORDS --output data/pi0
```

`OPENVLA_RECORDS` contains episode pickle files. `PI0_RECORDS` contains `env_records/` and `policy_records/`. The importer accepts π₀ per-step records and packed episode records. Only import pickle files from a trusted source.

## 2. Train the detector

Create a seeded split once, then train with the supplied fixed parameters.

```bash
hns split --data data/pi0 --seed 0 --output runs/pi0-seed0-splits.json
hns train --data data/pi0 --splits runs/pi0-seed0-splits.json \
  --config configs/pi0.yaml --output runs/pi0-seed0 --device cuda
```

For OpenVLA, substitute `data/openvla` and `configs/openvla.yaml`. Use `--device cpu` for CPU execution. `--seen-tasks` accepts seven task IDs in the desired order; overriding them changes the historical split.

Each run saves `detector.pt`, `config.yaml`, `splits.json`, and `training.json`. Checkpoints include the configuration, split manifest and calibration RNG state. Training uses fixed parameters; `--search` is unavailable.

## 3. Evaluate

```bash
hns evaluate --data data/pi0 --checkpoint runs/pi0-seed0/detector.pt \
  --protocol episode --output runs/pi0-seed0/evaluation.json --device cuda
```

Evaluation reports bACC, wACC, wACC_reverse, TWA and ROC-AUC across α = 0.15, 0.20, 0.25. With β the success fraction, `wACC` = β·TNR + (1−β)·TPR and `wACC_reverse` = β·TPR + (1−β)·TNR. Both weights are reported for each α and their means. Successful rollouts calibrate the bands: the calibration split for seen evaluation, and the seen split for unseen evaluation.

`--protocol episode` counts alarms within each trajectory and normalizes detection time by its length. `--protocol historical` uses edge-padded trajectories and the common horizon. The archived runs correspond to `historical` with `wACC_reverse`. Both protocols use the same fitted bands and report both weightings.

## Acknowledgements

We thank the authors of [SAFE: Multitask Failure Detection for Vision-Language-Action Models](https://arxiv.org/abs/2506.09937) for their work and for releasing the adapted [OpenVLA](https://github.com/vla-safe/openvla) and [OpenPi](https://github.com/vla-safe/openpi) rollout backends used in this repository. We also thank the [OpenVLA](https://github.com/openvla/openvla), [OpenPi](https://github.com/Physical-Intelligence/openpi), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) teams for making their code and resources publicly available.

## Citation

```bibtex
@article{park2026hide,
  title={Hide-and-Seek in Trajectories: Discovering Failure Signals for VLA Runtime Monitoring},
  author={Park, Seongheon and Li, Wendi and Oh, Changdae and Yeh, Samuel and Kira, Zsolt and Hagenow, Michael and Li, Sharon},
  journal={arXiv preprint arXiv:2605.30834},
  year={2026}
}
```
