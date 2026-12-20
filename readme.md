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


**Rollouts → Detector training → Seen and unseen evaluation**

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

Create the split once, then reuse it for training and evaluation.

```bash
hns split --data data/openvla --output runs/openvla-splits.json
hns train --data data/openvla --splits runs/openvla-splits.json \
  --config configs/openvla.yaml --output runs/openvla --device cuda --search
```

For π₀, reuse the shared parameters selected on OpenVLA:

```bash
hns split --data data/pi0 --output runs/pi0-splits.json
hns train --data data/pi0 --splits runs/pi0-splits.json \
  --config configs/pi0.yaml --shared-config runs/openvla/shared.yaml \
  --output runs/pi0 --device cuda --search
```

Use `--device cpu` for CPU execution. To choose the seven seen tasks explicitly, pass `--seen-tasks` followed by their IDs to `hns split`.

`--search` automatically selects the detector through hyperparameter search.

Each run saves:

- `detector.pt`: selected model weights, configuration and split manifest.
- `config.yaml`: selected training parameters.
- `search.json`: every candidate's seen bACC, unseen bACC, their mean and the selection.
- `trials.jsonl`: candidate results appended as training progresses.
- `splits.json`: task and episode assignments.

Search runs also save `shared.yaml` for reuse across policies. OpenVLA saves the first stage's selected checkpoint as `shared-detector.pt`; `detector.pt` contains the final policy-specific selection.

## 3. Evaluate

```bash
hns evaluate --data data/openvla --checkpoint runs/openvla/detector.pt \
  --output runs/openvla/evaluation.json --device cuda
```

Evaluation reports **bACC, wACC, TWA and ROC-AUC** for seen and unseen tasks. Functional conformal bands are calibrated on successful rollouts: the calibration split for seen evaluation, and the seen split for unseen evaluation. Results include each significance level, the mean across `0.15, 0.20, 0.25`, and the fitted bands.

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
