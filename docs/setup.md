# Rollout environments

Run these commands from the release repository root. The detector, OpenVLA, π₀ server and π₀ LIBERO client use separate environments. Public policy weights and LIBERO assets are downloaded by the backend tools and remain outside Git.

The rollout launcher defaults to EGL rendering for headless NVIDIA servers. Set `CUDA_VISIBLE_DEVICES` to select a GPU before running `hns rollout`. Start with `--smoke-test` to run one complete episode and check feature export. Use `--checkpoint` with a local policy checkpoint to reuse downloaded weights.

## OpenVLA

```bash
mkdir -p external
git clone https://github.com/vla-safe/openvla.git external/openvla
git -C external/openvla checkout 300dce26d44f407c725695d16cd445755c92cbd1
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git external/LIBERO
git -C external/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
conda create -n hns-openvla python=3.10 -y
conda activate hns-openvla
python -m pip install -e external/openvla
python -m pip install -e external/LIBERO
python -m pip install -r external/openvla/experiments/robot/libero/libero_requirements.txt
python -m pip install pandas scikit-learn packaging ninja
python -m pip install flash-attn==2.5.5 --no-build-isolation
python -c "import sys; print(sys.executable)"
```

Use the printed interpreter as `OPENVLA_PYTHON`. Install a PyTorch build compatible with the host CUDA runtime before building Flash Attention; the backend's dependency constraints must remain satisfied. Follow the pinned [backend setup instructions](https://github.com/vla-safe/openvla/blob/300dce26d44f407c725695d16cd445755c92cbd1/README.md#setup-instructions) for platform-specific CUDA installation. Configure LIBERO's benchmark and initial-state paths when prompted by LIBERO. Demonstration datasets are not needed for detector training from collected rollouts.

## π₀

Install `uv`, then create the server and simulator environments:

```bash
git clone --recurse-submodules https://github.com/vla-safe/openpi.git external/openpi
git -C external/openpi checkout 9c99ed53f6a0c9be93a1c63cee5792620777d96b
git -C external/openpi submodule update --init --recursive
cd external/openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
uv venv --python 3.8 examples/libero/.venv
uv pip sync --python examples/libero/.venv/bin/python \
  examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match
uv pip install --python examples/libero/.venv/bin/python -e packages/openpi-client -e third_party/libero
cd ../..
```

Use the absolute path of `external/openpi/.venv/bin/python` as `PI0_PYTHON` and `external/openpi/examples/libero/.venv/bin/python` as `LIBERO_PYTHON`. The rollout command starts the policy server, waits for it, runs the simulator, and stops the server when collection finishes. Port 8000 must be free; use `--port` to choose another port.

See the pinned [OpenPi setup instructions](https://github.com/vla-safe/openpi/blob/9c99ed53f6a0c9be93a1c63cee5792620777d96b/README.md#setup) for supported GPU drivers and JAX installation.

## Run the workflow

Return to the detector environment before running `hns`:

```bash
source .venv/bin/activate
hns rollout --help
```

Use fresh output directories. Raw rollouts are saved next to prepared data with a `-raw` suffix. Large assets, generated data, run outputs and third-party checkouts are ignored by Git.
