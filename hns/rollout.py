import os
import pickle
import re
import shutil
import socket
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import write_json


BACKENDS = {
    "openvla": {"repository": "https://github.com/vla-safe/openvla.git",
                "commit": "300dce26d44f407c725695d16cd445755c92cbd1"},
    "pi0": {"repository": "https://github.com/vla-safe/openpi.git",
            "commit": "9c99ed53f6a0c9be93a1c63cee5792620777d96b"},
}


def read_pickle(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def array(value):
    if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
        value = torch.stack(value)
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def openvla_episodes(source, feature_layer="final"):
    if feature_layer not in {"final", "mean"}:
        raise ValueError("Feature layer must be final or mean")
    for path in sorted(Path(source).glob("task*--ep*.pkl")):
        if path.name.endswith(".embeddings.pkl"):
            continue
        raw = read_pickle(path)
        if raw.get("task_suite_name", "libero_10") != "libero_10":
            raise ValueError("Only LIBERO-10 rollouts are supported")
        features = array(raw["hidden_states"])
        if features.ndim == 4:
            features = features[:, -1] if feature_layer == "final" else features.mean(1)
        elif feature_layer == "mean":
            raise ValueError("Layer averaging requires hidden states shaped [time, layer, token, dimension]")
        if features.ndim != 3:
            raise ValueError("OpenVLA hidden states must have shape [time, token, dimension] or [time, layer, token, dimension]")
        episode = raw.get("episode_idx", raw.get("eposide_idx"))
        yield int(raw["task_id"]), int(episode), bool(raw["episode_success"]), features.mean(1)


def pi0_episodes(source):
    source = Path(source)
    step_paths = defaultdict(list)
    for path in (source / "policy_records").glob("*--meta.pkl"):
        match = re.search(r"--task_(\d+)--ep_(\d+)--t_(\d+)--meta\.pkl$", path.name)
        if match:
            task, episode, step = map(int, match.groups())
            step_paths[task, episode].append((step, path))
    for path in sorted((source / "env_records").glob("*.pkl")):
        raw = read_pickle(path)
        if raw.get("task_suite_name", "libero_10") != "libero_10":
            raise ValueError("Only LIBERO-10 rollouts are supported")
        task, episode = int(raw["task_id"]), int(raw["episode_idx"])
        horizon = int(raw["replan_steps"])
        if horizon != 8:
            raise ValueError("pi0 rollouts must execute eight actions per inference")
        packed = source / "policy_records" / "policy_records_by_episode" / f"task{task}--ep{episode}--meta.pkl"
        if packed.exists():
            features = array(read_pickle(packed)["pre_velocity"])
            if features.ndim == 5 and features.shape[1] == 1:
                features = features[:, 0]
        else:
            steps = sorted(step_paths[task, episode])
            if not steps or len({t for t, _ in steps}) != len(steps):
                raise ValueError(f"Missing or duplicate policy records for task {task}, episode {episode}")
            frames = []
            for _, record in steps:
                meta = read_pickle(record)
                if int(meta["run/task_id"]) != task or int(meta["run/episode_idx"]) != episode:
                    raise ValueError("Policy record metadata does not match its filename")
                frames.append(array(meta["pre_velocity"]))
            features = np.stack(frames)
        if features.ndim != 4 or features.shape[2] < horizon:
            raise ValueError("pi0 features must have shape [inference, diffusion, horizon, dimension]")
        if int(raw.get("model_infer_times", features.shape[0])) != features.shape[0]:
            raise ValueError("Environment and policy inference counts differ")
        features = features[:, -1, :horizon].reshape(-1, features.shape[-1])
        yield task, episode, bool(raw["episode_success"]), features


def convert(policy, source, output, feature_layer="final"):
    if feature_layer not in {"final", "mean"} or (policy != "openvla" and feature_layer != "final"):
        raise ValueError("Feature-layer selection is supported for OpenVLA only")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    iterator = openvla_episodes(source, feature_layer) if policy == "openvla" else pi0_episodes(source)
    for task, episode, success, features in iterator:
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or min(features.shape) == 0 or not np.isfinite(features).all():
            raise ValueError(f"Invalid features for task {task}, episode {episode}")
        key = f"task{task}--ep{episode}"
        with (output / f"{key}.npz").open("xb") as stream:
            np.savez_compressed(stream, features=features)
        records.append({"id": key, "task": task, "episode": episode, "success": int(success),
                        "length": len(features), "dim": features.shape[1]})
        if policy == "openvla":
            records[-1]["feature_layer"] = feature_layer
    if not records:
        raise ValueError("No rollout records found")
    if len({r["dim"] for r in records}) != 1:
        raise ValueError("Feature dimensions differ across rollouts")
    write_json(output / "index.json", {"version": 1, "policy": policy, "episodes": records})
    print(f"Prepared {len(records)} {policy} rollouts", flush=True)


def commands(policy, backend, raw, python, env_python=None, port=8000, trials=50, checkpoint=None, smoke_test=False):
    backend, raw = Path(backend).resolve(), Path(raw).resolve()
    python = os.path.abspath(python) if os.sep in str(python) else shutil.which(python) or python
    if env_python is not None:
        env_python = os.path.abspath(env_python) if os.sep in str(env_python) else shutil.which(env_python) or env_python
    if checkpoint and Path(checkpoint).exists():
        checkpoint = str(Path(checkpoint).resolve())
    trials = 1 if smoke_test else trials
    if policy == "openvla":
        planned = [[str(python), str(backend / "experiments/robot/libero/run_libero_eval.py"),
                 "--model_family", "openvla", "--pretrained_checkpoint", checkpoint or "openvla/openvla-7b-finetuned-libero-10",
                 "--task_suite_name", "libero_10", "--center_crop", "True", "--output_hidden_states", "True",
                 "--n_samples", "1", "--use_wandb", "False", "--save_logs", "True",
                 "--save_root", str(raw), "--run_id_note", "hns", "--num_trials_per_task", str(trials)]]
        if smoke_test:
            planned[0].extend(["--task_start_index", "1", "--task_end_index", "1"])
        return planned
    planned = [
        [str(python), str(backend / "scripts/serve_policy.py"), "--env", "LIBERO", "--record",
         "--save_name", "hns", "--port", str(port), "--n_action_samples", "1", "policy:checkpoint",
         "--policy.config", "pi0_libero", "--policy.dir", checkpoint or "s3://openpi-assets/checkpoints/pi0_libero"],
        [str(env_python), str(backend / "examples/libero/main.py"), "--args.task_suite_name", "libero_10",
         "--args.save_name", "hns", "--args.host", "127.0.0.1", "--args.port", str(port),
         "--args.replan_steps", "8", "--args.num_trials_per_task", str(trials)],
    ]
    if smoke_test:
        planned[1].extend(["--args.start_task_id", "1", "--args.end_task_id", "1"])
    return planned


def collect(policy, backend, output, python, env_python=None, port=8000, trials=50, dry_run=False,
            checkpoint=None, smoke_test=False):
    import shlex

    if not 1 <= trials <= 50 or not 1024 <= port <= 65535:
        raise ValueError("Trials must be 1–50 and port must be 1024–65535")
    if policy == "pi0" and env_python is None:
        raise ValueError("pi0 requires --env-python for its LIBERO environment")
    backend, output = Path(backend).resolve(), Path(output).resolve()
    raw = output.with_name(output.name + "-raw")
    planned = commands(policy, backend, raw, python, env_python, port, trials, checkpoint, smoke_test)
    if dry_run:
        for command in planned:
            print(shlex.join(command))
        return
    head = subprocess.check_output(["git", "-C", str(backend), "rev-parse", "HEAD"], text=True).strip()
    if head != BACKENDS[policy]["commit"]:
        raise ValueError("Backend revision differs from the documented revision")
    subprocess.run(["git", "-C", str(backend), "diff", "--exit-code", "HEAD", "--"], check=True, stdout=subprocess.DEVNULL)
    if output.exists() or raw.exists():
        raise FileExistsError("Choose a new output directory")
    raw.mkdir(parents=True)
    env = dict(os.environ)
    env.setdefault("MUJOCO_GL", "egl")
    if env["MUJOCO_GL"] == "egl":
        env.setdefault("PYOPENGL_PLATFORM", "egl")
    paths = [backend, backend / "src", backend / "packages/openpi-client/src", backend / "third_party/libero"]
    env["PYTHONPATH"] = os.pathsep.join([*map(str, paths), env.get("PYTHONPATH", "")])
    if policy == "openvla":
        env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
        subprocess.run(planned[0], cwd=raw, env=env, check=True)
        source = raw / "hns/libero_10"
    else:
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
        with (raw / "policy-server.log").open("x") as log:
            server = subprocess.Popen(planned[0], cwd=raw, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 900
                while True:
                    if server.poll() is not None:
                        raise RuntimeError("Policy server exited; inspect policy-server.log")
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=1):
                            break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Policy server did not become ready")
                        time.sleep(1)
                subprocess.run(planned[1], cwd=raw, env=env, check=True)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        source = raw / "rollouts/hns"
    convert(policy, source, output)
    write_json(output / "backend.json", BACKENDS[policy])
