import argparse


def main():
    parser = argparse.ArgumentParser(prog="hns")
    commands = parser.add_subparsers(dest="command", required=True)
    rollout = commands.add_parser("rollout", help="Generate LIBERO-10 rollouts and prepare features")
    rollout.add_argument("--policy", choices=["openvla", "pi0"], required=True)
    rollout.add_argument("--backend", required=True)
    rollout.add_argument("--python", required=True)
    rollout.add_argument("--env-python")
    rollout.add_argument("--output", required=True)
    rollout.add_argument("--port", type=int, default=8000)
    rollout.add_argument("--trials", type=int, default=50)
    rollout.add_argument("--checkpoint")
    rollout.add_argument("--smoke-test", action="store_true", help="Run one complete episode of LIBERO-10 task 1")
    rollout.add_argument("--dry-run", action="store_true")
    prepare = commands.add_parser("prepare", help="Import existing trusted rollout records")
    prepare.add_argument("--policy", choices=["openvla", "pi0"], required=True)
    prepare.add_argument("--source", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--feature-layer", choices=["final", "mean"], default="final",
                         help="OpenVLA: mean requires hidden states shaped [time, layer, token, dimension]")
    split = commands.add_parser("split", help="Save a task and episode split manifest")
    split.add_argument("--data", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--seen-tasks", type=int, nargs=7)
    split.add_argument("--seed", type=int, default=0)
    train = commands.add_parser("train", help="Train a detector with fixed parameters")
    train.add_argument("--data", required=True)
    train.add_argument("--splits", required=True)
    train.add_argument("--config", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--device", default="cpu")
    train.add_argument("--warmup-epochs", type=int)
    train.add_argument("--search", action="store_true", help="Unavailable; use fixed parameters")
    train.add_argument("--shared-config", help="Optional fixed shared-parameter file (no automatic selection)")
    evaluate = commands.add_parser("evaluate", help="Evaluate seen and unseen tasks")
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--protocol", choices=["episode", "historical"], default="episode")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "rollout":
        from .rollout import collect
        collect(**args)
    elif command == "prepare":
        from .rollout import convert
        convert(**args)
    elif command == "split":
        from .data import make_splits, read_index, write_json
        write_json(args["output"], make_splits(read_index(args["data"]), args["seen_tasks"], args["seed"]))
    elif command == "train":
        from .train import train
        train(**args)
    elif command == "evaluate":
        from .evaluate import evaluate
        evaluate(**args)
