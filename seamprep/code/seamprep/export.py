from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

from seamprep.finetune import load_trained, merge_trained


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Merge a fine-tuning run into its base weights and write a complete checkpoint.")
    parser.add_argument("run", help="folder written by seamprep.train")
    parser.add_argument("output", help="new checkpoint folder")
    parser.add_argument("--weights", choices=["best", "last"], default="best")
    parser.add_argument("--strength", type=float, default=1.0, help="0 is the base model, 1 the full fine-tune")
    parser.add_argument("--base", help="checkpoint the run started from, if it has moved since")
    args = parser.parse_args(argv)

    destination = Path(args.output)
    if destination.exists():
        raise SystemExit(f"{destination} already exists")
    trained_file = Path(args.run) / f"{args.weights}.safetensors"
    if not trained_file.exists():
        raise SystemExit(f"{trained_file} not found. Runs without validation meshes only have --weights last.")
    trained, run_info = load_trained(trained_file)
    base = Path(args.base or run_info["base"])
    if not (base / "model.safetensors").exists():
        raise SystemExit(f"base checkpoint {base} not found. If it has moved, pass its folder with --base.")
    weights = load_file(str(base / "model.safetensors"))
    merge_trained(weights, trained, run_info, args.strength)
    destination.mkdir(parents=True)
    shutil.copy(base / "config.json", destination / "config.json")
    save_file(weights, str(destination / "model.safetensors"))
    print(f"{destination}: {run_info['strategy']} step {run_info['step']}, strength {args.strength:g}")


if __name__ == "__main__":
    main()
