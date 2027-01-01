from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from seamprep.data import load_folder, random_pose
from seamprep.finetune import LORA_TARGETS, choose_trainable, copy_into, save_trained
from seamprep.model import SeamModel
from seamprep.pipeline import encode_mesh

DEFAULT_BASE = Path(__file__).resolve().parents[2] / "checkpoints/night"
DEFAULT_LR = {"last_n": 3e-5, "freeze": 3e-5, "lora": 3e-4}
EVAL_TIMES = (0.1, 0.3, 0.5, 0.7, 0.9)
LOG_EVERY = 10
# Settings that may differ when a run is resumed. Changing any other would spoil it.
RESUME_MAY_CHANGE = {"out", "resume", "checkpointing", "eval_every"}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SeamPrep on a folder of meshes.")
    parser.add_argument("--data", required=True, help="folder of training meshes")
    parser.add_argument("--out", required=True, help="folder for this run")
    parser.add_argument("--base", default=str(DEFAULT_BASE), help="checkpoint to start from")
    parser.add_argument("--resume", action="store_true", help="continue the run in --out")

    parser.add_argument("--strategy", required=True, choices=["last_n", "freeze", "lora"])
    parser.add_argument("--last-n", type=int, help="last_n: blocks to train. lora: limit it to the last N blocks")
    parser.add_argument("--freeze", nargs="+", metavar="PART", help="parts to freeze, e.g. surface_encoder fused_blocks.0-13")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=8.0, help="LoRA strength is alpha / rank")
    parser.add_argument("--lora-targets", choices=list(LORA_TARGETS), default="attn+mlp")

    parser.add_argument("--steps", type=int, default=1000, help="optimizer steps")
    parser.add_argument("--batch", type=int, default=4, help="meshes per step, run one after another")
    parser.add_argument("--lr", type=float, help="default: 3e-4 for lora, otherwise 3e-5")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-rotate", dest="rotate", action="store_false", help="keep meshes in their own orientation")
    parser.add_argument("--no-checkpointing", dest="checkpointing", action="store_false",
                    help="needs far more VRAM; slightly faster for last_n and freeze")

    parser.add_argument("--val-data", help="separate folder of validation meshes")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="share of --data held out if --val-data is not given")
    parser.add_argument("--eval-every", type=int, default=100, help="steps between evaluations and saves")
    parser.add_argument("--eval-meshes", type=int, default=16, help="validation meshes to use")
    parser.add_argument("--max-edges", type=int, default=45000,
                    help="skip denser meshes; training time grows with the square of this")
    parser.add_argument("--max-seam-fraction", type=float, default=0.6)
    args = parser.parse_args(argv)
    if args.lr is None:
        args.lr = DEFAULT_LR[args.strategy]
    if min(args.steps, args.batch, args.eval_every, args.eval_meshes) < 1:
        parser.error("--steps, --batch, --eval-every and --eval-meshes must be at least 1")
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")
    args.data, args.base = (str(Path(p).resolve()) for p in (args.data, args.base))
    if args.val_data:
        args.val_data = str(Path(args.val_data).resolve())
    return args


def hold_out(examples: list, val_fraction: float, seed: int) -> tuple[list, list]:
    num_held_out = round(len(examples) * val_fraction)
    if val_fraction > 0 and len(examples) > 1:
        num_held_out = max(num_held_out, 1)
    order = np.random.default_rng(seed).permutation(len(examples))
    return [examples[i] for i in order[num_held_out:]], [examples[i] for i in order[:num_held_out]]


def learning_rate_factor(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 1 - 0.9 * (step - warmup) / max(total - warmup, 1)


def flow_loss(model, edges, labels, tokens, flow_time: float, generator) -> torch.Tensor:
    target = labels * 2.0 - 1.0
    noise = torch.randn(target.shape, device=target.device, generator=generator)
    return F.mse_loss(model(edges, (1 - flow_time) * noise + flow_time * target, flow_time, tokens), target - noise)


@torch.no_grad()
def evaluate(model, examples, device, steps: int = 16) -> dict[str, float]:
    losses, correct, predicted, actual = [], 0, 0, 0
    for i, (_, mesh) in enumerate(examples):
        edges = torch.from_numpy(mesh.edges).to(device)
        labels = torch.from_numpy(mesh.is_seam).to(device)
        tokens, generator = encode_mesh(model, mesh.vertices, mesh.faces, seed=i)
        losses += [flow_loss(model, edges, labels.float(), tokens, flow_time, generator).item() for flow_time in EVAL_TIMES]
        seam = model.sample(edges, tokens, steps, generator) > 0
        correct += int((seam & labels).sum())
        predicted += int(seam.sum())
        actual += int(labels.sum())
    precision, recall = correct / max(predicted, 1), correct / max(actual, 1)
    return {"val_loss": float(np.mean(losses)), "precision": precision, "recall": recall,
            "f1": 2 * correct / max(predicted + actual, 1)}


def keep_awake() -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # CONTINUOUS | SYSTEM_REQUIRED


def check_run_folder(out: Path, args: argparse.Namespace) -> None:
    if args.resume:
        if not (out / "args.json").exists():
            raise SystemExit(f"{out} holds no run to resume")
        old = json.loads((out / "args.json").read_text())
        changed = [k for k, v in vars(args).items() if k not in RESUME_MAY_CHANGE and old.get(k) != v]
        if changed:
            raise SystemExit(f"cannot resume with different settings: {', '.join(changed)}")
    elif out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty. Pass --resume to continue it or choose another folder.")


def load_examples(args: argparse.Namespace) -> tuple[list, list]:
    train = load_folder(args.data, args.max_edges, args.max_seam_fraction)
    if args.val_data:
        val = load_folder(args.val_data, args.max_edges, args.max_seam_fraction)
        if not val:
            raise SystemExit("no usable validation meshes")
    else:
        train, val = hold_out(train, args.val_fraction, args.seed)
    if not train:
        raise SystemExit("no usable training meshes")
    val = val[: args.eval_meshes]
    print(f"{len(train)} training meshes, {len(val)} validation meshes", flush=True)
    if not val:
        print("No validation meshes, so overfitting will not be visible.", flush=True)
    return train, val


class RunLog:

    def __init__(self, path: Path, start: int):
        self.path = path
        # Steps after the last save are about to run again.
        lines = path.read_text().splitlines() if start and path.exists() else []
        path.write_text("".join(line + "\n" for line in lines if json.loads(line)["step"] <= start))

    def __call__(self, **record) -> None:
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in record.items()), flush=True)
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")


def save_state(path: Path, step: int, best: float, params: dict, optimizer) -> None:
    unfinished = path.with_suffix(".unfinished")
    torch.save({"step": step, "best": best, "optimizer": optimizer.state_dict(),
                "params": {n: p.detach() for n, p in params.items()}}, unfinished)
    unfinished.replace(path)


def load_state(path: Path, params: dict, optimizer) -> tuple[int, float]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "params" not in state:
        raise SystemExit(f"{path} was written by an older version and cannot be resumed")
    copy_into(params, state["params"])
    optimizer.load_state_dict(state["optimizer"])
    return state["step"], state["best"]


def train_step(model, examples, params, optimizer, step: int, args: argparse.Namespace, device) -> tuple[list[float], float]:
    for group in optimizer.param_groups:
        group["lr"] = args.lr * learning_rate_factor(step, args.warmup, args.steps)
    losses = []
    for position in range(step * args.batch, (step + 1) * args.batch):
        # Seeding by position makes a resumed run identical to an unbroken one.
        rng = np.random.default_rng([args.seed, 1, position])
        epoch, i = divmod(position, len(examples))
        order = np.random.default_rng([args.seed, 2, epoch]).permutation(len(examples))
        _, mesh = examples[order[i]]
        edges, vertices = random_pose(mesh, rng) if args.rotate else (mesh.edges, mesh.vertices)
        labels = torch.from_numpy(mesh.is_seam).to(device).float()
        tokens, generator = encode_mesh(model, vertices, mesh.faces, seed=int(rng.integers(2**31)))
        loss = flow_loss(model, torch.from_numpy(edges).to(device), labels, tokens, rng.random(), generator)
        (loss / args.batch).backward()
        losses.append(loss.item())
    grad_norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
    if not torch.isfinite(grad_norm):
        raise SystemExit(f"step {step + 1}: gradients are not finite. The last save is intact; try a lower --lr.")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return losses, grad_norm.item()


def main(argv=None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    check_run_folder(out, args)
    train, val = load_examples(args)

    keep_awake()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = SeamModel.from_pretrained(args.base, device)
    params = choose_trainable(model, args.strategy, last_n=args.last_n, freeze=args.freeze, rank=args.rank,
                     alpha=args.alpha, lora_targets=args.lora_targets)
    model.transformer.grad_checkpointing = args.checkpointing
    total = sum(p.numel() for p in model.parameters())
    trained = sum(p.numel() for p in params.values())
    print(f"training {trained / 1e6:.1f}M of {total / 1e6:.0f}M parameters", flush=True)
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=args.weight_decay)

    start, best = 0, float("inf")
    if args.resume and (out / "state.pt").exists():
        start, best = load_state(out / "state.pt", params, optimizer)
        print(f"resuming after step {start}", flush=True)
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    log = RunLog(out / "log.jsonl", start)
    if val and start == 0:
        log(step=0, **evaluate(model, val, device))

    info = {"strategy": args.strategy, "rank": args.rank, "alpha": args.alpha, "base": args.base}
    losses, seconds = [], 0.0
    for step in range(start, args.steps):
        began = time.perf_counter()
        step_losses, grad_norm = train_step(model, train, params, optimizer, step, args, device)
        losses += step_losses
        seconds += time.perf_counter() - began

        done = step + 1
        if done % LOG_EVERY == 0 or done == args.steps:
            log(step=done, loss=float(np.mean(losses)), grad_norm=grad_norm, s_per_mesh=seconds / len(losses))
            losses, seconds = [], 0.0
        if done % args.eval_every == 0 or done == args.steps:
            if val:
                result = evaluate(model, val, device)
                log(step=done, **result)
                if result["val_loss"] < best:
                    best = result["val_loss"]
                    save_trained(out / "best.safetensors", params, {**info, "step": done})
            save_trained(out / "last.safetensors", params, {**info, "step": done})
            save_state(out / "state.pt", done, best, params, optimizer)
    if device.type == "cuda":
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
