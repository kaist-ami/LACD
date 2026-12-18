"""Evaluate DINOv2 ViT-B/14 on nuScenes segmentation and depth."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from data import GROUPS, ProjectedFrames, collate
from nuscenes.nuscenes import NuScenes
from readout import Readout, loss_for, project
from scores import evaluate
from torch.utils.data import DataLoader

# Batch sizes count keyframes, not images.
RECIPES = {
    "seg-lp": (4, 5e-4),
    "seg-ft": (4, 1e-5),
    "depth-lp": (16, 1e-2),
    "depth-ft": (16, 2e-5),
}
EPOCHS = 10
VAL_COUNTS = (4449, 968, 602)


def seed_worker(worker):
    np.random.seed((torch.initial_seed() // 2**32 + worker) % 2**32)


def batches(frames, size, workers):
    return DataLoader(
        frames, batch_size=size, num_workers=workers, collate_fn=collate,
        pin_memory=True, shuffle=frames.train, drop_last=frames.train,
        worker_init_fn=seed_worker, timeout=360 if workers else 0,
    )


def train_epoch(model, source, optimizer, task, epoch):
    model.train(task.endswith("-ft"))
    depth = task.startswith("depth")
    total = 0.0
    for step, batch in enumerate(source, 1):
        optimizer.zero_grad(set_to_none=True)
        pred, target = project(model, batch, depth, "cuda")
        loss = loss_for(pred, target, depth)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{task}, epoch {epoch}, step {step}: non-finite loss")
        loss.backward()
        optimizer.step()
        total += loss.item()
        if step == 1 or step % 250 == 0 or step == len(source):
            print(f"{task} {epoch}/{EPOCHS} step {step}/{len(source)} loss {total/step:.6f}",
                  flush=True)


def run(nusc, args, task):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    batch_size, lr = RECIPES[task]
    depth = task.startswith("depth")
    val = ProjectedFrames(nusc, "val", depth)
    counts = tuple(val.groups.count(i) for i in range(3))
    if counts != VAL_COUNTS:
        raise ValueError(f"Unexpected nuScenes validation split: {counts}")
    valid = batches(val, batch_size, args.workers)
    directory = args.output / task
    path = directory / "last.pt"
    if directory.exists() and not (args.resume or args.eval_only):
        raise FileExistsError(f"Choose a fresh output directory or --resume: {directory}")
    spec = {
        "encoder": args.encoder, "task": task, "seed": args.seed,
        "batch_size": batch_size, "lr": lr, "epochs": EPOCHS,
        "groups": dict(zip(GROUPS, counts)),
    }
    model = Readout(args.encoder, task, args.checkpoint).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    start = 0
    if args.eval_only or (args.resume and path.exists()):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["spec"] != spec or not 1 <= state["epoch"] <= EPOCHS:
            raise ValueError(f"Incompatible checkpoint: {path}")
        model.load_state_dict(state["model"], strict=True)
        start = state["epoch"]
        if args.eval_only:
            if start != EPOCHS:
                raise ValueError("Evaluation requires the final downstream epoch")
            return {**spec, **evaluate(model, valid, val.groups, depth, "cuda")}
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["random"])
        result = state["scores"]
        del state

    train = ProjectedFrames(nusc, "train", depth, one_percent=task == "seg-ft")
    if len(train) != (283 if task == "seg-ft" else 28130):
        raise ValueError(f"Unexpected {task} training split: {len(train)} keyframes")
    source = batches(train, batch_size, args.workers)
    directory.mkdir(parents=True, exist_ok=True)
    for epoch in range(start + 1, EPOCHS + 1):
        train_epoch(model, source, optimizer, task, epoch)
        schedule.step()
        result = None
        if epoch % (2 if depth else EPOCHS) == 0:
            result = evaluate(model, valid, val.groups, depth, "cuda")
            print(f"{task} epoch {epoch}", json.dumps(result, allow_nan=False), flush=True)
        tmp = path.with_suffix(".tmp")
        torch.save({
            "epoch": epoch, "spec": spec, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            "random": random.getstate(), "scores": result,
        }, tmp)
        tmp.replace(path)
    if not result:
        raise RuntimeError(f"Missing final validation for {task}")
    return {**spec, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="nuScenes v1.0-trainval root")
    parser.add_argument("--scalr", type=Path, default=Path(__file__).resolve().parents[1] / "experiments/ScaLR",
                        help="Patched ScaLR checkout from the training guide")
    parser.add_argument("--encoder", required=True, choices=("dinov2", "lacd"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="DINOv2 weights or Stage 2 checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="One directory per encoder and seed")
    parser.add_argument("--task", choices=["all", *RECIPES], default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    mode.add_argument("--eval-only", action="store_true", help="Re-evaluate final downstream weights")
    args = parser.parse_args()
    if not (args.scalr / "models/dinov2_vision_transformer.py").is_file():
        parser.error("Missing ScaLR checkout; follow experiments/README.md or pass --scalr")
    if not args.checkpoint.is_file():
        parser.error("Missing encoder checkpoint")
    if args.workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid worker count or seed")
    if not torch.cuda.is_available():
        parser.error("The full evaluation requires a CUDA device")
    sys.path.insert(0, str(args.scalr.resolve()))
    tasks = list(RECIPES) if args.task == "all" else [args.task]
    if any(t.startswith("seg") for t in tasks) and not (args.root / "v1.0-trainval/lidarseg.json").is_file():
        parser.error("Install nuScenes lidarseg to run segmentation")
    torch.set_num_threads(1)
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(args.root), verbose=False)
    for task in tasks:
        result = run(nusc, args, task)
        text = json.dumps(result, indent=2, allow_nan=False)
        name = "recomputed.json" if args.eval_only else "scores.json"
        (args.output / task / name).write_text(text + "\n", encoding="utf-8")
        print(text, flush=True)


if __name__ == "__main__":
    main()
