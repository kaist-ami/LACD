"""Evaluate DINOv3 ViT-H+/16 before or after distillation, frozen or fine-tuned."""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

import nuimages_data as nuim
import numpy as np
import torch
from nuscenes.nuscenes import NuScenes
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import Normalize
from v3_model import CHANNELS, PATCH_SIZE, REVISION, build_encoder, patch_grid

# Share the nuScenes projection, losses and metrics with DINOv2.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from data import SIZE, ProjectedFrames, collate
from readout import loss_for, project
from scores import _miou
from scores import evaluate as score_points

EPOCHS = 10
# Batch size (frames), learning rate, output channels.
RECIPES = {
    "nuscenes-seg": (4, 5e-4, 17),
    "nuimages-seg": (nuim.BATCH_SIZE, nuim.LR, nuim.NUM_CLASSES),
    "nuscenes-depth": (16, 1e-2, 1),
}
FINETUNE_LR = 2e-4


class Probe(nn.Module):
    def __init__(self, encoder, channels, finetune=False):
        super().__init__()
        self.finetune = finetune
        self.encoder = encoder.requires_grad_(finetune).eval()
        self.normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.head = nn.Sequential(
            nn.Conv2d(CHANNELS, channels, kernel_size=1),
            nn.Upsample(scale_factor=PATCH_SIZE, mode="bilinear", align_corners=True),
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, images):
        if images.shape[1:] != (3, *SIZE):
            raise ValueError("Expected RGB images at 224 x 448")
        with torch.set_grad_enabled(self.finetune and torch.is_grad_enabled()):
            grid = patch_grid(self.encoder, self.normalize(images))
        if grid.shape != (len(images), CHANNELS, SIZE[0] // PATCH_SIZE, SIZE[1] // PATCH_SIZE):
            raise ValueError(f"Unexpected ViT-H+/16 feature grid: {tuple(grid.shape)}")
        return self.head(grid.float())


def dense_pairs(model, batch, device):
    images, masks = batch
    logits = model(images.to(device, non_blocking=True))
    if logits.shape != (len(masks), nuim.NUM_CLASSES, *masks.shape[1:]):
        raise ValueError("Mismatched nuImages predictions and labels")
    labels = masks.to(device, non_blocking=True).flatten()
    if labels.dtype != torch.long or labels.min() < 0 or labels.max() >= nuim.NUM_CLASSES:
        raise ValueError("Invalid nuImages labels")
    return logits.movedim(1, -1).reshape(-1, nuim.NUM_CLASSES), labels


@torch.no_grad()
def score_pixels(model, batches, device):
    """Pool nuImages pixels across the split before averaging class IoUs."""
    model.eval()
    n = nuim.NUM_CLASSES
    if nuim.IGNORE_INDEX != 0 or len(nuim.CLASS_NAMES) != n - 1:
        raise ValueError("Expected void at index 0 followed by the scored classes")
    hist = torch.zeros((2, n, n), dtype=torch.long, device=device)
    count = 0
    for batch in batches:
        logits, labels = dense_pairs(model, batch, device)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite nuImages predictions")
        choices = (1 + logits[:, 1:].argmax(1), logits.argmax(1))
        for matrix, pred in zip(hist, choices):
            matrix += torch.bincount(n * labels + pred, minlength=n * n).reshape(n, n)
        count += len(batch[0])
    pixels = int(hist[0, 1:].sum())
    if count != len(batches.dataset) or not pixels:
        raise ValueError("Incomplete or unlabeled nuImages validation split")
    return {
        "labeled_pixels": pixels,
        "miou": {"full": _miou(hist[0])},
        "diagnostic_allow_void": {"full": _miou(hist[1])},
    }


def datasets(task, nusc, nuimages):
    if task == "nuimages-seg":
        return (nuim.NuImagesFrames(nuimages, "train"), nuim.NuImagesFrames(nuimages, "val"))
    depth = task == "nuscenes-depth"
    train = ProjectedFrames(nusc, "train", depth)
    val = ProjectedFrames(nusc, "val", depth)
    counts = tuple(val.groups.count(i) for i in range(3))
    if len(train) != 28130 or len(val) != 6019 or counts != (4449, 968, 602):
        raise ValueError("Unexpected nuScenes training or validation split")
    return train, val


def dense_sample(dataset):
    # A single nuImages crop can be entirely void. Do not filter the full split.
    for i in range(min(64, len(dataset))):
        image, mask = dataset[i]
        if (mask != nuim.IGNORE_INDEX).any():
            return [(image, mask)]
    raise ValueError("No labeled nuImages smoke sample found")


def run(task, encoder, nusc, args):
    if not args.smoke:
        out = args.output / task
        out.mkdir()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dense = task == "nuimages-seg"
    depth = task == "nuscenes-depth"
    size, lr, channels = RECIPES[task]
    if args.finetune:
        lr = FINETUNE_LR
    train, val = datasets(task, nusc, args.nuimages)
    groups = None if dense else val.groups
    if args.smoke:
        size = 1
        if dense:
            train, val = dense_sample(train), dense_sample(val)
        else:
            train = Subset(train, [0])
            val = Subset(val, [groups.index(i) for i in range(3)])
            groups = [0, 1, 2]
    workers = 0 if args.smoke else args.workers
    options = {
        "batch_size": size, "num_workers": workers, "pin_memory": args.device == "cuda",
        "collate_fn": None if dense else collate, "timeout": 360 if workers else 0,
    }
    training = DataLoader(train, shuffle=True, drop_last=True, **options)
    validation = DataLoader(val, shuffle=False, **options)
    if not len(training):
        raise ValueError("Training split has no complete batch")

    model = Probe(encoder, channels, args.finetune).to(args.device)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    if args.finetune:  # TF32 matrix products speed up training. Turn them off to score.
        torch.backends.cuda.matmul.allow_tf32 = True
    for epoch in range(1, (1 if args.smoke else EPOCHS) + 1):
        model.train()
        total = 0.0
        for step, batch in enumerate(training, 1):
            optimizer.zero_grad(set_to_none=True)
            if dense:
                pred, target = dense_pairs(model, batch, args.device)
            else:
                pred, target = project(model, batch, depth, args.device)
            loss = loss_for(pred, target, depth)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{task}: non-finite loss at epoch {epoch} step {step}")
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters()):
                raise FloatingPointError(f"{task}: missing or non-finite linear head gradients")
            optimizer.step()
            total += loss.item()
            if step % 250 == 0 or step == len(training):
                print(f"{task} epoch {epoch} step {step}/{len(training)} loss {total/step:.6f}", flush=True)
        schedule.step()

    if args.finetune:
        torch.backends.cuda.matmul.allow_tf32 = False
    scores = (score_pixels(model, validation, args.device) if dense else
              score_points(model, validation, groups, depth, args.device))
    if args.smoke:
        print(f"{task}: smoke check passed; no benchmark results written.", flush=True)
        return
    spec = {
        "task": task, "encoder": "dinov3+cd" if args.distilled else "dinov3", "revision": REVISION,
        "protocol": "reconstructed-" + ("fine-tuning" if args.finetune else "linear-probe"),
        "seed": args.seed, "epochs": EPOCHS,
        "batch_size": size, "lr": lr, "train_frames": len(train), "val_frames": len(val),
    }
    if dense:
        spec["classes"] = list(nuim.CLASS_NAMES)
    report = json.dumps({**spec, **scores}, indent=2, allow_nan=False)
    print(report, flush=True)
    with (out / "scores.json").open("x", encoding="utf-8") as stream:
        stream.write(report + "\n")
    part, weights = ("model", model) if args.finetune else ("head", model.head)
    with (out / f"{part}.pt").open("xb") as stream:
        torch.save({"spec": spec, part: weights.state_dict()}, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dinov3-repo", type=Path, required=True, help="Local Meta DINOv3 checkout")
    parser.add_argument("--weights", type=Path, required=True, help="Raw ViT-H+/16 or completed Stage 2 weights")
    parser.add_argument("--distilled", action="store_true", help="Use the completed CD image encoder")
    parser.add_argument("--finetune", action="store_true", help="Train the encoder together with the head")
    parser.add_argument("--task", choices=["all", *RECIPES], default="all")
    parser.add_argument("--nuscenes", type=Path, help="nuScenes v1.0-trainval root")
    parser.add_argument("--nuimages", type=Path, help="nuImages v1.0-train and v1.0-val root")
    parser.add_argument("--output", type=Path, help="New output directory (required unless --smoke)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true", help="One update and sampled validation; no files")
    args = parser.parse_args()
    tasks = list(RECIPES) if args.task == "all" else [args.task]
    need_nusc = any(t.startswith("nuscenes-") for t in tasks)
    if args.workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid worker count or seed")
    if not args.dinov3_repo.is_dir() or not args.weights.is_file():
        parser.error("Missing local DINOv3 repository or weights")
    if need_nusc and not (args.nuscenes and args.nuscenes.is_dir()):
        parser.error("Provide --nuscenes for nuScenes tasks")
    if "nuscenes-seg" in tasks and not (args.nuscenes / "v1.0-trainval/lidarseg.json").is_file():
        parser.error("Missing nuScenes lidarseg annotations")
    if "nuimages-seg" in tasks and not (args.nuimages and args.nuimages.is_dir()):
        parser.error("Provide --nuimages for nuImages segmentation")
    if not args.smoke and (args.output is None or args.output.exists()):
        parser.error("Choose a new --output directory")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device available; use --device cpu for a CPU check")
    encoder = build_encoder(args.dinov3_repo, args.weights, distilled=args.distilled)
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(args.nuscenes), verbose=False) if need_nusc else None
    if not args.smoke:
        args.output.mkdir(parents=True)
    for task in tasks:
        # Fine-tuning changes the encoder, so give each task its own copy.
        run(task, copy.deepcopy(encoder) if args.finetune else encoder, nusc, args)


if __name__ == "__main__":
    main()
