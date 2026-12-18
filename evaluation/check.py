"""Check the nuScenes data, weights and four readouts on CPU without writing results."""
import argparse
from pathlib import Path
import random
import sys

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes

from data import ProjectedFrames, collate
from evaluate import RECIPES, VAL_COUNTS
from readout import Readout, loss_for, project
from scores import evaluate


def check_task(nusc, task, args):
    depth = task.startswith("depth")
    one_percent = task == "seg-ft"
    train = ProjectedFrames(nusc, "train", depth, one_percent=one_percent)
    val = ProjectedFrames(nusc, "val", depth)
    if len(train) != (283 if one_percent else 28130):
        raise ValueError(f"{task}: unexpected training split")
    if tuple(val.groups.count(i) for i in range(3)) != VAL_COUNTS:
        raise ValueError(f"{task}: unexpected validation groups")

    model = Readout(args.encoder, task, args.checkpoint)
    model.train(task.endswith("-ft"))
    pred, target = project(model, collate([train[0]]), depth, "cpu")
    loss = loss_for(pred, target, depth)
    if not torch.isfinite(loss):
        raise ValueError(f"{task}: non-finite loss")
    loss.backward()
    for module in (model.encoder, model.decoder):
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        if module is model.encoder and model.frozen:
            if gradients:
                raise ValueError(f"{task}: frozen encoder received gradients")
        elif not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise ValueError(f"{task}: missing or non-finite gradients")

    groups = [0, 1, 2]
    samples = (collate([val[val.groups.index(group)]]) for group in groups)
    evaluate(model, samples, groups, depth, "cpu")
    print(f"{task}: {len(train)} train, {len(val)} val; gradients and three validation samples OK",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--encoder", choices=("dinov2", "lacd"), default="dinov2")
    parser.add_argument("--scalr", type=Path, default=Path(__file__).resolve().parents[1] / "experiments/ScaLR")
    args = parser.parse_args()
    sys.path.insert(0, str(args.scalr.resolve()))
    torch.set_num_threads(1)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(args.root), verbose=False)
    for task in RECIPES:
        check_task(nusc, task, args)


if __name__ == "__main__":
    main()
