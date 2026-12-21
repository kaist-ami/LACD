"""LA-CD with DINOv3 ViT-H+/16, using the patched ScaLR training loop."""

import argparse
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torchvision.transforms import Normalize
from v3_model import CHANNELS, REVISION, build_encoder, patch_grid

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
BACKBONE = "dinov3_vith16plus"


class ImageEncoder(nn.Module):
    def __init__(self, repo, weights):
        super().__init__()
        self.encoder = build_encoder(repo, weights)
        self.normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def forward(self, images):
        grid = patch_grid(self.encoder, self.normalize(images))
        return nn.functional.interpolate(grid, size=images.shape[-2:], mode="bilinear",
                                         align_corners=True)


def recipe(args, world_size):
    # Reuse the released 49+1 schedule and data splits, not the DINOv2 adapter.
    config = yaml.safe_load((EXPERIMENTS / "configs" / f"stage{args.stage}.yaml").read_text())
    config["image_backbone"]["images_encoder"] = BACKBONE
    config["point_backbone"]["nb_class"] = CHANNELS
    loader = config["dataloader"]
    if args.batch_size is not None:
        if args.max_steps is None and args.batch_size != loader["batch_size"]:
            raise ValueError("Only smoke runs can override the global batch size")
        loader["batch_size"] = args.batch_size
    if loader["batch_size"] < 1 or loader["batch_size"] % world_size:
        raise ValueError("Global batch size must be a positive multiple of the GPU count")
    loader["num_workers"] = args.workers
    config.update(seed=args.seed, fp16=args.fp16, world_size=world_size,
                  dinov3_revision=REVISION, max_steps=args.max_steps)
    return config


def checkpoint_id(path):
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def read_recipe(path, args, config):
    previous = yaml.safe_load(path.read_text())
    # Accept legacy paths only when they match the supplied inputs.
    for key in ("weights", "stage1"):
        source = getattr(args, key)
        if source is not None and previous.get(key) == str(source.resolve()):
            previous[key] = config[key]
    return previous


def prepare_run(args, config):
    if not args.path_dataset.is_dir() or not (args.metadata / (config["split"] + ".jsonl")).is_file():
        raise ValueError("Missing nuScenes data or generated training metadata")
    if not (args.dinov3_repo / "hubconf.py").is_file() or not args.weights.is_file():
        raise ValueError("Provide a local DINOv3 checkout and ViT-H+/16 weights")
    if args.stage1 and not args.stage1.is_file():
        raise ValueError("Missing Stage 1 checkpoint")
    config["weights"] = checkpoint_id(args.weights)
    config["stage1"] = checkpoint_id(args.stage1) if args.stage1 else None
    if args.stage1:
        previous = read_recipe(args.stage1.with_name("recipe.yaml"), args, config)
        identity = ("image_backbone", "point_backbone", "weights", "dinov3_revision")
        if previous["stage"] != 1 or any(
            previous.get(k) != config[k] for k in identity
        ):
            raise ValueError("Use the matching DINOv3 Stage 1 checkpoint and recipe")
        if args.max_steps is None and previous.get("max_steps") is not None:
            raise ValueError("A smoke checkpoint cannot be used for full Stage 2")
    path = args.log_path / "recipe.yaml"
    if args.restart:
        if not (args.log_path / "ckpt_last.pth").is_file() or read_recipe(path, args, config) != config:
            raise ValueError("Restart requires the original recipe and checkpoint")
    else:
        args.log_path.mkdir(parents=True, exist_ok=False)
        with path.open("x") as out:
            yaml.safe_dump(config, out)


def models(scalr, args, config):
    p = config["point_backbone"]
    point = scalr.Segmenter(input_channels=p["size_input"], feat_channels=p["nb_channels"],
                            nb_class=p["nb_class"], depth=p["depth"], grid_shape=p["grid_shape"],
                            layer_norm=p["layernorm"])
    if args.stage == 2:
        point.load_state_dict(scalr.load_stage1(args.stage1, smoke=args.max_steps is not None))
    image = ImageEncoder(args.dinov3_repo, args.weights)
    point.requires_grad_(args.stage == 1).train(args.stage == 1)
    image.requires_grad_(args.stage == 2).train(args.stage == 2)
    return point, image


def worker(rank, args, config):
    import distill as scalr

    world_size = config["world_size"]
    torch.cuda.set_device(rank)
    if args.distributed:
        torch.distributed.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{args.port}",
                                             rank=rank, world_size=world_size)
    runner = None
    try:
        random.seed(args.seed + rank)
        np.random.seed((args.seed + rank) % 2**32)
        torch.manual_seed(args.seed + rank)
        point, image = models(scalr, args, config)
        point.cuda(rank)
        image.cuda(rank)
        if args.distributed:
            point = nn.SyncBatchNorm.convert_sync_batchnorm(point)
            if args.stage == 1:
                point = DistributedDataParallel(point, device_ids=[rank])
            else:
                image = DistributedDataParallel(image, device_ids=[rank], find_unused_parameters=True)
        student = point if args.stage == 1 else image
        args.batch_size = config["dataloader"]["batch_size"] // world_size
        args.workers = (args.workers + world_size - 1) // world_size
        dataset = scalr.get_datasets(config, args)
        loader, sampler = scalr.get_dataloader(dataset, args)
        if not len(loader) or (args.max_steps is not None and args.max_steps > len(loader)):
            raise ValueError("The selected batch size and smoke steps must fit in one epoch")
        optimizer = scalr.get_optimizer(student.parameters(), config)
        runner = scalr.Distiller(
            point, image, loader, sampler, optimizer,
            scalr.get_scheduler(optimizer, config, len(loader)), config["dataloader"]["num_epochs"],
            str(args.log_path), rank, world_size, fp16=args.fp16,
            stage=args.stage, max_steps=args.max_steps,
        )
        if args.restart:
            runner.load_state()
        runner.train()
    finally:
        if runner is not None and runner.writer_train is not None:
            runner.writer_train.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(dataset="nuscenes")
    parser.add_argument("--scalr", type=Path, default=Path(__file__).resolve().parent / "ScaLR")
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--stage1", type=Path, help="Stage 1 checkpoint, required for Stage 2")
    parser.add_argument("--dinov3-repo", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Original ViT-H+/16 weights")
    parser.add_argument("--path_dataset", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--log_path", type=Path, required=True)
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--gpu", type=int, choices=[0], help="Use the first visible GPU (default)")
    devices.add_argument("--multiprocessing-distributed", dest="distributed", action="store_true",
                         help="Use all visible GPUs on this node")
    parser.add_argument("--port", type=int, default=4444)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--max-steps", type=int, help="Smoke test only; do not save full weights")
    parser.add_argument("--batch-size", type=int, help="Override the global batch size for smoke tests")
    args = parser.parse_args(argv)
    if (args.stage == 2) != bool(args.stage1):
        parser.error("Supply --stage1 for Stage 2 only")
    if args.max_steps is not None and (args.max_steps < 1 or args.restart):
        parser.error("--max-steps must be positive and cannot be combined with --restart")
    if args.workers < 0 or not 0 <= args.seed < 2**32 or not 0 < args.port < 65536:
        parser.error("Invalid worker count, seed or port")
    return args


def main():
    args = parse_args()
    if not (args.scalr / "distill.py").is_file():
        raise FileNotFoundError("Provide the ScaLR checkout patched with experiments/lacd.patch")
    sys.path.insert(0, str(args.scalr.resolve()))
    import distill as scalr

    if not hasattr(scalr, "load_stage1"):
        raise RuntimeError("Apply the current experiments/lacd.patch to a fresh ScaLR checkout")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    world_size = torch.cuda.device_count() if args.distributed else 1
    config = recipe(args, world_size)
    prepare_run(args, config)
    if args.distributed:
        torch.multiprocessing.spawn(worker, args=(args, config), nprocs=world_size)
    else:
        worker(0, args, config)


if __name__ == "__main__":
    main()
