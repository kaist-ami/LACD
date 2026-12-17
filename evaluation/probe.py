"""Train or evaluate the frozen ViT-B/14 Cityscapes linear probe."""

import argparse
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn


def load_encoder(encoder, path, *, baseline=False):
    """Load either a raw DINOv2 state dict or the image side of LA-CD stage 2."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError("Expected a checkpoint dictionary")
    if not baseline:
        if state.get("smoke_steps") is not None:
            raise ValueError("Use the completed stage-2 ckpt_last.pth, not a smoke checkpoint")
        image = state.get("model_image")
        if not isinstance(image, Mapping) or not image:
            raise ValueError("Expected a stage-2 checkpoint containing model_image")
        state = {}
        for name, tensor in image.items():
            key = name.removeprefix("module.")
            if not key.startswith("encoder."):
                raise ValueError(f"Unexpected image parameter: {name}")
            key = key.removeprefix("encoder.")
            if key in state:
                raise ValueError(f"Duplicate encoder parameter: {key}")
            state[key] = tensor
    encoder.load_state_dict(state, strict=True)


class FrozenViTB14(nn.Module):
    """Wrap the encoder so framework initialization cannot reset its weights."""

    def __init__(self, checkpoint, baseline):
        super().__init__()
        from dinov2.models.vision_transformer import vit_base

        self.encoder = vit_base(
            img_size=518, patch_size=14, init_values=1.0, block_chunks=0,
            num_register_tokens=0, interpolate_antialias=False, interpolate_offset=0.1,
        )
        if checkpoint is not None:
            load_encoder(self.encoder, checkpoint, baseline=baseline)
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, images):
        return self.encoder.get_intermediate_layers(
            images, n=[8, 9, 10, 11], reshape=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "test"])
    parser.add_argument("checkpoint", type=Path,
                        help="train: stage-2 or baseline weights; test: full probe checkpoint")
    parser.add_argument("--baseline", action="store_true",
                        help="train with raw pretrained DINOv2 weights instead of LA-CD")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, help="override training batch size")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.action == "test" and (args.baseline or args.batch_size is not None):
        parser.error("--baseline and --batch-size apply only to training")
    if not args.checkpoint.is_file():
        parser.error(f"No checkpoint at {args.checkpoint}")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")

    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmseg.models.decode_heads.decode_head import BaseDecodeHead
    from mmseg.registry import MODELS
    from mmseg.utils import register_all_modules

    register_all_modules()
    MODELS.register_module(module=FrozenViTB14)

    @MODELS.register_module()
    class LastBlockBNHead(BaseDecodeHead):
        """DINOv2 BNHead specialized to one feature map (last block)."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.bn = nn.SyncBatchNorm(self.in_channels)

        def forward(self, inputs):
            return self.cls_seg(self.bn(self._transform_inputs(inputs)))

    cfg = Config.fromfile(str(Path(__file__).with_name("cityscapes.py")))
    cfg.work_dir = str(args.work_dir)
    cfg.randomness = dict(seed=args.seed)
    cfg.data_root = str(args.data_root)
    for loader in (cfg.train_dataloader, cfg.val_dataloader, cfg.test_dataloader):
        loader.dataset.data_root = cfg.data_root

    if args.action == "train":
        cfg.model.backbone.update(checkpoint=str(args.checkpoint), baseline=args.baseline)
        if args.batch_size:
            cfg.train_dataloader.batch_size = args.batch_size
        Runner.from_cfg(cfg).train()
    else:
        # MMEngine otherwise only warns about missing or unexpected parameters,
        # which can silently evaluate an untrained head on a stage-2 checkpoint.
        runner = Runner.from_cfg(cfg)
        runner.load_checkpoint(str(args.checkpoint), strict=True)
        runner.test()


if __name__ == "__main__":
    main()
