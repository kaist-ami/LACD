"""Local-only DINOv3 ViT-H+/16 adapter for the Table X reconstruction."""

from collections.abc import Mapping
from pathlib import Path
import subprocess
import sys

import torch


REVISION = "ffb4bb89c6558ca3244655c25a3955d01788b732"
CHANNELS = 1280
PATCH_SIZE = 16


def _factory(repo):
    root = Path(repo).resolve()
    if not (root / "dinov3/hub/backbones.py").is_file():
        raise ValueError("Pass the local facebookresearch/dinov3 checkout")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if head != REVISION:
        raise ValueError(f"Expected DINOv3 {REVISION}, got {head}")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "dinov3"], cwd=root, check=True)
    sys.path.insert(0, str(root))
    try:
        from dinov3.hub import backbones
    finally:
        sys.path.pop(0)
    if Path(backbones.__file__).resolve() != root / "dinov3/hub/backbones.py":
        raise RuntimeError("Another copy of DINOv3 is already imported")
    return backbones.dinov3_vith16plus


def _encoder_state(state, distilled):
    if not isinstance(state, Mapping) or not state or "smoke_steps" in state:
        raise ValueError("Expected a nonempty, full checkpoint")
    if distilled:
        image = state.get("model_image")
        if state.get("epoch") != 0 or not isinstance(image, Mapping) or not image:
            raise ValueError("Expected a completed one-epoch Stage 2 checkpoint")
        prefix = "module.encoder." if next(iter(image)).startswith("module.") else "encoder."
        if not all(k.startswith(prefix) for k in image):
            raise ValueError("Unexpected or mixed Stage 2 image parameter prefixes")
        state = {key[len(prefix):]: value for key, value in image.items()}
    for key, value in state.items():
        if not torch.is_tensor(value) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid encoder tensor: {key}")
    return state


def build_encoder(repo, weights, *, distilled=False):
    """Load native Meta .pth weights or the image student, never a remote fallback."""
    factory = _factory(repo)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    params = _encoder_state(state, distilled)
    model = factory(pretrained=False)
    model.load_state_dict(params, strict=True)
    return model


def patch_grid(encoder, normalized_images):
    """Return only the pre-LayerNorm patch tokens in NCHW order."""
    batch, _, h, w = normalized_images.shape
    if h % PATCH_SIZE or w % PATCH_SIZE:
        raise ValueError("Image dimensions must be multiples of 16")
    rows, cols = h // PATCH_SIZE, w // PATCH_SIZE
    tokens = encoder.forward_features(normalized_images)["x_prenorm"]
    # The Meta H+ output includes one CLS and four storage tokens.
    patches = tokens[:, 1 + encoder.n_storage_tokens:]
    if patches.shape != (batch, rows * cols, CHANNELS):
        raise ValueError(f"Unexpected ViT-H+/16 patch shape {tuple(patches.shape)}")
    return patches.transpose(1, 2).reshape(batch, CHANNELS, rows, cols)
