"""ViT-B/14 linear heads for nuScenes segmentation and monocular depth."""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import Normalize


def load_encoder(backbone, encoder, checkpoint):
    """Accept raw DINOv2 weights or the image student after one full Stage 2 epoch."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not state or "smoke_steps" in state:
        raise ValueError("Expected a full checkpoint, not a smoke run")
    if encoder == "lacd":
        image = state.get("model_image")
        if state.get("epoch") != 0 or not isinstance(image, Mapping) or not image:
            raise ValueError("Expected the completed one-epoch Stage 2 image checkpoint")
        prefix = "module.encoder." if next(iter(image)).startswith("module.") else "encoder."
        if not all(k.startswith(prefix) for k in image):
            raise ValueError("Unexpected or mixed Stage 2 parameter prefixes")
        state = {k[len(prefix):]: tensor for k, tensor in image.items()}
    elif encoder != "dinov2":
        raise ValueError(f"Unknown encoder: {encoder}")
    for key, tensor in state.items():
        if not torch.is_tensor(tensor) or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid encoder tensor: {key}")
    backbone.load_state_dict(state, strict=True)


class Readout(nn.Module):
    def __init__(self, encoder, task, checkpoint):
        super().__init__()
        from models.dinov2_vision_transformer import dinov2_vitb14

        if task not in ("seg-lp", "seg-ft", "depth-lp", "depth-ft"):
            raise ValueError(f"Unknown task: {task}")
        self.normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.encoder = dinov2_vitb14(patch_size=14, pretrained=False)
        load_encoder(self.encoder, encoder, checkpoint)
        self.frozen = task.endswith("-lp")
        if self.frozen:
            self.encoder.requires_grad_(False).eval()
        channels = 17 if task.startswith("seg") else 1
        self.decoder = nn.Sequential(
            nn.Conv2d(768, channels, kernel_size=1),
            nn.Upsample(scale_factor=14, mode="bilinear", align_corners=True),
        )

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def forward(self, images):
        if images.shape[-2:] != (224, 448):
            raise ValueError("Expected 224x448 images")
        features = self.encoder.forward_get_last_n(self.normalize(images))
        patches = features["x_pre_norm"][0][:, 1:]  # Drop the CLS token.
        return self.decoder(patches.transpose(1, 2).reshape(len(images), 768, 16, 32))


def project(model, batch, depth, device):
    """Align dense predictions with sparse LiDAR targets at (camera, row, column)."""
    images = batch["input_I"].to(device, non_blocking=True)
    points = batch["pairing_points"].to(device, non_blocking=True)
    pixels = batch["pairing_images"].to(device, non_blocking=True).long()
    targets = batch["depths" if depth else "points_labels"].to(device, non_blocking=True)
    camera, row, column = pixels.unbind(dim=1)
    predicted = model(images).permute(0, 2, 3, 1)[camera, row, column]
    return (predicted.squeeze(1) if depth else predicted), targets[points]


def _lovasz_present(probabilities, labels):
    """Lovász-Softmax (Berman et al., CVPR 2018), averaged over present classes."""
    losses = []
    for c in labels.unique().tolist():
        positive = (labels == c).float()
        errors, order = (positive - probabilities[:, c]).abs().sort(descending=True)
        ranked = positive[order]
        total = positive.sum()
        # IoU loss after each successive mistake in descending error order.
        remaining = total - ranked.cumsum(0)
        union = total + (1 - ranked).cumsum(0)
        curve = 1 - remaining / union
        increments = torch.diff(curve, prepend=curve.new_zeros(1))
        losses.append(errors.dot(increments))
    return sum(losses) / len(losses)


def loss_for(pred, y, depth):
    if depth:
        return F.mse_loss(pred, y)
    valid = y != 0
    logits, labels = pred[valid], y[valid]
    if not labels.numel():
        raise ValueError("No labeled points in the segmentation batch")
    return F.cross_entropy(logits, labels) + _lovasz_present(logits.softmax(1), labels)
