"""LiDAR-Anchored Collaborative Distillation (LA-CD), with pluggable encoders."""

import torch
from torch import nn
from torch.nn import functional as F


class LACD(nn.Module):
    """Distill image features into LiDAR (1), then LiDAR into images (2).

    The image encoder returns [B, image_dim, h, w] and the LiDAR encoder
    returns [B, N, lidar_dim], in the point order used by the matches.
    Use day-clear pairs in stage 1 and all conditions in stage 2.
    """

    def __init__(self, image_encoder, lidar_encoder, image_dim, lidar_dim, stage=1):
        super().__init__()
        self.image_encoder = image_encoder
        self.lidar_encoder = lidar_encoder
        self.lidar_head = nn.Linear(lidar_dim, image_dim)
        self.set_stage(stage)

    def set_stage(self, stage):
        """Switch teachers without resetting weights. Rebuild the student optimizer."""
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        self.stage = stage
        self.zero_grad(set_to_none=True)
        self.image_encoder.requires_grad_(stage == 2)
        self.lidar_encoder.requires_grad_(stage == 1)
        self.lidar_head.requires_grad_(stage == 1)
        return self.train(self.training)

    def train(self, mode=True):
        """Keep the teacher in evaluation mode even when the student trains."""
        super().train(mode)
        if self.stage == 1:
            self.image_encoder.eval()
        else:
            self.lidar_encoder.eval()
            self.lidar_head.eval()
        return self

    def forward(self, images, points, matches, image_size=None):
        """Return the mean Euclidean distance between normalized feature pairs.

        Each encoder takes its corresponding input as a single argument.
        matches is an integer [M, 4] tensor of (batch, point, row, column).
        image_size is the (height, width) of the matched pixel grid; it
        defaults to the last two dimensions of the image tensor.
        """
        if matches.ndim != 2 or matches.shape[1] != 4 or not matches.shape[0]:
            raise ValueError("expected nonempty matches of shape [M, 4]")
        if matches.dtype not in (torch.int32, torch.int64):
            raise TypeError("matches must be int32 or int64")
        if image_size is None:
            image_size = images.shape[-2:]

        if self.stage == 1:
            with torch.no_grad():
                grid = self.image_encoder(images).detach()
            features = self.lidar_head(self.lidar_encoder(points))
        else:
            grid = self.image_encoder(images)
            with torch.no_grad():
                features = self.lidar_head(self.lidar_encoder(points))

        if grid.ndim != 4 or features.ndim != 3:
            raise ValueError("expected image [B, C, h, w] and LiDAR [B, N, D] features")
        if grid.shape[:2] != (features.shape[0], features.shape[2]):
            raise ValueError("image and projected LiDAR batch and channel sizes must match")
        limits = matches.new_tensor((*features.shape[:2], *image_size))
        if ((matches < 0) | (matches >= limits)).any():
            raise IndexError("match outside the batch, point set, or image")

        grid = F.interpolate(grid, size=image_size, mode="bilinear", align_corners=True)
        batch, point, row, col = matches.unbind(dim=1)
        pixels = F.normalize(grid[batch, :, row, col], dim=-1)
        lidar = F.normalize(features[batch, point], dim=-1)
        return torch.linalg.vector_norm(pixels - lidar, dim=-1).mean()
