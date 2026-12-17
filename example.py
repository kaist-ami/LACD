"""Run one synthetic optimizer step per LA-CD stage on CPU."""

import torch
from torch import nn

from lacd import LACD


def main():
    torch.manual_seed(0)
    image_encoder = nn.Conv2d(3, 8, kernel_size=2, stride=2)
    lidar_encoder = nn.Linear(3, 6)
    model = LACD(image_encoder, lidar_encoder, image_dim=8, lidar_dim=6)

    # Sample 0 stands in for day-clear data; sample 1 for adverse conditions.
    images = torch.randn(2, 3, 8, 12)
    points = torch.randn(2, 4, 3)
    matches = torch.tensor([  # batch, point, row, column
        [0, 0, 2, 5], [0, 3, 7, 10], [1, 1, 4, 6], [1, 2, 0, 3]
    ])

    for stage in (1, 2):
        model.set_stage(stage).train()
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}

        optimizer.zero_grad()
        pairs = matches[matches[:, 0] < stage]
        loss = model(images[:stage], points[:stage], pairs)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()

        # Only the student should change; the LiDAR head stays with its encoder.
        changed = {
            name.split(".")[0] for name, p in model.named_parameters()
            if not torch.equal(p, before[name])
        }
        expected = {"lidar_encoder", "lidar_head"} if stage == 1 else {"image_encoder"}
        assert changed == expected, (changed, expected)
        print(f"Stage {stage}: loss={loss.item():.4f}, updated {', '.join(sorted(changed))}")


if __name__ == "__main__":
    main()
