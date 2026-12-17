"""CPU-only checks for the checkpoint adapter. No MMEngine or data needed."""

import io
import unittest

import torch
from torch import nn

from probe import load_encoder


def serialize(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    return buffer


class CheckpointTest(unittest.TestCase):
    def test_encoder_values(self):
        original = nn.Linear(3, 2)
        for prefix in ("", "encoder.", "module.encoder."):
            with self.subTest(prefix=prefix):
                weights = {prefix + k: v for k, v in original.state_dict().items()}
                state = {"model_image": weights, "epoch": 1} if prefix else weights
                restored = nn.Linear(3, 2)
                load_encoder(restored, serialize(state), baseline=not prefix)
                torch.testing.assert_close(restored.state_dict(), original.state_dict())

    def test_wrong_checkpoint(self):
        with self.assertRaises(ValueError):
            load_encoder(nn.Linear(3, 2), serialize({"model_point": {}}))
        with self.assertRaisesRegex(ValueError, "smoke"):
            load_encoder(nn.Linear(3, 2), serialize({
                "model_image": {"encoder.weight": torch.ones(2, 3)},
                "smoke_steps": 1,
            }))
        with self.assertRaises(RuntimeError):
            load_encoder(nn.Linear(3, 2), serialize({"model_image": {
                "encoder.weight": torch.ones(1, 1)
            }}))


if __name__ == "__main__":
    unittest.main()
