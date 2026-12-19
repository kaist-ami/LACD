"""Check DINOv3 token selection and the native/Stage 2 file formats on CPU."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import v3_model as v3
from torch import nn


class TestAdapter(unittest.TestCase):
    def test_tokens(self):
        x = torch.arange(11.).view(1, 11, 1).expand(-1, -1, 1280).requires_grad_()
        enc = nn.Module()
        enc.n_storage_tokens = 4
        enc.forward_features = lambda images: {"x_prenorm": x}
        grid = v3.patch_grid(enc, torch.zeros(1, 3, 32, 48))
        torch.testing.assert_close(grid[0, 0], torch.arange(5., 11.).view(2, 3))
        grid.sum().backward()
        self.assertFalse(x.grad[:, :5].any())
        self.assertTrue(x.grad[:, 5:].all())
        with self.assertRaises(ValueError):
            v3.patch_grid(enc, torch.zeros(1, 3, 30, 48))
        with self.assertRaises(ValueError):
            v3.patch_grid(enc, torch.zeros(1, 3, 32, 32))

    def test_load(self):
        def tiny(pretrained):
            self.assertFalse(pretrained)
            return nn.Linear(2, 3)

        with TemporaryDirectory() as tmp, patch.object(v3, "_factory", return_value=tiny):
            path = Path(tmp) / "model.pt"
            raw = tiny(False).state_dict()
            torch.save(raw, path)
            torch.testing.assert_close(v3.build_encoder(".", path).state_dict(), raw)
            for prefix in ("encoder.", "module.encoder."):
                image = {prefix + k: v for k, v in raw.items()}
                torch.save({"epoch": 0, "model_image": image}, path)
                model = v3.build_encoder(".", path, distilled=True)
                torch.testing.assert_close(model.state_dict(), raw)
            for invalid in (
                {"epoch": 1, "model_image": image},
                {"epoch": 0, "model_image": image, "smoke_steps": 2},
                {"epoch": 0, "model_image": {**image, "bad": torch.ones(1)}},
                {"epoch": 0, "model_image": {"encoder.bias": torch.tensor([torch.nan])}},
            ):
                torch.save(invalid, path)
                with self.assertRaises(ValueError):
                    v3.build_encoder(".", path, distilled=True)
            torch.save(nn.Linear(1, 2).state_dict(), path)
            with self.assertRaises(RuntimeError):
                v3.build_encoder(".", path)


if __name__ == "__main__":
    unittest.main()
