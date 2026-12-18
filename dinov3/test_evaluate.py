"""CPU checks for DINOv3 linear probes without checkpoints or datasets."""
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import evaluate as ev
import torch
from torch import nn
from torch.utils.data import DataLoader


class ToyEncoder(nn.Module):
    n_storage_tokens = 4

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward_features(self, x):
        values = x[:, :1].mean((2, 3), keepdim=False).unsqueeze(-1)
        tokens = (values * self.scale).expand(-1, 5 + 14 * 28, ev.CHANNELS)
        return {"x_prenorm": tokens}


class ProjectedRows:
    groups = (0, 1, 2)

    def __init__(self, depth):
        self.depth = depth

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        labels = torch.tensor([4.0, 3.0]) if self.depth else torch.tensor([1, 3])
        return (torch.zeros(1, 3, *ev.SIZE), torch.arange(2),
                torch.tensor([[0, 2, 1], [0, 6, 5]]), labels)


def dense_rows():
    image = torch.zeros(3, *ev.SIZE)
    labels = torch.zeros(*ev.SIZE, dtype=torch.long)
    labeled = labels.clone()
    labeled[1, 1:4] = 1
    return [(image, labels), (image, labeled)]


class TestDinoV3Probes(unittest.TestCase):
    def test_frozen_head_only(self):
        model = ev.Probe(ToyEncoder(), 1).train()
        self.assertFalse(model.encoder.training)
        x = torch.zeros(1, 3, *ev.SIZE)
        pred = model(x)
        self.assertEqual(pred.shape, (1, 1, *ev.SIZE))
        pred.sum().backward()
        self.assertIsNone(model.encoder.scale.grad)
        self.assertTrue(model.head[0].weight.grad.abs().sum() > 0)
        with self.assertRaises(ValueError):
            model(x[:, :, :-1])

    def test_dense_confusion(self):
        n = ev.nuim.NUM_CLASSES
        logits = torch.zeros(n, 1, n)
        labels = torch.arange(n).view(1, n)
        logits[labels, 0, labels] = 1
        logits[0, 0, 1] = 2  # Suppressed in primary validation only.
        bad = logits.clone()
        bad[2, 0, 1] = 3
        bad[1, 0, 0] = 2  # Ground-truth void never counts.
        scores = ev.score_pixels(nn.Identity(), DataLoader([(logits, labels), (bad, labels)]), "cpu")
        self.assertEqual(scores["labeled_pixels"], 2 * (n - 1))
        self.assertAlmostEqual(scores["miou"]["full"], 100 * (n - 3 + 0.5 + 2 / 3) / (n - 1), places=4)
        self.assertLess(scores["diagnostic_allow_void"]["full"], scores["miou"]["full"])
        for invalid in (torch.zeros_like(labels), labels + n):
            with self.assertRaises(ValueError):
                ev.score_pixels(nn.Identity(), DataLoader([(logits, invalid)]), "cpu")

    def test_smoke_all_tasks(self):
        args = SimpleNamespace(seed=0, smoke=True, workers=0, nuimages=None, device="cpu")
        for task in ev.RECIPES:
            data = dense_rows() if task == "nuimages-seg" else ProjectedRows(task == "nuscenes-depth")
            with self.subTest(task=task), patch.object(ev, "datasets", return_value=(data, data)):
                with redirect_stdout(io.StringIO()) as log:
                    ev.run(task, ToyEncoder(), None, args)
                self.assertIn("smoke check passed", log.getvalue())

    def test_results_never_overwrite(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            args = SimpleNamespace(seed=42, smoke=False, workers=0, nuimages=None,
                                   device="cpu", output=out, distilled=True)
            data = ProjectedRows(False)
            with patch.object(ev, "datasets", return_value=(data, data)), patch.object(ev, "EPOCHS", 1), \
                    patch.dict(ev.RECIPES, {"nuscenes-seg": (3, 5e-4, 17)}), redirect_stdout(io.StringIO()):
                ev.run("nuscenes-seg", ToyEncoder(), None, args)
                target = out / "nuscenes-seg"
                meta = json.loads((target / "scores.json").read_text())
                self.assertEqual(meta["encoder"], "dinov3+cd")
                self.assertIn("full", meta["miou"])
                ckpt = torch.load(target / "head.pt", map_location="cpu", weights_only=True)
                self.assertEqual(set(ckpt["head"]), {"0.weight", "0.bias"})
                with self.assertRaises(FileExistsError):
                    ev.run("nuscenes-seg", ToyEncoder(), None, args)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
