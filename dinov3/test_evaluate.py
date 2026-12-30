"""CPU checks for DINOv3 evaluation without checkpoints or datasets."""
import io
import json
import sys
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
        self.grad_enabled = torch.is_grad_enabled()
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
        self.assertFalse(model.encoder.grad_enabled)
        pred.sum().backward()
        self.assertIsNone(model.encoder.scale.grad)
        self.assertTrue(model.head[0].weight.grad.abs().sum() > 0)
        with self.assertRaises(ValueError):
            model(x[:, :, :-1])

    def test_finetune_gradients(self):
        model = ev.Probe(ToyEncoder(), 1, finetune=True).train()
        self.assertFalse(model.encoder.training)
        x = torch.zeros(1, 3, *ev.SIZE)
        model(x).sum().backward()
        self.assertTrue(model.encoder.scale.grad.abs() > 0)
        self.assertTrue(model.head[0].weight.grad.abs().sum() > 0)
        with torch.no_grad():
            model(x)
        self.assertFalse(model.encoder.grad_enabled)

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
        for task in ev.RECIPES:
            data = dense_rows() if task == "nuimages-seg" else ProjectedRows(task == "nuscenes-depth")
            for finetune in (False, True):
                args = SimpleNamespace(seed=0, smoke=True, finetune=finetune, workers=0,
                                       nuimages=None, device="cpu")
                encoder, loss_for, tf32 = ToyEncoder(), ev.loss_for, []

                def loss(*values):
                    tf32.append(torch.backends.cuda.matmul.allow_tf32)
                    return loss_for(*values)

                with self.subTest(task=task, finetune=finetune), \
                        patch.object(ev, "datasets", return_value=(data, data)), \
                        patch.object(ev, "loss_for", loss), \
                        patch.object(torch.optim, "AdamW", wraps=torch.optim.AdamW) as adamw:
                    with redirect_stdout(io.StringIO()) as log:
                        ev.run(task, encoder, None, args)
                    self.assertIn("smoke check passed", log.getvalue())
                    self.assertEqual(encoder.scale.item() != 1, finetune)
                    trained = adamw.call_args.args[0]
                    self.assertEqual(len(trained), 3 if finetune else 2)
                    self.assertEqual(any(p is encoder.scale for p in trained), finetune)
                    lr = 2e-4 if finetune else ev.RECIPES[task][1]
                    self.assertEqual(adamw.call_args.kwargs, {"lr": lr, "weight_decay": 1e-4})
                    self.assertEqual(tf32, [finetune])
                    self.assertFalse(torch.backends.cuda.matmul.allow_tf32)

    def test_finetune_starts_each_task_from_the_given_encoder(self):
        encoder, starts = ToyEncoder(), []

        def run(task, copied, nusc, args):
            starts.append((task, copied.scale.item()))
            copied.scale.data += 1

        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "v1.0-trainval").mkdir()
            for name in ("v1.0-trainval/lidarseg.json", "weights.pth"):
                (root / name).touch()
            argv = ["evaluate.py", "--dinov3-repo", temp, "--weights", str(root / "weights.pth"),
                    "--nuscenes", temp, "--nuimages", temp, "--finetune", "--smoke", "--device", "cpu"]
            with patch.object(sys, "argv", argv), patch.object(ev, "build_encoder", return_value=encoder), \
                    patch.object(ev, "NuScenes"), patch.object(ev, "run", run):
                ev.main()
        self.assertEqual(starts, [(task, 1.0) for task in ev.RECIPES])
        self.assertEqual(encoder.scale.item(), 1)

    def test_results_never_overwrite(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            args = SimpleNamespace(seed=42, smoke=False, finetune=False, workers=0, nuimages=None,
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
                self.assertEqual((meta["protocol"], meta["lr"]), ("reconstructed-linear-probe", 5e-4))

                args.output, args.finetune = out / "finetune", True
                args.output.mkdir()
                ev.run("nuscenes-seg", ToyEncoder(), None, args)
                target = args.output / "nuscenes-seg"
                meta = json.loads((target / "scores.json").read_text())
                self.assertEqual((meta["protocol"], meta["lr"]), ("reconstructed-fine-tuning", 2e-4))
                ckpt = torch.load(target / "model.pt", map_location="cpu", weights_only=True)
                self.assertNotEqual(ckpt["model"]["encoder.scale"].item(), 1)
                ev.Probe(ToyEncoder(), 17, finetune=True).load_state_dict(ckpt["model"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
