"""CPU checks for the nuScenes readouts; no datasets or model downloads."""

import io
import math
import unittest

import torch
from readout import load_encoder, loss_for
from scores import _miou, evaluate
from torch import nn


def checkpoint(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    return buffer


class TestScores(unittest.TestCase):
    def test_checkpoints(self):
        backbone = nn.Linear(2, 1, bias=False)
        weights = torch.ones(1, 2)
        load_encoder(backbone, "dinov2", checkpoint({"weight": weights}))
        torch.testing.assert_close(backbone.weight, weights)
        for prefix in ("encoder.", "module.encoder."):
            stage = {"epoch": 0, "model_image": {prefix + "weight": -weights}}
            load_encoder(backbone, "lacd", checkpoint(stage))
            torch.testing.assert_close(backbone.weight, -weights)
        for invalid in (
            {**stage, "smoke_steps": 2},
            {**stage, "epoch": 1},
            {"epoch": 0, "model_point": {}},
            {"epoch": 0, "model_image": {"encoder.weight": weights * torch.nan}},
        ):
            with self.assertRaises(ValueError):
                load_encoder(backbone, "lacd", checkpoint(invalid))

    def test_losses(self):
        logits = torch.zeros(4, 3, requires_grad=True)
        loss = loss_for(logits, torch.tensor([1, 1, 2, 0]), False)
        self.assertAlmostEqual(loss.item(), math.log(3) + 2 / 3, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[-1].abs().sum().item(), 0)
        mse = loss_for(torch.tensor([4.0, 3.0]), torch.tensor([1.0, 2.0]), True)
        self.assertEqual(mse.item(), 5.0)

    def test_depth_pools_points(self):
        batch = {
            "input_I": torch.tensor([[[[3.0, 4.0]]], [[[6.0, 0.0]]], [[[14.0, 0.0]]]]),
            "depths": torch.tensor([2.0, 2.0, 2.0, 2.0]),
            "pairing_points": torch.arange(4),
            "pairing_images": torch.tensor([[0, 0, 0], [0, 0, 1], [1, 0, 0], [2, 0, 0]]),
            "len_batch": [2, 1, 1],
        }
        scores = evaluate(nn.Identity(), [batch], [0, 1, 2], True, "cpu")
        self.assertEqual(scores["points"], {"full": 4, "day-clear": 2, "day-rain": 1, "night": 1})
        self.assertAlmostEqual(scores["rmse"]["full"], math.sqrt((1 + 4 + 16 + 144) / 4))
        self.assertAlmostEqual(scores["rmse"]["night"], 12)
        with self.assertRaises(ValueError):
            evaluate(nn.Identity(), [batch], [0, 1, 1], True, "cpu")

    def test_empty_union(self):
        hist = torch.zeros(17, 17, dtype=torch.long)
        hist[1, 2] = 10
        self.assertEqual(_miou(hist), 100 * 14 / 16)
        hist[1, 3] = 1  # Only the previously empty class 3 changes IoU.
        self.assertEqual(_miou(hist), 100 * 13 / 16)

    def test_night_classes(self):
        hist = torch.eye(17, dtype=torch.long)
        hist[[3, 5, 9]] = 0
        # Three missed trucks still count against truck IoU in every case.
        for empty, misses in enumerate(([1, 1, 1], [2, 0, 1], [3, 0, 0])):
            hist[10, [3, 5, 9]] = torch.tensor(misses)
            self.assertEqual(_miou(hist), 100 * (12 + 1 / 4 + empty) / 16)
            self.assertAlmostEqual(_miou(hist, "night"), 100 * (12 + 1 / 4) / 13, places=4)

    def test_segmentation_void(self):
        logits = torch.zeros(3, 17, 1, 2)
        indices = [[0, 3], [1, 1], [3, 2]]
        for i, pair in enumerate(indices):
            for j, label in enumerate(pair):
                logits[i, label, 0, j] = 2
        logits[0, 1, 0, 0] = 1
        logits[2, 0, 0, 1] = 3
        batch = {
            "input_I": logits,
            "points_labels": torch.tensor([1, 0, 2, 1, 2, 2]),
            "pairing_points": torch.arange(6),
            "pairing_images": torch.tensor([[i, 0, j] for i in range(3) for j in range(2)]),
            "len_batch": [2, 2, 2],
        }
        scores = evaluate(nn.Identity(), [batch], [0, 1, 2], False, "cpu")
        self.assertEqual(scores["miou"]["day-clear"], 100)
        self.assertEqual(scores["diagnostic_allow_void"]["day-clear"], 100 * 15 / 16)
        self.assertEqual(scores["miou"]["day-rain"], 100 * (14 + 1 / 2) / 16)
        self.assertAlmostEqual(scores["miou"]["full"], 100 * (13 + 2 / 3 + 1 / 3) / 16, places=4)
        self.assertAlmostEqual(scores["miou"]["night"], 100 * (12 + 1 / 2) / 13, places=4)
        self.assertAlmostEqual(scores["diagnostic_allow_void"]["night"], 100 * 12 / 13, places=4)


if __name__ == "__main__":
    unittest.main()
