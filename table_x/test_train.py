"""Exercise both training directions and reject mismatched training inputs on CPU."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import train


def args_for(root, stage):
    args = ["--stage", str(stage), "--metadata", str(root), "--path_dataset", str(root),
            "--log_path", str(root / f"stage{stage}"), "--dinov3-repo", str(root),
            "--weights", str(root / "raw.pth")]
    if stage == 2:
        args.extend(["--stage1", str(root / "stage1" / "ckpt_last.pth")])
    return train.parse_args(args)


class TestTraining(unittest.TestCase):
    def test_direction_and_schedule(self):
        point = nn.Linear(2, 3)
        scalr = SimpleNamespace(Segmenter=lambda **kw: point,
                                load_stage1=lambda *a, **kw: point.state_dict())
        for stage, batch, epochs in [(1, 8, 49), (2, 32, 1)]:
            args = args_for(Path("."), stage)
            cfg = train.recipe(args, 2)
            self.assertEqual(cfg["point_backbone"]["nb_class"], 1280)
            self.assertEqual(cfg["dataloader"]["batch_size"], batch)
            self.assertEqual(cfg["dataloader"]["num_epochs"], epochs)
            with patch.object(train, "build_encoder", return_value=nn.Linear(2, 3)):
                lidar, image = train.models(scalr, args, cfg)
            for net, student in ((lidar, stage == 1), (image, stage == 2)):
                self.assertEqual(net.training, student)
                self.assertTrue(all(p.requires_grad == student for p in net.parameters()))
            with self.assertRaises(ValueError):
                train.recipe(args, 3)

    def test_smoke_rejected_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("hubconf.py", "raw.pth", "dry_day.jsonl", "all.jsonl"):
                (root / name).touch()
            one = args_for(root, 1)
            two = args_for(root, 2)
            one.max_steps = 2
            train.prepare_run(one, train.recipe(one, 1))
            with self.assertRaises(FileExistsError):
                train.prepare_run(one, train.recipe(one, 1))
            two.stage1.touch()
            with self.assertRaisesRegex(ValueError, "smoke"):
                train.prepare_run(two, train.recipe(two, 1))
            self.assertFalse(two.log_path.exists())


if __name__ == "__main__":
    unittest.main()
