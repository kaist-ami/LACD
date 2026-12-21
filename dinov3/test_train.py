"""Exercise both training directions and reject mismatched training inputs on CPU."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import train
import yaml
from torch import nn


def args_for(root, stage):
    args = ["--stage", str(stage), "--metadata", str(root), "--path_dataset", str(root),
            "--log_path", str(root / f"stage{stage}"), "--dinov3-repo", str(root),
            "--weights", str(root / "raw.pth")]
    if stage == 2:
        args.extend(["--stage1", str(root / "stage1" / "ckpt_last.pth")])
    return train.parse_args(args)


class TestTraining(unittest.TestCase):
    def test_portable_recipes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "first"
            root.mkdir()
            for name in ("hubconf.py", "raw.pth", "dry_day.jsonl", "all.jsonl"):
                (root / name).touch()
            for stage in (1, 2):
                args = args_for(root, stage)
                train.prepare_run(args, train.recipe(args, 1))
                (args.log_path / "ckpt_last.pth").write_bytes(b"student")
                text = (args.log_path / "recipe.yaml").read_text()
                self.assertNotIn(str(root.resolve()), text)
                self.assertIn("sha256:", text)

            root = root.rename(root.with_name("moved"))
            for stage in (1, 2):
                args = args_for(root, stage)
                args.restart = True
                train.prepare_run(args, train.recipe(args, 1))
            args.stage1.write_bytes(b"different student")
            with self.assertRaisesRegex(ValueError, "Restart"):
                train.prepare_run(args, train.recipe(args, 1))
            args.weights.write_bytes(b"different teacher")
            with self.assertRaisesRegex(ValueError, "matching"):
                train.prepare_run(args, train.recipe(args, 1))

    def test_legacy_recipe(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("hubconf.py", "raw.pth", "dry_day.jsonl", "all.jsonl"):
                (root / name).touch()
            for stage in (1, 2):
                args = args_for(root, stage)
                args.log_path.mkdir()
                (args.log_path / "ckpt_last.pth").touch()
                old = dict(train.recipe(args, 1), weights=str(args.weights.resolve()),
                           stage1=str(args.stage1.resolve()) if args.stage1 else None)
                path = args.log_path / "recipe.yaml"
                path.write_text(yaml.safe_dump(old))
                args.restart = True
                train.prepare_run(args, train.recipe(args, 1))
                self.assertEqual(yaml.safe_load(path.read_text()), old)
            args.weights = args.weights.rename(root / "other.pth")
            with self.assertRaises(ValueError):
                train.prepare_run(args, train.recipe(args, 1))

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
