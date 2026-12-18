"""CPU checks against the official devkit using synthetic nuImages tables."""

import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from nuimages import NuImages
from nuimages_data import (
    CLASS_NAMES,
    IGNORE_INDEX,
    LABELS,
    NUM_CLASSES,
    SPLIT_SIZES,
    NuImagesFrames,
)
from PIL import Image
from pycocotools.mask import encode
from torch.utils.data import DataLoader


def annotation(token, category, columns):
    mask = None
    if columns is not None:
        pixels = np.zeros((4, 8), dtype=np.uint8, order="F")
        pixels[:, columns] = 1
        mask = encode(pixels)
        mask["counts"] = base64.b64encode(mask["counts"]).decode("ascii")
    return {"token": token, "category_token": str(category), "sample_data_token": "key", "mask": mask}


def write_split(root, split):
    version = root / f"v1.0-{split}"
    version.mkdir()
    categories = [{"name": f"object.{i:02}", "token": str(i)} for i in range(1, 24)]
    categories.extend([{"name": "flat.driveable_surface", "token": "24"},
                       {"name": "vehicle.ego", "token": "31"}])
    tables = {
        "category": categories,
        "sample": [{"key_camera_token": "key"}, {"key_camera_token": "empty"}],
        "sample_data": [
            {"token": "empty", "filename": "samples/frame.png", "is_key_frame": True},
            {"token": "sweep", "filename": "sweeps/unused.png", "is_key_frame": False},
            {"token": "key", "filename": "samples/frame.png", "is_key_frame": True},
        ],
        "surface_ann": [annotation("road", 24, slice(None))],
        "object_ann": [
            annotation("b", 17, slice(3, 6)),
            annotation("a", 9, slice(1, 5)),
            annotation("c", 1, slice(5, 7)),
            annotation("d", 23, None),
        ],
    }
    for table, rows in tables.items():
        (version / f"{table}.json").write_text(json.dumps(rows))


class TestNuImages(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "samples").mkdir()
        rgb = np.zeros((4, 8, 3), dtype=np.uint8)
        rgb[:, :3, 0] = 255
        Image.fromarray(rgb).save(self.root / "samples/frame.png")
        for split in ("train", "val"):
            write_split(self.root, split)

    def test_label_space(self):
        self.assertEqual(IGNORE_INDEX, 0)
        self.assertEqual(NUM_CLASSES, 12)
        self.assertEqual(len(CLASS_NAMES), 11)
        self.assertEqual(len(LABELS), 32)
        self.assertEqual(
            {i: label for i, label in enumerate(LABELS) if label},
            {2: 7, 3: 7, 4: 7, 6: 7, 9: 1, 12: 8, 14: 2, 15: 3, 16: 3,
             17: 4, 18: 5, 21: 6, 22: 9, 23: 10, 24: 11},
        )

    def test_split_checks(self):
        with self.assertRaises(ValueError):
            NuImagesFrames(self.root, "test")
        with self.assertRaisesRegex(ValueError, "distinct"):
            NuImagesFrames(self.root, "train")

    @patch.dict(SPLIT_SIZES, val=2)
    def test_devkit_equivalence_and_collation(self):
        dataset = NuImagesFrames(self.root, "val")
        images, masks = next(iter(DataLoader(dataset, batch_size=2)))
        self.assertEqual(images.shape, (2, 3, 224, 448))
        self.assertEqual(images.dtype, torch.float32)
        self.assertEqual((images.min().item(), images.max().item()), (0, 1))
        self.assertEqual(masks.shape, (2, 224, 448))
        self.assertEqual(masks.dtype, torch.int64)
        self.assertFalse(masks[1].any())
        db = NuImages(version="v1.0-val", dataroot=str(self.root))
        # The devkit reads the image size but leaves the file handle open.
        with (
            Image.open(self.root / "samples/frame.png") as frame,
            patch("nuimages.nuimages.Image.open", return_value=frame),
        ):
            official, _ = db.get_segmentation("key")
        expected = np.asarray(LABELS)[official].repeat(56, axis=0).repeat(56, axis=1)
        np.testing.assert_array_equal(masks[0].numpy(), expected)

    @patch.dict(SPLIT_SIZES, train=2)
    @patch("nuimages_data.random.random", return_value=0.1)
    @patch("nuimages_data.RandomResizedCrop.get_params", return_value=(1, 1, 2, 4))
    def test_shared_crop_and_flip(self, crop, flip):
        image, mask = NuImagesFrames(self.root, "train")[0]
        self.assertEqual(crop.call_args.args[1:], ((0.3, 1.0), (14 / 9, 17 / 9)))
        flip.assert_called_once()
        self.assertEqual(image[0, 0, [0, -1]].tolist(), [0, 1])
        self.assertEqual(mask[0, [0, -1]].tolist(), [4, 1])


if __name__ == "__main__":
    unittest.main()
