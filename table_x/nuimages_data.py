"""Dense nuImages readout from the official v1.0 keyframes and annotations."""

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from nuimages import NuImages
from nuimages.utils.utils import mask_decode, name_to_index_mapping
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, RandomResizedCrop
from torchvision.transforms.functional import resized_crop

SIZE = (224, 448)
SPLIT_SIZES = {"train": 67279, "val": 16445}
BATCH_SIZE = 24
LR = 0.005
IGNORE_INDEX = 0
CLASS_NAMES = (
    "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
    "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
)
NUM_CLASSES = len(CLASS_NAMES) + 1
# Official semantic IDs -> 11 scored classes, with 0 reserved for void.
LABELS = (
    0, 0, 7, 7, 7, 0, 7, 0, 0, 1, 0, 0, 8, 0, 2, 3,
    3, 4, 5, 0, 0, 6, 9, 10, 11, 0, 0, 0, 0, 0, 0, 0,
)


def _layers(db):
    """Index once, preserving the devkit's surface and object overlap order."""
    ids = name_to_index_mapping(db.category)
    labels = {row["token"]: LABELS[ids[row["name"]]] for row in db.category}
    layers = defaultdict(list)
    for table, sort_objects in ((db.surface_ann, False), (db.object_ann, True)):
        grouped = defaultdict(list)
        for ann in table:
            if ann["mask"] is not None:
                grouped[ann["sample_data_token"]].append(ann)
        for token, annotations in grouped.items():
            if sort_objects:
                annotations.sort(key=lambda ann: ann["token"])
            # Even void objects must overwrite any underlying road pixels.
            layers[token].extend((labels[a["category_token"]], a["mask"]) for a in annotations)
    return layers


class NuImagesFrames(Dataset):
    """All day and night keyframes in sample-table order; no cached masks needed."""

    def __init__(self, root, split):
        if split not in SPLIT_SIZES:
            raise ValueError("nuImages split must be train or val")
        self.train = split == "train"
        self.root = Path(root)
        db = NuImages(version=f"v1.0-{split}", dataroot=str(root), verbose=False)
        tokens = [s["key_camera_token"] for s in db.sample]
        if len(tokens) != SPLIT_SIZES[split] or len(set(tokens)) != len(tokens):
            raise ValueError(f"Expected {SPLIT_SIZES[split]} distinct nuImages {split} keyframes")
        paths = {s["token"]: s["filename"] for s in db.sample_data if s["is_key_frame"]}
        if set(paths) != set(tokens):
            raise ValueError("nuImages sample and sample_data keyframes do not match")
        layers = _layers(db)
        self.frames = [(paths[token], layers.get(token, ())) for token in tokens]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        filename, layers = self.frames[index]
        with Image.open(self.root / filename) as source:
            image = torch.from_numpy(np.asarray(source.convert("RGB")) / 255).permute(2, 0, 1)
        height, width = image.shape[1:]
        labels = np.zeros((height, width), dtype=np.uint8)
        for label, encoded in layers:
            mask = mask_decode(encoded)
            if mask.shape != labels.shape:
                raise ValueError(f"Mask and RGB dimensions differ for {filename}")
            labels[mask == 1] = label

        crop = (0, 0, height, width)
        if self.train:
            crop = RandomResizedCrop.get_params(image, (0.3, 1.0), (14 / 9, 17 / 9))
        image = resized_crop(image, *crop, SIZE, antialias=False).float()
        target = resized_crop(torch.from_numpy(labels)[None], *crop, SIZE, InterpolationMode.NEAREST)
        if self.train and random.random() < 0.5:
            image, target = image.flip(-1), target.flip(-1)
        return image, target[0].long()
