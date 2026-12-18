"""Project nuScenes lidarseg labels or camera-frame depth onto RGB keyframes."""
import random
from pathlib import Path

import numpy as np
import torch
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points
from nuscenes.utils.splits import create_splits_scenes
from PIL import Image
from pyquaternion import Quaternion
from torch.utils.data import Dataset
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms.functional import resized_crop

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
SIZE = (224, 448)
GROUPS = ("day-clear", "day-rain", "night")
# nuScenes lidarseg: raw ID -> 16 evaluation classes, with 0 reserved for void.
LABELS = np.array([
    0, 0, 7, 7, 7, 0, 7, 0, 0, 1, 0, 0, 8, 0, 2, 3,
    3, 4, 5, 0, 0, 6, 9, 10, 11, 12, 13, 14, 15, 0, 16, 0,
], dtype=np.int64)


def weather(description):
    text = description.lower()
    return 2 if "night" in text else int("rain" in text)


def frames(nusc, split, one_percent=False):
    names = set(create_splits_scenes()[split])
    scenes = [s for s in nusc.scene if s["name"] in names]
    if one_percent:
        if split != "train":
            raise ValueError("The label fraction applies only to training")
        # Select every 100th training scene in the devkit's original scene order.
        scenes = scenes[99::100]
    for scene in scenes:
        group = weather(scene["description"])
        token = scene["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            yield sample["data"], group
            token = sample["next"]


def transform(cloud, pose, inverse=False):
    rotation = Quaternion(pose["rotation"]).rotation_matrix
    translation = np.asarray(pose["translation"])
    if inverse:
        cloud.translate(-translation)
        cloud.rotate(rotation.T)
    else:
        cloud.rotate(rotation)
        cloud.translate(translation)


def project_camera(nusc, world, camera, height, width):
    cloud = LidarPointCloud(world.points.copy())
    transform(cloud, nusc.get("ego_pose", camera["ego_pose_token"]), inverse=True)
    sensor = nusc.get("calibrated_sensor", camera["calibrated_sensor_token"])
    transform(cloud, sensor, inverse=True)
    depth = cloud.points[2]
    x, y, _ = view_points(cloud.points[:3], np.asarray(sensor["camera_intrinsic"]), normalize=True)
    valid = (depth > 1) & (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
    pixels = np.column_stack((y[valid], x[valid])).round().astype(np.int64)
    return np.flatnonzero(valid), pixels, depth


def resize_pairs(image, ids, pixels, train):
    height, width = image.shape[-2:]
    if train and len(ids):
        for _ in range(256):
            top, left, h, w = RandomResizedCrop.get_params(image, (0.3, 1.0), (14 / 9, 17 / 9))
            coords = np.rint((pixels - (top, left)) * (SIZE[0] / h, SIZE[1] / w)).astype(np.int64)
            valid = ((coords >= 0) & (coords < SIZE)).all(axis=1)
            if valid.sum() > 1024 or valid.mean() > 0.75:
                ids, pixels = ids[valid], coords[valid]
                break
        else:
            raise RuntimeError("No valid crop after 256 attempts; check camera projections")
    else:
        top, left, h, w = 0, 0, height, width
        pixels = np.rint(pixels * (SIZE[0] / h, SIZE[1] / w)).astype(np.int64)
        pixels = np.clip(pixels, 0, np.array(SIZE) - 1)
    image = resized_crop(image, top, left, h, w, SIZE, antialias=False)
    return image, ids, pixels


class ProjectedFrames(Dataset):
    def __init__(self, nusc, split, depth, one_percent=False):
        if depth and one_percent:
            raise ValueError("Depth uses all training labels")
        self.nusc = nusc
        self.root = Path(nusc.dataroot)
        self.train = split == "train"
        self.depth = depth
        self.cameras = CAMERAS[:1] if depth else CAMERAS
        self.rows, self.groups = zip(*frames(nusc, split, one_percent))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        lidar = self.nusc.get("sample_data", row["LIDAR_TOP"])
        world = LidarPointCloud.from_file(str(self.root / lidar["filename"]))
        transform(world, self.nusc.get("calibrated_sensor", lidar["calibrated_sensor_token"]))
        transform(world, self.nusc.get("ego_pose", lidar["ego_pose_token"]))
        if not self.depth:
            label = self.nusc.get("lidarseg", row["LIDAR_TOP"])
            raw = np.fromfile(self.root / label["filename"], dtype=np.uint8)
            if len(raw) != world.points.shape[1]:
                raise ValueError("Mismatched LiDAR and lidarseg point counts")
            target = LABELS[raw]

        views = []
        for name in self.cameras:
            camera = self.nusc.get("sample_data", row[name])
            with Image.open(self.root / camera["filename"]) as source:
                rgb = torch.from_numpy(np.asarray(source.convert("RGB"), dtype=np.float32) / 255)
            ids, pixels, depth = project_camera(self.nusc, world, camera, *rgb.shape[:2])
            if self.depth:
                target = depth
            views.append(resize_pairs(rgb.permute(2, 0, 1), ids, pixels, self.train))

        images, indices, locations = [], [], []
        for i, (image, ids, pixels) in enumerate(views):
            if self.train and random.random() < 0.5:
                image = image.flip(2)
                pixels[:, 1] = SIZE[1] - 1 - pixels[:, 1]
            images.append(image)
            indices.append(ids)
            locations.append(np.column_stack((np.full(len(ids), i, dtype=np.int64), pixels)))
        return (torch.stack(images), torch.from_numpy(np.concatenate(indices)),
                torch.from_numpy(np.concatenate(locations)), torch.from_numpy(target))


def collate(rows):
    images, indices, locations, targets = zip(*rows)
    count, cameras = 0, 0
    for rgb, ids, pixels, target in rows:
        ids.add_(count)
        pixels[:, 0].add_(cameras)
        count += len(target)
        cameras += len(rgb)
    key = "depths" if targets[0].is_floating_point() else "points_labels"
    return {
        "input_I": torch.cat(images), "pairing_points": torch.cat(indices),
        "pairing_images": torch.cat(locations), key: torch.cat(targets),
        "len_batch": [len(ids) for ids in indices],
    }
