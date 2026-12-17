"""Generate LA-CD's train-only pose and calibration tables from local nuScenes."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK",
           "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
COUNTS = {"all": 28130, "day": 24745, "dry_day": 19685}


def subsets(description):
    """The archived day split includes rainy daytime scenes."""
    description = description.lower()
    yield "all"
    if "night" not in description:
        yield "day"
        if "rain" not in description:
            yield "dry_day"


def frame_record(nusc, sample):
    frame = {}
    for sensor in ("LIDAR_TOP", *CAMERAS):
        data = nusc.get("sample_data", sample["data"][sensor])
        pose = nusc.get("ego_pose", data["ego_pose_token"])
        calibration = nusc.get("calibrated_sensor", data["calibrated_sensor_token"])
        frame["point" if sensor == "LIDAR_TOP" else sensor] = {
            "filename": data["filename"],
            "poserecord": {k: pose[k] for k in ("rotation", "translation")},
            "cs_record": {k: calibration[k] for k in ("rotation", "translation", "camera_intrinsic")},
        }
    return frame


def write_splits(nusc, train, output):
    scenes = {s["name"]: s for s in nusc.scene}
    counts = dict.fromkeys(COUNTS, 0)
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        streams = {
            key: stack.enter_context((output / f"{key}.jsonl").open("x", encoding="utf-8"))
            for key in counts
        }
        for name in sorted(train):
            scene = scenes[name]
            token = scene["first_sample_token"]
            while token:
                sample = nusc.get("sample", token)
                line = json.dumps(frame_record(nusc, sample), separators=(",", ":"))
                for key in subsets(scene["description"]):
                    print(line, file=streams[key])
                    counts[key] += 1
                token = sample["next"]
    if counts != COUNTS:
        raise ValueError(f"Unexpected keyframe counts: {counts}, expected {COUNTS}")
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="nuScenes root containing v1.0-trainval/")
    parser.add_argument("output", type=Path, help="New directory for local JSONL files")
    args = parser.parse_args()
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes

    write_splits(NuScenes(version="v1.0-trainval", dataroot=args.root),
                 create_splits_scenes()["train"], args.output)
