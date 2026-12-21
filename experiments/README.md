# DINOv2 training on nuScenes

## Setup

Use Linux x86-64, Git, Conda and a CUDA 12.8-compatible driver. From the repository root run `bash setup.sh` once. This creates [lacd-train](environment.yml) and applies the [LA-CD patch](lacd.patch) to a pinned [ScaLR](https://github.com/valeoai/ScaLR/tree/044bde447a4b2f2a82d3bab9f05a1eae3dec3e46) checkout. For DINOv3 use the [ViT-H+/16 guide](../dinov3/README.md).

## Build training splits

Place or link [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) at `data/nuscenes` in the repository, or set `DATA` from `experiments/`. Include metadata, maps, LiDAR keyframes and all six camera folders. No sweeps are needed. Install lidarseg for segmentation. Include the corresponding labels if your metadata contains `panoptic.json` or `lidarseg.json`.

```bash
conda activate lacd-train
cd experiments
export DATA="${DATA:-../data/nuscenes}"
export META=./metadata
export RUN=./runs/vitb14
python prepare_nuscenes.py "$DATA" "$META"
```

Generate the splits once. Each keyframe contributes one sampled camera view.

| Stage | Student | Training split | Epochs | Global batch |
| --- | --- | --- | ---: | ---: |
| [Image → LiDAR](configs/stage1.yaml) | WaffleIron-768 + projection | 19,685 clear daytime frames | 49 | 8 |
| [LiDAR → image](configs/stage2.yaml) | DINOv2 ViT-B/14 | All 28,130 frames | 1 | 32 |

## Train

Use Bash in `experiments/`. ScaLR downloads the official DINOv2 weights on first use. Alternatively, put the original `dinov2_vitb14_pretrain.pth` in `dinov2_weights/`.

```bash
export CUDA_VISIBLE_DEVICES=0,1
args=(--path_dataset "$DATA" --metadata "$META" --backbone base
      --multiprocessing-distributed --workers 4 --fp16 --seed 0)
python ScaLR/distill.py "${args[@]}" --config configs/stage1.yaml --log_path "$RUN/stage1"
python ScaLR/distill.py "${args[@]}" --config configs/stage2.yaml --log_path "$RUN/stage2" \
  --stage1 "$RUN/stage1/ckpt_last.pth"
```

- For one GPU replace `--multiprocessing-distributed` with `--gpu 0` if both batches fit in memory.
- Use a new run directory, or resume with `--restart` and the same configuration. Stage 2 identifies the final Stage 1 checkpoint (epoch index 48) by SHA-256; older recipes require the original path.
- Both directions minimize the mean Euclidean distance between normalized matched features. Stage 1 uses rotations and flips; Stage 2 freezes the entire point model, including its projection.

Next: [evaluate the original and distilled encoders](../evaluation/README.md) from `../evaluation`.

## Optional smoke test

After preparing the splits, test both stages on one GPU without writing full checkpoints.

```bash
check=(--path_dataset "$DATA" --metadata "$META" --backbone base --gpu 0
       --batch-size 2 --workers 2 --max-steps 2 --seed 0)
python ScaLR/distill.py "${check[@]}" --config configs/stage1.yaml --log_path runs/smoke/stage1
python ScaLR/distill.py "${check[@]}" --config configs/stage2.yaml --log_path runs/smoke/stage2 \
  --stage1 runs/smoke/stage1/ckpt_smoke.pth
```
