# LA-CD • two-stage nuScenes training

The [patch](lacd.patch) trains WaffleIron and DINOv2 in two stages using one
ScaLR checkout. It switches the teacher and student while retaining ScaLR's
calibrated matching, optimizer, scheduler and distributed training.

For DINOv3 ViT-H+/16, follow the [separate Table X instructions](../table_x/README.md).

## Setup

Run **from this directory** on Linux x86-64 with a CUDA 12.8-compatible driver.
The archived ScaLR Conda environment used PyTorch 1.11 and CUDA 11.3.
This [Conda recipe](environment.yml) instead targets the stack used for our
Blackwell checks (Python 3.11, PyTorch 2.8.0, torchvision 0.23.0, NumPy 1.26.4).
It installs the pinned WaffleIron revision and [training dependencies](requirements.txt).
It is a reconstruction, not an export of the original environment.
Both distillation stages use antialiased tensor resizing, matching torchvision
0.23. The older 0.12 recipe used a different default. The downstream evaluation
retains its original non-antialiased resizing.

```bash
conda env create -f environment.yml
conda activate lacd-train
python -m pip check
git clone https://github.com/valeoai/ScaLR.git
git -C ScaLR checkout --detach 044bde447a4b2f2a82d3bab9f05a1eae3dec3e46
git -C ScaLR apply --check ../lacd.patch
git -C ScaLR apply ../lacd.patch
python ScaLR/distill.py --help
```

Use a fresh clone and apply the patch once. Keep upstream notices and licenses
when using [ScaLR](https://github.com/valeoai/ScaLR),
[WaffleIron](https://github.com/valeoai/WaffleIron) and
[DINOv2](https://github.com/facebookresearch/dinov2). No weights or dataset
records are included. The first training launch retrieves official DINOv2
weights through ScaLR. To pre-cache them, put the corresponding unmodified
file (e.g. `dinov2_vitb14_pretrain.pth`) in `dinov2_weights/` before launch.

## Build training splits

Obtain [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) under
its terms. `DATA` should contain `v1.0-trainval/`, `maps/`, `samples/LIDAR_TOP/`
and the six `samples/CAM_*/` folders. Pretraining does not use lidarseg labels.
The [downstream segmentation evaluation](../evaluation/README.md) requires them.

```bash
export DATA=/path/to/nuscenes
export META="$PWD/metadata"
python prepare_nuscenes.py "$DATA" "$META"
```

If you link to existing metadata that includes `panoptic.json` or `lidarseg.json`, also link the corresponding label directories. The devkit checks them even when a task does not use those labels.

Run once with a new output directory. The generator uses the official
training scene list, sorts scene names, follows keyframes and saves local
JSONL files with image/LiDAR filenames, calibration and poses.
The counts below are keyframes, not camera images. One camera is sampled per
keyframe. Scene descriptions are matched case-insensitively.

| Config | Subset | Keyframes | Point augmentation |
|---|---|---:|---|
| `stage1.yaml` | Exclude “night” and “rain” | 19,685 | z rotation and random x/y flip |
| `stage1-day.yaml` | Exclude “night” only | 24,745 | None |
| `stage1-dry-day.yaml` | Exclude “night” and “rain” | 19,685 | None |
| `stage2.yaml` | Full train | 28,130 | None |

Use `stage1.yaml` for the [paper](https://arxiv.org/abs/2602.12524) recipe.
The two alternative Stage 1 configurations disable point augmentation.
Of the Stage 1 options, only `stage1-day.yaml` includes rainy daytime scenes. The exact mapping
between historical runs and published results remains unverified.

## Two-step smoke check (optional)

Use the same `DATA` and `META` as above. This exercises both training loops on
real nuScenes samples without launching the full schedule. Pick a fresh,
dedicated directory and one visible CUDA GPU:

```bash
export CHECK="$PWD/runs/smoke-small"
python ScaLR/distill.py --config configs/stage1.yaml --backbone small \
  --path_dataset "$DATA" --metadata "$META" --log_path "$CHECK/stage1" \
  --gpu 0 --batch-size 2 --workers 2 --max-steps 2 --seed 0
python ScaLR/distill.py --config configs/stage2.yaml --backbone small \
  --stage1 "$CHECK/stage1/ckpt_smoke.pth" --path_dataset "$DATA" --metadata "$META" \
  --log_path "$CHECK/stage2" --gpu 0 --batch-size 2 --workers 2 --max-steps 2 --seed 0
```

`--max-steps N` processes N batches of the first epoch, retaining the full
loader-based LR schedule (the first warmup step has zero LR). Choose at least
two batches to exercise a nonzero LR. Reduce `--batch-size` to 1 if needed;
`--workers 0` loads data in the main process. Smoke runs write only student
weights and a step marker in `ckpt_smoke.pth`. They cannot resume or supply a
Stage 1 anchor for full training.

## Train

Keep the same shell, working directory and backbone for both launches.
Wait for Stage 1 to finish: `ckpt_last.pth` is updated after **every** epoch.
Full Stage 2 requires the final Stage 1 weights (epoch 49, stored as index 48).
Example for two visible GPUs and ViT-B/14, matching the downstream evaluation:

```bash
export CUDA_VISIBLE_DEVICES=0,1
export ARCH=base
export RUN="$PWD/runs/vitb14-paper"
python ScaLR/distill.py --config configs/stage1.yaml --backbone "$ARCH" \
  --path_dataset "$DATA" --metadata "$META" --log_path "$RUN/stage1" \
  --multiprocessing-distributed --workers 4 --fp16 --seed 0

python ScaLR/distill.py --config configs/stage2.yaml --backbone "$ARCH" \
  --stage1 "$RUN/stage1/ckpt_last.pth" --path_dataset "$DATA" --metadata "$META" \
  --log_path "$RUN/stage2" --multiprocessing-distributed --workers 4 --fp16 --seed 0
```

- Set `ARCH` to `small`, `base`, `large` or `giant` for non-register DINOv2
  S/B/L/g models (384/768/1024/1536 channels). Use a distinct run directory for
  every backbone and split. The example seed and precision are choices, not
  verified historical flags. Only use locally generated or trusted checkpoints.
- Stage 1 freezes the pretrained image teacher and trains WaffleIron-768 plus
  its pointwise projection for 49 epochs. Stage 2 reloads the **entire**
  projected point model, freezes it and updates the image encoder for one epoch.
  Both use pre-normalization patch features, bilinear upsampling to 224×448
  with aligned corners, and mean unsquared L2 distances between normalized
  pixel/point pairs. There is no learned image head.
- Global batches are 8 and 32. AdamW uses weight decay 0.03. Warmup lasts
  3,500 and 140 iterations to peak learning rates 0.002 and 0.00002; the
  cosine schedule ends at 0.00001. For one GPU replace
  `--multiprocessing-distributed` with `--gpu 0`; check memory before doing so.
- Each stage writes `recipe.yaml`, TensorBoard data and `ckpt_last.pth`.
  To resume on the same GPU layout use the same arguments plus `--restart`.
  For evaluation use `$RUN/stage2/ckpt_last.pth`, key `model_image` with
  `module.encoder.` (distributed) or `encoder.` (single GPU) prefixes.
  Stage 1 uses `model_point`, not a downstream image encoder.

Next: [evaluate ViT-B/14 on nuScenes segmentation and depth](../evaluation/README.md).

## Validation and scope

We checked both stages on nuScenes with ViT-B/14 and WaffleIron-768 using
PyTorch 2.8.0+cu128 on RTX PRO 6000 Blackwell GPUs. A single GPU ran two
batches per stage in FP32. Two GPUs ran four batches per stage in distributed
mixed precision with global batches of 8 and 32. We checked that Stage 2
loaded the Stage 1 weights, student tensors were finite and the image weights
changed. For this two-GPU layout use two visible devices, `ARCH=base` and
`--workers 4` with the distributed commands above.

These are execution checks, not a full benchmark. The patch omits other
encoders, auxiliary heads and corruption ablations. Historical scene ordering,
seeds, CUDA software and the publication scores have not been verified.
