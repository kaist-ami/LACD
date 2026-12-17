# LA-CD • two-stage nuScenes training

This is the DINOv2 / WaffleIron training path extracted from our two ScaLR
experiment trees. The [patch](lacd.patch) applies both stages to one shared
upstream checkout. It keeps ScaLR's calibrated matching, distiller, optimizer,
scheduler and distributed training, and selects which network learns. It does
not use the small illustrative module in the repository root.

## Setup

Run the following **from this directory**, in a fresh Linux environment with
Python 3.11, Git and CUDA. The suggested versions below are a portable setup,
not a recovered environment lock. Install a matching PyTorch / torchvision
build for your driver; for example:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
git clone https://github.com/valeoai/WaffleIron.git
git -C WaffleIron checkout --detach 10d44461d7b51580a1ac786069aede166c42cd25
python -m pip install -e WaffleIron
git clone https://github.com/valeoai/ScaLR.git
git -C ScaLR checkout --detach 044bde447a4b2f2a82d3bab9f05a1eae3dec3e46
git -C ScaLR apply --check ../lacd.patch
git -C ScaLR apply ../lacd.patch
python ScaLR/distill.py --help
```

Use fresh clones and apply the patch once. The two original ScaLR base
revisions differ only in their README. Keep upstream notices and licenses
when using [ScaLR](https://github.com/valeoai/ScaLR),
[WaffleIron](https://github.com/valeoai/WaffleIron) and
[DINOv2](https://github.com/facebookresearch/dinov2). No weights or dataset
records are included. The first training launch retrieves official DINOv2
weights through ScaLR. To pre-cache them, put the corresponding unmodified
file (e.g. `dinov2_vitl14_pretrain.pth`) in `dinov2_weights/` before launch.

## Build training splits

Obtain [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) under
its terms. `DATA` should contain `v1.0-trainval/`, `maps/`, `samples/LIDAR_TOP/`
and the six `samples/CAM_*/` folders. No lidarseg annotations are required.

```bash
export DATA=/path/to/nuscenes
export META="$PWD/metadata"
python prepare_nuscenes.py "$DATA" "$META"
```

Run once with a new output directory. The generator uses the official
training scene list, sorts scene names, follows keyframes and saves local
JSONL files with image/LiDAR filenames, calibration and poses. It replaces
the private NumPy tables, not the underlying sensors or projection code.
The counts below are keyframes, not camera images. One camera is sampled per
keyframe. Scene descriptions are matched case-insensitively.

| Config | Subset | Keyframes | Point augmentation |
|---|---|---:|---|
| `stage1.yaml` | Exclude “night” and “rain” | 19,685 | z rotation and random x/y flip |
| `stage1-day.yaml` | Exclude “night” only | 24,745 | None |
| `stage1-dry-day.yaml` | Exclude “night” and “rain” | 19,685 | None |
| `stage2.yaml` | Full train | 28,130 | None |

**Which Stage 1?** The first row follows the [paper](https://arxiv.org/abs/2602.12524)
description. The last saved training source had point augmentations disabled.
The other two Stage 1 configurations reflect that source and the separately
named day and dry-day experiments. Historical day runs include rainy daytime
scenes. They must not be described as day-clear. We could not trace every
table entry to a unique archived launch configuration; these are explicit
reconstruction choices, not a claim of exact metric replication.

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
Stage 1 anchor for full training. Never report smoke losses as benchmark results.

## Train

Keep the same shell, working directory and backbone for both launches.
Example for four visible GPUs and ViT-L/14:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export ARCH=large
export RUN="$PWD/runs/vitl14-paper"
python ScaLR/distill.py --config configs/stage1.yaml --backbone "$ARCH" \
  --path_dataset "$DATA" --metadata "$META" --log_path "$RUN/stage1" \
  --multiprocessing-distributed --fp16 --seed 0

python ScaLR/distill.py --config configs/stage2.yaml --backbone "$ARCH" \
  --stage1 "$RUN/stage1/ckpt_last.pth" --path_dataset "$DATA" --metadata "$META" \
  --log_path "$RUN/stage2" --multiprocessing-distributed --fp16 --seed 0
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
