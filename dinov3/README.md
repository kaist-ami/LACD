# DINOv3 ViT-H+/16

This reconstruction follows the [DINOv2 splits and schedule](../experiments/README.md).
The original settings may differ.

## Setup

Use Linux x86-64, Conda and a CUDA 12.8-compatible driver. Start at the repository root.

```bash
bash setup.sh dinov3
conda activate lacd-dinov3
cd dinov3
```

Download the [ViT-H+/16 LVD-1689M weights](https://github.com/facebookresearch/dinov3#pretrained-models)
(`.pth`), [nuScenes](../experiments/README.md#build-training-splits) and
[nuImages](https://www.nuscenes.org/nuimages) v1.0 train and val. Then set their paths.

```bash
export DATA=../data/nuscenes
export NUIM=../data/nuimages
export WEIGHTS=../weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth
export META=./metadata RUN=./runs/vith16plus
python ../experiments/prepare_nuscenes.py "$DATA" "$META"
```

## Train

The example uses two GPUs. One, four or eight also work.

```bash
export CUDA_VISIBLE_DEVICES=0,1
train_args=(--scalr ./ScaLR --dinov3-repo ./dinov3 --weights "$WEIGHTS"
            --path_dataset "$DATA" --metadata "$META" --seed 0 --fp16)
# Stage 1: image to LiDAR, 49 epochs
python train.py "${train_args[@]}" --stage 1 --multiprocessing-distributed \
  --workers 4 --log_path "$RUN/stage1"
# Stage 2: LiDAR to image, 1 epoch
python train.py "${train_args[@]}" --stage 2 --multiprocessing-distributed \
  --workers 4 --stage1 "$RUN/stage1/ckpt_last.pth" --log_path "$RUN/stage2"
```

## Evaluate

`--finetune` trains the encoder together with the linear head. Use it to compare
with the paper. It needs up to 58 GiB of GPU memory.

```bash
export CUDA_VISIBLE_DEVICES=0
eval_args=(--dinov3-repo ./dinov3 --nuscenes "$DATA" --nuimages "$NUIM" --seed 0 --finetune)
python evaluate.py "${eval_args[@]}" --weights "$WEIGHTS" --output "$RUN/base"
python evaluate.py "${eval_args[@]}" --distilled \
  --weights "$RUN/stage2/ckpt_last.pth" --output "$RUN/cd"
```

Scores are saved as `miou.full` or `rmse.full` in `<output>/<task>/scores.json`.

### Paper results

Single-run results from the paper.

| Task | Dataset | DINOv3 | + CD |
| --- | --- | ---: | ---: |
| Semantic segmentation<br>mIoU (%) ↑ | nuScenes | 64.5 | 65.4 |
| | nuImages | 83.7 | 84.2 |
| Monocular depth<br>RMSE (m) ↓ | nuScenes | 5.21 | 5.20 |

Follow the licenses of [DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md),
ScaLR, WaffleIron and the datasets.
