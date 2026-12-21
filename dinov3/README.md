# DINOv3 ViT-H+/16 training and evaluation

Compare frozen DINOv3 features before and after collaborative distillation
on nuScenes and nuImages. This reconstruction uses the [DINOv2 splits and schedule](../experiments/README.md).
The original training and probe settings may differ.

## Setup

Use Linux x86-64, Git, Conda and a CUDA 12.8-compatible driver.
Start at the repository root with a fresh checkout.

```bash
bash setup.sh dinov3
conda activate lacd-dinov3
cd dinov3
```

The tests use CPU fixtures. They do not download data or validate paper
scores. For the actual runs, obtain the native **ViT-H+/16 LVD-1689M**
`.pth` from [Meta](https://github.com/facebookresearch/dinov3#pretrained-models).
Use a trusted, unmodified checkpoint, not a Transformers export or ViT-S/16.
Weights and third-party sources are not bundled. Follow the
[DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
and the original licenses of ScaLR, WaffleIron and the datasets.

### Inputs

- [nuScenes](https://www.nuscenes.org/nuscenes) v1.0-trainval:
  [keyframes, metadata and lidarseg](../experiments/README.md#build-training-splits).
- [nuImages](https://www.nuscenes.org/nuimages) v1.0-train and v1.0-val:
  `samples/`, `v1.0-train/` and `v1.0-val/` under one root. Masks come from
  official annotations.

```bash
export DATA="${DATA:-../data/nuscenes}"
export NUIM="${NUIM:-../data/nuimages}"
export WEIGHTS="${WEIGHTS:-../weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth}"
export META=./metadata
export RUN=./runs/vith16plus
python ../experiments/prepare_nuscenes.py "$DATA" "$META"
```

Generate metadata only once, or point `META` at existing splits from the same
generator. Keep this shell open and use an unused output path for each run.

## Check the pipeline

Use Bash. Select an available GPU and a separate smoke directory. Two steps
exercise a nonzero learning rate after warmup starts. This checks both
training directions and samples all three readouts with the raw encoder.

```bash
export CUDA_VISIBLE_DEVICES=0
export CHECK=./runs/smoke
train_args=(--scalr ./ScaLR --dinov3-repo ./dinov3 --weights "$WEIGHTS"
            --path_dataset "$DATA" --metadata "$META" --seed 0 --fp16)
eval_args=(--dinov3-repo ./dinov3 --nuscenes "$DATA" --nuimages "$NUIM" --seed 0)
python train.py "${train_args[@]}" --stage 1 --gpu 0 --workers 0 --batch-size 1 \
  --max-steps 2 --log_path "$CHECK/stage1"
python train.py "${train_args[@]}" --stage 2 --gpu 0 --workers 0 --batch-size 1 \
  --max-steps 2 --stage1 "$CHECK/stage1/ckpt_smoke.pth" --log_path "$CHECK/stage2"
python evaluate.py "${eval_args[@]}" --weights "$WEIGHTS" --smoke
```

Smoke weights cannot initialize a full Stage 2 or serve as completed image
weights. Evaluation smoke runs write no benchmark scores.

## Train

Keep the Bash arrays above. The example uses two visible GPUs on one node.
The paper used four A100s. Global batch sizes stay fixed; per-device batch
sizes and memory use change with GPU count.

```bash
export CUDA_VISIBLE_DEVICES=0,1
python train.py "${train_args[@]}" --stage 1 --multiprocessing-distributed \
  --workers 4 --log_path "$RUN/stage1"
python train.py "${train_args[@]}" --stage 2 --multiprocessing-distributed \
  --workers 4 --stage1 "$RUN/stage1/ckpt_last.pth" --log_path "$RUN/stage2"
```

1. **Image → LiDAR:** freeze ViT-H+/16. Fit WaffleIron-768 and the
   1,280-channel projection on 19,685 clear daytime keyframes for 49 epochs
   (batch 8). Wait for the final checkpoint, stored at epoch index 48.
2. **LiDAR → image:** freeze the complete point model and update the
   original ViT-H+/16 on all 28,130 training keyframes for one epoch (batch 32).
   Both stages use the pre-LayerNorm patch features. We skip CLS and four
   storage tokens and reshape 392 patches into a 14 × 28 grid.

Keep each recipe next to its checkpoint. To resume, repeat the stage with
`--restart`, the same inputs, GPU count and settings. New recipes identify
input checkpoints by SHA-256; older ones require the original paths.

## Evaluate

Use one GPU and run the same three tasks independently before and after CD.

```bash
export CUDA_VISIBLE_DEVICES=0
python evaluate.py "${eval_args[@]}" --weights "$WEIGHTS" --output "$RUN/base"
python evaluate.py "${eval_args[@]}" --distilled --weights "$RUN/stage2/ckpt_last.pth" \
  --output "$RUN/cd"
```

| Task | Dataset | Train / validation | Batch | Learning rate | Score |
| --- | --- | ---: | ---: | ---: | --- |
| `nuscenes-seg` | nuScenes, six cameras | 28,130 / 6,019 | 4 | 0.0005 | mIoU (%) ↑ |
| `nuimages-seg` | nuImages | 67,279 / 16,445 | 24 | 0.005 | mIoU (%) ↑ |
| `nuscenes-depth` | nuScenes, front camera | 28,130 / 6,019 | 16 | 0.01 | RMSE (m) ↓ |

Add `--task NAME` to run a single row with a new output directory. Each task
fits a fresh 1 × 1 head for 10 epochs with AdamW, weight decay 0.0001 and a
cosine schedule. The encoder remains frozen. We use the [nuScenes scoring
rules](../evaluation/README.md#protocol) and pool nuImages pixels across
11 scored classes, ignoring void. nuImages follows official metadata order
instead of concatenating day and night lists.

Compare `miou.full` or `rmse.full` in each `<output>/<task>/scores.json` with
the [published results](../README.md#paper-results). The accompanying
`head.pt` contains the linear head, not the encoder. Do not use the
alternate void diagnostic as the primary score.
