# DINOv2 ViT-B/14 evaluation on nuScenes

Evaluate semantic segmentation and monocular depth with linear probing and fine-tuning.
Each run fits a fresh task head and scores all 6,019 validation keyframes. **LP**
freezes the backbone; **FT** updates both the backbone and the head.

## Setup

Use the [training environment](../experiments/README.md#setup) on one GPU. Run from `evaluation/`; override the paths below for your installation.

- `DATA`: [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) with
  `v1.0-trainval/`, `maps/`, `samples/LIDAR_TOP/` and the six camera folders.
  For segmentation install lidarseg: `lidarseg/v1.0-trainval/`, and `lidarseg.json`
  and `category.json` in `v1.0-trainval/`. Neither task needs sweeps.
- `BASE`: original, non-register DINOv2 ViT-B/14 weights. Training downloads them.
  Otherwise save the
  [official file](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth)
  at the `BASE` path below.
- `CD`: your Stage 2 image checkpoint. To use the
  [reproduced weights](https://github.com/kaist-ami/LACD/releases/tag/vitb14-nuscenes-v1),
  extract the archive into `../weights/` and set `CD=../weights/lacd_vitb14_nuscenes.pth`.
  Only load trusted weights. Do not use a Stage 1 or smoke checkpoint.

```bash
conda activate lacd-train
export CUDA_VISIBLE_DEVICES=0
export DATA="${DATA:-../data/nuscenes}"
export BASE="${BASE:-../experiments/dinov2_weights/dinov2_vitb14_pretrain.pth}"
export CD="${CD:-../experiments/runs/vitb14/stage2/ckpt_last.pth}"
```

Optional CPU checks for data splits, projections, weights and gradients:

```bash
python check.py --root "$DATA" --checkpoint "$BASE"
python check.py --root "$DATA" --encoder lacd --checkpoint "$CD"
```

## Run

Both commands run all four protocols independently. Each uses the same seed
and initializes from the specified encoder, never from a preceding task.

```bash
python evaluate.py --root "$DATA" --encoder dinov2 --checkpoint "$BASE" --output runs/dinov2
python evaluate.py --root "$DATA" --encoder lacd --checkpoint "$CD" --output runs/lacd
```

| `--task` | Training labels | Cameras | Keyframes per batch | Learning rate |
| --- | --- | --- | ---: | ---: |
| `seg-lp` | 100% | All six | 4 | 0.0005 |
| `seg-ft` | 1% | All six | 4 | 0.00001 |
| `depth-lp` | 100% | Front | 16 | 0.01 |
| `depth-ft` | 100% | Front | 16 | 0.00002 |

Select one protocol with `--task NAME`. Each task writes `last.pt` after each epoch and `scores.json` after epoch 10. Add `--resume` after an interruption, or `--eval-only` to score a finished run again in `recomputed.json`.

```bash
python evaluate.py --root "$DATA" --encoder lacd --checkpoint "$CD" \
  --output runs/lacd --task depth-ft --eval-only
```

Compare `miou` or `rmse` in `<output>/<task>/scores.json` with the
[paper results](../README.md#paper-results).

## Protocol

- [Data and projection](data.py): use 28,130 training keyframes, or every 100th
  training scene in the original metadata order for 1% FT (7 scenes, 283
  keyframes). Group validation scenes by description: night first, then rain,
  otherwise clear. The subsets contain 602, 968 and 4,449 keyframes respectively.
  Transform LiDAR returns into each camera frame and project those with Z > 1 m.
- [Readout](readout.py): train for 10 epochs with AdamW, weight decay 0.0001,
  cosine decay and seed 0. Use random resized crops and horizontal flips for
  training, resize only for validation (224 × 448). Apply a 1 × 1 convolution to
  the last block's pre-normalization patch features, then bilinearly upsample.
- [Scoring](scores.py): pool points within each split. Full is computed from
  pooled counts, not the average of the three subset metrics. Segmentation
  uses cross-entropy plus [Lovász-Softmax](https://arxiv.org/abs/1705.08790)
  on non-void points. `miou` suppresses void predictions and
  `diagnostic_allow_void` permits them. Both ignore ground-truth label 0 and
  assign IoU 1 to empty unions, following SLidR.
  Full, Day-clear and Day-rain average IoU over 16 classes. Night averages
  over 13, excluding the three classes absent from the ground truth
  (bus, construction vehicle and trailer) as specified in
  [arXiv Appendix C.3](https://arxiv.org/html/2602.12524v1#A3.SS3).
  Predicting one of these classes still counts as a miss for the true class.
  Earlier 16-class Night scores are not directly comparable. For ViT-B/14,
  rescore finished `seg-lp` and `seg-ft` runs with `--eval-only`.
  Depth uses camera-frame Z in metres, MSE for training and point-pooled
  `rmse` for evaluation.
