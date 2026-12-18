# nuScenes evaluation · ViT-B/14

Run the four in-domain protocols from [Tables I and II](https://doi.org/10.1109/LRA.2026.3717193).
Each run fits a fresh task head and scores all 6,019 validation keyframes. **LP**
freezes the backbone; **FT** updates both the backbone and the head.

## Setup

Follow the [training setup](../experiments/README.md#setup), including the pinned
ScaLR checkout and patch. Use the same `lacd-train` environment. Start **in this
directory** (`evaluation/`) and select one CUDA GPU. If you placed ScaLR outside
`experiments/ScaLR`, add `--scalr /path/to/ScaLR` to each evaluation command.

- `DATA`: [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) with
  `v1.0-trainval/`, `maps/`, `samples/LIDAR_TOP/` and the six camera folders.
  For segmentation install lidarseg, including `v1.0-trainval/lidarseg.json`
  and `lidarseg/v1.0-trainval/`. Neither task needs sweeps.
- `BASE`: original, non-register DINOv2 ViT-B/14 weights cached by ScaLR.
- `CD`: the full ViT-B/14 Stage 2 image checkpoint. Do not use a Stage 1 or
  smoke checkpoint. Only load trusted weights.

```bash
conda activate lacd-train
export CUDA_VISIBLE_DEVICES=0
export DATA=/path/to/nuscenes
export BASE=../experiments/dinov2_weights/dinov2_vitb14_pretrain.pth
export CD=../experiments/runs/vitb14-paper/stage2/ckpt_last.pth
python test_scores.py
python evaluate.py --help
```

To check real samples before a full run, use the CPU preflight below. It verifies the train and validation splits, runs one training sample per protocol and checks one validation sample per weather group. It does not train a model or write scores.

```bash
python check.py --root "$DATA" --checkpoint "$BASE"
# After both training stages:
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

To run just one protocol, append `--task` with its name. Use a different
output directory per encoder and seed. Each task saves `last.pt` after
each epoch and `scores.json` after epoch 10. To continue an interrupted
run, repeat the same command with `--resume`. To re-evaluate a completed
task without training, add `--eval-only`; this writes `recomputed.json`.

```bash
python evaluate.py --root "$DATA" --encoder lacd --checkpoint "$CD" \
  --output runs/lacd --task depth-ft --eval-only
```

## Reference results

Compare the final epoch with the published DINOv2 ViT-B/14 scores below
using the same encoder, protocol and nuScenes split. The new implementation
has not yet been verified against these scores. The [DINOv3 results from Table X](../README.md#dinov3-results)
are for reference only.

| Metric | Task | Encoder | Full | Day-clear | Day-rain | Night |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| mIoU (%) ↑ | seg-lp | DINOv2 | 52.3 | 53.3 | 50.1 | 33.8 |
| | | + CD | 55.5 | 56.6 | 54.7 | 37.4 |
| mIoU (%) ↑ | seg-ft | DINOv2 | 39.0 | 40.5 | 38.1 | 24.5 |
| | | + CD | 39.8 | 41.1 | 38.5 | 26.5 |
| RMSE (m) ↓ | depth-lp | DINOv2 | 8.01 | 7.86 | 8.26 | 8.76 |
| | | + CD | 7.18 | 7.01 | 7.19 | 8.28 |
| RMSE (m) ↓ | depth-ft | DINOv2 | 5.46 | 5.20 | 5.62 | 6.87 |
| | | + CD | 5.42 | 5.17 | 5.58 | 6.76 |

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
  on non-void points. `miou` is the 16-class validation score, ignoring label 0
  and suppressing the void prediction. Empty unions count as 1 as in SLidR.
  `diagnostic_allow_void` is a separate comparison that permits void predictions.
  Depth uses camera-frame Z in metres, MSE for training and point-pooled
  `rmse` for evaluation.
