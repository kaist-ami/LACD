# LiDAR-Anchored Collaborative Distillation for Robust 2D Representations

Wonjun Jo, Hyunwoo Ha, Kim Ji-Yeon, Hawook Jeong, and Tae-Hyun Oh

*IEEE Robotics and Automation Letters (RA-L)*, vol. 11, no. 9, pp. 10744–10751, 2026.

[Paper](https://doi.org/10.1109/LRA.2026.3717193) · [Project Page](https://la-cd.github.io/) · [arXiv](https://arxiv.org/abs/2602.12524)

We use 3D LiDAR supervision to improve how well pretrained image encoders handle noise and adverse weather while preserving their performance in clear conditions.

## nuScenes semantic segmentation and depth · Tables I and II

Compare the original DINOv2 ViT-B/14 with the image encoder after collaborative distillation (+ CD). The table shows **published reference scores** on the full validation split, not new measurements.

| Task | Protocol | DINOv2 | + CD |
| --- | --- | ---: | ---: |
| 2D semantic segmentation · mIoU (%) ↑ | 100% linear probing | 52.3 | 55.5 |
| | 1% fine-tuning | 39.0 | 39.8 |
| Monocular depth · RMSE (m) ↓ | 100% linear probing | 8.01 | 7.18 |
| | 100% fine-tuning | 5.46 | 5.42 |

1. [Set up and train](experiments/README.md) with the [Conda environment](experiments/environment.yml). Use `--backbone base` in both stages.
2. [Check the inputs and run the nuScenes evaluations](evaluation/README.md) in the same environment. The [CPU preflight](evaluation/check.py) tests all four protocols on real samples using DINOv2 or the completed Stage 2 encoder.
3. [Compare the results](evaluation/README.md#reference-results) on the full validation set and its clear daytime, rainy daytime and night subsets.

Datasets and weights are not bundled.

## DINOv3 results

[Table X](https://doi.org/10.1109/LRA.2026.3717193) reports single-run results for **DINOv3 ViT-H+/16** before and after collaborative distillation. These are paper values, not measurements from the [reconstructed DINOv3 training and evaluation pipeline](table_x/README.md).

| Task | Dataset | DINOv3 | + CD |
| --- | --- | ---: | ---: |
| 2D semantic segmentation · mIoU (%) ↑ | nuScenes | 64.5 | 65.4 |
| | nuImages | 83.7 | 84.2 |
| Monocular depth · RMSE (m) ↓ | nuScenes | 5.21 | 5.20 |

See [Table X setup](table_x/README.md#setup) for the separate environment, official weights, two training stages and three linear probes. End-to-end reproduction is pending.

## Minimal example

[lacd.py](lacd.py) contains a standalone PyTorch implementation of the two-stage objective from our [ScaLR](https://github.com/valeoai/ScaLR)-based experiments:

1. **Image → LiDAR:** Freeze the pretrained image encoder and train the LiDAR encoder and linear head on clear daytime pairs.
2. **LiDAR → image:** Call `model.set_stage(2)` on the same model. Freeze the trained LiDAR encoder and head, then update the image encoder on all conditions.

Both stages minimize the mean Euclidean distance between L2-normalized features at matched pixels and points.

Run the [CPU example](example.py) with synthetic data:

```bash
python -m pip install "torch>=2.0"
python example.py
```

Use the ScaLR training checkpoints for evaluation.

## Citation

Please cite the published RA-L article:

```bibtex
@article{jo2026lidar,
  author  = {Jo, Wonjun and Ha, Hyunwoo and Ji-Yeon, Kim and Jeong, Hawook and Oh, Tae-Hyun},
  title   = {{LiDAR}-Anchored Collaborative Distillation for Robust {2D} Representations},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026},
  volume  = {11},
  number  = {9},
  pages   = {10744--10751},
  month   = sep,
  doi     = {10.1109/LRA.2026.3717193}
}
```

## License

The original materials in this repository are licensed under the [Apache License 2.0](LICENSE). Third-party materials remain subject to their respective licenses.
