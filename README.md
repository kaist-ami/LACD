# LiDAR-Anchored Collaborative Distillation for Robust 2D Representations

Wonjun Jo, Hyunwoo Ha, Kim Ji-Yeon, Hawook Jeong, and Tae-Hyun Oh

*IEEE Robotics and Automation Letters (RA-L)*, vol. 11, no. 9, pp. 10744–10751, 2026.

[Paper](https://doi.org/10.1109/LRA.2026.3717193) · [Project Page](https://la-cd.github.io/) · [arXiv](https://arxiv.org/abs/2602.12524)

LA-CD uses LiDAR to improve image features in adverse weather while preserving performance in clear conditions.

## Getting started

| Backbone | Training and evaluation |
| --- | --- |
| DINOv2 ViT-B/14 | [Setup and training](experiments/README.md) · [nuScenes evaluation](evaluation/README.md) |
| DINOv3 ViT-H+/16 | [Setup and training](dinov3/README.md) · [nuScenes and nuImages evaluation](dinov3/README.md#evaluate) |

[Minimal PyTorch example](example.py) · [Two-stage objective](lacd.py)

## Paper results

The scores below compare each pretrained encoder with the same encoder after collaborative distillation (+ CD).

### DINOv2 ViT-B/14 on nuScenes

| Task | Protocol | DINOv2 | + CD |
| --- | --- | ---: | ---: |
| Semantic segmentation · mIoU (%) ↑ | 100% linear probing | 52.3 | 55.5 |
| | 1% fine-tuning | 39.0 | 39.8 |
| Monocular depth · RMSE (m) ↓ | 100% linear probing | 8.01 | 7.18 |
| | 100% fine-tuning | 5.46 | 5.42 |

[Results by weather and lighting](evaluation/README.md#reference-results)

### DINOv3 ViT-H+/16 on nuScenes and nuImages

| Task | Dataset | DINOv3 | + CD |
| --- | --- | ---: | ---: |
| Semantic segmentation · mIoU (%) ↑ | nuScenes | 64.5 | 65.4 |
| | nuImages | 83.7 | 84.2 |
| Monocular depth · RMSE (m) ↓ | nuScenes | 5.21 | 5.20 |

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
