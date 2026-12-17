# LiDAR-Anchored Collaborative Distillation for Robust 2D Representations

Wonjun Jo, Hyunwoo Ha, Kim Ji-Yeon, Hawook Jeong, and Tae-Hyun Oh

*IEEE Robotics and Automation Letters (RA-L)*, vol. 11, no. 9, pp. 10744–10751, 2026.

[Paper](https://doi.org/10.1109/LRA.2026.3717193) · [Project Page](https://la-cd.github.io/) · [arXiv](https://arxiv.org/abs/2602.12524)

We use 3D LiDAR supervision to improve how well pretrained image encoders handle noise and adverse weather while preserving their performance in clear conditions.

## Core implementation

[lacd.py](lacd.py) contains a standalone PyTorch implementation of the two-stage objective from our [ScaLR](https://github.com/valeoai/ScaLR)-based experiments:

1. **Image → LiDAR:** Freeze the pretrained image encoder and train the LiDAR encoder and linear head on clear daytime pairs.
2. **LiDAR → image:** Call `model.set_stage(2)` on the same model. Freeze the trained LiDAR encoder and head, then update the image encoder on all conditions.

Both stages minimize the mean Euclidean distance between L2-normalized features at matched pixels and points.

Run the [CPU example](example.py) with synthetic data:

```bash
python -m pip install "torch>=2.0"
python example.py
```

For real data, supply encoders and calibrated `(batch, point, row, column)` matches. Rebuild the optimizer after switching stages. The release does not include pretrained weights, datasets or the full training pipeline.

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
