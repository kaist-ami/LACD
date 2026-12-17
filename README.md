# LiDAR-Anchored Collaborative Distillation for Robust 2D Representations

Wonjun Jo, Hyunwoo Ha, Kim Ji-Yeon, Hawook Jeong, and Tae-Hyun Oh

*IEEE Robotics and Automation Letters (RA-L)*, vol. 11, no. 9, pp. 10744–10751, 2026.

[Paper](https://doi.org/10.1109/LRA.2026.3717193) · [Project Page](https://la-cd.github.io/) · [arXiv](https://arxiv.org/abs/2602.12524)

We use 3D LiDAR supervision to improve how well pretrained image encoders handle noise and adverse weather while preserving their performance in clear conditions.

## Reproduce the experiments

Use separate Conda environments for [training](experiments/environment.yml) and [evaluation](evaluation/environment.yml). The two guides specify the required CUDA versions and compatible GPUs.

1. [Train on nuScenes](experiments/README.md). Apply the [LA-CD changes](experiments/lacd.patch) to the pinned ScaLR checkout, generate the splits and run both stages. Start with the two-batch CUDA check.
2. [Evaluate on Cityscapes](evaluation/README.md). Set `ARCH=base` for **both stages** to compare the frozen ViT-B/14 with its original DINOv2 baseline using the same segmentation head.

These recipes are adapted from our training and evaluation code. The training guide distinguishes the paper's clear-day split from archived variants. The release covers a representative evaluation, not every benchmark. Datasets and weights are not bundled, and we have not independently reproduced the reported scores with this release.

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

This example illustrates the objective only. The experiment code uses ScaLR's data loader and models; use its checkpoints for evaluation.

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
