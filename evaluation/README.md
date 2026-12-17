# Cityscapes linear probe · ViT-B/14

This is the frozen-backbone comparison from our Cityscapes experiment.
Train a separate segmentation head for each encoder. The **baseline** is
the original DINOv2 ViT-B/14 (no registers); **LA-CD** uses the ViT-B/14
image encoder after stage 2. Both use the same data, head and optimizer.
This recipe is for clean Cityscapes validation mIoU, not adverse-weather
evaluation or depth estimation.

## Environment

Use a separate Linux GPU environment. The following is a suggested
compatibility stack for Python 3.10 and CUDA 11.8, not a lockfile recovered
from the original run. Run the commands from this directory. Keep the
DINOv2 checkout outside the release tree.

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 opencv-python==4.9.0.80 mmengine==0.10.5 \
    mmcv==2.1.0 mmsegmentation==1.2.2 ftfy regex \
    -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
git clone https://github.com/facebookresearch/dinov2.git ../../dinov2-cityscapes
git -C ../../dinov2-cityscapes checkout --detach e1277af2ba9496fbadf7aec6eba56e8d882d1e35
export PYTHONPATH="$(cd ../../dinov2-cityscapes && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python test_probe.py
```

The CPU tests need only PyTorch. They round-trip synthetic weights and reject
missing and incompatible model states. They do not run MMSegmentation,
load real weights or verify a paper score.

## Inputs

- Prepare [Cityscapes](https://www.cityscapes-dataset.com/) locally. The root
  must contain `leftImg8bit/{train,val}/<city>/*_leftImg8bit.png` and
  `gtFine/{train,val}/<city>/*_gtFine_labelTrainIds.png`. Use the official
  Cityscapes scripts to generate **train IDs**, not the original label IDs.
- Follow the [training recipe](../experiments/README.md) with **`ARCH=base`**
  for both stages and a fresh run directory. The default ViT-L/14 example
  does not fit this probe. Use `$RUN/stage2/ckpt_last.pth`, not a partial
  `ckpt_smoke.pth`. The loader extracts `model_image`, strips optional `module.`
  and required `encoder.` prefixes, then loads the encoder strictly.
  The smaller standalone objective example is not this checkpoint format.
- For the control use the raw [DINOv2 ViT-B/14 weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth).
  No weights or datasets are included.

## Train, then evaluate

Replace the paths below. Use the same GPU type and batch size for both runs.
Use fresh work directories and only trusted local checkpoints. Test strictly
loads a **complete probe checkpoint produced by this script**, including
the encoder and trained head, not a stage-2 file.

```bash
CITY=/path/to/cityscapes
LACD_B14=/path/to/stage2-vitb14/ckpt_last.pth
DINO_B14=/path/to/dinov2_vitb14_pretrain.pth

python probe.py train "$LACD_B14" --data-root "$CITY" --work-dir runs/lacd
python probe.py train "$DINO_B14" --baseline --data-root "$CITY" --work-dir runs/dinov2

python probe.py test runs/lacd/epoch_300.pth --data-root "$CITY" --work-dir runs/lacd-val
python probe.py test runs/dinov2/epoch_300.pth --data-root "$CITY" --work-dir runs/dinov2-val
```

Read `mIoU` from the MMSegmentation validation summary. The command uses
the final epoch for a fixed comparison; original paper checkpoint selection
has not been verified. The archived configs both specify **21 head logits**
with Cityscapes dataset metadata (19 train classes). This unusual setting is
preserved, not corrected to 19. Check label conventions and evaluation
behavior before comparing against other protocols.

## Recipe and provenance

- The original baseline and LA-CD configs differed only in the backbone
  checkpoint (apart from comments). [cityscapes.py](cityscapes.py) keeps
  the 518 × 518 crop, random resize/flip and photometric augmentation,
  batch size 128, SGD (0.01, momentum 0.9, weight decay 0.0005), polynomial
  schedule, 300 epochs and validation every 20 epochs. Inference uses
  sliding windows with stride 259. The original batch is memory-intensive;
  `--batch-size 2` is a smoke-test setting, not the original recipe.
- [probe.py](probe.py) specializes the original
  [DINOv2_mmseg](https://github.com/zshn25/DINOv2_mmseg/tree/47bb0761429d4b3ae69b1ca3d04746a4ff82cdd6)
  integration (Zeeshan Khan Suri, Denso ADAS Engineering Services GmbH,
  Apache-2.0) to ViT-B/14. The frozen encoder returns blocks 8–11
  (zero-based); a batch norm and linear classifier use only block 11,
  as in [DINOv2 BNHead](https://github.com/facebookresearch/dinov2/blob/e1277af2ba9496fbadf7aec6eba56e8d882d1e35/dinov2/eval/segmentation/models/decode_heads/linear_head.py).
  We use MMEngine's runner directly, set seed 0 by default, omit optional
  test-time augmentation, disable external logging and image rendering,
  and retain only the latest periodic checkpoint.
