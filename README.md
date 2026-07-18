<div align="center">

# JCAR-Net

### A Lightweight Network for JPEG Compression Artifact Removal across the Full Quality-Factor Range

**JCAR-Net** (JPEG Compression Artifact Removal Network) is a compact
encoder–decoder built on top of NAFNet that restores JPEG-compressed images
with a **single set of weights across the entire quality-factor range
(QF 10–90)**. The model does not require the quality factor at inference time:
it implicitly adapts to the strength of the compression artifacts present in
the input.

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](#license)
[![uv](https://img.shields.io/badge/managed%20by-uv-de5fe9.svg)](https://docs.astral.sh/uv/)

 <div align="center">
  <img
    src="./static/monarch_comparison.png"
    alt="Monarch qualitative comparison"
    width="100%"
  />
  <p><em>Monarch — compressed input vs JCAR-Net output.</em></p>

  <img
    src="./static/womanhat_comparison.png"
    alt="Womanhat qualitative comparison"
    width="70%"
  />
  <p><em>Womanhat — compressed input vs JCAR-Net output.</em></p>
</div>

</div>

---

## Overview

JCAR-Net targets the three canonical artifacts introduced by JPEG
compression:

- **Blocking** — the 8×8 grid visible at low quality factors, caused by
  per-block DCT quantization.
- **Ringing** — Gibbs-like halos around high-contrast edges (text, branches,
  silhouettes).
- **Chroma bleeding** — color smearing produced by 4:2:0 chroma subsampling
  combined with aggressive Cb/Cr quantization.

The model is trained from scratch on natural images that are re-compressed on
the fly at a randomly sampled JPEG quality factor at every step. As a result,
a **single checkpoint generalizes across the whole QF range** rather than
requiring one specialist per quality bucket.

## Contributions

- **Quality-agnostic restoration.** A single, lightweight network covers the
  full JPEG QF range (10–90) without requiring the quality factor as input.
- **Perceptual objective.** An LPIPS (VGG) term complements the RGB
  Charbonnier loss, improving subjective quality and downstream perceptual
  metrics (LPIPS −0.06, DISTS −0.08 at QF=10 on LIVE1 color).
- **Chroma-aware supervision (α = 3).** A BT.601 Cb/Cr Charbonnier term is
  added explicitly to compensate the ~0.5–0.7 dB chroma-fidelity cost
  introduced by LPIPS. The ablation (see [Results](#results)) shows that
  α = 0.3 is too low to have any measurable effect, while α = 3 recovers
  the lost chroma fidelity without sacrificing perceptual gains.
- **Reproducible baseline.** Seven self-contained Python files, deterministic
  seeding, explicit dataset preparation steps, and a single training command.

---

## Table of contents

- [Quick start](#quick-start)
- [Installation](#installation)
- [Data — DIV2K + Flickr2K](#data--div2k--flickr2k)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Method](#method)
- [Results](#results)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)
- [License](#license)
- [Citation](#citation)

---

## Quick start

```bash
git clone https://github.com/AlessioBugetti/jcar-net.git
cd jcar-net
uv sync

# Restore a folder of JPEGs with a pretrained checkpoint
uv run inference.py \
  --checkpoint ./checkpoints/jcarnet/best.pt \
  --input  ./my_jpegs \
  --output ./restored
```
---

## Installation

The project is managed with [uv](https://docs.astral.sh/uv/) and targets
**Python ≥ 3.11** with **PyTorch ≥ 2.12 (CUDA 13.0)**.

```bash
git clone https://github.com/AlessioBugetti/jcar-net.git
cd jcar-net
uv sync          # creates .venv, resolves and installs everything
```

Runtime dependencies (from `pyproject.toml`): `torch`, `torchvision`, `numpy`,
`pillow`, `lpips`, `pytorch-msssim`, `tqdm`, `pyiqa` (pulled in for the
perceptual / IQA evaluation script, downloads a few hundred MB of
pretrained metric weights to `~/.cache/torch/hub/pyiqa/` on first run).

> Not on CUDA 13.0? Edit the `[tool.uv.sources]` block in `pyproject.toml` to
> point at the matching PyTorch wheel index (`cu121`, `cpu`, …) and re-run
> `uv sync`.

---

## Data — DIV2K + Flickr2K

JCAR-Net is trained on the union of **DIV2K (train HR)** and **Flickr2K**,
and validated on **DIV2K (valid HR)**. JPEG degradations are synthesized on
the fly, so only the *clean* originals are needed.

### 1. Create the folders

```bash
mkdir -p data/train data/val
```

### 2. Download DIV2K

```bash
cd data/train
wget http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
unzip -q DIV2K_train_HR.zip
rm DIV2K_train_HR.zip
cd -

cd data/val
wget http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip
unzip -q DIV2K_valid_HR.zip
rm DIV2K_valid_HR.zip
cd -
```

### 3. Download Flickr2K

```bash
cd data/train
wget https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar
tar -xf Flickr2K.tar
# Flickr2K extracts to Flickr2K/Flickr2K_HR — flatten so that the images sit
# directly under data/train/Flickr2K, matching the layout below:
mv Flickr2K/Flickr2K_HR/* Flickr2K/ && rmdir Flickr2K/Flickr2K_HR
rm Flickr2K.tar
cd -
```

### 4. Verify the layout

After the steps above, your `data/` directory should look exactly like this:

```
data/
├── train/
│   ├── DIV2K_train_HR/      # 800 PNGs (0001.png … 0800.png)
│   └── Flickr2K/            # 2650 PNGs (000001.png … 002650.png)
└── val/
    └── DIV2K_valid_HR/      # 100 PNGs (0801.png … 0900.png)
```

The dataset class (`JPEGPairDataset`) walks `--train_dir` **recursively** and
accepts `.png / .jpg / .jpeg / .bmp / .webp`, so pointing `--train_dir` at
`data/train` ingests both DIV2K and Flickr2K in one shot.

---

## Training

```bash
uv run train.py \
  --train_dir ./data/train \
  --val_dir   ./data/val \
  --save_dir  ./checkpoints/jcarnet \
  --total_iters 200000 \
  --batch_size 16 \
  --patch_size 256 \
  --qf_min 10 --qf_max 90 \
  --p_gray 0.25 \
  --width 32 \
  --num_workers 8 \
  --seed 42 \
  --deterministic
```

## Evaluation

```bash
uv run eval_iqa.py \
  --checkpoint ./checkpoints/jcarnet/best.pt \
  --test_dir   ./testsets/LIVE1_color \
  --qfs 5,10,20
```

⚠️ **Note on Test Data:** Before running the evaluation script, you need to download the original **LIVE1 dataset (color version)** BMP images and place them inside the `testsets/LIVE1_color` directory.

For each requested QF the script JPEG-compresses every reference image
on-the-fly and computes, on the model output:

- **LPIPS** (AlexNet) and **DISTS** — full-reference perceptual metrics (↓ better)
- **PSNR-Cb** and **PSNR-Cr** — full-reference chroma fidelity (BT.601 channels, ↑ better)
- **MUSIQ**, **MANIQA**, **CLIP-IQA** — no-reference IQA metrics (↑ better)

All FR/NR metrics are provided by [`pyiqa`](https://github.com/chaofengc/IQA-PyTorch).
The full output also includes the input-vs-output deltas for each metric.

---

## Inference

### Single file → single file

```bash
uv run inference.py \
  --checkpoint ./checkpoints/jcarnet/best.pt \
  --input  ./photo.jpg \
  --output ./photo_restored.png
```

If `--output` has an image extension (`.png` / `.jpg` / `.jpeg` / `.bmp` /
`.webp`) it is written as a file. Otherwise it is created as a directory
and the result is written under it using the input filename.

### Directory → directory (walked recursively, layout preserved)

```bash
uv run inference.py \
  --checkpoint ./checkpoints/jcarnet/best.pt \
  --input  ./my_jpegs/ \
  --output ./restored/
```

`--device` defaults to `cuda` when available, `cpu` otherwise; pass it
explicitly to override.

---

## Method

### Architecture

JCAR-Net is a symmetric four-level encoder–decoder built from `NAFBlock`s
(Chen et al., ECCV 2022). Each block is structured as:

```
LayerNorm2d → 1×1 conv → depthwise 3×3 → SimpleGate → channel attention → 1×1 conv
            → LayerNorm2d → 1×1 conv → SimpleGate → 1×1 conv
```

Downsampling is performed by a stride-2 convolution and upsampling by
`Conv 1×1 + PixelShuffle(2)`. A long skip connection from the input to the
output forces the network to learn a residual correction over the
JPEG-decoded image.

### Loss function

```
L = Charbonnier(RGB)
  + 3.0 · Charbonnier(Cb, Cr)         # BT.601 chroma channels  (α = 3)
  + 0.1 · LPIPS(VGG)                  # perceptual term, inputs in [-1, 1]
```

The LPIPS term provides a perceptual signal complementary to the pixel-wise
Charbonnier loss. The loss ablation (see [Results](#results)) shows that
LPIPS systematically sacrifices ~0.5–0.7 dB of chroma fidelity (PSNR-Cb/Cr)
in exchange for the perceptual gain. The Cb/Cr Charbonnier term, at
**α = 3**, recovers this chroma loss almost entirely while leaving
LPIPS/DISTS essentially unchanged. A small sweep showed that α = 0.3 (a
naive starting point given the magnitudes of the two Charbonnier terms)
leaves the chroma loss dominated by Char-RGB and inactive in practice; the
weight was therefore set to α = 3, which is the default in `losses.py`
and the `--chroma_weight` flag of `train.py`.

---

## Results

All numbers below are computed on **LIVE1 color** (29 BMP reference images)
with `eval_iqa.py`. Each row reports the metric on the model output;
arrows mark the optimization direction.

### Loss ablation — LIVE1 color, QF = 10

| Configuration | LPIPS ↓ | DISTS ↓ | PSNR-Cb ↑ | PSNR-Cr ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Char only                                 | 0.254 | 0.183 | 37.54 | 37.55 |
| Char + Chroma (α = 0.3) *(inactive)*      | 0.254 | 0.184 | 37.61 | 37.63 |
| Char + LPIPS *(no chroma compensation)*   | **0.190** | **0.108** | 36.88 | 37.05 |
| **Char + Chroma (α = 3) + LPIPS — proposed** | 0.192 | 0.115 | **37.49** | **37.55** |

Reading the table:

- **L0 → L2 (LPIPS effect):** −0.064 LPIPS / −0.075 DISTS, but **−0.66 dB
  on PSNR-Cb and −0.50 dB on PSNR-Cr**. LPIPS systematically trades chroma
  fidelity for perceptual quality.
- **L0 → L1 (Chroma @ α = 0.3):** numerically a no-op. At this weight the
  Chroma Charbonnier is ~10× smaller in magnitude than the RGB Charbonnier
  and contributes nothing to the optimizer.
- **L2 → L3 — proposed (Chroma @ α = 3 on top of LPIPS):** the chroma loss
  recovers **+0.61 dB on PSNR-Cb and +0.50 dB on PSNR-Cr** while leaving
  LPIPS/DISTS essentially unchanged (+0.002 / +0.007). The combined L3
  matches L0 on chroma fidelity *and* keeps the perceptual gain of L2.

The same ordering holds at QF = 5 and QF = 20 (chroma swings of ~0.5 dB
between L2 and L3 throughout).

### Other comparisons

From left to right: QF10, JCAR-net output, GT.

<div align="center">

 ![Input 1](./static/first_example.png)
 ![Input 2](./static/second_example.png)
 ![Input 3](./static/third_example.png)

</div>

---


## Roadmap

- [ ] Publish a trained checkpoint.
- [ ] Add `Classic5` / `Urban100` benchmarks.
- [ ] ONNX / TensorRT export for deployment.

---

## Acknowledgements

- [NAFNet](https://arxiv.org/abs/2204.04676) — Chen et al., *Simple Baselines
  for Image Restoration*, ECCV 2022. JCAR-Net is a tiny NAFNet at heart.
- [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and
  [Flickr2K](https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar) for the training
  images.

---

## License

This project is licensed under the **BSD-3-Clause License**. See the [LICENSE](./LICENSE) file for details.

---

## Citation

```bibtex
@misc{jcarnet,
  author       = {Alessio Bugetti},
  title        = {{JCAR-Net}: A Lightweight Network for {JPEG} Compression
                  Artifact Removal across the Full Quality-Factor Range},
  year         = {2026},
  howpublished = {\url{https://github.com/AlessioBugetti/jcar-net}}
}
```

---

<div align="center">

If JCAR-Net was useful to your research, a star is appreciated.

</div>
