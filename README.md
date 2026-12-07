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
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)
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

# Restore a folder of JPEGs with the pretrained checkpoint
# (place jcarnet_w32.pth under ./checkpoints, see "Pretrained model")
uv run inference.py \
  --checkpoint ./checkpoints/jcarnet_w32.pth \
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
`pillow`, `opencv-python`, `lpips`, `pytorch-msssim`, `tqdm`, `pyiqa` (pulled
in for the perceptual / IQA evaluation scripts, downloads a few hundred MB of
pretrained metric weights to `~/.cache/torch/hub/pyiqa/` on first run).

The TensorRT speed benchmark needs the optional `trt` extra (`onnx`,
`onnxscript`, `onnxsim`, `tensorrt-cu13`, about 4.5 GB on disk):

```bash
uv sync --extra trt
```

### Pretrained model

| File | Width | Params | Training data | QF range |
| :--- | :---: | :---: | :---: | :---: |
| `jcarnet_w32.pth` | 32 | 6.8 M | DIV2K + Flickr2K | 10–90 (single model) |

```bash
wget -P checkpoints https://github.com/AlessioBugetti/jcar-net/releases/download/v0.1.0/jcarnet_w32.pth
sha256sum checkpoints/jcarnet_w32.pth
# 4b21ca62d19f4613ccc0347a1b94749a3171adc10bd9ad89ac8af2086ef7d1a8
```

The file goes under `./checkpoints/`. It is a plain `state_dict`;
`inference.py`, `eval_iqa.py` and `benchmark.py` also accept the
`best.pt` / `latest.pt` checkpoints written by `train.py`.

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
  --checkpoint ./checkpoints/jcarnet_w32.pth \
  --test_dir   ./testsets/LIVE1_color \
  --qfs 5,10,20
```

⚠️ **Note on Test Data:** Before running the evaluation scripts, you need to download the original **LIVE1 dataset (color version)**: the 29 BMP images and place them inside the `testsets/LIVE1_color` directory. They are distributed, among others, in the [FBCNN repository](https://github.com/jiaxi-jiang/FBCNN/tree/main/testsets/LIVE1_color).

For each requested QF the script JPEG-compresses every reference image
on-the-fly and computes, on the model output:

- **LPIPS** (AlexNet) and **DISTS** — full-reference perceptual metrics (↓ better)
- **PSNR-Cb** and **PSNR-Cr** — full-reference chroma fidelity (BT.601 channels, ↑ better)
- **MUSIQ**, **MANIQA**, **CLIP-IQA** — no-reference IQA metrics (↑ better)

All FR/NR metrics are provided by [`pyiqa`](https://github.com/chaofengc/IQA-PyTorch).
The full output also includes the input-vs-output deltas for each metric.

### Benchmark — quality and speed

`benchmark.py` measures JCAR-Net with the protocol used in the JPEG
artifact-removal literature (FBCNN, SwinIR): OpenCV JPEG encoding, **PSNR /
SSIM / PSNR-B** on RGB uint8 outputs with no border crop, plus LPIPS and
DISTS. It then reports parameters, GMACs and latency in PyTorch (FP32 / FP16
autocast) and TensorRT (FP32 / FP16).

```bash
# quality on LIVE1 color, QF 10/20/30/40
uv run benchmark.py --checkpoint ./checkpoints/jcarnet_w32.pth --skip_speed

# speed: PyTorch + TensorRT, 512x768 and 1080x1920 (needs `uv sync --extra trt`)
uv run benchmark.py --checkpoint ./checkpoints/jcarnet_w32.pth --skip_quality --trt
```

The TensorRT path exports the network to ONNX (opset 17), simplifies it with
[onnxsim](https://github.com/daquexian/onnx-simplifier) (781 → 396 nodes)
and builds a fixed-shape engine. FP16 engines are built from an FP16 ONNX
graph (TensorRT ≥ 10.12 strongly typed networks). By default nothing is
written to disk; pass `--trt_cache DIR` to keep and reuse ONNX files and
engines (a few hundred MB each). Useful flags: `--sizes`, `--reps`,
`--no_onnxsim`, `--trt_workspace`, `--out results.json`.

JCAR-Net speed on an **RTX 3060 Ti (8 GB)**, batch 1, TensorRT 11.5:

| Input | Backend | Latency (ms) | img/s | GPU memory (MiB) | PSNR vs FP32 output |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 512×768   | PyTorch FP32  | 46.7  | 21.4 | 421  | — |
| 512×768   | PyTorch FP16  | 36.7  | 27.2 | 409  | 66.3 dB |
| 512×768   | TensorRT FP32 | 26.8  | 37.3 | 704  | 72.3 dB |
| 512×768   | TensorRT FP16 | **16.0** | **62.6** | 552 | 64.4 dB |
| 1080×1920 | PyTorch FP32  | 243.2 | 4.1  | 2125 | — |
| 1080×1920 | PyTorch FP16  | 188.8 | 5.3  | 2012 | 66.7 dB |
| 1080×1920 | TensorRT FP32 | 137.0 | 7.3  | 3632 | 72.4 dB |
| 1080×1920 | TensorRT FP16 | **81.8** | **12.2** | 2816 | 64.8 dB |

GPU memory is the peak torch allocation for PyTorch and the device memory
taken by the engine (weights, kernels, activations, I/O) for TensorRT. The last
column compares each backend's uint8 output with PyTorch FP32 on a real
LIVE1 image: values above ~60 dB mean the outputs are practically identical,
so TensorRT FP16 is ~3× faster than PyTorch FP32 at no quality cost.

---

## Inference

### Single file → single file

```bash
uv run inference.py \
  --checkpoint ./checkpoints/jcarnet_w32.pth \
  --input  ./photo.jpg \
  --output ./photo_restored.png
```

If `--output` has an image extension (`.png` / `.jpg` / `.jpeg` / `.bmp` /
`.webp`) it is written as a file. Otherwise it is created as a directory
and the result is written under it using the input filename.

### Directory → directory (walked recursively, layout preserved)

```bash
uv run inference.py \
  --checkpoint ./checkpoints/jcarnet_w32.pth \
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
with `benchmark.py` (comparison) and `eval_iqa.py` (loss ablation). Each row
reports the metric on the model output; arrows mark the optimization
direction.

### Comparison with state of the art — LIVE1 color

JCAR-Net is compared with [FBCNN](https://github.com/jiaxi-jiang/FBCNN)
(ICCV 2021, blind, single model for all QFs) and
[SwinIR](https://github.com/JingyunLiang/SwinIR) (ICCVW 2021, one model per
QF, which must be known at inference) using their **official pretrained color
models**. All methods are evaluated with the same pipeline as `benchmark.py`
(OpenCV JPEG, RGB metrics, border 0). FBCNN reproduces the numbers of its
paper exactly (27.77 / 30.11 / 31.43 / 32.34 dB), so the table is consistent
with published results.

| QF | Method | PSNR ↑ | SSIM ↑ | PSNR-B ↑ | LPIPS ↓ | DISTS ↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 10 | JPEG     | 25.69 | 0.743 | 24.20 | 0.301 | 0.239 |
|    | FBCNN    | 27.77 | 0.802 | 27.51 | 0.250 | 0.179 |
|    | SwinIR   | **28.06** | **0.809** | **27.82** | 0.239 | 0.172 |
|    | **JCAR-Net** | 27.42 | 0.790 | 27.15 | **0.191** | **0.114** |
| 20 | JPEG     | 28.06 | 0.826 | 26.49 | 0.180 | 0.165 |
|    | FBCNN    | 30.11 | 0.868 | 29.70 | 0.158 | 0.132 |
|    | SwinIR   | **30.45** | **0.874** | **30.07** | 0.152 | 0.127 |
|    | **JCAR-Net** | 29.71 | 0.859 | 29.24 | **0.120** | **0.078** |
| 30 | JPEG     | 29.37 | 0.862 | 27.84 | 0.129 | 0.132 |
|    | FBCNN    | 31.43 | 0.897 | 30.93 | 0.119 | 0.108 |
|    | SwinIR   | **31.82** | **0.902** | **31.36** | 0.113 | 0.105 |
|    | **JCAR-Net** | 31.01 | 0.889 | 30.42 | **0.089** | **0.062** |
| 40 | JPEG     | 30.28 | 0.882 | 28.83 | 0.101 | 0.113 |
|    | FBCNN    | 32.34 | 0.913 | 31.80 | 0.097 | 0.094 |
|    | SwinIR   | **32.75** | **0.917** | **32.25** | 0.092 | 0.091 |
|    | **JCAR-Net** | 31.92 | 0.905 | 31.27 | **0.070** | **0.053** |

Across the rest of the QF range, against the other blind single-model method:

| QF | Method | PSNR ↑ | SSIM ↑ | PSNR-B ↑ | LPIPS ↓ | DISTS ↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 50 | JPEG     | 31.03 | 0.897 | 29.67 | 0.082 | 0.098 |
|    | FBCNN    | **33.06** | **0.924** | **32.49** | 0.081 | 0.083 |
|    | **JCAR-Net** | 32.65 | 0.917 | 31.97 | **0.057** | **0.046** |
| 60 | JPEG     | 31.77 | 0.909 | 30.50 | 0.068 | 0.087 |
|    | FBCNN    | **33.77** | **0.933** | **33.16** | 0.068 | 0.073 |
|    | **JCAR-Net** | 33.35 | 0.927 | 32.65 | **0.046** | **0.040** |
| 70 | JPEG     | 32.77 | 0.924 | 31.68 | 0.051 | 0.073 |
|    | FBCNN    | **34.71** | **0.944** | **34.09** | 0.053 | 0.063 |
|    | **JCAR-Net** | 34.30 | 0.938 | 33.59 | **0.035** | **0.032** |
| 80 | JPEG     | 34.23 | 0.941 | 33.43 | 0.033 | 0.057 |
|    | FBCNN    | **36.02** | **0.956** | **35.40** | 0.036 | 0.048 |
|    | **JCAR-Net** | 35.64 | 0.952 | 34.96 | **0.023** | **0.025** |
| 90 | JPEG     | 36.86 | 0.963 | 36.44 | 0.014 | 0.033 |
|    | FBCNN    | **38.25** | **0.971** | **37.67** | 0.016 | 0.029 |
|    | **JCAR-Net** | 37.94 | 0.969 | 37.32 | **0.011** | **0.015** |

**Computational cost** — RTX 3060 Ti (8 GB), batch 1, latency in ms; GMACs
on a 256×256 input; TensorRT 11.5 engines built from onnxsim-simplified ONNX
graphs.

| Method | Params | GMACs | Input | PyTorch FP32 | PyTorch FP16 | TensorRT FP32 | TensorRT FP16 |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| FBCNN    | 71.9 M | 177.4 | 512×768   | 198.4  | 110.7 | 137.4  | 43.0 |
| SwinIR   | 11.5 M | 806.1 | 512×768   | 4370.0 | n/a¹  | 1526.7 | n/a¹ |
| **JCAR-Net** | **6.8 M** | **5.8** | 512×768 | **46.7** | **36.7** | **26.9** | **16.1** |
| FBCNN    | 71.9 M | 177.4 | 1080×1920 | 974.8  | 548.9 | OOM²   | 214.8 |
| SwinIR   | 11.5 M | 806.1 | 1080×1920 | OOM²   | OOM²  | OOM²   | OOM² |
| **JCAR-Net** | **6.8 M** | **5.8** | 1080×1920 | **243.2** | **188.7** | **136.5** | **81.7** |

¹ SwinIR works on a 0–255 input range and its activations overflow in FP16
(the FP16 output falls to 8.7 dB PSNR against FP32), so no FP16 timing is
reported. ² Out of memory on the 8 GB GPU (for TensorRT: no engine could be
built within the available device memory).

In short: JCAR-Net trails FBCNN by ~0.3–0.4 dB and SwinIR by ~0.6–0.8 dB
in PSNR, while achieving the best LPIPS and DISTS at every quality factor,
with **~30× fewer MACs than FBCNN and ~140× fewer than SwinIR**. With
TensorRT FP16 it restores a 512×768 image in 16 ms and a Full-HD frame in
82 ms.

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
- [x] Benchmark against FBCNN and SwinIR (quality and speed).
- [x] ONNX (onnxsim) / TensorRT FP32-FP16 speed benchmark.
- [ ] Add `Classic5` / `Urban100` benchmarks.

---

## Acknowledgements

- [NAFNet](https://arxiv.org/abs/2204.04676) — Chen et al., *Simple Baselines
  for Image Restoration*, ECCV 2022. JCAR-Net is a tiny NAFNet at heart.
- [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and
  [Flickr2K](https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar) for the training
  images.

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](./LICENSE) file for details.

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
