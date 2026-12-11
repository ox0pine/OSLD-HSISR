# OSLD-HSISR

Official PyTorch implementation of **One-Step Structured Latent Diffusion for Hyperspectral Image Super-Resolution** (*IEEE Transactions on Geoscience and Remote Sensing*, 2026).

Mingyang Zhang, Bosong Tian, Xiangyu Wang, Shuang Wu, Yu Zhou, Fenlong Jiang, and Maoguo Gong

[![IEEE TGRS](https://img.shields.io/badge/IEEE%20TGRS-2026-00629B.svg)](https://doi.org/10.1109/TGRS.2026.3762546)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTGRS.2026.3762546-blue.svg)](https://doi.org/10.1109/TGRS.2026.3762546)
[![Code](https://img.shields.io/badge/GitHub-OSLD--HSISR-181717.svg?logo=github)](https://github.com/ox0pine/OSLD-HSISR)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Paper:** [IEEE Transactions on Geoscience and Remote Sensing (DOI: `10.1109/TGRS.2026.3762546`)](https://doi.org/10.1109/TGRS.2026.3762546)

## Framework

![OSLD-HSISR Framework](assets/framework.png)

- **Phase 1 — Structured Codec**: Scale-free relational grouped latent autoencoder encoding an HSI into group latents $Z$, boundary latents $Z^{bd}$, and global memory tokens $M$.
- **Phase 2 — Latent Residual Diffusion (Ours-P2)**: Models the grouped-boundary latent residual $(\Delta Z, \Delta Z^{bd})$ between HR and bicubic-upsampled LR under the frozen codec with DDIM-5 sampling.
- **Phase 3 — One-Step Distillation (Ours-P3)**: Distills the 5-step Phase 2 teacher into a one-step student ($\text{NFE}=1$).

## Installation

Python **3.10+** and CUDA-enabled PyTorch are recommended (paper environment: **PyTorch 2.6.0 + CUDA 12.4**).

```bash
conda create -n osld-hsisr python=3.10 -y && conda activate osld-hsisr
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Quick end-to-end verification on synthetic data (no dataset download required):

```bash
python scripts/verify_synthetic.py
```

## Dataset Preparation

Split raw `.mat` cubes for **Chikusei** (128 bands), **Houston2018** (50 bands), or **Pavia Centre** (102 bands) in pure Python (no MATLAB required; see [`dataset/README.md`](dataset/README.md)):

```bash
python scripts/prepare_dataset.py --dataset chikusei --raw-path raw_data/Chikusei/HyperspecVNIR_Chikusei_20140729.mat
python scripts/prepare_dataset.py --dataset houston2018 --raw-path raw_data/Houston2018/houston_hsi.mat
python scripts/prepare_dataset.py --dataset pavia_centre --raw-path raw_data/Pavia_Centre/Pavia.mat
```

## Training & Evaluation

Each benchmark dataset is configured in a single YAML file under `configs/` (`chikusei.yaml`, `houston2018.yaml`, `pavia_centre.yaml`). Training selects checkpoints strictly on the validation split (`val_best.pt`).

```bash
# Train all 3 phases sequentially (example: Pavia Centre x4)
python scripts/train.py --config configs/pavia_centre.yaml --phase all --scale 4

# Evaluate all 3 phases on the test split
python scripts/evaluate.py --config configs/pavia_centre.yaml --phase all --scale 4
```

Or run individual phases (`--phase 1|2|3`, `--scale 4|8`):

```bash
python scripts/train.py --config configs/chikusei.yaml --phase 1
python scripts/train.py --config configs/chikusei.yaml --phase 2 --scale 4
python scripts/train.py --config configs/chikusei.yaml --phase 3 --scale 4

python scripts/evaluate.py --config configs/chikusei.yaml --phase 3 --scale 4
```

## Citation

If you find this work helpful, please cite our paper:

```bibtex
@article{zhang2026osld,
  title   = {One-Step Structured Latent Diffusion for Hyperspectral Image Super-Resolution},
  author  = {Zhang, Mingyang and Tian, Bosong and Wang, Xiangyu and Wu, Shuang and Zhou, Yu and Jiang, Fenlong and Gong, Maoguo},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {64},
  year    = {2026},
  doi     = {10.1109/TGRS.2026.3762546},
  url     = {https://doi.org/10.1109/TGRS.2026.3762546}
}
```
