# Datasets Directory

Use [`../scripts/prepare_dataset.py`](../scripts/prepare_dataset.py) to split raw hyperspectral cubes into `train/`, `val/`, and `test/` splits in pure Python.

## Preprocessing & Splitting Commands

```bash
python scripts/prepare_dataset.py \
  --dataset chikusei \
  --raw-path raw_data/Chikusei/HyperspecVNIR_Chikusei_20140729.mat

python scripts/prepare_dataset.py \
  --dataset houston2018 \
  --raw-path raw_data/Houston2018/houston_hsi.mat

python scripts/prepare_dataset.py \
  --dataset pavia_centre \
  --raw-path raw_data/Pavia_Centre/Pavia.mat
```

Run `python scripts/prepare_dataset.py --help` to view all CLI options.

## Benchmark Partition Protocol

| Dataset | Bands | Valid Region | Test Split | Train Patches | Validation Split |
| --- | ---: | --- | --- | --- | ---: |
| **Chikusei** | 128 | Center `2304 x 2048`, rows `106:2410`, cols `143:2191` | Top `512 x 2048` -> 16 crops of `256 x 256` | Remaining rows -> `64 x 64`, stride `32` | 10%, `seed=42` |
| **Houston2018** | 50 | Full `1202 x 4768` | Top-left `256 x 2048` -> 32 crops of `128 x 128` | Remaining rows -> `64 x 64`, stride `32` | 10%, `seed=42` |
| **Pavia Centre** | 102 | Full scene | Left `1024 x 128` strip -> 8 crops of `128 x 128` | Remaining cols -> `64 x 64`, stride `32` | 10%, `seed=42` |

## Expected Directory Layout

```text
dataset/
├── Chikusei/
│   ├── train/
│   │   └── block_Chikusei_*.mat    # hr 64x64x128, lrx4, lrx8
│   ├── val/
│   │   └── block_Chikusei_*.mat
│   └── test/
│       └── Chikusei_test.mat       # stacked 16x256x256x128 + lrx4, lrx8
├── Houston2018/
│   ├── train/
│   ├── val/
│   └── test/
│       └── Houston2018_test.mat    # stacked 32x128x128x50 + lrx4, lrx8
└── Pavia_Centre/
    ├── train/
    ├── val/
    └── test/
        └── Pavia_Centre_test.mat   # stacked 8x128x128x102 + lrx4, lrx8
```

All arrays are saved as `float32` normalized to `[0, 1]` with the spectral dimension last: `H x W x C` for patches and `N x H x W x C` for stacked test sets. Multi-scale LR inputs `lrx4` and `lrx8` use antialiased bicubic downsampling matching MATLAB `imresize`.
