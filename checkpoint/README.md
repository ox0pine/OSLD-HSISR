# Checkpoints Directory

Training saves checkpoints automatically under this directory using strict validation-set model selection (`train_last.pt` and `val_best.pt`):

```text
checkpoint/
├── phase1/<Dataset>/{train_last.pt, val_best.pt}
├── phase2/<Dataset>/x{4,8}/{train_last.pt, val_best.pt}
└── phase3/<Dataset>/x{4,8}/{train_last.pt, val_best.pt}
```

- `train_last.pt`: latest epoch state (used when passing `--resume`).
- `val_best.pt`: best validation-selected checkpoint (used by downstream phases and `scripts/evaluate.py`).
