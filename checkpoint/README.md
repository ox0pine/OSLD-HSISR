# Checkpoints Directory

Training saves `train_last.pt` and `val_best.pt` automatically under this directory using validation-set model selection:

```text
checkpoint/
├── phase1/<Dataset>/{train_last.pt, val_best.pt}
├── phase2/<Dataset>/x{4,8}/{train_last.pt, val_best.pt}
└── phase3/<Dataset>/x{4,8}/{train_last.pt, val_best.pt}
```

- `train_last.pt`: latest epoch state for resuming training via `--resume`.
- `val_best.pt`: best validation checkpoint used by downstream phases and `scripts/evaluate.py`.
