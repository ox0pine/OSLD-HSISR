"""Phase 1: Scale-free relational grouped latent codec training and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.codec.models import build_codec_model
from src.data.loaders import build_phase1_loader
from src.engines.common import (
    DEFAULT_AUGMENTATION,
    checkpoint_path,
    evaluate_sr_batch,
    mean_logs,
    output_dir,
    resolve_resume_path,
    resolve_rgb_bands,
    save_metric_csvs,
    save_visualization,
    summarize_metric_rows,
    tensor_chw_to_hwc_numpy,
)
from src.losses.reconstruction import CodecLoss
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import resolve_project_path
from src.utils.logging import setup_logger


class Phase1Trainer:
    def __init__(
        self,
        config: dict[str, Any],
        device: torch.device | str,
        *,
        epochs: int | None = None,
        resume: str | bool | None = None,
    ):
        self.config = config
        self.device = torch.device(device)
        self.phase_cfg = config["phase1"]
        self.total_epochs = int(epochs if epochs is not None else self.phase_cfg["epochs"])

        self.out_dir = output_dir(config, phase=1)
        self.logger = setup_logger("phase1", log_file=self.out_dir / "train.log")

        self.model = build_codec_model(config["codec"]).to(self.device)
        self.loss_fn = CodecLoss.from_config(config["codec"])
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.phase_cfg["lr"]),
            weight_decay=float(self.phase_cfg.get("weight_decay", 1.0e-5)),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.total_epochs,
            eta_min=float(self.phase_cfg.get("min_lr", 0.0)),
        )

        dataset_cfg = config["dataset"]
        self.train_loader = build_phase1_loader(
            dataset_cfg,
            "train",
            batch_size=int(self.phase_cfg["batch_size"]),
            augmentation=DEFAULT_AUGMENTATION,
        )
        self.val_loader = build_phase1_loader(dataset_cfg, "val", batch_size=1, shuffle=False)

        self.train_last_path = checkpoint_path(config, phase=1, kind="train_last")
        self.val_best_path = checkpoint_path(config, phase=1, kind="val_best")
        self.best_val_psnr = float("-inf")
        self.start_epoch = 1

        resume_path = resolve_resume_path(resume, self.train_last_path, Path(config.get("repo_root", ".")))
        if resume_path is not None:
            payload = load_checkpoint(resume_path, self.model, map_location=self.device, mode="model")
            if payload.get("optimizer_state_dict") is not None:
                self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            completed = int(payload.get("epoch", 0))
            sched_state = payload.get("scheduler_state_dict")
            if sched_state is not None and int(sched_state.get("T_max", -1)) == self.total_epochs:
                self.scheduler.load_state_dict(sched_state)
            else:
                for group in self.optimizer.param_groups:
                    group["initial_lr"] = float(group["lr"])
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=max(self.total_epochs - completed, 1),
                    eta_min=float(self.phase_cfg.get("min_lr", 0.0)),
                )
            self.best_val_psnr = float(payload.get("best_val_metric", float("-inf")))
            self.start_epoch = completed + 1
            self.logger.info("resumed phase1 from %s (epoch=%d, best_val_psnr=%.4f)", resume_path, completed, self.best_val_psnr)

    def _train_epoch(self) -> dict[str, float]:
        self.model.train()
        rows: list[dict[str, float]] = []
        for batch in self.train_loader:
            hr = batch["hr"].to(self.device)
            losses = self.loss_fn(self.model(hr), hr)
            self.optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            self.optimizer.step()
            rows.append({k: float(v.detach().cpu()) for k, v in losses.items()})
        return mean_logs(rows)

    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        self.model.eval()
        rows: list[dict[str, float]] = []
        for batch in self.val_loader:
            hr = batch["hr"].to(self.device)
            recon = self.model(hr).reconstruction
            rows.extend(evaluate_sr_batch(recon, hr, scale=1, data_range=1.0))
        return summarize_metric_rows(rows)

    def _save(self, path: Path, epoch: int, val_psnr: float, train_logs: dict[str, float], val_logs: dict[str, float]) -> None:
        save_checkpoint(
            path,
            self.model,
            self.optimizer,
            self.scheduler,
            epoch,
            val_psnr,
            self.config,
            best_val_metric=self.best_val_psnr,
            train_logs=train_logs,
            val_logs=val_logs,
        )

    def fit(self) -> None:
        if self.start_epoch > self.total_epochs:
            self.logger.info("already completed %d/%d epochs", self.start_epoch - 1, self.total_epochs)
            return
        for epoch in range(self.start_epoch, self.total_epochs + 1):
            train_logs = self._train_epoch()
            val_logs = self._validate()
            self.scheduler.step()
            val_psnr = float(val_logs["psnr"])
            is_best = val_psnr > self.best_val_psnr
            if is_best:
                self.best_val_psnr = val_psnr
            self.logger.info(
                "epoch=%d/%d train_loss=%.6f val_psnr=%.4f val_ssim=%.4f val_sam=%.4f val_ergas=%.4f",
                epoch,
                self.total_epochs,
                train_logs["total"],
                val_logs["psnr"],
                val_logs["ssim"],
                val_logs["sam"],
                val_logs["ergas"],
            )
            self._save(self.train_last_path, epoch, val_psnr, train_logs, val_logs)
            if is_best:
                self._save(self.val_best_path, epoch, val_psnr, train_logs, val_logs)


@torch.no_grad()
def evaluate_phase1(
    config: dict[str, Any],
    device: torch.device | str,
    *,
    checkpoint: str | Path | None = None,
    checkpoint_kind: str = "val_best",
    split: str = "test",
    save: bool = True,
) -> dict[str, float]:
    device = torch.device(device)
    ckpt_path = (
        resolve_project_path(config.get("repo_root", "."), checkpoint)
        if checkpoint is not None
        else checkpoint_path(config, phase=1, kind=checkpoint_kind)
    )
    model = build_codec_model(config["codec"]).to(device)
    load_checkpoint(ckpt_path, model, map_location=device, mode="model")
    model.eval()

    loader = build_phase1_loader(config["dataset"], split, batch_size=1, shuffle=False)
    eval_dir = output_dir(config, phase=1) / split
    rows: list[dict[str, Any]] = []
    for index, batch in enumerate(loader):
        hr = batch["hr"].to(device)
        recon = model(hr).reconstruction
        metric_rows = evaluate_sr_batch(recon, hr, scale=1, data_range=1.0)
        sample_ids = batch.get("sample_id", [str(index)])
        rows.extend({"sample_id": str(sid), **m} for sid, m in zip(sample_ids, metric_rows))
        if save and index < 4:
            target_hwc = tensor_chw_to_hwc_numpy(hr[0])
            pred_hwc = tensor_chw_to_hwc_numpy(recon[0])
            save_visualization(
                target_hwc,
                pred_hwc,
                eval_dir / "figures",
                sample_ids[0],
                resolve_rgb_bands(config["dataset"], target_hwc.shape[-1]),
                title="Phase 1 Codec",
            )
    summary = summarize_metric_rows(rows)
    if save:
        save_metric_csvs(eval_dir, rows, summary)
    return summary
