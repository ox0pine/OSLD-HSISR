"""Phase 2: Structured latent residual diffusion training and DDIM evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.data.loaders import build_phase2_loader
from src.diffusion import StructuredResidualNormalizer, build_diffusion_model
from src.diffusion.process.reconstruction import reconstruct_sr_from_residual
from src.diffusion.process.targets import randn_like_structured_state
from src.diffusion.samplers import StructuredDDIMSampler
from src.engines.common import (
    DEFAULT_AUGMENTATION,
    apply_condition_dropout,
    build_diffusion_process,
    checkpoint_path,
    encode_hr_lr_residual,
    encode_lr_condition,
    evaluate_sr_batch,
    load_frozen_codec,
    mean_logs,
    normalize_condition,
    output_dir,
    resolve_resume_path,
    resolve_rgb_bands,
    save_metric_csvs,
    save_visualization,
    summarize_metric_rows,
    tensor_chw_to_hwc_numpy,
)
from src.losses.diffusion import StructuredDiffusionLoss
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import get_diffusion_config, resolve_project_path
from src.utils.logging import setup_logger

# Paper Table III unified Phase 2 loss weights
PHASE2_DEFAULT_LOSSES = {
    "diffusion_weight": 1.0,
    "z_weight": 1.0,
    "b_weight": 0.5,
    "x0_weight": 0.1,
    "decode_recon_weight": 0.25,
    "decode_recon_type": "l1",
    "decode_sam_weight": 0.05,
    "latent_reg_weight": 1.0e-4,
    "min_snr_gamma": 5.0,
}


class Phase2Trainer:
    def __init__(
        self,
        config: dict[str, Any],
        scale: int,
        device: torch.device | str,
        *,
        epochs: int | None = None,
        resume: str | bool | None = None,
    ):
        self.config = config
        self.scale = int(scale)
        self.device = torch.device(device)
        self.phase_cfg = config["phase2"]
        self.scale_cfg = self.phase_cfg["scales"][f"x{self.scale}"]
        self.total_epochs = int(epochs if epochs is not None else self.phase_cfg["epochs"])

        self.out_dir = output_dir(config, phase=2, scale=self.scale)
        self.logger = setup_logger(f"phase2_x{self.scale}", log_file=self.out_dir / "train.log")

        self.codec, self.codec_checkpoint = load_frozen_codec(config, self.device)
        self.diffusion_cfg = get_diffusion_config(config, self.scale)
        self.model = build_diffusion_model(self.diffusion_cfg, self.codec.metadata).to(self.device)
        self.process = build_diffusion_process(config)
        self.sample_steps = int(self.diffusion_cfg.get("sample_steps", 5))
        self.cond_dropout = float(self.diffusion_cfg.get("condition_dropout", 0.2))

        loss_cfg = {**PHASE2_DEFAULT_LOSSES, **self.phase_cfg.get("losses", {})}
        self.min_snr_gamma = float(loss_cfg.get("min_snr_gamma", 5.0))
        self.loss_fn = StructuredDiffusionLoss.from_config(loss_cfg)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.scale_cfg["lr"]),
            weight_decay=float(self.phase_cfg.get("weight_decay", 1.0e-5)),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.total_epochs,
            eta_min=float(self.scale_cfg.get("min_lr", 0.0)),
        )

        dataset_cfg = config["dataset"]
        self.batch_size = int(self.scale_cfg["batch_size"])
        self.train_loader = build_phase2_loader(
            dataset_cfg,
            "train",
            scale=self.scale,
            batch_size=self.batch_size,
            augmentation=DEFAULT_AUGMENTATION,
        )
        self.val_loader = build_phase2_loader(dataset_cfg, "val", scale=self.scale, batch_size=1, shuffle=False)

        self.train_last_path = checkpoint_path(config, phase=2, scale=self.scale, kind="train_last")
        self.val_best_path = checkpoint_path(config, phase=2, scale=self.scale, kind="val_best")
        self.best_val_psnr = float("-inf")
        self.start_epoch = 1
        self.target_normalizer: StructuredResidualNormalizer | None = None
        self.condition_normalizer: StructuredResidualNormalizer | None = None

        resume_path = resolve_resume_path(resume, self.train_last_path, Path(config.get("repo_root", ".")))
        if resume_path is not None:
            self._resume(resume_path)
        if self.target_normalizer is None or self.condition_normalizer is None:
            self._fit_normalizers()

    def _resume(self, path: Path) -> None:
        payload = load_checkpoint(path, self.model, map_location=self.device, mode="model")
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
                eta_min=float(self.scale_cfg.get("min_lr", 0.0)),
            )
        if payload.get("target_normalizer_state") is not None:
            self.target_normalizer = StructuredResidualNormalizer.from_state_dict(payload["target_normalizer_state"])
        if payload.get("condition_normalizer_state") is not None:
            self.condition_normalizer = StructuredResidualNormalizer.from_state_dict(payload["condition_normalizer_state"])
        self.best_val_psnr = float(payload.get("best_val_metric", float("-inf")))
        self.start_epoch = completed + 1
        self.logger.info("resumed phase2 from %s (epoch=%d, best_val_psnr=%.4f)", path, completed, self.best_val_psnr)

    @torch.no_grad()
    def _fit_normalizers(self) -> None:
        normalizer = StructuredResidualNormalizer()
        scan_loader = build_phase2_loader(
            self.config["dataset"],
            "train",
            scale=self.scale,
            batch_size=self.batch_size,
            shuffle=False,
        )
        for batch in scan_loader:
            target, _, _, _ = encode_hr_lr_residual(self.codec, batch["hr"].to(self.device), batch["lr"].to(self.device), scale=self.scale)
            normalizer.update(target)
        normalizer.finalize()
        self.target_normalizer = normalizer
        self.condition_normalizer = normalizer.clone_for_condition_scale()

    def _min_snr_weight(self, timesteps: torch.Tensor, reference: torch.Tensor) -> torch.Tensor | None:
        if self.min_snr_gamma <= 0.0:
            return None
        snr = self.process.compute_snr(timesteps, reference=reference)
        return torch.minimum(snr, snr.new_full(snr.shape, self.min_snr_gamma)) / snr.clamp_min(1.0e-8)

    def _forward_loss(self, hr: torch.Tensor, lr: torch.Tensor) -> dict[str, torch.Tensor]:
        assert self.target_normalizer is not None and self.condition_normalizer is not None
        target, cond_raw, _, lr_state = encode_hr_lr_residual(self.codec, hr, lr, scale=self.scale)
        target_norm = self.target_normalizer.normalize(target)
        cond = apply_condition_dropout(normalize_condition(cond_raw, self.condition_normalizer), self.cond_dropout)
        timesteps = self.process.sample_timesteps(hr.shape[0], self.device)
        noise = randn_like_structured_state(target_norm)
        noisy = self.process.q_sample(target_norm, timesteps, noise)
        pred = self.model(noisy, cond, timesteps)
        v_target = self.process.compute_training_target(target_norm, noise, timesteps, parameterization="v_prediction")
        converted = self.process.convert_model_output(pred, noisy, timesteps, parameterization="v_prediction")
        residual_pred = self.target_normalizer.denormalize(converted.x0_pred)
        decoded_sr = reconstruct_sr_from_residual(self.codec, lr_state, residual_pred)
        return self.loss_fn(
            pred,
            v_target,
            sample_weight=self._min_snr_weight(timesteps, target_norm.z),
            x0_prediction=converted.x0_pred,
            x0_target=target_norm,
            decoded_sr=decoded_sr,
            decoded_hr=hr,
        )

    def _train_epoch(self) -> dict[str, float]:
        self.model.train()
        rows: list[dict[str, float]] = []
        for batch in self.train_loader:
            losses = self._forward_loss(batch["hr"].to(self.device), batch["lr"].to(self.device))
            self.optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            self.optimizer.step()
            rows.append({k: float(v.detach().cpu()) for k, v in losses.items()})
        return mean_logs(rows)

    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        assert self.target_normalizer is not None and self.condition_normalizer is not None
        self.model.eval()
        sampler = StructuredDDIMSampler(self.process.scheduler, parameterization="v_prediction")
        rows: list[dict[str, float]] = []
        for batch in self.val_loader:
            hr, lr = batch["hr"].to(self.device), batch["lr"].to(self.device)
            cond_raw, lr_state, shape_like = encode_lr_condition(
                self.codec, lr, scale=self.scale, target_hw=(int(hr.shape[-2]), int(hr.shape[-1]))
            )
            cond = normalize_condition(cond_raw, self.condition_normalizer)
            out = sampler.sample(
                self.model, cond, shape_like, num_steps=self.sample_steps, eta=0.0, spacing="leading", init_mode="zero_normalized"
            )
            sr = reconstruct_sr_from_residual(self.codec, lr_state, self.target_normalizer.denormalize(out.x0_prediction))
            rows.extend(evaluate_sr_batch(sr, hr, scale=self.scale, data_range=1.0))
        return summarize_metric_rows(rows)

    def _save(self, path: Path, epoch: int, val_psnr: float, train_logs: dict[str, float], val_logs: dict[str, float]) -> None:
        assert self.target_normalizer is not None and self.condition_normalizer is not None
        save_checkpoint(
            path,
            self.model,
            self.optimizer,
            self.scheduler,
            epoch,
            val_psnr,
            self.config,
            target_normalizer_state=self.target_normalizer.export_state(),
            condition_normalizer_state=self.condition_normalizer.export_state(),
            codec_checkpoint=self.codec_checkpoint,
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
            self.scheduler.step()
            val_logs = self._validate()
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
def evaluate_phase2(
    config: dict[str, Any],
    scale: int,
    device: torch.device | str,
    *,
    checkpoint: str | Path | None = None,
    checkpoint_kind: str = "val_best",
    split: str = "test",
    sample_steps: int | None = None,
    save: bool = True,
) -> dict[str, float]:
    scale = int(scale)
    device = torch.device(device)
    codec, _ = load_frozen_codec(config, device)
    diffusion_cfg = get_diffusion_config(config, scale)
    model = build_diffusion_model(diffusion_cfg, codec.metadata).to(device)
    process = build_diffusion_process(config)

    ckpt_path = (
        resolve_project_path(config.get("repo_root", "."), checkpoint)
        if checkpoint is not None
        else checkpoint_path(config, phase=2, scale=scale, kind=checkpoint_kind)
    )
    payload = load_checkpoint(ckpt_path, model, map_location=device, mode="model")
    model.eval()
    target_norm = StructuredResidualNormalizer.from_state_dict(payload.get("target_normalizer_state"))
    cond_norm = StructuredResidualNormalizer.from_state_dict(payload.get("condition_normalizer_state"))
    sampler = StructuredDDIMSampler(process.scheduler, parameterization="v_prediction")
    steps = int(sample_steps if sample_steps is not None else diffusion_cfg.get("sample_steps", 5))

    loader = build_phase2_loader(config["dataset"], split, scale=scale, batch_size=1, shuffle=False)
    eval_dir = output_dir(config, phase=2, scale=scale) / split
    rows: list[dict[str, Any]] = []
    for index, batch in enumerate(loader):
        hr, lr = batch["hr"].to(device), batch["lr"].to(device)
        cond_raw, lr_state, shape_like = encode_lr_condition(
            codec, lr, scale=scale, target_hw=(int(hr.shape[-2]), int(hr.shape[-1]))
        )
        cond = normalize_condition(cond_raw, cond_norm)
        out = sampler.sample(
            model, cond, shape_like, num_steps=steps, eta=0.0, spacing="leading", init_mode="zero_normalized"
        )
        residual = target_norm.denormalize(out.x0_prediction) if target_norm.enabled else out.x0_prediction
        sr = reconstruct_sr_from_residual(codec, lr_state, residual)

        metric_rows = evaluate_sr_batch(sr, hr, scale=scale, data_range=1.0)
        sample_ids = batch.get("sample_id", [str(index)])
        rows.extend({"sample_id": str(sid), **m} for sid, m in zip(sample_ids, metric_rows))
        if save and index < 4:
            target_hwc = tensor_chw_to_hwc_numpy(hr[0])
            pred_hwc = tensor_chw_to_hwc_numpy(sr[0])
            save_visualization(
                target_hwc,
                pred_hwc,
                eval_dir / "figures",
                sample_ids[0],
                resolve_rgb_bands(config["dataset"], target_hwc.shape[-1]),
                title=f"Phase 2 (DDIM-{steps})",
            )
    summary = summarize_metric_rows(rows)
    if save:
        save_metric_csvs(eval_dir, rows, summary)
    return summary
