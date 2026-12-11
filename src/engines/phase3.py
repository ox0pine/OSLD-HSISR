"""Phase 3: One-step structured residual distillation training and NFE=1 evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.data.loaders import build_phase2_loader
from src.diffusion import StructuredResidualNormalizer, build_diffusion_model
from src.diffusion.distillation import build_initial_state, run_ddim_teacher
from src.diffusion.process.reconstruction import reconstruct_sr_from_residual
from src.diffusion.process.targets import StructuredCondition, StructuredLatentState
from src.engines.common import (
    DEFAULT_AUGMENTATION,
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
    set_trainable,
    summarize_metric_rows,
    tensor_chw_to_hwc_numpy,
)
from src.losses.diffusion import StructuredDistillationLoss
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import get_diffusion_config, resolve_project_path
from src.utils.logging import setup_logger

# Paper Table III unified Phase 3 distillation loss weights
PHASE3_DEFAULT_LOSSES = {
    "endpoint_weight": 1.0,
    "gt_latent_weight": 0.5,
    "boundary_weight": 0.5,
    "reconstruction_weight": 0.25,
    "reconstruction_cos_weight": 0.05,
}


def _student_timestep(process, teacher_steps: int, batch_size: int, device: torch.device) -> torch.Tensor:
    first_t = int(process.scheduler.build_inference_timesteps(teacher_steps, device=device, spacing="leading")[0].item())
    return torch.full((int(batch_size),), first_t, device=device, dtype=torch.long)


def _student_predict(
    model: torch.nn.Module,
    process,
    teacher_steps: int,
    initial: StructuredLatentState,
    condition: StructuredCondition,
) -> StructuredLatentState:
    timesteps = _student_timestep(process, teacher_steps, initial.z.shape[0], initial.device)
    model_output = model(initial, condition, timesteps)
    return process.scheduler.convert_model_output(
        model_output,
        initial,
        timesteps,
        parameterization="v_prediction",
    ).x0_pred


class Phase3Trainer:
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
        self.phase_cfg = config["phase3"]
        self.total_epochs = int(epochs if epochs is not None else self.phase_cfg["epochs"])

        self.out_dir = output_dir(config, phase=3, scale=self.scale)
        self.logger = setup_logger(f"phase3_x{self.scale}", log_file=self.out_dir / "train.log")

        self.codec, self.codec_checkpoint = load_frozen_codec(config, self.device)
        self.diffusion_cfg = get_diffusion_config(config, self.scale)
        self.process = build_diffusion_process(config)
        self.teacher_steps = int(self.diffusion_cfg.get("sample_steps", 5))

        self.model = build_diffusion_model(self.diffusion_cfg, self.codec.metadata).to(self.device)
        self.teacher = build_diffusion_model(self.diffusion_cfg, self.codec.metadata).to(self.device)

        teacher_ckpt = checkpoint_path(config, phase=2, scale=self.scale, kind="val_best")
        if not teacher_ckpt.exists():
            raise FileNotFoundError(f"Phase 2 teacher checkpoint not found: {teacher_ckpt}")
        teacher_payload = load_checkpoint(teacher_ckpt, self.teacher, map_location=self.device, mode="model")
        self.teacher_checkpoint = str(teacher_ckpt)
        self.model.load_state_dict(self.teacher.state_dict())
        set_trainable(self.teacher, False)
        self.teacher.eval()

        target_state = teacher_payload.get("target_normalizer_state")
        cond_state = teacher_payload.get("condition_normalizer_state")
        if target_state is None or cond_state is None:
            raise ValueError(f"Phase 2 teacher checkpoint missing normalizer states: {teacher_ckpt}")
        self.target_normalizer = StructuredResidualNormalizer.from_state_dict(target_state)
        self.condition_normalizer = StructuredResidualNormalizer.from_state_dict(cond_state)

        loss_cfg = {**PHASE3_DEFAULT_LOSSES, **self.phase_cfg.get("losses", {})}
        self.loss_fn = StructuredDistillationLoss.from_config(loss_cfg)
        self.optimizer = torch.optim.AdamW(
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
        self.train_loader = build_phase2_loader(
            dataset_cfg,
            "train",
            scale=self.scale,
            batch_size=int(self.phase_cfg["batch_size"]),
            augmentation=DEFAULT_AUGMENTATION,
        )
        self.val_loader = build_phase2_loader(dataset_cfg, "val", scale=self.scale, batch_size=1, shuffle=False)

        self.train_last_path = checkpoint_path(config, phase=3, scale=self.scale, kind="train_last")
        self.val_best_path = checkpoint_path(config, phase=3, scale=self.scale, kind="val_best")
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
            if payload.get("target_normalizer_state") is not None:
                self.target_normalizer = StructuredResidualNormalizer.from_state_dict(payload["target_normalizer_state"])
            if payload.get("condition_normalizer_state") is not None:
                self.condition_normalizer = StructuredResidualNormalizer.from_state_dict(payload["condition_normalizer_state"])
            self.best_val_psnr = float(payload.get("best_val_metric", float("-inf")))
            self.start_epoch = completed + 1
            self.logger.info("resumed phase3 from %s (epoch=%d, best_val_psnr=%.4f)", resume_path, completed, self.best_val_psnr)

    def _train_epoch(self) -> dict[str, float]:
        self.model.train()
        self.teacher.eval()
        self.codec.eval()
        rows: list[dict[str, float]] = []
        for batch in self.train_loader:
            hr, lr = batch["hr"].to(self.device), batch["lr"].to(self.device)
            target, cond_raw, _, lr_state = encode_hr_lr_residual(self.codec, hr, lr, scale=self.scale)
            target_norm = self.target_normalizer.normalize(target)
            cond = normalize_condition(cond_raw, self.condition_normalizer)
            teacher_out = run_ddim_teacher(
                self.teacher,
                cond,
                target_norm,
                self.process.scheduler,
                parameterization="v_prediction",
                num_steps=self.teacher_steps,
                eta=0.0,
                spacing="leading",
                init_mode="zero_normalized",
                init_noise_scale=0.0,
            )
            pred = _student_predict(self.model, self.process, self.teacher_steps, teacher_out.initial, cond)
            decoded_sr = reconstruct_sr_from_residual(self.codec, lr_state, self.target_normalizer.denormalize(pred))
            losses = self.loss_fn(pred, teacher_out.x0_prediction, gt=target_norm, decoded_sr=decoded_sr, decoded_hr=hr)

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
            hr, lr = batch["hr"].to(self.device), batch["lr"].to(self.device)
            cond_raw, lr_state, shape_like = encode_lr_condition(
                self.codec, lr, scale=self.scale, target_hw=(int(hr.shape[-2]), int(hr.shape[-1]))
            )
            cond = normalize_condition(cond_raw, self.condition_normalizer)
            initial = build_initial_state(shape_like, init_mode="zero_normalized", init_noise_scale=0.0)
            pred = _student_predict(self.model, self.process, self.teacher_steps, initial, cond)
            sr = reconstruct_sr_from_residual(self.codec, lr_state, self.target_normalizer.denormalize(pred))
            rows.extend(evaluate_sr_batch(sr, hr, scale=self.scale, data_range=1.0))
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
            target_normalizer_state=self.target_normalizer.export_state(),
            condition_normalizer_state=self.condition_normalizer.export_state(),
            codec_checkpoint=self.codec_checkpoint,
            phase2_teacher_checkpoint=self.teacher_checkpoint,
            teacher_steps=self.teacher_steps,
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
def evaluate_phase3(
    config: dict[str, Any],
    scale: int,
    device: torch.device | str,
    *,
    checkpoint: str | Path | None = None,
    checkpoint_kind: str = "val_best",
    split: str = "test",
    save: bool = True,
) -> dict[str, float]:
    scale = int(scale)
    device = torch.device(device)
    codec, _ = load_frozen_codec(config, device)
    diffusion_cfg = get_diffusion_config(config, scale)
    model = build_diffusion_model(diffusion_cfg, codec.metadata).to(device)
    process = build_diffusion_process(config)
    teacher_steps = int(diffusion_cfg.get("sample_steps", 5))

    ckpt_path = (
        resolve_project_path(config.get("repo_root", "."), checkpoint)
        if checkpoint is not None
        else checkpoint_path(config, phase=3, scale=scale, kind=checkpoint_kind)
    )
    payload = load_checkpoint(ckpt_path, model, map_location=device, mode="model")
    model.eval()
    target_norm = StructuredResidualNormalizer.from_state_dict(payload.get("target_normalizer_state"))
    cond_norm = StructuredResidualNormalizer.from_state_dict(payload.get("condition_normalizer_state"))

    loader = build_phase2_loader(config["dataset"], split, scale=scale, batch_size=1, shuffle=False)
    eval_dir = output_dir(config, phase=3, scale=scale) / split
    rows: list[dict[str, Any]] = []
    for index, batch in enumerate(loader):
        hr, lr = batch["hr"].to(device), batch["lr"].to(device)
        cond_raw, lr_state, shape_like = encode_lr_condition(
            codec, lr, scale=scale, target_hw=(int(hr.shape[-2]), int(hr.shape[-1]))
        )
        cond = normalize_condition(cond_raw, cond_norm)
        initial = build_initial_state(shape_like, init_mode="zero_normalized", init_noise_scale=0.0)
        pred = _student_predict(model, process, teacher_steps, initial, cond)
        residual = target_norm.denormalize(pred) if target_norm.enabled else pred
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
                title="Phase 3 (One-Step)",
            )
    summary = summarize_metric_rows(rows)
    if save:
        save_metric_csvs(eval_dir, rows, summary)
    return summary
