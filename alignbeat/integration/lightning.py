"""Minimal PyTorch Lightning integration for Stage 1 A3+count acoustic training."""

from __future__ import annotations

import torch

from alignbeat.model.tracker import MeasureThisTracker
from alignbeat.training.four_class_criterion import FourClassSubsetCriterion
from alignbeat.training.measure_this import calibrate_count_alpha, event_count_losses
from beat_this.model.pl_module import PLBeatThis


class PLMeasureThis(PLBeatThis):
    """Four-class A3+count Lightning module reusing Beat This optimization and validation."""

    def __init__(
        self,
        *,
        spect_dim: int = 128,
        fps: int = 50,
        transformer_dim: int = 512,
        ff_mult: int = 4,
        n_layers: int = 6,
        stem_dim: int = 32,
        dropout: dict | None = None,
        lr: float = 0.0003,
        weight_decay: float = 0.01,
        head_dim: int = 32,
        warmup_steps: int = 1000,
        max_epochs: int = 20,
        eval_trim_beats: int = 5,
        sum_head: bool = True,
        partial_transformers: bool = True,
        num_candidates: int = 1500,
        train_length: int = 1500,
        attention_layers: int = 2,
        detect_tau: float = 0.5,
        gamma: float = 1.0,
        meter_prior: dict | None = None,
        count_encoder_grad_ratio: float = 0.1,
    ):
        dropout = {"frontend": 0.1, "transformer": 0.2} if dropout is None else dropout
        super().__init__(
            spect_dim=spect_dim,
            fps=fps,
            transformer_dim=transformer_dim,
            ff_mult=ff_mult,
            n_layers=n_layers,
            stem_dim=stem_dim,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            head_dim=head_dim,
            warmup_steps=warmup_steps,
            max_epochs=max_epochs,
            use_dbn=False,
            eval_trim_beats=eval_trim_beats,
            sum_head=sum_head,
            partial_transformers=partial_transformers,
            alignbeat=False,
        )
        self.save_hyperparameters()
        self.count_encoder_grad_ratio = float(count_encoder_grad_ratio)
        self.register_buffer("subdivision_count_alpha", torch.zeros((), dtype=torch.float32))
        self.register_buffer("subdivision_count_alpha_ready", torch.zeros((), dtype=torch.bool))

        self.model = MeasureThisTracker(
            transformer_dim=transformer_dim,
            num_candidates=num_candidates,
            train_length=train_length,
            attention_layers=attention_layers,
            spect_dim=spect_dim,
            ff_mult=ff_mult,
            stem_dim=stem_dim,
            n_layers=n_layers,
            head_dim=head_dim,
            dropout=dropout,
            sum_head=sum_head,
            partial_transformers=partial_transformers,
        )
        self.subset_criterion = FourClassSubsetCriterion(
            window_seconds=train_length / float(fps),
            gamma=gamma,
            meter_prior=meter_prior,
        )
        self.decode_kwargs = {
            "detect_tau": float(detect_tau),
            "read_out": "per_event",
            "stitch_border": None,
        }

    def training_step(self, batch, batch_idx):
        prediction = self.model(batch["spect"])
        event_loss, count_loss, has_count = event_count_losses(
            self.model, self.subset_criterion, batch, prediction, fps=self.fps
        )
        if has_count and not bool(self.subdivision_count_alpha_ready.item()):
            alpha = calibrate_count_alpha(
                self.model, event_loss, count_loss, ratio=self.count_encoder_grad_ratio
            )
            with torch.no_grad():
                self.subdivision_count_alpha.fill_(alpha)
                self.subdivision_count_alpha_ready.fill_(True)
        total = event_loss + self.subdivision_count_alpha * count_loss
        batch_size = len(batch["spect"])
        self.log("train_loss", total.detach(), prog_bar=True, on_step=False, on_epoch=True, batch_size=batch_size, sync_dist=True)
        self.log("train_event_loss", event_loss.detach(), on_step=False, on_epoch=True, batch_size=batch_size, sync_dist=True)
        self.log("train_count_loss", count_loss.detach(), on_step=False, on_epoch=True, batch_size=batch_size, sync_dist=True)
        return total
