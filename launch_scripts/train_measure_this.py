#!/usr/bin/env python3
"""Unified three-stage training launcher for Measure This! (acoustic, continuation, readout)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from alignbeat.constants import BPM_MAX
from alignbeat.integration.data import AlignBeatDataModule
from alignbeat.integration.lightning import PLMeasureThis
from alignbeat.model.meter import MetricalReadout
from alignbeat.model.tracker import MeasureThisTracker
from alignbeat.training.four_class_criterion import FourClassSubsetCriterion
from alignbeat.training.measure_this import event_count_losses
from alignbeat.training.meter import (
    build_batch_metrical_masks,
    load_expanded_metrical_manifest,
    load_external_metrical_manifest,
    normalized_meter_loss,
    partial_metrical_nll,
)
from alignbeat.training.priors import get_train_meter_prior


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def continuation_lr(step: int) -> float:
    if step < 100:
        return (step + 1) / 100.0
    progress = min(1.0, (step - 100) / 1900.0)
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))


def readout_lr(step: int) -> float:
    if step < 100:
        return (step + 1) / 100.0
    progress = min(1.0, (step - 100) / 900.0)
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))


def make_external_batch(items: list[dict], train_length: int = 1500) -> dict:
    spect = torch.zeros(len(items), train_length, 128, dtype=torch.float32)
    padding = torch.zeros(len(items), train_length, dtype=torch.bool)
    for i, item in enumerate(items):
        start = item["start_frame"]
        valid = item["valid_frames"]
        array = np.load(item["spect_path"], mmap_mode="r")
        spect[i, :valid] = torch.from_numpy(
            np.array(array[start : start + valid], dtype=np.float32)
        )
        padding[i, :valid] = True
    return {
        "spect": spect,
        "padding_mask": padding,
        "dataset": [item["dataset"] for item in items],
        "spect_path": [item["spect_path"] for item in items],
        "start_frame": torch.tensor(
            [item["start_frame"] for item in items], dtype=torch.long
        ),
        "four_class_eval_regions": ["[]"] * len(items),
    }


def load_beat_this_encoder(pl_model: PLMeasureThis, checkpoint_path: Path, fold: int) -> None:
    blob = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    src = blob.get("state_dict", blob)
    if "model.task_heads.beat_downbeat_lin.weight" not in src:
        raise ValueError("source lacks the upstream Beat This task-head signature")
    if any("task_heads.head.class_head" in k or "subset" in k for k in src):
        raise ValueError("source contains a trained AlignBeat candidate head")
    expected_name = f"beat_this-fold{fold}.ckpt"
    if checkpoint_path.name != expected_name:
        raise ValueError(f"expected fold-matched Beat This checkpoint {expected_name}")
    own = pl_model.state_dict()
    transfer = {
        k: v
        for k, v in src.items()
        if (k.startswith("model.frontend") or k.startswith("model.transformer_blocks"))
        and k in own
        and own[k].shape == v.shape
    }
    if not transfer:
        raise ValueError(f"no matching encoder tensors found in {checkpoint_path}")
    pl_model.load_state_dict(transfer, strict=False)


def load_tracker_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[MeasureThisTracker, float]:
    blob = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = blob.get("model_state_dict", blob.get("state_dict"))
    if state is None:
        raise KeyError(f"checkpoint {checkpoint_path} has neither model_state_dict nor state_dict")
    alpha = float(
        blob.get("subdivision_count_alpha", state.get("subdivision_count_alpha", 0.0))
    )
    if any(k.startswith("model.") for k in state):
        state = {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}
    model = MeasureThisTracker().to(device)
    model.load_state_dict(state, strict=True)
    return model, alpha


def build_datamodule(args, num_workers: int) -> AlignBeatDataModule:
    dm = AlignBeatDataModule(
        data_dir=str(args.data_dir),
        batch_size=args.batch_size,
        train_length=1500,
        num_workers=num_workers,
        augmentations={},
        fold=args.fold,
        predict_datasplit="val",
        test_dataset="gtzan",
        four_class=True,
        sd_supervision="full",
        sd_label_root=str(args.sd_label_root),
        expanded_s1_manifest=str(args.expanded_s1_manifest),
        composition_balanced=True,
    )
    dm.setup(stage="fit")
    return dm


def run_acoustic(args) -> None:
    seed_everything(args.seed, workers=True)
    dm = build_datamodule(args, num_workers=args.num_workers)
    meter_prior = get_train_meter_prior(
        dm.train_dataset.items, (2, 3, 4, 5, 6, 8), bpm_max=BPM_MAX
    )
    pl_model = PLMeasureThis(
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_epochs=args.max_epochs,
        meter_prior=meter_prior,
    )
    load_beat_this_encoder(pl_model, Path(args.init_encoder_from), args.fold)

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename=f"fold{args.fold}-best",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]
    trainer = Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        devices=[args.gpu],
        num_sanity_val_steps=1,
        callbacks=callbacks,
        log_every_n_steps=1,
        precision="16-mixed",
        accumulate_grad_batches=1,
        check_val_every_n_epoch=1,
        default_root_dir=str(out_dir),
    )
    trainer.fit(pl_model, dm)


def run_continuation(args) -> None:
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    dm = build_datamodule(args, num_workers=0)

    set_all_seeds(args.seed)
    model, count_alpha = load_tracker_from_checkpoint(Path(args.init_checkpoint), device)
    model.requires_grad_(True)
    use_meter = args.objective == "event-count-meter"
    meter_head = MetricalReadout().to(device) if use_meter else None

    if use_meter:
        exp_v2 = load_expanded_metrical_manifest(args.expanded_metrical_manifest)
        if args.audit_json:
            audit = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
            arm_audit = audit[f"fold_{args.fold}"]["A5"]
            gw = arm_audit["g_weights"]
            g_weights = [gw["G2"], gw["G3"], gw["G4"]]
            c_a = float(arm_audit["c_a_normalization_vs_A4"])
        else:
            g_weights = [float(x) for x in args.g_weights]
            c_a = float(args.meter_scale)
    else:
        exp_v2, g_weights, c_a = None, None, 0.0

    set_all_seeds(args.seed)
    if hasattr(dm, "_expansion_sampler"):
        dm._expansion_sampler.epoch = 0
    train_loader = dm.train_dataloader()
    train_iter = iter(train_loader)

    criterion = FourClassSubsetCriterion(window_seconds=1500 / 50.0, gamma=1.0)
    params = list(model.parameters()) + (list(meter_head.parameters()) if meter_head else [])
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, continuation_lr)

    for _step in range(1, args.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        batch_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        batch_dev["spect"] = batch_dev["spect"].float()

        model.train()
        if meter_head is not None:
            meter_head.train()
        optimizer.zero_grad()

        prediction = model(batch_dev["spect"])
        event_loss, count_loss, _ = event_count_losses(model, criterion, batch_dev, prediction, fps=50)
        loss = event_loss + count_alpha * count_loss
        if meter_head is not None:
            masks = build_batch_metrical_masks(batch_dev, fps=50.0, expanded_metrical_by_key=exp_v2)
            meter_logits = meter_head(prediction["encoder_features"])
            meter_loss = partial_metrical_nll(
                meter_logits, masks, batch_dev["padding_mask"], g_weights=g_weights
            )
            loss = loss + c_a * meter_loss
        loss.backward()
        optimizer.step()
        scheduler.step()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "A5" if use_meter else "A0"
    ckpt = {
        "step": args.steps,
        "fold": args.fold,
        "objective": args.objective,
        "model_state_dict": model.state_dict(),
        "subdivision_count_alpha": count_alpha,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    if meter_head is not None:
        ckpt["seg_head_state_dict"] = meter_head.state_dict()
        ckpt["g_weights"] = g_weights
        ckpt["c_a"] = c_a
    torch.save(ckpt, out_dir / f"fold{args.fold}_{tag}_step{args.steps:04d}.pt")


def run_readout(args) -> None:
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    dm = build_datamodule(args, num_workers=0)

    model, _ = load_tracker_from_checkpoint(Path(args.a5_checkpoint), device)
    model.eval()
    model.requires_grad_(False)

    exp_v3 = load_expanded_metrical_manifest(args.expanded_metrical_manifest)
    ext_v3 = load_external_metrical_manifest(args.external_metrical_manifest, fold=args.fold)
    schedule = json.loads(Path(args.schedule_json).read_text(encoding="utf-8"))
    w_i = [schedule["w_I"]["G2"], schedule["w_I"]["G3"], schedule["w_I"]["G4"]]
    z_i = float(schedule["Z_I"])
    b2 = schedule["supplemental"]["B2"]
    w_e = [b2["w_E"]["G2"], b2["w_E"]["G3"], b2["w_E"]["G4"]]
    z_e = float(b2["Z_E"])
    ext_schedule = b2["schedule"]

    set_all_seeds(args.seed)
    internal_head = MetricalReadout()
    external_head = MetricalReadout()
    external_head.load_state_dict(internal_head.state_dict())
    internal_head = internal_head.to(device)
    external_head = external_head.to(device)

    opt_i = torch.optim.AdamW(internal_head.parameters(), lr=1e-4, weight_decay=0.01)
    opt_ie = torch.optim.AdamW(external_head.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler_i = torch.optim.lr_scheduler.LambdaLR(opt_i, readout_lr)
    scheduler_ie = torch.optim.lr_scheduler.LambdaLR(opt_ie, readout_lr)

    set_all_seeds(args.seed)
    if hasattr(dm, "_expansion_sampler"):
        dm._expansion_sampler.epoch = 0
    train_loader = dm.train_dataloader()
    train_iter = iter(train_loader)

    for step in range(1, args.steps + 1):
        try:
            batch_i = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch_i = next(train_iter)
        batch_i_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch_i.items()}
        masks_i = build_batch_metrical_masks(batch_i_dev, fps=50.0, expanded_metrical_by_key=exp_v3)
        padding_i = batch_i_dev["padding_mask"]

        batch_e = make_external_batch(ext_schedule[step - 1])
        batch_e_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch_e.items()}
        masks_e = build_batch_metrical_masks(batch_e_dev, fps=50.0, external_metrical_by_key=ext_v3)
        padding_e = batch_e_dev["padding_mask"]

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            features_i = model(batch_i_dev["spect"].float())["encoder_features"].float()
            features_e = model(batch_e_dev["spect"].float())["encoder_features"].float()

        internal_head.train()
        opt_i.zero_grad()
        loss_i = normalized_meter_loss(
            internal_head, features_i, masks_i, padding_i, g_weights=w_i, normalizer=z_i
        )
        loss_i.backward()
        opt_i.step()
        scheduler_i.step()

        external_head.train()
        opt_ie.zero_grad()
        loss_ie_i = normalized_meter_loss(
            external_head, features_i, masks_i, padding_i, g_weights=w_i, normalizer=z_i
        )
        loss_ie_i.backward()
        loss_ie_e = normalized_meter_loss(
            external_head, features_e, masks_e, padding_e, g_weights=w_e, normalizer=z_e
        )
        loss_ie_e.backward()
        opt_ie.step()
        scheduler_ie.step()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": args.steps,
            "fold": args.fold,
            "head_state_dict": internal_head.state_dict(),
            "optimizer_state_dict": opt_i.state_dict(),
            "scheduler_state_dict": scheduler_i.state_dict(),
        },
        out_dir / f"fold{args.fold}_C0-I_step{args.steps:04d}.pt",
    )
    torch.save(
        {
            "step": args.steps,
            "fold": args.fold,
            "head_state_dict": external_head.state_dict(),
            "optimizer_state_dict": opt_ie.state_dict(),
            "scheduler_state_dict": scheduler_ie.state_dict(),
        },
        out_dir / f"fold{args.fold}_C0-IE_step{args.steps:04d}.pt",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Measure This! stages cleanly.")
    sub = parser.add_subparsers(dest="stage", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-dir", type=Path, required=True)
        p.add_argument("--sd-label-root", type=Path, required=True)
        p.add_argument("--expanded-s1-manifest", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--fold", type=int, required=True, choices=[0, 5])
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--gpu", type=int, default=0)
        p.add_argument("--batch-size", type=int, default=8)

    p_ac = sub.add_parser("acoustic", help="Stage 1: A3+count acoustic training.")
    add_common(p_ac)
    p_ac.add_argument("--init-encoder-from", type=Path, required=True)
    p_ac.add_argument("--max-epochs", type=int, default=20)
    p_ac.add_argument("--num-workers", type=int, default=8)
    p_ac.add_argument("--lr", type=float, default=0.0003)
    p_ac.add_argument("--weight-decay", type=float, default=0.01)
    p_ac.add_argument("--warmup-steps", type=int, default=1000)

    p_co = sub.add_parser("continuation", help="Stage 2: A0 or A5 continuation.")
    add_common(p_co)
    p_co.add_argument("--init-checkpoint", type=Path, required=True)
    p_co.add_argument(
        "--objective",
        choices=["event-count", "event-count-meter"],
        required=True,
    )
    p_co.add_argument("--expanded-metrical-manifest", type=Path, default=None)
    p_co.add_argument("--audit-json", type=Path, default=None)
    p_co.add_argument("--g-weights", type=float, nargs=3, default=None)
    p_co.add_argument("--meter-scale", type=float, default=None)
    p_co.add_argument("--steps", type=int, default=500)

    p_ro = sub.add_parser("readout", help="Stage 3: Frozen-encoder C0-I/C0-IE readouts.")
    add_common(p_ro)
    p_ro.add_argument("--a5-checkpoint", type=Path, required=True)
    p_ro.add_argument("--expanded-metrical-manifest", type=Path, required=True)
    p_ro.add_argument("--external-metrical-manifest", type=Path, required=True)
    p_ro.add_argument("--schedule-json", type=Path, required=True)
    p_ro.add_argument("--steps", type=int, default=1000)

    args = parser.parse_args()
    if args.stage == "continuation" and args.objective == "event-count-meter":
        if args.expanded_metrical_manifest is None:
            parser.error("--expanded-metrical-manifest is required for event-count-meter")
        if args.audit_json is None and (args.g_weights is None or args.meter_scale is None):
            parser.error("provide --audit-json or both --g-weights and --meter-scale")
    return args


def main() -> None:
    args = parse_args()
    if args.stage == "acoustic":
        run_acoustic(args)
    elif args.stage == "continuation":
        run_continuation(args)
    else:
        run_readout(args)


if __name__ == "__main__":
    main()
