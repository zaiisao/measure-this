"""Partial-label metrical segmentation head, target builder, and NLL loss."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alignbeat.model.meter import MetricalReadout

GS_CLASSES = ((2, 2), (3, 2), (4, 2), (2, 3), (3, 3), (4, 3))
GS_TO_IDX = {gs: i for i, gs in enumerate(GS_CLASSES)}
GS_LABELS = [f"({g},{s})" for g, s in GS_CLASSES]

CANONICAL_GS = {
    "2/2": (2, 2),
    "2/4": (2, 2),
    "3/4": (3, 2),
    "4/4": (4, 2),
    "3/2": (3, 2),
    "4/2": (4, 2),
    "3/8": (3, 2),
    "4/8": (4, 2),
    "6/8": (2, 3),
    "9/8": (3, 3),
    "12/8": (4, 3),
    "6/4": (2, 3),
    "6/16": (2, 3),
    "12/16": (4, 3),
}


def signature_to_mask(
    signature: str | None = None,
    known_g: int | None = None,
    known_s: int | None = None,
) -> np.ndarray:
    """Return a 6-class boolean mask of compatible canonical (G, S) classes.

    Unsupported or completely unknown meters return all True (6/6), which
    contributes zero segmentation loss and zero gradient.
    """
    if signature is not None:
        gs = CANONICAL_GS.get(str(signature).strip())
        if gs is None:
            return np.ones(len(GS_CLASSES), dtype=np.bool_)
        mask = np.zeros(len(GS_CLASSES), dtype=np.bool_)
        mask[GS_TO_IDX[gs]] = True
        return mask

    if known_g is None and known_s is None:
        return np.ones(len(GS_CLASSES), dtype=np.bool_)

    mask = np.array(
        [
            (known_g is None or g == int(known_g))
            and (known_s is None or s == int(known_s))
            for g, s in GS_CLASSES
        ],
        dtype=np.bool_,
    )
    if not mask.any():
        return np.ones(len(GS_CLASSES), dtype=np.bool_)
    return mask


def load_external_s1_regions_by_key(
    manifest_path: Path | str,
    fold: int,
    train_items: set[str],
) -> dict[str, list[dict]]:
    """Load verified external S=1 (canonical S=2) regions for training items."""
    out: dict[str, list[dict]] = {}
    with Path(manifest_path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("S") != "1":
                continue
            if row.get("sanity_status") != "compatible" or row.get("source_status") != "matched":
                continue
            key = f"{row['dataset']}/{row['recording_id']}"
            if key not in train_items:
                continue
            out.setdefault(key, []).append(
                {
                    "start_time_s": float(row["start_time_s"]),
                    "end_time_s": float(row["end_time_s"]),
                    "signature": str(row["signature"]).strip(),
                    "written_B": int(row["written_B"]),
                    "S": int(row["S"]),
                }
            )
    return out


def load_expanded_metrical_manifest(
    manifest_path: Path | str,
    allowed_keys: set[str] | None = None,
) -> dict[str, list[dict]]:
    """Load versioned expanded metrical supervision manifest keyed by dataset/recording_id."""
    out: dict[str, list[dict]] = {}
    with Path(manifest_path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row.get("eligible_train", 0)) != 1:
                continue
            key = f"{row['dataset']}/{row['recording_id']}"
            if allowed_keys is not None and key not in allowed_keys:
                continue
            out.setdefault(key, []).append(
                {
                    "start_time_s": float(row["start_time_s"]),
                    "end_time_s": float(row["end_time_s"]),
                    "signature": str(row["original_signature"]).strip(),
                    "canonical_G": int(row["canonical_G"]),
                    "canonical_S": int(row["canonical_S"]),
                    "composition_id": str(row["composition_id"]),
                }
            )
    return out


def load_external_metrical_manifest(
    manifest_path: Path | str,
    fold: int | None = None,
    allowed_keys: set[str] | None = None,
    include_synthetic: bool = True,
) -> dict[str, list[dict]]:
    """Load versioned external metrical supervision manifest keyed by dataset/recording_id.

    Filters out excluded recordings and fold-specific composition overlaps.
    """
    out: dict[str, list[dict]] = {}
    with Path(manifest_path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row.get("eligible_train", 0)) != 1:
                continue
            if not include_synthetic and str(row.get("audio_type", "")).strip() == "synthetic":
                continue
            if fold is not None:
                excl_folds_str = str(row.get("excluded_folds", "")).strip()
                if excl_folds_str:
                    excl_folds = {int(x) for x in excl_folds_str.split(",") if x.strip() != ""}
                    if int(fold) in excl_folds:
                        continue
            key = f"{row['dataset']}/{row['recording_id']}"
            if allowed_keys is not None and key not in allowed_keys:
                continue
            mask_str = str(row.get("compatible_mask_6", "")).strip()
            entry = {
                "start_time_s": float(row["start_time_s"]),
                "end_time_s": float(row["end_time_s"]),
                "signature": str(row.get("original_signature", "")).strip(),
                "compatible_mask_6": mask_str,
                "composition_id": str(row.get("composition_id", "")),
                "audio_type": str(row.get("audio_type", "")),
                "has_event_annotations": int(row.get("has_event_annotations", 0)),
            }
            out.setdefault(key, []).append(entry)
            sp = str(row.get("spect_path", "")).strip()
            if sp:
                stem_key = f"{row['dataset']}/{Path(sp).stem}"
                if stem_key != key:
                    out.setdefault(stem_key, []).append(entry)
    return out


MetricalSegmentationHead = MetricalReadout


def partial_metrical_nll_from_probabilities(
    probabilities: torch.Tensor,
    compatible_masks: torch.Tensor,
    padding_mask: torch.Tensor,
    g_weights: tuple[float, float, float] | list[float] | None = None,
) -> torch.Tensor:
    """Sum the historical masked six-class NLL over labelled valid frames."""
    if probabilities.shape != compatible_masks.shape or probabilities.shape[-1] != 6:
        raise ValueError("probabilities and six-class compatibility masks must match")
    if padding_mask.shape != probabilities.shape[:2]:
        raise ValueError("padding_mask must match the [batch,frames] dimensions")
    mass = (probabilities * compatible_masks.to(probabilities.dtype)).sum(-1)
    nll = -mass.clamp_min(1e-12).log()
    weights = torch.ones_like(nll)
    if g_weights is not None:
        if len(g_weights) != 3:
            raise ValueError("g_weights must be ordered for G2, G3, G4")
        has_g = torch.stack((compatible_masks[..., 0] | compatible_masks[..., 3],
                             compatible_masks[..., 1] | compatible_masks[..., 4],
                             compatible_masks[..., 2] | compatible_masks[..., 5]), dim=-1)
        for index, weight in enumerate(g_weights):
            only_g = has_g[..., index] & (has_g.sum(-1) == 1)
            weights = torch.where(only_g, torch.full_like(weights, float(weight)), weights)
    supervised = padding_mask & (~compatible_masks.all(dim=-1))
    return torch.where(supervised, nll * weights, probabilities.sum(-1) * 0.0).sum()


def normalized_meter_loss(readout: MetricalReadout,
                          encoder_features: torch.Tensor,
                          compatible_masks: torch.Tensor,
                          padding_mask: torch.Tensor,
                          *, g_weights=None, normalizer: float = 1.0) -> torch.Tensor:
    """Historical partial-label C0 loss divided by its train-side normalization."""
    if not float(normalizer) > 0:
        raise ValueError("normalizer must be positive")
    probabilities = readout(encoder_features).softmax(dim=-1)
    return partial_metrical_nll_from_probabilities(
        probabilities, compatible_masks, padding_mask, g_weights=g_weights
    ) / float(normalizer)


def build_batch_metrical_masks(
    batch: dict,
    fps: float = 50.0,
    external_s1_by_key: dict[str, list[dict]] | None = None,
    expanded_metrical_by_key: dict[str, list[dict]] | None = None,
    external_metrical_by_key: dict[str, list[dict]] | None = None,
) -> torch.Tensor:
    """Build (B, T_enc, 6) boolean compatibility masks from timestamped regions.

    Each encoder token t in 0..T_enc-1 corresponds to frame t at 50 fps, i.e.,
    time interval [t / fps, (t + 1) / fps] seconds in crop-local time.
    A token receives a region's mask only when its entire cell lies inside the
    verified region and within valid_seconds (non-padding).
    """
    spect = batch["spect"]
    bsz, t_enc = int(spect.shape[0]), int(spect.shape[1])
    padding_mask = batch["padding_mask"].detach().cpu().numpy().astype(np.bool_)
    masks = np.ones((bsz, t_enc, len(GS_CLASSES)), dtype=np.bool_)

    cell_start = np.arange(t_enc, dtype=np.float64) / float(fps)
    cell_end = (np.arange(t_enc, dtype=np.float64) + 1.0) / float(fps)

    eval_regions_list = batch.get("four_class_eval_regions", ["[]"] * bsz)
    datasets = batch.get("dataset", [""] * bsz)
    spect_paths = batch.get("spect_path", [""] * bsz)
    start_frames = batch.get("start_frame", torch.zeros(bsz))
    if torch.is_tensor(start_frames):
        start_frames = start_frames.detach().cpu().tolist()

    for b in range(bsz):
        valid_frames = int(padding_mask[b].sum())
        valid_seconds = valid_frames / float(fps)

        # 1. Verified ASAP regions (already transformed to crop-local seconds)
        asap_regions = json.loads(eval_regions_list[b] or "[]")
        for reg in asap_regions:
            reg_mask = signature_to_mask(signature=reg.get("signature"))
            if reg_mask.all():
                continue
            start_s = max(0.0, float(reg["start_s"]))
            end_s = min(valid_seconds, float(reg["end_s"]))
            if end_s <= start_s:
                continue
            inside = padding_mask[b] & (cell_start >= start_s) & (cell_end <= end_s)
            masks[b, inside] = reg_mask

        # 2. Approved external S=1 regions (ballroom, filosax, guitarset, hjdb)
        if external_s1_by_key:
            ds_name = str(datasets[b])
            spath = Path(str(spect_paths[b]))
            rec_id = spath.parent.name
            key = f"{ds_name}/{rec_id}"
            ext_regs = external_s1_by_key.get(key)
            if ext_regs:
                m = re.search(r"_ts(-?\d+)$", spath.stem)
                tempo_pct = int(m.group(1)) if m else 0
                tempo_factor = 1.0 + tempo_pct / 100.0
                crop_start = float(start_frames[b]) / float(fps)
                for reg in ext_regs:
                    reg_mask = signature_to_mask(signature=reg.get("signature"))
                    if reg_mask.all():
                        continue
                    start_s = max(0.0, float(reg["start_time_s"]) / tempo_factor - crop_start)
                    end_s = min(valid_seconds, float(reg["end_time_s"]) / tempo_factor - crop_start)
                    if end_s <= start_s:
                        continue
                    inside = padding_mask[b] & (cell_start >= start_s) & (cell_end <= end_s)
                    masks[b, inside] = reg_mask

        # 3. Optional expanded metrical supervision manifest (when enabled)
        if expanded_metrical_by_key:
            ds_name = str(datasets[b])
            spath = Path(str(spect_paths[b]))
            rec_id = spath.parent.name
            key = f"{ds_name}/{rec_id}"
            exp_regs = expanded_metrical_by_key.get(key)
            if exp_regs:
                m = re.search(r"_ts(-?\d+)$", spath.stem)
                tempo_pct = int(m.group(1)) if m else 0
                tempo_factor = 1.0 + tempo_pct / 100.0
                crop_start = float(start_frames[b]) / float(fps)
                for reg in exp_regs:
                    reg_mask = signature_to_mask(signature=reg.get("signature"))
                    if reg_mask.all():
                        continue
                    start_s = max(0.0, float(reg["start_time_s"]) / tempo_factor - crop_start)
                    end_s = min(valid_seconds, float(reg["end_time_s"]) / tempo_factor - crop_start)
                    if end_s <= start_s:
                        continue
                    inside = padding_mask[b] & (cell_start >= start_s) & (cell_end <= end_s)
                    masks[b, inside] = reg_mask

        # 4. Optional external time-signature-only supervision (when enabled)
        if external_metrical_by_key:
            ds_name = str(datasets[b])
            spath = Path(str(spect_paths[b]))
            rec_id = spath.stem if ds_name in ("gaps", "syntheory", "meter2800") else spath.parent.name
            key = f"{ds_name}/{rec_id}"
            if key not in external_metrical_by_key:
                key = f"{ds_name}/{spath.parent.name}"
            ext_m_regs = external_metrical_by_key.get(key)
            if ext_m_regs:
                crop_start = float(start_frames[b]) / float(fps)
                for reg in ext_m_regs:
                    mstr = str(reg.get("compatible_mask_6", "")).strip()
                    if len(mstr) == len(GS_CLASSES) and set(mstr) <= {"0", "1"}:
                        reg_mask = np.array([c == "1" for c in mstr], dtype=np.bool_)
                    else:
                        reg_mask = signature_to_mask(signature=reg.get("signature"))
                    if reg_mask.all():
                        continue
                    start_s = max(0.0, float(reg["start_time_s"]) - crop_start)
                    end_s = min(valid_seconds, float(reg["end_time_s"]) - crop_start)
                    if end_s <= start_s:
                        continue
                    inside = padding_mask[b] & (cell_start >= start_s) & (cell_end <= end_s)
                    masks[b, inside] = reg_mask

    return torch.from_numpy(masks).to(device=spect.device, dtype=torch.bool)


def partial_metrical_nll(
    seg_logits: torch.Tensor,
    compatible_masks: torch.Tensor,
    padding_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute partial-label categorical NLL averaged over all valid tokens T.

    L_seg = -(1 / T) * sum_{t=1}^T log sum_{m in M_t} p_t(m | X),
    where T is the number of valid non-padding encoder tokens (including tokens
    with completely unknown meter). Tokens with all 6 classes compatible produce
    exact zero loss and exact zero gradient.
    """
    if seg_logits.ndim != 3 or seg_logits.shape[-1] != len(GS_CLASSES):
        raise ValueError(f"expected [B, T, 6] seg_logits, got {tuple(seg_logits.shape)}")
    if compatible_masks.shape != seg_logits.shape:
        raise ValueError("compatible_masks shape must match seg_logits")
    if padding_mask.shape != seg_logits.shape[:2]:
        raise ValueError("padding_mask shape must match [B, T]")

    logits_f = seg_logits.float()
    log_probs = F.log_softmax(logits_f, dim=-1)
    log_mass = torch.logsumexp(log_probs.masked_fill(~compatible_masks, -torch.inf), dim=-1)

    is_supervised = padding_mask & (~compatible_masks.all(dim=-1))
    zero = logits_f.sum() * 0.0
    token_nll = torch.where(is_supervised, -log_mass, zero)

    t_valid = padding_mask.sum().clamp_min(1).to(logits_f.dtype)
    return token_nll.sum() / t_valid


def partial_metrical_nll_sum(
    seg_logits: torch.Tensor,
    compatible_masks: torch.Tensor,
    padding_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute summed partial-label categorical NLL over all valid non-padding tokens.

    L_seg = - sum_{b, t in valid} log sum_{m in M_{b,t}} p_{b,t}(m | X).
    Unknown-meter tokens and padding tokens contribute exact zero loss and gradient.
    """
    if seg_logits.ndim != 3 or seg_logits.shape[-1] != len(GS_CLASSES):
        raise ValueError(f"expected [B, T, 6] seg_logits, got {tuple(seg_logits.shape)}")
    if compatible_masks.shape != seg_logits.shape:
        raise ValueError("compatible_masks shape must match seg_logits")
    if padding_mask.shape != seg_logits.shape[:2]:
        raise ValueError("padding_mask shape must match [B, T]")

    logits_f = seg_logits.float()
    log_probs = F.log_softmax(logits_f, dim=-1)
    log_mass = torch.logsumexp(log_probs.masked_fill(~compatible_masks, -torch.inf), dim=-1)

    is_supervised = padding_mask & (~compatible_masks.all(dim=-1))
    zero = logits_f.sum() * 0.0
    token_nll = torch.where(is_supervised, -log_mass, zero)
    return token_nll.sum()


def partial_metrical_nll_weighted(
    seg_logits: torch.Tensor,
    compatible_masks: torch.Tensor,
    padding_mask: torch.Tensor,
    g_weights: tuple[float, float, float] | list[float] | None = None,
) -> torch.Tensor:
    """Compute class-weighted summed partial-label categorical NLL.

    Tokens where G is uniquely supervised as g in {2,3,4} receive weight w_g;
    S-only tokens receive weight 1.0; unknown/unsupported/padding tokens
    produce exact zero loss and zero gradient.
    """
    if seg_logits.ndim != 3 or seg_logits.shape[-1] != len(GS_CLASSES):
        raise ValueError(f"expected [B, T, 6] seg_logits, got {tuple(seg_logits.shape)}")
    if compatible_masks.shape != seg_logits.shape:
        raise ValueError("compatible_masks shape must match seg_logits")
    if padding_mask.shape != seg_logits.shape[:2]:
        raise ValueError("padding_mask shape must match [B, T]")

    logits_f = seg_logits.float()
    log_probs = F.log_softmax(logits_f, dim=-1)
    log_mass = torch.logsumexp(log_probs.masked_fill(~compatible_masks, -torch.inf), dim=-1)

    if g_weights is None:
        weights = torch.ones_like(log_mass)
    else:
        w2, w3, w4 = (float(g_weights[0]), float(g_weights[1]), float(g_weights[2]))
        has_g2 = compatible_masks[..., 0] | compatible_masks[..., 3]
        has_g3 = compatible_masks[..., 1] | compatible_masks[..., 4]
        has_g4 = compatible_masks[..., 2] | compatible_masks[..., 5]
        only_g2 = has_g2 & (~has_g3) & (~has_g4)
        only_g3 = has_g3 & (~has_g2) & (~has_g4)
        only_g4 = has_g4 & (~has_g2) & (~has_g3)
        weights = torch.ones_like(log_mass)
        weights = torch.where(only_g2, torch.full_like(weights, w2), weights)
        weights = torch.where(only_g3, torch.full_like(weights, w3), weights)
        weights = torch.where(only_g4, torch.full_like(weights, w4), weights)

    is_supervised = padding_mask & (~compatible_masks.all(dim=-1))
    zero = logits_f.sum() * 0.0
    token_nll = torch.where(is_supervised, -weights * log_mass, zero)
    return token_nll.sum()
