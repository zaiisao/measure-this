"""C0 readout, beat-index ACF evidence, and the selected probability fusion."""

from __future__ import annotations

import math

import numpy as np
import torch

from alignbeat.model.meter import (
    MetricalReadout,
    canonical_numerator_probabilities,
    fuse_g_probabilities,
    joint_gs_probabilities,
    marginalize_gs,
)


def pulse_sequence(class_logits: torch.Tensor, candidate_frames: torch.Tensor,
                   valid_frames: int, threshold: float = 0.5):
    """Extract sorted beat candidates and conditional DB/B probabilities."""
    probabilities = class_logits.float().softmax(dim=-1).detach().cpu().numpy()
    frames = candidate_frames.float().detach().cpu().numpy()
    keep = ((probabilities[:, 0] + probabilities[:, 1]) >= threshold)
    keep &= (frames >= 0.0) & (frames < float(valid_frames))
    if not np.any(keep):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)

    order = np.argsort(frames[keep], kind="mergesort")
    times = frames[keep][order]
    probs = probabilities[keep][order]
    dedup_frames: list[int] = []
    downbeat_probs: list[float] = []
    for frame, prob in zip(times, probs):
        index = int(np.clip(round(float(frame)), 0, max(valid_frames - 1, 0)))
        conditional = float(prob[0]) / max(float(prob[0] + prob[1]), 1e-12)
        if dedup_frames and index - dedup_frames[-1] < 2:
            downbeat_probs[-1] = 0.5 * (downbeat_probs[-1] + conditional)
        else:
            dedup_frames.append(index)
            downbeat_probs.append(conditional)
    return np.asarray(dedup_frames, dtype=np.int64), np.asarray(downbeat_probs,
                                                               dtype=np.float32)


def acf_grouping_probabilities(downbeat_probabilities: np.ndarray,
                               temperature: float = 1.0) -> np.ndarray:
    """C1 beat-index ACF: softmax of normalized correlations at lags 2, 3, 4."""
    values = np.asarray(downbeat_probabilities, dtype=np.float64)
    if len(values) < 6:
        return np.full(3, 1.0 / 3.0)
    centered = values - values.mean()
    if float(np.sum(centered * centered)) < 1e-8:
        return np.full(3, 1.0 / 3.0)
    correlations = []
    for lag in (2, 3, 4):
        left, right = centered[:-lag], centered[lag:]
        denom = math.sqrt(float(np.sum(left * left) * np.sum(right * right)))
        correlations.append(float(np.sum(left * right) / denom) if denom > 1e-8 else 0.0)
    logits = np.asarray(correlations) / max(float(temperature), 1e-6)
    logits -= logits.max()
    exp = np.exp(logits)
    return exp / exp.sum()


def infer_constant_meter(encoder_features: torch.Tensor,
                         candidate_logits: torch.Tensor,
                         candidate_frames: torch.Tensor,
                         internal_readout: MetricalReadout,
                         external_readout: MetricalReadout,
                         valid_frames: int,
                         threshold: float = 0.5) -> dict:
    """Run the selected C0-I + ACF G fusion and C0-IE S readout."""
    if encoder_features.ndim != 2 or encoder_features.shape[-1] != 512:
        raise ValueError("encoder_features must have shape [frames,512]")
    with torch.no_grad():
        p6_internal = internal_readout.recording_probabilities(
            encoder_features.unsqueeze(0))[0]
        p6_external = external_readout.recording_probabilities(
            encoder_features.unsqueeze(0))[0]
    g_internal, _ = marginalize_gs(p6_internal)
    _, s_external = marginalize_gs(p6_external)
    _, conditional_db = pulse_sequence(candidate_logits, candidate_frames,
                                       valid_frames, threshold)
    p_g_acf = torch.as_tensor(acf_grouping_probabilities(conditional_db),
                              device=g_internal.device, dtype=g_internal.dtype)
    p_g = fuse_g_probabilities(g_internal, p_g_acf)
    p_gs = joint_gs_probabilities(p_g, s_external)
    p_num, numerators = canonical_numerator_probabilities(p_gs)
    return {
        "g_probabilities": p_g,
        "s_probabilities": s_external,
        "gs_probabilities": p_gs,
        "canonical_numerators": numerators,
        "numerator_probabilities": p_num,
        "acf_g_probabilities": p_g_acf,
        "c0i_g_probabilities": g_internal,
        "conditional_downbeat_probabilities": conditional_db,
    }
