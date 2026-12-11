"""Selected A3+count+partial-meter objective helpers for Measure This training."""

from __future__ import annotations

import json
import math

import torch

from alignbeat.integration.subset import four_class_targets
from alignbeat.model.subdivision_count import (
    class_composition_balanced_cross_entropy,
    sample_beat_sync_features,
)


def count_interval_logits(model, batch, prediction, targets, assignments, fps: float = 50.0):
    """Build count examples from adjacent beat targets and hard alignment matches."""
    features, labels, compositions = [], [], []
    window_seconds = batch["truth_beat"].shape[-1] / float(fps)
    rows = batch.get("four_class_count_regions", ["[]"] * len(batch["spect"]))

    for b, target in enumerate(targets):
        regions = json.loads(rows[b] or "[]")
        if not regions:
            continue
        beat_indices = torch.nonzero(target["target_is_beat"], as_tuple=False).flatten()
        if len(beat_indices) < 2:
            continue
        annotated_times = target["annotation_times_seconds"].detach().cpu().tolist()
        assignment = torch.as_tensor(
            assignments[b],
            device=prediction["t_hat"].device,
            dtype=torch.long,
        )
        if len(assignment) != len(target["times"]):
            raise RuntimeError("hard-alignment assignment and target lengths differ")
        candidate_times = prediction["t_hat"][b].float()
        aligned_times = candidate_times.detach().cpu().numpy() * window_seconds
        candidate_frames = candidate_times * window_seconds * fps

        for left, right in zip(beat_indices[:-1], beat_indices[1:]):
            left, right = int(left), int(right)
            start, end = float(annotated_times[left]), float(annotated_times[right])
            if end <= start:
                continue
            region = next(
                (r for r in regions if float(r["start_s"]) <= start and end <= float(r["end_s"])),
                None,
            )
            if region is None:
                continue
            left_candidate = int(assignment[left])
            right_candidate = int(assignment[right])
            aligned_start = float(aligned_times[left_candidate])
            aligned_end = float(aligned_times[right_candidate])
            if (
                aligned_end <= aligned_start
                or aligned_start < float(region["start_s"])
                or aligned_end > float(region["end_s"])
            ):
                continue
            features.append(
                sample_beat_sync_features(
                    prediction["encoder_features"][b],
                    candidate_frames[left_candidate : left_candidate + 1],
                    candidate_frames[right_candidate : right_candidate + 1],
                )
            )
            labels.append(int(region["count"]))
            compositions.append(str(region["composition_id"]))

    if not features:
        return (prediction["class_logits"].new_zeros((0, 2)), [], [])
    count_features = torch.cat(features, dim=0)
    return model.subdivision_count_head(count_features), labels, compositions


def event_count_losses(model, criterion, batch, prediction, fps=50):
    targets = four_class_targets(batch, fps, include_alignment_metadata=True)
    losses, stats = criterion(
        prediction["class_logits"].float(),
        prediction["t_hat"].float(),
        targets,
    )
    logits, counts, compositions = count_interval_logits(
        model, batch, prediction, targets, stats, fps
    )
    event_loss = losses["total"]
    if counts:
        labels = torch.as_tensor(
            [int(count == 3) for count in counts],
            device=logits.device,
            dtype=torch.long,
        )
        count_loss = class_composition_balanced_cross_entropy(
            logits, labels, compositions
        )
    else:
        count_loss = event_loss * 0.0
    return event_loss, count_loss, bool(counts)


def gradient_norm(loss, parameters):
    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    squares = [
        gradient.detach().float().square().sum()
        for gradient in gradients
        if gradient is not None
    ]
    return torch.stack(squares).sum().sqrt() if squares else loss.new_zeros(())


def calibrate_count_alpha(model, event_loss, count_loss, ratio=0.1):
    """Calibrate initial count-loss coefficient once on the first count-supervised batch."""
    shared = [
        p
        for p in list(model.frontend.parameters()) + list(model.transformer_blocks.parameters())
        if p.requires_grad
    ]
    if not shared:
        raise RuntimeError("A3/count calibration found no trainable shared encoder parameters")
    parameters = [p for p in model.parameters() if p.requires_grad]
    event_norm = float(gradient_norm(event_loss, parameters).item())
    count_norm = float(gradient_norm(count_loss, parameters).item())
    count_shared_norm = float(gradient_norm(count_loss, shared).item())
    if not (
        math.isfinite(event_norm)
        and math.isfinite(count_norm)
        and math.isfinite(count_shared_norm)
        and event_norm > 0
        and count_norm > 0
        and count_shared_norm > 0
    ):
        raise RuntimeError(
            "A3/count calibration failed: finite nonzero objective gradients and "
            f"count-to-encoder gradients required (event_all={event_norm}, "
            f"count_all={count_norm}, count_encoder={count_shared_norm})"
        )
    alpha = float(ratio) * event_norm / count_norm
    if not math.isfinite(alpha) or alpha <= 0:
        raise RuntimeError(f"invalid measured count loss scale: {alpha}")
    return alpha
