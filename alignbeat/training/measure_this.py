"""Selected A3+count+partial-meter objective helpers for Measure This training."""

from __future__ import annotations

import json

import torch

from alignbeat.model.subdivision_count import (
    class_composition_balanced_cross_entropy,
    sample_beat_sync_features,
)
from alignbeat.training.meter import partial_metrical_nll_weighted


def count_interval_logits(model, batch, prediction, targets, criterion_stats,
                          fps: float = 50.0):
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
        assignment = torch.as_tensor(criterion_stats["assignments"][b],
                                     device=prediction["t_hat"].device,
                                     dtype=torch.long)
        if len(assignment) != len(target["times"]):
            raise RuntimeError("hard-alignment assignment and target lengths differ")
        candidate_frames = prediction["t_hat"][b].float() * window_seconds * fps
        aligned_times = candidate_frames.detach().cpu().numpy() / float(fps)

        for left, right in zip(beat_indices[:-1], beat_indices[1:]):
            left, right = int(left), int(right)
            start, end = float(annotated_times[left]), float(annotated_times[right])
            if end <= start:
                continue
            region = next((r for r in regions
                           if float(r["start_s"]) <= start
                           and end <= float(r["end_s"])), None)
            if region is None:
                continue
            left_candidate = int(assignment[left])
            right_candidate = int(assignment[right])
            aligned_start = float(aligned_times[left_candidate])
            aligned_end = float(aligned_times[right_candidate])
            if (aligned_end <= aligned_start
                    or aligned_start < float(region["start_s"])
                    or aligned_end > float(region["end_s"])):
                continue
            features.append(sample_beat_sync_features(
                prediction["encoder_features"][b],
                candidate_frames[left_candidate:left_candidate + 1],
                candidate_frames[right_candidate:right_candidate + 1],
            ))
            labels.append(int(region["count"]))
            compositions.append(str(region["composition_id"]))

    if not features:
        return (prediction["class_logits"].new_zeros((0, 2)), [], [])
    count_features = torch.cat(features, dim=0)
    return model.subdivision_count_head(count_features), labels, compositions


def a5_objective(model, event_criterion, batch, prediction, *, count_alpha,
                 metrical_readout, metrical_masks, g_weights, c_a,
                 fps: float = 50.0):
    """Compute the frozen A5 objective terms without changing their coefficients.

    The caller supplies the original fold-specific ``count_alpha``, metrical
    class weights, and normalization from the training-side audit.
    """
    from alignbeat.integration.subset import four_class_targets

    targets = four_class_targets(batch, fps, include_alignment_metadata=True)
    event_losses, stats = event_criterion(
        prediction["class_logits"].float(), prediction["t_hat"].float(), targets)
    count_logits, count_values, compositions = count_interval_logits(
        model, batch, prediction, targets, stats, fps=fps)
    if len(count_values):
        labels = torch.as_tensor([int(value == 3) for value in count_values],
                                 device=count_logits.device, dtype=torch.long)
        count_loss = class_composition_balanced_cross_entropy(
            count_logits, labels, compositions)
    else:
        count_loss = event_losses["total"] * 0.0

    meter_logits = metrical_readout(prediction["encoder_features"])
    meter_loss = float(c_a) * partial_metrical_nll_weighted(
        meter_logits, metrical_masks, batch["padding_mask"], g_weights=g_weights)
    total = event_losses["total"] + float(count_alpha) * count_loss + meter_loss
    return {
        "total": total,
        "event": event_losses["total"],
        "count": count_loss,
        "meter": meter_loss,
        "meter_logits": meter_logits,
        "count_logits": count_logits,
        "count_labels": count_values,
        "criterion_stats": stats,
    }
