"""The alignment head's training and inference steps.

Free functions over the Lightning module rather than methods on it: PLBeatThis
calls them from four guard clauses, which keeps beat_this/ at a handful of edited
lines instead of carrying 150 of ours.
"""
import numpy as np
import torch
import torch.nn.functional as F

from alignbeat.constants import CLASS_UNKNOWN, CLASS_DOWNBEAT, CLASS_BEAT
from alignbeat.inference.decode import decode
from alignbeat.inference.stitching import predict_and_stitch_fragments
from alignbeat.training.criterion import SubsetCriterion
from alignbeat.training.four_class_criterion import FourClassSubsetCriterion



def subset_loss(criterion: SubsetCriterion, batch, model_prediction, fps):
    if isinstance(criterion, FourClassSubsetCriterion):
        losses, _assignments = criterion(
            model_prediction["class_logits"].float(),
            model_prediction["t_hat"].float(), four_class_targets(batch, fps))
        return losses
    losses, _stats = criterion(
        model_prediction["class_logits"].float(),
        model_prediction["t_hat"].float(),
        subset_targets(batch, fps))
    return {"class": losses["class"], "time": losses["time"],
            "total": losses["total"]}


def four_class_targets(batch, fps, include_alignment_metadata=False):
    """Build the historical DB/B/SD target masks from curated batch annotations."""
    device = batch["spect"].device
    window_seconds = batch["truth_beat"].shape[-1] / float(fps)
    targets = []
    for b in range(len(batch["spect"])):
        beats = np.frombuffer(batch["truth_orig_beat"][b], dtype=np.float64).copy()
        downbeats = np.frombuffer(batch["truth_orig_downbeat"][b], dtype=np.float64).copy()
        sd = np.frombuffer(batch["four_class_sd_times"][b], dtype=np.float64).copy()
        beats = np.unique(beats[(beats > 0.0) & (beats <= window_seconds)])
        has_downbeats = bool(batch["downbeat_mask"][b])

        rows = []
        times = []
        target_is_beat = []
        annotation_times_seconds = []
        for time in beats:
            if not has_downbeats:
                rows.append([True, True, False, False])
            else:
                is_db = np.any(np.isclose(downbeats, time, rtol=0.0, atol=1e-7))
                rows.append([is_db, not is_db, False, False])
            times.append(float(time) / window_seconds)
            target_is_beat.append(True)
            annotation_times_seconds.append(float(time))
        for time in np.unique(sd[(sd > 0.0) & (sd <= window_seconds)]):
            rows.append([False, False, True, False])
            times.append(float(time) / window_seconds)
            target_is_beat.append(False)
            annotation_times_seconds.append(float(time))

        order = np.argsort(times, kind="stable")
        masks = torch.as_tensor([rows[i] for i in order], dtype=torch.bool,
                                device=device).reshape(-1, 4)
        unmatched = batch["four_class_unmatched_masks"][b].to(
            device=device, dtype=torch.bool)
        regions = batch.get("four_class_candidate_regions")
        candidate_regions = (torch.zeros(unmatched.shape[0], dtype=torch.long,
                                         device=device) if regions is None else
                             regions[b].to(device=device, dtype=torch.long))
        target = {
            "times": torch.as_tensor([times[i] for i in order], dtype=torch.float32,
                                      device=device),
            "class_masks": masks,
            "target_regions": torch.zeros(len(times), dtype=torch.long, device=device),
            "candidate_unmatched_masks": unmatched,
            "candidate_regions": candidate_regions,
        }
        if include_alignment_metadata:
            target["target_is_beat"] = torch.as_tensor(
                [target_is_beat[i] for i in order], dtype=torch.bool, device=device)
            target["annotation_times_seconds"] = torch.as_tensor(
                [annotation_times_seconds[i] for i in order],
                dtype=torch.float32, device=device)
        targets.append(target)
    return targets


def project_four_class_probabilities(class_logits):
    """Map [DB, B, SD, BG] to [DB, B, SD+BG] for the inherited decoder."""
    logp = F.log_softmax(class_logits.float(), dim=-1)
    return torch.stack((logp[..., 0], logp[..., 1],
                        torch.logsumexp(logp[..., 2:4], dim=-1)), dim=-1)


def subset_targets(batch, fps):
    """Ground-truth events for the alignment head, from this batch's own annotations."""
    num_frames = batch["truth_beat"].shape[-1]
    window_seconds = num_frames / fps
    device = batch["spect"].device
    targets = []
    for index in range(len(batch["spect"])):
        beats = np.frombuffer(batch["truth_orig_beat"][index])
        downbeats = np.frombuffer(batch["truth_orig_downbeat"][index])
        has_downbeats = bool(batch["downbeat_mask"][index])

        # eq. (1) maps onto the half-open axis (0, 1], so a target at exactly 0 is
        # unreachable by construction and would be an unmatchable event.
        keep = (beats > 0) & (beats <= window_seconds)
        beats = np.unique(beats[keep])   # unique, not just sorted: Definition 1
        if has_downbeats:
            classes = np.where(np.isin(beats, downbeats), CLASS_DOWNBEAT, CLASS_BEAT)
        else:
            classes = np.full(len(beats), CLASS_UNKNOWN)
        # Normalize the period to the event-time units. Zero triggers the criterion's
        # fixed-scale fallback; .get() supports checkpoints without beat_period.
        period_seconds = float(batch["beat_period"][index]) if "beat_period" in batch else 0.0

        targets.append({
            "times": torch.as_tensor(beats / window_seconds,
                                     dtype=torch.float32, device=device),
            "classes": torch.as_tensor(classes, dtype=torch.long, device=device),
            "period": period_seconds / window_seconds,
        })
    return targets


def subset_decode(criterion, batch, model_prediction, fps, *, detect_tau,
                  read_out="per_event", stitch_border=None):
    """Inference per excerpt, returned as predicted TIMES in seconds.

    Every read-out runs here, including duration -- it estimates its tempo from whatever
    events the excerpt holds, so it is weaker than at piece scope but not ill-defined.

    stitch_border is accepted and ignored: an excerpt is already one fragment, so there
    are no seams to trim. It is in the signature because PLBeatThis splats one
    decode_kwargs into both this and subset_predict_piece, where it does apply.
    """
    num_frames = batch["truth_beat"].shape[-1]
    window_seconds = num_frames / fps
    padding_mask = batch.get("padding_mask")
    beats, downbeats = [], []

    for index in range(len(batch["spect"])):
        logits = model_prediction["class_logits"][index].float()
        if isinstance(criterion, FourClassSubsetCriterion):
            logits = project_four_class_probabilities(logits)
        classes, times, _ = decode(
            logits,
            model_prediction["t_hat"][index].float(), criterion.meter_prior,
            tau=detect_tau, read_out=read_out)

        seconds = (times * window_seconds).detach().cpu().numpy()
        classes = classes.detach().cpu().numpy()

        if padding_mask is not None:
            valid_seconds = float(padding_mask[index].sum()) / fps
            keep = seconds < valid_seconds
            seconds, classes = seconds[keep], classes[keep]

        beats.append(np.sort(seconds))
        downbeats.append(np.sort(seconds[classes == CLASS_DOWNBEAT]))

    return tuple(beats), tuple(downbeats)


def subset_predict_piece(model, criterion, batch, chunk_size, fps, *, detect_tau,
                         read_out="per_event", stitch_border=None):
    """Whole-piece decoding for the alignment head (Section 9.3).

    Returns (beats, downbeats) in seconds; the caller scores them, so nothing here
    reaches into the Lightning module.

    stitch_border is the frames trimmed at each fragment seam. None keeps section 9.3's
    D/N, one candidate cell; it is free precisely because the degradation it trims comes
    from truncated context at the edge, which is a property of the encoder rather than of
    the candidate spacing, so the two need not agree.
    """
    class_logits, frames_of_fragments, fragment = predict_and_stitch_fragments(
        batch["spect"][0], model, chunk_size, border_size=stitch_border)
    if isinstance(criterion, FourClassSubsetCriterion):
        class_logits = project_four_class_probabilities(class_logits)

    if read_out == "map":
        # Decode each fragment independently before concatenating its labelled events.
        parts = [decode(class_logits[fragment == f], frames_of_fragments[fragment == f],
                        criterion.meter_prior, tau=detect_tau, read_out=read_out)
                 for f in fragment.unique()]
        classes = torch.cat([part[0] for part in parts])
        frames_of_fragments = torch.cat([part[1] for part in parts])
    else:
        classes, frames_of_fragments, _scores = decode(class_logits, frames_of_fragments, criterion.meter_prior,
                                          tau=detect_tau, read_out=read_out)

    seconds = (frames_of_fragments / fps).detach().cpu().numpy()
    classes = classes.detach().cpu().numpy()
    return (seconds,), (seconds[classes == CLASS_DOWNBEAT],)
