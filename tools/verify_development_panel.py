#!/usr/bin/env python3
"""Run the selected frozen checkpoints on the saved fold-0/5 dev predictions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from alignbeat.inference.measure_this import MeasureThisPredictor
from alignbeat.inference.meter import acf_grouping_probabilities, pulse_sequence
from alignbeat.inference.stitching import predict_and_stitch_fragments
from alignbeat.model.meter import canonical_numerator, marginalize_gs
from beat_this.dataset.dataset import BeatDataModule


def event_matches(reference, estimate, tolerance=0.070):
    i = j = 0
    matched = 0
    while i < len(reference) and j < len(estimate):
        difference = estimate[j] - reference[i]
        if abs(difference) <= tolerance:
            matched += 1
            i += 1
            j += 1
        elif difference < -tolerance:
            j += 1
        else:
            i += 1
    return matched


def key_for_item(item):
    path = Path(str(item["spect_path"]))
    # Match the preserved evaluator's key construction, especially for RWC,
    # whose dataloader-normalized dataset name differs from its manifest key.
    return f"{path.parts[0]}/{path.parent.name}"


def load_reference(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            rows[row["key"]] = row
    return rows


def load_sd_targets(root, fold):
    path = Path(root) / f"verified_regions_fold{fold}.csv"
    by_recording = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            targets = json.loads(row.get("eligible_SD_targets_json") or "[]")
            if targets:
                by_recording[f"{row['dataset']}/{row['recording_id']}"].extend(targets)
    return {key: np.asarray(sorted(set(values)), dtype=np.float64)
            for key, values in by_recording.items()}


def run_fold(args, fold):
    reference_path = Path(args.reference_root) / f"fold{fold}_A5_step0500_full.jsonl"
    reference = load_reference(reference_path)
    metrical_reference = load_reference(
        Path(args.metrical_reference).parent / "per_recording_phase_c_d.jsonl")
    sd_targets = load_sd_targets(args.verified_region_root, fold)
    module = BeatDataModule(
        data_dir=args.data_dir, batch_size=1, train_length=None, num_workers=0,
        augmentations={}, fold=fold, predict_datasplit="val")
    module.setup("validate")
    dataset = module.val_dataset
    items = {key_for_item(item): item for item in dataset.items}
    keys = sorted(set(reference).intersection(items))
    if args.only_sd_targets:
        keys = [key for key in keys if key in sd_targets]
    if args.max_recordings:
        keys = keys[:args.max_recordings]

    predictor = MeasureThisPredictor.from_fold(
        fold, args.checkpoint_root, device=args.device)
    fold_totals = defaultdict(int)
    per_recording = []
    for index, key in enumerate(keys, 1):
        item = items[key]
        mel = dataset._get_spect(item)
        valid_seconds = len(mel) / 50.0
        output = predictor.predict_mel(torch.from_numpy(np.array(mel, copy=True)), fps=50)
        row = reference[key]
        trim_end = max(0.0, valid_seconds - 5.0)
        ref_beats = np.asarray(item["beat_time"], dtype=np.float64)
        ref_downbeats = (ref_beats[np.asarray(item["beat_value"]) == 1]
                         if item.get("downbeat_mask", True)
                         else np.asarray([], dtype=np.float64))
        new_beats = np.asarray(output.beat_times, dtype=np.float64)
        new_downbeats = np.asarray(output.downbeat_times, dtype=np.float64)
        new_subdivisions = np.asarray(output.subdivision_event_times, dtype=np.float64)
        ref_beats = ref_beats[(ref_beats >= 5.0) & (ref_beats <= trim_end)]
        ref_downbeats = ref_downbeats[(ref_downbeats >= 5.0) & (ref_downbeats <= trim_end)]
        new_beats_eval = new_beats[(new_beats >= 5.0) & (new_beats <= trim_end)]
        new_downbeats_eval = new_downbeats[(new_downbeats >= 5.0) & (new_downbeats <= trim_end)]
        ref_subdivisions = sd_targets.get(key, np.asarray([], dtype=np.float64))
        ref_subdivisions = ref_subdivisions[
            (ref_subdivisions >= 5.0) & (ref_subdivisions <= trim_end)]
        new_subdivisions_eval = new_subdivisions[
            (new_subdivisions >= 5.0) & (new_subdivisions <= trim_end)]
        beat_tp = event_matches(ref_beats, new_beats_eval)
        downbeat_tp = event_matches(ref_downbeats, new_downbeats_eval)
        subdivision_tp = event_matches(ref_subdivisions, new_subdivisions_eval,
                                       tolerance=0.070)
        old_beats = np.asarray((row.get("phase_payload") or {}).get("beat_times", []))
        exact_count = len(old_beats) == len(new_beats)
        max_rounding_error = (float(np.max(np.abs(old_beats - new_beats)))
                              if exact_count and len(old_beats) else None)
        exact_timestamp = bool(exact_count and
                               (max_rounding_error is None or max_rounding_error <= 0.00003))
        for name, tp, estimate, reference_events in (
                ("beat", beat_tp, new_beats_eval, ref_beats),
                ("downbeat", downbeat_tp, new_downbeats_eval, ref_downbeats)):
            fold_totals[f"{name}_tp"] += tp
            fold_totals[f"{name}_fp"] += len(estimate) - tp
            fold_totals[f"{name}_fn"] += len(reference_events) - tp
        if len(ref_subdivisions):
            fold_totals["subdivision_recordings"] += 1
            fold_totals["subdivision_tp"] += subdivision_tp
            fold_totals["subdivision_fp"] += len(new_subdivisions_eval) - subdivision_tp
            fold_totals["subdivision_fn"] += len(ref_subdivisions) - subdivision_tp
        fold_totals["recordings"] += 1
        fold_totals["timestamp_exact"] += int(exact_timestamp)
        fold_totals["timestamp_count_mismatch"] += int(not exact_count)
        fold_totals["max_rounded_timestamp_error"] = max(
            fold_totals["max_rounded_timestamp_error"],
            int(round((max_rounding_error or 0) * 1e9)))
        per_recording.append({
            "fold": fold, "key": key,
            "timestamp_count_exact": exact_count,
            "max_abs_candidate_time_error_s": max_rounding_error,
            "beat_tp": beat_tp, "beat_fp": len(new_beats_eval) - beat_tp,
            "beat_fn": len(ref_beats) - beat_tp,
            "downbeat_tp": downbeat_tp,
            "downbeat_fp": len(new_downbeats_eval) - downbeat_tp,
            "downbeat_fn": len(ref_downbeats) - downbeat_tp,
            "subdivision_tp": subdivision_tp,
            "subdivision_fp": len(new_subdivisions_eval) - subdivision_tp,
            "subdivision_fn": len(ref_subdivisions) - subdivision_tp,
            "predicted_G": output.G,
            "predicted_S": output.S,
            "reference_G": row.get("true_G"),
            "reference_S": row.get("true_S"),
            "historical_event_counts": row.get("events"),
        })
        baseline_events = row.get("events") or {}
        for name, counts in (("beat", [beat_tp, len(new_beats_eval) - beat_tp,
                                       len(ref_beats) - beat_tp]),
                             ("downbeat", [downbeat_tp,
                                           len(new_downbeats_eval) - downbeat_tp,
                                           len(ref_downbeats) - downbeat_tp]),
                             ("subdivision", [subdivision_tp,
                                              len(new_subdivisions_eval) - subdivision_tp,
                                              len(ref_subdivisions) - subdivision_tp])):
            old_counts = baseline_events.get(name)
            if old_counts is not None:
                fold_totals[f"{name}_count_exact"] += int(list(old_counts) == counts)
                fold_totals[f"{name}_count_compared"] += 1

        meter_ref = metrical_reference.get(key)
        if meter_ref and meter_ref.get("is_const_GS"):
            pred_g = output.G
            pred_s = output.S
            true_g, true_s = int(meter_ref["true_G"]), int(meter_ref["true_S"])
            predicted_numerator = output.numerator
            mel_t = torch.as_tensor(mel, dtype=torch.float32, device=predictor.device)
            with torch.inference_mode():
                _, _, _, enc_features = predict_and_stitch_fragments(
                    mel_t, predictor.model, 1500, border_size=150,
                    return_encoder_features=True, mixed_precision=True)
                grp_model = predictor.grouping_model or predictor.model
                grp_logits, grp_frames, _ = predict_and_stitch_fragments(
                    mel_t, grp_model, 1500, border_size=150,
                    return_encoder_features=False, mixed_precision=True)
                grp_valid = (grp_frames >= 0) & (grp_frames < mel_t.shape[0])
                p6_int = predictor.internal_readout.recording_probabilities(
                    enc_features.unsqueeze(0))[0]
                c0i_g, _ = marginalize_gs(p6_int)
                _, cond_db = pulse_sequence(
                    grp_logits[grp_valid], grp_frames[grp_valid], mel_t.shape[0])
                acf_g = acf_grouping_probabilities(cond_db)
            fold_totals["verified_meter_n"] += 1
            fold_totals["g_correct"] += int(pred_g == true_g)
            fold_totals["s_correct"] += int(pred_s == true_s)
            fold_totals["joint_correct"] += int((pred_g, pred_s) == (true_g, true_s))
            fold_totals["numerator_correct"] += int(
                predicted_numerator == canonical_numerator(true_g, true_s)
            )
            composition = meter_ref["composition_id"]
            per_recording[-1]["composition_id"] = composition
            per_recording[-1]["verified_GS_correct"] = (pred_g, pred_s) == (true_g, true_s)
            per_recording[-1]["G_probability_max_abs_error_vs_cached"] = float(
                np.max(np.abs(c0i_g.detach().cpu().numpy()
                              - np.asarray(meter_ref["probs"]["C0_I"]))))
            per_recording[-1]["ACF_probability_max_abs_error_vs_cached"] = float(
                np.max(np.abs(np.asarray(acf_g)
                              - np.asarray(meter_ref["probs"]["C1_acf"]))))
            per_recording[-1]["g_probabilities"] = np.asarray(
                output.g_probabilities).tolist()
            per_recording[-1]["s_probabilities"] = np.asarray(
                output.s_probabilities).tolist()
            fold_totals["max_C0I_probability_abs_error"] = max(
                fold_totals["max_C0I_probability_abs_error"],
                per_recording[-1]["G_probability_max_abs_error_vs_cached"])
            fold_totals["max_ACF_probability_abs_error"] = max(
                fold_totals["max_ACF_probability_abs_error"],
                per_recording[-1]["ACF_probability_max_abs_error_vs_cached"])
            if not hasattr(run_fold, "composition_scores"):
                run_fold.composition_scores = defaultdict(list)
            run_fold.composition_scores[(fold, composition)].append(
                int((pred_g, pred_s) == (true_g, true_s)))
        if index % 25 == 0 or index == len(keys):
            print(f"fold={fold} {index}/{len(keys)}", flush=True)

    result = dict(fold_totals)
    for name in ("beat", "downbeat", "subdivision"):
        tp, fp, fn = (result[f"{name}_{suffix}"] for suffix in ("tp", "fp", "fn"))
        result[f"{name}_precision"] = tp / (tp + fp) if tp + fp else 0.0
        result[f"{name}_recall"] = tp / (tp + fn) if tp + fn else 0.0
        result[f"{name}_f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    result["timestamp_exact_fraction"] = result["timestamp_exact"] / max(result["recordings"], 1)
    for name in ("beat", "downbeat", "subdivision"):
        compared = result.get(f"{name}_count_compared", 0)
        result[f"{name}_historical_count_exact_fraction"] = (
            result.get(f"{name}_count_exact", 0) / compared if compared else None)
    meter_n = result.get("verified_meter_n", 0)
    for metric in ("g", "s", "joint", "numerator"):
        result[f"{metric}_accuracy"] = (
            result.get(f"{metric}_correct", 0) / meter_n if meter_n else None)
    comp_values = [np.mean(values) for (f, _), values in
                   getattr(run_fold, "composition_scores", {}).items() if f == fold]
    result["composition_macro_joint_GS_accuracy"] = (
        float(np.mean(comp_values)) if comp_values else None)
    return result, per_recording


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/disk4/shared/beat_this/data")
    parser.add_argument("--reference-root", required=True)
    parser.add_argument("--metrical-reference", required=True)
    parser.add_argument("--verified-region-root", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--only-sd-targets", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_fold.composition_scores = defaultdict(list)
    results, recordings = {}, []
    for fold in (0, 5):
        results[str(fold)], fold_recordings = run_fold(args, fold)
        recordings.extend(fold_recordings)
    output = {"device": args.device, "folds": results, "recordings": recordings}
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
