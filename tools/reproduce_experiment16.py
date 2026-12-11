#!/usr/bin/env python3
"""Rebuild selected Experiment 16 metrics from frozen C0 and A5 feature caches.

The root argument is the existing research checkout; no predictions or checkpoints
are written there. This script only reads its artifacts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from alignbeat.model.meter import (
    MetricalReadout,
    canonical_numerator,
    canonical_numerator_probabilities,
    marginalize_gs,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("research_root", type=Path)
    args = parser.parse_args()
    base = args.research_root / "validation/joint_metrical_segmentation"
    references = {}
    with (base / "experiment_16/predictions/per_recording_phase_c_d.jsonl").open() as f:
        for line in f:
            item = json.loads(line)
            if item["is_const_GS"]:
                references[(item["fold"], item["key"])] = item

    predictions = {}
    torch.set_num_threads(4)
    for fold in (0, 5):
        cache = torch.load(base / f"beat_synchronous_meter/cache/dev_a5_fold{fold}.pt",
                           map_location="cpu", weights_only=False)["items"]
        readouts = {}
        for arm in ("C0-IE",):
            ckpt = torch.load(base / f"beat_synchronous_meter/checkpoints/fold{fold}_{arm}_step1000.pt",
                              map_location="cpu", weights_only=True)
            head = MetricalReadout()
            head.load_state_dict(ckpt["head_state_dict"], strict=True)
            readouts[arm] = head.eval()
        for key, item in cache.items():
            ref = references.get((fold, key))
            if ref is None:
                continue
            with torch.inference_mode():
                q_ie = readouts["C0-IE"].recording_probabilities(
                    item["features_f16"].float())
            # The phase-E scoring script consumed these saved fold-level
            # posteriors (rounded in its diagnostic JSONL). Use them here so this
            # reproduction uses exactly its evaluated population and inputs.
            _, s_ie = marginalize_gs(q_ie)
            g_i = torch.as_tensor(ref["probs"]["C0_I"])
            acf = torch.as_tensor(ref["probs"]["C1_acf"])
            product = g_i * acf
            g = product / product.sum()
            joint = torch.cat((s_ie[:1] * g, s_ie[1:] * g)).numpy()
            predictions[(fold, key)] = (ref, g.numpy(), joint)

    all_rows = [v for v in predictions.values()]
    joint_correct = []
    g_correct = []
    num_correct = []
    composition = {}
    class_counts = {}
    for ref, g, joint in all_rows:
        true_g, true_s = int(ref["true_G"]), int(ref["true_S"])
        gs = ((2, 2), (3, 2), (4, 2), (2, 3), (3, 3), (4, 3))
        pred_pair = gs[int(joint.argmax())]
        correct = pred_pair == (true_g, true_s)
        joint_correct.append(correct)
        g_correct.append(int(g.argmax()) + 2 == true_g)
        true_num = canonical_numerator(true_g, true_s)
        p_num, numerators = canonical_numerator_probabilities(
            torch.as_tensor(joint)
        )
        pred_num = numerators[int(p_num.argmax())]
        num_correct.append(pred_num == true_num)
        comp = ref["composition_id"]
        composition.setdefault(comp, []).append(correct)
        class_counts.setdefault(f"({true_g},{true_s})", [0, 0])
        class_counts[f"({true_g},{true_s})"][1] += 1
        class_counts[f"({true_g},{true_s})"][0] += int(correct)
    n = len(joint_correct)
    result = {
        "constant_meter_recordings": n,
        "joint_gs_accuracy": float(np.mean(joint_correct)),
        "composition_macro_joint_gs_accuracy": float(np.mean(
            [np.mean(v) for v in composition.values()])),
        "g_accuracy": float(np.mean(g_correct)),
        "canonical_numerator_accuracy": float(np.mean(num_correct)),
        "composition_count": len(composition),
        "per_class_recall": {key: hits / count for key, (hits, count) in class_counts.items()},
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
