#!/usr/bin/env python3
"""Compare clean C0 readouts with the saved Experiment 16 per-recording outputs."""

import json
from pathlib import Path

import torch
from alignbeat.model.meter import MetricalReadout


ROOT = Path("/home/sogang/jaehoon/measure-this")
BASE = ROOT / "validation/joint_metrical_segmentation"
torch.set_num_threads(4)

for fold in (0, 5):
    cache = torch.load(BASE / f"beat_synchronous_meter/cache/dev_a5_fold{fold}.pt",
                       map_location="cpu", weights_only=False)["items"]
    references = {}
    with (BASE / "experiment_16/predictions/per_recording_phase_c_d.jsonl").open() as f:
        for line in f:
            item = json.loads(line)
            if item["fold"] == fold:
                references[item["key"]] = item
    output = {}
    for arm in ("C0-I", "C0-IE"):
        checkpoint = torch.load(
            BASE / f"beat_synchronous_meter/checkpoints/fold{fold}_{arm}_step1000.pt",
            map_location="cpu", weights_only=True)
        readout = MetricalReadout()
        readout.load_state_dict(checkpoint["head_state_dict"], strict=True)
        readout.eval()
        max_error = 0.0
        count = 0
        for key, item in cache.items():
            if key not in references:
                continue
            with torch.inference_mode():
                q6 = readout.recording_probabilities(item["features_f16"].float())
                actual = q6.reshape(2, 3).sum(dim=0).numpy()
            expected = references[key]["probs"]["C0_I" if arm == "C0-I" else "C0_IE"]
            max_error = max(max_error, float(abs(actual - torch.tensor(expected).numpy()).max()))
            count += 1
        output[arm] = {"matched_recordings": count, "max_abs_error_rounded_reference": max_error}
    print(json.dumps({"fold": fold, **output}))
