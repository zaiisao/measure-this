#!/usr/bin/env python3
"""Compare the clean model to the preserved historical implementation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run_once(args, legacy, input_path, output_path):
    source = (Path(args.historical_root).resolve() if legacy
             else Path(__file__).resolve().parents[1])
    code = r'''
import argparse, sys, torch
p = argparse.ArgumentParser()
p.add_argument("--source", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
p.add_argument("--device", required=True)
p.add_argument("--legacy", action="store_true")
a = p.parse_args()
sys.path.insert(0, a.source)
if a.legacy:
    from alignbeat.model.tracker import AlignBeatTracker
    model = AlignBeatTracker(
        subset_head_kwargs={"num_candidates":1500,"train_length":1500,
                            "attention_layers":2,"num_classes":4,
                            "identity_candidates":True,"max_offset":0.499},
        subdivision_count_head=True)
else:
    from alignbeat.model.tracker import MeasureThisTracker
    model = MeasureThisTracker()
state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
state = {k.removeprefix("model."):v for k,v in state.items() if k.startswith("model.")}
model.load_state_dict(state, strict=True)
model.to(a.device).eval()
x = torch.load(a.input, map_location=a.device, weights_only=True)
with torch.inference_mode():
    y = model(x)
torch.save({k:v.detach().float().cpu() for k,v in y.items()}, a.output)
'''
    command = [sys.executable, "-c", code, "--source", str(source),
               "--checkpoint", str(Path(args.checkpoint).resolve()),
               "--input", str(input_path), "--output", str(output_path),
               "--device", args.device]
    if legacy:
        command.append("--legacy")
    env = os.environ.copy()
    if args.device.startswith("cuda:"):
        env["CUDA_VISIBLE_DEVICES"] = args.device.split(":", 1)[1]
        command[command.index(args.device)] = "cuda:0"
    subprocess.run(command, check=True, cwd="/tmp", env=env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="measure-this-parity-") as directory:
        directory = Path(directory)
        input_path = directory / "input.pt"
        old_path, new_path = directory / "historical.pt", directory / "reconstructed.pt"
        import torch
        torch.save(torch.randn(1, 1500, 128,
                               generator=torch.Generator().manual_seed(2401)), input_path)
        run_once(args, True, input_path, old_path)
        run_once(args, False, input_path, new_path)
        old = torch.load(old_path, map_location="cpu", weights_only=True)
        new = torch.load(new_path, map_location="cpu", weights_only=True)
        result = {}
        for name in ("encoder_features", "class_logits", "t_hat"):
            diff = (old[name] - new[name]).abs()
            result[name] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean())}
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
