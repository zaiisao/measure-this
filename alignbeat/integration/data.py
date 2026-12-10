"""Beat This' data pipeline with AlignBeat beat-period and optional verified SD fields."""
import csv
import gzip
import json
import numpy as np
import re
import torch
from collections import Counter, defaultdict
from torch.utils.data import DataLoader, Sampler
import random


class CompositionBalancedSampler(Sampler):
    """Fixed-budget 10/10/80 S3/S1/ordinary composition-balanced sampling."""
    def __init__(self, groups, n, seed):
        self.groups = groups
        self.n = int(n)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self):
        return self.n

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        s3_cap = 4 * sum(len(ix) for ix in self.groups["s3"].values())
        quotas = {"s3": min(int(round(self.n * 0.10)), s3_cap),
                  "s1": int(round(self.n * 0.10))}
        quotas["other"] = self.n - sum(quotas.values())
        selected = []
        repeat_counts = defaultdict(int)
        for group in ("s3", "s1", "other"):
            comps = self.groups[group]
            quota = quotas[group]
            if not comps or quota == 0:
                continue
            comp_ids = list(comps)
            rng.shuffle(comp_ids)
            # Cycle uniformly over compositions, then choose a performance within
            # each composition. For S3 cap a recording at four sampled crops/epoch.
            while quota > 0:
                progressed = False
                for comp in comp_ids:
                    if quota <= 0:
                        break
                    candidates = [i for i in comps[comp]
                                  if group != "s3" or repeat_counts[(group, i)] < 4]
                    if not candidates:
                        continue
                    idx = rng.choice(candidates)
                    selected.append(idx)
                    repeat_counts[(group, idx)] += 1
                    quota -= 1
                    progressed = True
                if not progressed:
                    raise RuntimeError(f"sampler quota cannot be met for {group}")
        rng.shuffle(selected)
        return iter(selected)
from pathlib import Path
from beat_this.dataset import BeatDataModule
from beat_this.dataset.dataset import BeatTrackingDataset
from alignbeat.integration.supervision import (
    load_verified_asap_sd_metadata,
    load_verified_external_s1_manifest,
)


FOUR_CLASS_NAMES = ("DB", "B", "SD", "BG")
SD, BG = 2, 3
DEFAULT_SD_LABEL_ROOT = Path(__file__).resolve().parents[5] / "subdivision_label_construction"


class AlignBeatDataset(BeatTrackingDataset):
    """Adds "beat_period" to every item: the piece's median beat period in seconds.

    It describes the whole performance, not the sampled 30 s excerpt, and is measured
    after the tempo augmentation so it matches the stretched annotations. Median,
    because asap's rubato pulls a mean. 0.0 when a piece has under two beats, which
    the criterion reads as "fall back to the fixed scale" rather than dividing by zero.
    """

    def _get_spect(self, item):
        # Upstream's __getitem__ passes the augmented item here and nowhere else we
        # can reach, so the period is measured here and attached in __getitem__.
        beat_times = np.asarray(item["beat_time"], dtype=np.float64)
        period = float(np.median(np.diff(beat_times))) if beat_times.size >= 2 else 0.0
        self._beat_period = period if np.isfinite(period) and period > 0.0 else 0.0
        return super()._get_spect(item)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if isinstance(item, dict):
            item["beat_period"] = self._beat_period
            if getattr(self, "four_class", False):
                self._attach_four_class_fields(item)
        return item

    def _attach_four_class_fields(self, item):
        """Attach variable-length SD targets as bytes and candidate-specific U masks.

        The official dataset still chooses/augments the crop and transforms beat times.
        Score-derived SD times and supported meter-region bounds receive the identical
        tempo factor and crop offset. Unverified time remains SD/BG-marginalized.
        """
        n = int(self.four_class_candidates)
        fps = float(self.fps)
        window_seconds = n / fps
        path = Path(item["spect_path"])
        recording = path.parent.name
        match = re.search(r"_ts(-?\d+)$", path.stem)
        tempo_pct = int(match.group(1)) if match else 0
        tempo_factor = 1.0 + tempo_pct / 100.0
        crop_start = float(item["start_frame"]) / fps
        valid_seconds = float(np.asarray(item["padding_mask"], dtype=bool).sum()) / fps

        rows = self.sd_events.get(recording, [])
        regions = self.sd_regions.get(recording, [])
        eval_sd = []
        for row in rows:
            if int(row["is_beat"]) != 0:
                continue
            local_t = float(row["timestamp_seconds"]) / tempo_factor - crop_start
            if 0.0 < local_t <= valid_seconds:
                eval_sd.append(local_t)

        train_sd = eval_sd if self.sd_supervision == "full" else []
        unmatched = np.zeros((n, 4), dtype=np.bool_)
        unmatched[:, SD] = True
        unmatched[:, BG] = True
        cell_start = np.arange(n, dtype=np.float64) * (window_seconds / n)
        cell_end = (np.arange(n, dtype=np.float64) + 1.0) * (window_seconds / n)
        candidate_regions = np.zeros(n, dtype=np.int64)
        candidate_regions[cell_end > valid_seconds] = -1
        unmatched[candidate_regions < 0] = False
        if self.sd_supervision == "full":
            # A candidate is assigned an exhaustive BG label only when its entire
            # possible timestamp support lies inside a verified score-meter region.
            # The regression support is strictly inside its cell; using whole cells is
            # therefore conservative at score-region boundaries.
            for region in regions:
                start = float(region["start_time_s"]) / tempo_factor - crop_start
                end = float(region["end_time_s"]) / tempo_factor - crop_start
                if end <= 0.0 or start >= valid_seconds:
                    continue
                inside = ((candidate_regions >= 0) &
                          (cell_start >= max(0.0, start)) &
                          (cell_end <= min(valid_seconds, end)))
                unmatched[inside, SD] = False
                unmatched[inside, BG] = True

        # Expanded S=1 labels are a separate experiment-only mask override. The
        # regions originate in the verified Measure This manifest, are expressed
        # in source-audio seconds, and receive the same crop/tempo transform.
        dataset = item.get("dataset", "")
        if self.expanded_s1 is not None and dataset:
            external = self.expanded_s1.get(f"{dataset}/{recording}", [])
            for region in external:
                start = float(region["start_time_s"]) / tempo_factor - crop_start
                end = float(region["end_time_s"]) / tempo_factor - crop_start
                if end <= 0.0 or start >= valid_seconds:
                    continue
                inside = ((candidate_regions >= 0) &
                          (cell_start >= max(0.0, start)) &
                          (cell_end <= min(valid_seconds, end)))
                # This task adds only S=1 negative evidence; it never creates SD
                # positives. Keep the existing ASAP positive targets untouched.
                unmatched[inside, SD] = False
                unmatched[inside, BG] = True

        item["four_class_sd_times"] = np.asarray(train_sd, dtype=np.float64).tobytes()
        item["four_class_eval_sd_times"] = np.asarray(eval_sd, dtype=np.float64).tobytes()
        item["four_class_unmatched_masks"] = unmatched
        item["four_class_candidate_regions"] = candidate_regions
        item["four_class_recording_id"] = recording
        item["four_class_composition_id"] = getattr(self, "sd_compositions", {}).get(recording, "")
        eval_regions = []
        count_regions = []
        for region in regions:
            start = float(region["start_time_s"]) / tempo_factor - crop_start
            end = float(region["end_time_s"]) / tempo_factor - crop_start
            if end > 0.0 and start < valid_seconds:
                count_regions.append({
                    "start_s": max(0.0, start), "end_s": min(valid_seconds, end),
                    "count": (2 if int(region["S"]) == 1 else 3),
                    "composition_id": str(region.get("composition_id",
                                                       getattr(self, "sd_compositions", {}).get(recording, ""))),
                    "source": "verified_asap_score_performance_region",
                })
                eval_regions.append({
                    "start_s": max(0.0, start), "end_s": min(valid_seconds, end),
                    "B": int(region["written_B"]), "S": int(region["S"]),
                    "N": int(region["written_N"]), "D": int(region["written_D"]),
                    "signature": region["written_signature"],
                })
        item["four_class_eval_regions"] = json.dumps(eval_regions, separators=(",", ":"))
        # Count supervision is separate from the A3 event objective and its
        # existing validation metadata. Include only the fail-closed ASAP rows
        # above and approved external S=1 regions for training compositions.
        # S=1 corresponds to two subdivisions per beat; S=3 corresponds to three.
        if self.expanded_s1 is not None and dataset:
            for region in self.expanded_s1.get(f"{dataset}/{recording}", []):
                start = float(region["start_time_s"]) / tempo_factor - crop_start
                end = float(region["end_time_s"]) / tempo_factor - crop_start
                if end <= 0.0 or start >= valid_seconds:
                    continue
                count_regions.append({
                    "start_s": max(0.0, start), "end_s": min(valid_seconds, end),
                    "count": 2,
                    "composition_id": str(region["composition_id"]),
                    "source": "approved_external_verified_s1_region",
                })
        item["four_class_count_regions"] = json.dumps(count_regions, separators=(",", ":"))


class AlignBeatDataModule(BeatDataModule):
    """Upstream's splits/loaders with optional fold-filtered verified SD metadata."""

    def __init__(self, *args, four_class=False, sd_supervision="none",
                 sd_label_root=None, four_class_candidates=1500,
                 expanded_s1_manifest=None, expansion_arm="A0",
                 composition_balanced=False, **kwargs):
        super().__init__(*args, **kwargs)
        if sd_supervision not in {"none", "full"}:
            raise ValueError("sd_supervision must be 'none' or 'full'")
        self.four_class = bool(four_class)
        self.sd_supervision = sd_supervision
        self.sd_label_root = Path(sd_label_root) if sd_label_root else DEFAULT_SD_LABEL_ROOT.resolve()
        self.four_class_candidates = int(four_class_candidates)
        self.expanded_s1_manifest = Path(expanded_s1_manifest) if expanded_s1_manifest else None
        self.expansion_arm = str(expansion_arm)
        self.composition_balanced = bool(composition_balanced)
        self.expanded_s1 = None
        self.expanded_s1_audit = None

    def _load_sd_metadata(self, allowed_recordings):
        event_path = self.sd_label_root / "grid_events.jsonl.gz"
        region_path = self.sd_label_root / "region_manifest.csv"
        if not event_path.is_file() or not region_path.is_file():
            raise FileNotFoundError(f"verified SD manifests missing under {self.sd_label_root}")
        # The official Beat This loader has already divided the current fold into
        # train and development items. Only those recording IDs enter this validator.
        # Explicit positives must resolve to a verified ASAP S=3 score-grid region.
        return load_verified_asap_sd_metadata(
            event_path, region_path, set(allowed_recordings))

    def setup(self, stage):
        super().setup(stage)
        if stage in ("fit", "validate") and self.four_class:
            split_items = set(getattr(self, "train_items", [])) | set(getattr(self, "val_items", []))
            allowed = {name.split("/", 1)[1] for name in split_items
                       if name.startswith("asap/")}
            events, regions, compositions = self._load_sd_metadata(allowed)
            if self.expanded_s1_manifest is not None:
                self.expanded_s1, self.expanded_s1_audit = load_verified_external_s1_manifest(
                    self.expanded_s1_manifest,
                    int(self.fold),
                    set(getattr(self, "train_items", [])),
                    self.expansion_arm,
                )
            else:
                self.expanded_s1 = None
                self.expanded_s1_audit = None
        for split in ("train", "val", "test", "predict"):
            dataset = getattr(self, f"{split}_dataset", None)
            if type(dataset) is BeatTrackingDataset:
                dataset.__class__ = AlignBeatDataset
                if split in ("train", "val") and self.four_class:
                    dataset.four_class = True
                    dataset.sd_supervision = self.sd_supervision
                    dataset.four_class_candidates = self.four_class_candidates
                    dataset.sd_events = events
                    dataset.sd_regions = regions
                    dataset.sd_compositions = compositions
                    dataset.expanded_s1 = self.expanded_s1
        if stage == "fit" and self.composition_balanced:
            self._build_composition_sampler()

    def _build_composition_sampler(self):
        """Composition-aware S1/S3 exposure with unchanged epoch update budget."""
        ds = self.train_dataset
        groups = {"s3": {}, "s1": {}, "other": {}}
        for index, item in enumerate(ds.items):
            name = str(item["spect_path"])
            parts = name.split("/")
            dataset, recording = parts[0], parts[1]
            key = f"{dataset}/{recording}"
            if dataset == "guitarset":
                # GuitarSet's six player files are performances of the same song.
                song = re.sub(r"^\d+_", "", recording).replace("_comp_mix", "")
                comp = f"guitarset/{song}"
            elif dataset == "asap":
                comp = f"asap/{getattr(ds, 'sd_compositions', {}).get(recording, recording)}"
            else:
                comp = key
            if dataset == "asap":
                s_values = {int(row.get("S", 0))
                            for row in getattr(ds, "sd_regions", {}).get(recording, [])}
                group = "s3" if 3 in s_values else ("s1" if 1 in s_values else "other")
            elif key in (self.expanded_s1 or {}):
                group = "s1"
            else:
                group = "other"
            groups[group].setdefault(comp, []).append(index)
        quotas = {"s3": min(int(round(len(ds) * 0.10)),
                             4 * sum(len(ix) for ix in groups["s3"].values())),
                  "s1": int(round(len(ds) * 0.10))}
        quotas["other"] = len(ds) - sum(quotas.values())
        # If a requested stratum is empty, redistribute its quota evenly to the
        # populated strata; current ASAP folds have all three strata populated.
        missing_mass = sum(quotas[g] for g in groups if not groups[g])
        for group in groups:
            if groups[group]:
                quotas[group] += missing_mass // sum(bool(v) for v in groups.values())
        self._expansion_sampler = CompositionBalancedSampler(
            groups, len(ds), 20261119 + int(self.fold or 0))
        audit_sampler = CompositionBalancedSampler(
            groups, len(ds), 20261119 + int(self.fold or 0))
        sampled = Counter()
        repetitions = Counter()
        for idx in audit_sampler:
            for group, comps in groups.items():
                if any(idx in indexes for indexes in comps.values()):
                    sampled[group] += 1
                    repetitions[(group, idx)] += 1
                    break
        self.sampling_audit = {
            "group_compositions": {g: len(v) for g, v in groups.items()},
            "group_recordings": {g: sum(len(x) for x in v.values()) for g, v in groups.items()},
            "group_mass": {g: quotas[g] / len(ds) for g in groups},
            "one_epoch_sampled_recordings_by_group": dict(sampled),
            "max_recording_repeats_by_group": {
                g: max((count for (group, _), count in repetitions.items() if group == g), default=0)
                for g in groups},
            "num_samples_per_epoch": len(ds),
        }

    def train_dataloader(self):
        if not self.composition_balanced:
            return super().train_dataloader()
        return DataLoader(self.train_dataset, num_workers=self.num_workers,
                          batch_size=self.batch_size,
                          sampler=self._expansion_sampler, drop_last=True,
                          pin_memory=True)
