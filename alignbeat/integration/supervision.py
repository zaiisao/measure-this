"""Fail-closed validation for the historical four-class SD supervision.

The checks in this module constrain which rows can enter the existing A3 target
and unmatched-mask builder. They do not change the four-class objective, target
weights, alignment cost, or sampler.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


APPROVED_SD_POSITIVE_DATASETS = frozenset({"asap"})
APPROVED_EXTERNAL_SD_NEGATIVE_DATASETS = frozenset(
    {"ballroom", "filosax", "guitarset", "hjdb"}
)
APPROVED_SD_NEGATIVE_DATASETS = (
    APPROVED_SD_POSITIVE_DATASETS | APPROVED_EXTERNAL_SD_NEGATIVE_DATASETS
)
APPROVED_EXTERNAL_SD_ANNOTATION_SOURCES = {
    "ballroom": "published_dance_class_meter+annotated_bar_length",
    "filosax": "collection_protocol",
    "guitarset": "official_jams:beat_position",
    "hjdb": "dataset_documentation:time_signature",
}
EXTERNAL_DATASETS_BY_ARM = {
    "A1": frozenset({"guitarset", "filosax"}),
    "A2": APPROVED_EXTERNAL_SD_NEGATIVE_DATASETS,
    "A3": APPROVED_EXTERNAL_SD_NEGATIVE_DATASETS,
}


def _validate_asap_region(row: dict) -> None:
    """Reject a supervised region unless score/performance provenance is verified."""
    if row.get("score_meter_pair_status") != "musicxml_score_performance_sequence_verified":
        raise ValueError("ASAP SD region lacks verified score/performance meter provenance")
    if row.get("label_status") != "supported_with_interpolation":
        raise ValueError("ASAP SD region has an unapproved label status")
    if row.get("performance_signature") != row.get("written_signature"):
        raise ValueError("ASAP SD region has inconsistent written/performance signatures")
    if (row.get("performance_B") != row.get("written_B")
            or row.get("B") != row.get("written_B")):
        raise ValueError("ASAP SD region has inconsistent annotated beat definitions")
    if row.get("performance_S") != row.get("S") or row.get("S") not in {"1", "3"}:
        raise ValueError("ASAP SD region has an unapproved or inconsistent subdivision factor")
    n, beats_per_bar = int(row["written_N"]), int(row["written_B"])
    if beats_per_bar < 1 or n % beats_per_bar or n // beats_per_bar != int(row["S"]):
        raise ValueError("ASAP SD region disagrees with written_N / written_B")
    if int(row.get("downbeat_interval_B_mismatches", -1)) != 0:
        raise ValueError("ASAP SD region contains a downbeat-cycle mismatch")
    if int(row.get("complete_downbeat_intervals_checked", 0)) < 1:
        raise ValueError("ASAP SD region lacks a checked beat-cycle interval")
    start, end = float(row["start_time_s"]), float(row["end_time_s"])
    if not (math.isfinite(start) and math.isfinite(end) and start < end):
        raise ValueError("ASAP SD region has invalid temporal bounds")


def load_verified_asap_sd_metadata(event_path: Path, region_path: Path,
                                   allowed_recordings: set[str]):
    """Load supported ASAP rows for train/dev recordings and validate each SD row.

    The caller supplies only the official train+development recording IDs. The
    held-out GTZAN dataset and any other recording IDs are never added to the
    returned dictionaries.
    """
    events: dict[str, list[dict]] = {}
    regions: dict[str, list[dict]] = {}
    region_by_key: dict[tuple[str, str], dict] = {}
    with Path(region_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            recording = row.get("recording_id", "")
            if recording not in allowed_recordings or row.get("supervision_mask") != "1":
                continue
            _validate_asap_region(row)
            key = (recording, str(row["region_index"]))
            if key in region_by_key:
                raise ValueError(f"duplicate verified ASAP region: {key}")
            region_by_key[key] = row
            regions.setdefault(recording, []).append(row)

    with gzip.open(event_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            recording = row.get("performance_id", "")
            if recording not in allowed_recordings or int(row.get("supervision_mask", 0)) != 1:
                continue
            if int(row.get("is_beat", 0)) != 0:
                continue
            region = region_by_key.get((recording, str(row.get("region_index", ""))))
            if region is None or region.get("S") != "3":
                raise ValueError(
                    f"explicit SD target is outside a verified ASAP S=3 region: {recording}")
            if (int(row.get("derived_S", 0)) != 3
                    or row.get("timestamp_kind") != "equal_spacing_interpolant"):
                raise ValueError(f"ASAP SD target has unexpected score-grid provenance: {recording}")
            if (row.get("performance_signature") != region.get("performance_signature")
                    or str(row.get("written_N")) != str(region.get("written_N"))):
                raise ValueError(f"ASAP SD target disagrees with its verified region: {recording}")
            timestamp = float(row["timestamp_seconds"])
            if not (float(region["start_time_s"]) < timestamp < float(region["end_time_s"])):
                raise ValueError(f"ASAP SD target is outside its verified region: {recording}")
            events.setdefault(recording, []).append(row)

    compositions = {
        recording: rows[0]["composition_id"]
        for recording, rows in regions.items() if rows
    }
    return events, regions, compositions


def _validate_external_s1(row: dict, dataset: str) -> None:
    if row.get("S") != "1" or row.get("sanity_status") != "compatible" \
            or row.get("source_status") != "matched":
        raise ValueError(f"external S=1 support is not verified: {dataset}/{row.get('recording_id')}")
    allowed_signatures = {"3/4", "4/4"} if dataset == "ballroom" else {"4/4"}
    if (row.get("annotation_source") != APPROVED_EXTERNAL_SD_ANNOTATION_SOURCES[dataset]
            or row.get("signature") not in allowed_signatures
            or row.get("written_D") != "4"):
        raise ValueError(f"external S=1 source/signature is not approved: {dataset}/{row.get('recording_id')}")
    numerator, denominator = (int(value) for value in row["signature"].split("/"))
    if (int(row["written_N"]) != int(row["written_B"])
            or int(row["written_N"]) != numerator
            or int(row["written_D"]) != denominator
            or int(row["complete_bar_intervals"]) < 1):
        raise ValueError(f"external S=1 region has inconsistent bar support: {dataset}/{row.get('recording_id')}")
    digest = row.get("beat_annotation_sha256", "").lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"external S=1 region lacks a valid beat-file hash: {dataset}/{row.get('recording_id')}")
    start, end = float(row["start_time_s"]), float(row["end_time_s"])
    if not (math.isfinite(start) and math.isfinite(end) and start < end):
        raise ValueError(f"external S=1 region has invalid time bounds: {dataset}/{row.get('recording_id')}")


def load_verified_external_s1_manifest(path: Path, fold: int,
                                        training_items: set[str], arm: str):
    """Select and validate only the current fold's approved training S=1 rows."""
    path = Path(path)
    allowed_datasets = EXTERNAL_DATASETS_BY_ARM.get(str(arm))
    if allowed_datasets is None:
        raise ValueError(f"unknown expansion arm {arm!r}; no S=1 whitelist is defined")
    required = {
        "dataset", "recording_id", "composition_id", "split_fold", "signature",
        "written_N", "written_D", "written_B", "S", "start_time_s", "end_time_s",
        "complete_bar_intervals", "beat_annotation_sha256", "source_status",
        "sanity_status", "annotation_source",
    }
    rows_by_item: dict[str, list[dict]] = {}
    counts = Counter()
    audit = {
        "manifest_path": str(path.resolve()),
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "approved_external_datasets": sorted(allowed_datasets),
        "training_recordings_by_dataset": {},
        "training_complete_bar_intervals_by_dataset": {},
        "harmonix_training_rows": 0,
    }
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"external S=1 manifest is missing fields: {sorted(missing)}")
        for row in reader:
            dataset = row.get("dataset", "").strip().lower()
            recording = row.get("recording_id", "").strip()
            item = f"{dataset}/{recording}"
            if item not in training_items:
                continue
            if row.get("split_fold") == str(int(fold)):
                raise ValueError(f"development fold row leaked into training S=1 manifest: {item}")
            if dataset == "harmonix":
                audit["harmonix_training_rows"] += 1
                raise ValueError("Harmonix is not approved for explicit SD supervision")
            if dataset not in allowed_datasets:
                raise ValueError(f"dataset {dataset!r} is not approved for S=1 support: {item}")
            _validate_external_s1(row, dataset)
            rows_by_item.setdefault(item, []).append(row)
            counts[dataset] += 1
            audit["training_complete_bar_intervals_by_dataset"][dataset] = (
                audit["training_complete_bar_intervals_by_dataset"].get(dataset, 0)
                + int(row["complete_bar_intervals"]))
    audit["training_recordings_by_dataset"] = dict(sorted(counts.items()))
    audit["total_training_recordings"] = sum(counts.values())
    audit["harmonix_training_rows"] = 0
    return rows_by_item, audit
