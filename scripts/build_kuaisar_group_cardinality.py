#!/usr/bin/env python3
"""Build the project-local synchronized recommendation-group cardinality table."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
SPEC_PATH = PROJECT / "PAPER_B_DATA_SPEC_R2S50_20260722.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def parse_args() -> argparse.Namespace:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=resolve_project_path(spec["sources"]["shared_raw_recommendations"]["path"]),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=resolve_project_path(spec["sources"]["derived_cardinality"]["path"]),
    )
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    return parser.parse_args()


def normalize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    user = pd.to_numeric(chunk["user_id"], errors="coerce")
    timestamp = pd.to_numeric(chunk["timestamp"], errors="coerce")
    valid = user.notna() & timestamp.notna()
    if not bool(valid.all()):
        raise RuntimeError(f"invalid user/timestamp rows: {int((~valid).sum())}")
    timestamp_values = timestamp.to_numpy(np.float64)
    rounded = np.rint(timestamp_values)
    if not np.allclose(timestamp_values, rounded, rtol=0.0, atol=1e-6):
        raise RuntimeError("non-integral timestamp values found in KuaiSAR rec_inter.csv")
    return pd.DataFrame(
        {
            "user_id": user.to_numpy(np.int64),
            "timestamp_ms": rounded.astype(np.int64),
        }
    )


def build_counts(source: Path, chunksize: int) -> tuple[pd.DataFrame, int]:
    partials: list[pd.DataFrame] = []
    rows = 0
    for chunk in pd.read_csv(source, usecols=["user_id", "timestamp"], chunksize=chunksize):
        normalized = normalize_chunk(chunk)
        rows += len(normalized)
        partial = (
            normalized.groupby(["user_id", "timestamp_ms"], sort=False)
            .size()
            .rename("synchronized_rec_group_cardinality")
            .reset_index()
        )
        partials.append(partial)
    combined = pd.concat(partials, ignore_index=True)
    cardinality = (
        combined.groupby(["user_id", "timestamp_ms"], sort=False)[
            "synchronized_rec_group_cardinality"
        ]
        .sum()
        .reset_index()
        .sort_values(["user_id", "timestamp_ms"], kind="mergesort")
        .reset_index(drop=True)
    )
    maximum = int(cardinality["synchronized_rec_group_cardinality"].max())
    if maximum > np.iinfo(np.int16).max:
        raise RuntimeError(f"cardinality exceeds int16: {maximum}")
    cardinality["synchronized_rec_group_cardinality"] = cardinality[
        "synchronized_rec_group_cardinality"
    ].astype(np.int16)
    return cardinality, rows


def summarize(cardinality: pd.DataFrame) -> dict[str, Any]:
    values = cardinality["synchronized_rec_group_cardinality"].to_numpy(np.int64)
    return {
        "unique_groups": int(len(cardinality)),
        "minimum": int(values.min()),
        "maximum": int(values.max()),
        "multi_item_group_fraction": float(np.mean(values > 1)),
        "quantiles": {
            str(q): float(np.quantile(values, q))
            for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
        },
        "keys_unique": bool(
            ~cardinality.duplicated(["user_id", "timestamp_ms"], keep=False).any()
        ),
    }


def main() -> None:
    args = parse_args()
    started = time.time()
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    source_spec = spec["sources"]["shared_raw_recommendations"]
    derived_spec = spec["sources"]["derived_cardinality"]
    source = args.source.resolve()
    output = args.output.resolve()
    output.relative_to(PROJECT.resolve())

    source_hash = sha256(source)
    if source_hash != source_spec["sha256"]:
        raise RuntimeError(f"source hash mismatch: {source_hash} != {source_spec['sha256']}")
    cardinality, source_rows = build_counts(source, args.chunksize)
    summary = summarize(cardinality)
    if source_rows != int(source_spec["expected_rows"]):
        raise RuntimeError(
            f"source row mismatch: {source_rows} != {source_spec['expected_rows']}"
        )
    if summary["unique_groups"] != int(derived_spec["expected_unique_groups"]):
        raise RuntimeError(
            "unique group mismatch: "
            f"{summary['unique_groups']} != {derived_spec['expected_unique_groups']}"
        )
    if not summary["keys_unique"] or summary["minimum"] < 1:
        raise RuntimeError("invalid cardinality table")

    output.parent.mkdir(parents=True, exist_ok=True)
    cardinality.to_parquet(output, index=False)
    provenance = {
        "schema": "onsetcheck.pb_r2s50_cardinality_provenance.v1",
        "date": "2026-07-22",
        "source": spec["sources"]["shared_raw_recommendations"]["path"],
        "source_sha256": source_hash,
        "source_rows": int(source_rows),
        "builder": str(Path(__file__).resolve().relative_to(PROJECT)),
        "builder_sha256": sha256(Path(__file__).resolve()),
        "spec": str(SPEC_PATH.relative_to(PROJECT)),
        "spec_sha256": sha256(SPEC_PATH),
        "output": str(output.relative_to(PROJECT)),
        "output_sha256": sha256(output),
        "summary": summary,
        "runtime_seconds": float(time.time() - started),
    }
    provenance_path = output.with_suffix(".provenance.json")
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(provenance, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
