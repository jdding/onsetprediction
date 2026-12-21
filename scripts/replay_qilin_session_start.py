#!/usr/bin/env python3
"""Compare tabular label-access rules at the first request of each Qilin session."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from replay_qilin_dense import (
    DEFAULT_ANCHORS,
    DEFAULT_BRIDGE,
    DEFAULT_EVENTS,
    DEFAULT_SPEC,
    FEATURE_SETS,
    MODELS,
    add_observable_features,
    add_resolution,
    add_state_features,
    bootstrap_deltas,
    digest,
    fit_scores,
    load_all_data,
    load_resolution_metadata,
    load_split_frame,
)


PROJECT = Path(__file__).resolve().parents[1]
CONTRACT_ID = "qilin_session_start"
DEFAULT_OUTPUT = PROJECT / "runs/qilin_session_start"


def fail(message: str) -> None:
    raise RuntimeError(f"{CONTRACT_ID}_BLOCK: {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS, help="Reconstructed Qilin requests (Parquet)")
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS, help="Chronological event log (Parquet)")
    parser.add_argument("--bridge", type=Path, default=DEFAULT_BRIDGE, help="Directory with model inputs")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="JSON with split definitions")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for the local results")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Number of paired user resamples")
    parser.add_argument("--seed", type=int, default=20260912, help="Random seed")
    parser.add_argument("--data-only", action="store_true",
                        help="Report population and label counts without fitting predictors")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in (args.anchors, args.events, args.bridge, args.spec):
        if not path.exists():
            fail(f"missing input {path}")

    spec = json.loads(args.spec.read_text())
    q60 = int(spec["split_contract"]["global_q60_request_time_ms"])
    q70 = int(spec["split_contract"]["global_q70_request_time_ms"])
    resolution, source_audit = load_resolution_metadata(args.anchors, args.events)
    anchor_mode = pd.read_parquet(
        args.anchors, columns=["user_idx", "begin_time", "session_pos"]
    ).rename(columns={"user_idx": "user_id"})
    anchor_mode["request_time_ms"] = (anchor_mode.begin_time * 1000).astype("int64")
    start_keys = anchor_mode.loc[
        anchor_mode.session_pos.eq(0), ["user_id", "request_time_ms"]
    ].drop_duplicates()

    frame = load_split_frame(args.bridge, args.anchors)
    frame, timing_audit = add_observable_features(frame, args.bridge)
    frame = add_resolution(frame, resolution)
    frame = frame.merge(start_keys.assign(is_session_start=True), on=["user_id", "request_time_ms"], how="inner")

    all_data = load_all_data(args.bridge, resolution, args.seed)
    all_data = all_data.merge(start_keys, on=["user_id", "request_time_ms"], how="inner")
    frame, slot_frame, state_audit = add_state_features(frame, all_data)

    original_counts = {
        split: {
            "rows": int(len(part)),
            "positives": int(part.label.sum()),
            "users": int(part.user_id.nunique()),
        }
        for split, part in frame.groupby("split")
    }
    expected_test = {"rows": 4824, "positives": 627, "users": 2685}
    if original_counts["test"] != expected_test:
        fail(f"session-start test drift {original_counts['test']} != {expected_test}")

    mature_train = frame[
        frame.split.eq("train") & frame.resolution_time_ms.le(q60)
    ].copy()
    mature_valid = frame[
        frame.split.eq("valid") & frame.resolution_time_ms.le(q70)
    ].copy()
    test = frame[frame.split.eq("test")].copy().reset_index(drop=True)
    maturity = {
        "train_as_of_q60": {"rows": int(len(mature_train)), "positives": int(mature_train.label.sum())},
        "valid_as_of_q70": {"rows": int(len(mature_valid)), "positives": int(mature_valid.label.sum())},
        "test": expected_test,
        "dropped_train_unmature": int(original_counts["train"]["rows"] - len(mature_train)),
        "dropped_valid_unmature": int(original_counts["valid"]["rows"] - len(mature_valid)),
    }
    if mature_train.label.nunique() != 2:
        fail("mature session-start train lacks both classes")

    test_slots = slot_frame[slot_frame.split.eq("test")].reset_index(drop=True)
    if not test_slots[["user_id", "request_time_ms", "label"]].equals(
        test[["user_id", "request_time_ms", "label"]]
    ):
        fail("state export/test key drift")
    test_slots.to_csv(args.output / "state_slots.csv", index=False)

    result = {
        "schema": "qilin.session_start.v1",
        "contract": CONTRACT_ID,
        "status": "DATA_CONTRACT_PASS" if args.data_only else "RUN_COMPLETE",
        "task": "first recommendation anchor in each reconstructed session, conditioned on prior recommendation and search history",
        "comparison_boundary": "Absolute AP is not compared with dense-feed onset because the target population and prevalence differ.",
        "resolution_policy": {
            "positive": "first qualifying later search in the same reconstructed session",
            "negative": "final observed event in reconstructed session plus 30 minutes",
            "target_maturity": "train resolved by q60; validation resolved by q70",
        },
        "cutoffs_ms": {"q60": q60, "q70": q70},
        "source_hashes": {
            "anchors": digest(args.anchors),
            "events": digest(args.events),
            "bridge_all_data": digest(args.bridge / "all_data.csv"),
        },
        "source_audit": source_audit,
        "timing_audit": timing_audit,
        "state_audit": state_audit,
        "original_counts": original_counts,
        "maturity_counts": maturity,
        "feature_sets": FEATURE_SETS,
    }
    if not args.data_only:
        rows = []
        scores = {}
        score_frame = test[["user_id", "request_time_ms", "label"]].copy()
        for model_kind in MODELS:
            for feature_set, columns in FEATURE_SETS.items():
                score = fit_scores(mature_train, test, columns, model_kind, args.seed)
                scores[(model_kind, feature_set)] = score
                score_frame[f"{model_kind}__{feature_set}"] = score
                rows.append({
                    "model": model_kind,
                    "feature_set": feature_set,
                    "train_rows": int(len(mature_train)),
                    "train_positives": int(mature_train.label.sum()),
                    "ap": float(average_precision_score(test.label, score)),
                    "auc": float(roc_auc_score(test.label, score)),
                })
        paired, bootstrap = bootstrap_deltas(
            test.label.to_numpy(dtype=np.int8),
            test.user_id.to_numpy(dtype=np.int64),
            scores,
            args.bootstrap,
            args.seed,
        )
        score_frame.to_csv(args.output / "test_scores.csv", index=False)
        result["rows"] = rows
        result["paired_deltas"] = paired
        result["bootstrap"] = bootstrap

    result_path = args.output / "qilin_session_start.json"
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "status": result["status"],
        "result": str(result_path),
        "maturity_counts": maturity,
        "test_state_audit": state_audit["test"],
        "rows": result.get("rows", []),
        "paired_deltas": result.get("paired_deltas", []),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
