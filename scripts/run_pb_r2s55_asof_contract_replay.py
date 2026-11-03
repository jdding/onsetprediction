#!/usr/bin/env python3
"""Event-driven as-of replay for transparent Qilin contract readers.

This runner keeps the promoted dense-feed test anchors but replaces the
513-minute negative-label proxy with reconstructed-session close time. It also
requires training and validation targets to be mature at their decision
cutoffs. It never modifies the frozen PB-R2S41 artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from bisect import bisect_left
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from run_pb_r2s23_clean_state_time_baseline import (  # noqa: E402
    TIMING_FEATURES,
    add_observable_features,
    load_split_frame,
)

CONTRACT_ID = "PB_R2S55_ASOF_CONTRACT_REPLAY"
SESSION_LEN = 10
MODELS = ("logistic", "hgbdt")
DEFAULT_ANCHORS = PROJECT / "provenance/qilin_feed2search/work/qp1_feed_to_search_table.parquet"
DEFAULT_EVENTS = PROJECT / "provenance/qilin_feed2search/work/qp1_reconstructed_events.parquet"
DEFAULT_BRIDGE = PROJECT / "data/processed/pb_r2s41_global_q70_nhp/actual_repro"
DEFAULT_SPEC = PROJECT / "PAPER_B_DATA_SPEC_GLOBAL_Q70_20260710.json"
DEFAULT_OUTPUT = PROJECT / "reports/pb_r2s55_asof_replay"


def fail(message: str) -> None:
    raise RuntimeError(f"{CONTRACT_ID}_BLOCK: {message}")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_resolution_metadata(anchors_path: Path, events_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    anchors = pd.read_parquet(
        anchors_path,
        columns=["user_idx", "event_id", "begin_time", "label_next_search", "time_to_next_search"],
    )
    events = pd.read_parquet(
        events_path,
        columns=["user_idx", "event_id", "begin_time", "event_type", "recon_session_id"],
    )
    keys = ["user_idx", "event_id", "begin_time"]
    r_events = events.loc[events.event_type.eq("R"), keys + ["recon_session_id"]]
    merged = anchors.merge(r_events, on=keys, validate="one_to_one")
    if len(merged) != len(anchors):
        fail(f"anchor/session join rows={len(merged)} expected={len(anchors)}")
    session_close = events.groupby("recon_session_id").begin_time.max() + 1800.0
    merged["user_id"] = merged.user_idx.astype("int64")
    merged["request_time_ms"] = (merged.begin_time * 1000).astype("int64")
    merged["positive_resolution_s"] = merged.begin_time + merged.time_to_next_search
    merged["session_resolution_s"] = np.where(
        merged.label_next_search.eq(1),
        merged.positive_resolution_s,
        merged.recon_session_id.map(session_close),
    )
    if merged.session_resolution_s.isna().any():
        fail("missing session resolution time")
    last_event_s = float(events.begin_time.max())
    negative_beyond_observed = int((
        merged.label_next_search.eq(0) & merged.session_resolution_s.gt(last_event_s)
    ).sum())
    keep = [
        "user_id", "request_time_ms", "label_next_search", "session_resolution_s",
        "positive_resolution_s", "recon_session_id",
    ]
    return merged[keep].copy(), {
        "anchor_rows": int(len(merged)),
        "event_rows": int(len(events)),
        "last_observed_event_s": last_event_s,
        "negative_anchors_with_timeout_beyond_last_observed_event": negative_beyond_observed,
        "followup_caveat": "Last observed event is a lower bound on collection end; source collection metadata is still required.",
    }


def add_resolution(frame: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    out = frame.merge(meta, on=["user_id", "request_time_ms"], validate="one_to_one")
    if len(out) != len(frame):
        fail(f"resolution merge rows={len(out)} expected={len(frame)}")
    if not out.label.astype(int).eq(out.label_next_search.astype(int)).all():
        fail("bridge/source label mismatch")
    out["resolution_time_ms"] = (out.session_resolution_s * 1000).round().astype("int64")
    return out


def load_all_data(bridge_dir: Path, meta: pd.DataFrame, seed: int) -> pd.DataFrame:
    frame = pd.read_csv(bridge_dir / "all_data.csv")
    frame = frame.merge(meta, on=["user_id", "request_time_ms"], validate="one_to_one")
    if not frame.label.astype(int).eq(frame.label_next_search.astype(int)).all():
        fail("all_data/source label mismatch")
    frame["resolution_time_ms"] = (frame.session_resolution_s * 1000).round().astype("int64")
    rng = np.random.default_rng(seed)
    frame["permuted_label"] = rng.permutation(frame.label.to_numpy(dtype=int))
    return frame.sort_values(["user_id", "request_time_ms"], kind="mergesort").reset_index(drop=True)


def state_columns(mode: str) -> list[str]:
    return [
        f"{mode}_slot_{pos:02d}_{label}"
        for pos in range(1, SESSION_LEN + 1)
        for label in ("negative", "positive")
    ]


STATE_COLUMNS = {mode: state_columns(mode) for mode in ("official", "strict", "permuted")}
FEATURE_SETS = {
    "timing_only": TIMING_FEATURES,
    "official_state_only": STATE_COLUMNS["official"],
    "strict_state_only": STATE_COLUMNS["strict"],
    "permuted_state_only": STATE_COLUMNS["permuted"],
    "timing_plus_official_state": TIMING_FEATURES + STATE_COLUMNS["official"],
    "timing_plus_strict_state": TIMING_FEATURES + STATE_COLUMNS["strict"],
    "timing_plus_permuted_state": TIMING_FEATURES + STATE_COLUMNS["permuted"],
}


def left_pad(values: list[int]) -> list[int]:
    tail = values[-SESSION_LEN:]
    return [0] * (SESSION_LEN - len(tail)) + tail


def add_state_features(frame: pd.DataFrame, all_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    by_user = {
        int(user): group.reset_index(drop=True)
        for user, group in all_data.groupby("user_id", sort=False)
    }
    times = {
        user: group.request_time_ms.to_numpy(dtype=np.int64)
        for user, group in by_user.items()
    }
    feature_rows: list[dict[str, float]] = []
    slot_rows: list[dict[str, Any]] = []
    audits = {
        split: {"rows": 0, "prior_slots": 0, "unresolved_slots": 0, "rows_affected": 0,
                "unresolved_positive_slots": 0, "same_future_search_slots": 0}
        for split in ("train", "valid", "test")
    }
    for row in frame.itertuples(index=False):
        user = int(row.user_id)
        anchor = int(row.request_time_ms)
        group = by_user[user]
        stop = bisect_left(times[user], anchor)
        prior = group.iloc[max(0, stop - SESSION_LEN):stop]
        observable = prior.resolution_time_ms.to_numpy(dtype=np.int64) <= anchor
        official = [int(label) + 1 for label in prior.label]
        strict = [int(label) + 1 if seen else 0 for label, seen in zip(prior.label, observable)]
        permuted = [int(label) + 1 for label in prior.permuted_label]
        encoded: dict[str, float] = {}
        exported: dict[str, Any] = {
            "user_id": user, "request_time_ms": anchor, "label": int(row.label), "split": row.split,
        }
        for mode, values in (("official", official), ("strict", strict), ("permuted", permuted)):
            padded = left_pad(values)
            for pos, value in enumerate(padded, 1):
                encoded[f"{mode}_slot_{pos:02d}_negative"] = float(value == 1)
                encoded[f"{mode}_slot_{pos:02d}_positive"] = float(value == 2)
                exported[f"{mode}_slot_{pos:02d}"] = int(value)
        unresolved = ~observable
        audit = audits[str(row.split)]
        audit["rows"] += 1
        audit["prior_slots"] += int(len(prior))
        audit["unresolved_slots"] += int(unresolved.sum())
        audit["rows_affected"] += int(unresolved.any())
        audit["unresolved_positive_slots"] += int((unresolved & prior.label.eq(1).to_numpy()).sum())
        if len(prior):
            same_future = (
                unresolved
                & prior.label.eq(1).to_numpy()
                & np.isclose(prior.positive_resolution_s.to_numpy(float), float(row.positive_resolution_s))
            )
            audit["same_future_search_slots"] += int(same_future.sum())
        feature_rows.append(encoded)
        slot_rows.append(exported)
    features = pd.DataFrame(feature_rows)
    out = pd.concat([frame.reset_index(drop=True), features], axis=1)
    return out, pd.DataFrame(slot_rows), audits


def fit_scores(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], model_kind: str, seed: int) -> np.ndarray:
    medians = {
        column: float(pd.to_numeric(train[column], errors="coerce").median())
        if pd.to_numeric(train[column], errors="coerce").notna().any() else 0.0
        for column in columns
    }
    train_x = train[columns].fillna(medians).to_numpy(dtype=np.float64)
    test_x = test[columns].fillna(medians).to_numpy(dtype=np.float64)
    labels = train.label.to_numpy(dtype=int)
    if model_kind == "logistic":
        timing = [i for i, name in enumerate(columns) if name in TIMING_FEATURES]
        if timing:
            scaler = StandardScaler()
            train_x[:, timing] = scaler.fit_transform(train_x[:, timing])
            test_x[:, timing] = scaler.transform(test_x[:, timing])
        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    elif model_kind == "hgbdt":
        model = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.04, max_leaf_nodes=15,
            l2_regularization=0.08, random_state=seed,
        )
    else:
        fail(f"unknown model {model_kind}")
    model.fit(train_x, labels)
    scores = model.predict_proba(test_x)[:, 1].astype(np.float64)
    if not np.isfinite(scores).all():
        fail(f"non-finite scores for {model_kind}")
    return scores


def prepare_weighted_ap(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    return order, ends, labels[order].astype(np.float64)


def weighted_ap(prepared: tuple[np.ndarray, np.ndarray, np.ndarray], weights: np.ndarray) -> float:
    order, ends, labels = prepared
    w = weights[order]
    positives = labels * w
    total_pos = float(positives.sum())
    if total_pos <= 0:
        return float("nan")
    tp = np.cumsum(positives)[ends]
    total = np.cumsum(w)[ends]
    delta_tp = np.diff(np.r_[0.0, tp])
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    return float(np.sum(precision * (delta_tp / total_pos)))


def bootstrap_deltas(
    labels: np.ndarray,
    users: np.ndarray,
    scores: dict[tuple[str, str], np.ndarray],
    n_boot: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    unique_users, inverse = np.unique(users, return_inverse=True)
    prepared = {key: prepare_weighted_ap(labels, value) for key, value in scores.items()}
    unit = np.ones(len(labels), dtype=np.float64)
    for key, value in scores.items():
        exact = float(average_precision_score(labels, value))
        replay = weighted_ap(prepared[key], unit)
        if abs(exact - replay) > 1e-10:
            fail(f"weighted AP mismatch {key}: {replay} vs {exact}")
    contrasts = (
        ("official_minus_strict", "timing_plus_official_state", "timing_plus_strict_state"),
        ("official_minus_permuted", "timing_plus_official_state", "timing_plus_permuted_state"),
        ("strict_minus_timing", "timing_plus_strict_state", "timing_only"),
    )
    rng = np.random.default_rng(seed)
    draws = {(model, name): [] for model in MODELS for name, _, _ in contrasts}
    for _ in range(n_boot):
        user_counts = rng.multinomial(len(unique_users), np.full(len(unique_users), 1 / len(unique_users)))
        weights = user_counts[inverse].astype(np.float64)
        aps = {key: weighted_ap(value, weights) for key, value in prepared.items()}
        for model in MODELS:
            for name, left, right in contrasts:
                draws[(model, name)].append(aps[(model, left)] - aps[(model, right)])
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        for name, left, right in contrasts:
            values = np.asarray(draws[(model, name)], dtype=float)
            if not np.isfinite(values).all():
                fail(f"non-finite bootstrap draws for {model}/{name}")
            rows.append({
                "model": model,
                "contrast": name,
                "left": left,
                "right": right,
                "delta_ap": float(average_precision_score(labels, scores[(model, left)]) - average_precision_score(labels, scores[(model, right)])),
                "delta_ap_ci95": [float(x) for x in np.quantile(values, [0.025, 0.975])],
                "n_boot": int(n_boot),
            })
    return rows, {"user_clusters": int(len(unique_users)), "replicates": int(n_boot), "seed": int(seed)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--bridge", type=Path, default=DEFAULT_BRIDGE)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in (args.anchors, args.events, args.bridge, args.spec):
        if not path.exists():
            fail(f"missing input {path}")
    spec = json.loads(args.spec.read_text())
    q60 = int(spec["split_contract"]["global_q60_request_time_ms"])
    q70 = int(spec["split_contract"]["global_q70_request_time_ms"])
    meta, source_audit = load_resolution_metadata(args.anchors, args.events)
    frame = load_split_frame(args.bridge, args.anchors)
    frame, timing_audit = add_observable_features(frame, args.bridge)
    frame = add_resolution(frame, meta)
    all_data = load_all_data(args.bridge, meta, args.seed)
    frame, slot_frame, state_audit = add_state_features(frame, all_data)
    original_counts = {
        split: {"rows": int(len(part)), "positives": int(part.label.sum())}
        for split, part in frame.groupby("split")
    }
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
        "test": {"rows": int(len(test)), "positives": int(test.label.sum()), "users": int(test.user_id.nunique())},
        "dropped_train_unmature": int(original_counts["train"]["rows"] - len(mature_train)),
        "dropped_valid_unmature": int(original_counts["valid"]["rows"] - len(mature_valid)),
    }
    if maturity["test"] != {"rows": 13934, "positives": 2832, "users": 3070}:
        fail(f"test population drift {maturity['test']}")
    test_slots = slot_frame[slot_frame.split.eq("test")].reset_index(drop=True)
    if not test_slots[["user_id", "request_time_ms", "label"]].equals(
        test[["user_id", "request_time_ms", "label"]]
    ):
        fail("state export/test key drift")
    test_slots.to_csv(args.output / "state_slots.csv", index=False)
    result: dict[str, Any] = {
        "schema": "onsetcheck.pb_r2s55_asof_contract_replay.v1",
        "contract": CONTRACT_ID,
        "status": "DATA_CONTRACT_PASS" if args.data_only else "RUN_COMPLETE",
        "resolution_policy": {
            "positive": "first qualifying later search in the same reconstructed session",
            "negative": "final observed event in reconstructed session plus 30 minutes",
            "target_maturity": "train targets resolved by q60; validation targets resolved by q70",
        },
        "cutoffs_ms": {"q60": q60, "q70": q70},
        "source_hashes": {
            "anchors": digest(args.anchors), "events": digest(args.events),
            "bridge_train": digest(args.bridge / "train.csv"),
            "bridge_valid": digest(args.bridge / "valid.csv"),
            "bridge_test": digest(args.bridge / "test.csv"),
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
        rows: list[dict[str, Any]] = []
        score_frame = test[["user_id", "request_time_ms", "label"]].copy()
        scores: dict[tuple[str, str], np.ndarray] = {}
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
            test.label.to_numpy(dtype=int), test.user_id.to_numpy(dtype=int),
            scores, args.bootstrap, args.seed,
        )
        score_frame.to_csv(args.output / "test_scores.csv", index=False)
        result["rows"] = rows
        result["paired_deltas"] = paired
        result["bootstrap"] = bootstrap
    result_path = args.output / "PB_R2S55_ASOF_REPLAY.json"
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "status": result["status"], "result": str(result_path),
        "maturity_counts": maturity,
        "test_state_audit": state_audit["test"],
        "rows": result.get("rows", []),
        "paired_deltas": result.get("paired_deltas", []),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
