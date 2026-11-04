#!/usr/bin/env python3
"""PB-R2S47B reduced source-localization audit on frozen KuaiSAR splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier


PROJECT = Path(__file__).resolve().parents[1]
SPEC_PATH = PROJECT / "PAPER_B_DATA_SPEC_R2S47_20260715.json"
FEASIBILITY_PATH = PROJECT / "reports/PB_R2S47A_KUAISAR_REDUCED_AUDIT_FEASIBILITY_20260715.json"
RUN_GATE_PATH = PROJECT / "reports/PB_R2S47_PLAN_TO_RUN_GATE.json"
CODE_REVIEW_PATH = PROJECT / "reports/PB_R2S47_EXPERIMENT_CODE_REVIEW.json"
DEFAULT_OUTPUT = PROJECT / "reports/pb_r2s47b"

FREQUENCY = [
    "past_search_log",
    "past_rec_log",
    "past_search_rate",
    "minutes_since_last_search_log",
]
STATE = FREQUENCY + [
    "recent_rec_30m_log",
    "recent_search_24h_log",
    "hour_sin",
    "hour_cos",
    "source_profile_max_log",
]
CONTEXT_CONTINUOUS = ["current_positive", "cat_profile_log"]
CONTEXT_RAW = ["current_positive", "current_cat", "cat_profile_log"]
BASE_COLUMNS = ["user_id", "timestamp_ms", "split", "label_enter"]

GRID = [
    {"n_estimators": 180, "max_depth": 3, "learning_rate": 0.045, "subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 10, "reg_lambda": 1.0},
    {"n_estimators": 260, "max_depth": 3, "learning_rate": 0.035, "subsample": 0.85, "colsample_bytree": 0.9, "min_child_weight": 6, "reg_lambda": 2.0},
    {"n_estimators": 220, "max_depth": 4, "learning_rate": 0.035, "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 8, "reg_lambda": 3.0},
    {"n_estimators": 360, "max_depth": 2, "learning_rate": 0.03, "subsample": 0.95, "colsample_bytree": 0.95, "min_child_weight": 4, "reg_lambda": 1.5},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-iters", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def quantile_edges(values: np.ndarray) -> list[float]:
    return sorted(set(float(x) for x in np.quantile(values, [0.25, 0.5, 0.75])))


def matched_cells(frame: pd.DataFrame, search_edges: list[float], rec_edges: list[float]) -> np.ndarray:
    search_bin = np.digitize(frame["past_search_log"].to_numpy(float), search_edges)
    rec_bin = np.digitize(frame["recent_rec_30m_log"].to_numpy(float), rec_edges)
    angle = np.mod(np.arctan2(frame["hour_sin"].to_numpy(float), frame["hour_cos"].to_numpy(float)), 2 * np.pi)
    hour_bin = np.floor(angle / (np.pi / 2)).astype(int)
    return search_bin * 20 + rec_bin * 4 + hour_bin


def shuffle_context(
    frame: pd.DataFrame,
    search_edges: list[float],
    rec_edges: list[float],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = frame.copy()
    cells = matched_cells(frame, search_edges, rec_edges)
    rng = np.random.default_rng(seed)
    donor_index = np.arange(len(frame))
    original = frame[CONTEXT_RAW].to_numpy(copy=True)
    shuffled = original.copy()
    for cell in np.unique(cells):
        idx = np.flatnonzero(cells == cell)
        if len(idx) < 2:
            continue
        order = rng.permutation(idx)
        donor = np.roll(order, 1)
        shuffled[order] = original[donor]
        donor_index[order] = donor
    out.loc[:, CONTEXT_RAW] = shuffled
    reassigned = donor_index != np.arange(len(frame))
    value_changed = np.any(original != shuffled, axis=1)
    cell_mismatch = cells[donor_index] != cells
    original_hash = pd.util.hash_pandas_object(frame[CONTEXT_RAW], index=False).to_numpy()
    shuffled_hash = pd.util.hash_pandas_object(out[CONTEXT_RAW], index=False).to_numpy()
    per_cell_preserved = all(
        np.array_equal(np.sort(original_hash[cells == cell]), np.sort(shuffled_hash[cells == cell]))
        for cell in np.unique(cells)
    )
    return out, {
        "cells": int(len(np.unique(cells))),
        "rows": int(len(frame)),
        "rows_reassigned": int(reassigned.sum()),
        "reassigned_fraction": float(reassigned.mean()),
        "rows_with_actual_context_change": int(value_changed.sum()),
        "actual_context_change_fraction": float(value_changed.mean()),
        "donor_cell_mismatch_rows": int(cell_mismatch.sum()),
        "per_cell_joint_marginal_preserved": bool(per_cell_preserved),
        "joint_marginal_preserved": bool(
            np.array_equal(
                np.sort(pd.util.hash_pandas_object(frame[CONTEXT_RAW], index=False).to_numpy()),
                np.sort(pd.util.hash_pandas_object(out[CONTEXT_RAW], index=False).to_numpy()),
            )
        ),
    }


def one_hot_context(frame: pd.DataFrame, categories: list[int]) -> np.ndarray:
    category_to_index = {value: index for index, value in enumerate(categories)}
    unknown_index = len(categories)
    cat_index = np.array(
        [category_to_index.get(int(value), unknown_index) for value in frame["current_cat"]],
        dtype=np.int32,
    )
    one_hot = np.zeros((len(frame), len(categories) + 1), dtype=np.float32)
    one_hot[np.arange(len(frame)), cat_index] = 1.0
    continuous = frame[CONTEXT_CONTINUOUS].to_numpy(np.float32)
    return np.concatenate([continuous, one_hot], axis=1)


def matrices(frame: pd.DataFrame, categories: list[int]) -> dict[str, np.ndarray]:
    frequency = frame[FREQUENCY].to_numpy(np.float32)
    state = frame[STATE].to_numpy(np.float32)
    context = one_hot_context(frame, categories)
    return {
        "frequency_only": frequency,
        "observable_state_only": state,
        "current_context_only": context,
        "state_plus_context": np.concatenate([state, context], axis=1),
    }


def model_config(config: dict[str, Any], scale_pos_weight: float, seed: int) -> dict[str, Any]:
    return {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": seed,
        "scale_pos_weight": scale_pos_weight,
        "verbosity": 0,
        **config,
    }


def fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    x_test: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    positives = max(float(y_train.sum()), 1.0)
    scale = max(float(len(y_train) - y_train.sum()), 1.0) / positives
    model = XGBClassifier(**model_config(config, scale, seed))
    model.fit(x_train, y_train)
    return model.predict_proba(x_validation)[:, 1], model.predict_proba(x_test)[:, 1]


def select_config(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    smoke: bool,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    rows: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any], np.ndarray] | None = None
    configs = GRID[:2] if smoke else GRID
    for index, raw_config in enumerate(configs):
        config = dict(raw_config)
        if smoke:
            config["n_estimators"] = 24
        val_score, _ = fit_predict(x_train, y_train, x_validation, x_validation[:1], config, seed)
        ap = float(average_precision_score(y_validation, val_score))
        rows.append({"grid_index": index, "validation_ap": ap, "config": config})
        if best is None or ap > best[0]:
            best = (ap, config, val_score)
    assert best is not None
    return best[1], rows, best[2]


def score_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    return {
        "ap": float(average_precision_score(y, score)),
        "auc": float(roc_auc_score(y, score)),
    }


def weighted_ap_prepared(y: np.ndarray, score: np.ndarray) -> dict[str, np.ndarray]:
    order = np.argsort(score, kind="mergesort")[::-1]
    y_sorted = y[order].astype(np.float64)
    score_sorted = score[order]
    endpoints = np.r_[np.flatnonzero(np.diff(score_sorted)), len(score_sorted) - 1]
    return {"order": order, "y": y_sorted, "endpoints": endpoints}


def weighted_ap(prepared: dict[str, np.ndarray], row_weights: np.ndarray) -> float:
    weights = row_weights[prepared["order"]].astype(np.float64)
    positives = prepared["y"] * weights
    total_positive = float(positives.sum())
    if total_positive <= 0:
        return math.nan
    total = np.cumsum(weights)[prepared["endpoints"]]
    true_positive = np.cumsum(positives)[prepared["endpoints"]]
    precision = np.divide(true_positive, total, out=np.zeros_like(true_positive), where=total > 0)
    recall = true_positive / total_positive
    recall_delta = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_delta * precision))


def bootstrap_delta(
    y: np.ndarray,
    user_ids: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    users, inverse = np.unique(user_ids, return_inverse=True)
    prep_a = weighted_ap_prepared(y, score_a)
    prep_b = weighted_ap_prepared(y, score_b)
    # Verify the fixed-order implementation before using it in the bootstrap.
    unit = np.ones(len(y), dtype=np.float64)
    if abs(weighted_ap(prep_a, unit) - average_precision_score(y, score_a)) > 1e-10:
        raise RuntimeError("weighted AP implementation does not match sklearn")
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(iterations):
        counts = rng.multinomial(len(users), np.full(len(users), 1.0 / len(users)))
        row_weights = counts[inverse]
        delta = weighted_ap(prep_a, row_weights) - weighted_ap(prep_b, row_weights)
        if np.isfinite(delta):
            deltas.append(float(delta))
    if len(deltas) < max(30, int(iterations * 0.9)):
        raise RuntimeError("too few finite user-cluster bootstrap draws")
    arr = np.asarray(deltas)
    point = float(average_precision_score(y, score_a) - average_precision_score(y, score_b))
    return {
        "point_delta": point,
        "bootstrap_mean": float(arr.mean()),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "iterations_requested": int(iterations),
        "iterations_finite": int(len(arr)),
        "unit": "user",
        "users": int(len(users)),
    }


def smoke_subset(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = []
    for offset, (_split, part) in enumerate(frame.groupby("split", sort=False)):
        take = min(30000, len(part))
        parts.append(part.sample(n=take, random_state=seed + offset))
    return pd.concat(parts, ignore_index=True)


def anchor_fingerprints(frame: pd.DataFrame) -> np.ndarray:
    columns = ["user_id", "timestamp_ms", "label_enter", *STATE, *CONTEXT_RAW]
    values = pd.util.hash_pandas_object(frame[columns], index=False).to_numpy(dtype="uint64")
    return np.array([f"{int(value):016x}" for value in values], dtype=object)


def evaluate_partition(
    entry: dict[str, Any],
    args: argparse.Namespace,
    partition_index: int,
    reader_spec: dict[str, Any],
) -> dict[str, Any]:
    frame = pd.read_parquet(PROJECT / entry["path"], columns=BASE_COLUMNS + sorted(set(STATE + CONTEXT_RAW)))
    if args.smoke:
        frame = smoke_subset(frame, args.seed + partition_index * 100)
    frames = {split: frame[frame["split"] == split].reset_index(drop=True) for split in ("train", "validation", "test")}
    categories = sorted(int(value) for value in frames["train"]["current_cat"].unique())
    category_set = set(categories)
    unseen_categories = {
        split: {
            "rows": int((~part["current_cat"].isin(category_set)).sum()),
            "values": sorted(int(value) for value in set(part["current_cat"].unique()) - category_set),
        }
        for split, part in frames.items()
    }
    partition_seed = int(reader_spec["random_seed"]) + partition_index
    search_edges = quantile_edges(frames["train"]["past_search_log"].to_numpy(float))
    rec_edges = quantile_edges(frames["train"]["recent_rec_30m_log"].to_numpy(float))
    shuffled_frames: dict[str, pd.DataFrame] = {}
    shuffle_audit: dict[str, Any] = {}
    for offset, split in enumerate(("train", "validation", "test")):
        shuffled_frames[split], shuffle_audit[split] = shuffle_context(
            frames[split],
            search_edges,
            rec_edges,
            int(reader_spec["context_shuffle_seed"]) + 10 * partition_index + offset,
        )
    x = {split: matrices(part, categories) for split, part in frames.items()}
    x_shuffled = {split: matrices(part, categories)["state_plus_context"] for split, part in shuffled_frames.items()}
    y = {split: frames[split]["label_enter"].to_numpy(np.int8) for split in frames}
    selected_config, grid_rows, _ = select_config(
        x["train"]["state_plus_context"],
        y["train"],
        x["validation"]["state_plus_context"],
        y["validation"],
        args.smoke,
        partition_seed,
    )
    scores: dict[str, np.ndarray] = {}
    variants = ["frequency_only", "observable_state_only", "current_context_only", "state_plus_context"]
    for variant in variants:
        _val, scores[variant] = fit_predict(
            x["train"][variant], y["train"], x["validation"][variant], x["test"][variant],
            selected_config, partition_seed,
        )
    _val, scores["state_plus_matched_context_shuffle"] = fit_predict(
        x_shuffled["train"], y["train"], x_shuffled["validation"], x_shuffled["test"],
        selected_config, partition_seed,
    )
    rng = np.random.default_rng(int(reader_spec["label_permutation_seed"]) + partition_index)
    permuted_train_labels = rng.permutation(y["train"])
    _val, scores["state_plus_context_train_label_permutation"] = fit_predict(
        x["train"]["state_plus_context"], permuted_train_labels,
        x["validation"]["state_plus_context"], x["test"]["state_plus_context"],
        selected_config, partition_seed,
    )
    metrics = {variant: score_metrics(y["test"], score) for variant, score in scores.items()}
    contrast_pairs = [
        ("observable_state_only", "frequency_only"),
        ("state_plus_context", "observable_state_only"),
        ("state_plus_context", "state_plus_matched_context_shuffle"),
        ("state_plus_context", "state_plus_context_train_label_permutation"),
    ]
    iterations = min(args.bootstrap_iters, 30) if args.smoke else args.bootstrap_iters
    contrasts = {}
    for offset, (left, right) in enumerate(contrast_pairs):
        key = f"{left}_minus_{right}"
        contrasts[key] = bootstrap_delta(
            y["test"], frames["test"]["user_id"].to_numpy(), scores[left], scores[right],
            iterations, args.seed + partition_index * 10000 + 500 + offset,
        )
    score_frame = pd.DataFrame({
        "row_index": np.arange(len(frames["test"]), dtype=np.int64),
        "anchor_fingerprint": anchor_fingerprints(frames["test"]),
        "user_id": frames["test"]["user_id"].to_numpy(),
        "timestamp_ms": frames["test"]["timestamp_ms"].to_numpy(),
        "label_enter": y["test"],
        **scores,
    })
    return {
        "dataset_id": entry["id"],
        "path": entry["path"],
        "rows": {split: int(len(part)) for split, part in frames.items()},
        "positives": {split: int(y[split].sum()) for split in y},
        "test_users": int(frames["test"]["user_id"].nunique()),
        "test_prevalence": float(y["test"].mean()),
        "category_vocabulary": {
            "source": "training split only",
            "known_values": categories,
            "unknown_bucket_index": len(categories),
            "unseen": unseen_categories,
        },
        "model_seed": partition_seed,
        "selected_config": selected_config,
        "grid_validation": grid_rows,
        "shuffle_audit": shuffle_audit,
        "metrics": metrics,
        "contrasts": contrasts,
        "scores": score_frame,
    }


def promotion(partitions: list[dict[str, Any]], smoke: bool, spec: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    checks["registered_variants_complete"] = all(
        set(part["metrics"]) == set(spec["registered_variants"]) for part in partitions
    )
    checks["score_keys_unique"] = all(
        part["scores"]["anchor_fingerprint"].is_unique and part["scores"]["row_index"].is_unique
        for part in partitions
    )
    checks["finite_metrics"] = all(
        np.isfinite(value)
        for part in partitions for metric in part["metrics"].values() for value in metric.values()
    )
    checks["matched_shuffle_exact"] = all(
        row["reassigned_fraction"] == 1.0
        and row["joint_marginal_preserved"]
        and row["per_cell_joint_marginal_preserved"]
        and row["donor_cell_mismatch_rows"] == 0
        and row["actual_context_change_fraction"]
        >= float(spec["matched_context_shuffle"]["minimum_actual_context_change_fraction"])
        for part in partitions for row in part["shuffle_audit"].values()
    )
    checks["label_permutation_collapses"] = all(
        part["metrics"]["state_plus_context_train_label_permutation"]["ap"]
        <= max(2.0 * part["test_prevalence"], part["test_prevalence"] + 0.003)
        for part in partitions
    )
    state_keys = "observable_state_only_minus_frequency_only"
    checks["state_over_frequency_interval_positive_both"] = all(
        part["contrasts"][state_keys]["ci_low"] > 0 for part in partitions
    )
    context_key = "state_plus_context_minus_state_plus_matched_context_shuffle"
    context_rows = [part["contrasts"][context_key] for part in partitions]
    same_direction = np.sign(context_rows[0]["point_delta"]) == np.sign(context_rows[1]["point_delta"])
    both_bounded = all(row["ci_low"] <= 0 <= row["ci_high"] for row in context_rows)
    checks["context_readout_replicable_or_bounded"] = bool(same_direction or both_bounded)
    if smoke:
        status = (
            "PASS_R2S47B_SMOKE"
            if checks["finite_metrics"]
            and checks["matched_shuffle_exact"]
            and checks["score_keys_unique"]
            and checks["registered_variants_complete"]
            else "BLOCK_R2S47B_SMOKE"
        )
    else:
        status = "PROMOTE_KUAISAR_REDUCED_SOURCE_LOCALIZATION" if all(checks.values()) else "HOLD_KUAISAR_REDUCED_SOURCE_LOCALIZATION"
    return {"status": status, "checks": checks}


def validate_full_run_contract(args: argparse.Namespace, spec: dict[str, Any], feasibility: dict[str, Any]) -> dict[str, Any]:
    if args.smoke:
        return {"status": "SMOKE_CONTRACT", "checks": {"feasibility_passed": True}}
    run_gate = json.loads(RUN_GATE_PATH.read_text(encoding="utf-8"))
    code_review = json.loads(CODE_REVIEW_PATH.read_text(encoding="utf-8"))
    current_spec_hash = sha256(SPEC_PATH)
    current_feasibility_hash = sha256(FEASIBILITY_PATH)
    spec_dataset_hashes = {entry["id"]: entry["sha256"] for entry in spec["datasets"]}
    feasibility_dataset_hashes = {
        entry["dataset_id"]: entry["sha256"] for entry in feasibility.get("dataset_audits", [])
    }
    checks = {
        "feasibility_passed": feasibility.get("status") == "PASS_R2S47A_READY_FOR_INDEPENDENT_REVIEW",
        "feasibility_binds_current_spec": feasibility.get("data_spec_sha256") == current_spec_hash,
        "feasibility_dataset_hashes_match_spec": feasibility_dataset_hashes == spec_dataset_hashes,
        "feasibility_builder_hash_matches_spec": (
            feasibility.get("feature_provenance_audit", {}).get("builder_sha256")
            == spec.get("feature_provenance", {}).get("builder_sha256")
        ),
        "bootstrap_iterations_frozen": args.bootstrap_iters == int(spec["uncertainty"]["bootstrap_iterations"]),
        "runner_seed_frozen": args.seed == int(spec["reader"]["random_seed"]),
        "dataset_hashes_match": all(
            sha256(PROJECT / entry["path"]) == entry["sha256"] for entry in spec["datasets"]
        ),
        "independent_review_passed": run_gate.get("independent_code_review_status") == "PASS",
        "minimal_run_bundle_ready": run_gate.get("minimal_run_bundle_ready") == "yes",
        "review_artifact_passed": code_review.get("status") == "PASS_PB_R2S47_EXPERIMENT_CODE_REVIEW",
        "reviewed_runner_hash_matches": code_review.get("reviewed_file_sha256") == sha256(Path(__file__).resolve()),
        "reviewed_spec_hash_matches": code_review.get("reviewed_spec_sha256") == current_spec_hash,
        "reviewed_feasibility_hash_matches": (
            code_review.get("reviewed_feasibility_sha256") == current_feasibility_hash
        ),
    }
    if not all(checks.values()):
        failed = sorted(key for key, value in checks.items() if not value)
        raise RuntimeError(f"PB-R2S47 full-run contract failed: {failed}")
    return {
        "status": "PASS_R2S47_FULL_RUN_CONTRACT",
        "checks": checks,
        "data_spec_sha256": current_spec_hash,
        "feasibility_sha256": current_feasibility_hash,
        "runner_sha256": sha256(Path(__file__).resolve()),
        "code_review_sha256": sha256(CODE_REVIEW_PATH),
    }


def write_outputs(args: argparse.Namespace, payload: dict[str, Any], partitions: list[dict[str, Any]]) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    for part in partitions:
        for variant, metric in part["metrics"].items():
            metrics_rows.append({"dataset_id": part["dataset_id"], "variant": variant, **metric})
        for contrast, result in part["contrasts"].items():
            contrast_rows.append({"dataset_id": part["dataset_id"], "contrast": contrast, **result})
        part["scores"].to_csv(args.output_dir / f"scores_{part['dataset_id'].lower()}.csv.gz", index=False, compression="gzip")
    pd.DataFrame(metrics_rows).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(args.output_dir / "contrasts.csv", index=False)
    (args.output_dir / "PB_R2S47B_KUAISAR_REDUCED_AUDIT.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# PB-R2S47B KuaiSAR Reduced Source-Localization Audit",
        "",
        f"**Status**: `{payload['status']}`",
        "",
        "## Metrics",
        "",
        "| Partition | Variant | AP | AUC |",
        "|---|---|---:|---:|",
    ]
    for row in metrics_rows:
        lines.append(f"| {row['dataset_id']} | {row['variant']} | {row['ap']:.6f} | {row['auc']:.6f} |")
    lines.extend(["", "## Paired User-Cluster AP Contrasts", "", "| Partition | Contrast | Delta | 95% CI |", "|---|---|---:|---:|"])
    for row in contrast_rows:
        lines.append(
            f"| {row['dataset_id']} | {row['contrast']} | {row['point_delta']:+.6f} | "
            f"[{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |"
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            payload["claim_boundary"],
        ]
    )
    (args.output_dir / "PB_R2S47B_KUAISAR_REDUCED_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    feasibility = json.loads(FEASIBILITY_PATH.read_text(encoding="utf-8"))
    if feasibility.get("status") != "PASS_R2S47A_READY_FOR_INDEPENDENT_REVIEW":
        raise RuntimeError("PB-R2S47A feasibility gate is not passed")
    run_contract = validate_full_run_contract(args, spec, feasibility)
    started = time.time()
    partitions = [
        evaluate_partition(entry, args, index, spec["reader"])
        for index, entry in enumerate(spec["datasets"])
    ]
    verdict = promotion(partitions, args.smoke, spec)
    serialized_partitions = []
    for part in partitions:
        serialized_partitions.append({key: value for key, value in part.items() if key != "scores"})
    context_key = "state_plus_context_minus_state_plus_matched_context_shuffle"
    context_rows = [part["contrasts"][context_key] for part in partitions]
    if args.smoke:
        source_readout = "Engineering smoke only; no scientific inference or paper-facing claim."
    elif all(row["ci_low"] > 0 for row in context_rows):
        source_readout = "Matched current recommendation context adds a positive residual beyond observable state on both partitions."
    elif all(row["ci_low"] <= 0 <= row["ci_high"] for row in context_rows):
        source_readout = "Current-context alignment is bounded after observable state on both partitions."
    else:
        source_readout = "Current-context alignment is directional but not interval-stable across both partitions."
    payload = {
        "schema": "onsetcheck.pb_r2s47b_kuaisar_reduced_audit.v1",
        "contract": "PB_R2S47B_KUAISAR_REDUCED_SOURCE_LOCALIZATION",
        "date": "2026-07-15",
        "status": verdict["status"],
        "smoke": bool(args.smoke),
        "data_spec": str(SPEC_PATH.relative_to(PROJECT)),
        "bootstrap_iterations": min(args.bootstrap_iters, 30) if args.smoke else args.bootstrap_iters,
        "seeds": {
            "model_base": int(spec["reader"]["random_seed"]),
            "label_permutation_base": int(spec["reader"]["label_permutation_seed"]),
            "context_shuffle_base": int(spec["reader"]["context_shuffle_seed"]),
            "bootstrap_base": int(args.seed),
        },
        "run_contract": run_contract,
        "runtime_seconds": float(time.time() - started),
        "promotion_checks": verdict["checks"],
        "partitions": serialized_partitions,
        "source_readout": source_readout,
        "claim_boundary": (
            "Engineering smoke only; no scientific or paper-facing claim."
            if args.smoke
            else "This audit supports KuaiSAR protocol portability and within-log scalar state/context localization. "
            "The second chronological partition is a dependent sensitivity check, not an independent replication. "
            "The audit does not establish Qilin-equivalent prior-label or semantic mechanisms, a second onset-model result, "
            "causal feed triggering, or raw AP comparability across logs."
        ),
    }
    write_outputs(args, payload, partitions)
    print(json.dumps({"status": payload["status"], "runtime_seconds": payload["runtime_seconds"]}, sort_keys=True))
    if payload["status"].startswith("BLOCK") or payload["status"].startswith("HOLD"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
