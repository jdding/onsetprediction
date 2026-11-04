#!/usr/bin/env python3
"""PB-R2S50 KuaiSAR delivery-policy and context source-localization audit."""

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
SPEC_PATH = PROJECT / "PAPER_B_DATA_SPEC_R2S50_20260722.json"
GATE_PATH = PROJECT / "reports/PB_R2S50_PLAN_TO_RUN_GATE.json"
CODE_REVIEW_PATH = PROJECT / "reports/PB_R2S50_EXPERIMENT_CODE_REVIEW.json"
BUILDER_PATH = PROJECT / "scripts/build_pb_r2s50_kuaisar_group_cardinality.py"
TEST_PATH = PROJECT / "scripts/test_pb_r2s50_delivery_policy_control_audit.py"

STATE = [
    "past_search_log",
    "past_rec_log",
    "past_search_rate",
    "minutes_since_last_search_log",
    "recent_rec_30m_log",
    "recent_search_24h_log",
    "hour_sin",
    "hour_cos",
    "source_profile_max_log",
]
CONTEXT_RAW = ["current_positive", "current_cat", "cat_profile_log"]
CARDINALITY = "synchronized_rec_group_cardinality"
BASE_COLUMNS = ["user_id", "timestamp_ms", "split", "label_enter"]
VARIANTS = [
    "observable_state_H",
    "state_plus_cardinality_Hn",
    "state_plus_shuffled_cardinality_Hn_null",
    "state_cardinality_context_HnC",
    "state_cardinality_matched_context_shuffle_HnC_null",
]
CONTRASTS = {
    "cardinality_minus_state": ("state_plus_cardinality_Hn", "observable_state_H"),
    "cardinality_alignment": (
        "state_plus_cardinality_Hn",
        "state_plus_shuffled_cardinality_Hn_null",
    ),
    "context_alignment_given_cardinality": (
        "state_cardinality_context_HnC",
        "state_cardinality_matched_context_shuffle_HnC_null",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def validate_frozen_result_hash(path: Path, expected_sha256: str) -> str:
    actual = sha256(path)
    if actual != expected_sha256:
        raise RuntimeError(f"frozen R2S47 authority hash mismatch: {actual} != {expected_sha256}")
    return actual


def validate_feature_contract(spec: dict[str, Any]) -> None:
    declared = spec["feature_contract"]
    if declared["observable_state_H"] != STATE:
        raise RuntimeError("observable-state feature list differs from the frozen runner contract")
    if declared["delivery_policy_n"] != [CARDINALITY]:
        raise RuntimeError("cardinality feature differs from the frozen runner contract")
    if declared["current_context_C"] != CONTEXT_RAW:
        raise RuntimeError("current-context feature list differs from the frozen runner contract")
    used = set(STATE + [CARDINALITY] + CONTEXT_RAW + BASE_COLUMNS)
    forbidden = set(declared["forbidden"])
    overlap = sorted(used & forbidden)
    if overlap:
        raise RuntimeError(f"forbidden features entered the runner surface: {overlap}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-iters", type=int)
    return parser.parse_args()


def quantile_edges(values: np.ndarray) -> list[float]:
    return sorted(set(float(x) for x in np.quantile(values, [0.25, 0.5, 0.75])))


def base_cells(
    frame: pd.DataFrame,
    search_edges: list[float],
    rec_edges: list[float],
) -> np.ndarray:
    search_bin = np.digitize(frame["past_search_log"].to_numpy(float), search_edges)
    rec_bin = np.digitize(frame["recent_rec_30m_log"].to_numpy(float), rec_edges)
    angle = np.mod(
        np.arctan2(frame["hour_sin"].to_numpy(float), frame["hour_cos"].to_numpy(float)),
        2 * np.pi,
    )
    hour_bin = np.floor(angle / (np.pi / 2)).astype(np.int64)
    return search_bin.astype(np.int64) * 20 + rec_bin.astype(np.int64) * 4 + hour_bin


def shuffle_cardinality(
    frame: pd.DataFrame,
    search_edges: list[float],
    rec_edges: list[float],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = frame.copy()
    cells = base_cells(frame, search_edges, rec_edges)
    original = frame[CARDINALITY].to_numpy(np.int16, copy=True)
    shuffled = original.copy()
    donor_index = np.arange(len(frame))
    rng = np.random.default_rng(seed)
    for cell in np.unique(cells):
        idx = np.flatnonzero(cells == cell)
        if len(idx) < 2:
            continue
        order = rng.permutation(idx)
        donor = np.roll(order, 1)
        shuffled[order] = original[donor]
        donor_index[order] = donor
    out[CARDINALITY] = shuffled
    per_cell_preserved = all(
        np.array_equal(np.sort(original[cells == cell]), np.sort(shuffled[cells == cell]))
        for cell in np.unique(cells)
    )
    return out, {
        "rows": int(len(frame)),
        "cells": int(len(np.unique(cells))),
        "rows_reassigned": int(np.sum(donor_index != np.arange(len(frame)))),
        "reassigned_fraction": float(np.mean(donor_index != np.arange(len(frame)))),
        "rows_with_actual_value_change": int(np.sum(original != shuffled)),
        "actual_value_change_fraction": float(np.mean(original != shuffled)),
        "donor_cell_mismatch_rows": int(np.sum(cells[donor_index] != cells)),
        "per_cell_marginal_preserved": bool(per_cell_preserved),
    }


def shuffle_context_given_cardinality(
    frame: pd.DataFrame,
    search_edges: list[float],
    rec_edges: list[float],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = frame.copy()
    base = base_cells(frame, search_edges, rec_edges)
    cardinality = frame[CARDINALITY].to_numpy(np.int64)
    if int(cardinality.max()) >= 64:
        raise RuntimeError("cardinality exceeds exact-cell encoding range")
    cells = base * 64 + cardinality
    original = frame[CONTEXT_RAW].to_numpy(copy=True)
    shuffled = original.copy()
    donor_index = np.arange(len(frame))
    rng = np.random.default_rng(seed)
    for cell in np.unique(cells):
        idx = np.flatnonzero(cells == cell)
        if len(idx) < 2:
            continue
        order = rng.permutation(idx)
        donor = np.roll(order, 1)
        shuffled[order] = original[donor]
        donor_index[order] = donor
    out.loc[:, CONTEXT_RAW] = shuffled
    original_hash = pd.util.hash_pandas_object(frame[CONTEXT_RAW], index=False).to_numpy()
    shuffled_hash = pd.util.hash_pandas_object(out[CONTEXT_RAW], index=False).to_numpy()
    per_cell_preserved = all(
        np.array_equal(np.sort(original_hash[cells == cell]), np.sort(shuffled_hash[cells == cell]))
        for cell in np.unique(cells)
    )
    changed = np.any(original != shuffled, axis=1)
    return out, {
        "rows": int(len(frame)),
        "cells": int(len(np.unique(cells))),
        "rows_reassigned": int(np.sum(donor_index != np.arange(len(frame)))),
        "reassigned_fraction": float(np.mean(donor_index != np.arange(len(frame)))),
        "rows_with_actual_context_change": int(np.sum(changed)),
        "actual_context_change_fraction": float(np.mean(changed)),
        "donor_cell_mismatch_rows": int(np.sum(cells[donor_index] != cells)),
        "donor_cardinality_mismatch_rows": int(
            np.sum(cardinality[donor_index] != cardinality)
        ),
        "per_cell_joint_marginal_preserved": bool(per_cell_preserved),
    }


def one_hot_category(frame: pd.DataFrame, categories: list[int]) -> np.ndarray:
    lookup = {value: index for index, value in enumerate(categories)}
    unknown = len(categories)
    index = np.asarray(
        [lookup.get(int(value), unknown) for value in frame["current_cat"]],
        dtype=np.int32,
    )
    output = np.zeros((len(frame), len(categories) + 1), dtype=np.float32)
    output[np.arange(len(frame)), index] = 1.0
    return output


def matrices(frame: pd.DataFrame, categories: list[int]) -> dict[str, np.ndarray]:
    state = frame[STATE].to_numpy(np.float32)
    cardinality = frame[[CARDINALITY]].to_numpy(np.float32)
    category = np.concatenate(
        [frame[["cat_profile_log"]].to_numpy(np.float32), one_hot_category(frame, categories)],
        axis=1,
    )
    response = frame[["current_positive"]].to_numpy(np.float32)
    context = np.concatenate([response, category], axis=1)
    return {
        "observable_state_H": state,
        "state_plus_cardinality_Hn": np.concatenate([state, cardinality], axis=1),
        "state_cardinality_context_HnC": np.concatenate(
            [state, cardinality, context], axis=1
        ),
    }


def model_parameters(config: dict[str, Any], y: np.ndarray, seed: int) -> dict[str, Any]:
    positives = max(float(y.sum()), 1.0)
    scale = max(float(len(y) - y.sum()), 1.0) / positives
    return {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": int(seed),
        "scale_pos_weight": scale,
        "verbosity": 0,
        **config,
    }


def fit_score(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    test_x: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    model = XGBClassifier(**model_parameters(config, train_y, seed))
    model.fit(train_x, train_y)
    return model.predict_proba(validation_x)[:, 1], model.predict_proba(test_x)[:, 1]


def precision_at_fraction(y: np.ndarray, score: np.ndarray, fraction: float = 0.01) -> float:
    k = max(1, int(math.ceil(len(y) * fraction)))
    order = np.argsort(score, kind="mergesort")[::-1]
    return float(np.mean(y[order[:k]]))


def score_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    return {
        "ap": float(average_precision_score(y, score)),
        "auc": float(roc_auc_score(y, score)),
        "p_at_0.01": precision_at_fraction(y, score),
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
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def nested_user_seed_bootstrap(
    y: np.ndarray,
    user_ids: np.ndarray,
    banks: dict[str, np.ndarray],
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    users, inverse = np.unique(user_ids, return_inverse=True)
    seed_count = next(iter(banks.values())).shape[1]
    if seed_count < 1 or len(users) < 2:
        raise RuntimeError("nested bootstrap requires users and seed rows")
    prepared = {
        variant: [weighted_ap_prepared(y, bank[:, index]) for index in range(seed_count)]
        for variant, bank in banks.items()
    }
    unit = np.ones(len(y), dtype=np.float64)
    for variant, bank in banks.items():
        for index in range(seed_count):
            exact = float(average_precision_score(y, bank[:, index]))
            if abs(weighted_ap(prepared[variant][index], unit) - exact) > 1e-10:
                raise RuntimeError(f"weighted AP mismatch: {variant} seed {index}")
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in CONTRASTS}
    for _ in range(iterations):
        counts = rng.multinomial(len(users), np.full(len(users), 1.0 / len(users)))
        row_weights = counts[inverse]
        seed_index = int(rng.integers(0, seed_count))
        aps = {
            variant: weighted_ap(prepared[variant][seed_index], row_weights)
            for variant in VARIANTS
        }
        if not all(np.isfinite(value) for value in aps.values()):
            continue
        for name, (left, right) in CONTRASTS.items():
            draws[name].append(float(aps[left] - aps[right]))

    ensemble = {variant: bank.mean(axis=1) for variant, bank in banks.items()}
    output: dict[str, Any] = {}
    for name, (left, right) in CONTRASTS.items():
        values = np.asarray(draws[name], dtype=np.float64)
        if len(values) < max(50, int(iterations * 0.9)):
            raise RuntimeError(f"too few finite bootstrap draws for {name}")
        per_seed = np.asarray(
            [
                average_precision_score(y, banks[left][:, index])
                - average_precision_score(y, banks[right][:, index])
                for index in range(seed_count)
            ],
            dtype=np.float64,
        )
        output[name] = {
            "left": left,
            "right": right,
            "ensemble_point_delta_ap": float(
                average_precision_score(y, ensemble[left])
                - average_precision_score(y, ensemble[right])
            ),
            "nested_random_seed_mean": float(values.mean()),
            "nested_random_seed_ci95": [
                float(np.quantile(values, 0.025)),
                float(np.quantile(values, 0.975)),
            ],
            "single_seed_delta_mean": float(per_seed.mean()),
            "single_seed_delta_std": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0,
            "single_seed_delta_min": float(per_seed.min()),
            "single_seed_delta_max": float(per_seed.max()),
            "iterations_requested": int(iterations),
            "iterations_finite": int(len(values)),
            "unit": "user cluster plus random paired seed row",
            "users": int(len(users)),
            "seed_rows": int(seed_count),
        }
    return output


def collapse_group_unit(
    frame: pd.DataFrame,
    y: np.ndarray,
    ensemble_scores: dict[str, np.ndarray],
) -> dict[str, Any]:
    work = pd.DataFrame(
        {
            "user_id": frame["user_id"].to_numpy(),
            "timestamp_ms": frame["timestamp_ms"].to_numpy(),
            "label": y,
            CARDINALITY: frame[CARDINALITY].to_numpy(),
            **{f"score__{name}": score for name, score in ensemble_scores.items()},
        }
    )
    key = ["user_id", "timestamp_ms"]
    label_nunique = work.groupby(key, sort=False)["label"].nunique()
    cardinality_nunique = work.groupby(key, sort=False)[CARDINALITY].nunique()
    if int((cardinality_nunique > 1).sum()) != 0:
        raise RuntimeError("cardinality varies inside a synchronized group")
    aggregations: dict[str, str] = {"label": "max", CARDINALITY: "first"}
    aggregations.update({f"score__{name}": "mean" for name in ensemble_scores})
    grouped = work.groupby(key, sort=False, as_index=False).agg(aggregations)
    grouped_y = grouped["label"].to_numpy(np.int8)
    metrics = {
        name: score_metrics(grouped_y, grouped[f"score__{name}"].to_numpy(float))
        for name in ensemble_scores
    }
    contrasts = {
        name: float(metrics[left]["ap"] - metrics[right]["ap"])
        for name, (left, right) in CONTRASTS.items()
    }
    return {
        "aggregation": "max group label and mean group score",
        "row_anchors": int(len(work)),
        "groups": int(len(grouped)),
        "positives": int(grouped_y.sum()),
        "mixed_label_groups": int((label_nunique > 1).sum()),
        "mixed_label_group_fraction": float(np.mean(label_nunique.to_numpy() > 1)),
        "metrics": metrics,
        "contrast_point_delta_ap": contrasts,
    }


def validate_score_export(
    export: dict[str, np.ndarray],
    seed_rows: list[int],
    expected_rows: int,
) -> None:
    base = {"row_index", "user_id", "timestamp_ms", "label_enter", CARDINALITY}
    score_keys = {
        f"score__{variant}__seed_{seed}"
        for variant in VARIANTS
        for seed in seed_rows
    }
    score_keys.update({f"score__{variant}__ensemble" for variant in VARIANTS})
    expected = base | score_keys
    if set(export) != expected:
        raise RuntimeError(
            f"score export keys differ: missing={sorted(expected - set(export))}, "
            f"extra={sorted(set(export) - expected)}"
        )
    if any(len(values) != expected_rows for values in export.values()):
        raise RuntimeError("score export row lengths differ")
    row_index = export["row_index"]
    if not np.array_equal(row_index, np.arange(expected_rows, dtype=np.int64)):
        raise RuntimeError("score export row index is not unique and aligned")
    if not all(np.isfinite(export[key]).all() for key in score_keys):
        raise RuntimeError("score export contains non-finite values")


def smoke_subset(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = []
    for offset, (_split, part) in enumerate(frame.groupby("split", sort=False)):
        take = min(20000, len(part))
        parts.append(part.sample(n=take, random_state=seed + offset))
    return pd.concat(parts, ignore_index=True)


def load_cardinality(spec: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = resolve_project_path(spec["sources"]["derived_cardinality"]["path"])
    provenance_path = path.with_suffix(".provenance.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    checks = {
        "output_hash_matches_provenance": sha256(path) == provenance["output_sha256"],
        "source_hash_matches_spec": (
            provenance["source_sha256"]
            == spec["sources"]["shared_raw_recommendations"]["sha256"]
        ),
        "builder_hash_matches_provenance": sha256(BUILDER_PATH) == provenance["builder_sha256"],
        "spec_hash_matches_provenance": sha256(SPEC_PATH) == provenance["spec_sha256"],
        "expected_groups_match": (
            provenance["summary"]["unique_groups"]
            == spec["sources"]["derived_cardinality"]["expected_unique_groups"]
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"cardinality provenance failed: {checks}")
    frame = pd.read_parquet(path)
    expected_columns = {"user_id", "timestamp_ms", CARDINALITY}
    if set(frame.columns) != expected_columns:
        raise RuntimeError(f"unexpected cardinality columns: {list(frame.columns)}")
    if frame.duplicated(["user_id", "timestamp_ms"]).any() or (frame[CARDINALITY] < 1).any():
        raise RuntimeError("invalid local cardinality table")
    return frame, {
        "path": str(path.relative_to(PROJECT)),
        "sha256": sha256(path),
        "provenance": str(provenance_path.relative_to(PROJECT)),
        "provenance_sha256": sha256(provenance_path),
        "checks": checks,
        "summary": provenance["summary"],
    }


def validate_full_gate(spec: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.mode == "smoke":
        return {"status": "SMOKE_ONLY", "paper_facing": False}
    if args.bootstrap_iters != int(spec["uncertainty"]["bootstrap_iterations"]):
        raise RuntimeError("full run bootstrap count differs from frozen spec")
    gate = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    review = json.loads(CODE_REVIEW_PATH.read_text(encoding="utf-8"))
    frozen_path = resolve_project_path(spec["sources"]["frozen_r2s47_result"]["path"])
    frozen_hash = validate_frozen_result_hash(
        frozen_path, spec["sources"]["frozen_r2s47_result"]["sha256"]
    )
    required = {
        "spec_sha256": sha256(SPEC_PATH),
        "builder_sha256": sha256(BUILDER_PATH),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "tests_sha256": sha256(TEST_PATH),
        "frozen_r2s47_result_sha256": frozen_hash,
    }
    reviewed = gate.get("reviewed_artifacts", {})
    checks = {
        "batch_ready": gate.get("batch_queue_ready") == "yes",
        "no_blocking_mismatches": gate.get("blocking_mismatches") == [],
        "minimal_bundle_ready": gate.get("minimal_run_bundle_ready") == "yes",
        "independent_review_pass": gate.get("independent_code_review_status") == "PASS",
        "review_json_pass": review.get("status") == "PASS_PB_R2S50_CODE_REVIEW",
        "reviewed_hashes_match": all(reviewed.get(key) == value for key, value in required.items()),
    }
    if not all(checks.values()):
        raise RuntimeError(f"full-run gate failed: {checks}")
    return {"status": "PASS_PB_R2S50_FULL_RUN_GATE", "checks": checks, **required}


def load_partition_frame(
    entry: dict[str, Any],
    cardinality: pd.DataFrame,
    smoke: bool,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = resolve_project_path(entry["path"])
    if sha256(path) != entry["sha256"]:
        raise RuntimeError(f"dataset hash mismatch: {entry['id']}")
    frame = pd.read_parquet(path, columns=BASE_COLUMNS + STATE + CONTEXT_RAW)
    if smoke:
        frame = smoke_subset(frame, seed)
    before = len(frame)
    frame = frame.merge(cardinality, on=["user_id", "timestamp_ms"], how="left", validate="many_to_one")
    missing = int(frame[CARDINALITY].isna().sum())
    if len(frame) != before or missing:
        raise RuntimeError(f"cardinality join failed: rows={len(frame)}/{before}, missing={missing}")
    frame[CARDINALITY] = frame[CARDINALITY].astype(np.int16)
    if not smoke:
        rows = frame.groupby("split").size().to_dict()
        positives = frame.groupby("split")["label_enter"].sum().astype(int).to_dict()
        if rows != entry["expected_split_rows"]:
            raise RuntimeError(f"split row mismatch for {entry['id']}: {rows}")
        if positives.get("test") != int(entry["expected_test_positives"]):
            raise RuntimeError(f"test positive mismatch for {entry['id']}: {positives}")
    return frame, {
        "rows": int(len(frame)),
        "missing": missing,
        "coverage": float(1.0 - missing / max(len(frame), 1)),
        "minimum": int(frame[CARDINALITY].min()),
        "maximum": int(frame[CARDINALITY].max()),
        "multi_item_anchor_fraction": float(np.mean(frame[CARDINALITY].to_numpy() > 1)),
    }


def evaluate_partition(
    entry: dict[str, Any],
    frozen_partition: dict[str, Any],
    cardinality: pd.DataFrame,
    spec: dict[str, Any],
    args: argparse.Namespace,
    partition_index: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    seed_rows = [int(value) for value in spec["reader"]["paired_seed_rows"]]
    if args.mode == "smoke":
        seed_rows = seed_rows[:1]
    frame, join_audit = load_partition_frame(entry, cardinality, args.mode == "smoke", seed_rows[0])
    parts = {
        split: frame[frame["split"].eq(split)].reset_index(drop=True)
        for split in ("train", "validation", "test")
    }
    categories = sorted(int(value) for value in parts["train"]["current_cat"].unique())
    search_edges = quantile_edges(parts["train"]["past_search_log"].to_numpy(float))
    rec_edges = quantile_edges(parts["train"]["recent_rec_30m_log"].to_numpy(float))
    actual = {split: matrices(part, categories) for split, part in parts.items()}
    y = {split: parts[split]["label_enter"].to_numpy(np.int8) for split in parts}
    config = dict(frozen_partition["selected_config"])
    if args.mode == "smoke":
        config["n_estimators"] = min(int(config["n_estimators"]), 24)

    bank_lists: dict[str, list[np.ndarray]] = {variant: [] for variant in VARIANTS}
    seed_metric_rows: list[dict[str, Any]] = []
    shuffle_audits: list[dict[str, Any]] = []
    for base_seed in seed_rows:
        model_seed = base_seed + partition_index
        for variant in ("observable_state_H", "state_plus_cardinality_Hn", "state_cardinality_context_HnC"):
            _validation, test_score = fit_score(
                actual["train"][variant],
                y["train"],
                actual["validation"][variant],
                actual["test"][variant],
                config,
                model_seed,
            )
            bank_lists[variant].append(test_score.astype(np.float32))

        cardinality_null_frames: dict[str, pd.DataFrame] = {}
        context_null_frames: dict[str, pd.DataFrame] = {}
        per_seed_audit: dict[str, Any] = {
            "base_seed": base_seed,
            "model_seed": model_seed,
            "cardinality_null": {},
            "context_null": {},
        }
        for split_offset, split in enumerate(("train", "validation", "test")):
            card_frame, card_audit = shuffle_cardinality(
                parts[split],
                search_edges,
                rec_edges,
                base_seed + 602 + partition_index * 10 + split_offset,
            )
            context_frame, context_audit = shuffle_context_given_cardinality(
                parts[split],
                search_edges,
                rec_edges,
                base_seed + 302 + partition_index * 10 + split_offset,
            )
            cardinality_null_frames[split] = card_frame
            context_null_frames[split] = context_frame
            per_seed_audit["cardinality_null"][split] = card_audit
            per_seed_audit["context_null"][split] = context_audit
        shuffle_audits.append(per_seed_audit)

        cardinality_null = {
            split: matrices(part, categories)["state_plus_cardinality_Hn"]
            for split, part in cardinality_null_frames.items()
        }
        context_null = {
            split: matrices(part, categories)["state_cardinality_context_HnC"]
            for split, part in context_null_frames.items()
        }
        _validation, test_score = fit_score(
            cardinality_null["train"],
            y["train"],
            cardinality_null["validation"],
            cardinality_null["test"],
            config,
            model_seed,
        )
        bank_lists["state_plus_shuffled_cardinality_Hn_null"].append(
            test_score.astype(np.float32)
        )
        _validation, test_score = fit_score(
            context_null["train"],
            y["train"],
            context_null["validation"],
            context_null["test"],
            config,
            model_seed,
        )
        bank_lists["state_cardinality_matched_context_shuffle_HnC_null"].append(
            test_score.astype(np.float32)
        )

    banks = {variant: np.column_stack(bank_lists[variant]) for variant in VARIANTS}
    for seed_index, base_seed in enumerate(seed_rows):
        for variant in VARIANTS:
            seed_metric_rows.append(
                {
                    "dataset_id": entry["id"],
                    "base_seed": int(base_seed),
                    "model_seed": int(base_seed + partition_index),
                    "variant": variant,
                    **score_metrics(y["test"], banks[variant][:, seed_index]),
                }
            )
    ensemble_scores = {variant: bank.mean(axis=1) for variant, bank in banks.items()}
    ensemble_metrics = {
        variant: score_metrics(y["test"], score) for variant, score in ensemble_scores.items()
    }
    iterations = 50 if args.mode == "smoke" else int(args.bootstrap_iters)
    uncertainty = nested_user_seed_bootstrap(
        y["test"],
        parts["test"]["user_id"].to_numpy(),
        banks,
        iterations,
        20265000 + partition_index,
    )
    group = collapse_group_unit(parts["test"], y["test"], ensemble_scores)

    first_seed_state_ap = next(
        row["ap"]
        for row in seed_metric_rows
        if row["base_seed"] == seed_rows[0] and row["variant"] == "observable_state_H"
    )
    reproduction_delta = float(
        first_seed_state_ap - frozen_partition["metrics"]["observable_state_only"]["ap"]
    )
    if args.mode == "full" and abs(reproduction_delta) > 1e-10:
        raise RuntimeError(f"PB-R2S47 observable-state reproduction failed: {reproduction_delta}")

    card_min_change = float(
        spec["controls"]["cardinality_alignment_null"]["minimum_actual_value_change_fraction"]
    )
    context_min_change = float(
        spec["controls"]["context_alignment_null"]["minimum_actual_context_change_fraction"]
    )
    integrity_checks = {
        "join_coverage_exact": join_audit["coverage"] == 1.0,
        "finite_metrics": all(
            np.isfinite(value)
            for metrics in ensemble_metrics.values()
            for value in metrics.values()
        ),
        "score_bank_complete": all(
            banks[variant].shape == (len(parts["test"]), len(seed_rows))
            for variant in VARIANTS
        ),
        "cardinality_null_valid": all(
            audit["donor_cell_mismatch_rows"] == 0
            and audit["per_cell_marginal_preserved"]
            and audit["actual_value_change_fraction"] >= card_min_change
            for row in shuffle_audits
            for audit in row["cardinality_null"].values()
        ),
        "context_null_valid": all(
            audit["donor_cell_mismatch_rows"] == 0
            and audit["donor_cardinality_mismatch_rows"] == 0
            and audit["per_cell_joint_marginal_preserved"]
            and audit["actual_context_change_fraction"] >= context_min_change
            for row in shuffle_audits
            for audit in row["context_null"].values()
        ),
        "observable_state_reproduced": args.mode == "smoke" or abs(reproduction_delta) <= 1e-10,
    }
    result = {
        "dataset_id": entry["id"],
        "population_role": entry["role"],
        "path": entry["path"],
        "sha256": entry["sha256"],
        "rows": {split: int(len(part)) for split, part in parts.items()},
        "positives": {split: int(y[split].sum()) for split in y},
        "test_users": int(parts["test"]["user_id"].nunique()),
        "test_prevalence": float(y["test"].mean()),
        "join_audit": join_audit,
        "selected_config_reused": config,
        "paired_seed_rows": seed_rows,
        "shuffle_audits": shuffle_audits,
        "ensemble_metrics": ensemble_metrics,
        "uncertainty": uncertainty,
        "group_unit_robustness": group,
        "frozen_observable_state_reproduction_delta_ap": reproduction_delta,
        "integrity_checks": integrity_checks,
    }
    export = {
        "row_index": np.arange(len(parts["test"]), dtype=np.int64),
        "user_id": parts["test"]["user_id"].to_numpy(),
        "timestamp_ms": parts["test"]["timestamp_ms"].to_numpy(),
        "label_enter": y["test"],
        CARDINALITY: parts["test"][CARDINALITY].to_numpy(),
    }
    for variant, bank in banks.items():
        for seed_index, base_seed in enumerate(seed_rows):
            export[f"score__{variant}__seed_{base_seed}"] = bank[:, seed_index]
        export[f"score__{variant}__ensemble"] = ensemble_scores[variant]
    validate_score_export(export, seed_rows, len(parts["test"]))
    return result, export, seed_metric_rows


def decide(partitions: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    integrity_pass = all(
        all(partition["integrity_checks"].values()) for partition in partitions
    )
    if mode == "smoke":
        return {
            "status": "PASS_PB_R2S50_SMOKE" if integrity_pass else "BLOCK_PB_R2S50_SMOKE",
            "integrity_pass": bool(integrity_pass),
            "paper_action": "none; engineering smoke only",
        }
    primary, dependent = partitions
    primary_group = primary["group_unit_robustness"]["contrast_point_delta_ap"]
    dependent_group = dependent["group_unit_robustness"]["contrast_point_delta_ap"]

    def low(partition: dict[str, Any], name: str) -> float:
        return float(partition["uncertainty"][name]["nested_random_seed_ci95"][0])

    def point(partition: dict[str, Any], name: str) -> float:
        return float(partition["uncertainty"][name]["ensemble_point_delta_ap"])

    cardinality_established = (
        low(primary, "cardinality_minus_state") > 0
        and low(primary, "cardinality_alignment") > 0
        and point(dependent, "cardinality_minus_state") > 0
        and point(dependent, "cardinality_alignment") > 0
        and primary_group["cardinality_minus_state"] > 0
        and primary_group["cardinality_alignment"] > 0
        and dependent_group["cardinality_minus_state"] > 0
        and dependent_group["cardinality_alignment"] > 0
    )
    primary_context_point = point(primary, "context_alignment_given_cardinality")
    dependent_context_point = point(dependent, "context_alignment_given_cardinality")
    context_survives = (
        low(primary, "context_alignment_given_cardinality") > 0
        and dependent_context_point > 0
        and primary_group["context_alignment_given_cardinality"] > 0
    )
    context_bounded = (
        primary_context_point > 0
        and dependent_context_point > 0
        and low(primary, "context_alignment_given_cardinality") <= 0
    )
    if not integrity_pass or not cardinality_established:
        status = "HOLD_PB_R2S50_DELIVERY_POLICY_CONTROL"
        action = "do not update the paper; reopen the cardinality or integrity contract"
        context_class = "UNRESOLVED"
    elif context_survives:
        status = "PROMOTE_DELIVERY_POLICY_AND_CONTEXT_RESIDUAL"
        action = "integrate the policy step and the smaller exact-cardinality context residual"
        context_class = "SURVIVES"
    elif context_bounded:
        status = "PROMOTE_DELIVERY_POLICY_CONTEXT_BOUNDED"
        action = "integrate the policy step and report the context residual as directional but bounded"
        context_class = "BOUNDED"
    else:
        status = "PROMOTE_DELIVERY_POLICY_CONTEXT_ABSORBED"
        action = "integrate the policy step and retire the prior positive context attribution"
        context_class = "ABSORBED"
    return {
        "status": status,
        "integrity_pass": bool(integrity_pass),
        "cardinality_established": bool(cardinality_established),
        "context_residual_class": context_class,
        "context_residual_survives": bool(context_survives),
        "paper_action": action,
    }


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# PB-R2S50 Delivery-Policy Control Audit",
        "",
        f"**Status**: `{payload['decision']['status']}`  ",
        f"**Evidence class**: {payload['evidence_class']}",
        "",
    ]
    for partition in payload["partitions"]:
        lines.extend(
            [
                f"## {partition['dataset_id']}",
                "",
                "| Variant | Ensemble AP | AUC | P@1% |",
                "|---|---:|---:|---:|",
            ]
        )
        for variant in VARIANTS:
            metric = partition["ensemble_metrics"][variant]
            lines.append(
                f"| {variant} | {metric['ap']:.6f} | {metric['auc']:.6f} | {metric['p_at_0.01']:.6f} |"
            )
        lines.extend(["", "| Contrast | Ensemble delta AP | Nested seed/user 95% CI |", "|---|---:|---:|"])
        for name in CONTRASTS:
            row = partition["uncertainty"][name]
            ci = row["nested_random_seed_ci95"]
            lines.append(
                f"| {name} | {row['ensemble_point_delta_ap']:+.6f} | [{ci[0]:+.6f}, {ci[1]:+.6f}] |"
            )
        group = partition["group_unit_robustness"]
        lines.extend(
            [
                "",
                f"Group-unit robustness uses {group['groups']:,} synchronized groups; "
                f"{group['mixed_label_groups']:,} groups contain mixed row labels.",
                "",
            ]
        )
    lines.extend(
        [
            "## Decision",
            "",
            f"- Cardinality established: `{payload['decision'].get('cardinality_established', False)}`.",
            f"- Context residual: `{payload['decision'].get('context_residual_class', 'SMOKE_ONLY')}`.",
            f"- Paper action: {payload['decision']['paper_action']}.",
            "",
            "## Claim Boundary",
            "",
            payload["claim_boundary"],
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_outputs(
    output_dir: Path,
    payload: dict[str, Any],
    exports: list[tuple[str, dict[str, np.ndarray]]],
    seed_rows: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for dataset_id, export in exports:
        np.savez_compressed(output_dir / f"scores_{dataset_id.lower()}.npz", **export)
    json_path = output_dir / "PB_R2S50_DELIVERY_POLICY_CONTROL_AUDIT.json"
    md_path = output_dir / "PB_R2S50_DELIVERY_POLICY_CONTROL_AUDIT.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(payload, md_path)
    with (output_dir / "PB_R2S50_SEED_METRICS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(seed_rows[0]))
        writer.writeheader()
        writer.writerows(seed_rows)
    contrast_rows = []
    for partition in payload["partitions"]:
        for name, row in partition["uncertainty"].items():
            contrast_rows.append(
                {
                    "dataset_id": partition["dataset_id"],
                    "contrast": name,
                    "ensemble_delta_ap": row["ensemble_point_delta_ap"],
                    "nested_ci_low": row["nested_random_seed_ci95"][0],
                    "nested_ci_high": row["nested_random_seed_ci95"][1],
                    "single_seed_delta_mean": row["single_seed_delta_mean"],
                    "single_seed_delta_std": row["single_seed_delta_std"],
                    "group_unit_delta_ap": partition["group_unit_robustness"][
                        "contrast_point_delta_ap"
                    ][name],
                }
            )
    with (output_dir / "PB_R2S50_CONTRASTS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(contrast_rows[0]))
        writer.writeheader()
        writer.writerows(contrast_rows)


def main() -> None:
    args = parse_args()
    started = time.time()
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    validate_feature_contract(spec)
    args.bootstrap_iters = (
        int(spec["uncertainty"]["bootstrap_iterations"])
        if args.bootstrap_iters is None
        else int(args.bootstrap_iters)
    )
    output_dir = args.output_dir or PROJECT / "reports" / (
        "pb_r2s50_smoke" if args.mode == "smoke" else "pb_r2s50"
    )
    output_dir = output_dir.resolve()
    output_dir.relative_to(PROJECT.resolve())
    gate = validate_full_gate(spec, args)
    cardinality, cardinality_audit = load_cardinality(spec)
    frozen_path = resolve_project_path(spec["sources"]["frozen_r2s47_result"]["path"])
    frozen_hash = validate_frozen_result_hash(
        frozen_path, spec["sources"]["frozen_r2s47_result"]["sha256"]
    )
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen_by_id = {row["dataset_id"]: row for row in frozen["partitions"]}
    partitions = []
    exports = []
    seed_metric_rows: list[dict[str, Any]] = []
    for index, entry in enumerate(spec["datasets"]):
        result, export, rows = evaluate_partition(
            entry,
            frozen_by_id[entry["id"]],
            cardinality,
            spec,
            args,
            index,
        )
        partitions.append(result)
        exports.append((entry["id"], export))
        seed_metric_rows.extend(rows)
    decision = decide(partitions, args.mode)
    payload = {
        "schema": "onsetcheck.pb_r2s50_delivery_policy_control_audit.v1",
        "contract": spec["contract"],
        "date": "2026-07-22",
        "mode": args.mode,
        "evidence_class": (
            "engineering smoke only"
            if args.mode == "smoke"
            else spec["evidence_class"]
        ),
        "data_spec": str(SPEC_PATH.relative_to(PROJECT)),
        "data_spec_sha256": sha256(SPEC_PATH),
        "frozen_r2s47_result": {
            "path": spec["sources"]["frozen_r2s47_result"]["path"],
            "sha256": frozen_hash,
        },
        "run_gate": gate,
        "cardinality_input": cardinality_audit,
        "bootstrap_iterations": 50 if args.mode == "smoke" else args.bootstrap_iters,
        "partitions": partitions,
        "decision": decision,
        "claim_boundary": (
            "Engineering smoke only; no scientific or paper-facing inference."
            if args.mode == "smoke"
            else "This post-hoc sensitivity can localize KuaiSAR onset signal to observable state, "
            "synchronized recommendation-group cardinality, and a stricter current-context residual. "
            "It does not identify a causal effect of cardinality or recommendation content, establish "
            "native slate size, provide an independent second-platform replication, or alter the Qilin/NHP result."
        ),
        "runtime_seconds": float(time.time() - started),
    }
    write_outputs(output_dir, payload, exports, seed_metric_rows)
    print(
        json.dumps(
            {
                "status": decision["status"],
                "output": str(output_dir),
                "runtime_seconds": payload["runtime_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    if decision["status"].startswith("BLOCK"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
