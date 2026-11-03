#!/usr/bin/env python3
"""PB-R2S23: clean same-contract state/time baseline.

This CPU experiment trains transparent tabular baselines on the exact
Qilin history-rich split used by the hardened NHP-OAM audit. It is deliberately
separate from PB-R2S15A because PB-R2S15A audits official prior-label channels.
PB-R2S23 uses only observable pre-anchor count, timing, and state features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ANCHORS = PROJECT / "provenance/qilin_feed2search/work/qp1_feed_to_search_table.parquet"
CONTRACT_ID = "PB_R2S23_CLEAN_STATE_TIME_BASELINE"
DATA_SPEC_ID = "PB_WSDM2027_DATA_SPEC_20260618"
POPULATION_ID = "QILIN_NHP_HISTORY_RICH_TEST"

DEFAULT_BRIDGE_DIR = PROJECT / "data/processed/pb_r2s15_nhp_oam_hardening/actual_repro"
DEFAULT_DATA_SPEC = PROJECT / "PAPER_B_DATA_SPEC_20260618.json"
DEFAULT_SOURCE_REPORT = PROJECT / "reports/PB_R2S15C_GPU_BATCH_RESULT_20260618.json"
DEFAULT_R17B_REPORT = PROJECT / "reports/PB_R2S17B_SAME_SUBSET_BEHAVIOR_BASELINES.json"
DEFAULT_JSON = PROJECT / "reports/PB_R2S23_CLEAN_STATE_TIME_BASELINE.json"
DEFAULT_MD = PROJECT / "reports/PB_R2S23_CLEAN_STATE_TIME_BASELINE.md"
DEFAULT_CSV = PROJECT / "paper_ready/paper_b_clean_state_time_baseline.csv"
DEFAULT_SCORE_CSV = PROJECT / "data/processed/pb_r2s23_clean_state_time_baseline/test_scores.csv"

ANCHOR_STATE = [
    "history_search_rate",
    "history_events_log",
    "session_pos",
    "session_prior_search_rate",
    "gap_since_prev_event",
]
CURRENT_ENGAGEMENT = [
    "impressions",
    "clicks",
    "ctr",
    "mean_page_time",
    "first_clicked_position",
]
BRIDGE_COUNT_RAW = [
    "rec_count",
    "src_count",
    "query_count",
]
BRIDGE_COUNT_DERIVED = [
    "search_count",
    "total_count",
    "rec_count_log",
    "src_count_log",
    "query_count_log",
    "search_count_log",
    "total_count_log",
    "rec_share",
    "src_share",
    "query_share",
    "search_share",
    "has_src_history",
    "has_query_history",
    "has_both_search_types",
]
COUNT_FEATURES = BRIDGE_COUNT_RAW + BRIDGE_COUNT_DERIVED

ANCHOR_STATE_DERIVED = [
    "session_pos_log",
    "gap_since_prev_event_log",
    "impressions_log",
    "clicks_log",
    "mean_page_time_log",
]

TIMING_PREFIXES = ["rec", "src", "query", "search", "all"]
TIMING_FEATURES = [
    f"{prefix}_{name}"
    for prefix in TIMING_PREFIXES
    for name in [
        "last_gap_s_log",
        "age_h_log",
        "span_h_log",
        "density_per_h_log",
        "mean_inter_gap_s_log",
        "median_inter_gap_s_log",
    ]
] + [
    "last_channel_rec",
    "last_channel_src",
    "last_channel_query",
    "request_hour_sin",
    "request_hour_cos",
    "request_dow_sin",
    "request_dow_cos",
]

FEATURE_SETS = {
    "count_only": COUNT_FEATURES,
    "timing_only": TIMING_FEATURES,
    "anchor_state_only": ANCHOR_STATE + CURRENT_ENGAGEMENT + ANCHOR_STATE_DERIVED,
    "count_timing": COUNT_FEATURES + TIMING_FEATURES,
    "state_count_timing": ANCHOR_STATE
    + CURRENT_ENGAGEMENT
    + ANCHOR_STATE_DERIVED
    + COUNT_FEATURES
    + TIMING_FEATURES,
}

FORBIDDEN_FEATURE_TOKENS = [
    "label",
    "target",
    "future",
    "time_to_next_search",
    "session_label",
    "prior_label",
    "all_data_label",
    "outcome",
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data_spec(path: Path, expected_spec_id: str) -> dict[str, Any]:
    spec = json.loads(path.read_text())
    if spec.get("spec_id") != expected_spec_id:
        raise RuntimeError(f"{CONTRACT_ID}_BLOCK: unexpected data spec id {spec.get('spec_id')}")
    return spec


def read_anchor_frame(anchors_path: Path) -> pd.DataFrame:
    columns = [
        "user_idx",
        "event_id",
        "begin_time",
        "label_next_search",
        *ANCHOR_STATE,
        *CURRENT_ENGAGEMENT,
    ]
    anchors = pd.read_parquet(anchors_path, columns=columns).rename(
        columns={
            "user_idx": "user_id",
            "begin_time": "anchor_time_s",
            "label_next_search": "label_anchor",
        }
    )
    anchors["request_time_ms"] = (anchors["anchor_time_s"].astype(float) * 1000).astype("int64")
    anchors["label_anchor"] = anchors["label_anchor"].astype(int)
    keep_cols = [
        "user_id",
        "event_id",
        "request_time_ms",
        "label_anchor",
        *ANCHOR_STATE,
        *CURRENT_ENGAGEMENT,
    ]
    return anchors[keep_cols].copy()


def load_split_frame(bridge_dir: Path, anchors_path: Path) -> pd.DataFrame:
    anchors = read_anchor_frame(anchors_path)
    frames: list[pd.DataFrame] = []
    for split in ("train", "valid", "test"):
        path = bridge_dir / f"{split}.csv"
        if not path.exists():
            raise RuntimeError(f"{CONTRACT_ID}_BLOCK: missing bridge split {path}")
        frame = pd.read_csv(path)
        frame["split"] = split
        merged = frame.merge(anchors, on=["user_id", "request_time_ms"], how="left")
        if merged["label_anchor"].isna().any():
            raise RuntimeError(f"{CONTRACT_ID}_BLOCK: anchor merge failed for split={split}")
        mismatch = int((merged["label"].astype(int) != merged["label_anchor"].astype(int)).sum())
        if mismatch:
            raise RuntimeError(f"{CONTRACT_ID}_BLOCK: label mismatch split={split} count={mismatch}")
        frames.append(merged)
    out = pd.concat(frames, ignore_index=True)
    for col in ANCHOR_STATE + CURRENT_ENGAGEMENT + ["rec_pos", "src_pos", "query_pos"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def load_sequence_times(path: Path) -> dict[int, list[int]]:
    if not path.exists():
        raise RuntimeError(f"{CONTRACT_ID}_BLOCK: missing sequence pickle {path}")
    with path.open("rb") as fh:
        raw = pickle.load(fh)
    return {int(user): [int(t) for t in times] for user, (_items, times) in raw.items()}


def history_counts(row: pd.Series) -> tuple[int, int, int]:
    rec_count = max(int(row["rec_pos"]) - 1, 0)
    src_count = max(int(row["src_pos"]), 0)
    query_count = max(int(row["query_pos"]), 0)
    return rec_count, src_count, query_count


def strict_slice(times: list[int], count: int, anchor_ms: int, channel: str, row_id: int) -> list[int]:
    used = list(times[:count])
    future = [t for t in used if t >= anchor_ms]
    if future:
        raise RuntimeError(
            f"{CONTRACT_ID}_BLOCK: non-pre-anchor {channel} time row={row_id} "
            f"anchor={anchor_ms} max_used={max(future)}"
        )
    return used


def log1p_safe(value: float | int | None) -> float:
    if value is None:
        return np.nan
    value = float(value)
    if not math.isfinite(value):
        return np.nan
    return float(np.log1p(max(value, 0.0)))


def ratio(num: float, den: float) -> float:
    den = float(den)
    return float(num) / den if den > 0 else 0.0


def timing_summary(prefix: str, times: list[int], anchor_ms: int) -> dict[str, float]:
    if not times:
        return {
            f"{prefix}_last_gap_s_log": np.nan,
            f"{prefix}_age_h_log": np.nan,
            f"{prefix}_span_h_log": 0.0,
            f"{prefix}_density_per_h_log": 0.0,
            f"{prefix}_mean_inter_gap_s_log": np.nan,
            f"{prefix}_median_inter_gap_s_log": np.nan,
        }
    arr = np.asarray(sorted(times), dtype=np.int64)
    last_gap_s = max((anchor_ms - int(arr[-1])) / 1000.0, 0.0)
    age_h = max((anchor_ms - int(arr[0])) / 1000.0 / 3600.0, 0.0)
    span_h = max((int(arr[-1]) - int(arr[0])) / 1000.0 / 3600.0, 0.0)
    density_h = len(arr) / max(age_h, 1.0 / 3600.0)
    if len(arr) > 1:
        gaps_s = np.diff(arr).astype(float) / 1000.0
        mean_gap_s = float(np.mean(gaps_s))
        median_gap_s = float(np.median(gaps_s))
    else:
        mean_gap_s = np.nan
        median_gap_s = np.nan
    return {
        f"{prefix}_last_gap_s_log": log1p_safe(last_gap_s),
        f"{prefix}_age_h_log": log1p_safe(age_h),
        f"{prefix}_span_h_log": log1p_safe(span_h),
        f"{prefix}_density_per_h_log": log1p_safe(density_h),
        f"{prefix}_mean_inter_gap_s_log": log1p_safe(mean_gap_s),
        f"{prefix}_median_inter_gap_s_log": log1p_safe(median_gap_s),
    }


def add_observable_features(frame: pd.DataFrame, bridge_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    rec_times = load_sequence_times(bridge_dir / "rec_sequence.pickle")
    src_times = load_sequence_times(bridge_dir / "src_sequence.pickle")
    query_times = load_sequence_times(bridge_dir / "query_sequence.pickle")
    records: list[dict[str, Any]] = []
    strict_min_margin_ms: int | None = None
    used_event_count = 0

    for row_id, row in enumerate(frame.itertuples(index=False)):
        row_series = pd.Series(row._asdict())
        user = int(row.user_id)
        anchor_ms = int(row.request_time_ms)
        rec_count, src_count, query_count = history_counts(row_series)
        rec_used = strict_slice(rec_times.get(user, []), rec_count, anchor_ms, "rec", row_id)
        src_used = strict_slice(src_times.get(user, []), src_count, anchor_ms, "src", row_id)
        query_used = strict_slice(query_times.get(user, []), query_count, anchor_ms, "query", row_id)

        margins = [anchor_ms - t for t in rec_used + src_used + query_used]
        if margins:
            used_event_count += len(margins)
            local_min = int(min(margins))
            strict_min_margin_ms = local_min if strict_min_margin_ms is None else min(strict_min_margin_ms, local_min)

        search_used = sorted(src_used + query_used)
        all_used = sorted(rec_used + src_used + query_used)
        search_count = src_count + query_count
        total_count = rec_count + src_count + query_count

        out: dict[str, Any] = {
            "rec_count": rec_count,
            "src_count": src_count,
            "query_count": query_count,
            "search_count": search_count,
            "total_count": total_count,
            "rec_count_log": log1p_safe(rec_count),
            "src_count_log": log1p_safe(src_count),
            "query_count_log": log1p_safe(query_count),
            "search_count_log": log1p_safe(search_count),
            "total_count_log": log1p_safe(total_count),
            "rec_share": ratio(rec_count, total_count),
            "src_share": ratio(src_count, total_count),
            "query_share": ratio(query_count, total_count),
            "search_share": ratio(search_count, total_count),
            "has_src_history": float(src_count > 0),
            "has_query_history": float(query_count > 0),
            "has_both_search_types": float(src_count > 0 and query_count > 0),
            "session_pos_log": log1p_safe(getattr(row, "session_pos")),
            "gap_since_prev_event_log": log1p_safe(getattr(row, "gap_since_prev_event")),
            "impressions_log": log1p_safe(getattr(row, "impressions")),
            "clicks_log": log1p_safe(getattr(row, "clicks")),
            "mean_page_time_log": log1p_safe(getattr(row, "mean_page_time")),
        }
        for prefix, times in (
            ("rec", rec_used),
            ("src", src_used),
            ("query", query_used),
            ("search", search_used),
            ("all", all_used),
        ):
            out.update(timing_summary(prefix, times, anchor_ms))

        last_times = {
            "rec": max(rec_used) if rec_used else None,
            "src": max(src_used) if src_used else None,
            "query": max(query_used) if query_used else None,
        }
        observed_last = [t for t in last_times.values() if t is not None]
        max_last = max(observed_last) if observed_last else None
        out["last_channel_rec"] = float(max_last is not None and last_times["rec"] == max_last)
        out["last_channel_src"] = float(max_last is not None and last_times["src"] == max_last)
        out["last_channel_query"] = float(max_last is not None and last_times["query"] == max_last)
        records.append(out)

    features = pd.DataFrame(records, index=frame.index)
    dt = pd.to_datetime(frame["request_time_ms"], unit="ms", utc=True)
    hour = dt.dt.hour + dt.dt.minute / 60.0
    dow = dt.dt.dayofweek.astype(float)
    features["request_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    features["request_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    features["request_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    features["request_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    out = pd.concat([frame.reset_index(drop=True), features.reset_index(drop=True)], axis=1)
    audit = {
        "strict_pre_anchor_pass": True,
        "used_event_count": int(used_event_count),
        "min_anchor_minus_used_event_ms": strict_min_margin_ms,
        "sequence_sources": {
            "rec": str(bridge_dir / "rec_sequence.pickle"),
            "src": str(bridge_dir / "src_sequence.pickle"),
            "query": str(bridge_dir / "query_sequence.pickle"),
        },
    }
    return out, audit


def fill_by_train(train: pd.DataFrame, frame: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    medians = {}
    for col in cols:
        series = pd.to_numeric(train[col], errors="coerce")
        medians[col] = float(series.median()) if series.notna().any() else 0.0
    return train.fillna(medians), frame.fillna(medians)


def lift_at_fraction(labels: np.ndarray, scores: np.ndarray, fraction: float) -> float | None:
    if len(labels) == 0 or labels.sum() == 0:
        return None
    k = max(1, int(math.ceil(len(labels) * fraction)))
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    threshold = float(sorted_scores[k - 1])
    above = sorted_scores > threshold
    tied = sorted_scores == threshold
    above_pos = float(sorted_labels[above].sum())
    above_n = int(above.sum())
    tied_n = int(tied.sum())
    tied_pos_rate = float(sorted_labels[tied].mean()) if tied_n else 0.0
    needed_from_ties = max(0, k - above_n)
    expected_pos = above_pos + tied_pos_rate * needed_from_ties
    top_rate = expected_pos / float(k)
    base = float(labels.mean())
    return top_rate / base if base > 0 else None


def metric_block(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    return {
        "n": int(len(labels)),
        "positive": int(labels.sum()),
        "prevalence": float(labels.mean()) if len(labels) else None,
        "ap": float(average_precision_score(labels, scores)) if labels.sum() else None,
        "auc": float(roc_auc_score(labels, scores)) if labels.sum() and labels.sum() < len(labels) else None,
        "lift_at_1pct": lift_at_fraction(labels, scores, 0.01),
        "lift_at_3pct": lift_at_fraction(labels, scores, 0.03),
        "lift_at_5pct": lift_at_fraction(labels, scores, 0.05),
        "score_std": float(np.std(scores)),
    }


def cluster_bootstrap_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    users: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if n_boot <= 0:
        return {"n_boot": 0, "ap_ci95": None, "auc_ci95": None}
    unique_users = np.unique(users)
    rng = np.random.default_rng(seed)
    ap_vals: list[float] = []
    auc_vals: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_users, size=len(unique_users), replace=True)
        idx = np.concatenate([np.flatnonzero(users == user) for user in sampled])
        y = labels[idx]
        s = scores[idx]
        if y.sum() > 0:
            ap_vals.append(float(average_precision_score(y, s)))
        if y.sum() > 0 and y.sum() < len(y):
            auc_vals.append(float(roc_auc_score(y, s)))
    return {
        "n_boot": int(n_boot),
        "ap_ci95": [float(x) for x in np.quantile(ap_vals, [0.025, 0.975])] if ap_vals else None,
        "auc_ci95": [float(x) for x in np.quantile(auc_vals, [0.025, 0.975])] if auc_vals else None,
    }


def fit_scores(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cols: list[str],
    model_kind: str,
    seed: int,
) -> np.ndarray:
    train_filled, test_filled = fill_by_train(train, test, cols)
    x_train = train_filled[cols].to_numpy(dtype=np.float64)
    y_train = train_filled["label"].to_numpy(dtype=int)
    x_test = test_filled[cols].to_numpy(dtype=np.float64)
    if model_kind == "logistic":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        )
    elif model_kind == "hgbdt":
        model = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.04,
            max_leaf_nodes=15,
            l2_regularization=0.08,
            random_state=seed,
        )
    else:
        raise RuntimeError(f"{CONTRACT_ID}_BLOCK: unsupported model_kind={model_kind}")
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1].astype(np.float64)


def load_reference_metrics(source_report: Path, r17b_report: Path) -> dict[str, Any]:
    refs: dict[str, Any] = {}
    if source_report.exists():
        data = json.loads(source_report.read_text())
        for row in data.get("rows", []):
            refs[row["variant"]] = {
                "ap": row.get("ap"),
                "auc": row.get("auc"),
                "lift_at_1pct": row.get("lift_at_1pct"),
                "readout": row.get("readout"),
            }
    if r17b_report.exists():
        data = json.loads(r17b_report.read_text())
        best = data.get("best_behavior_row")
        if best:
            refs["pb_r2s17b_best_behavior"] = {
                "ap": best.get("ap"),
                "auc": best.get("auc"),
                "lift_at_1pct": best.get("lift_at_1pct"),
                "readout": "PB-R2S17B best transparent behavior/count baseline",
            }
    return refs


def assert_clean_feature_contract(feature_sets: dict[str, list[str]]) -> dict[str, Any]:
    violations: list[str] = []
    for feature_set, cols in feature_sets.items():
        for col in cols:
            lower = col.lower()
            if any(token in lower for token in FORBIDDEN_FEATURE_TOKENS):
                violations.append(f"{feature_set}:{col}")
    if violations:
        raise RuntimeError(f"{CONTRACT_ID}_BLOCK: forbidden feature channels {violations}")
    return {
        "forbidden_tokens": FORBIDDEN_FEATURE_TOKENS,
        "violations": violations,
        "uses_official_prior_label_channel": False,
        "uses_time_to_next_search": False,
        "uses_post_anchor_events": False,
        "uses_item_or_query_identity": False,
    }


def format_ci(ci: list[float] | None) -> str:
    return "" if not ci else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def write_outputs(
    result: dict[str, Any],
    json_path: Path,
    md_path: Path,
    csv_path: Path,
    score_csv_path: Path,
    scores: pd.DataFrame,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    score_csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    pd.DataFrame(result["rows"]).to_csv(csv_path, index=False)
    scores.to_csv(score_csv_path, index=False)

    best = result["best_clean_row"]
    refs = result["references"]
    actual = refs.get("actual_repro", {})
    no_label = refs.get("no_session_label", {})
    r17b = refs.get("pb_r2s17b_best_behavior", {})
    lines = [
        "# PB-R2S23 Clean State/Time Baseline",
        "",
        "**Date**: 2026-06-19",
        f"**Status**: `{result['status']}`",
        f"**Contract**: `{CONTRACT_ID}`",
        f"**Population**: `{result['population_id']}`",
        "",
        "## Contract",
        "",
        "- Same split as Table 3: Qilin NHP-reportable history-rich train/valid/test.",
        "- Test rows/positives: "
        f"`{result['test_rows']}` / `{result['test_positives']}`.",
        "- Feature source: observable pre-anchor anchor state, engagement, bridge counts, and strict pre-anchor history timestamps.",
        "- Excluded channels: target label, `time_to_next_search`, official `session_label_list`, all-data prior-label summaries, item IDs, and query word IDs.",
        "",
        "## Results",
        "",
        "| Model | Feature set | AP | AUC | Lift@1% | AP CI95 | n | positives |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| `{row['model']}` | `{row['feature_set']}` | {row['ap']:.3f} | {row['auc']:.3f} "
            f"| {row['lift_at_1pct']:.3f} | {format_ci(row.get('ap_ci95'))} | {row['n']} | {row['positive']} |"
        )
    lines.extend(
        [
            "",
            "## Reference Points",
            "",
            f"- PB-R2S17B best behavior/count reference AP: `{r17b.get('ap')}`.",
            f"- Strict-history NHP-OAM actual AP: `{actual.get('ap')}`.",
            f"- NHP-OAM no-label AP: `{no_label.get('ap')}`.",
            "",
            "## Interpretation",
            "",
            result["interpretation"],
            "",
            "## Clean-Feature Audit",
            "",
            f"- Strict pre-anchor sequence audit: `{result['sequence_audit']['strict_pre_anchor_pass']}`.",
            f"- Minimum anchor minus used event: `{result['sequence_audit']['min_anchor_minus_used_event_ms']}` ms.",
            f"- Forbidden feature-channel violations: `{result['feature_audit']['violations']}`.",
            f"- Score CSV: `{score_csv_path}`.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    parser.add_argument("--bridge-dir", type=Path, default=DEFAULT_BRIDGE_DIR)
    parser.add_argument("--data-spec", type=Path, default=DEFAULT_DATA_SPEC)
    parser.add_argument("--expected-data-spec-id", default=DATA_SPEC_ID)
    parser.add_argument("--population-id", default=POPULATION_ID)
    parser.add_argument("--source-report", type=Path, default=DEFAULT_SOURCE_REPORT)
    parser.add_argument("--r17b-report", type=Path, default=DEFAULT_R17B_REPORT)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--score-csv", type=Path, default=DEFAULT_SCORE_CSV)
    parser.add_argument("--bootstrap", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260619)
    args = parser.parse_args()

    spec = load_data_spec(args.data_spec, args.expected_data_spec_id)
    frame = load_split_frame(args.bridge_dir, args.anchors)
    frame, sequence_audit = add_observable_features(frame, args.bridge_dir)
    clean_audit = assert_clean_feature_contract(FEATURE_SETS)

    train = frame[frame["split"].isin(["train", "valid"])].copy()
    test = frame[frame["split"] == "test"].copy()
    expected = spec["populations"][args.population_id]
    if len(test) != int(expected["rows"]) or int(test["label"].sum()) != int(expected["positives"]):
        raise RuntimeError(
            f"{CONTRACT_ID}_BLOCK: test population drift rows={len(test)} "
            f"positives={int(test['label'].sum())}"
        )

    labels = test["label"].to_numpy(dtype=int)
    users = test["user_id"].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    score_columns = test[["user_id", "request_time_ms", "label"]].copy().reset_index(drop=True)

    const_score = np.full(len(test), float(train["label"].mean()), dtype=np.float64)
    const_metrics = metric_block(labels, const_score)
    const_ci = cluster_bootstrap_ci(labels, const_score, users, args.bootstrap, args.seed + 1)
    rows.append(
        {
            "model": "constant",
            "feature_set": "train_valid_prevalence",
            "features": "",
            **const_metrics,
            "ap_ci95": const_ci["ap_ci95"],
            "auc_ci95": const_ci["auc_ci95"],
            "n_boot": const_ci["n_boot"],
        }
    )
    score_columns["constant__train_valid_prevalence"] = const_score

    for feature_set, cols in FEATURE_SETS.items():
        available = [col for col in cols if col in frame.columns]
        missing = sorted(set(cols) - set(available))
        if missing:
            raise RuntimeError(f"{CONTRACT_ID}_BLOCK: missing features for {feature_set}: {missing}")
        for model_kind in ("logistic", "hgbdt"):
            scores = fit_scores(train, test, available, model_kind, args.seed)
            metrics = metric_block(labels, scores)
            ci = cluster_bootstrap_ci(labels, scores, users, args.bootstrap, args.seed + len(rows) + 10)
            rows.append(
                {
                    "model": model_kind,
                    "feature_set": feature_set,
                    "features": "|".join(available),
                    **metrics,
                    "ap_ci95": ci["ap_ci95"],
                    "auc_ci95": ci["auc_ci95"],
                    "n_boot": ci["n_boot"],
                }
            )
            score_columns[f"{model_kind}__{feature_set}"] = scores

    best = max(rows, key=lambda row: -1.0 if row["ap"] is None else row["ap"])
    refs = load_reference_metrics(args.source_report, args.r17b_report)
    ref_ap = refs.get("pb_r2s17b_best_behavior", {}).get("ap")
    actual_ap = refs.get("actual_repro", {}).get("ap")
    no_label_ap = refs.get("no_session_label", {}).get("ap")
    for row in rows:
        row["delta_ap_vs_r17b_behavior"] = (
            None if ref_ap is None or row["ap"] is None else float(row["ap"] - float(ref_ap))
        )
        row["delta_ap_vs_nhp_actual"] = (
            None if actual_ap is None or row["ap"] is None else float(row["ap"] - float(actual_ap))
        )
        row["delta_ap_vs_nhp_no_label"] = (
            None if no_label_ap is None or row["ap"] is None else float(row["ap"] - float(no_label_ap))
        )

    interpretation = (
        "PB-R2S23 is a clean fair-comparator baseline for the Table 3 history-rich "
        "population. It measures how far observable pre-anchor count, timing, and "
        "state summaries can go without using official prior-label channels or "
        "item/query identity. A strong score supports the paper's history/state "
        "localization claim; a remaining gap to strict-history NHP-OAM should be "
        "read as additional sequence/state capacity only after the source-localization "
        "controls, not as content-trigger evidence."
    )
    result = {
        "schema": "onsetcheck.pb_r2s23_clean_state_time_baseline.v1",
        "contract": CONTRACT_ID,
        "data_spec_id": spec["spec_id"],
        "population_id": args.population_id,
        "status": "PASS_CLEAN_STATE_TIME_BASELINE_WRITTEN",
        "contract_gate": {
            "dataset_method_representativeness": "PASS",
            "resource_boundary_defined": "yes_cpu_only",
            "stop_rule_defined": "yes_population_or_feature_audit_block",
            "same_dataset": "yes",
            "same_split": "yes",
            "same_metric": "yes",
            "same_endpoint": "yes",
            "forbidden_channels_blocked": "yes",
            "gpu_launch_status": "NOT_APPLICABLE",
        },
        "source_paths": {
            "anchors": str(args.anchors),
            "bridge_dir": str(args.bridge_dir),
            "data_spec": str(args.data_spec),
            "source_report": str(args.source_report),
            "r17b_report": str(args.r17b_report),
        },
        "source_hashes": {
            "anchors": digest(args.anchors),
            "data_spec": digest(args.data_spec),
            "train_csv": digest(args.bridge_dir / "train.csv"),
            "valid_csv": digest(args.bridge_dir / "valid.csv"),
            "test_csv": digest(args.bridge_dir / "test.csv"),
        },
        "train_valid_rows": int(len(train)),
        "train_valid_positives": int(train["label"].sum()),
        "train_valid_prevalence": float(train["label"].mean()),
        "test_rows": int(len(test)),
        "test_positives": int(labels.sum()),
        "test_prevalence": float(labels.mean()),
        "feature_sets": FEATURE_SETS,
        "feature_audit": clean_audit,
        "sequence_audit": sequence_audit,
        "rows": rows,
        "best_clean_row": best,
        "references": refs,
        "interpretation": interpretation,
    }
    write_outputs(result, args.json, args.md, args.csv, args.score_csv, score_columns)
    print(
        json.dumps(
            {
                "status": result["status"],
                "json": str(args.json),
                "csv": str(args.csv),
                "best_model": best["model"],
                "best_feature_set": best["feature_set"],
                "best_ap": best["ap"],
                "best_auc": best["auc"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
