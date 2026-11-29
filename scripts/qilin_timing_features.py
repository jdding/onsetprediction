"""Construct pre-anchor timing features for the Qilin predictors."""
from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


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
            raise RuntimeError(f"missing bridge split {path}")
        frame = pd.read_csv(path)
        frame["split"] = split
        merged = frame.merge(anchors, on=["user_id", "request_time_ms"], how="left", validate="one_to_one")
        if merged["label_anchor"].isna().any():
            raise RuntimeError(f"anchor merge failed for split={split}")
        mismatch = int((merged["label"].astype(int) != merged["label_anchor"].astype(int)).sum())
        if mismatch:
            raise RuntimeError(f"label mismatch split={split} count={mismatch}")
        frames.append(merged)
    out = pd.concat(frames, ignore_index=True)
    for col in ANCHOR_STATE + CURRENT_ENGAGEMENT + ["rec_pos", "src_pos", "query_pos"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def load_sequence_times(path: Path) -> dict[int, list[int]]:
    if not path.exists():
        raise RuntimeError(f"missing sequence pickle {path}")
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
            f"non-pre-anchor {channel} time row={row_id} "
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
