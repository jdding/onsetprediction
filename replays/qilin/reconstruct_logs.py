#!/usr/bin/env python3
"""Reconstruct the Qilin anchor/event Parquets from the released snapshot."""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SESSION_WINDOW_SECONDS = 1800


def first_ts(details: list[dict[str, Any]], key: str) -> float | None:
    if details is None or len(details) == 0:
        return None
    value = details[0].get(key)
    if value is None:
        return None
    return float(value)


def load_stream(
    name: str,
    rel_path: str,
    result_col: str,
    ts_key: str,
    event_type: str,
    id_col: str,
    extra_cols: list[str] | None = None,
) -> pd.DataFrame:
    cols = ["user_idx", "session_idx", id_col, result_col]
    if extra_cols:
        cols.extend(extra_cols)
    df = pq.read_table(DATA_ROOT / rel_path, columns=cols).to_pandas()
    df["begin_time"] = df[result_col].map(lambda x: first_ts(x, ts_key))
    df["event_type"] = event_type
    df["source_dataset"] = name
    df["event_id"] = df[id_col]
    df["result_col_name"] = result_col
    df = df.dropna(subset=["begin_time"]).reset_index(drop=True)
    return df


def reconstruct_sessions(events: pd.DataFrame) -> pd.DataFrame:
    events = events.sort_values(["user_idx", "begin_time", "event_type"]).reset_index(drop=True)
    recon_ids: list[int] = []
    pos_in_session: list[int] = []
    last_user = None
    last_time = None
    session_id = -1
    pos = 0
    for row in events.itertuples(index=False):
        user = int(row.user_idx)
        t = float(row.begin_time)
        if user != last_user or last_time is None or t - last_time > SESSION_WINDOW_SECONDS:
            session_id += 1
            pos = 0
        recon_ids.append(session_id)
        pos_in_session.append(pos)
        pos += 1
        last_user = user
        last_time = t
    events["recon_session_id"] = recon_ids
    events["pos_in_recon_session"] = pos_in_session
    return events


def build_feed_to_search_table(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for user, g in events.sort_values(["user_idx", "begin_time"]).groupby("user_idx", sort=False):
        history_events = 0
        history_search = 0
        session_events: dict[int, int] = defaultdict(int)
        session_search: dict[int, int] = defaultdict(int)
        user_last_time = None
        records = list(g.itertuples(index=False))
        for i, row in enumerate(records):
            if row.event_type == "R":
                # Label: any later S in the same reconstructed session.
                label = 0
                time_to_next_s = None
                for nxt in records[i + 1 :]:
                    if int(nxt.recon_session_id) != int(row.recon_session_id):
                        break
                    if nxt.event_type == "S":
                        label = 1
                        time_to_next_s = float(nxt.begin_time) - float(row.begin_time)
                        break
                details = getattr(row, "rec_result_details_with_idx")
                clicks = sum(1 for d in details if d.get("click", 0) > 0)
                impressions = len(details)
                page_times = [float(d.get("page_time", 0) or 0) for d in details]
                pos_clicked = [float(d.get("position", 0) or 0) for d in details if d.get("click", 0) > 0]
                gap = float(row.begin_time) - user_last_time if user_last_time is not None else SESSION_WINDOW_SECONDS
                rows.append(
                    {
                        "user_idx": int(user),
                        "event_id": int(row.event_id),
                        "begin_time": float(row.begin_time),
                        "label_next_search": label,
                        "time_to_next_search": time_to_next_s,
                        "history_search_rate": history_search / history_events if history_events else 0.0,
                        "history_events_log": math.log1p(history_events),
                        "session_pos": session_events[int(row.recon_session_id)],
                        "session_prior_search_rate": session_search[int(row.recon_session_id)]
                        / session_events[int(row.recon_session_id)]
                        if session_events[int(row.recon_session_id)]
                        else 0.0,
                        "gap_since_prev_event": min(gap, SESSION_WINDOW_SECONDS),
                        "impressions": impressions,
                        "clicks": clicks,
                        "ctr": clicks / impressions if impressions else 0.0,
                        "mean_page_time": float(np.mean(page_times)) if page_times else 0.0,
                        "first_clicked_position": min(pos_clicked) if pos_clicked else 99.0,
                    }
                )
            history_events += 1
            if row.event_type == "S":
                history_search += 1
            session_events[int(row.recon_session_id)] += 1
            if row.event_type == "S":
                session_search[int(row.recon_session_id)] += 1
            user_last_time = float(row.begin_time)
    df = pd.DataFrame(rows)
    df.to_parquet(WORK_DIR / "qp1_feed_to_search_table.parquet", index=False)
    return df



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    global DATA_ROOT, WORK_DIR
    DATA_ROOT, WORK_DIR = args.snapshot, args.output
    WORK_DIR.mkdir(parents=True, exist_ok=False)
    search_train = load_stream(
        "search_train",
        "search_train/train-00000-of-00001.parquet",
        "search_result_details_with_idx",
        "search_timestamp",
        "S",
        "search_idx",
        ["query", "query_from_type"],
    )
    search_test = load_stream(
        "search_test",
        "search_test/train-00000-of-00001.parquet",
        "search_result_details_with_idx",
        "search_timestamp",
        "S",
        "search_idx",
        ["query", "query_from_type"],
    )
    dqa = load_stream(
        "dqa",
        "dqa/train-00000-of-00001.parquet",
        "search_result_details_with_idx",
        "search_timestamp",
        "S",
        "search_idx",
        ["query", "query_from_type"],
    )
    rec_train = load_stream(
        "recommendation_train",
        "recommendation_train/train-00000-of-00001.parquet",
        "rec_result_details_with_idx",
        "request_timestamp",
        "R",
        "request_idx",
    )
    rec_test = load_stream(
        "recommendation_test",
        "recommendation_test/train-00000-of-00001.parquet",
        "rec_result_details_with_idx",
        "request_timestamp",
        "R",
        "request_idx",
    )

    rec_frames = {}
    for df in [rec_train, rec_test]:
        for row in df.itertuples(index=False):
            rec_frames[int(row.event_id)] = row.rec_result_details_with_idx

    events = pd.concat([search_train, search_test, dqa, rec_train, rec_test], ignore_index=True, sort=False)
    events = reconstruct_sessions(events)
    events.to_parquet(WORK_DIR / "qp1_reconstructed_events.parquet", index=False)

    build_feed_to_search_table(events)


if __name__ == "__main__":
    main()
