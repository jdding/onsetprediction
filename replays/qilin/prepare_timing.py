#!/usr/bin/env python3
"""Rebuild timing-only scores for the core or bounded Qilin test cohort."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pb_r2s23_clean_state_time_baseline import (
    TIMING_FEATURES, add_observable_features, load_sequence_times, load_split_frame,
    timing_summary,
)
from run_pb_r2s55_asof_contract_replay import fit_scores

KEYS = ["user_id", "request_time_ms", "label"]
CHANNELS = ("rec", "src", "query")


def bounded_frame(data, split, sequences):
    frame = pd.read_csv(data / f"{split}.csv")
    records = []
    for row in frame.itertuples(index=False):
        channels = {}
        for c in CHANNELS:
            ts = sequences[c].get(row.user_id, np.array([], dtype="int64"))
            channels[c] = list(ts[(ts >= row.request_time_ms - 6 * 3600 * 1000) & (ts < row.request_time_ms)])
        channels["search"] = sorted(channels["src"] + channels["query"])
        channels["all"] = sorted(channels["rec"] + channels["search"])
        features = {}
        for c, times in channels.items():
            features.update(timing_summary(c, times, row.request_time_ms))
        last = {c: max(channels[c], default=-1) for c in CHANNELS}
        most_recent = max(last.values())
        for c in CHANNELS:
            features[f"last_channel_{c}"] = float(most_recent >= 0 and last[c] == most_recent)
        records.append(features)
    features = pd.DataFrame(records)
    dt = pd.to_datetime(frame.request_time_ms, unit="ms", utc=True)
    hour = dt.dt.hour + dt.dt.minute / 60
    day = dt.dt.dayofweek
    features["request_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["request_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["request_dow_sin"] = np.sin(2 * np.pi * day / 7)
    features["request_dow_cos"] = np.cos(2 * np.pi * day / 7)
    return pd.concat([frame, features], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--six-hour", action="store_true")
    args = parser.parse_args()
    if args.six_hour:
        seq = {c: {u: np.asarray(times, dtype="int64") for u, times in
                   load_sequence_times(args.data / f"{c}_sequence.pickle").items()} for c in CHANNELS}
        train = bounded_frame(args.data, "train", seq)
        test = bounded_frame(args.data, "test", seq)
        score_column = "score"
    else:
        if args.anchors is None:
            parser.error("--anchors is required for the core cohort")
        frame, _ = add_observable_features(load_split_frame(args.data, args.anchors), args.data)
        train, test = frame[frame.split.eq("train")], frame[frame.split.eq("test")]
        score_column = "hgbdt__timing_only"
    scores = fit_scores(train, test, TIMING_FEATURES, "hgbdt", 20260912)
    test[KEYS].assign(**{score_column: scores}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
