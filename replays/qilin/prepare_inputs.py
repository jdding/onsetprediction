#!/usr/bin/env python3
"""Rebuild the mature Qilin bridge and six-hour sensitivity inputs."""
import argparse
import json
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from build_qilin_bridge import build_bridge
from replay_qilin_dense import load_resolution_metadata

KEYS = ["user_id", "request_time_ms"]
WINDOW_MS = 6 * 3600 * 1000
Q60, Q70 = 1732695149600, 1732701948000


def bounded_eligibility(frame, bridge):
    counts = {}
    for name in ("rec", "src", "query"):
        with (bridge / f"{name}_sequence.pickle").open("rb") as f:
            sequences = pickle.load(f)
        counts[name] = np.zeros(len(frame), dtype=int)
        for user, indices in frame.groupby("user_id").indices.items():
            times = np.asarray(sequences.get(user, ([], []))[1], dtype="int64")
            assert (np.diff(times) >= 0).all()
            anchors = frame.iloc[indices].request_time_ms.to_numpy()
            counts[name][indices] = (np.searchsorted(times, anchors)
                                     - np.searchsorted(times, anchors - WINDOW_MS))
    return (counts["rec"] > 0) & ((counts["src"] > 0) | (counts["query"] > 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchors", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("core", type=Path)
    parser.add_argument("six_hour", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--bridge", type=Path, help="Reuse the unfiltered bridge built by build_qilin_bridge.py")
    args = parser.parse_args()
    args.core.mkdir(parents=True, exist_ok=False)
    args.six_hour.mkdir(parents=True, exist_ok=False)
    bridge = args.bridge or args.core
    if args.bridge is None:
        build_bridge(args.anchors, args.events, args.core)
    meta, source_audit = load_resolution_metadata(args.anchors, args.events)
    meta["observable_time_ms"] = (meta.session_resolution_s * 1000).round().astype("int64")
    events = pd.read_parquet(args.events, columns=["user_idx", "begin_time"])
    earliest = events.groupby("user_idx").begin_time.min()
    anchor_rows = pd.read_parquet(args.anchors, columns=["user_idx", "begin_time"])
    anchor_rows["user_id"] = anchor_rows.user_idx.astype("int64")
    anchor_rows["request_time_ms"] = (anchor_rows.begin_time * 1000).astype("int64")
    anchor_rows["observed_age_h"] = (anchor_rows.begin_time - anchor_rows.user_idx.map(earliest)) / 3600
    bounds = anchor_rows[KEYS + ["observed_age_h"]].copy()
    bounds["eligible_6h"] = bounded_eligibility(bounds, bridge)
    counts = {"core": {}, "six_hour": {}}
    for split in ("train", "valid", "test", "all_data"):
        filename = f"{split}.csv"
        frame = pd.read_csv(bridge / filename)
        columns = ["user_id", "request_time_ms", "label", "rec_pos", "src_pos", "query_pos"]
        frame = frame.merge(meta[KEYS + ["observable_time_ms"]], on=KEYS, validate="one_to_one")
        if split in ("train", "valid"):
            frame = frame[frame.observable_time_ms.le(Q60 if split == "train" else Q70)]
        if split == "all_data":
            columns.append("observable_time_ms")
        frame = frame[columns]
        frame.to_csv(args.core / filename, index=False)
        mask = bounds.eligible_6h if split == "all_data" else bounds.eligible_6h & bounds.observed_age_h.ge(6)
        bounded = frame.merge(bounds.loc[mask, KEYS], on=KEYS, validate="one_to_one")
        bounded.to_csv(args.six_hour / filename, index=False)
        if split != "all_data":
            counts["core"][split] = [len(frame), int(frame.label.sum())]
            counts["six_hour"][split] = [len(bounded), int(bounded.label.sum())]
    for name in ("item2id.pkl", "user2id.pkl", "rec_sequence.pickle", "src_sequence.pickle", "query_sequence.pickle"):
        if args.bridge is not None:
            shutil.copyfile(bridge / name, args.core / name)
        shutil.copyfile(bridge / name, args.six_hour / name)
    assert counts == {
        "core": {"train": [6385, 444], "valid": [1773, 379], "test": [13934, 2832]},
        "six_hour": {"train": [4798, 359], "valid": [900, 249], "test": [10335, 2345]},
    }, counts
    if args.metadata is not None:
        args.metadata.mkdir(parents=True, exist_ok=False)
        core_history = pd.read_csv(args.core / "all_data.csv")
        diag = anchor_rows.merge(meta[KEYS + ["label_next_search", "session_resolution_s"]],
                                 on=KEYS, validate="one_to_one")
        diag["split"] = np.where(diag.request_time_ms <= Q60, "train",
                                 np.where(diag.request_time_ms <= Q70, "valid", "test"))
        diag["eligible"] = pd.MultiIndex.from_frame(diag[KEYS]).isin(
            pd.MultiIndex.from_frame(core_history[KEYS]))
        diag["time_decile"] = pd.qcut(diag.begin_time, 10, labels=False, duplicates="drop")
        diag.to_parquet(args.metadata / "anchor_diagnostics.parquet", index=False)
        (args.metadata / "resolution_audit.json").write_text(json.dumps({"source_audit": source_audit}, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
