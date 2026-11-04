#!/usr/bin/env python3
"""Reconstruct the current native-endpoint KuaiSAR model inputs from public CSVs.

Preserves the historical row-order feature definition, including same-timestamp
recommendation rows. The category-profile and current response columns are
sensitivity inputs, not part of the primary prediction-time category comparison.
Unused future-query and sequence columns from the historical table are omitted.
"""
import argparse
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

STATE = ["past_search_log", "past_rec_log", "past_search_rate",
         "minutes_since_last_search_log", "recent_rec_30m_log",
         "recent_search_24h_log", "hour_sin", "hour_cos", "source_profile_max_log"]
CONTEXT = ["current_positive", "current_cat", "cat_profile_log"]
KEYS = ["user_id", "timestamp_ms", "split", "label_enter"]
COUNT = "synchronized_rec_group_cardinality"
RAW_SHA256 = {
    "rec_inter.csv": "ce57500386705c0ba5d3ed0af9d163cb4f3d310b235817b0da65d7a3a1db524f",
    "src_inter.csv": "1a9821ccd64102947e9e1dbef1efc45ed5b059cfed6a91829e15f70060b4e257",
    "item_features.csv": "7cd279b665a1e2f40856347cf82afd34c9433c39ed74102ae31a29ab2c49ac4d",
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(raw, anchors=180000, seed=20260613):
    rec = pd.read_csv(raw / "rec_inter.csv", usecols=["user_id", "item_id", "timestamp",
                      "click", "like", "follow", "search", "search_item_related"])
    rec["positive"] = rec[["click", "like", "follow"]].max(axis=1).astype(np.int8)
    rec["label_enter"] = rec[["search", "search_item_related"]].max(axis=1).astype(np.int8)
    rec = rec.rename(columns={"timestamp": "timestamp_ms"})
    rec["service"] = 0  # recommendation sorts before search at equal time
    rec["source"] = pd.NA
    src = pd.read_csv(raw / "src_inter.csv", usecols=["user_id", "search_session_timestamp", "search_source"])
    src = src.rename(columns={"search_session_timestamp": "timestamp_ms", "search_source": "source"})
    src["service"], src["item_id"], src["positive"], src["label_enter"] = 1, 0, 0, 0
    columns = ["user_id", "timestamp_ms", "service", "item_id", "positive", "label_enter", "source"]
    events = pd.concat([rec[columns], src[columns]], ignore_index=True)
    events["timestamp_ms"] = pd.to_numeric(events.timestamp_ms, errors="coerce").astype("Int64")
    events = events.dropna(subset=["timestamp_ms", "user_id"])
    events[["user_id", "item_id", "timestamp_ms"]] = events[["user_id", "item_id", "timestamp_ms"]].astype(np.int64)
    events = events.sort_values(["user_id", "timestamp_ms", "service"], kind="mergesort").reset_index(drop=True)
    train_cut, val_cut = (int(events.timestamp_ms.quantile(q)) for q in (.70, .85))
    recommendations = events.loc[events.service.eq(0)]
    split = np.where(recommendations.timestamp_ms <= train_cut, "train",
                     np.where(recommendations.timestamp_ms <= val_cut, "validation", "test"))
    rng = np.random.default_rng(seed + 17)
    selected = np.zeros(len(events), dtype=bool)
    for name in pd.unique(split):
        ids = recommendations.index.to_numpy()[split == name]
        if 0 < anchors < len(ids):
            ids = rng.choice(ids, size=anchors, replace=False)
        selected[ids] = True
    counts = (recommendations.groupby(["user_id", "timestamp_ms"], sort=False).size()
              .rename(COUNT).reset_index().sort_values(["user_id", "timestamp_ms"], kind="mergesort").reset_index(drop=True))
    assert counts[COUNT].max() <= np.iinfo(np.int16).max
    counts[COUNT] = counts[COUNT].astype(np.int16)
    item = pd.read_csv(raw / "item_features.csv", usecols=["item_id", "first_level_category_id"])
    item_cat = dict(zip(item.item_id.astype(int), item.first_level_category_id.astype(int)))
    categories = events.item_id.map(item_cat).fillna(0).to_numpy(np.int64)
    rows = []
    current_user = None
    for i, (user, ts, service, positive, label, source, cat) in enumerate(zip(
            events.user_id, events.timestamp_ms, events.service, events.positive,
            events.label_enter, events.source, categories)):
        if user != current_user:
            current_user = user
            past_rec = past_search = 0
            last_search = None
            recent_rec, recent_search = deque(), deque()
            cat_counts, source_counts = Counter(), Counter()
        while recent_rec and recent_rec[0] < ts - 1800000:
            recent_rec.popleft()
        while recent_search and recent_search[0] < ts - 86400000:
            recent_search.popleft()
        if service == 0:
            if selected[i]:
                elapsed = 1e6 if last_search is None else max((ts - last_search) / 60000.0, 0.)
                hour = 2 * math.pi * ((ts // 3600000) % 24) / 24
                rows.append((user, ts, "train" if ts <= train_cut else "validation" if ts <= val_cut else "test", int(label),
                    math.log1p(past_search), math.log1p(past_rec), past_search / max(past_rec + past_search, 1),
                    math.log1p(min(elapsed, 10080)), math.log1p(len(recent_rec)), math.log1p(len(recent_search)),
                    math.sin(hour), math.cos(hour), math.log1p(max(source_counts.values()) if source_counts else 0),
                    int(positive), int(cat), math.log1p(cat_counts.get(cat, 0))))
            past_rec += 1
            recent_rec.append(ts)
            if positive:
                cat_counts[cat] += 1
        else:
            past_search += 1
            last_search = ts
            recent_search.append(ts)
            source_counts[str(source)] += 1
    frame = pd.DataFrame(rows, columns=KEYS + STATE + CONTEXT)
    return frame, counts, {"events": len(events), "recommendation_rows": len(recommendations),
                           "search_rows": len(src), "train_cut": train_cut, "validation_cut": val_cut,
                           "seed": seed, "anchors_per_split": anchors,
                           "split_rows": frame.groupby("split").size().to_dict(),
                           "split_positives": frame.groupby("split").label_enter.sum().to_dict()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Optional validation only; never an input to reconstruction")
    p.add_argument("--reference-counts", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assert not (args.out / "RECONSTRUCTION.json").exists(), "Completed output exists"
    started = time.time()
    raw_hashes = {name: sha(args.raw_dir / name) for name in ("rec_inter.csv", "src_inter.csv", "item_features.csv")}
    assert raw_hashes == RAW_SHA256, "Raw KuaiSAR release differs from the recorded snapshot"
    print(json.dumps({"stage": "raw_hashes", "sha256": raw_hashes}), flush=True)
    frame, counts, info = build(args.raw_dir)
    assert info["split_rows"] == {"train": 180000, "validation": 180000, "test": 180000}
    assert info["split_positives"]["test"] == 673 and len(counts) == 1626632
    comparison = {}
    for path, actual in ((args.reference, frame), (args.reference_counts, counts)):
        if path:
            expected = pd.read_parquet(path, columns=list(actual.columns))
            assert len(actual) == len(expected)
            for col in actual:
                np.testing.assert_array_equal(actual[col].to_numpy(), expected[col].to_numpy(), err_msg=col)
            comparison["features" if path == args.reference else "counts"] = {
                "status": "EXACT_VALUES_AND_ORDER", "reference_sha256": sha(path),
                "rows": len(actual), "columns": list(actual.columns)}
    outputs = {"features.parquet": frame, "counts.parquet": counts}
    for name, table in outputs.items():
        table.to_parquet(args.out / name, index=False)
    report = {"status": "PASS", "raw_sha256": raw_hashes, "builder_sha256": sha(__file__),
              "construction": info, "comparison": comparison,
              "outputs": {name: {"sha256": sha(args.out / name), "rows": len(table), "columns": list(table.columns)}
                          for name, table in outputs.items()},
              "scope": "All columns used by the current ten native-endpoint variants, with keys, labels and row order. Unused historical future-query and sequence columns omitted.",
              "seconds": time.time() - started}
    (args.out / "RECONSTRUCTION.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
