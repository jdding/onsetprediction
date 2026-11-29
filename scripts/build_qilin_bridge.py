"""Build the chronological Qilin bridge for the paired label-access comparisons."""
from __future__ import annotations

import argparse
import json
import math
import pickle
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _stable_word_ids(text: str, vocab: dict[str, int], max_words: int) -> list[int]:
    tokens = [tok for tok in str(text).strip().split() if tok]
    if not tokens:
        tokens = [ch for ch in str(text).strip() if ch.strip()]
    ids: list[int] = []
    for tok in tokens[:max_words]:
        if tok not in vocab:
            vocab[tok] = len(vocab) + 1
        ids.append(vocab[tok])
    return ids or [1]


def _details_list(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return [x for x in value if isinstance(x, dict)]
    return []


def _event_items(details: Any, timestamp_key: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in _details_list(details):
        note = item.get("note_idx")
        if note is None:
            continue
        click = item.get("click", 0)
        page_time = item.get("page_time", 0)
        is_clicked = bool(click) or (page_time is not None and page_time > 0)
        if not is_clicked:
            continue
        ts = item.get(timestamp_key)
        if ts is None:
            continue
        out.append((int(note), int(float(ts) * 1000)))
    return out


def _sort_sequences_by_time(
    mapping_items: dict[int, list[Any]],
    mapping_times: dict[int, list[int]],
) -> None:
    for user in list(mapping_times):
        if len(mapping_times.get(user, [])) != len(mapping_items.get(user, [])):
            raise RuntimeError(f"item/time length mismatch for user={user}")
        pairs = sorted(
            zip(mapping_times.get(user, []), mapping_items.get(user, [])),
            key=lambda pair: pair[0],
        )
        mapping_times[user] = [int(ts) for ts, _item in pairs]
        mapping_items[user] = [item for _ts, item in pairs]


def build_bridge(anchors_path: Path, events_path: Path, out_dir: Path) -> dict[str, int]:
    anchors = pd.read_parquet(anchors_path).rename(
        columns={
            "user_idx": "user_id",
            "begin_time": "anchor_time_s",
            "label_next_search": "label",
        }
    )
    events = pd.read_parquet(events_path)
    anchors["request_time_ms"] = (anchors["anchor_time_s"].astype(float) * 1000).astype("int64")
    anchors["label"] = anchors["label"].astype(int)

    rec_items: dict[int, list[int]] = defaultdict(list)
    rec_times: dict[int, list[int]] = defaultdict(list)
    src_items: dict[int, list[int]] = defaultdict(list)
    src_times: dict[int, list[int]] = defaultdict(list)
    query_items: dict[int, list[list[int]]] = defaultdict(list)
    query_times: dict[int, list[int]] = defaultdict(list)
    query_vocab: dict[str, int] = {}

    events = events.sort_values(["user_idx", "begin_time", "event_id"], kind="mergesort")
    for row in events.itertuples(index=False):
        user = int(row.user_idx)
        event_time_ms = int(float(row.begin_time) * 1000)
        if row.event_type == "R":
            for note, ts in _event_items(row.rec_result_details_with_idx, "request_timestamp"):
                rec_items[user].append(note)
                rec_times[user].append(ts or event_time_ms)
        elif row.event_type == "S":
            for note, ts in _event_items(row.search_result_details_with_idx, "search_timestamp"):
                src_items[user].append(note)
                src_times[user].append(ts or event_time_ms)
            query_items[user].append(_stable_word_ids(row.query, query_vocab, 6))
            query_times[user].append(event_time_ms)

    _sort_sequences_by_time(rec_items, rec_times)
    _sort_sequences_by_time(src_items, src_times)
    _sort_sequences_by_time(query_items, query_times)

    rows: list[dict[str, Any]] = []
    for row in anchors.itertuples(index=False):
        user = int(row.user_id)
        t = int(row.request_time_ms)
        rec_prior = bisect_left(rec_times.get(user, []), t)
        src_prior = bisect_left(src_times.get(user, []), t)
        query_prior = bisect_left(query_times.get(user, []), t)
        rows.append(
            {
                "user_id": user,
                "request_time_ms": t,
                "label": int(row.label),
                "rec_pos": rec_prior + 1 if rec_prior > 0 else 0,
                "src_pos": src_prior,
                "query_pos": query_prior,
                "event_id": int(row.event_id),
                "history_rec_count": rec_prior,
                "history_src_count": src_prior,
                "history_query_count": query_prior,
            }
        )

    bridge = pd.DataFrame(rows)
    candidates = bridge[
        (bridge["history_rec_count"] > 0)
        & ((bridge["history_src_count"] > 0) | (bridge["history_query_count"] > 0))
    ].sort_values("request_time_ms", kind="mergesort")
    if candidates.empty:
        raise RuntimeError("no history-rich anchors available for NHP-OAM")

    q60, q70 = bridge["request_time_ms"].quantile([0.60, 0.70]).tolist()
    train = candidates[candidates["request_time_ms"] <= q60]
    valid = candidates[(candidates["request_time_ms"] > q60) & (candidates["request_time_ms"] <= q70)]
    test = candidates[candidates["request_time_ms"] > q70]

    all_data = pd.concat([train, valid, test], axis=0).sort_values(
        ["user_id", "request_time_ms"], kind="mergesort"
    )
    users = sorted(set(all_data["user_id"].astype(int)))
    item_ids = sorted(
        item
        for user in users
        for item in rec_items.get(user, []) + src_items.get(user, [])
    )
    user_vocab = {u: i + 1 for i, u in enumerate(users)}
    # Preserve the integer ID mapping used by the fitted checkpoints.
    item_vocab = {it: i + 1 for i, it in enumerate(set(item_ids))}

    csv_cols = ["user_id", "request_time_ms", "label", "rec_pos", "src_pos", "query_pos"]
    train[csv_cols].to_csv(out_dir / "train.csv", index=False)
    valid[csv_cols].to_csv(out_dir / "valid.csv", index=False)
    test[csv_cols].to_csv(out_dir / "test.csv", index=False)
    all_data[csv_cols].to_csv(out_dir / "all_data.csv", index=False)

    def seq_for(mapping_items: dict[int, list[Any]], mapping_times: dict[int, list[int]]) -> dict[int, tuple[list[Any], list[int]]]:
        return {u: (mapping_items.get(u, []), mapping_times.get(u, [])) for u in users}

    with (out_dir / "rec_sequence.pickle").open("wb") as fh:
        pickle.dump(seq_for(rec_items, rec_times), fh)
    with (out_dir / "src_sequence.pickle").open("wb") as fh:
        pickle.dump(seq_for(src_items, src_times), fh)
    with (out_dir / "query_sequence.pickle").open("wb") as fh:
        pickle.dump(seq_for(query_items, query_times), fh)
    with (out_dir / "item2id.pkl").open("wb") as fh:
        pickle.dump(item_vocab, fh)
    with (out_dir / "user2id.pkl").open("wb") as fh:
        pickle.dump(user_vocab, fh)

    return {"train": len(train), "valid": len(valid), "test": len(test), "all_data": len(all_data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchors", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    print(json.dumps(build_bridge(args.anchors, args.events, args.output)))


if __name__ == "__main__":
    main()
