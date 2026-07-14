#!/usr/bin/env python3
"""Build a Qilin -> NHP-OAM smoke bridge and run the official model once.

This script is deliberately a bridge, not a reimplementation. It writes the
file layout expected by the official NHP-OAM OAMD code, patches only the
official `config.const` paths in-process, imports the official Dataset/model,
and runs one CPU forward/backward step.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import pickle
import random
import sys
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ANCHORS = PROJECT / "provenance/qilin_feed2search/work/qp1_feed_to_search_table.parquet"
DEFAULT_EVENTS = PROJECT / "provenance/qilin_feed2search/work/qp1_reconstructed_events.parquet"
DEFAULT_OFFICIAL = Path("/private/tmp/pb_r2s11_repos/NHP_OAM/NHP_OAM_OAMD")
DEFAULT_OUT = PROJECT / "data/processed/pb_r2s11_nhp_oam_smoke"
DEFAULT_RESULT_JSON = PROJECT / "reports/PB_R2S11_NHP_OAM_BRIDGE_SMOKE.json"
DEFAULT_RESULT_MD = PROJECT / "reports/PB_R2S11_NHP_OAM_BRIDGE_SMOKE.md"


def _stable_word_ids(text: str, vocab: dict[str, int], max_words: int) -> list[int]:
    tokens = [tok for tok in str(text).strip().split() if tok]
    if not tokens:
        # Chinese query strings are often not whitespace tokenized. Character
        # tokens are sufficient for smoke; full runs can replace this tokenizer.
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


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _sort_sequences_by_time(
    mapping_items: dict[int, list[Any]],
    mapping_times: dict[int, list[int]],
) -> None:
    for user in list(mapping_times):
        if len(mapping_times.get(user, [])) != len(mapping_items.get(user, [])):
            raise RuntimeError(f"NHP_OAM_BRIDGE_SMOKE_BLOCK: item/time length mismatch for user={user}")
        pairs = sorted(
            zip(mapping_times.get(user, []), mapping_items.get(user, [])),
            key=lambda pair: pair[0],
        )
        mapping_times[user] = [int(ts) for ts, _item in pairs]
        mapping_items[user] = [item for _ts, item in pairs]


def build_bridge_files(
    anchors_path: Path,
    events_path: Path,
    out_dir: Path,
    n_train: int,
    n_valid: int,
    n_test: int,
    seed: int,
    max_query_words: int,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    anchors = pd.read_parquet(anchors_path)
    events = pd.read_parquet(events_path)
    anchors = anchors.rename(
        columns={
            "user_idx": "user_id",
            "begin_time": "anchor_time_s",
            "label_next_search": "label",
        }
    )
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
            query_items[user].append(_stable_word_ids(row.query, query_vocab, max_query_words))
            query_times[user].append(event_time_ms)

    _sort_sequences_by_time(rec_items, rec_times)
    _sort_sequences_by_time(src_items, src_times)
    _sort_sequences_by_time(query_items, query_times)

    def with_positions(df: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for row in df.itertuples(index=False):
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
                    # Official Dataset subtracts one from current rec_pos.
                    # Store prior+1 so the imported code slices strict history.
                    "rec_pos": rec_prior + 1 if rec_prior > 0 else 0,
                    "src_pos": src_prior,
                    "query_pos": query_prior,
                    "event_id": int(row.event_id),
                    "history_rec_count": rec_prior,
                    "history_src_count": src_prior,
                    "history_query_count": query_prior,
                }
            )
        return pd.DataFrame(rows)

    bridge = with_positions(anchors)
    candidates = bridge[
        (bridge["history_rec_count"] > 0)
        & ((bridge["history_src_count"] > 0) | (bridge["history_query_count"] > 0))
    ].sort_values("request_time_ms", kind="mergesort")

    if len(candidates) < n_train + n_valid + n_test:
        raise RuntimeError(f"not enough history-rich anchors: {len(candidates)}")

    q1, q2 = candidates["request_time_ms"].quantile([0.60, 0.80]).tolist()
    split_frames = {
        "train": candidates[candidates["request_time_ms"] <= q1],
        "valid": candidates[(candidates["request_time_ms"] > q1) & (candidates["request_time_ms"] <= q2)],
        "test": candidates[candidates["request_time_ms"] > q2],
    }

    def choose(frame: pd.DataFrame, n: int) -> pd.DataFrame:
        positives = frame[frame["label"] == 1].head(max(1, min(n // 3, int(frame["label"].sum()))))
        negatives = frame[frame["label"] == 0].head(n - len(positives))
        chosen = pd.concat([positives, negatives], axis=0).sort_values("request_time_ms", kind="mergesort")
        if len(chosen) < n:
            chosen = frame.head(n)
        return chosen

    train = choose(split_frames["train"], n_train)
    valid = choose(split_frames["valid"], n_valid)
    test = choose(split_frames["test"], n_test)
    all_data = pd.concat([train, valid, test], axis=0).sort_values(
        ["user_id", "request_time_ms"], kind="mergesort"
    )

    csv_cols = ["user_id", "request_time_ms", "label", "rec_pos", "src_pos", "query_pos"]
    train[csv_cols].to_csv(out_dir / "train.csv", index=False)
    valid[csv_cols].to_csv(out_dir / "valid.csv", index=False)
    test[csv_cols].to_csv(out_dir / "test.csv", index=False)
    all_data[csv_cols].to_csv(out_dir / "all_data.csv", index=False)

    users = sorted(set(all_data["user_id"].astype(int)))
    item_ids = sorted(
        {
            item
            for user in users
            for item in rec_items.get(user, []) + src_items.get(user, [])
        }
    )
    user_vocab = {u: i + 1 for i, u in enumerate(users)}
    item_vocab = {it: i + 1 for i, it in enumerate(item_ids)}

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

    return {
        "out_dir": str(out_dir),
        "anchors_path": str(anchors_path),
        "events_path": str(events_path),
        "selected": {"train": len(train), "valid": len(valid), "test": len(test), "all_data": len(all_data)},
        "label_positive": {
            "train": int(train["label"].sum()),
            "valid": int(valid["label"].sum()),
            "test": int(test["label"].sum()),
        },
        "candidate_history_rich": int(len(candidates)),
        "users": len(users),
        "item_vocab_size": len(item_vocab) + 1,
        "word_vocab_size": len(query_vocab) + 2,
        "files": {p.name: _digest(p) for p in sorted(out_dir.iterdir()) if p.is_file()},
    }


def run_official_smoke(official_root: Path, data_dir: Path, session_len: int, batch_size: int) -> dict[str, Any]:
    sys.path.insert(0, str(official_root))
    const = importlib.import_module("config.const")
    const.root_path = str(data_dir) + os.sep
    const.train_file = str(data_dir / "train.csv")
    const.valid_file = str(data_dir / "valid.csv")
    const.test_file = str(data_dir / "test.csv")
    const.all_file = str(data_dir / "all_data.csv")
    const.search_index = str(data_dir / "src_sequence.pickle")
    const.recommendation_index = str(data_dir / "rec_sequence.pickle")
    const.query_index = str(data_dir / "query_sequence.pickle")
    const.item_vocab = str(data_dir / "item2id.pkl")
    const.user_vocab = str(data_dir / "user2id.pkl")
    const.ours_session_len = session_len
    const.ours_max_reco_len = 8
    const.ours_max_search_len = 8
    const.ours_max_query_len = 5
    const.ours_max_word_len = 6
    const.max_seq_len_search = 8
    const.ours_lag_time_vocab = 1440 + 1

    ds_mod = importlib.import_module("dataset.dataset_ours_THP")
    model_mod = importlib.import_module("models.NHP_OAM")

    train_ds = ds_mod.MyDataset(str(data_dir / "train.csv"), str(data_dir / "all_data.csv"), session_len=session_len)
    valid_ds = ds_mod.MyDataset(str(data_dir / "valid.csv"), str(data_dir / "all_data.csv"), session_len=session_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, collate_fn=ds_mod.my_collate_fn, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, collate_fn=ds_mod.my_collate_fn, num_workers=0)

    with (data_dir / "item2id.pkl").open("rb") as fh:
        item_vocab = pickle.load(fh)
    with (data_dir / "user2id.pkl").open("rb") as fh:
        user_vocab = pickle.load(fh)
    with (data_dir / "query_sequence.pickle").open("rb") as fh:
        query_seq = pickle.load(fh)
    max_word = 1
    for queries, _times in query_seq.values():
        for query in queries:
            if query:
                max_word = max(max_word, max(query))

    args = model_mod.ModelArgs(
        Dense_dim=64,
        item_dim=32,
        time_dim=32,
        item_num=len(item_vocab) + 2,
        word_num=max_word + 2,
        d_model=32,
        time_num=const.ours_lag_time_vocab + 2,
        user_num=len(user_vocab) + 2,
        user_dim=32,
        n_head=1,
        device="cpu",
    )
    torch.manual_seed(11)
    model = model_mod.NHP_OAM(args, alpha=0.0001)
    model.train()

    batch = next(iter(train_loader))
    batch = [x for x in batch]
    loss = model.train_(*batch)
    loss.backward()
    grad_norm = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_norm += float(param.grad.detach().norm().cpu())

    model.eval()
    val_batch = next(iter(valid_loader))
    with torch.inference_mode():
        scores = model.infer_(
            val_batch[0],
            val_batch[1],
            val_batch[2],
            val_batch[3],
            val_batch[4],
            val_batch[5],
            val_batch[6],
            val_batch[7],
            val_batch[8],
            val_batch[9],
            val_batch[11],
        ).detach().cpu().numpy().reshape(-1)

    return {
        "official_root": str(official_root),
        "official_dataset_class": "NHP_OAM_OAMD.dataset.dataset_ours_THP.MyDataset",
        "official_model_class": "NHP_OAM_OAMD.models.NHP_OAM.NHP_OAM",
        "train_dataset_len": len(train_ds),
        "valid_dataset_len": len(valid_ds),
        "batch_size": int(batch[0].shape[0]),
        "loss": float(loss.detach().cpu()),
        "loss_is_finite": bool(torch.isfinite(loss).item()),
        "grad_norm": grad_norm,
        "grad_norm_is_finite": bool(math.isfinite(grad_norm)),
        "score_shape": list(scores.shape),
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "score_std": float(np.std(scores)),
        "score_nonconstant": bool(np.std(scores) > 1e-8),
        "score_all_finite": bool(np.isfinite(scores).all()),
    }


def write_report(result: dict[str, Any], path: Path) -> None:
    gate = result["gate"]
    lines = [
        "# PB-R2S11 NHP-OAM Bridge Smoke",
        "",
        "**Date**: 2026-06-17",
        f"**Status**: `{gate}`",
        "",
        "## Verdict",
        "",
        (
            "NHP-OAM is bridge-runnable on Qilin under the official OAMD "
            "Dataset/model interface."
            if gate == "PB_R2S11_NHP_OAM_BRIDGE_SMOKE_PASS"
            else "NHP-OAM bridge smoke did not pass; do not launch full R2S11 training."
        ),
        "",
        "## Bridge Artifacts",
        "",
        f"- Data dir: `{result['bridge']['out_dir']}`",
        f"- Selected rows: `{result['bridge']['selected']}`",
        f"- Positive labels: `{result['bridge']['label_positive']}`",
        f"- Users: `{result['bridge']['users']}`",
        f"- Item vocab size including padding: `{result['bridge']['item_vocab_size']}`",
        f"- Word vocab size including padding: `{result['bridge']['word_vocab_size']}`",
        "",
        "## Official Smoke",
        "",
        f"- Official root: `{result['smoke']['official_root']}`",
        f"- Dataset class: `{result['smoke']['official_dataset_class']}`",
        f"- Model class: `{result['smoke']['official_model_class']}`",
        f"- Loss: `{result['smoke']['loss']:.6f}`",
        f"- Grad norm: `{result['smoke']['grad_norm']:.6f}`",
        f"- Score std: `{result['smoke']['score_std']:.8f}`",
        f"- Score range: `[{result['smoke']['score_min']:.6f}, {result['smoke']['score_max']:.6f}]`",
        "",
        "## Scope",
        "",
        "This is a bridge smoke only. It does not establish NHP-OAM performance,",
        "attribution, or a Paper B claim. Full R2S11 still requires the registered",
        "Qilin split, strong-baseline comparison, and shuffle/null falsifiers.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--official-root", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--result-json", type=Path, default=DEFAULT_RESULT_JSON)
    parser.add_argument("--result-md", type=Path, default=DEFAULT_RESULT_MD)
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--n-valid", type=int, default=32)
    parser.add_argument("--n-test", type=int, default=32)
    parser.add_argument("--session-len", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-query-words", type=int, default=6)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    bridge = build_bridge_files(
        anchors_path=args.anchors,
        events_path=args.events,
        out_dir=args.out_dir,
        n_train=args.n_train,
        n_valid=args.n_valid,
        n_test=args.n_test,
        seed=args.seed,
        max_query_words=args.max_query_words,
    )
    smoke = run_official_smoke(
        official_root=args.official_root,
        data_dir=args.out_dir,
        session_len=args.session_len,
        batch_size=args.batch_size,
    )
    passed = (
        smoke["loss_is_finite"]
        and smoke["grad_norm_is_finite"]
        and smoke["score_all_finite"]
        and smoke["score_nonconstant"]
        and smoke["train_dataset_len"] >= args.n_train
        and smoke["valid_dataset_len"] >= args.n_valid
    )
    result = {
        "gate": "PB_R2S11_NHP_OAM_BRIDGE_SMOKE_PASS" if passed else "PB_R2S11_NHP_OAM_BRIDGE_SMOKE_FAIL",
        "bridge": bridge,
        "smoke": smoke,
    }
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(result, indent=2, sort_keys=True))
    write_report(result, args.result_md)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
