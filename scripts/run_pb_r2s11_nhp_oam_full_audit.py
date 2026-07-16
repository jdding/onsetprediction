#!/usr/bin/env python3
"""Build and run the registered Qilin-to-NHP-OAM audit bridge.

This is a wrapper around the official NHP-OAM OAMD Dataset/model code. It
formats Qilin feed-to-search artifacts into the official input layout, imports
the official implementation, trains/evaluates one registered variant, and
writes R2S audit-local reports. It does not modify official model internals.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pickle
import random
import sys
import time
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from run_pb_r2s11_nhp_oam_bridge_smoke import (
    DEFAULT_ANCHORS,
    DEFAULT_EVENTS,
    DEFAULT_OFFICIAL,
    _digest,
    _event_items,
    _stable_word_ids,
)


PROJECT = Path(__file__).resolve().parents[1]
CONTRACT_ID = "PB_R2S11_NHP_OAM_FULL_AUDIT"
assert CONTRACT_ID == "PB_R2S11_NHP_OAM_FULL_AUDIT", "PB_R2S11_NHP_OAM_FULL_AUDIT_BLOCK"
R2S12_HISTORY_ORDER_CONTRACT_ID = "PB_R2S12_HISTORY_ORDER_SHUFFLE"
assert (
    R2S12_HISTORY_ORDER_CONTRACT_ID == "PB_R2S12_HISTORY_ORDER_SHUFFLE"
), "PB_R2S12_HISTORY_ORDER_SHUFFLE_BLOCK"
DEFAULT_OUT_ROOT = PROJECT / "data/processed/pb_r2s11_nhp_oam_full"
DEFAULT_REPORT_ROOT = PROJECT / "reports"
VARIANTS = ("actual", "label_perm", "history_shuffle", "history_order_shuffle")
SPLIT_CONTRACTS = ("candidate_q70", "global_q70_then_history")


def enforce_contract_gate(args: argparse.Namespace) -> None:
    missing = [
        f"{name}={path}"
        for name, path in (
            ("anchors", args.anchors),
            ("events", args.events),
            ("official_root", args.official_root),
        )
        if not path.exists()
    ]
    if args.variant not in VARIANTS:
        missing.append(f"variant={args.variant}")
    if args.split_contract not in SPLIT_CONTRACTS:
        missing.append(f"split_contract={args.split_contract}")
    if args.variant == "history_order_shuffle" and R2S12_HISTORY_ORDER_CONTRACT_ID != "PB_R2S12_HISTORY_ORDER_SHUFFLE":
        missing.append("PB_R2S12_HISTORY_ORDER_SHUFFLE contract mismatch")
    if args.device == "cuda" and not torch.cuda.is_available():
        missing.append("device=cuda but torch.cuda.is_available() is false")
    if missing:
        prefix = "PB_R2S12_HISTORY_ORDER_SHUFFLE_BLOCK" if args.variant == "history_order_shuffle" else f"{CONTRACT_ID}_BLOCK"
        raise RuntimeError(f"{prefix}: " + "; ".join(missing))


def _limit_split(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    if limit is None or limit <= 0 or len(frame) <= limit:
        return frame
    positives = frame[frame["label"] == 1]
    rng = np.random.default_rng(seed)
    keep_pos = min(len(positives), max(1, limit // 3))
    pos = positives.head(keep_pos)
    remaining = frame.drop(index=pos.index)
    if len(remaining) > limit - len(pos):
        sampled_idx = rng.choice(remaining.index.to_numpy(), size=limit - len(pos), replace=False)
        remaining = remaining.loc[sampled_idx]
    return pd.concat([pos, remaining], axis=0).sort_values("request_time_ms", kind="mergesort")


def _permute_labels(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = frame.copy()
    rng = np.random.default_rng(seed)
    out["label"] = rng.permutation(out["label"].to_numpy())
    return out


def _shuffle_histories(
    users: list[int],
    rec_items: dict[int, list[int]],
    rec_times: dict[int, list[int]],
    src_items: dict[int, list[int]],
    src_times: dict[int, list[int]],
    query_items: dict[int, list[list[int]]],
    query_times: dict[int, list[int]],
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    donor_users = list(users)
    rng.shuffle(donor_users)
    bundles = {
        user: (
            list(rec_items.get(user, [])),
            list(src_items.get(user, [])),
            list(query_items.get(user, [])),
        )
        for user in donor_users
    }

    def fit_to_length(values: list[Any], target_len: int, fallback: list[Any]) -> list[Any]:
        if target_len <= 0:
            return []
        if not values:
            return list(fallback[:target_len])
        if len(values) >= target_len:
            return list(values[:target_len])
        repeats = (target_len + len(values) - 1) // len(values)
        return list((values * repeats)[:target_len])

    for target, donor in zip(users, donor_users):
        donor_rec, donor_src, donor_query = bundles[donor]
        # Preserve target timestamps/counts so official lag-time embeddings stay
        # in range; shuffle only the historical content.
        rec_items[target] = fit_to_length(donor_rec, len(rec_times.get(target, [])), rec_items.get(target, []))
        src_items[target] = fit_to_length(donor_src, len(src_times.get(target, [])), src_items.get(target, []))
        query_items[target] = fit_to_length(donor_query, len(query_times.get(target, [])), query_items.get(target, []))


def _shuffle_history_order(
    users: list[int],
    rec_items: dict[int, list[int]],
    src_items: dict[int, list[int]],
    query_items: dict[int, list[list[int]]],
    seed: int,
) -> None:
    """Shuffle within-user historical content while preserving timestamps.

    This falsifier keeps the target user's event counts and time positions
    fixed. It only breaks the alignment between historical content and its
    original temporal order within each channel.
    """

    rng = np.random.default_rng(seed)

    def shuffled(values: list[Any]) -> list[Any]:
        if len(values) <= 1:
            return values
        order = rng.permutation(len(values))
        return [values[int(i)] for i in order]

    for user in users:
        rec_items[user] = shuffled(rec_items.get(user, []))
        src_items[user] = shuffled(src_items.get(user, []))
        query_items[user] = shuffled(query_items.get(user, []))


def _sort_sequences_by_time(
    mapping_items: dict[int, list[Any]],
    mapping_times: dict[int, list[int]],
) -> None:
    for user in list(mapping_times):
        if len(mapping_times.get(user, [])) != len(mapping_items.get(user, [])):
            raise RuntimeError(f"{CONTRACT_ID}_BLOCK: item/time length mismatch for user={user}")
        pairs = sorted(
            zip(mapping_times.get(user, []), mapping_items.get(user, [])),
            key=lambda pair: pair[0],
        )
        mapping_times[user] = [int(ts) for ts, _item in pairs]
        mapping_items[user] = [item for _ts, item in pairs]


def build_registered_bridge_files(
    anchors_path: Path,
    events_path: Path,
    out_dir: Path,
    variant: str,
    seed: int,
    max_query_words: int,
    max_train: int | None,
    max_valid: int | None,
    max_test: int | None,
    split_contract: str = "candidate_q70",
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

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
            query_items[user].append(_stable_word_ids(row.query, query_vocab, max_query_words))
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

    if split_contract == "candidate_q70":
        q60, q70 = candidates["request_time_ms"].quantile([0.60, 0.70]).tolist()
    elif split_contract == "global_q70_then_history":
        q60, q70 = bridge["request_time_ms"].quantile([0.60, 0.70]).tolist()
    else:
        raise RuntimeError(f"{CONTRACT_ID}_BLOCK: unsupported split_contract={split_contract}")
    train = candidates[candidates["request_time_ms"] <= q60]
    valid = candidates[(candidates["request_time_ms"] > q60) & (candidates["request_time_ms"] <= q70)]
    test = candidates[candidates["request_time_ms"] > q70]

    train = _limit_split(train, max_train, seed + 1)
    valid = _limit_split(valid, max_valid, seed + 2)
    test = _limit_split(test, max_test, seed + 3)

    if variant == "label_perm":
        train = _permute_labels(train, seed + 11)
        valid = _permute_labels(valid, seed + 12)

    all_data = pd.concat([train, valid, test], axis=0).sort_values(
        ["user_id", "request_time_ms"], kind="mergesort"
    )
    users = sorted(set(all_data["user_id"].astype(int)))
    if variant == "history_shuffle":
        _shuffle_histories(users, rec_items, rec_times, src_items, src_times, query_items, query_times, seed + 21)
    elif variant == "history_order_shuffle":
        _shuffle_history_order(users, rec_items, src_items, query_items, seed + 31)

    item_ids = sorted(
        item
        for user in users
        for item in rec_items.get(user, []) + src_items.get(user, [])
    )
    user_vocab = {u: i + 1 for i, u in enumerate(users)}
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

    return {
        "variant": variant,
        "split_contract": split_contract,
        "out_dir": str(out_dir),
        "anchors_path": str(anchors_path),
        "events_path": str(events_path),
        "split_quantiles": {"train_valid_q60": q60, "test_q70": q70},
        "split_order": (
            "history_filter_then_candidate_quantiles"
            if split_contract == "candidate_q70"
            else "global_quantiles_then_history_filter"
        ),
        "candidate_history_rich": int(len(candidates)),
        "selected": {"train": len(train), "valid": len(valid), "test": len(test), "all_data": len(all_data)},
        "label_positive": {
            "train": int(train["label"].sum()),
            "valid": int(valid["label"].sum()),
            "test": int(test["label"].sum()),
        },
        "users": len(users),
        "item_vocab_size": len(item_vocab) + 1,
        "word_vocab_size": len(query_vocab) + 2,
        "files": {p.name: _digest(p) for p in sorted(out_dir.iterdir()) if p.is_file()},
    }


def configure_official(official_root: Path, data_dir: Path, session_len: int, max_reco_len: int, max_search_len: int, max_query_len: int, max_word_len: int) -> tuple[Any, Any]:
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
    const.ours_max_reco_len = max_reco_len
    const.ours_max_search_len = max_search_len
    const.ours_max_query_len = max_query_len
    const.ours_max_word_len = max_word_len
    const.max_seq_len_search = max_search_len
    const.ours_lag_time_vocab = 1440 + 1
    return importlib.import_module("dataset.dataset_ours_THP"), importlib.import_module("models.NHP_OAM")


def _to_device(batch: list[torch.Tensor], device: str) -> list[torch.Tensor]:
    return [x.to(device) if hasattr(x, "to") else x for x in batch]


def _scores(model: Any, loader: DataLoader, device: str) -> dict[str, Any]:
    labels: list[float] = []
    scores: list[float] = []
    users: list[int] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = _to_device(list(batch), device)
            output = model.infer_(
                batch[0], batch[1], batch[2], batch[3], batch[4], batch[5],
                batch[6], batch[7], batch[8], batch[9], batch[11],
            ).detach().cpu().numpy().reshape(-1)
            if not np.isfinite(output).all():
                raise RuntimeError(f"{CONTRACT_ID}_BLOCK: model produced non-finite inference scores")
            scores.extend(float(x) for x in output)
            batch_labels = batch[10].detach().cpu().numpy().reshape(-1)
            if not np.isfinite(batch_labels).all():
                raise RuntimeError(f"{CONTRACT_ID}_BLOCK: data loader produced non-finite labels")
            labels.extend(float(x) for x in batch_labels)
            users.extend(int(x) for x in batch[7].detach().cpu().numpy().reshape(-1))
    return {"labels": labels, "scores": scores, "users": users}


def score_frame_for_split(data_dir: Path, split: str, block: dict[str, Any]) -> pd.DataFrame:
    """Bind model scores back to the registered split rows.

    The official dataset returns the mapped user embedding id.  For clustered
    confidence intervals and paired deltas we need the original Qilin user id
    from the registered split CSV, especially for controls that collapse user
    embeddings.
    """

    split_path = data_dir / f"{split}.csv"
    frame = pd.read_csv(split_path)
    labels = np.asarray(block["labels"], dtype=np.int64)
    scores = np.asarray(block["scores"], dtype=np.float64)
    model_users = np.asarray(block["users"], dtype=np.int64)
    if len(frame) != len(labels):
        raise RuntimeError(
            f"{CONTRACT_ID}_BLOCK: score/split length mismatch for {split}: "
            f"scores={len(labels)} rows={len(frame)}"
        )
    split_labels = frame["label"].astype("int64").to_numpy()
    if not np.array_equal(split_labels, labels):
        raise RuntimeError(f"{CONTRACT_ID}_BLOCK: score/split label mismatch for {split}")
    out = frame[["user_id", "request_time_ms", "label"]].copy()
    out.insert(0, "row_id", np.arange(len(out), dtype=np.int64))
    out["score"] = scores
    out["model_user_id"] = model_users
    return out


def attach_raw_users(data_dir: Path, split: str, block: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    score_frame = score_frame_for_split(data_dir, split, block)
    out = dict(block)
    out["users"] = score_frame["user_id"].astype("int64").tolist()
    return out, score_frame


def score_output_dir(args: argparse.Namespace, data_dir: Path) -> Path | None:
    root = getattr(args, "score_output_root", None)
    if root is None:
        return None
    root = Path(root)
    return root if root.name == data_dir.name else root / data_dir.name


def write_score_exports(args: argparse.Namespace, data_dir: Path, frames: dict[str, pd.DataFrame]) -> dict[str, str]:
    out_dir = score_output_dir(args, data_dir)
    if out_dir is None:
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for split, frame in frames.items():
        path = out_dir / f"{split}_scores.csv"
        frame.to_csv(path, index=False)
        files[split] = str(path)
    return files


def average_precision(labels: list[float], scores: list[float]) -> float | None:
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    positives = float(y.sum())
    if positives <= 0:
        return None
    if not np.isfinite(s).all():
        raise RuntimeError(f"{CONTRACT_ID}_BLOCK: average precision received non-finite scores")
    return float(average_precision_score(y, s))


def roc_auc(labels: list[float], scores: list[float]) -> float | None:
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    if not np.isfinite(s).all():
        raise RuntimeError(f"{CONTRACT_ID}_BLOCK: AUC received non-finite scores")
    return float(roc_auc_score(y, s))


def lift_at(labels: list[float], scores: list[float], pct: float) -> float | None:
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    prevalence = float(y.mean()) if len(y) else 0.0
    if prevalence <= 0:
        return None
    k = max(1, int(math.ceil(len(y) * pct)))
    order = np.argsort(-s, kind="mergesort")[:k]
    return float(y[order].mean() / prevalence)


def metrics(block: dict[str, Any]) -> dict[str, Any]:
    labels = block["labels"]
    scores = block["scores"]
    return {
        "n": len(labels),
        "positive": int(np.asarray(labels).sum()),
        "prevalence": float(np.asarray(labels).mean()) if labels else None,
        "ap": average_precision(labels, scores),
        "auc": roc_auc(labels, scores),
        "lift_at_1pct": lift_at(labels, scores, 0.01),
        "lift_at_3pct": lift_at(labels, scores, 0.03),
        "lift_at_5pct": lift_at(labels, scores, 0.05),
        "score_min": float(np.min(scores)) if scores else None,
        "score_max": float(np.max(scores)) if scores else None,
        "score_std": float(np.std(scores)) if scores else None,
    }


def cluster_bootstrap_ci(block: dict[str, Any], n_boot: int, seed: int) -> dict[str, Any]:
    if n_boot <= 0:
        return {}
    labels = np.asarray(block["labels"], dtype=np.float64)
    scores = np.asarray(block["scores"], dtype=np.float64)
    users = np.asarray(block["users"], dtype=np.int64)
    unique_users = np.unique(users)
    if len(unique_users) <= 1:
        return {}
    rng = np.random.default_rng(seed)
    ap_vals: list[float] = []
    auc_vals: list[float] = []
    for _ in range(n_boot):
        sampled_users = rng.choice(unique_users, size=len(unique_users), replace=True)
        sampled_idx = np.concatenate([np.flatnonzero(users == user) for user in sampled_users])
        ap = average_precision(labels[sampled_idx].tolist(), scores[sampled_idx].tolist())
        auc = roc_auc(labels[sampled_idx].tolist(), scores[sampled_idx].tolist())
        if ap is not None:
            ap_vals.append(ap)
        if auc is not None:
            auc_vals.append(auc)
    return {
        "n_boot": n_boot,
        "ap_ci95": [float(x) for x in np.quantile(ap_vals, [0.025, 0.975])] if ap_vals else None,
        "auc_ci95": [float(x) for x in np.quantile(auc_vals, [0.025, 0.975])] if auc_vals else None,
    }


def run_training(args: argparse.Namespace, data_dir: Path) -> dict[str, Any]:
    ds_mod, model_mod = configure_official(
        args.official_root,
        data_dir,
        args.session_len,
        args.max_reco_len,
        args.max_search_len,
        args.max_query_len,
        args.max_word_len,
    )
    train_ds = ds_mod.MyDataset(str(data_dir / "train.csv"), str(data_dir / "all_data.csv"), session_len=args.session_len)
    valid_ds = ds_mod.MyDataset(str(data_dir / "valid.csv"), str(data_dir / "all_data.csv"), session_len=args.session_len)
    test_ds = ds_mod.MyDataset(str(data_dir / "test.csv"), str(data_dir / "all_data.csv"), session_len=args.session_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, collate_fn=ds_mod.my_collate_fn, num_workers=args.num_workers)
    valid_loader = DataLoader(valid_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=ds_mod.my_collate_fn, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=ds_mod.my_collate_fn, num_workers=args.num_workers)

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

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(args.seed)
    model_args = model_mod.ModelArgs(
        Dense_dim=args.dense_dim,
        item_dim=args.item_dim,
        time_dim=args.time_dim,
        item_num=len(item_vocab) + 2,
        word_num=max_word + 2,
        d_model=args.d_model,
        time_num=1440 + 3,
        user_num=len(user_vocab) + 2,
        user_dim=args.user_dim,
        n_head=args.n_head,
        device=device,
    )
    model = model_mod.NHP_OAM(model_args, alpha=args.alpha).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    trace: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        losses: list[float] = []
        for batch in train_loader:
            batch = _to_device(list(batch), device)
            loss = model.train_(*batch)
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"{CONTRACT_ID}_BLOCK: non-finite training loss")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(float(loss.detach().cpu()))
        valid_scores = _scores(model, valid_loader, device)
        valid_metrics = metrics(valid_scores)
        row = {
            "epoch": epoch,
            "epoch_sec": time.time() - epoch_start,
            "train_loss_mean": float(np.mean(losses)),
            "valid": valid_metrics,
        }
        trace.append(row)
        print(json.dumps({"progress": "epoch_complete", **row}, sort_keys=True), flush=True)
        valid_ap = valid_metrics["ap"]
        if best is None or (valid_ap is not None and valid_ap > best["valid"]["ap"]):
            best = row
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= args.early_stop:
            break

    valid_scores, valid_score_frame = attach_raw_users(data_dir, "valid", _scores(model, valid_loader, device))
    test_scores, test_score_frame = attach_raw_users(data_dir, "test", _scores(model, test_loader, device))
    score_files = write_score_exports(
        args,
        data_dir,
        {"valid": valid_score_frame, "test": test_score_frame},
    )
    return {
        "device": device,
        "official_root": str(args.official_root),
        "official_dataset_class": "NHP_OAM_OAMD.dataset.dataset_ours_THP.MyDataset",
        "official_model_class": "NHP_OAM_OAMD.models.NHP_OAM.NHP_OAM",
        "epochs_requested": args.epochs,
        "epochs_completed": len(trace),
        "trace": trace,
        "best_valid_epoch": best["epoch"] if best else None,
        "valid": metrics(valid_scores),
        "test": metrics(test_scores),
        "test_cluster_bootstrap": cluster_bootstrap_ci(test_scores, args.n_boot, args.seed + 99),
        "score_files": score_files,
    }


def write_report(result: dict[str, Any], path: Path) -> None:
    train = result["training"]
    test = train["test"]
    lines = [
        "# PB-R2S11a NHP-OAM Full Audit",
        "",
        "**Date**: 2026-06-17",
        f"**Status**: `{result['gate']}`",
        f"**Variant**: `{result['variant']}`",
        "",
        "## Scope",
        "",
        "This report is produced by an R2S audit wrapper around the official",
        "NHP-OAM OAMD Dataset/model. It is not a reimplementation and it does not",
        "modify official model internals.",
        "",
        "## Data",
        "",
        f"- Data dir: `{result['bridge']['out_dir']}`",
        f"- Selected rows: `{result['bridge']['selected']}`",
        f"- Positive labels: `{result['bridge']['label_positive']}`",
        f"- Candidate history-rich anchors: `{result['bridge']['candidate_history_rich']}`",
        "",
        "## Test Metrics",
        "",
        f"- AP: `{test['ap']}`",
        f"- AUC: `{test['auc']}`",
        f"- Lift@1%: `{test['lift_at_1pct']}`",
        f"- Lift@3%: `{test['lift_at_3pct']}`",
        f"- Lift@5%: `{test['lift_at_5pct']}`",
        f"- Prevalence: `{test['prevalence']}`",
        "",
        "## Discipline",
        "",
        "Compare this variant against prior/static, rich-state behavior, SASRec,",
        "label-permutation, and history-shuffle controls before making any Paper B",
        "claim.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="actual")
    parser.add_argument("--split-contract", choices=SPLIT_CONTRACTS, default="candidate_q70")
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--official-root", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--max-train", type=int, default=0, help="0 means all registered train rows")
    parser.add_argument("--max-valid", type=int, default=0, help="0 means all registered validation rows")
    parser.add_argument("--max-test", type=int, default=0, help="0 means all registered test rows")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--early-stop", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--session-len", type=int, default=10)
    parser.add_argument("--max-reco-len", type=int, default=20)
    parser.add_argument("--max-search-len", type=int, default=10)
    parser.add_argument("--max-query-len", type=int, default=5)
    parser.add_argument("--max-word-len", type=int, default=6)
    parser.add_argument("--max-query-words", type=int, default=6)
    parser.add_argument("--dense-dim", type=int, default=128)
    parser.add_argument("--item-dim", type=int, default=32)
    parser.add_argument("--time-dim", type=int, default=32)
    parser.add_argument("--user-dim", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--n-head", type=int, default=1)
    parser.add_argument("--n-boot", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument("--score-output-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="check paths and print planned outputs only")
    args = parser.parse_args()

    if args.dry_run:
        payload = {
            "status": "PB_R2S11A_FULL_WRAPPER_DRY_RUN_PASS",
            "contract": CONTRACT_ID,
            "variant": args.variant,
            "split_contract": args.split_contract,
            "anchors_exists": args.anchors.exists(),
            "events_exists": args.events.exists(),
            "official_root_exists": args.official_root.exists(),
            "planned_out_dir": str(args.out_root / args.variant),
            "planned_result_json": str(args.report_root / f"PB_R2S11A_NHP_OAM_FULL_AUDIT_{args.variant}.json"),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    enforce_contract_gate(args)
    out_dir = args.out_root / args.variant
    bridge = build_registered_bridge_files(
        anchors_path=args.anchors,
        events_path=args.events,
        out_dir=out_dir,
        variant=args.variant,
        seed=args.seed,
        max_query_words=args.max_query_words,
        max_train=args.max_train or None,
        max_valid=args.max_valid or None,
        max_test=args.max_test or None,
        split_contract=args.split_contract,
    )
    training = run_training(args, out_dir)
    result = {
        "gate": "PB_R2S11A_NHP_OAM_FULL_AUDIT_RUN_COMPLETE",
        "contract": CONTRACT_ID,
        "variant": args.variant,
        "bridge": bridge,
        "training": training,
    }
    args.report_root.mkdir(parents=True, exist_ok=True)
    result_json = args.report_root / f"PB_R2S11A_NHP_OAM_FULL_AUDIT_{args.variant}.json"
    result_md = args.report_root / f"PB_R2S11A_NHP_OAM_FULL_AUDIT_{args.variant}.md"
    result_json.write_text(json.dumps(result, indent=2, sort_keys=True))
    write_report(result, result_md)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
