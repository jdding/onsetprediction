#!/usr/bin/env python3
"""PB-R2S15B: NHP-OAM hardening variants for WSDM risk closure.

This runner keeps the official NHP-OAM model but builds hardened bridge inputs
for the exact QILIN_NHP_HISTORY_RICH_TEST population fixed by
PAPER_B_DATA_SPEC_20260618. It is intended for AutoDL GPU execution after local
smoke and independent code review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from run_pb_r2s11_nhp_oam_bridge_smoke import DEFAULT_ANCHORS, DEFAULT_EVENTS, DEFAULT_OFFICIAL
from run_pb_r2s11_nhp_oam_full_audit import (
    SPLIT_CONTRACTS,
    build_registered_bridge_files,
    run_training,
    write_report as write_training_report,
)


PROJECT = Path(__file__).resolve().parents[1]
CONTRACT_ID = "PB_R2S15B_NHP_OAM_HARDENING"
SOURCE_LOCALIZATION_CONTRACT_ID = "PB_R2S15C_NHP_OAM_SOURCE_LOCALIZATION"
PRIOR_LABEL_CONTENT_CROSS_CONTRACT_ID = "PB_R2S28_PRIOR_LABEL_CONTENT_CROSS"
DATA_SPEC_ID = "PB_WSDM2027_GLOBAL_Q70_COHORT_SPEC_20260710"
assert SOURCE_LOCALIZATION_CONTRACT_ID == "PB_R2S15C_NHP_OAM_SOURCE_LOCALIZATION", "PB_R2S15C_NHP_OAM_SOURCE_LOCALIZATION_BLOCK"
assert (
    PRIOR_LABEL_CONTENT_CROSS_CONTRACT_ID == "PB_R2S28_PRIOR_LABEL_CONTENT_CROSS"
), "PB_R2S28_PRIOR_LABEL_CONTENT_CROSS_BLOCK"
DEFAULT_DATA_SPEC = PROJECT / "PAPER_B_DATA_SPEC_20260618.json"
DEFAULT_OUT_ROOT = PROJECT / "data/processed/pb_r2s15_nhp_oam_hardening"
DEFAULT_REPORT_ROOT = PROJECT / "reports/pb_r2s15_nhp_oam_hardening"
SCORE_EXPORT_KEY_COLS = ("user_id", "request_time_ms", "label")
SOURCE_LOCALIZATION_VARIANTS = (
    "no_time_channel",
    "count_position_only",
    "time_only_no_content",
    "horizon_blind_time_no_content",
    "no_user_id",
)
PRIOR_LABEL_CONTENT_CROSS_VARIANTS = (
    "count_position_only_no_session_label",
    "count_position_only_observed_only_session_label",
    "time_only_no_content_no_session_label",
    "time_only_no_content_observed_only_session_label",
    "horizon_blind_time_no_content_no_session_label",
    "horizon_blind_time_no_content_observed_only_session_label",
)
VARIANTS = (
    "actual_repro",
    "strict_label_perm_all_data",
    "no_session_label",
    "observed_only_session_label",
    "relative_time_only",
    *SOURCE_LOCALIZATION_VARIANTS,
    *PRIOR_LABEL_CONTENT_CROSS_VARIANTS,
)


def hard_fail(message: str) -> None:
    raise RuntimeError("PB_R2S15B_NHP_OAM_HARDENING_BLOCK: " + message)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        hard_fail(f"missing JSON: {path}")
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data_spec(path: Path, expected_spec_id: str) -> dict[str, Any]:
    spec = load_json(path)
    if spec.get("spec_id") != expected_spec_id:
        hard_fail(f"unexpected data spec id: {spec.get('spec_id')}")
    return spec


def read_csvs(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(data_dir / f"{name}.csv") for name in ("train", "valid", "test", "all_data")}


def write_csvs(data_dir: Path, frames: dict[str, pd.DataFrame]) -> None:
    for name, frame in frames.items():
        frame.to_csv(data_dir / f"{name}.csv", index=False)


def permute_labels(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = frame.copy()
    rng = np.random.default_rng(seed)
    out["label"] = rng.permutation(out["label"].to_numpy())
    return out


def add_observable_time(data_dir: Path, anchors_path: Path) -> None:
    frames = read_csvs(data_dir)
    anchors = pd.read_parquet(
        anchors_path,
        columns=["user_idx", "begin_time", "time_to_next_search", "label_next_search"],
    ).rename(columns={"user_idx": "user_id", "begin_time": "anchor_time_s"})
    anchors["request_time_ms"] = (anchors["anchor_time_s"].astype(float) * 1000).astype("int64")
    max_horizon_ms = int(float(anchors["time_to_next_search"].dropna().max()) * 1000)
    meta = anchors[["user_id", "request_time_ms", "time_to_next_search", "label_next_search"]].copy()
    all_data = frames["all_data"].merge(meta, on=["user_id", "request_time_ms"], how="left")
    if all_data["label_next_search"].isna().any():
        hard_fail("missing observable-time metadata after join")
    positive_delay_ms = (all_data["time_to_next_search"].fillna(0).astype(float) * 1000).astype("int64")
    negative_delay_ms = pd.Series(max_horizon_ms, index=all_data.index, dtype="int64")
    delay_ms = np.where(all_data["label"].astype(int).to_numpy() == 1, positive_delay_ms, negative_delay_ms)
    all_data["observable_time_ms"] = all_data["request_time_ms"].astype("int64") + delay_ms
    frames["all_data"] = all_data[
        ["user_id", "request_time_ms", "label", "rec_pos", "src_pos", "query_pos", "observable_time_ms"]
    ]
    write_csvs(data_dir, frames)


def set_all_data_labels(data_dir: Path, value: int) -> None:
    frames = read_csvs(data_dir)
    frames["all_data"]["label"] = int(value)
    write_csvs(data_dir, frames)


def strict_permute_all_data(data_dir: Path, seed: int) -> None:
    frames = read_csvs(data_dir)
    frames["train"] = permute_labels(frames["train"], seed + 101)
    frames["valid"] = permute_labels(frames["valid"], seed + 102)
    frames["all_data"] = permute_labels(frames["all_data"], seed + 103)
    write_csvs(data_dir, frames)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as fh:
        return pickle.load(fh)


def dump_pickle(path: Path, value: Any) -> None:
    with path.open("wb") as fh:
        pickle.dump(value, fh)


def make_relative_time_only(data_dir: Path) -> None:
    frames = read_csvs(data_dir)
    rec_seq = load_pickle(data_dir / "rec_sequence.pickle")
    src_seq = load_pickle(data_dir / "src_sequence.pickle")
    query_seq = load_pickle(data_dir / "query_sequence.pickle")
    origins: dict[int, int] = {}

    def observe(user: int, times: list[int]) -> None:
        if not times:
            return
        current = origins.get(user)
        min_time = int(min(times))
        origins[user] = min_time if current is None else min(current, min_time)

    for frame in frames.values():
        for user, group in frame.groupby("user_id", sort=False):
            observe(int(user), group["request_time_ms"].astype("int64").tolist())
    for seq in (rec_seq, src_seq, query_seq):
        for user, (_items, times) in seq.items():
            observe(int(user), [int(x) for x in times])

    def rel(user: int, time_ms: int) -> int:
        return int(time_ms) - origins[int(user)] + 1000

    for key, frame in frames.items():
        out = frame.copy()
        out["request_time_ms"] = [rel(int(u), int(t)) for u, t in zip(out["user_id"], out["request_time_ms"])]
        if "observable_time_ms" in out.columns:
            out["observable_time_ms"] = [rel(int(u), int(t)) for u, t in zip(out["user_id"], out["observable_time_ms"])]
        frames[key] = out

    def rel_seq(seq: dict[int, tuple[list[Any], list[int]]]) -> dict[int, tuple[list[Any], list[int]]]:
        out = {}
        for user, (items, times) in seq.items():
            out[int(user)] = (items, [rel(int(user), int(t)) for t in times])
        return out

    write_csvs(data_dir, frames)
    dump_pickle(data_dir / "rec_sequence.pickle", rel_seq(rec_seq))
    dump_pickle(data_dir / "src_sequence.pickle", rel_seq(src_seq))
    dump_pickle(data_dir / "query_sequence.pickle", rel_seq(query_seq))


def make_horizon_blind_relative_time(data_dir: Path) -> None:
    """Remove absolute timestamp magnitude while preserving pre-anchor gaps.

    Each anchor/session time is rewritten as an offset from the user's earliest
    registered event or anchor in the bridge files.  This keeps observable
    inter-event timing before the anchor but removes calendar magnitude and any
    absolute horizon position from the official NHP-OAM time channel.
    """

    frames = read_csvs(data_dir)
    rec_seq = load_pickle(data_dir / "rec_sequence.pickle")
    src_seq = load_pickle(data_dir / "src_sequence.pickle")
    query_seq = load_pickle(data_dir / "query_sequence.pickle")
    origins: dict[int, int] = {}

    def observe(user: int, times: list[int]) -> None:
        if not times:
            return
        min_time = int(min(times))
        current = origins.get(int(user))
        origins[int(user)] = min_time if current is None else min(current, min_time)

    for frame in frames.values():
        for user, group in frame.groupby("user_id", sort=False):
            observe(int(user), group["request_time_ms"].astype("int64").tolist())
    for seq in (rec_seq, src_seq, query_seq):
        for user, (_items, times) in seq.items():
            observe(int(user), [int(x) for x in times])

    def rel(user: int, time_ms: int) -> int:
        return int(time_ms) - origins[int(user)] + 1000

    for key, frame in frames.items():
        out = frame.copy()
        out["request_time_ms"] = [rel(int(u), int(t)) for u, t in zip(out["user_id"], out["request_time_ms"])]
        if "observable_time_ms" in out.columns:
            out["observable_time_ms"] = [rel(int(u), int(t)) for u, t in zip(out["user_id"], out["observable_time_ms"])]
        frames[key] = out

    def rel_seq(seq: dict[int, tuple[list[Any], list[int]]]) -> dict[int, tuple[list[Any], list[int]]]:
        out = {}
        for user, (items, times) in seq.items():
            out[int(user)] = (items, [rel(int(user), int(t)) for t in times])
        return out

    write_csvs(data_dir, frames)
    dump_pickle(data_dir / "rec_sequence.pickle", rel_seq(rec_seq))
    dump_pickle(data_dir / "src_sequence.pickle", rel_seq(src_seq))
    dump_pickle(data_dir / "query_sequence.pickle", rel_seq(query_seq))


def make_rank_time_channel(data_dir: Path) -> None:
    """Preserve order and counts while removing absolute/interval timestamps."""

    frames = read_csvs(data_dir)
    rec_seq = load_pickle(data_dir / "rec_sequence.pickle")
    src_seq = load_pickle(data_dir / "src_sequence.pickle")
    query_seq = load_pickle(data_dir / "query_sequence.pickle")

    max_seq_len: dict[int, int] = {}
    for seq in (rec_seq, src_seq, query_seq):
        for user, (_items, times) in seq.items():
            max_seq_len[int(user)] = max(max_seq_len.get(int(user), 0), len(times))

    all_data = frames["all_data"].copy()
    mapping: dict[tuple[int, int], int] = {}
    original_times_by_user: dict[int, list[int]] = {}
    rank_times_by_user: dict[int, list[int]] = {}
    for user, group in all_data.sort_values("request_time_ms", kind="mergesort").groupby("user_id", sort=False):
        base = max_seq_len.get(int(user), 0) + 10
        seen_times = []
        for original_time in group["request_time_ms"].astype("int64").tolist():
            if seen_times and original_time == seen_times[-1]:
                rank = len(seen_times)
            else:
                seen_times.append(int(original_time))
                rank = len(seen_times)
            mapping[(int(user), int(original_time))] = int((base + rank) * 60000)
        original_times_by_user[int(user)] = [int(t) for t in seen_times]
        rank_times_by_user[int(user)] = [mapping[(int(user), int(t))] for t in seen_times]

    def observable_rank_time(user: int, observable_time_ms: int) -> int:
        """Map original observability time to the first visible rank-time slot."""

        original_times = original_times_by_user.get(int(user), [])
        rank_times = rank_times_by_user.get(int(user), [])
        if not original_times or not rank_times:
            return int(observable_time_ms)
        insert_at = int(np.searchsorted(np.asarray(original_times, dtype=np.int64), int(observable_time_ms), side="left"))
        if insert_at >= len(rank_times):
            return int(rank_times[-1] + 60000)
        return int(rank_times[insert_at])

    for key, frame in frames.items():
        out = frame.copy()
        original_request_times = out["request_time_ms"].astype("int64").to_numpy()
        out["request_time_ms"] = [
            mapping[(int(user), int(time_ms))]
            for user, time_ms in zip(out["user_id"], out["request_time_ms"])
        ]
        if "observable_time_ms" in out.columns:
            out["observable_time_ms"] = [
                observable_rank_time(int(user), int(observable_time))
                for user, observable_time in zip(out["user_id"], out["observable_time_ms"])
            ]
            if bool((out["observable_time_ms"].astype("int64").to_numpy() < out["request_time_ms"].astype("int64").to_numpy()).any()):
                hard_fail("rank-time observable_time_ms moved before its source request_time_ms")
            if len(original_request_times) != len(out):
                hard_fail("rank-time original request-time accounting mismatch")
        frames[key] = out

    def rank_seq(seq: dict[int, tuple[list[Any], list[int]]]) -> dict[int, tuple[list[Any], list[int]]]:
        out = {}
        for user, (items, times) in seq.items():
            out[int(user)] = (items, [int((idx + 1) * 60000) for idx in range(len(times))])
        return out

    write_csvs(data_dir, frames)
    dump_pickle(data_dir / "rec_sequence.pickle", rank_seq(rec_seq))
    dump_pickle(data_dir / "src_sequence.pickle", rank_seq(src_seq))
    dump_pickle(data_dir / "query_sequence.pickle", rank_seq(query_seq))


def replace_history_content_with_constants(data_dir: Path) -> None:
    """Remove item/query identity while preserving counts, masks, and timing."""

    rec_seq = load_pickle(data_dir / "rec_sequence.pickle")
    src_seq = load_pickle(data_dir / "src_sequence.pickle")
    query_seq = load_pickle(data_dir / "query_sequence.pickle")

    def constant_items(seq: dict[int, tuple[list[Any], list[int]]]) -> dict[int, tuple[list[int], list[int]]]:
        return {int(user): ([1 for _item in items], [int(t) for t in times]) for user, (items, times) in seq.items()}

    def constant_queries(seq: dict[int, tuple[list[list[int]], list[int]]]) -> dict[int, tuple[list[list[int]], list[int]]]:
        out = {}
        for user, (queries, times) in seq.items():
            out[int(user)] = ([[1 for _tok in query] or [1] for query in queries], [int(t) for t in times])
        return out

    dump_pickle(data_dir / "rec_sequence.pickle", constant_items(rec_seq))
    dump_pickle(data_dir / "src_sequence.pickle", constant_items(src_seq))
    dump_pickle(data_dir / "query_sequence.pickle", constant_queries(query_seq))
    dump_pickle(data_dir / "item2id.pkl", {1: 1})


def collapse_user_identity(data_dir: Path) -> None:
    """Keep per-user histories separate but map every row to one user embedding."""

    user_vocab = load_pickle(data_dir / "user2id.pkl")
    dump_pickle(data_dir / "user2id.pkl", {int(user): 1 for user in user_vocab})


def decompose_cross_variant(variant: str) -> tuple[str, str] | None:
    for label_mode in ("no_session_label", "observed_only_session_label"):
        suffix = f"_{label_mode}"
        if variant.endswith(suffix):
            content_mode = variant[: -len(suffix)]
            if content_mode in {"count_position_only", "time_only_no_content", "horizon_blind_time_no_content"}:
                return content_mode, label_mode
    return None


def apply_prior_label_mode(args: argparse.Namespace, data_dir: Path, label_mode: str, official_root: Path) -> Path:
    if label_mode == "no_session_label":
        set_all_data_labels(data_dir, -1)
        return official_root
    if label_mode == "observed_only_session_label":
        add_observable_time(data_dir, args.anchors)
        patch_root = args.out_root / f"_official_observed_only_patch_{args.variant}"
        return patch_observed_only_official(args.official_root, patch_root)
    hard_fail(f"unsupported prior label mode={label_mode}")


def apply_content_state_mode(data_dir: Path, content_mode: str) -> None:
    if content_mode == "count_position_only":
        make_rank_time_channel(data_dir)
        replace_history_content_with_constants(data_dir)
    elif content_mode == "time_only_no_content":
        replace_history_content_with_constants(data_dir)
    elif content_mode == "horizon_blind_time_no_content":
        make_horizon_blind_relative_time(data_dir)
        replace_history_content_with_constants(data_dir)
    else:
        hard_fail(f"unsupported content/state mode={content_mode}")


def patch_observed_only_official(official_root: Path, patch_root: Path) -> Path:
    if patch_root.exists():
        shutil.rmtree(patch_root)
    shutil.copytree(official_root, patch_root)
    dataset_path = patch_root / "dataset/dataset_ours_THP.py"
    text = dataset_path.read_text()
    old = "session_label = [label + 1 for label in filtered_df['label'].values.tolist()]  # 获取所有的 session_label，需要 padding 所以所有 label 都需要+1"
    new = """if 'observable_time_ms' not in filtered_df.columns:
            raise RuntimeError('PB_R2S15B_OBSERVED_ONLY_BLOCK: missing observable_time_ms')
        session_label = [
            int(label) + 1 if float(observable_time) <= float(time) else 0
            for label, observable_time in zip(
                filtered_df['label'].values.tolist(),
                filtered_df['observable_time_ms'].values.tolist(),
            )
        ]  # PB-R2S15B observed-only prior labels; 0 means unobserved/padding"""
    if old not in text:
        hard_fail("official Dataset patch anchor not found")
    dataset_path.write_text(text.replace(old, new))
    return patch_root


def inspect_bridge(data_dir: Path) -> dict[str, Any]:
    frames = read_csvs(data_dir)
    item_vocab = load_pickle(data_dir / "item2id.pkl")
    user_vocab = load_pickle(data_dir / "user2id.pkl")
    rec_seq = load_pickle(data_dir / "rec_sequence.pickle")
    src_seq = load_pickle(data_dir / "src_sequence.pickle")
    query_seq = load_pickle(data_dir / "query_sequence.pickle")

    all_times: list[int] = []
    for seq in (rec_seq, src_seq, query_seq):
        for _items, times in seq.values():
            all_times.extend(int(t) for t in times)
    all_times.extend(int(t) for frame in frames.values() for t in frame["request_time_ms"].astype("int64").tolist())

    def unique_items(seq: dict[int, tuple[list[Any], list[int]]]) -> int:
        return len({item for items, _times in seq.values() for item in items})

    unique_query_tokens = len({tok for queries, _times in query_seq.values() for query in queries for tok in query})
    out: dict[str, Any] = {
        "selected": {name: int(len(frame)) for name, frame in frames.items()},
        "positives": {name: int(frame["label"].sum()) for name, frame in frames.items() if name != "all_data"},
        "all_data_label_min": int(frames["all_data"]["label"].min()),
        "all_data_label_max": int(frames["all_data"]["label"].max()),
        "has_observable_time_ms": bool("observable_time_ms" in frames["all_data"].columns),
        "item_vocab_size": int(len(item_vocab)),
        "user_vocab_size": int(len(user_vocab)),
        "user_embedding_ids": int(len(set(int(v) for v in user_vocab.values()))),
        "unique_rec_items": unique_items(rec_seq),
        "unique_src_items": unique_items(src_seq),
        "unique_query_tokens": unique_query_tokens,
        "time_min_ms": int(min(all_times)) if all_times else None,
        "time_max_ms": int(max(all_times)) if all_times else None,
        "unique_time_values": int(len(set(all_times))),
    }
    test = frames["test"]
    out["test_rows"] = int(len(test))
    out["test_positives"] = int(test["label"].sum())
    return out


def canonical_score_keys(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Keep unmodified anchor keys for score exports after time-channel edits."""

    keys: dict[str, pd.DataFrame] = {}
    for split in ("valid", "test"):
        path = data_dir / f"{split}.csv"
        frame = pd.read_csv(path, usecols=list(SCORE_EXPORT_KEY_COLS)).reset_index(drop=True)
        keys[split] = frame
    return keys


def repair_score_export_keys(
    training: dict[str, Any],
    canonical_keys: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Restore canonical anchor keys in exported score files without touching scores.

    R2S15 source-localization variants may rewrite the official NHP-OAM time
    channel before training.  Those transformed times are valid model inputs,
    but exported score files must retain the original Qilin anchor keys so
    downstream paired CIs and same-endpoint joins compare the same rows.
    """

    score_files = training.get("score_files") or {}
    repairs: dict[str, Any] = {}
    for split, path_text in score_files.items():
        if split not in canonical_keys:
            continue
        path = Path(path_text)
        if not path.exists():
            hard_fail(f"score export missing for canonical-key repair: {path}")
        frame = pd.read_csv(path)
        keys = canonical_keys[split]
        if len(frame) != len(keys):
            hard_fail(
                f"score export length mismatch before key repair for {split}: "
                f"score_rows={len(frame)} canonical_rows={len(keys)}"
            )
        if "row_id" in frame.columns:
            expected_row_id = np.arange(len(frame), dtype=np.int64)
            row_id = frame["row_id"].astype("int64").to_numpy()
            if not np.array_equal(row_id, expected_row_id):
                hard_fail(f"score export row_id mismatch before key repair for {split}")

        before_user_mismatch = int((frame["user_id"].astype("int64") != keys["user_id"].astype("int64")).sum())
        before_time_mismatch = int(
            (frame["request_time_ms"].astype("int64") != keys["request_time_ms"].astype("int64")).sum()
        )
        label_mismatch = int((frame["label"].astype("int64") != keys["label"].astype("int64")).sum())
        frame["user_id"] = keys["user_id"].astype("int64").to_numpy()
        frame["request_time_ms"] = keys["request_time_ms"].astype("int64").to_numpy()
        frame.to_csv(path, index=False)
        repairs[split] = {
            "path": str(path),
            "rows": int(len(frame)),
            "user_id_mismatch_before": before_user_mismatch,
            "request_time_ms_mismatch_before": before_time_mismatch,
            "label_mismatch_preserved": label_mismatch,
        }
    training["score_export_canonical_key_repair"] = repairs
    return repairs


def is_capped_smoke(args: argparse.Namespace) -> bool:
    return bool(args.max_train or args.max_valid or args.max_test)


def assert_data_spec(data_spec: dict[str, Any], bridge: dict[str, Any], args: argparse.Namespace) -> str:
    audit = bridge["hardening_audit"]
    expected = data_spec["required_closure_gates"]["PB-R2S15B"]
    population = data_spec["populations"][expected["population"]]
    if is_capped_smoke(args):
        if audit["test_rows"] > int(population["rows"]):
            hard_fail(f"DATA_SPEC_BLOCK: capped test_rows={audit['test_rows']} exceeds {population['rows']}")
        if audit["test_positives"] > int(population["positives"]):
            hard_fail(
                f"DATA_SPEC_BLOCK: capped test_positives={audit['test_positives']} exceeds {population['positives']}"
            )
        return "PB_R2S15B_CAPPED_SMOKE_POPULATION"
    if audit["test_rows"] != int(population["rows"]):
        hard_fail(f"DATA_SPEC_BLOCK: test_rows={audit['test_rows']} expected={population['rows']}")
    if audit["test_positives"] != int(population["positives"]):
        hard_fail(f"DATA_SPEC_BLOCK: test_positives={audit['test_positives']} expected={population['positives']}")
    if args.split_contract == "global_q70_then_history":
        split_populations = {
            "train": "QILIN_NHP_GLOBAL_Q70_HISTORY_RICH_TRAIN",
            "valid": "QILIN_NHP_GLOBAL_Q70_HISTORY_RICH_VALID",
            "test": "QILIN_NHP_GLOBAL_Q70_HISTORY_RICH_TEST",
        }
        for split, population_id in split_populations.items():
            split_population = data_spec["populations"][population_id]
            actual_rows = int(audit["selected"][split])
            actual_positives = int(audit["positives"][split])
            if actual_rows != int(split_population["rows"]):
                hard_fail(
                    f"DATA_SPEC_BLOCK: {split}_rows={actual_rows} expected={split_population['rows']}"
                )
            if actual_positives != int(split_population["positives"]):
                hard_fail(
                    f"DATA_SPEC_BLOCK: {split}_positives={actual_positives} "
                    f"expected={split_population['positives']}"
                )
        split_spec = data_spec["split_contract"]
        expected_q60 = int(split_spec["global_q60_request_time_ms"])
        expected_q70 = int(split_spec["global_q70_request_time_ms"])
        actual_q60 = int(round(float(bridge["split_quantiles"]["train_valid_q60"])))
        actual_q70 = int(round(float(bridge["split_quantiles"]["test_q70"])))
        if (actual_q60, actual_q70) != (expected_q60, expected_q70):
            hard_fail(
                f"DATA_SPEC_BLOCK: split cutoffs={(actual_q60, actual_q70)} "
                f"expected={(expected_q60, expected_q70)}"
            )
        raw = data_spec["raw_provenance"]
        hash_checks = {
            "QILIN_ANCHORS_RAW": sha256_file(args.anchors),
            "QILIN_EVENTS_RAW": sha256_file(args.events),
        }
        for source_id, actual_hash in hash_checks.items():
            expected_hash = raw[source_id]["sha256"]
            if actual_hash != expected_hash:
                hard_fail(
                    f"DATA_SPEC_BLOCK: {source_id} sha256={actual_hash} expected={expected_hash}"
                )
    return expected["population"]


def build_variant_data(args: argparse.Namespace, data_dir: Path) -> tuple[dict[str, Any], Path, dict[str, pd.DataFrame]]:
    variant = args.variant
    bridge = build_registered_bridge_files(
        anchors_path=args.anchors,
        events_path=args.events,
        out_dir=data_dir,
        variant="actual",
        seed=args.seed,
        max_query_words=args.max_query_words,
        max_train=args.max_train or None,
        max_valid=args.max_valid or None,
        max_test=args.max_test or None,
        split_contract=args.split_contract,
    )
    canonical_keys = canonical_score_keys(data_dir)
    official_root = args.official_root
    cross = decompose_cross_variant(variant)
    if cross is not None:
        content_mode, label_mode = cross
        official_root = apply_prior_label_mode(args, data_dir, label_mode, official_root)
        apply_content_state_mode(data_dir, content_mode)
    elif variant == "strict_label_perm_all_data":
        strict_permute_all_data(data_dir, args.seed)
    elif variant == "no_session_label":
        set_all_data_labels(data_dir, -1)
    elif variant == "observed_only_session_label":
        add_observable_time(data_dir, args.anchors)
        official_root = patch_observed_only_official(
            args.official_root,
            args.out_root / f"_official_observed_only_patch_{variant}",
        )
    elif variant == "relative_time_only":
        make_relative_time_only(data_dir)
    elif variant == "no_time_channel":
        make_rank_time_channel(data_dir)
    elif variant == "count_position_only":
        make_rank_time_channel(data_dir)
        replace_history_content_with_constants(data_dir)
    elif variant == "time_only_no_content":
        replace_history_content_with_constants(data_dir)
    elif variant == "horizon_blind_time_no_content":
        make_horizon_blind_relative_time(data_dir)
        replace_history_content_with_constants(data_dir)
    elif variant == "no_user_id":
        collapse_user_identity(data_dir)
    elif variant != "actual_repro":
        hard_fail(f"unsupported variant={variant}")
    audit = inspect_bridge(data_dir)
    bridge["hardening_audit"] = audit
    bridge["variant_requested"] = variant
    if cross is not None:
        bridge["pb_r2s28_cross"] = {
            "content_state_mode": cross[0],
            "prior_label_mode": cross[1],
            "observed_label_cutoff": (
                "official session labels are nonzero only when observable_time_ms <= current request_time_ms"
                if cross[1] == "observed_only_session_label"
                else "official prior labels removed by setting all_data.label=-1"
            ),
        }
    return bridge, official_root, canonical_keys


def write_hardening_report(result: dict[str, Any], path: Path) -> None:
    bridge = result["bridge"]
    lines = [
        "# PB-R2S15B NHP-OAM Hardening",
        "",
        "**Date**: 2026-06-18",
        f"**Status**: `{result['gate']}`",
        f"**Variant**: `{result['variant']}`",
        f"**Population**: `{result['population_id']}`",
        "",
        "## Data Gate",
        "",
        f"- Selected rows: `{bridge['hardening_audit']['selected']}`",
        f"- Test positives: `{bridge['hardening_audit']['test_positives']}`",
        f"- All-data label min/max: `{bridge['hardening_audit']['all_data_label_min']}` / `{bridge['hardening_audit']['all_data_label_max']}`",
        f"- Has observable_time_ms: `{bridge['hardening_audit']['has_observable_time_ms']}`",
        "",
    ]
    if "training" in result:
        test = result["training"]["test"]
        lines.extend(
            [
                "## Test Metrics",
                "",
                f"- AP: `{test['ap']}`",
                f"- AUC: `{test['auc']}`",
                f"- Prevalence: `{test['prevalence']}`",
            ]
        )
    else:
        lines.extend(["## Training", "", "Data-only mode; training was not run."])
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--split-contract", choices=SPLIT_CONTRACTS, default="global_q70_then_history")
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--official-root", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--data-spec", type=Path, default=DEFAULT_DATA_SPEC)
    parser.add_argument("--expected-data-spec-id", default=DATA_SPEC_ID)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-valid", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=0)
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
    parser.add_argument("--seed", type=int, default=20260618)
    parser.add_argument("--score-output-root", type=Path, default=None)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    missing = [str(p) for p in (args.anchors, args.events, args.official_root, args.data_spec) if not p.exists()]
    if missing:
        hard_fail(f"missing inputs: {missing}")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "PB_R2S15B_DRY_RUN_PASS",
                    "variant": args.variant,
                    "planned_out_dir": str(args.out_root / args.variant),
                    "planned_report_json": str(args.report_root / f"PB_R2S15B_NHP_OAM_HARDENING_{args.variant}.json"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    data_spec = load_data_spec(args.data_spec, args.expected_data_spec_id)
    run_suffix = f"{args.variant}_capped_smoke" if is_capped_smoke(args) else args.variant
    data_dir = args.out_root / run_suffix
    bridge, effective_official_root, canonical_keys = build_variant_data(args, data_dir)
    population_id = assert_data_spec(data_spec, bridge, args)
    args.official_root = effective_official_root

    result = {
        "schema": "r2s_audit.pb_r2s15b_nhp_oam_hardening.v1",
        "gate": "PB_R2S15B_DATA_GATE_PASS" if args.data_only else "PB_R2S15B_RUN_COMPLETE",
        "contract": CONTRACT_ID,
        "source_localization_contract_id": (
            SOURCE_LOCALIZATION_CONTRACT_ID if args.variant in SOURCE_LOCALIZATION_VARIANTS else None
        ),
        "prior_label_content_cross_contract_id": (
            PRIOR_LABEL_CONTENT_CROSS_CONTRACT_ID if args.variant in PRIOR_LABEL_CONTENT_CROSS_VARIANTS else None
        ),
        "data_spec_id": data_spec["spec_id"],
        "population_id": population_id,
        "is_capped_smoke": is_capped_smoke(args),
        "variant": args.variant,
        "bridge": bridge,
        "official_root_effective": str(effective_official_root),
    }
    if not args.data_only:
        result["training"] = run_training(args, data_dir)
        repair_score_export_keys(result["training"], canonical_keys)

    args.report_root.mkdir(parents=True, exist_ok=True)
    result_json = args.report_root / f"PB_R2S15B_NHP_OAM_HARDENING_{run_suffix}.json"
    result_md = args.report_root / f"PB_R2S15B_NHP_OAM_HARDENING_{run_suffix}.md"
    result_json.write_text(json.dumps(result, indent=2, sort_keys=True))
    write_hardening_report(result, result_md)
    if not args.data_only:
        write_training_report(result, args.report_root / f"PB_R2S15B_NHP_OAM_TRAINING_{run_suffix}.md")
    print(json.dumps({"status": result["gate"], "variant": args.variant, "json": str(result_json)}, sort_keys=True))


if __name__ == "__main__":
    main()
