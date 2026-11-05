#!/usr/bin/env python3
"""PB-R2S10 downstream query-suggestion sanity audit.

This is a downstream source-localization audit, not a method-rescue experiment.  It asks
whether a recommendation context can rank the user's next query better than
simple query-popularity and user-recent-query nulls.

Protocol:
- build one example from the first nonempty search after each recommendation
  anchor within the fixed horizon;
- rank the true next query against a bounded candidate set;
- train/query-popularity counts use only events before the test horizon;
- user-recent and same-user-swap candidates use only searches strictly before
  the recommendation anchor;
- semantic scores use only the displayed recommendation slate text.
"""

from __future__ import annotations

import json
import os
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


SEED = 20260617
N_BOOT = 2000
CANDIDATE_SIZE = 50
TOP_POP_CANDIDATES = 35
RECENT_CANDIDATES = 10
MAX_CONTEXT_TO_SEARCH_SECONDS = 8 * 3600

ROOT = Path(__file__).resolve().parents[1]
EVENTS_PATH = ROOT / "provenance/qilin_feed2search/work/qp1_reconstructed_events.parquet"
DATA_ROOT = Path(os.environ.get('QILIN_SNAPSHOT', 'data/qilin'))
OUT_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "reports"

OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", "", text)
    if text in {"", "none", "nan", "null"}:
        return ""
    return text


def char_set(text: str) -> set[str]:
    return {ch for ch in normalize_text(text) if ch.isalnum() or "\u4e00" <= ch <= "\u9fff"}


@dataclass
class NoteText:
    text_set: set[str]
    popularity: float


def note_ids_from_details(details: Any) -> list[int]:
    if not isinstance(details, (list, tuple, np.ndarray)):
        return []
    out: list[int] = []
    for d in details:
        if isinstance(d, dict) and d.get("note_idx") is not None:
            try:
                out.append(int(d["note_idx"]))
            except (TypeError, ValueError):
                continue
    return out


def collect_instances(events: pd.DataFrame) -> pd.DataFrame:
    """Use the first nonempty search after each recommendation anchor."""
    rows: list[dict[str, Any]] = []
    for user, g in events.sort_values(["user_idx", "begin_time", "pos_in_recon_session"]).groupby("user_idx", sort=False):
        prior_queries: list[tuple[float, str, Any, int, int, int]] = []
        last_rec: Any | None = None
        last_rec_user_pos: int | None = None
        used_anchors: set[tuple[int, int, int, float, int]] = set()
        for user_pos, row in enumerate(g.itertuples(index=False)):
            if row.event_type == "R":
                last_rec = row
                last_rec_user_pos = user_pos
            if row.event_type == "S":
                query = normalize_text(getattr(row, "query", ""))
                previous = last_rec
                anchor_key = (
                    int(user),
                    int(previous.event_id),
                    int(previous.recon_session_id),
                    float(previous.begin_time),
                    int(previous.pos_in_recon_session),
                ) if previous is not None else None
                if (
                    query
                    and previous is not None
                    and anchor_key not in used_anchors
                    and float(previous.begin_time) < float(row.begin_time)
                    and float(row.begin_time) - float(previous.begin_time) <= MAX_CONTEXT_TO_SEARCH_SECONDS
                ):
                    note_ids = note_ids_from_details(getattr(previous, "rec_result_details_with_idx", None))
                    if note_ids:
                        anchor_prior = [item for item in prior_queries if item[0] < float(previous.begin_time) and item[1]]
                        prior_keys = [item[1] for item in anchor_prior]
                        same_user_swaps = [item for item in reversed(anchor_prior) if item[1] != query]
                        swap = same_user_swaps[0] if same_user_swaps else None
                        rows.append(
                            {
                                "user_idx": int(user),
                                "anchor_event_id": int(previous.event_id),
                                "anchor_recon_session_id": int(previous.recon_session_id),
                                "anchor_pos_in_recon_session": int(previous.pos_in_recon_session),
                                "anchor_time": float(previous.begin_time),
                                "search_event_id": int(row.event_id),
                                "search_pos_in_recon_session": int(row.pos_in_recon_session),
                                "search_time": float(row.begin_time),
                                "time_to_search": float(row.begin_time) - float(previous.begin_time),
                                "event_gap_to_search": user_pos - int(last_rec_user_pos or 0),
                                "true_query": query,
                                "query_from_type": getattr(row, "query_from_type", None),
                                "history_query_count": len(prior_keys),
                                "recent_queries": prior_keys[-30:],
                                "recent_query_times": [item[0] for item in anchor_prior[-30:]],
                                "same_user_swap_query": swap[1] if swap else "",
                                "same_user_swap_time": swap[0] if swap else float("nan"),
                                "same_user_swap_event_id": swap[3] if swap else -1,
                                "same_user_swap_recon_session_id": swap[4] if swap else -1,
                                "same_user_swap_pos_in_recon_session": swap[5] if swap else -1,
                                "slate_note_ids": note_ids[:20],
                                "first_note_id": note_ids[0] if note_ids else None,
                                "search_recon_session_id": int(row.recon_session_id),
                            }
                        )
                        used_anchors.add(anchor_key)
                prior_queries.append(
                    (
                        float(row.begin_time),
                        query,
                        getattr(row, "query_from_type", None),
                        int(row.event_id),
                        int(row.recon_session_id),
                        int(row.pos_in_recon_session),
                    )
                )
    df = pd.DataFrame(rows).sort_values(["anchor_time", "user_idx", "anchor_event_id"]).reset_index(drop=True)
    if df.empty:
        return df
    n = len(df)
    train_cut = float(df.iloc[max(0, int(n * 0.70) - 1)]["anchor_time"])
    validation_cut = float(df.iloc[max(0, int(n * 0.85) - 1)]["anchor_time"])
    df["split"] = np.where(
        df["anchor_time"] <= train_cut,
        "train",
        np.where(df["anchor_time"] <= validation_cut, "validation", "test"),
    )
    return df


def load_note_texts(note_ids: set[int]) -> dict[int, NoteText]:
    features: dict[int, NoteText] = {}
    cols = ["note_idx", "note_title", "note_content", "click_num", "imp_num"]
    for i in range(5):
        part = DATA_ROOT / f"notes/train-{i:05d}-of-00005.parquet"
        table = pq.read_table(part, columns=cols)
        df = table.to_pandas()
        df = df[df["note_idx"].isin(note_ids)]
        for row in df.itertuples(index=False):
            title = "" if row.note_title is None else str(row.note_title)
            content = "" if row.note_content is None else str(row.note_content)[:360]
            text = f"{title} {content}"
            popularity = math.log1p(float(row.click_num or 0)) + 0.15 * math.log1p(float(row.imp_num or 0))
            features[int(row.note_idx)] = NoteText(text_set=char_set(text), popularity=popularity)
    return features


def lexical_score(query: str, note: NoteText) -> float:
    q = char_set(query)
    if not q or not note.text_set:
        return 0.0
    inter = len(q & note.text_set)
    denom = math.sqrt(len(q) * len(note.text_set))
    score = inter / denom if denom else 0.0
    if len(q) >= 2 and inter == len(q):
        score += 0.02
    return float(score)


def context_score(query: str, note_ids: list[int], notes: dict[int, NoteText], mode: str = "slate") -> float:
    ids = note_ids[:1] if mode == "first_item" else note_ids
    scores = [lexical_score(query, notes[nid]) for nid in ids if nid in notes]
    if not scores:
        return 0.0
    return float(max(scores))


def average_tie_rank(scores: dict[str, float], true_query: str) -> float:
    true_score = scores.get(true_query, 0.0)
    greater = sum(1 for q, s in scores.items() if q != true_query and s > true_score)
    equal = sum(1 for q, s in scores.items() if q != true_query and s == true_score)
    return 1.0 + greater + 0.5 * equal


def metric_from_rank(rank: float) -> dict[str, float]:
    return {
        "rr": 1.0 / rank,
        "hit1": float(rank <= 1.0),
        "hit5": float(rank <= 5.0),
        "hit10": float(rank <= 10.0),
    }


def cluster_ci(values: pd.DataFrame, delta_col: str, user_col: str = "user_idx", n_boot: int = N_BOOT) -> tuple[float, float]:
    grouped = values.groupby(user_col)[delta_col].mean()
    vals = grouped.to_numpy(dtype=float)
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(vals), size=len(vals))
        samples.append(float(vals[idx].mean()))
    return (float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)))


def cluster_mean(values: pd.DataFrame, col: str, user_col: str = "user_idx") -> float:
    return float(values.groupby(user_col)[col].mean().mean())


def build_query_counts(events: pd.DataFrame, before_time: float) -> Counter[str]:
    queries = events[(events["event_type"] == "S") & (events["begin_time"] < before_time)]["query"].map(normalize_text)
    return Counter(q for q in queries if q)


def candidate_set(
    row: pd.Series,
    top_queries: list[str],
    query_pool: list[str],
    rng: random.Random,
) -> tuple[list[str], list[str], dict[str, int]]:
    true_q = str(row["true_query"])
    candidates: list[str] = [true_q]
    sources: list[str] = ["true"]
    source_counts = {"true": 1, "popular": 0, "recent": 0, "swap": 0, "random_fill": 0}
    for q in top_queries[:TOP_POP_CANDIDATES]:
        if q and q not in candidates:
            candidates.append(q)
            sources.append("popular")
            source_counts["popular"] += 1
    for q in reversed(row["recent_queries"][-RECENT_CANDIDATES:]):
        if q and q not in candidates:
            candidates.append(q)
            sources.append("recent")
            source_counts["recent"] += 1
    if str(row.get("same_user_swap_query", "")) and row["same_user_swap_query"] not in candidates:
        candidates.append(str(row["same_user_swap_query"]))
        sources.append("swap")
        source_counts["swap"] += 1
    while len(candidates) < CANDIDATE_SIZE and query_pool:
        q = rng.choice(query_pool)
        if q and q not in candidates:
            candidates.append(q)
            sources.append("random_fill")
            source_counts["random_fill"] += 1
    candidates = candidates[:CANDIDATE_SIZE]
    sources = sources[:CANDIDATE_SIZE]
    if sum(source_counts.values()) != len(candidates):
        raise RuntimeError("Candidate source accounting mismatch")
    return candidates, sources, source_counts


def zscore(values: dict[str, float]) -> dict[str, float]:
    arr = np.array(list(values.values()), dtype=float)
    if arr.size == 0:
        return values
    std = float(arr.std())
    if std <= 1e-12:
        return {k: 0.0 for k in values}
    mean = float(arr.mean())
    return {k: (v - mean) / std for k, v in values.items()}


def evaluate(instances: pd.DataFrame, events: pd.DataFrame, notes: dict[int, NoteText]) -> tuple[pd.DataFrame, dict[str, Any]]:
    test = instances[instances["split"] == "test"].copy().reset_index(drop=True)
    test_start = float(test["anchor_time"].min())
    query_source = events[(events["event_type"] == "S") & (events["begin_time"] < test_start)].copy()
    query_source["normalized_query"] = query_source["query"].map(normalize_text)
    query_source = query_source[query_source["normalized_query"] != ""]
    query_counts = Counter(query_source["normalized_query"])
    if not query_counts:
        raise RuntimeError("No pre-test query counts available")
    top_queries = [q for q, _ in query_counts.most_common(200)]
    query_pool = list(query_counts.keys())

    shuffle_rng = np.random.default_rng(SEED)
    permutation = shuffle_rng.permutation(len(test))
    fixed = np.flatnonzero(permutation == np.arange(len(test)))
    if len(fixed) == 1:
        other = 0 if fixed[0] != 0 else 1
        permutation[fixed[0]], permutation[other] = permutation[other], permutation[fixed[0]]
    elif len(fixed) > 1:
        permutation[fixed] = np.roll(permutation[fixed], 1)
    if bool((permutation == np.arange(len(test))).any()):
        raise RuntimeError("Context derangement retained a fixed point")
    shuffled_contexts = test.iloc[permutation]["slate_note_ids"].tolist()
    rows: list[dict[str, Any]] = []

    for idx, row in test.iterrows():
        local_rng = random.Random(SEED + int(row["anchor_event_id"]))
        candidates, candidate_source_tags, candidate_sources = candidate_set(
            row, top_queries, query_pool, local_rng
        )
        true_q = str(row["true_query"])
        recent = list(row["recent_queries"])
        recent_scores: dict[str, float] = {}
        for pos, q in enumerate(reversed(recent[-30:]), start=1):
            recent_scores[q] = recent_scores.get(q, 0.0) + 1.0 / pos

        pop_scores = {q: math.log1p(query_counts.get(q, 0)) for q in candidates}
        recent_scores_full = {q: recent_scores.get(q, 0.0) for q in candidates}
        semantic_scores = {q: context_score(q, row["slate_note_ids"], notes, mode="slate") for q in candidates}
        item_scores = {q: context_score(q, row["slate_note_ids"], notes, mode="first_item") for q in candidates}
        shuffled_scores = {q: context_score(q, shuffled_contexts[idx], notes, mode="slate") for q in candidates}

        pop_z = zscore(pop_scores)
        recent_z = zscore(recent_scores_full)
        semantic_z = zscore(semantic_scores)
        combined_scores = {q: max(pop_z[q], recent_z[q], semantic_z[q]) for q in candidates}

        score_sets = {
            "popular_query": pop_scores,
            "user_recent_query": recent_scores_full,
            "slate_text_retrieval": semantic_scores,
            "first_item_text_retrieval": item_scores,
            "shuffled_slate_text": shuffled_scores,
            "max_pop_recent_text": combined_scores,
        }
        rec: dict[str, Any] = {
            "user_idx": int(row["user_idx"]),
            "anchor_event_id": int(row["anchor_event_id"]),
            "anchor_pos_in_recon_session": int(row["anchor_pos_in_recon_session"]),
            "search_event_id": int(row["search_event_id"]),
            "search_pos_in_recon_session": int(row["search_pos_in_recon_session"]),
            "anchor_recon_session_id": int(row["anchor_recon_session_id"]),
            "search_recon_session_id": int(row["search_recon_session_id"]),
            "true_query": true_q,
            "history_query_count": int(row["history_query_count"]),
            "candidate_count": len(candidates),
            "candidate_queries": candidates,
            "candidate_source_tags": candidate_source_tags,
            "candidate_true_count": candidate_sources["true"],
            "candidate_popular_count": candidate_sources["popular"],
            "candidate_recent_count": candidate_sources["recent"],
            "candidate_swap_count": candidate_sources["swap"],
            "candidate_random_fill_count": candidate_sources["random_fill"],
            "shuffled_context_source_index": int(permutation[idx]),
            "time_to_search": float(row["time_to_search"]),
            "has_same_user_swap": bool(row["same_user_swap_query"]),
            "same_user_swap_query": str(row["same_user_swap_query"]),
            "same_user_swap_time": float(row["same_user_swap_time"]),
            "same_user_swap_event_id": int(row["same_user_swap_event_id"]),
            "same_user_swap_recon_session_id": int(row["same_user_swap_recon_session_id"]),
            "same_user_swap_pos_in_recon_session": int(row["same_user_swap_pos_in_recon_session"]),
            "true_minus_same_user_swap_semantic": float("nan"),
            "true_minus_same_user_swap_popular": float("nan"),
            "true_minus_same_user_swap_recent": float("nan"),
        }
        for name, scores in score_sets.items():
            rank = average_tie_rank(scores, true_q)
            m = metric_from_rank(rank)
            rec[f"{name}_rank"] = rank
            for k, v in m.items():
                rec[f"{name}_{k}"] = v
        rows.append(rec)

        swap_q = str(row.get("same_user_swap_query", ""))
        if swap_q and swap_q in candidates:
            rec["true_minus_same_user_swap_semantic"] = semantic_scores.get(true_q, 0.0) - semantic_scores.get(swap_q, 0.0)
            rec["true_minus_same_user_swap_popular"] = pop_scores.get(true_q, 0.0) - pop_scores.get(swap_q, 0.0)
            rec["true_minus_same_user_swap_recent"] = recent_scores_full.get(true_q, 0.0) - recent_scores_full.get(swap_q, 0.0)

    pred = pd.DataFrame(rows)
    swaps = pred[pred["has_same_user_swap"]].dropna(
        subset=["true_minus_same_user_swap_semantic"]
    )
    methods = [
        "popular_query",
        "user_recent_query",
        "slate_text_retrieval",
        "first_item_text_retrieval",
        "shuffled_slate_text",
        "max_pop_recent_text",
    ]
    metrics: dict[str, dict[str, float]] = {}
    for m in methods:
        metrics[m] = {
            "mrr": float(pred[f"{m}_rr"].mean()),
            "hit1": float(pred[f"{m}_hit1"].mean()),
            "hit5": float(pred[f"{m}_hit5"].mean()),
            "hit10": float(pred[f"{m}_hit10"].mean()),
            "mean_rank": float(pred[f"{m}_rank"].mean()),
        }

    null_methods = ["popular_query", "user_recent_query"]
    strongest_null = max(null_methods, key=lambda m: metrics[m]["mrr"])
    delta_cols: dict[str, str] = {}
    for m in ["slate_text_retrieval", "first_item_text_retrieval", "max_pop_recent_text", "shuffled_slate_text"]:
        col = f"delta_{m}_vs_{strongest_null}_rr"
        pred[col] = pred[f"{m}_rr"] - pred[f"{strongest_null}_rr"]
        delta_cols[m] = col
    pred["delta_slate_vs_shuffle_rr"] = pred["slate_text_retrieval_rr"] - pred["shuffled_slate_text_rr"]

    deltas = {}
    for m, col in delta_cols.items():
        lo, hi = cluster_ci(pred, col)
        deltas[m] = {
            "against": strongest_null,
            "cluster_mean_delta_mrr": cluster_mean(pred, col),
            "row_mean_delta_mrr": float(pred[col].mean()),
            "cluster_ci95": [lo, hi],
        }
    lo, hi = cluster_ci(pred, "delta_slate_vs_shuffle_rr")
    deltas["slate_text_retrieval_vs_shuffled_slate_text"] = {
        "against": "shuffled_slate_text",
        "cluster_mean_delta_mrr": cluster_mean(pred, "delta_slate_vs_shuffle_rr"),
        "row_mean_delta_mrr": float(pred["delta_slate_vs_shuffle_rr"].mean()),
        "cluster_ci95": [lo, hi],
    }

    swap_summary: dict[str, Any] = {"n": int(len(swaps))}
    if not swaps.empty:
        for col in [
            "true_minus_same_user_swap_semantic",
            "true_minus_same_user_swap_popular",
            "true_minus_same_user_swap_recent",
        ]:
            lo, hi = cluster_ci(swaps, col)
            swap_summary[col] = {
                "cluster_mean": cluster_mean(swaps, col),
                "row_mean": float(swaps[col].mean()),
                "positive_rate": float((swaps[col] > 0).mean()),
                "cluster_ci95": [lo, hi],
            }

    report = {
        "run_id": "PB_R2S10",
        "status": "PB_R2S10_STRICT_PREANCHOR_REAUDIT_COMPLETE",
        "scope": "one first-search query target per recommendation anchor",
        "protocol": {
            "candidate_size": CANDIDATE_SIZE,
            "candidate_construction": "true query plus up to 35 pre-test popular queries, 10 strictly pre-anchor user queries, one most-recent different strictly pre-anchor same-user query, then deterministic random fill from the pre-test query vocabulary",
            "negative_sources": ["pre-test global query vocabulary", "queries observed for the same user before the anchor"],
            "split": "chronological 70/15/15 over unique recommendation anchors, keeping equal anchor times in one split",
            "context_window_seconds": MAX_CONTEXT_TO_SEARCH_SECONDS,
            "query_popularity_counts": "search events before test anchor horizon only",
            "test_start_time": test_start,
            "pre_test_query_events": int(len(query_source)),
            "latest_popularity_event_time": float(query_source["begin_time"].max()),
            "semantic_context": "displayed recommendation slate text only; no future click labels",
            "tie_policy": "average rank under exact score ties",
            "context_shuffle": "fixed-point-free deterministic derangement over test anchors",
            "cluster_bootstrap": {"unit": "user_idx", "replicates": N_BOOT, "seed": SEED},
            "delta_estimand": "user-macro mean of per-user mean row deltas",
        },
        "counts": {
            "instances_total": int(len(instances)),
            "instances_train": int((instances["split"] == "train").sum()),
            "instances_validation": int((instances["split"] == "validation").sum()),
            "instances_test": int((instances["split"] == "test").sum()),
            "test_users": int(test["user_idx"].nunique()),
            "pre_test_query_vocab": int(len(query_counts)),
            "note_text_coverage": float(np.mean([any(nid in notes for nid in ids) for ids in test["slate_note_ids"]])),
        },
        "metrics": metrics,
        "strongest_null_by_mrr": strongest_null,
        "deltas": deltas,
        "same_user_query_swap": swap_summary,
    }
    return pred, report


def write_markdown(report: dict[str, Any]) -> None:
    path = REPORT_DIR / "PB_R2S10_DOWNSTREAM_QUERY_AUDIT.md"
    metrics = report["metrics"]
    lines = [
        "# PB-R2S10 Downstream Query-Suggestion Audit",
        "",
        f"**Status**: `{report['status']}`",
        "",
        "## Scope",
        "",
        "This strict pre-anchor downstream audit uses one first-search target per",
        "recommendation anchor. It tests query utility and source localization;",
        "it does not upgrade Paper B into a query-recommendation method claim.",
        "",
        "## Counts",
        "",
        "| Quantity | Value |",
        "|---|---:|",
    ]
    for k, v in report["counts"].items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.4f} |")
        else:
            lines.append(f"| {k} | {v:,} |")
    lines += [
        "",
        "## Ranking Metrics",
        "",
        "| Method | MRR | Hit@1 | Hit@5 | Hit@10 | Mean rank |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "popular_query": "Popular query null",
        "user_recent_query": "User-recent query null",
        "slate_text_retrieval": "Slate-text retrieval",
        "first_item_text_retrieval": "First-item text retrieval",
        "shuffled_slate_text": "Shuffled-slate falsifier",
        "max_pop_recent_text": "Max(pop, recent, text)",
    }
    for m, vals in metrics.items():
        lines.append(
            f"| {names.get(m, m)} | {vals['mrr']:.4f} | {vals['hit1']:.4f} | {vals['hit5']:.4f} | {vals['hit10']:.4f} | {vals['mean_rank']:.2f} |"
        )
    lines += [
        "",
        f"Strongest null by MRR: `{report['strongest_null_by_mrr']}`.",
        "",
        "## Paired Deltas",
        "",
        "| Comparison | Mean delta MRR | Cluster 95% CI |",
        "|---|---:|---:|",
    ]
    for m, vals in report["deltas"].items():
        lo, hi = vals["cluster_ci95"]
        lines.append(f"| {m} vs {vals['against']} | {vals['cluster_mean_delta_mrr']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += [
        "",
        "## Same-User Query Swap",
        "",
        f"Swap rows: {report['same_user_query_swap']['n']:,}.",
        "",
        "| Score family | Mean true-swap margin | Positive rate | Cluster 95% CI |",
        "|---|---:|---:|---:|",
    ]
    for key, label in [
        ("true_minus_same_user_swap_semantic", "Slate text"),
        ("true_minus_same_user_swap_popular", "Popularity"),
        ("true_minus_same_user_swap_recent", "User recent"),
    ]:
        vals = report["same_user_query_swap"].get(key)
        if not vals:
            continue
        lo, hi = vals["cluster_ci95"]
        lines.append(f"| {label} | {vals['cluster_mean']:+.4f} | {vals['positive_rate']:.4f} | [{lo:+.4f}, {hi:+.4f}] |")

    strongest = report["strongest_null_by_mrr"]
    text_delta = report["deltas"]["slate_text_retrieval"]
    text_ci = text_delta["cluster_ci95"]
    shuffle_delta = report["deltas"]["slate_text_retrieval_vs_shuffled_slate_text"]
    swap_sem = report["same_user_query_swap"].get("true_minus_same_user_swap_semantic")
    swap_pass = bool(swap_sem and swap_sem["cluster_ci95"][0] > 0 and swap_sem["positive_rate"] > 0.5)
    if text_ci[0] > 0 and shuffle_delta["cluster_ci95"][0] > 0 and swap_pass:
        verdict = "downstream query suggestion contains context- and same-user-query-specific signal under this scoped audit"
    elif text_ci[0] > 0 and shuffle_delta["cluster_ci95"][0] > 0:
        verdict = "downstream query suggestion contains slate-context signal, but the same-user query-swap falsifier blocks a strong query-specific claim"
    elif text_ci[1] <= 0:
        verdict = "downstream query suggestion is absorbed by the strongest simple null"
    else:
        verdict = "downstream query suggestion is directional but not cleanly confirmed"
    report["interpretation"] = verdict
    lines += [
        "",
        "## Interpretation",
        "",
        f"`{verdict}`.",
        "",
        "Paper use: downstream utility-versus-attribution evidence; do not use this as a method benchmark.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    events = pd.read_parquet(EVENTS_PATH)
    instances = collect_instances(events)
    if instances.empty:
        raise RuntimeError("No pre-search query-suggestion instances found")
    test_note_ids: set[int] = set()
    for ids in instances.loc[instances["split"] == "test", "slate_note_ids"]:
        test_note_ids.update(int(x) for x in ids)
    notes = load_note_texts(test_note_ids)
    pred, report = evaluate(instances, events, notes)

    instances_out = OUT_DIR / "pb_r2s10_query_suggestion_instances.parquet"
    pred_out = OUT_DIR / "pb_r2s10_query_suggestion_predictions.parquet"
    json_out = REPORT_DIR / "PB_R2S10_DOWNSTREAM_QUERY_AUDIT.json"
    instances.to_parquet(instances_out, index=False)
    pred.to_parquet(pred_out, index=False)
    report["artifacts"] = {
        "instances": str(instances_out.relative_to(ROOT)),
        "predictions": str(pred_out.relative_to(ROOT)),
        "report_json": str(json_out.relative_to(ROOT)),
        "report_md": "reports/PB_R2S10_DOWNSTREAM_QUERY_AUDIT.md",
    }
    write_markdown(report)
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
