#!/usr/bin/env python3
"""Check coverage for a fixed-horizon KuaiSAR replay, without fitting models."""
from pathlib import Path
import os
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(os.environ.get("KUAISAR_RAW", "data/kuaisar/KuaiSAR_final"))
HORIZON_MS = 30 * 60 * 1000
USER_MODULUS = 32
HISTORY = 10


def timestamps(filename, column):
    pieces = []
    latest = 0
    for block in pd.read_csv(RAW / filename, usecols=["user_id", column], chunksize=250000):
        block = block.dropna().rename(columns={column: "time"})
        assert block.time.between(10**12, 10**13).all()
        latest = max(latest, int(block.time.max()))
        sample = block.loc[block.user_id.mod(USER_MODULUS).eq(0)].copy()
        assert np.equal(sample.time, np.floor(sample.time)).all()
        sample["time"] = sample.time.astype("int64")
        pieces.append(sample)
    return pd.concat(pieces).drop_duplicates().sort_values(["user_id", "time"]), latest


def main():
    recommendations, last_rec = timestamps("rec_inter.csv", "timestamp")
    searches, last_search = timestamps("src_inter.csv", "search_session_timestamp")
    log_end = min(last_rec, last_search)
    search_by_user = {u: g.time.to_numpy() for u, g in searches.groupby("user_id")}
    counts = dict(anchors=0, positives=0, prior_slots=0, unresolved_slots=0,
                  affected_anchors=0, unresolved_positive_slots=0,
                  unresolved_positive_slots_sharing_target=0)
    user_count = 0
    for user, group in recommendations.groupby("user_id"):
        t = group.time.to_numpy()
        t = t[t + HORIZON_MS <= log_end]
        if not len(t):
            continue
        s = search_by_user.get(user, np.empty(0, dtype="int64"))
        next_index = np.searchsorted(s, t, side="right")
        next_search = np.append(s, np.iinfo("int64").max)[next_index]
        positive = next_search <= t + HORIZON_MS
        resolved = np.minimum(next_search, t + HORIZON_MS)
        affected = np.zeros(len(t), dtype=bool)
        user_count += 1
        counts["anchors"] += len(t)
        counts["positives"] += int(positive.sum())
        for offset in range(1, min(HISTORY, len(t) - 1) + 1):
            unresolved = resolved[:-offset] > t[offset:]
            pos_pending = unresolved & positive[:-offset]
            shared = pos_pending & positive[offset:] & (next_search[:-offset] == next_search[offset:])
            counts["prior_slots"] += len(unresolved)
            counts["unresolved_slots"] += int(unresolved.sum())
            counts["unresolved_positive_slots"] += int(pos_pending.sum())
            counts["unresolved_positive_slots_sharing_target"] += int(shared.sum())
            affected[offset:] |= unresolved
        counts["affected_anchors"] += int(affected.sum())
    print(json.dumps({
        "status": "COVERAGE_PREFLIGHT_ONLY",
        "task": "first logged search strictly after each unique user/recommendation timestamp and within 30 minutes",
        "user_sample": f"user_id mod {USER_MODULUS} = 0",
        "history": HISTORY,
        "right_followup_cutoff_ms": log_end,
        "users": user_count,
        "counts": counts,
        "fit_or_rank_evaluation": False,
        "scope": "new fixed-horizon endpoint; distinct from the paper's native transition flag",
    }, indent=2))


if __name__ == "__main__":
    main()
