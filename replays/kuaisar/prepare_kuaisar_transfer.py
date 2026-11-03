#!/usr/bin/env python3
"""Prepare one small fixed-horizon replay from KuaiSAR's two raw event streams."""
import argparse
import json
from pathlib import Path

import numpy as np

from kuaisar_transfer_preflight import HORIZON_MS, HISTORY, timestamps


def row_features(t, searches, endpoint):
    idx = np.arange(len(t))
    previous_search = np.searchsorted(searches, t, side="left")
    last_search = np.insert(searches, 0, -1)[previous_search]
    prior = idx[:, None] - np.arange(1, HISTORY + 1)
    exists = prior >= 0
    selected = prior.clip(min=0)
    outcome = np.append(searches, np.iinfo("int64").max)[
        np.searchsorted(searches, t, side="right")]
    deadline = t + HORIZON_MS
    label = outcome <= deadline
    resolves = np.minimum(outcome, deadline)
    known = exists & (resolves[selected] <= t[:, None])
    age = np.where(exists, np.log1p((t[:, None] - t[selected]) / 1000), np.nan)
    official = np.where(exists, label[selected], np.nan)
    strict = np.where(known, official, np.where(exists, -1., np.nan))
    assert np.array_equal(np.isnan(official), np.isnan(strict))
    assert np.array_equal(official[known], strict[known])
    seconds_in_day = (t % 86_400_000) / 1000
    angle = seconds_in_day * (2 * np.pi / 86400)
    features = np.column_stack([
        age, known, np.log1p(idx), np.log1p(previous_search),
        np.log1p(idx - np.searchsorted(t, t - HORIZON_MS)),
        np.log1p(previous_search - np.searchsorted(searches, t - HORIZON_MS)),
        np.where(last_search >= 0, np.log1p((t - last_search) / 1000), np.nan),
        np.sin(angle), np.cos(angle),
    ])
    valid = deadline <= endpoint
    return [v[valid] for v in (t, label, resolves, features, official, strict)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    recommendations, last_rec = timestamps("rec_inter.csv", "timestamp")
    searches, last_search = timestamps("src_inter.csv", "search_session_timestamp")
    endpoint = min(last_rec, last_search)
    search_by_user = {u: g.time.to_numpy() for u, g in searches.groupby("user_id")}
    groups = []
    for u, g in recommendations.groupby("user_id"):
        times = g.time.to_numpy()
        srch = search_by_user.get(u, np.empty(0, dtype="int64"))
        values = row_features(times, srch, endpoint)
        groups.append([np.full_like(values[0], u), *values])
    user, t, label, resolves, timing, official, strict = [
        np.concatenate(x, axis=0) for x in zip(*groups)
    ]
    cut60, cut70 = np.quantile(t, [.6, .7], method="higher")
    train = (t <= cut60) & (resolves <= cut60)
    valid = (t > cut60) & (t <= cut70) & (resolves <= cut70)
    test = t > cut70
    assert len(t) == 49277 and int(label.sum()) == 2892
    np.savez_compressed(args.output, user=user, time=t, label=label, resolves=resolves,
                        timing=timing.astype("float32"), official=official.astype("float32"),
                        strict=strict.astype("float32"), train=train, valid=valid, test=test)
    print(json.dumps({"cutoffs_ms": [int(cut60), int(cut70)],
                      "groups": {name: {"rows": int(mask.sum()), "positives": int(label[mask].sum())}
                                 for name, mask in [("train", train), ("valid", valid), ("test", test)]}}))


if __name__ == "__main__":
    main()
