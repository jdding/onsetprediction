#!/usr/bin/env python3
"""Recompute paired AP by pre-existing Qilin coverage and time strata."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from bootstrap_metrics import KEYS, SEEDS, prepare, weighted_ap

BOOTSTRAPS = 2000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_metrics(frame, columns):
    y = frame.label.to_numpy()
    users, clusters = np.unique(frame.user_id, return_inverse=True)
    if not y.any():
        return {"n": len(frame), "positives": 0, "users": len(users),
                "ap": None, "per_seed_ap": None, "contrasts": None}
    prepared = {name: [prepare(y, frame[c].to_numpy()) for c in cols]
                for name, cols in columns.items()}
    aps = {name: np.array([average_precision_score(y, frame[c]) for c in cols])
           for name, cols in columns.items()}
    rng = np.random.default_rng(20261028)
    draws = {name: np.empty(BOOTSTRAPS) for name in columns}
    for i in range(BOOTSTRAPS):
        multiplicities = np.bincount(rng.integers(len(users), size=len(users)), minlength=len(users))
        w = multiplicities[clusters]
        for name, items in prepared.items():
            draws[name][i] = np.mean([weighted_ap(p, w) for p in items])
    return {
        "n": len(frame), "positives": int(y.sum()), "users": len(users),
        "ap": {k: float(v.mean()) for k, v in aps.items()},
        "per_seed_ap": {k: v.tolist() for k, v in aps.items()},
        "contrasts": {f"{a}_minus_{b}": {
            "delta": float(aps[a].mean() - aps[b].mean()),
            "ci95": np.quantile(draws[a] - draws[b], [.025, .975]).tolist(),
        } for a, b in (("official", "strict"), ("official", "timing"), ("strict", "timing"))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--paired-summary", type=Path, help="Defaults to paired.json in the runs directory")
    parser.add_argument("--resolution-report", type=Path, required=True)
    parser.add_argument("--core-inputs", type=Path, required=True)
    parser.add_argument("--six-hour-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diag = pd.read_parquet(args.diagnostics).rename(columns={"label_next_search": "label"})
    assert not diag.duplicated(KEYS[:2]).any()
    test = diag.loc[diag.split.eq("test")].copy()
    assert len(test) == 28363 and int(test.eligible.sum()) == 13934
    test["age_group"] = pd.cut(test.observed_age_h, [-np.inf, 6, 24, np.inf],
                               labels=["0–<6h", "6–<24h", "≥24h"], right=False)
    timing = pd.read_csv(args.timing)[KEYS + ["hgbdt__timing_only"]]
    source = {p.name: sha(p) for p in (args.diagnostics, args.timing)}
    score = timing.sort_values(KEYS[:2]).reset_index(drop=True)
    columns = {"timing": ["hgbdt__timing_only"]}
    for arm in ("official", "strict"):
        columns[arm] = []
        for seed in SEEDS:
            run = args.runs / f"{arm}_seed_{seed}"
            path = run / "test_scores.csv"
            receipt = json.loads((run / "complete.json").read_text())
            assert sha(path) == receipt["score_sha256"]
            source[f"{run.name}/{path.name}"] = sha(path)
            values = pd.read_csv(path).sort_values(KEYS[:2]).reset_index(drop=True)
            pd.testing.assert_frame_equal(score[KEYS], values[KEYS])
            name = f"{arm}_{seed}"
            score[name] = values.score
            columns[arm].append(name)
    matched = test.merge(score, on=KEYS, how="left", validate="one_to_one")
    assert np.array_equal(matched.eligible, matched.hgbdt__timing_only.notna())
    baseline = pair_metrics(matched.loc[matched.eligible], columns)
    expected = json.loads((args.paired_summary or args.runs / "paired.json").read_text())
    for model in columns:
        assert abs(baseline["ap"][model] - expected["models"][model]["mean_ap"]) < 1e-12
    rows = []
    for dimension in ("age_group", "time_decile"):
        for group, full in matched.groupby(dimension, observed=True):
            eligible = full.loc[full.eligible]
            metrics = pair_metrics(eligible, columns)
            rows.append({"dimension": dimension, "group": str(group), "all_n": len(full),
                         "all_positives": int(full.label.sum()), "eligible_fraction": len(eligible)/len(full),
                         **metrics})

    resolution = json.loads(args.resolution_report.read_text())
    last_event = resolution["source_audit"]["last_observed_event_s"]
    tail = diag.loc[diag.label.eq(0) & diag.session_resolution_s.gt(last_event)]
    assert len(tail) == resolution["source_audit"]["negative_anchors_with_timeout_beyond_last_observed_event"]
    tail_test = tail.merge(score[KEYS], on=KEYS, validate="one_to_one")
    memberships = {}
    for name, root in {
        "core": args.core_inputs,
        "six_hour": args.six_hour_inputs,
    }.items():
        memberships[name] = {}
        for split in ("train", "valid", "test", "all_data"):
            frame = pd.read_csv(root / f"{split}.csv", usecols=KEYS)
            memberships[name][split] = len(frame.merge(tail[KEYS], on=KEYS, validate="one_to_one"))
    retained = matched.loc[matched.eligible].merge(tail[KEYS], on=KEYS, how="left", indicator=True)
    retained = retained.loc[retained["_merge"].eq("left_only")]
    tail_result = {"last_event_s": last_event, "all_candidates": len(tail),
                   "split_counts": {str(k): int(v) for k, v in tail.split.value_counts().items()},
                   "candidates_in_core_test": len(tail_test), "cohort_memberships": memberships, "test_n_after_exclusion": len(retained),
                   "core_exclusion": pair_metrics(retained, columns) if len(tail_test) else baseline,
                   "actual_collection_end_confirmed": False}
    result = {"status": "PASS", "method": "fixed model scores, mean of seed APs, paired user bootstrap",
              "bootstrap_replicates": BOOTSTRAPS, "full_test": len(test), "core": baseline,
              "strata": rows, "tail_sensitivity": tail_result, "source_sha256": source}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in rows:
        if row["ap"] is None:
            print(row["dimension"], row["group"], row["all_n"], row["n"], "AP undefined: no positives")
            continue
        print(row["dimension"], row["group"], row["all_n"], row["n"], row["positives"],
              {k: round(v, 4) for k, v in row["ap"].items()},
              {k: [round(x, 4) for x in v["ci95"]] for k, v in row["contrasts"].items()})
    print("Tail:", {k: v for k, v in tail_result.items() if k != "core_exclusion"})


if __name__ == "__main__":
    main()
