#!/usr/bin/env python3
"""Verify replay receipts and compute paired, user-clustered AP contrasts."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_pb_r2s61_mature_neural_replay import KEYS, SEEDS, prepare, weighted_ap


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--timing", type=Path, default=ROOT / "reports/pb_r2s55_asof_replay/test_scores.csv")
    args = parser.parse_args()
    timing_path = args.timing
    timing = pd.read_csv(timing_path).sort_values(KEYS[:2]).reset_index(drop=True)
    assert (len(timing), timing.label.sum(), timing.user_id.nunique()) == (13934, 2832, 3070)
    assert not timing.duplicated(KEYS[:2]).any()
    labels = timing.label.to_numpy()
    users, cluster = np.unique(timing.user_id, return_inverse=True)
    banks = {"timing": [timing.hgbdt__timing_only.to_numpy()]}
    receipts = {}
    shared_identity = None
    for arm in ("official", "strict"):
        banks[arm] = []
        for seed in SEEDS:
            run = args.runs / f"{arm}_seed_{seed}"
            receipt = json.loads((run / "complete.json").read_text())
            identity = receipt["identity"]
            assert receipt["status"] == "RUN_COMPLETE"
            assert identity["arm"] == arm and identity["seed"] == seed and not identity["smoke"]
            common = {k: v for k, v in identity.items() if k not in ("arm", "seed")}
            if shared_identity is None:
                shared_identity = common
            assert common == shared_identity
            assert sha(run / "best.pt") == receipt["best_sha256"]
            scores_path = run / "test_scores.csv"
            assert sha(scores_path) == receipt["score_sha256"]
            best = max(receipt["epochs"], key=lambda row: row["valid_ap"])
            assert best["epoch"] == receipt["best_epoch"]
            scores = pd.read_csv(scores_path).sort_values(KEYS[:2]).reset_index(drop=True)
            pd.testing.assert_frame_equal(scores[KEYS], timing[KEYS])
            score = scores.score.to_numpy()
            assert np.isfinite(score).all()
            assert abs(average_precision_score(labels, score) - receipt["test_ap"]) < 1e-12
            banks[arm].append(score)
            receipts[run.name] = sha(run / "complete.json")

    assert shared_identity is not None
    for name, digest in shared_identity["source"].items():
        assert sha(ROOT / name) == digest, name
    prepared = {m: [prepare(labels, s) for s in scores] for m, scores in banks.items()}
    aps = {m: np.array([average_precision_score(labels, s) for s in scores]) for m, scores in banks.items()}
    for name, items in prepared.items():
        np.testing.assert_allclose([weighted_ap(p, np.ones(len(labels))) for p in items],
                                   aps[name], rtol=0, atol=1e-12)
    rng = np.random.default_rng(20261028)
    draws = {m: np.empty(2000) for m in prepared}
    for i in range(2000):
        count = np.bincount(rng.integers(len(users), size=len(users)), minlength=len(users))
        weights = count[cluster]
        for name, items in prepared.items():
            draws[name][i] = np.mean([weighted_ap(p, weights) for p in items])

    def report(values, boot):
        return {"mean_ap": float(values.mean()), "per_seed_ap": values.tolist(),
                "seed_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                "ci95": np.quantile(boot, [.025, .975]).tolist()}

    result = {
        "status": "PASS", "n_test": len(labels), "test_positives": int(labels.sum()),
        "n_users": len(users), "seeds": SEEDS, "bootstrap_draws": 2000,
        "models": {m: {**report(aps[m], draws[m]),
                       "auc_mean": float(np.mean([roc_auc_score(labels, s) for s in banks[m]]))}
                   for m in banks},
        "contrasts": {
            f"{a}_minus_{b}": report(aps[a] - aps[b], draws[a] - draws[b])
            for a, b in [("official", "strict"), ("official", "timing"), ("strict", "timing")]
        },
        "timing_score_sha256": sha(timing_path), "receipt_sha256": receipts,
    }
    out = args.runs / "PAIRED_SUMMARY.json"
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["contrasts"], indent=2))


if __name__ == "__main__":
    main()
