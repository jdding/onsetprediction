#!/usr/bin/env python3
"""Fit the prespecified fixed-horizon KuaiSAR transfer pair and timing reference."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_pb_r2s61_mature_neural_replay import prepare, weighted_ap


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.data, allow_pickle=False) as arrays:
        a = dict(arrays)
    train, test = a["train"], a["test"]
    y = a["label"]
    keys = np.column_stack((a["user"], a["time"]))
    assert len(np.unique(keys, axis=0)) == len(y)
    assert a["resolves"][train].max() < a["time"][test].min()
    assert np.array_equal(np.isnan(a["official"]), np.isnan(a["strict"]))
    assert np.array_equal(a["official"][a["strict"] >= 0], a["strict"][a["strict"] >= 0])
    assert np.array_equal(np.isfinite(a["strict"]) & (a["strict"] >= 0), a["timing"][:, 10:20].astype(bool))
    scores = {}
    for name in ("timing", "official", "strict"):
        x = a["timing"] if name == "timing" else np.column_stack((a["timing"], a[name]))
        model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15,
                                                learning_rate=.07, l2_regularization=.1,
                                                early_stopping=False, random_state=20261028)
        model.fit(x[train], y[train])
        scores[name] = model.predict_proba(x[test])[:, 1]
        with (args.out / f"{name}.pkl").open("wb") as f:
            pickle.dump(model, f)
    np.savez_compressed(args.out / "test_scores.npz", keys=keys[test], label=y[test], **scores)
    labels = y[test]
    users, indices = np.unique(a["user"][test], return_inverse=True)
    prepared = {m: prepare(labels, s) for m, s in scores.items()}
    aps = {m: float(average_precision_score(labels, s)) for m, s in scores.items()}
    rng = np.random.default_rng(20261028)
    boot = {m: np.empty(2000) for m in scores}
    for i in range(2000):
        w = np.bincount(rng.integers(len(users), size=len(users)), minlength=len(users))[indices]
        for m, p in prepared.items():
            boot[m][i] = weighted_ap(p, w)
    result = {
        "status": "RUN_COMPLETE", "input_sha256": sha(args.data),
        "source_sha256": sha(Path(__file__)),
        "n_test_users": len(users), "n_test_pending_anchors": int((a["strict"][test] == -1).any(axis=1).sum()),
        "counts": {k: {"n": int(a[k].sum()), "positives": int(y[a[k]].sum())}
                   for k in ("train", "valid", "test")},
        "test_ap": aps,
        "contrasts": {
            f"{left}_minus_{right}": {
                "delta_ap": aps[left] - aps[right],
                "ci95": np.quantile(boot[left] - boot[right], [.025, .975]).tolist(),
            }
            for left, right in (("official", "strict"), ("strict", "timing"))
        },
        "score_sha256": sha(args.out / "test_scores.npz"),
        "model_sha256": {m: sha(args.out / f"{m}.pkl") for m in scores},
        "bootstrap_replicates": 2000,
    }
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.out / "complete.json").write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
