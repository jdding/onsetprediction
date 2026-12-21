"""Summarize three paired NHP-OAM runs per access rule and estimate AP intervals by resampling users."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from bootstrap_metrics import KEYS, SEEDS, prepare, weighted_ap


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("core", "six_hour"), required=True)
    p.add_argument("--runs", type=Path, required=True, help="Directory containing the six training runs")
    p.add_argument("--out", type=Path, required=True, help="New JSON file for paired metrics and confidence intervals")
    p.add_argument("--timing", type=Path, required=True, help="Timing baseline scores (CSV)")
    p.add_argument("--prepared-data", type=Path, required=True, help="Directory containing the data used for training")
    p.add_argument("--source-root", type=Path, default=ROOT,
                   help="Checkout containing the source files recorded by the fits")
    args = p.parse_args()
    assert not args.out.exists()
    expected = (13934, 2832, 3070) if args.variant == "core" else (10335, 2345, 2263)
    timing_path = args.timing
    data = args.prepared_data
    timing = pd.read_csv(timing_path, float_precision="round_trip").sort_values(KEYS[:2]).reset_index(drop=True)
    if args.variant == "six_hour":
        timing = timing.rename(columns={"score": "hgbdt__timing_only"})
    assert (len(timing), int(timing.label.sum())) == expected[:2]
    assert not timing.duplicated(KEYS[:2]).any()
    y = timing.label.to_numpy()
    users, inverse = np.unique(timing.user_id, return_inverse=True)
    assert len(users) == expected[2]
    banks = {"timing": [timing.hgbdt__timing_only.to_numpy()]}
    receipts = {}; common = None
    for arm in ("official", "strict"):
        banks[arm] = []
        for seed in SEEDS:
            run = args.runs / f"{arm}_seed_{seed}"
            receipt = json.loads((run / "complete.json").read_text())
            identity = receipt["identity"]
            assert receipt["status"] == "RUN_COMPLETE" and not identity["smoke"]
            assert identity["seed"] == seed and identity["arm"] == arm
            shared = {k: v for k, v in identity.items() if k not in ("arm", "seed")}
            if common is None:
                common = shared
            assert common == shared
            assert sha(run / "best.pt") == receipt["best_sha256"]
            assert sha(run / "test_scores.csv") == receipt["score_sha256"]
            best = max(receipt["epochs"], key=lambda e: e["valid_ap"])
            assert best["epoch"] == receipt["best_epoch"]
            frame = pd.read_csv(run / "test_scores.csv", float_precision="round_trip").sort_values(KEYS[:2]).reset_index(drop=True)
            pd.testing.assert_frame_equal(frame[KEYS], timing[KEYS])
            score = frame.score.to_numpy()
            assert np.isfinite(score).all()
            assert abs(average_precision_score(y, score) - receipt["test_ap"]) < 1e-12
            banks[arm].append(score)
            receipts[run.name] = {"receipt_sha256": sha(run / "complete.json"),
                "score_sha256": receipt["score_sha256"], "best_sha256": receipt["best_sha256"],
                "best_epoch": receipt["best_epoch"], "epochs": len(receipt["epochs"])}
    ignored_metadata = {}
    for rel, digest in common["source"].items():
        if Path(rel).name.startswith("._"):
            ignored_metadata[rel] = digest
            continue
        assert sha(args.source_root / rel) == digest, rel
    for name, digest in common["inputs"].items():
        if Path(name).name.startswith("._"):
            ignored_metadata[name] = digest
            continue
        assert sha(data / name) == digest, name
    assert {name for name in common["inputs"] if not Path(name).name.startswith("._")} == {
        "all_data.csv", "train.csv", "valid.csv", "test.csv", "item2id.pkl", "user2id.pkl",
        "rec_sequence.pickle", "src_sequence.pickle", "query_sequence.pickle"}
    prepared = {name: [prepare(y, score) for score in scores] for name, scores in banks.items()}
    ap = {name: np.array([average_precision_score(y, score) for score in scores]) for name, scores in banks.items()}
    for name, values in prepared.items():
        np.testing.assert_allclose([weighted_ap(v, np.ones(len(y))) for v in values], ap[name], rtol=0, atol=1e-12)
    draws = {name: np.empty(2000) for name in banks}
    rng = np.random.default_rng(20261028)
    for i in range(2000):
        weights = np.bincount(rng.integers(len(users), size=len(users)), minlength=len(users))[inverse]
        for name, values in prepared.items():
            draws[name][i] = np.mean([weighted_ap(v, weights) for v in values])
    def report(values, samples):
        return {"mean_ap": float(values.mean()), "per_seed_ap": values.tolist(),
                "seed_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                "ci95": np.quantile(samples, [.025, .975]).tolist()}
    result = {"status": "PASS", "variant": args.variant, "n": len(y), "positives": int(y.sum()),
              "users": len(users), "seeds": SEEDS, "bootstrap_draws": 2000,
              "estimand": "mean of per-seed APs, fixed scores, paired user bootstrap",
              "models": {name: {**report(ap[name], draws[name]),
                         "auc_mean": float(np.mean([roc_auc_score(y, score) for score in scores]))}
                         for name, scores in banks.items()},
              "contrasts": {f"{a}_minus_{b}": report(ap[a] - ap[b], draws[a] - draws[b])
                         for a, b in (("official", "strict"), ("official", "timing"), ("strict", "timing"))},
              "receipts": receipts, "timing_sha256": sha(timing_path), "training_identity": common,
              "ignored_macos_sidecars_not_read_by_loader": ignored_metadata}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"variant": args.variant, "models": result["models"], "contrasts": result["contrasts"]}))


if __name__ == "__main__":
    main()
