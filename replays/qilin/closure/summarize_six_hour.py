#!/usr/bin/env python3
"""Validate six corrected fits and compare their held-out scores to matched timing."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from audit_strata import HERE, ROOT, KEYS, SEEDS, BOOTSTRAPS, pair_metrics, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--timing", type=Path, default=ROOT / "data/processed/pb_r2s64_window_sensitivity/timing_scores.csv")
    parser.add_argument("--prepared-data", type=Path, default=ROOT / "data/processed/pb_r2s64_window_sensitivity/data")
    parser.add_argument("--output", type=Path, default=HERE / "SIX_HOUR_PAIRED_SUMMARY.json")
    args = parser.parse_args()
    timing = pd.read_csv(args.timing).sort_values(KEYS[:2]).reset_index(drop=True)
    assert len(timing) == 10335 and int(timing.label.sum()) == 2345
    assert not timing.duplicated(KEYS[:2]).any() and np.isfinite(timing.score).all()
    timing = timing.rename(columns={"score": "timing"})
    columns = {"timing": ["timing"]}
    common = None
    receipts = {}
    for arm in ("official", "strict"):
        columns[arm] = []
        for seed in SEEDS:
            fit = args.runs / f"onsetcheck-rj1-six-hour-{seed}" / f"{arm}_seed_{seed}"
            receipt = json.loads((fit / "complete.json").read_text())
            identity = receipt["identity"]
            assert receipt["status"] == "RUN_COMPLETE"
            assert identity["arm"] == arm and identity["seed"] == seed and not identity["smoke"]
            config = {k: v for k, v in identity.items() if k not in ("arm", "seed")}
            if common is None:
                common = config
            assert config == common
            assert max(receipt["epochs"], key=lambda e: e["valid_ap"])["epoch"] == receipt["best_epoch"]
            path = fit / "test_scores.csv"
            assert sha(path) == receipt["score_sha256"]
            assert sha(fit / "best.pt") == receipt["best_sha256"]
            f = pd.read_csv(path).sort_values(KEYS[:2]).reset_index(drop=True)
            pd.testing.assert_frame_equal(timing[KEYS], f[KEYS])
            assert np.isfinite(f.score).all()
            assert abs(average_precision_score(f.label, f.score) - receipt["test_ap"]) < 1e-12
            name = f"{arm}_{seed}"
            timing[name] = f.score
            columns[arm].append(name)
            receipts[name] = sha(fit / "complete.json")
    # macOS archive metadata may accompany the nine files consumed by the loader.
    inputs = {name: digest for name, digest in common["inputs"].items() if not name.startswith("._")}
    expected_names = {"all_data.csv", "train.csv", "valid.csv", "test.csv",
                      "item2id.pkl", "user2id.pkl", "rec_sequence.pickle",
                      "src_sequence.pickle", "query_sequence.pickle"}
    assert set(inputs) == expected_names
    for name, expected in inputs.items():
        assert sha(args.prepared_data / name) == expected, name
    sources = {name: digest for name, digest in common["source"].items()
               if not Path(name).name.startswith("._")}
    assert len(sources) == 15
    for name, expected in sources.items():
        assert sha(ROOT / name) == expected, name
    result = {
        "status": "PASS", "seeds": SEEDS, "bootstrap_replicates": BOOTSTRAPS,
        "window_hours": 6, "min_observed_history_hours": 6,
        "scope": "bounded inputs, minimum observed age, and eligible mature cohort",
        "timing_sha256": sha(args.timing), "receipt_sha256": receipts,
        **pair_metrics(timing, columns),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"ap": result["ap"], "contrasts": result["contrasts"]}, indent=2))


if __name__ == "__main__":
    main()
