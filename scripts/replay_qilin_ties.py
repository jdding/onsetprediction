"""Estimate the AP gap after excluding tied Qilin timestamps. Write the results to standard output as JSON."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from bootstrap_metrics import prepare, weighted_ap
from table4 import ARMS, SEEDS, average_precision, history_counts, read_csv, score_files


def paired_intervals(keys, labels, scores):
    """Use the same resampled users in all seven score vectors."""
    users, cluster = np.unique([k[0] for k in keys], return_inverse=True)
    y = np.array([labels[k] for k in keys])
    bank = {arm: [prepare(y, np.array([s[k] for k in keys])) for s in vectors]
            for arm, vectors in scores.items()}
    rng = np.random.default_rng(SEEDS[0])
    draws = {arm: np.empty(2000) for arm in bank}
    for i in range(2000):
        sample = rng.integers(len(users), size=len(users))
        w = np.bincount(sample, minlength=len(users))[cluster]
        for arm, vectors in bank.items():
            draws[arm][i] = mean(weighted_ap(v, w) for v in vectors)
    return draws


def replay(data, runs, timing):
    history = read_csv(data / "all_data.csv", "observable_time_ms", int)
    equal = {}
    for split in ("train", "valid", "test"):
        labels = {k: y for k, (y, _) in read_csv(data / f"{split}.csv", "label", int).items()}
        counts = history_counts(history, labels)
        target = {k for k in labels if labels[k] and history[k][1] == k[1]}
        tied = {k for k, (_, n) in counts.items() if n}
        equal[split] = dict(slots=sum(n for _, n in counts.values()), anchors=len(tied),
                            target_ties=len(target), both=len(target & tied))

    # Only the test split is scored. For this cohort the two flags coincide.
    if len(target) != 1 or target != tied:
        raise ValueError("The single-positive bound requires exactly one shared test tie")
    key, = target
    keep = sorted(labels.keys() - target - tied)
    base = read_csv(timing, "hgbdt__timing_only", float)
    if {k: y for k, (y, _) in base.items()} != labels:
        raise ValueError("Timing keys or labels differ from the test split")
    scores = {"timing": [{k: s for k, (_, s) in base.items()}], **{arm: [] for arm in ARMS}}
    hashes = {}
    for arm, seed, vector in score_files(runs, labels):
        scores[arm].append(vector)
        name = f"{arm}_seed_{seed}"
        hashes[name] = hashlib.sha256((runs / name / "test_scores.csv").read_bytes()).hexdigest()

    def aps(keys):
        return {a: [average_precision(keys, labels, s) for s in vectors]
                for a, vectors in scores.items()}

    before, after = aps(labels), aps(keep)
    means = {a: mean(v) for a, v in after.items()}
    bounds = []
    for vector in scores["strict"]:
        top = vector.copy()
        top[key] = float("inf")  # Rank this positive alone above all other scores.
        bounds.append(average_precision(labels, labels, top))
    draws = paired_intervals(keep, labels, scores)
    gaps = {}
    for a, b in (("official", "strict"), ("official", "timing"), ("strict", "timing")):
        gaps[f"{a}_minus_{b}"] = dict(mean_delta_ap=means[a] - means[b],
                                     ci95=np.quantile(draws[a] - draws[b], [.025, .975]).tolist())
    return dict(seeds=list(SEEDS), score_sha256=hashes,
                timing_sha256=hashlib.sha256(timing.read_bytes()).hexdigest(),
                equal_timestamp=equal, baseline_per_seed_ap=before,
                test_rows_after_excluding_tied=len(keep),
                positives_after_excluding_tied=sum(labels[k] for k in keep),
                users_after_excluding_tied=len({k[0] for k in keep}),
                per_seed_ap=after, mean_ap=means, contrasts=gaps,
                bootstrap_replicates=2000, bootstrap_unit="user",
                maximum_absolute_change_in_mean_ap=max(abs(mean(before[a]) - means[a]) for a in means),
                full_test_gated_ap_if_tied_positive_ranked_first=bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared dense Qilin directory")
    parser.add_argument("--runs", type=Path, required=True, help="Directory containing the six dense NHP-OAM runs")
    parser.add_argument("--timing", type=Path, required=True, help="Timing baseline scores (CSV)")
    args = parser.parse_args()
    print(json.dumps(replay(args.data, args.runs, args.timing), indent=2))
