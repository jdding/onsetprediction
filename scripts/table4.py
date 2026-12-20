#!/usr/bin/env python3
"""Reproduce Table 4 from Qilin core predictions or check the released means."""
import argparse
import csv
import json
import math
from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path
from statistics import mean

SEEDS = (20261028, 20261029, 20261030)
ARMS = ("official", "strict")
BINS = {"0": (0, 0), "1": (1, 1), "2-4": (2, 4), "5-9": (5, 9), "10": (10, 10)}
RESULT = Path(__file__).resolve().parents[1] / "results/current/qilin_pending_slots.json"


def read_csv(path, field, convert):
    values = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["user_id"]), int(row["request_time_ms"])
            label = int(row["label"])
            value = convert(row[field])
            if key in values or label not in (0, 1) or not math.isfinite(value):
                raise ValueError(f"Invalid or duplicate anchor in {path.name}")
            values[key] = label, value
    return values


def history_counts(history, test):
    """Select the ten most recent eligible requests before checking resolution."""
    prior = defaultdict(lambda: deque(maxlen=10))
    counts = {}
    for key in sorted(history):
        user, time = key
        label, resolved = history[key]
        if resolved < time:
            raise ValueError("Resolution precedes the request")
        if key in test:
            if label != test[key]:
                raise ValueError("Target mismatch between history and test")
            counts[key] = (sum(t > time for t in prior[user]), prior[user].count(time))
        prior[user].append(resolved)
    if counts.keys() != test.keys():
        raise ValueError("Test anchor missing from all_data.csv")
    return counts


def pending_counts(history, test):
    return {k: n for k, (n, _) in history_counts(history, test).items()}


def average_precision(keys, labels, scores):
    """Integrate precision at distinct score thresholds, including all ties."""
    ranked = sorted(keys, key=scores.get, reverse=True)
    hits = seen = area = 0
    for _, block in groupby(ranked, key=scores.get):
        tied = list(block)
        positives = sum(labels[k] for k in tied)
        hits += positives
        seen += len(tied)
        area += positives * hits / seen
    if hits == 0:
        raise ValueError("No positive anchors in AP group")
    return area / hits


def score_files(runs, labels):
    for arm in ARMS:
        for seed in SEEDS:
            path = runs / f"{arm}_seed_{seed}" / "test_scores.csv"
            frame = read_csv(path, "score", float)
            if {k: y for k, (y, _) in frame.items()} != labels:
                raise ValueError(f"Score keys or labels differ for {arm}, seed {seed}")
            scores = {k: s for k, (_, s) in frame.items()}
            yield arm, seed, scores


def replay(data, runs):
    labels = {k: y for k, (y, _) in read_csv(data / "test.csv", "label", int).items()}
    counts = pending_counts(read_csv(data / "all_data.csv", "observable_time_ms", int), labels)
    groups = {name: [k for k, n in counts.items() if low <= n <= high]
              for name, (low, high) in BINS.items()}
    rows = {name: dict(anchors=len(keys), positives=sum(labels[k] for k in keys),
                       official={}, strict={}) for name, keys in groups.items()}
    for arm, seed, scores in score_files(runs, labels):
        for name, keys in groups.items():
            rows[name][arm][str(seed)] = average_precision(keys, labels, scores)
    return dict(pending_slots=sum(counts.values()), groups=rows)


def table(result):
    rows = result["groups"]
    if set(rows) != set(BINS) or result["pending_slots"] != 35200:
        raise ValueError("Unexpected Qilin split or pending count")
    for name in BINS:
        row = rows[name]
        for arm in ARMS:
            if (set(row[arm]) != set(map(str, SEEDS))
                    or not all(0 <= ap <= 1 for ap in row[arm].values())):
                raise ValueError(f"Invalid APs for {name}, {arm}")
        early, gated = (mean(row[a].values()) for a in ARMS)
        yield (name, row["anchors"], row["positives"],
               f"{early:.3f}", f"{gated:.3f}", f"{early - gated:+.3f}")


def matches_paper(actual, strict):
    reference = [
        ("0", 6315, 1122, "0.245", "0.251", "-0.006"),
        ("1", 2120, 421, "0.619", "0.265", "+0.353"),
        ("2-4", 2379, 516, "0.754", "0.277", "+0.477"),
        ("5-9", 1380, 316, "0.884", "0.249", "+0.635"),
        ("10", 1740, 457, "1.000", "0.263", "+0.737"),
    ]
    if [r[:3] for r in actual] != [r[:3] for r in reference]:
        raise ValueError("Table 4 anchor or positive counts differ from the paper")
    if strict and actual != reference:
        raise ValueError("Table 4 differs from the paper at printed precision")
    return actual == reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Prepared dense Qilin directory")
    parser.add_argument("--runs", type=Path, help="Directory with the six core runs")
    parser.add_argument("--out", type=Path, help="Optional aggregate JSON for a local replay")
    parser.add_argument("--strict-paper-check", action="store_true",
                        help="Require local APs to match the paper at printed precision")
    args = parser.parse_args()
    if bool(args.data) != bool(args.runs) or (args.out and not args.data):
        parser.error("Provide both --data and --runs for replay or omit all flags")
    if args.data:
        result = replay(args.data, args.runs)
        print("Table 4 from six local score files")
    else:
        result = json.loads(RESULT.read_text())
        print("Table 4 from released group APs")
    print("Pending  Anchors  Positives  Event-time  Resolved  Delta AP")
    actual = list(table(result))
    for row in actual:
        print("{:>7}  {:7}  {:9}  {:>10}  {:>8}  {:>8}".format(*row))
    matched = matches_paper(actual, strict=args.strict_paper_check or not args.data)
    if args.out:
        with args.out.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    if matched:
        print("TABLE4_PASS")
    else:
        print("TABLE4_REPLAY_DIFFERENT_SCORES: local APs differ at printed precision")


if __name__ == "__main__":
    main()
