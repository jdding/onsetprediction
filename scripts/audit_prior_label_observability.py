#!/usr/bin/env python3
"""Measure how often earlier requests have unresolved labels at prediction time."""

from __future__ import annotations

import argparse
import csv
import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_int(value: str) -> int:
    return int(float(value))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--history", type=Path, required=True, help="CSV of prior requests")
    parser.add_argument("--anchors", type=Path, required=True, help="CSV of prediction requests with binary labels")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON with counts and rates")
    parser.add_argument("--user-col", default="user_id", help="User identifier in both CSVs")
    parser.add_argument("--time-col", default="request_time_ms", help="Request time in milliseconds in both CSVs")
    parser.add_argument("--label-col", default="label", help="Binary outcome in the prediction CSV")
    availability = parser.add_mutually_exclusive_group(required=True)
    availability.add_argument("--observable-col", help="History column with label resolution times in milliseconds")
    availability.add_argument("--window-seconds", type=float, help="Fixed delay from request to label availability in seconds")
    parser.add_argument("--session-len", type=int, default=10, help="Maximum earlier requests per user and prediction")
    args = parser.parse_args()
    if args.observable_col == "":
        parser.error("--observable-col needs a column name")

    history = read_csv(args.history)
    anchors = read_csv(args.anchors)
    by_user: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in history:
        event_time = as_int(row[args.time_col])
        if args.observable_col:
            observable_time = as_int(row[args.observable_col])
        else:
            observable_time = event_time + int(args.window_seconds * 1000)
        by_user[row[args.user_col]].append((event_time, observable_time))
    for rows in by_user.values():
        rows.sort(key=lambda item: item[0])
    times = {user: [item[0] for item in rows] for user, rows in by_user.items()}

    totals = defaultdict(int)
    for row in anchors:
        user = row[args.user_col]
        current = as_int(row[args.time_col])
        prior = by_user.get(user, [])
        end = bisect_left(times.get(user, []), current)
        window = prior[max(0, end - args.session_len):end]
        unresolved = sum(observable_time > current for _, observable_time in window)
        totals["rows"] += 1
        totals["positive_rows"] += int(as_int(row[args.label_col]) == 1)
        totals["rows_with_prior"] += int(bool(window))
        totals["rows_with_unresolved"] += int(unresolved > 0)
        totals["total_prior_label_slots"] += len(window)
        totals["unresolved_prior_label_slots"] += unresolved
        totals["max_unresolved_slots_in_row"] = max(
            totals["max_unresolved_slots_in_row"], unresolved
        )

    rows_n = max(1, totals["rows"])
    slots_n = max(1, totals["total_prior_label_slots"])
    result = {
        "schema": "r2s_audit.prior_label_observability.v1",
        "history": str(args.history),
        "anchors": str(args.anchors),
        "session_len": args.session_len,
        "observability_rule": (
            f"{args.observable_col} <= current anchor time"
            if args.observable_col
            else f"prior time + {args.window_seconds:g}s <= current anchor time"
        ),
        "results": {
            **{key: int(value) for key, value in totals.items()},
            "positive_rate": totals["positive_rows"] / rows_n,
            "row_unresolved_rate": totals["rows_with_unresolved"] / rows_n,
            "unresolved_slot_rate": totals["unresolved_prior_label_slots"] / slots_n,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
