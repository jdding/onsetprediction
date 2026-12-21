#!/usr/bin/env python3
"""Compute history positions for synthetic Qilin requests using only strictly earlier events."""

import argparse
import json
from bisect import bisect_left
from pathlib import Path

root = Path(__file__).resolve().parents[1]
fixture = json.loads((root / "tests/fixtures/qilin_oamd_bridge_fixture.json").read_text())
histories = fixture["histories"]
actual = []
for anchor in fixture["anchors"]:
    user = str(anchor["user_id"])
    time = anchor["request_time_ms"]
    rec_prior = bisect_left(histories[user]["rec_times_ms"], time)
    src_prior = bisect_left(histories[user]["src_times_ms"], time)
    query_prior = bisect_left(histories[user]["query_times_ms"], time)
    actual.append({
        "user_id": anchor["user_id"], "request_time_ms": time,
        "label": anchor["label"],
        "rec_pos": rec_prior + 1 if rec_prior else 0,
        "src_pos": src_prior, "query_pos": query_prior,
    })
if actual != fixture["expected_bridge_rows"]:
    raise SystemExit(f"BRIDGE_FIXTURE_FAIL: {actual}")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=root / "derived/bridge_fixture_rows.json",
                    help="Destination JSON for the computed history positions")
args = parser.parse_args()
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(actual, indent=2) + "\n")
print("BRIDGE_FIXTURE_PASS")
