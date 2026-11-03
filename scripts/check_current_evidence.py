#!/usr/bin/env python3
"""Check that the published aggregate evidence agrees across the current views."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/current"


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


q = read("qilin_matched_pair")
s = read("qilin_history_time_strata")
w = read("qilin_six_hour")
k = read("kuaisar_fixed_horizon")
assert q["status"] == s["status"] == w["status"] == "PASS"
assert k["status"] == "RUN_COMPLETE"
assert q["n_test"] == s["core"]["n"] == 13934
assert s["full_test"] == 28363 and w["n"] == 10335
assert k["counts"]["test"]["n"] == 14782
assert read("qilin_full_test_tail")["excluded"] == 2
for model, values in q["models"].items():
    assert math.isclose(values["mean_ap"], s["core"]["ap"][model], abs_tol=1e-12)
for band in ("age_group", "time_decile"):
    group = [x for x in s["strata"] if x["dimension"] == band]
    assert sum(x["n"] for x in group) == q["n_test"]
    assert sum(x["all_n"] for x in group) == s["full_test"]
for a in (q, w):
    assert a["contrasts"]["official_minus_timing"]["ci95"][0] > 0
    assert a["contrasts"]["strict_minus_timing"]["ci95"][1] < 0
with (ROOT / "fig2_predictable_attributable_source.csv").open() as f:
    row = next(x for x in csv.DictReader(f) if x["measure"] == "NHP-OAM")
    for model in ("strict", "official"):
        assert float(row[model]) == q["models"][model]["mean_ap"]
print("CURRENT_EVIDENCE_PASS")
