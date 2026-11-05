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
assert k["counts"]["test"]["n"] == 487065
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
native = read("kuaisar_features")
assert native["status"] == "RUN_COMPLETE"
assert native["n"] == 180000 and native["positives"] == 673 and native["users"] == 9846
assert len(native["identity"]["seeds"]) == 5
for contrast in native["contrasts"].values():
    assert math.isclose(contrast["delta"], native["ap"][contrast["main"]] - native["ap"][contrast["ref"]], abs_tol=1e-12)
assert native["contrasts"]["cardinality_state"]["ci95"][0] > 0
assert native["contrasts"]["category_alignment"]["ci95"][0] < 0 < native["contrasts"]["category_alignment"]["ci95"][1]
with (ROOT / "fig2_predictable_attributable_source.csv").open() as f:
    rows = list(csv.DictReader(f))
for panel, measure, key in (("a", "state vs frequency", "state_frequency"),
                            ("a", "count vs state", "cardinality_state"),
                            ("c", "category vs exact-count shuffle", "category_alignment")):
    row = next(x for x in rows if x["panel"] == panel and x["measure"] == measure)
    contrast = native["contrasts"][key]
    assert math.isclose(float(row["point"]), contrast["delta"], abs_tol=1e-12)
    assert math.isclose(float(row["low"]), contrast["ci95"][0], abs_tol=1e-12)
    assert math.isclose(float(row["high"]), contrast["ci95"][1], abs_tol=1e-12)
print("CURRENT_EVIDENCE_PASS")

p = read("query_trained_projection")
assert p["status"] == "RUN_COMPLETE" and p["test_targets"] == 1504 and p["swap_targets"] == 1023
assert len(p["selected"]) == 3
assert k["n_test_users"] == 15527
assert math.isclose(k["test_ap"]["official"], 0.8892450240500327, abs_tol=1e-12)
assert k["contrasts"]["official_minus_strict"]["ci95"][0] > 0
for name in ("F5_FULL_BOOTSTRAP_AUDIT", "F5_CHECKPOINT_REPLAY", "F7_RESULT_AUDIT", "F7_CHECKPOINT_REPLAY"):
    assert read(name)["status"] == "PASS"
print("FOLLOWUP_EVIDENCE_PASS")
