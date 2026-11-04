"""Check versioned repaired aggregates without user-level data."""
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results/repaired_20261105"
for variant, n, positives in [("core", 13934, 2832), ("six_hour", 10335, 2345)]:
    r = json.loads((root / f"qilin_{variant}.json").read_text())
    assert r["status"] == "PASS" and r["n"] == n and r["positives"] == positives
    assert r["seeds"] == [20261028, 20261029, 20261030]
    assert len(r["receipts"]) == 6
    assert r["model_source_sha256"] == "0c6219836f20adad842f4f4750c4111ce20cdb699d01ac75b8e4f5ee9a39734f"
    for name, values in r["models"].items():
        assert all(0 <= v <= 1 for v in values["per_seed_ap"])
        assert math.isclose(values["mean_ap"], sum(values["per_seed_ap"]) / len(values["per_seed_ap"]), abs_tol=1e-12)
    for key, values in r["contrasts"].items():
        a, b = key.split("_minus_")
        assert math.isclose(values["mean_ap"], r["models"][a]["mean_ap"] - r["models"][b]["mean_ap"], abs_tol=1e-12)
        assert -1 <= values["ci95"][0] <= values["ci95"][1] <= 1
native = json.loads((root / "native_reproduction.json").read_text())
assert native["models_refitted"] == 50 and native["all_prediction_arrays_exact"]
assert native["score_sha256"] == native["prior_score_sha256"]
archive = json.loads((root / "archive_checkpoint_replay.json").read_text())
assert archive["checkpoints"] == 12 and archive["max_abs_error"] == 0
strata = json.loads((root / "qilin_strata.json").read_text())
core = json.loads((root / "qilin_core.json").read_text())
for model, ap in strata["core"]["ap"].items():
    assert math.isclose(ap, core["models"][model]["mean_ap"], abs_tol=1e-12)
print("REPAIRED_EVIDENCE_PASS")
