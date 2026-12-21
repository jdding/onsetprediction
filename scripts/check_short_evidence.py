"""Display Tables 1–3 and verify the Figure 2 data and Qilin label counts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
METRICS = {"event_time": "official", "resolved": "strict", "timing": "timing"}
FEATURES = {
    "event_time": "timing_plus_official_state",
    "resolved": "timing_plus_strict_state",
    "timing": "timing_only",
}


def read(path):
    return json.loads((ROOT / path).read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, label):
    check(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
          f"{label}: {actual} differs from source value {expected}")


def check_comparison(label, row, source_metrics, delta, interval):
    for mode, (ap, auc) in source_metrics.items():
        same(row["ap"][mode], ap, f"{label} {mode} AP")
        same(row["auc"][mode], auc, f"{label} {mode} AUC")
    same(row["event_minus_resolved"]["delta_ap"], delta, f"{label} paired difference")
    same(row["ap"]["event_time"] - row["ap"]["resolved"], delta, f"{label} AP difference")
    check(row["event_minus_resolved"]["ci95"] == interval, f"{label}: paired interval differs")
    ap = row["ap"]
    signed_delta = f"{delta:+.3f}" if delta else "0.000"
    return (f"{label} | {ap['event_time']:.3f} | {ap['resolved']:.3f} | "
            f"{ap['timing']:.3f} | {signed_delta} [{interval[0]:.3f}, {interval[1]:.3f}]")


def tabular_comparison(label, row, source, model):
    results = {r["feature_set"]: r for r in source["rows"] if r["model"] == model}
    metrics = {mode: (results[key]["ap"], results[key]["auc"]) for mode, key in FEATURES.items()}
    gap, = (r for r in source["paired_deltas"]
            if r["model"] == model and r["contrast"] == "official_minus_strict")
    check(gap["n_boot"] == 2000, f"{label}: paired bootstrap count differs")
    return check_comparison(label, row, metrics, gap["delta_ap"], gap["delta_ap_ci95"])


def check_ties(tie, core):
    """Link the one-row sensitivity analysis to the exact Table 2 fits."""
    hashes = {name: run["score_sha256"] for name, run in core["receipts"].items()}
    check(tie["seeds"] == core["seeds"] and tie["score_sha256"] == hashes
          and tie["timing_sha256"] == core["timing_sha256"], "Tie analysis uses different scores")
    for split, slots in (("train", 3), ("valid", 0), ("test", 4)):
        n = int(slots > 0)
        check(tie["equal_timestamp"][split] == dict(slots=slots, anchors=n, target_ties=1, both=n),
              f"Unexpected {split} ties")
    check(tie["test_rows_after_excluding_tied"] == core["n"] - 1
          and tie["positives_after_excluding_tied"] == core["positives"] - 1
          and tie["users_after_excluding_tied"] == core["users"], "Unexpected exclusion cohort")
    check(tie["bootstrap_replicates"] == 2000 and tie["bootstrap_unit"] == "user",
          "Unexpected bootstrap design")
    ap = tie["per_seed_ap"]
    changes = []
    for arm in METRICS.values():
        model = core["models"][arm]
        baseline = tie["baseline_per_seed_ap"][arm]
        check(len(baseline) == len(ap[arm]) == len(model["per_seed_ap"]), "Inconsistent seed count")
        for before, after, original in zip(baseline, ap[arm], model["per_seed_ap"]):
            same(before, original, f"{arm} baseline AP")
            check(0 <= after <= 1 and abs(after - before) < 0.001, f"{arm} exclusion AP drift")
        same(mean(ap[arm]), tie["mean_ap"][arm], f"{arm} exclusion mean")
        changes.append(abs(mean(ap[arm]) - model["mean_ap"]))
    same(max(changes), tie["maximum_absolute_change_in_mean_ap"], "Change after exclusion")
    check(max(changes) < 0.00002, "Unexpected sensitivity to one anchor")
    for a, b in (("official", "strict"), ("official", "timing"), ("strict", "timing")):
        gap = tie["contrasts"][f"{a}_minus_{b}"]
        delta = mean(ap[a]) - mean(ap[b])
        same(delta, gap["mean_delta_ap"], f"{a} minus {b}")
        lo, hi = gap["ci95"]
        check(lo <= delta <= hi, "Unexpected tie interval")
    bounds = tie["full_test_gated_ap_if_tied_positive_ranked_first"]
    check(len(bounds) == 3 and round(max(bounds), 3) == 0.259, "Unexpected test-only bound")
    for k, bound in enumerate(bounds):
        check(ap["official"][k] > ap["timing"][0] > ap["strict"][k]
              and core["models"]["strict"]["per_seed_ap"][k] <= bound < core["models"]["timing"]["mean_ap"],
              "Unexpected ordering after exclusion or rescoring")


def check_boundaries():
    split = read("docs/qilin_split.json")
    mature = read("results/current/qilin_transparent_asof.json")["maturity_counts"]
    check(split["mature_populations"] == mature, "Mature population mismatch")
    for part, key in (("train", "train_as_of_q60"), ("valid", "valid_as_of_q70"), ("test", "test")):
        before = split["populations"]["QILIN_NHP_GLOBAL_Q70_HISTORY_RICH_" + part.upper()]
        check(before["rows"] - mature[key]["rows"] == mature.get(f"dropped_{part}_unmature", 0)
              and before["positives"] >= mature[key]["positives"], f"{part} maturity counts")
    tail = read("results/current/qilin_full_test_tail.json")
    strata = read(tail["source"])
    detail = strata["tail_sensitivity"]
    check(tail["full_test"] == strata["full_test"] == split["populations"]["QILIN_F2S_Q70_FULL_TEST"]["rows"]
          and tail["excluded"] == detail["split_counts"]["test"] == 2
          and tail["retained"] == tail["full_test"] - 2, "Unexpected test-tail counts")
    for cohort in ("core", "six_hour"):
        check(tail["in_test_by_cohort"][cohort] == detail["cohort_memberships"][cohort]["test"] == 0,
              f"Tail cases in {cohort}")
    check_ties(read("results/current/qilin_timestamp_tie.json"), read("results/current/qilin_matched_pair.json"))
    print("Qilin split cutoffs, log-end exclusions and timestamp sensitivity verified.")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    summary = read("results/current/wsdm_short_summary.json")
    required = {"docs/qilin_split.json"} | {
        f"results/current/qilin_{name}.json" for name in (
            "timestamp_tie", "matched_pair", "transparent_asof", "full_test_tail",
            "history_time_strata", "pending_slots")
    }
    check(required <= summary["source_sha256"].keys(), "Missing Qilin source checksum")
    for filename, checksum in summary["source_sha256"].items():
        check(hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == checksum,
              f"Source checksum differs: {filename}")
    populations = summary["paired_populations"]
    check([r["id"] for r in populations] == ["qilin_dense", "qilin_start", "qilin_six_hour", "kuaisar_30min"],
          "Expected the four Table 1 populations")
    comparisons = []
    figure_points = {}
    print("Table 1. Population | Test anchors | Positives | Users")
    for row in populations:
        source = read(row["source"])
        label = f"{row['population']} / {row['reader']}"
        if row["reader"] == "NHP-OAM":
            counts = [source["n"], source["positives"], source["users"]]
            models = source["models"]
            check(len(source["seeds"]) == row["fits"] == 3 and source["bootstrap_draws"] == 2000, label)
            metrics = {k: (models[v]["mean_ap"], models[v]["auc_mean"]) for k, v in METRICS.items()}
            gap = source["contrasts"]["official_minus_strict"]
            comparisons.append(check_comparison(label, row, metrics, gap["mean_ap"], gap["ci95"]))
            if row["id"] == "qilin_dense":
                event, resolved = (models[v]["per_seed_ap"] for v in ("official", "strict"))
                check(len(event) == len(resolved) == 3 and all(
                    e > metrics["timing"][0] > r for e, r in zip(event, resolved)
                ), "Dense Qilin: expected a reversal at each of three seeds")
                figure_points[(row["population"], row["reader"])] = row["ap"]
                for key, model, name in [("qilin_dense_hgbdt", "hgbdt", "HGBDT"),
                                         ("qilin_dense_logistic", "logistic", "Logistic regression")]:
                    other = summary[key]
                    tabular = read(other["source"])
                    check([tabular["maturity_counts"]["test"][k] for k in ("rows", "positives", "users")]
                          == counts, f"{name}: population differs")
                    comparisons.append(tabular_comparison(f"Qilin dense / {name}", other, tabular, model))
                    if model == "hgbdt":
                        figure_points[(row["population"], name)] = other["ap"]
        elif row["id"] == "qilin_start":
            counts = [source["maturity_counts"]["test"][k] for k in ("rows", "positives", "users")]
            check(source["state_audit"]["test"]["unresolved_slots"] == 0, label)
            comparisons.append(tabular_comparison(label, row, source, "hgbdt"))
            figure_points[(row["population"], row["reader"])] = row["ap"]
        else:
            counts = [source["counts"]["test"]["n"], source["counts"]["test"]["positives"], source["n_test_users"]]
            metrics = {k: (source["test_ap"][v], source["test_auc"][v]) for k, v in METRICS.items()}
            gap = source["contrasts"]["official_minus_strict"]
            check(source["identity"]["bootstrap_replicates"] == 2000, label)
            comparisons.append(check_comparison(label, row, metrics, gap["delta_ap"], gap["ci95"]))
        check(counts == [row["n"], row["positives"], row["users"]], f"{label}: population differs")
        print(row["population"], *counts, sep=" | ")

    print("\nTable 2. Population / predictor | Event-time AP | Resolved AP | Timing AP | Paired difference [95% CI]")
    print("\n".join(comparisons))
    print("\nTable 3. History-only encoder | AP [95% CI] | Seed SD | AUC")
    encoders = read("results/current/qilin_sequence_models.json")
    for key, name in [("sasrec", "SASRec"), ("tisasrec", "TiSASRec"), ("thp", "THP"), ("sahp", "SAHP")]:
        encoder = encoders[key]
        seed_ap, seed_auc = encoder["per_seed_ap"], encoder["per_seed_auc"]
        check(len(seed_ap) == len(seed_auc) == 3, name)
        same(mean(seed_ap), encoder["ap_mean"], name)
        same(mean(seed_auc), encoder["auc_mean"], name)
        same(stdev(seed_ap), encoder["ap_seed_sd"], name)
        lo, hi = encoder["ap_ci95"]
        print(f"{name} | {mean(seed_ap):.3f} [{lo:.3f}, {hi:.3f}] | {stdev(seed_ap):.3f} | {mean(seed_auc):.3f}")

    with (ROOT / "results/figure_source/figure2_short.csv").open(newline="") as file:
        for point in csv.DictReader(file):
            key = (point["population"], point["predictor"])
            ap = figure_points.pop(key)
            for mode in ("event_time", "resolved"):
                same(float(point[f"{mode}_ap"]), ap[mode], str(key))
                if point["population"] == "Qilin dense":
                    lo, hi = (float(point[f"{mode}_{bound}"]) for bound in ("low", "high"))
                    check(0 <= lo <= ap[mode] <= hi <= 1, f"{key}: invalid AP interval")
                else:
                    check(not point[f"{mode}_low"] and not point[f"{mode}_high"], str(key))
            if point["population"] == "Qilin dense":
                same(float(point["dense_timing_ap"]), ap["timing"], str(key))
            else:
                check(not point["dense_timing_ap"], "Timing reference applies only to dense anchors")
    check(not figure_points, "Some Figure 2 points are missing")
    trace = read(summary["qilin_dense_hgbdt"]["source"])["state_audit"]["test"]
    check(trace["unresolved_positive_slots"] == trace["same_future_search_slots"] == 8522,
          "Unexpected positive-slot trace")
    print(f"\nFigure 2 and slot trace verified ({trace['same_future_search_slots']:,} shared-search slots).")
    check_boundaries()
    print("Tables 1–3 agree with the released aggregates.")


if __name__ == "__main__":
    main()
