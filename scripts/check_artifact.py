#!/usr/bin/env python3
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def approx(value: str, expected: float, tol: float = 5e-4) -> None:
    actual = float(value)
    if abs(actual - expected) > tol:
        raise AssertionError(f"expected {expected}, observed {actual}")


def main() -> None:
    bridge_source = (ROOT / "scripts/build_qilin_oamd_bridge.py").read_text()
    runner_source = (ROOT / "scripts/run_registered_nhp_oam_audit.py").read_text()
    assert 'split_contract == "global_q70_then_history"' in bridge_source
    assert 'bridge["request_time_ms"].quantile([0.60, 0.70])' in bridge_source
    assert '--split-contract' in runner_source
    assert 'default="global_q70_then_history"' in runner_source
    assert 'PB_WSDM2027_GLOBAL_Q70_COHORT_SPEC_20260710' in runner_source
    frozen_spec = json.loads((ROOT / "docs/frozen_data_spec.json").read_text())
    assert frozen_spec["populations"]["QILIN_NHP_GLOBAL_Q70_HISTORY_RICH_TEST"]["rows"] == 13934
    task = read_csv("results/table_source/task_contract.csv")
    assert {row["dataset"] for row in task} == {"KuaiSAR", "Qilin", "Qilin eligible"}
    model = {row["display"]: row for row in read_csv("results/table_source/model_contract_ladder.csv")}
    approx(model["Official NHP-OAM ens."]["ap"], 0.718546)
    approx(model["Observable timing ref."]["ap"], 0.430712)
    approx(model["No-content timing, resolved labels"]["ap"], 0.261227)
    card = {row["field"]: row for row in read_csv("results/table_source/onset_source_localization_card.csv")}
    assert "bridge-count HGBDT AP=0.354" in card["propensity control"]["value"]
    assert "official=0.741" in card["transparent contract probe"]["value"]
    assert "strict=0.262" in card["transparent contract probe"]["value"]
    assert "point direction=8/8" in card["stratified stability"]["value"]
    assert "delta=+0.006 AP" in card["audit sensitivity calibration"]["value"]
    assert "delta=+0.020 AP" in card["audit sensitivity calibration"]["value"]
    assert "+0.068" in card["query-swap selection stability"]["value"]
    assert "state-frequency delta AP=+0.016" in card["cross-log calibration"]["value"]
    schema = json.loads((ROOT / "docs/onset_source_localization_card_schema.json").read_text())
    template = read_csv("docs/onset_source_localization_card_template.csv")
    assert schema["schema"] == "r2s_audit.onset_source_localization_card.v1"
    assert [row["field"] for row in template] == [row["field"] for row in card.values()]
    transparent = {
        (row["model"], row["feature_set"]): row
        for row in read_csv("results/table_source/paper_b_r2s42_transparent_contract_probe.csv")
    }
    approx(transparent[("logistic", "official_state_only")]["ap"], 0.740742)
    approx(transparent[("logistic", "strict_state_only")]["ap"], 0.262057)
    approx(transparent[("logistic", "permuted_state_only")]["ap"], 0.218607)
    transparent_delta = next(
        row for row in read_csv("results/table_source/paper_b_r2s42_transparent_contract_deltas.csv")
        if row["model"] == "logistic" and row["contrast"] == "official_minus_strict"
    )
    approx(transparent_delta["delta_ap"], 0.360260)
    assert ast.literal_eval(transparent_delta["delta_ap_ci95"])[0] > 0
    stability = read_csv("results/table_source/paper_b_r2s43_history_activity_stability.csv")
    stability_map = {
        (row["axis"], row["stratum"], row["score_name"]): float(row["ap"])
        for row in stability
    }
    strata = sorted({(row["axis"], row["stratum"]) for row in stability})
    assert len(strata) == 8
    assert all(
        stability_map[(*key, "official_ensemble")]
        > stability_map[(*key, "strict_rank_observed_label")]
        for key in strata
    )
    assert sum(
        stability_map[(*key, "official_ensemble")]
        > stability_map[(*key, "timing_reference")]
        > stability_map[(*key, "strict_rank_observed_label")]
        for key in strata
    ) == 6
    stability_deltas = read_csv("results/table_source/paper_b_r2s43_history_activity_deltas.csv")
    assert sum(
        ast.literal_eval(row["delta_ap_ci95"])[0] > 0
        for row in stability_deltas
        if row["contrast"] == "official_minus_strict"
    ) == 7
    followup = json.loads((ROOT / "results/provenance/transparent_and_stratified_contract_summary.json").read_text())
    assert followup["transparent_probe"]["status"] == "PROMOTE_TRANSPARENT_CONTRACT_PROBE"
    assert followup["stratified_stability"]["status"] == "PASS_STRATIFIED_STATE_CONTRACT_STABILITY"
    calibration = followup["audit_sensitivity_calibration"]
    assert calibration["status"] == "PROMOTE_MATCHED_LINEAR_AUDIT_SENSITIVITY_CALIBRATION"
    assert calibration["gate_summary"]["positive_stratum_intervals"] == "8/8"
    delta = calibration["primary_result"]["test_intact_minus_shuffled_ap"]
    ci = calibration["primary_result"]["test_ci95"]
    assert abs(delta - 0.02024588126270582) < 1e-12
    assert ci[0] > 0
    diag = {row["diagnostic"]: row for row in read_csv("results/table_source/diagnostic_chain.csv")}
    approx(diag["KuaiSAR observable state vs frequency"]["delta"], 0.015716)
    approx(diag["KuaiSAR cardinality vs observable state"]["delta"], 0.026229)
    approx(diag["KuaiSAR cardinality vs matched cardinality shuffle"]["delta"], 0.026526)
    approx(diag["KuaiSAR context vs exact-cardinality shuffle"]["delta"], 0.004428)
    approx(diag["Qilin behavior+text vs behavior"]["delta"], 0.005, 1e-6)
    kuaisar = {
        (row["role"], row["readout"]): row
        for row in read_csv("results/table_source/kuaisar_registered_learnability.csv")
    }
    approx(kuaisar[("primary", "state_minus_frequency")]["delta_ap"], 0.015716)
    policy = {
        (row["population_role"], row["contrast"]): row
        for row in read_csv("results/table_source/kuaisar_delivery_policy_controls.csv")
    }
    primary_role = "primary confirmation population"
    approx(policy[(primary_role, "cardinality_alignment")]["ensemble_delta_ap"], 0.026526)
    assert float(policy[(primary_role, "cardinality_alignment")]["nested_ci_low"]) > 0
    approx(policy[(primary_role, "context_alignment_given_cardinality")]["ensemble_delta_ap"], 0.004428)
    assert float(policy[(primary_role, "context_alignment_given_cardinality")]["nested_ci_low"]) < 0
    assert float(policy[(primary_role, "context_alignment_given_cardinality")]["nested_ci_high"]) > 0
    nulls = read_csv("results/provenance/kuaisar_label_null_summary.csv")
    assert len(nulls) == 4
    assert all(row["replicates"] == "99" for row in nulls)
    assert all(row["monte_carlo_p"] == "0.010" for row in nulls)
    budget_metrics = {
        (row["role"], row["variant"], row["budget"]): row
        for row in read_csv("results/table_source/kuaisar_fixed_budget_metrics.csv")
    }
    primary_frequency = budget_metrics[("primary", "frequency_only", "0.01")]
    primary_state = budget_metrics[("primary", "observable_state_only", "0.01")]
    approx(primary_frequency["precision"], 0.020000)
    approx(primary_state["precision"], 0.055000)
    approx(primary_state["recall"], 0.147103)
    budget_contrasts = {
        (row["role"], row["contrast"], row["budget"]): row
        for row in read_csv("results/table_source/kuaisar_fixed_budget_contrasts.csv")
    }
    primary_budget_delta = budget_contrasts[
        ("primary", "observable_state_minus_frequency", "0.01")
    ]
    approx(primary_budget_delta["precision_delta"], 0.035000)
    assert float(primary_budget_delta["precision_delta_ci_low"]) > 0
    dependent_budget_delta = budget_contrasts[
        ("dependent_sensitivity", "observable_state_minus_frequency", "0.01")
    ]
    assert float(dependent_budget_delta["precision_delta"]) > 0
    query = {row["comparison"]: row for row in read_csv("results/table_source/query_surface_controls.csv")}
    approx(query["MRR: slate vs. user recent"]["estimate"], 0.096873)
    approx(query["MRR: slate vs. user recent"]["ci_low"], 0.082782)
    approx(query["MRR: slate vs. shuffled slate"]["estimate"], 0.083049)
    approx(query["Semantic margin: true vs. same-user swap"]["estimate"], 0.004809)
    approx(query["Semantic margin: true vs. same-user swap"]["ci_low"], -0.001970)
    query_selection = {
        (row["comparison"], row["metric"]): row
        for row in read_csv("results/table_source/query_swap_selection_stability.csv")
    }
    eligible = query_selection[("swap_eligible", "slate_minus_shuffle_mrr")]
    ineligible = query_selection[("swap_ineligible", "slate_minus_shuffle_mrr")]
    assert eligible["n_rows"] == "1023"
    assert ineligible["n_rows"] == "481"
    approx(eligible["estimate"], 0.068325)
    approx(ineligible["estimate"], 0.113503)
    assert float(eligible["ci_low"]) > 0
    assert float(ineligible["ci_low"]) > 0
    qilin = read_csv("results/provenance/qilin_bridge_prior_label_observability.csv")
    test_row = next(row for row in qilin if row["split"] == "test")
    assert test_row["unresolved_prior_slots"] == "68718"
    selection = {row["population"]: row for row in read_csv("results/provenance/qilin_population_selection_audit.csv")}
    assert selection["full Qilin test"]["n"] == "28363"
    approx(selection["full Qilin test"]["behavior_summary_ap"], 0.359111)
    assert selection["history-eligible audit population"]["n"] == "13934"
    approx(selection["history-eligible audit population"]["behavior_summary_ap"], 0.400358)
    assert selection["excluded: missing required history"]["n"] == "14429"
    approx(selection["excluded: missing required history"]["behavior_summary_ap"], 0.192791)
    sensitivity = {row["window_minutes"]: row for row in read_csv("results/provenance/qilin_session_contract_sensitivity.csv")}
    assert sensitivity["30"]["label_mismatches_vs_frozen"] == "0"
    assert sensitivity["30"]["unresolved_prior_label_slots"] == "68718"
    assert all(float(row["unresolved_slot_rate"]) > 0.5 for row in sensitivity.values())
    fixture = json.loads((ROOT / "derived/fixture_prior_label_audit.json").read_text())
    assert fixture["results"]["rows"] == 5
    assert fixture["results"]["total_prior_label_slots"] == 4
    assert fixture["results"]["unresolved_prior_label_slots"] == 2
    method_rows = read_csv("results/method_universe_audit.csv")
    assert any(row["method_or_family"] == "NHP-OAM" and "audited" in row["artifact_decision"] for row in method_rows)
    ledger_rows = [
        json.loads(line)
        for line in (ROOT / "results/method_screening_ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(ledger_rows) == 31
    primary_targets = [
        row for row in ledger_rows
        if row["decision"] == "main_direct_onset_target"
    ]
    assert [row["id"] for row in primary_targets] == ["nhp_oam"]
    assert (ROOT / "docs/method_universe_protocol.md").is_file()
    print("ARTIFACT_SMOKE_PASS")


if __name__ == "__main__":
    main()
