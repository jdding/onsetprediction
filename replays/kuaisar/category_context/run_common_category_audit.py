#!/usr/bin/env python3
"""Refit all primary KuaiSAR feature contrasts in one runtime."""

import argparse
import json
from pathlib import Path
import sys

from run_category_audit import ROOT, original, save_scores, sha, weighted_ap, weighted_ap_prepared, write_json
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score, roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-inputs", type=Path,
                        help="Directory produced by prepare_native_kuaisar.py; no historical score bank required")
    parser.add_argument("--check-inputs", action="store_true", help="Validate population and model matrices without fitting")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assert not (args.out / "complete.json").exists(), "Completed result already exists."
    spec = json.loads((ROOT / "PAPER_B_DATA_SPEC_R2S50_20260722.json").read_text())
    entry = spec["datasets"][0]
    old_scores = None
    if args.raw_inputs:
        reconstruction_path = args.raw_inputs / "RECONSTRUCTION.json"
        reconstruction = json.loads(reconstruction_path.read_text())
        assert reconstruction["status"] == "PASS"
        assert reconstruction["raw_sha256"]["rec_inter.csv"] == spec["sources"]["shared_raw_recommendations"]["sha256"]
        data_path, cardinality_path = (args.raw_inputs / name for name in ("features.parquet", "counts.parquet"))
        for path in (data_path, cardinality_path):
            assert sha(path) == reconstruction["outputs"][path.name]["sha256"]
        sources = [{"path": "raw_reconstruction/" + path.name, "bytes": path.stat().st_size, "sha256": sha(path)}
                   for path in (reconstruction_path, data_path, cardinality_path)]
        for path in (Path(__file__), Path(original.__file__),
                     ROOT / "scripts/run_pb_r2s47b_kuaisar_reduced_audit.py",
                     ROOT / "PAPER_B_DATA_SPEC_R2S50_20260722.json",
                     ROOT / "reports/pb_r2s47b/PB_R2S47B_KUAISAR_REDUCED_AUDIT.json"):
            sources.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)})
    else:
        manifest = Path(__file__).with_name("TRANSFER_MANIFEST.json")
        sources = json.loads(manifest.read_text())["files"]
        for source in sources:
            path = ROOT / source["path"]
            assert path.stat().st_size == source["bytes"] and sha(path) == source["sha256"], source["path"]
        data_path = ROOT / entry["path"]
        assert sha(data_path) == entry["sha256"]
        cardinality_path = ROOT / spec["sources"]["derived_cardinality"]["path"]
        provenance = json.loads(cardinality_path.with_suffix(".provenance.json").read_text())
        assert sha(cardinality_path) == provenance["output_sha256"]
        assert provenance["spec_sha256"] == sha(ROOT / "PAPER_B_DATA_SPEC_R2S50_20260722.json")
        old_scores = np.load(ROOT / "reports/pb_r2s50/scores_kuaisar_f2s_primary_chronological.npz")
    frame = pd.read_parquet(data_path, columns=original.BASE_COLUMNS + original.STATE + original.CONTEXT_RAW)
    cardinality = pd.read_parquet(cardinality_path)
    assert not cardinality.duplicated(["user_id", "timestamp_ms"]).any()
    frame = frame.merge(cardinality, on=["user_id", "timestamp_ms"], how="left", validate="many_to_one")
    assert frame[original.CARDINALITY].notna().all()
    frame[original.CARDINALITY] = frame[original.CARDINALITY].astype(np.int16)
    parts = {split: frame.loc[frame.split.eq(split)].reset_index(drop=True)
             for split in ("train", "validation", "test")}
    assert {key: len(part) for key, part in parts.items()} == entry["expected_split_rows"]
    test = parts["test"]
    assert int(test.label_enter.sum()) == entry["expected_test_positives"]
    if old_scores is not None:
        for key in ("user_id", "timestamp_ms", "label_enter"):
            np.testing.assert_array_equal(test[key], old_scores[key])
    config = json.loads((ROOT / "reports/pb_r2s47b/PB_R2S47B_KUAISAR_REDUCED_AUDIT.json").read_text())["partitions"][0]["selected_config"]
    seeds = spec["reader"]["paired_seed_rows"]
    identity = {"sources": sources, "config": config, "seeds": seeds,
                "runtime": {"numpy": np.__version__, "pandas": pd.__version__,
                            "sklearn": sklearn.__version__, "xgboost": xgboost.__version__}}
    identity_path = args.out / "identity.json"
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity
    write_json(identity_path, identity)
    categories = sorted(int(value) for value in parts["train"].current_cat.unique())
    search_edges = original.quantile_edges(parts["train"].past_search_log.to_numpy(float))
    rec_edges = original.quantile_edges(parts["train"].recent_rec_30m_log.to_numpy(float))
    actual = {key: original.matrices(part, categories) for key, part in parts.items()}
    response_index = len(original.STATE) + 1
    full_key = "state_cardinality_context_HnC"
    assert actual["train"][full_key].shape[1] == 50
    if args.check_inputs:
        write_json(args.out / "INPUT_CHECK.json", {
            "status": "PASS", "model_fitting_performed": False, "identity": identity,
            "population": {key: {"rows": len(part), "positives": int(part.label_enter.sum())}
                           for key, part in parts.items()},
            "matrix_shapes": {split: {key: list(value.shape) for key, value in matrices.items()}
                              for split, matrices in actual.items()}})
        print(json.dumps({"status": "INPUT_CHECK_PASS", "model_fitting_performed": False}), flush=True)
        return
    banks = {key: [] for key in ("frequency", "state", "state_count", "count_shuffle",
                                 "category", "category_shuffle", "category_profile",
                                 "category_profile_shuffle", "joint", "joint_shuffle")}
    replay = {}
    for seed in seeds:
        path = args.out / f"seed_{seed}.npz"
        if path.exists():
            with np.load(path) as stored:
                scores = {key: stored[key] for key in banks}
        else:
            shuffled, count_shuffled = {}, {}
            for offset, (split, part) in enumerate(parts.items()):
                moved, audit = original.shuffle_context_given_cardinality(part, search_edges, rec_edges, seed + 302 + offset)
                assert audit["donor_cardinality_mismatch_rows"] == 0 and audit["per_cell_joint_marginal_preserved"]
                shuffled[split] = original.matrices(moved, categories)
                moved, audit = original.shuffle_cardinality(part, search_edges, rec_edges, seed + 602 + offset)
                assert audit["per_cell_marginal_preserved"]
                count_shuffled[split] = original.matrices(moved, categories)
            variants = {
                "frequency": {key: value["observable_state_H"][:, :4] for key, value in actual.items()},
                "state": {key: value["observable_state_H"] for key, value in actual.items()},
                "state_count": {key: value["state_plus_cardinality_Hn"] for key, value in actual.items()},
                "count_shuffle": {key: value["state_plus_cardinality_Hn"] for key, value in count_shuffled.items()},
                "joint": {key: value[full_key] for key, value in actual.items()},
                "joint_shuffle": {key: value[full_key] for key, value in shuffled.items()},
            }
            for key, matrices, removed in (("category", actual, [response_index, response_index + 1]),
                                            ("category_shuffle", shuffled, [response_index, response_index + 1]),
                                            ("category_profile", actual, [response_index]),
                                            ("category_profile_shuffle", shuffled, [response_index])):
                variants[key] = {split: np.delete(value[full_key], removed, axis=1) for split, value in matrices.items()}
                for split in parts:
                    np.testing.assert_array_equal(variants[key][split][:, :response_index], actual[split]["state_plus_cardinality_Hn"])
            scores = {}
            for key, inputs in variants.items():
                assert set(inputs) == set(parts)
                _, score = original.fit_score(inputs["train"], parts["train"].label_enter.to_numpy(),
                                              inputs["validation"], inputs["test"], config, seed)
                scores[key] = score.astype(np.float32)
            save_scores(path, scores)
        for key in banks:
            assert scores[key].shape == (len(test),) and np.isfinite(scores[key]).all()
            banks[key].append(scores[key])
        if old_scores is not None:
            old = old_scores[f"score__state_plus_cardinality_Hn__seed_{seed}"]
            replay[str(seed)] = float(np.abs(old - scores["state_count"]).max())
        print(json.dumps({"completed_seed": seed}), flush=True)
    banks = {key: np.column_stack(value) for key, value in banks.items()}
    means = {key: value.mean(axis=1).astype(float) for key, value in banks.items()}
    y = test.label_enter.to_numpy()
    users, inverse = np.unique(test.user_id.to_numpy(), return_inverse=True)
    ap = {key: float(average_precision_score(y, score)) for key, score in means.items()}
    prepared = {key: weighted_ap_prepared(y, score) for key, score in means.items()}
    for key, value in prepared.items():
        assert abs(weighted_ap(value, np.ones(len(y))) - ap[key]) < 1e-10
    pairs = {"state_frequency": ("state", "frequency"), "cardinality_state": ("state_count", "state"),
             "cardinality_shuffle": ("state_count", "count_shuffle"),
             "category_alignment": ("category", "category_shuffle"), "category_added": ("category", "state_count"),
             "profile_alignment": ("category_profile", "category_profile_shuffle"),
             "profile_added": ("category_profile", "category"), "logged_response_added": ("joint", "category_profile"),
             "joint_alignment": ("joint", "joint_shuffle")}
    rng = np.random.default_rng(20261028)
    draws = {key: [] for key in pairs}
    for _ in range(1000):
        weights = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users))[inverse]
        score = {key: weighted_ap(value, weights) for key, value in prepared.items()}
        for key, (main, ref) in pairs.items():
            draws[key].append(score[main] - score[ref])
    scores_path = args.out / "scores.npz"
    save_scores(scores_path, dict(user_id=test.user_id.to_numpy(), timestamp_ms=test.timestamp_ms.to_numpy(), label_enter=y, **banks))
    result = {"status": "RUN_COMPLETE", "identity": identity, "n": len(y), "positives": int(y.sum()),
              "users": len(users), "ap": ap, "auc": {key: float(roc_auc_score(y, score)) for key, score in means.items()},
              "per_seed_ap": {key: [float(average_precision_score(y, value[:, j])) for j in range(len(seeds))] for key, value in banks.items()},
              "contrasts": {key: {"main": main, "ref": ref, "delta": ap[main] - ap[ref],
                                    "ci95": np.quantile(draws[key], [.025, .975]).tolist()}
                            for key, (main, ref) in pairs.items()},
              "bootstrap": {"draws": 1000, "unit": "user", "seed": 20261028, "estimand": "AP of fixed five-seed mean scores"},
              "old_state_count_max_abs_errors": replay, "score_sha256": sha(scores_path)}
    budget = int(np.ceil(.01 * len(y)))
    result["budget_1pct"] = {}
    for key in ("state", "frequency"):
        order = np.argsort(means[key], kind="mergesort")[::-1][:budget]
        result["budget_1pct"][key] = {"precision": float(y[order].mean()), "recall": float(y[order].sum() / y.sum())}
    write_json(args.out / "complete.json", result)
    print(json.dumps(result["contrasts"]), flush=True)


if __name__ == "__main__":
    main()
