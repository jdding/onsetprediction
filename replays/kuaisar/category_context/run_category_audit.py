#!/usr/bin/env python3
"""Isolate KuaiSAR category context using the frozen R50 paired controls."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import run_pb_r2s50_delivery_policy_control_audit as original
from run_pb_r2s47b_kuaisar_reduced_audit import weighted_ap, weighted_ap_prepared


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_scores(path, scores):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **scores)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    completion = args.out / "complete.json"
    if completion.exists():
        raise SystemExit("A completed run already exists; use its archived readout.")

    manifest_path = Path(__file__).with_name("TRANSFER_MANIFEST.json")
    for entry in json.loads(manifest_path.read_text())["files"]:
        source = ROOT / entry["path"]
        assert source.stat().st_size == entry["bytes"] and sha(source) == entry["sha256"], entry["path"]

    spec_path = ROOT / "PAPER_B_DATA_SPEC_R2S50_20260722.json"
    spec = json.loads(spec_path.read_text())
    entry = spec["datasets"][0]
    data_path = ROOT / entry["path"]
    assert sha(data_path) == entry["sha256"]
    cardinality_path = ROOT / spec["sources"]["derived_cardinality"]["path"]
    provenance_path = cardinality_path.with_suffix(".provenance.json")
    provenance = json.loads(provenance_path.read_text())
    assert sha(cardinality_path) == provenance["output_sha256"]
    assert sha(spec_path) == provenance["spec_sha256"]
    assert provenance["source_sha256"] == spec["sources"]["shared_raw_recommendations"]["sha256"]
    cardinality = pd.read_parquet(cardinality_path)
    assert not cardinality.duplicated(["user_id", "timestamp_ms"]).any()
    frame = pd.read_parquet(data_path, columns=original.BASE_COLUMNS + original.STATE + original.CONTEXT_RAW)
    frame = frame.merge(cardinality, on=["user_id", "timestamp_ms"], how="left", validate="many_to_one")
    assert not frame[original.CARDINALITY].isna().any()
    frame[original.CARDINALITY] = frame[original.CARDINALITY].astype(np.int16)
    parts = {split: frame.loc[frame.split.eq(split)].reset_index(drop=True)
             for split in ("train", "validation", "test")}
    assert {key: len(part) for key, part in parts.items()} == entry["expected_split_rows"]
    bank_path = ROOT / "reports/pb_r2s50/scores_kuaisar_f2s_primary_chronological.npz"
    old_scores = np.load(bank_path)
    test = parts["test"]
    for key in ("user_id", "timestamp_ms", "label_enter"):
        np.testing.assert_array_equal(test[key], old_scores[key])
    frozen_path = ROOT / "reports/pb_r2s47b/PB_R2S47B_KUAISAR_REDUCED_AUDIT.json"
    config = json.loads(frozen_path.read_text())["partitions"][0]["selected_config"]
    seeds = spec["reader"]["paired_seed_rows"]
    categories = sorted(int(value) for value in parts["train"].current_cat.unique())
    actual = {key: original.matrices(part, categories) for key, part in parts.items()}
    response_index = len(original.STATE) + 1
    assert actual["train"]["state_cardinality_context_HnC"].shape[1] == 50
    search_edges = original.quantile_edges(parts["train"].past_search_log.to_numpy(float))
    rec_edges = original.quantile_edges(parts["train"].recent_rec_30m_log.to_numpy(float))
    sources = {str(path.relative_to(ROOT)): sha(path) for path in
               (spec_path, data_path, cardinality_path, provenance_path, bank_path, frozen_path,
                Path(__file__), Path(original.__file__),
                ROOT / "scripts/run_pb_r2s47b_kuaisar_reduced_audit.py")}
    identity = {"sources": sources, "seeds": seeds, "config": config}
    identity_path = args.out / "identity.json"
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity
    write_json(identity_path, identity)
    replay = {}
    category_scores = {"category": [], "category_shuffle": [],
                       "category_profile": [], "category_profile_shuffle": []}

    for seed in seeds:
        shuffled = {}
        for offset, (split, part) in enumerate(parts.items()):
            moved, audit = original.shuffle_context_given_cardinality(
                part, search_edges, rec_edges, seed + 302 + offset)
            assert audit["donor_cardinality_mismatch_rows"] == 0
            assert audit["per_cell_joint_marginal_preserved"]
            shuffled[split] = original.matrices(moved, categories)
        if seed == seeds[0]:
            for variant, matrices in (
                ("state_plus_cardinality_Hn", actual),
                ("state_cardinality_context_HnC", actual),
                ("state_cardinality_matched_context_shuffle_HnC_null", shuffled),
            ):
                source_key = variant if matrices is actual else "state_cardinality_context_HnC"
                _, score = original.fit_score(
                    matrices["train"][source_key], parts["train"].label_enter.to_numpy(),
                    matrices["validation"][source_key], matrices["test"][source_key], config, seed)
                saved = old_scores[f"score__{variant}__seed_{seed}"]
                error = float(np.abs(score - saved).max())
                replay[variant] = error
                assert error <= 1e-6, (variant, error)
            write_json(args.out / "REPLAY_AUDIT.json", {"status": "PASS", "max_abs_errors": replay})
            print(json.dumps({"replay": replay}), flush=True)
        path = args.out / f"seed_{seed}.npz"
        if path.exists():
            with np.load(path) as stored:
                scores = {key: stored[key] for key in category_scores}
        else:
            scores = {}
            for variant, matrices, removed in (
                ("category", actual, [response_index, response_index + 1]),
                ("category_shuffle", shuffled, [response_index, response_index + 1]),
                ("category_profile", actual, [response_index]),
                ("category_profile_shuffle", shuffled, [response_index]),
            ):
                inputs = {key: np.delete(value["state_cardinality_context_HnC"], removed, axis=1)
                          for key, value in matrices.items()}
                assert inputs["train"].shape[1] == 50 - len(removed)
                for split in parts:
                    np.testing.assert_array_equal(
                        inputs[split][:, :response_index],
                        matrices[split]["state_plus_cardinality_Hn"],
                    )
                _, score = original.fit_score(
                    inputs["train"], parts["train"].label_enter.to_numpy(),
                    inputs["validation"], inputs["test"], config, seed)
                scores[variant] = score.astype(np.float32)
            save_scores(path, scores)
        for key in category_scores:
            assert scores[key].shape == (len(test),) and np.isfinite(scores[key]).all()
            category_scores[key].append(scores[key])
        print(json.dumps({"completed_seed": seed}), flush=True)

    banks = {key: np.column_stack(value) for key, value in category_scores.items()}
    for key, old in (("state_count", "state_plus_cardinality_Hn"),
                     ("joint", "state_cardinality_context_HnC"),
                     ("joint_shuffle", "state_cardinality_matched_context_shuffle_HnC_null")):
        banks[key] = np.column_stack([old_scores[f"score__{old}__seed_{seed}"] for seed in seeds])
    y = test.label_enter.to_numpy()
    users, inverse = np.unique(test.user_id.to_numpy(), return_inverse=True)
    means = {key: bank.mean(axis=1).astype(float) for key, bank in banks.items()}
    metrics = {key: float(average_precision_score(y, value)) for key, value in means.items()}
    prepared = {key: weighted_ap_prepared(y, value) for key, value in means.items()}
    for key, value in prepared.items():
        assert abs(weighted_ap(value, np.ones(len(y))) - metrics[key]) < 1e-10
    pairs = {"category_alignment": ("category", "category_shuffle"),
             "category_added": ("category", "state_count"),
             "profile_alignment": ("category_profile", "category_profile_shuffle"),
             "profile_added": ("category_profile", "category"),
             "logged_response_added": ("joint", "category_profile"),
             "joint_alignment": ("joint", "joint_shuffle")}
    draws = {key: [] for key in pairs}
    rng = np.random.default_rng(20261028)
    for _ in range(1000):
        weights = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users))[inverse]
        scores = {key: weighted_ap(value, weights) for key, value in prepared.items()}
        for key, (main, ref) in pairs.items():
            draws[key].append(scores[main] - scores[ref])
    scores_path = args.out / "scores.npz"
    save_scores(scores_path, dict(user_id=test.user_id.to_numpy(), timestamp_ms=test.timestamp_ms.to_numpy(),
                                 label_enter=y, **banks))
    result = {"status": "RUN_COMPLETE", "identity": identity, "n": len(y),
              "positives": int(y.sum()), "users": len(users), "ap": metrics,
              "per_seed_ap": {key: [float(average_precision_score(y, value[:, j])) for j in range(len(seeds))]
                              for key, value in banks.items()},
              "contrasts": {key: {"main": main, "ref": ref, "delta": metrics[main] - metrics[ref],
                                    "ci95": np.quantile(draws[key], [.025, .975]).tolist()}
                            for key, (main, ref) in pairs.items()},
              "bootstrap": {"draws": 1000, "unit": "user", "seed": 20261028,
                            "estimand": "AP of fixed five-seed mean scores"},
              "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                           "sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
              "score_sha256": sha(scores_path)}
    write_json(completion, result)
    print(json.dumps(result["contrasts"]), flush=True)


if __name__ == "__main__":
    main()
