#!/usr/bin/env python3
"""Unit tests for the KuaiSAR delivery-policy controls."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


RUNNER = Path(__file__).with_name("run_kuaisar_delivery_policy_control_audit.py")
SPEC = importlib.util.spec_from_file_location("kuaisar_delivery_policy_control", RUNNER)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def fixture(rows: int = 960) -> pd.DataFrame:
    index = np.arange(rows)
    angle = 2 * np.pi * (index % 24) / 24
    cardinality = np.random.default_rng(7).integers(1, 7, size=rows)
    return pd.DataFrame(
        {
            "user_id": index // 6,
            "timestamp_ms": 1_700_000_000_000 + (index // 3),
            "past_search_log": (index % 4).astype(float),
            "recent_rec_30m_log": ((index // 4) % 4).astype(float),
            "hour_sin": np.sin(angle),
            "hour_cos": np.cos(angle),
            MODULE.CARDINALITY: cardinality,
            "current_positive": index % 2,
            "current_cat": index % 5,
            "cat_profile_log": (index % 7).astype(float),
        }
    )


class KuaiSARDeliveryPolicyControlTests(unittest.TestCase):
    def test_cardinality_shuffle_preserves_cell_marginals(self) -> None:
        frame = fixture()
        search_edges = MODULE.quantile_edges(frame["past_search_log"].to_numpy())
        rec_edges = MODULE.quantile_edges(frame["recent_rec_30m_log"].to_numpy())
        shuffled, audit = MODULE.shuffle_cardinality(frame, search_edges, rec_edges, 19)
        self.assertEqual(audit["donor_cell_mismatch_rows"], 0)
        self.assertTrue(audit["per_cell_marginal_preserved"])
        self.assertGreater(audit["actual_value_change_fraction"], 0.25)
        self.assertCountEqual(
            frame[MODULE.CARDINALITY].tolist(), shuffled[MODULE.CARDINALITY].tolist()
        )

    def test_context_shuffle_preserves_exact_cardinality(self) -> None:
        frame = fixture()
        search_edges = MODULE.quantile_edges(frame["past_search_log"].to_numpy())
        rec_edges = MODULE.quantile_edges(frame["recent_rec_30m_log"].to_numpy())
        shuffled, audit = MODULE.shuffle_context_given_cardinality(
            frame, search_edges, rec_edges, 23
        )
        self.assertEqual(audit["donor_cell_mismatch_rows"], 0)
        self.assertEqual(audit["donor_cardinality_mismatch_rows"], 0)
        self.assertTrue(audit["per_cell_joint_marginal_preserved"])
        self.assertGreater(audit["actual_context_change_fraction"], 0.5)
        self.assertTrue(
            np.array_equal(
                frame[MODULE.CARDINALITY].to_numpy(),
                shuffled[MODULE.CARDINALITY].to_numpy(),
            )
        )

    def test_weighted_ap_matches_sklearn(self) -> None:
        y = np.asarray([0, 1, 0, 1, 1, 0], dtype=np.int8)
        score = np.asarray([0.1, 0.8, 0.2, 0.7, 0.6, 0.3], dtype=float)
        prepared = MODULE.weighted_ap_prepared(y, score)
        observed = MODULE.weighted_ap(prepared, np.ones(len(y), dtype=float))
        self.assertAlmostEqual(observed, average_precision_score(y, score), places=12)

    def test_weighted_ap_with_ties_and_integer_weights(self) -> None:
        y = np.asarray([0, 1, 1, 0], dtype=np.int8)
        score = np.asarray([0.5, 0.5, 0.2, 0.1], dtype=float)
        weights = np.asarray([2, 3, 1, 2], dtype=float)
        prepared = MODULE.weighted_ap_prepared(y, score)
        observed = MODULE.weighted_ap(prepared, weights)
        repeated_y = np.repeat(y, weights.astype(int))
        repeated_score = np.repeat(score, weights.astype(int))
        self.assertAlmostEqual(
            observed, average_precision_score(repeated_y, repeated_score), places=12
        )

    def test_frozen_authority_hash_mismatch_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                MODULE.validate_frozen_result_hash(path, "0" * 64)

    def test_feature_contract_rejects_forbidden_overlap(self) -> None:
        spec = json.loads(MODULE.SPEC_PATH.read_text(encoding="utf-8"))
        MODULE.validate_feature_contract(spec)
        spec["feature_contract"]["forbidden"] = [MODULE.CARDINALITY]
        with self.assertRaises(RuntimeError):
            MODULE.validate_feature_contract(spec)

    def test_score_export_contract(self) -> None:
        seeds = [1, 2]
        rows = 4
        export = {
            "row_index": np.arange(rows, dtype=np.int64),
            "user_id": np.arange(rows),
            "timestamp_ms": np.arange(rows) + 10,
            "label_enter": np.asarray([0, 1, 0, 1]),
            MODULE.CARDINALITY: np.ones(rows),
        }
        for variant in MODULE.VARIANTS:
            for seed in seeds:
                export[f"score__{variant}__seed_{seed}"] = np.linspace(0.1, 0.9, rows)
            export[f"score__{variant}__ensemble"] = np.linspace(0.1, 0.9, rows)
        MODULE.validate_score_export(export, seeds, rows)
        export.pop(f"score__{MODULE.VARIANTS[0]}__seed_{seeds[0]}")
        with self.assertRaises(RuntimeError):
            MODULE.validate_score_export(export, seeds, rows)

    def test_group_unit_uses_max_label_and_mean_score(self) -> None:
        frame = pd.DataFrame(
            {
                "user_id": [1, 1, 2],
                "timestamp_ms": [10, 10, 20],
                MODULE.CARDINALITY: [2, 2, 1],
            }
        )
        y = np.asarray([0, 1, 0], dtype=np.int8)
        scores = {
            variant: np.asarray([0.2, 0.8, 0.1], dtype=float)
            for variant in MODULE.VARIANTS
        }
        result = MODULE.collapse_group_unit(frame, y, scores)
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["positives"], 1)
        self.assertEqual(result["mixed_label_groups"], 1)

    def test_decision_promotes_surviving_residual(self) -> None:
        def partition() -> dict:
            uncertainty = {
                name: {
                    "nested_random_seed_ci95": [0.01, 0.03],
                    "ensemble_point_delta_ap": 0.02,
                }
                for name in MODULE.CONTRASTS
            }
            return {
                "integrity_checks": {"ok": True},
                "uncertainty": uncertainty,
                "group_unit_robustness": {
                    "contrast_point_delta_ap": {name: 0.01 for name in MODULE.CONTRASTS}
                },
            }

        result = MODULE.decide([partition(), partition()], "full")
        self.assertEqual(result["status"], "PROMOTE_DELIVERY_POLICY_AND_CONTEXT_RESIDUAL")

    def test_decision_holds_without_cardinality(self) -> None:
        base = {
            "integrity_checks": {"ok": True},
            "uncertainty": {
                name: {
                    "nested_random_seed_ci95": [-0.01, 0.03],
                    "ensemble_point_delta_ap": 0.01,
                }
                for name in MODULE.CONTRASTS
            },
            "group_unit_robustness": {
                "contrast_point_delta_ap": {name: 0.01 for name in MODULE.CONTRASTS}
            },
        }
        result = MODULE.decide([base, base], "full")
        self.assertEqual(result["status"], "HOLD_PB_R2S50_DELIVERY_POLICY_CONTROL")


if __name__ == "__main__":
    unittest.main()
