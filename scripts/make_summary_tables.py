#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "derived"
DERIVED.mkdir(exist_ok=True)


def read_csv(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(rel: str, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with (DERIVED / rel).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    diagnostic = read_csv("results/table_source/diagnostic_chain.csv")
    model = read_csv("results/table_source/model_contract_ladder.csv")
    key = []
    for row in diagnostic:
        if row["diagnostic"] in {"KuaiSAR observable state vs frequency", "KuaiSAR cardinality vs matched cardinality shuffle", "KuaiSAR context vs exact-cardinality shuffle", "Qilin rich state vs prior", "Qilin behavior+text vs behavior"}:
            key.append(
                {
                    "readout": row["diagnostic"],
                    "n": row["n"],
                    "point": row["main"],
                    "reference": row["null"],
                    "delta": row["delta"],
                    "ci95": f"[{row['ci_low']}, {row['ci_high']}]",
                }
            )
    write_csv("key_readouts.csv", ["readout", "n", "point", "reference", "delta", "ci95"], key)
    compact = []
    keep = {"Label perm.", "Observable timing ref.", "Official NHP-OAM ens.", "No-content rank, no labels", "No-content rank, resolved labels", "No-content timing, no labels", "No-content timing, resolved labels"}
    for row in model:
        if row["display"] in keep:
            compact.append(
                {
                    "display": row["display"],
                    "ap": row["ap"],
                    "ap_ci95": row["ap_ci95"],
                    "delta_vs_timing_ref": row["delta_vs_timing_ref"],
                    "delta_vs_timing_ref_ci95": row["delta_vs_timing_ref_ci95"],
                }
            )
    write_csv(
        "model_contract_ladder_compact.csv",
        ["display", "ap", "ap_ci95", "delta_vs_timing_ref", "delta_vs_timing_ref_ci95"],
        compact,
    )
    print("WROTE derived/key_readouts.csv")
    print("WROTE derived/model_contract_ladder_compact.csv")


if __name__ == "__main__":
    main()
