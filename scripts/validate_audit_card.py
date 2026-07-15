#!/usr/bin/env python3
"""Validate an onset/source-localization card against its field schema."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


EXPECTED_COLUMNS = ["field", "value", "permits", "forbids"]


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_COLUMNS:
            raise RuntimeError(f"card columns must be {EXPECTED_COLUMNS}")
        return list(reader)


def validate(card_path: Path, schema_path: Path) -> dict[str, object]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    rows = load_rows(card_path)
    fields = [row["field"].strip() for row in rows]
    if len(fields) != len(set(fields)):
        raise RuntimeError("audit card contains duplicate fields")
    required = [item["field"] for item in schema.get("required_fields", [])]
    missing = [field for field in required if field not in fields]
    unexpected = [field for field in fields if field not in required]
    incomplete = [
        {
            "field": row["field"],
            "columns": [column for column in ("value", "permits", "forbids") if not row[column].strip()],
        }
        for row in rows
        if any(not row[column].strip() for column in ("value", "permits", "forbids"))
    ]
    status = "PASS_AUDIT_CARD_VALIDATION" if not missing and not unexpected and not incomplete else "BLOCK_AUDIT_CARD_VALIDATION"
    return {
        "schema": "r2s_audit.card_validation.v1",
        "status": status,
        "card": str(card_path),
        "schema_file": str(schema_path),
        "required_fields": len(required),
        "card_fields": len(fields),
        "missing_fields": missing,
        "unexpected_fields": unexpected,
        "incomplete_fields": incomplete,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("card", type=Path)
    parser.add_argument("schema", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    result = validate(args.card, args.schema)
    print(json.dumps(result, indent=2, sort_keys=True) if args.as_json else result["status"])
    if result["status"] != "PASS_AUDIT_CARD_VALIDATION":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
