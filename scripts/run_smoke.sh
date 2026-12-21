#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  -h|--help)
    echo "Usage: bash scripts/run_smoke.sh"
    echo "Display Tables 1–4 and run the synthetic checks with Python 3.10 or later."
    exit 0 ;;
esac
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

echo "Checking request histories and label availability on synthetic data."
python3 scripts/replay_bridge_fixture.py --output "$work/bridge.json"
fixture=tests/fixtures/prior_label_observability.csv
python3 scripts/audit_prior_label_observability.py \
  --history "$fixture" --anchors "$fixture" \
  --observable-col observable_time_ms --output "$work/labels.json" >/dev/null
python3 - "$work/labels.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as file:
    counts = json.load(file)["results"]
expected = {"rows": 5, "total_prior_label_slots": 4, "unresolved_prior_label_slots": 2}
actual = {key: counts[key] for key in expected}
if actual != expected:
    raise SystemExit(f"LABEL_FIXTURE_FAIL: {actual}")
print("Two of the four historical labels are pending at prediction time.")
PY
python3 scripts/check_short_evidence.py
python3 -B -m unittest discover -s tests
python3 -B scripts/table4.py
