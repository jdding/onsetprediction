#!/usr/bin/env bash
set -euo pipefail
python3 scripts/replay_bridge_fixture.py
python3 scripts/audit_prior_label_observability.py --history tests/fixtures/prior_label_observability.csv --anchors tests/fixtures/prior_label_observability.csv --observable-col observable_time_ms --output derived/fixture_prior_label_audit.json
python3 scripts/test_kuaisar_delivery_policy_control_audit.py
python3 scripts/check_artifact.py
python3 scripts/make_summary_tables.py

python3 scripts/check_current_evidence.py

python3 scripts/check_repaired_evidence.py

python3 scripts/check_short_evidence.py
