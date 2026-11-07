#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/replay_bridge_fixture.py
python3 scripts/audit_prior_label_observability.py --history tests/fixtures/prior_label_observability.csv --anchors tests/fixtures/prior_label_observability.csv --observable-col observable_time_ms --output derived/fixture_prior_label_audit.json
python3 scripts/check_short_evidence.py
