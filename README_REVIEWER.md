# onsetprediction

This anonymous reviewer package contains the source ledgers and
validation scripts for inspecting the reported R-to-S onset audit
results.  It is a compact evidence package, not a raw-data training
archive.  The package also ships the executable prior-label
observability counter used by the provenance audit.

Run:

```bash
bash scripts/run_smoke.sh
```

The smoke test validates the shipped CSV/JSON contracts and writes
compact summary tables under `derived/`.
