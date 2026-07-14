# Prior-Label Observability Replay

`audit_prior_label_observability.py` applies the same-user,
strictly-earlier, last-10 selector used by the official OAMD state
interface and counts labels that had not resolved at each anchor.

Required CSV columns are `user_id`, `request_time_ms`, and `label`.
Column names can be changed with `--user-col`, `--time-col`, and
`--label-col`.  The history file supplies candidate prior rows; the
anchors file supplies rows to audit.

For a prepared Qilin bridge export, add each prior row's
`observable_time_ms` (positive: next-search time; negative: the end
of the reconstructed onset window) and run:

```bash
python3 scripts/audit_prior_label_observability.py \
  --history /path/to/all_data_with_observable_time.csv \
  --anchors /path/to/test.csv --observable-col observable_time_ms \
  --output qilin_bridge_test.json
```

The package omits raw user logs.  Its smoke test runs the same
implementation on `tests/fixtures/prior_label_observability.csv`;
the frozen paper-facing counts are under `results/provenance/`.
