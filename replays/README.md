# Short replay guide

Run commands from the repository root. For aggregate and fixture verification, use `bash scripts/run_smoke.sh`. The full-data steps use the released data under their access terms. Install `replays/requirements.txt` in an isolated environment. The neural fitting runtime used Python 3.13 and PyTorch 2.7.1 with CUDA. The fixed-window tree checkpoints use scikit-learn 1.8.0 and NumPy 2.3.5.

## Qilin matched pair and six-hour control

Set `QILIN_SNAPSHOT` to the Qilin Parquet snapshot and `NHP_OAM` to an upstream [NHP-OAM checkout](https://github.com/Jeryi-Sun/NHP_OAM) at commit `12c7962d44dc9675924f87e63031211ea6ad792d`. The model preparation command checks the patch input and output hashes.

```bash
python replays/qilin/reconstruct_logs.py "$QILIN_SNAPSHOT" data/qilin_logs
python replays/qilin/prepare_inputs.py data/qilin_logs/qp1_feed_to_search_table.parquet data/qilin_logs/qp1_reconstructed_events.parquet data/nhp_mature data/nhp_six_hour --metadata data/qilin_metadata
python replays/qilin/prepare_model.py "$NHP_OAM/NHP_OAM_OAMD" replays/qilin/local_repairs/core
python replays/qilin/prepare_model.py "$NHP_OAM/NHP_OAM_OAMD" replays/qilin/local_repairs/six_hour
python replays/qilin/local_repairs/core/run_pair.py --data data/nhp_mature --check-controls
python replays/qilin/local_repairs/six_hour/run_pair.py --data data/nhp_six_hour --check-controls
python replays/qilin/prepare_timing.py data/nhp_mature data/core_timing.csv --anchors data/qilin_logs/qp1_feed_to_search_table.parquet
python replays/qilin/prepare_timing.py data/nhp_six_hour data/six_timing.csv --six-hour
for seed in 20261028 20261029 20261030; do
  for arm in official strict; do
    python replays/qilin/local_repairs/core/run_pair.py --data data/nhp_mature --arm "$arm" --seed "$seed" --out "runs/core/${arm}_seed_$seed"
    python replays/qilin/local_repairs/six_hour/run_pair.py --data data/nhp_six_hour --arm "$arm" --seed "$seed" --out "runs/six_hour/${arm}_seed_$seed"
  done
done
python replays/qilin/local_repairs/summarize_results.py --variant core --runs runs/core --out runs/core/PAIRED_SUMMARY.json --timing data/core_timing.csv --prepared-data data/nhp_mature
python replays/qilin/local_repairs/summarize_results.py --variant six_hour --runs runs/six_hour --out runs/six_hour/PAIRED_SUMMARY.json --timing data/six_timing.csv --prepared-data data/nhp_six_hour
```

The `official` and `strict` script options correspond to event-time and resolved label access in the paper. The fitted neural arms share observed histories and resolved-only auxiliary supervision. Each arm restores the checkpoint selected by validation AP. The six-hour control requires established observed history and clips the supplied history to the preceding six hours.

## Qilin transparent predictors and session start

Build the global split bridge before filtering fitting targets for maturity. The replay scripts apply the maturity checks themselves. Run this after reconstructing the Qilin event and anchor files.

```bash
PYTHONPATH=scripts python - <<'PY'
from pathlib import Path
from run_pb_r2s11_nhp_oam_full_audit import build_registered_bridge_files

logs = Path("data/qilin_logs")
bridge = Path("data/qilin_bridge")
bridge.mkdir(parents=True, exist_ok=False)
build_registered_bridge_files(
    anchors_path=logs / "qp1_feed_to_search_table.parquet",
    events_path=logs / "qp1_reconstructed_events.parquet",
    out_dir=bridge,
    variant="actual",
    seed=20260912,
    max_query_words=6,
    max_train=None,
    max_valid=None,
    max_test=None,
    split_contract="global_q70_then_history",
)
PY
for reader in run_pb_r2s55_asof_contract_replay run_pb_r2s57_session_start_transfer; do
  python "scripts/$reader.py" --anchors data/qilin_logs/qp1_feed_to_search_table.parquet --events data/qilin_logs/qp1_reconstructed_events.parquet --bridge data/qilin_bridge --spec docs/frozen_data_spec.json --output "runs/$reader"
done
```

The dense trace and bounded-history checks are indexed in [the evidence guide](../docs/wsdm_short_evidence.md#trace-and-boundary-checks). The four Table 3 encoder entries provide frozen aggregate reference results.

## KuaiSAR fixed 30-minute window

Use the [full-population replay instructions](kuaisar/full_horizon/README.md). The full population and the one-in-32 sensitivity slice share the full-population time cutoffs.
