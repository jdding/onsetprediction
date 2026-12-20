# Reproduce the paired comparisons

Run the commands from the repository root. Use Python 3.13 in a virtual environment for the data replays. The [root requirements](../requirements.txt) specify the reference packages. The original neural fits used CUDA. Install the matching PyTorch build for your CUDA runtime. The smoke check uses only the Python standard library. The extra synthetic model tests have also been checked on CPU with Python 3.12, pandas 3.1.2 and PyTorch 2.15.0. PyArrow 21.0.0 was used for the local log audit. This CPU check does not establish numerical equivalence of refits.

```bash
python3 -m pip install -r requirements.txt
```

## Qilin

Set `QILIN_SNAPSHOT` to the root of the released [Qilin dataset](https://huggingface.co/datasets/THUIR/qilin). This step reconstructs one anchor per logged recommendation request, then builds the chronological splits before applying the fitting-target maturity rule. Use fresh output directories for preparation.

```bash
python3 replays/qilin/reconstruct_logs.py "$QILIN_SNAPSHOT" data/qilin_logs
anchors=data/qilin_logs/qp1_feed_to_search_table.parquet
events=data/qilin_logs/qp1_reconstructed_events.parquet
python3 scripts/build_qilin_bridge.py "$anchors" "$events" data/qilin_bridge
```

For the two dense tabular rows and the session-start row of Table 2, run the following CPU commands. Use `--data-only` on either command to check populations and label availability without fitting predictors.

```bash
python3 scripts/replay_qilin_dense.py
python3 scripts/replay_qilin_session_start.py
```

Read `runs/qilin_dense/qilin_dense.json` and `runs/qilin_session_start/qilin_session_start.json`. The `rows` list gives AP and AUC by model and feature set. In `paired_deltas`, `official_minus_strict` is the paired event-time minus resolved AP contrast. In `state_audit.test`, `same_future_search_slots` counts the 8,522 shared-search slots on dense Qilin. [Packaged dense results](../results/current/qilin_transparent_asof.json) · [Packaged session-start results](../results/current/qilin_session_start.json)

To reproduce the dense and six-hour NHP-OAM rows, continue from the same bridge with the [neural replay](qilin/neural/README.md). The [Table 3 evidence](../results/current/qilin_sequence_models.json) contains per-seed summaries for the four history-only reference encoders.

## KuaiSAR

The [fixed-window replay](kuaisar/full_horizon/README.md) starts from the released interaction CSVs and builds the last row of Table 2. The full dataset and sensitivity sample share chronological cutoffs.
