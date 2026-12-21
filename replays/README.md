# Reproducing the experiments

[Paper overview](../README.md) · [Results by research question](../results/current/README.md) · [Tables and figures](../docs/reproduction.md#paper-figures-and-tables)

These instructions start from the original datasets. For a first look at the results, run `bash scripts/run_smoke.sh` from the repository root. It reads the released aggregates and uses synthetic examples, so you can skip data preparation and training.

## Environment

Run all commands from the repository root. The data workflows use Python 3.13 and the [reference dependencies](../requirements.txt). The Qilin tabular models and KuaiSAR experiments run on CPU. For the original NHP-OAM training setup, use a CUDA-compatible PyTorch build.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Keep downloaded datasets, model weights and per-request scores local. Use a fresh output directory for each data preparation run. The [synthetic tests](../docs/reproduction.md#tests) can be run separately from training.

## Qilin

Download [Qilin](https://huggingface.co/datasets/THUIR/Qilin) and set `QILIN_SNAPSHOT` to the dataset root. Each recommendation request contributes one prediction, regardless of how many notes it contains. The preprocessing code reconstructs the event stream and produces model inputs using the [Qilin field mapping](../docs/qilin_oamd_field_mapping.json).

```bash
python3 replays/qilin/reconstruct_logs.py "$QILIN_SNAPSHOT" data/qilin_logs
anchors=data/qilin_logs/qp1_feed_to_search_table.parquet
events=data/qilin_logs/qp1_reconstructed_events.parquet
python3 scripts/build_qilin_bridge.py "$anchors" "$events" data/qilin_bridge
```

The [split definition](../docs/qilin_split.json) separates two timing decisions. Training and validation targets must resolve by the respective split cutoff. At each prediction, the access rule determines which historical labels the model can read.

### Tabular comparisons

Run the dense and session-start comparisons in Table 2 with the following commands. Append `--data-only` to either command to compute population and label counts without fitting a model.

```bash
python3 scripts/replay_qilin_dense.py
python3 scripts/replay_qilin_session_start.py
```

| Population | Local output | Reference values |
| --- | --- | --- |
| Dense requests | `runs/qilin_dense/qilin_dense.json` | [AP, AUC and shared searches](../results/current/qilin_transparent_asof.json) |
| Session starts | `runs/qilin_session_start/qilin_session_start.json` | [Resolved histories](../results/current/qilin_session_start.json) |

In a fitted run, `rows` contains AP and AUC by predictor and feature set. In `paired_deltas`, `official_minus_strict` measures event-time AP minus resolution-gated AP. In the dense results, `state_audit.test.same_future_search_slots` counts the 8,522 pending positive slots that share a search with the prediction target.

### Neural comparisons

Continue with the [NHP-OAM guide](qilin/neural/README.md) for the dense and six-hour comparisons, the timestamp analysis and Table 4. The four history-only encoders in Table 3 have [per-seed results](../results/current/qilin_sequence_models.json) and archived intervals. This release does not include their training pipelines.

## KuaiSAR

The [KuaiSAR guide](kuaisar/full_horizon/README.md) starts from the two interaction files in KuaiSAR-small. It reproduces the HGBDT control in Table 2 and tests sensitivity to the user sample and tree configuration.
