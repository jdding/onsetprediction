# Trained query projection

The E5 encoder stays frozen; only one shared bias-free 768-to-128 projection
is trained. Training/validation targets must resolve before their next period.
There are 5,501 training pairs, 345 validation pairs, 1,504 test targets and
1,023 same-user swaps. The two learning rates and best epoch are selected only
by validation user-macro MRR; three seeds and all fixed test candidates remain.

Public-data preparation, from the package root (raw outputs remain local):
```
export QILIN_SNAPSHOT=/path/to/Qilin/snapshot
export E5_MODEL=/path/to/intfloat_e5_base_v2
python replays/qilin/reconstruct_logs.py "$QILIN_SNAPSHOT" provenance/qilin_feed2search/work
python scripts/run_pb_r2s10_downstream_query_audit.py
python scripts/run_pb_r2s62_semantic_query_swap.py --device cuda --batch-size 32
python replays/qilin/query_projection/prepare_query.py --out work/query_inputs
python replays/qilin/query_projection/prepare_frozen_reference.py --data work/query_inputs
python replays/qilin/query_projection/encode_missing.py --data work/query_inputs --model "$E5_MODEL"
python replays/qilin/query_projection/train_query.py --data work/query_inputs --out work/query_fits
```
Set OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1 and
CUBLAS_WORKSPACE_CONFIG=:4096:8 for the recorded deterministic CUDA runtime.
The published package contains code and aggregates, without raw text, user rows,
embeddings or trained weights. Full author runs and checkpoint score replay
were verified; this relocated public-data sequence is provided as a replay
entry point and has not been rerun end-to-end in the packaged directory.
