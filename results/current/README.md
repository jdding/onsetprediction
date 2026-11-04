# Current manuscript evidence

The neural aggregates now describe the fitted scorer/content-padding repair.
AP is the mean of three per-seed APs, with fixed-score paired-user bootstrap
intervals. The core and bounded-window fits use the same repaired model source.
results/repaired_20261105/ preserves the verified aggregate receipts; the prior
manuscript numbers are retained in results/archive_20261104/.

Native KuaiSAR feature, full-Qilin text, query-ranking, session-start and
KuaiSAR fixed-horizon results are unchanged. Native raw-CSV reconstruction
and all fifty refits reproduced the recorded score arrays exactly.

Sequence/temporal adapters in qilin_sequence_models.json do not consume
target-derived historical labels. They complement the within-architecture
NHP-OAM label-availability pair, rather than supply additional released label
interfaces. Query results cover lexical and frozen E5 scoring only.

The legacy table_source/, derived/ and model-screening ledgers document
historical versions. Use this directory for current manuscript values.
