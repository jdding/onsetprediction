# Current Short readouts

Start with [wsdm_short_summary.json](wsdm_short_summary.json) and [the evidence guide](../../docs/wsdm_short_evidence.md). These map the label-availability comparisons and restored AUC point estimates. The additional frozen results below preserve the extended analyses.

# Current manuscript evidence

The neural aggregates now describe the fitted scorer/content-padding repair.
AP is the mean of three per-seed APs, with fixed-score paired-user bootstrap
intervals. The core and bounded-window fits use the same repaired model source.
results/repaired_20261105/ preserves the verified aggregate receipts; the prior
manuscript numbers are retained in results/archive_20261104/.

Native KuaiSAR feature, full-Qilin onset text and session-start results are unchanged.
Fixed-horizon and query follow-ups are described below. Native raw-CSV reconstruction
and all fifty refits reproduced the recorded score arrays exactly.

Sequence/temporal adapters in qilin_sequence_models.json do not consume
target-derived historical labels. They complement the within-architecture
NHP-OAM label-availability pair, rather than supply additional released label
interfaces. Query results cover lexical, frozen E5 and a trained projection over frozen E5.

The legacy table_source/, derived/ and model-screening ledgers document
historical versions. Use this directory for current manuscript values.

## Expanded and trained follow-ups

Current fixed-horizon KuaiSAR results now use 487,065 test anchors / 15,527
users. Both the original one-in-32 population and the full population use
the same time boundaries in the sensitivity report. The learned query study
adds a shared projection over frozen E5; lexical/frozen-E5 results remain.
See replays/kuaisar/full_horizon/ and replays/qilin/query_projection/.
Independent score/CI recalculation and exact selected-checkpoint inference
receipts are in results/current/. The historical fixed-horizon slice is
retained in results/archive_before_followup_20261105/.
