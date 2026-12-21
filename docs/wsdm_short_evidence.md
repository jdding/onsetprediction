# Search-onset prediction at feed impressions

[WSDM 2027 paper overview](../README.md) · [Aggregate results](../results/current/README.md) · [Reproduction guide](reproduction.md)

The experiment holds observed requests and prediction targets fixed. It varies when earlier labels become visible. [Figure 1](../results/figure_source/figure1_short.json) illustrates how the same future search can determine the labels of two requests.

## Reading the tables

| Paper | What the comparison measures |
| --- | --- |
| [Table 1](#test-populations) | Which requests qualify for each evaluation |
| [Table 2](#paired-comparisons) | How label availability changes average precision (AP) |
| [Table 3](#history-only-encoders) | How well sequence encoders perform on the same dense test population |
| [Table 4](table4.md) | How the AP gap varies with the number of pending labels |

## Test populations

[Qilin split counts](qilin_split.json) distinguish history eligibility from target maturity. Of 7,534 eligible training requests (578 positive), 6,385 (444 positive) have resolved by the training cutoff. Validation retains 1,773 of 2,998 (379 of 581 positive). All 13,934 eligible test requests remain in the evaluation.

| Table 1 population | Anchors | Positives | Users |
| --- | ---: | ---: | ---: |
| Qilin dense | 13,934 | 2,832 | 3,070 |
| Qilin session start | 4,824 | 627 | 2,685 |
| Qilin six-hour history | 10,335 | 2,345 | 2,263 |
| KuaiSAR 30-minute window | 487,065 | 24,136 | 15,527 |

One Qilin recommendation request contributes one anchor, including all notes in its result list. The target is a later search in the same session, reconstructed with a 30-minute inactivity threshold. A positive resolves at the first qualifying search. A negative resolves 30 minutes after the last session event. Training and validation targets must resolve by their respective chronological cutoffs. At prediction time, label access is checked again at each anchor. [Split definition](qilin_split.json) · [Input fields](qilin_oamd_field_mapping.json)

KuaiSAR uses distinct user–recommendation timestamps and a fixed 30-minute outcome window. Anchors coinciding with a search are excluded. The window must finish by the earlier of the two recorded stream maxima. [Preparation and fitting](../replays/kuaisar/full_horizon/README.md)

## Paired comparisons

| Table 2 population / predictor | Event-time AP | Resolved AP | Timing AP | Event − resolved AP [95% CI] |
| --- | ---: | ---: | ---: | --- |
| Qilin dense / NHP-OAM | 0.571 | 0.252 | 0.302 | +0.319 [0.268, 0.363] |
| Qilin dense / HGBDT | 0.792 | 0.303 | 0.302 | +0.489 [0.454, 0.517] |
| Qilin dense / logistic regression | 0.628 | 0.291 | 0.292 | +0.336 [0.300, 0.364] |
| Qilin session start / HGBDT | 0.153 | 0.153 | 0.147 | 0.000 [0.000, 0.000] |
| Qilin six-hour history / NHP-OAM | 0.602 | 0.269 | 0.336 | +0.334 [0.294, 0.367] |
| KuaiSAR 30-minute window / HGBDT | 0.889 | 0.176 | 0.175 | +0.714 [0.683, 0.737] |

Each row uses matched histories and targets. Under event-time access, an earlier label takes its eventual value immediately. Under resolved access, it remains pending until the outcome resolves. NHP-OAM rows average AP across three validation-selected fits per arm and use HGBDT for timing. Each tabular predictor uses its own timing-only fit. Differences use unrounded AP and 2,000 paired user-bootstrap draws conditional on the fitted scores. [Exact AP, AUC and source hashes](../results/current/wsdm_short_summary.json)

On dense Qilin, NHP-OAM ranks above the timing baseline under event-time access and below it under resolution gating in all three seeds. Figure 2 shows the two dense comparisons for NHP-OAM and HGBDT and the session-start HGBDT comparison. [Per-seed neural results](../results/current/qilin_matched_pair.json) · [Figure 2 data](../results/figure_source/figure2_short.csv)

## History-only encoders

Table 3 reports SASRec, TiSASRec, THP and SAHP on the 13,934 dense Qilin test anchors. The [summary script](../scripts/check_short_evidence.py) computes mean AP, the sample standard deviation of AP and mean AUC from three runs per encoder. It reads the archived AP intervals. Only per-seed metrics and intervals are available for these four models. [Per-seed results](../results/current/qilin_sequence_models.json)

## Trace and boundary checks

The counts below distinguish historical slots from prediction requests. Several requests can share the same future search.

- Of 81,625 retained dense test-history slots, 35,200 have unresolved labels. All 8,522 unresolved positive slots point to the search that determines the corresponding target. Together they cover [1,710 positive predictions and 430 distinct searches](table4.md). [Dense slot audit and tabular comparisons](../results/current/qilin_transparent_asof.json)
- At session start, all 9,260 retained test slots have resolved. The two HGBDT label-input matrices yield identical scores. [Session-start control](../results/current/qilin_session_start.json)
- The six-hour Qilin control clips history to the preceding six hours and requires established observation over that period. The KuaiSAR fixed-window control uses HGBDT. [Six-hour neural results](../results/current/qilin_six_hour.json) · [KuaiSAR control](../results/current/kuaisar_fixed_horizon.json) · [KuaiSAR sensitivity settings](../results/current/kuaisar_fixed_horizon_sensitivity.json)
- [Recorded-time ties](../results/current/qilin_timestamp_tie.json) affect four historical slots in one positive test anchor. Excluding it leaves 13,933 anchors and a mean AP gap of 0.31936 (95% paired interval 0.26844 to 0.36264). Moving that positive to rank one, with every other score fixed, yields at most 0.2592 gated AP across seeds. These are test-time checks. [Replay with saved scores](../replays/qilin/neural/README.md#timestamp-sensitivity)
- The remaining Qilin checks report coverage, elapsed observation time and behavior at the tail of the test period. [Time and coverage strata](../results/current/qilin_history_time_strata.json) · [Full-test tail](../results/current/qilin_full_test_tail.json)

## Pending labels by anchor

[Table 4](table4.md) groups dense test anchors by their number of pending labels. Compute AP separately by seed and group with [the replay script](../scripts/table4.py). The [group results](../results/current/qilin_pending_slots.json) include AP for both access rules and all three seeds.
