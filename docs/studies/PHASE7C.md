# Phase 7C — Baseline kernel selection

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

The hypothesis is that a CPU-trained selector can reduce regret relative to the first measured strict native candidate and a fixed policy, while retaining useful kernel-time savings over the exact native default. The main comparison uses 20-candidate shortlist prefixes and the subset that passes the compute-type split-K rule. The exact vendor default comes from the fresh cache-disabled top-one query at an 8 MiB workspace limit and may use output-precision intermediate reduction. All strict selectors receive the same compatible, numerically screened shortlist for a workload. The strict native baseline takes the lowest native recommendation rank in that shortlist and uses fixed priority if no measured strict native recommendation is available. The fixed priority favors fewer splits, lower workspace and then the public tuple order. A separate shape-independent tuple prior learns typical normalized training latency per precision and configuration tag.

The learned selectors use a shallow decision-tree regressor, an XGBoost classifier with all candidates within 5% of the early measured best marked positive, an XGBoost regressor on log relative latency, and an XGBoost ranker on graded relative performance. Grading cutoffs are 1%, 5% and 20%, and the ranking group is one shape and precision. Five grouped folds use training shapes only. Both precisions and all candidates for each shape stay in the same fold. The validation predictions come from a fit on the entire frozen training split. The compared objectives use fixed model configurations. [Implementation](../../laptop-research/phase7ml.py)

The primary regret is the selected latency divided by the lowest eligible latency from rounds 4–5, minus one. A sensitivity comparison uses the rounds 1–3 pick retimed in rounds 4–5 as the denominator. Speedup is the exact default latency divided by the selected latency under the same timing protocol. Scorer overhead is measured on precomputed descriptors with normally warmed model objects. These data also support an exploratory check of scorer amortization with the full scorer cost assigned to the learned policy and no credit for vendor search time. Proposal enumeration, API checks, feature construction and application work are outside the scorer timing. [Paired review code](../../laptop-research/phase7_review.py)

## Validation results

The frozen CPU run used 79 training shapes and 23 validation shapes, with both precisions of each. All methods selected a measured kernel on all 46 validation workloads. The exact vendor default met the strict reduction rule on 35 of 46. The speeds below describe graph time per GEMM.

| Method | Median regret | p95 regret | Within 5% | Geomean vs vendor | Median scorer |
|---|---:|---:|---:|---:|---:|
| Exact vendor default | 8.25% | 166.35% | 34.8% | 1.000× | 0.2 µs |
| First strict native in shortlist | 7.53% | 88.10% | 39.1% | 1.050× | 5.9 µs |
| Fixed configuration priority | 547.52% | 1,967.51% | 0.0% | 0.188× | 4.5 µs |
| Learned tuple prior | 10.99% | 125.17% | 39.1% | 0.996× | 7.1 µs |
| Decision tree | 31.09% | 109.32% | 19.6% | 0.906× | 193.9 µs |
| XGBoost near-best classification | 5.03% | 55.30% | 50.0% | 1.084× | 517.0 µs |
| XGBoost regression | 9.44% | 57.65% | 39.1% | 1.055× | 483.6 µs |
| XGBoost ranking | 4.25% | 49.16% | 52.2% | 1.103× | 477.5 µs |

The structural ranker gained 1.051× in kernel time over first strict native. The shape-paired exploratory 95% interval was 0.993–1.114×. Grouped CV favored regression on p95 (47.52% vs 77.77% for ranking) and ranking on the median (1.17% vs 4.88%). The tuple prior looked better in CV (2.17% median regret) than in validation (10.99%), and the low-split, low-workspace fixed rule heavily penalized this pool. The ranker benefited BF16 on validation, with zero median regret versus 10.59% for first strict native. FP16 went the other way, with 11.03% versus 0.27%. [Metrics by split and dtype](../../laptop-research/phase7ml-partial-results/7c-baseline-metrics.csv) · [Failures of 20% or more](../../laptop-research/phase7ml-partial-results/7c-failures.csv)

The ranker scored an API-proposed tuple with a known measurement on 39 of 46 validation workloads when offered the full strict API-checked proposal pool. The other seven latencies are unknown. In the common measured shortlist its 477.5 µs median scorer and 775.2 µs p95 were larger than the single-call GPU savings on every workload under the measured Python path. Among 25 kernel-time wins over the vendor, the median break-even point for the scorer alone was 100 calls. The full proposal construction cost is separate. This supports investigating cached BF16 selection as a limited use case. It provides no measured per-call advantage for learned selection. First strict native remains the stronger low-complexity FP16 policy on these validation shapes. [Per-workload choices](../../laptop-research/phase7ml-partial-results/7c-baseline-selections.csv) · [Paired uncertainty and amortization](../../laptop-research/phase7ml-partial-results/paired-validation-review.csv)


[Public reproduction guide](../REPRODUCTION.md)
