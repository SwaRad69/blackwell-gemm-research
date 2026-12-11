# Phase 7D — Hardware feature ablation

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

The hypothesis is that explicit geometry and hardware estimates improve held-out selection at equal model and measurement budgets. The regression and ranking objectives each use the same model parameters and shape splits across the following nested feature sets.

| Feature set | Inputs added |
|---|---|
| A | M, N, K, precision, the nine public configuration attributes, and API workspace |
| B | Geometric output-tile utilization |
| C | Output-tile count and estimated wave efficiency assuming one concurrent partition per SM |
| D | Ideal arithmetic intensity, operand and rotated-operand footprints relative to L2, and activation and weight reuse estimates |

Tile-dependent values are missing when the public tile ID has unspecified geometry. All quantities are computed from descriptors and queried device properties. Timing, measured ranks, numerical errors and post-launch telemetry supply no features. The logical shape coordinates account for the transposed column-major output descriptor. As the experiment fixes one device, the engineered features test whether the same structural inputs become easier for the model to use. The estimates do not measure traffic, residency or occupancy. [Feature formulas](PHASE7A_SCHEMA.md) · [Feature mapping](../../laptop-research/phase7ml_data.py)

## Results on 23 validation shapes

| Feature set | Ranker median | Ranker p95 | Ranker vs vendor | Regressor median | Regressor p95 |
|---|---:|---:|---:|---:|---:|
| A | 4.25% | 49.16% | 1.103× | 9.44% | 57.65% |
| B | 2.03% | 45.79% | 1.118× | 8.97% | 58.93% |
| C | 2.55% | 32.98% | 1.129× | 6.75% | 72.83% |
| D | 2.55% | 28.75% | 1.135× | 9.93% | 57.65% |

Geometry alone gave the ranker its lowest median regret. Adding wave and then memory estimates improved the observed tail. In grouped CV, the ranker improved from 1.17% median and 77.77% p95 with A to 0.02% and 61.32% with D. The regressor's validation p95 was unchanged from A to D and its median was slightly worse. Its CV p95 rose from 47.52% to 53.87%. Hardware features helped ranking on the measured splits, with mixed regression results. [Full ablation metrics](../../laptop-research/phase7ml-partial-results/7d-ablation-metrics.csv)

The D ranker's validation p95 improvement over A was 20.41 percentage points. Its paired exploratory 95% interval for the change was −54.87 to +13.78 points, and the interval for its geomean kernel speedup over A was 0.984–1.085×. Independent retiming was curtailed by the thermal stop. These results favor D as a candidate for further testing when tail risk matters, with substantial uncertainty about the size of the effect. The largest D regret was 49.83% on BF16 `M=48, N=768, K=3072`. Its median regret relative to the separately retimed early choice was 0.00% across both precisions. [Paired results](../../laptop-research/phase7ml-partial-results/paired-validation-review.csv) · [Selections and early-pick comparisons](../../laptop-research/phase7ml-partial-results/7d-ablation-selections.csv)

The D ranker reached 1.176× geomean kernel speedup in BF16 and 1.096× in FP16 versus the exact vendor. On the subset where the vendor met the same strict rule, those ratios were 1.063× and 0.981×. The pooled speedup within that strict subset was 1.020×. The full API-pool prediction had a known measured latency on 38 of 46 workloads. With 533.6 µs median prepared scorer overhead, none of the 46 workload comparisons paid for scoring in one call. The observed median recovery point among the 25 kernel wins over the vendor was 70 uses for scorer time alone. [Precision and coverage breakdown](../../laptop-research/phase7ml-partial-results/7d-ablation-metrics.csv) · [Amortization](../../laptop-research/phase7ml-partial-results/paired-validation-review.csv)


[Public reproduction guide](../REPRODUCTION.md)
