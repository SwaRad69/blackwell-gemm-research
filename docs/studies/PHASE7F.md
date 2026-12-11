# Phase 7F — Cross-precision transfer

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

The hypothesis is that source training improves selection where target data are scarce. The experiment compares FP16→BF16 and BF16→FP16 at matched target candidate-measurement budgets. Target-only, joint and source-adapted models score the same strict target shortlist and use the same full hardware-aware feature set. Joint training uses the full source training corpus and gives equal total weight to source and target. The warm start trains 64 trees on the source corpus and adds 32 trees on the selected target shapes. The target-only and joint models use 96 trees. Transfer thus holds final tree count fixed, while joint and adapted training incur the additional source-data budget. Source and target training exclude all validation shape IDs as well as the reserved final test. [Implementation](../../laptop-research/phase7ml.py)

The direct transfer diagnostics select a full public tuple using a fitted source model or the early measured source winner, and look for that exact tuple in the target workload. The fitted direct method still conditions on the source's screened shortlist. The measured method additionally uses source latency on the evaluation shape. Compatible, known-latency choices in the limited target shortlist have a paired penalty measured against the target's own early pick retimed separately. Missing timing remains unknown. Report confirmed API compatibility and measured coverage separately, alongside checked, rejected, and unproposed counterparts. [Development loader](../../laptop-research/phase7ml_data.py)

## Model transfer

Each cell gives median and p95 regret on the target validation workloads, summarized by the median over five nested subset seeds. The available target budgets were 10, 25, 50 and 79 shapes. The first and last budgets are shown here.

| Direction | Target shapes | Target-only | Joint | Source-adapted |
|---|---:|---:|---:|---:|
| FP16→BF16 | 10 | 5.28% / 105.01% | 5.98% / 90.89% | 3.10% / 50.68% |
| FP16→BF16 | 79 | 4.96% / 90.89% | 5.98% / 90.89% | 0.40% / 50.89% |
| BF16→FP16 | 10 | 11.42% / 50.81% | 5.17% / 50.19% | 12.05% / 51.40% |
| BF16→FP16 | 79 | 5.92% / 50.19% | 12.83% / 49.98% | 12.05% / 51.40% |

FP16 source adaptation improved median and p95 over BF16 target-only at all four measured budgets. At 10 target shapes, the aggregate tail improved by 54.33 percentage points. The largest penalty relative to the corresponding target-only selection was still +95.28% at that budget on `M=80, N=1535, K=640`, seed 827. BF16 source adaptation provided mixed evidence in FP16 and generally made the median worse. Joint training improved the FP16 median at 10 and 25 shapes, but the first strict native baseline, which uses zero target training measurements, achieved 0.27% median and 34.47% p95 on the same FP16 validation workloads. Across these experiments the largest FP16 adaptation penalty versus its matched target-only choice was +59.52%. [All budgets and precision metrics](../../laptop-research/phase7ml-partial-results/7f-transfer-metrics.csv) · [Per-workload penalties](../../laptop-research/phase7ml-partial-results/7f-transfer-selections.csv)

## Direct tuple transfer

| Direction | Source choice | API compatible | Target measured | Matched median penalty | Worst matched penalty |
|---|---|---:|---:|---:|---:|
| FP16→BF16 | Measured winner | 20/23 | 20/23 | 0.00% | +11.16% |
| BF16→FP16 | Measured winner | 23/23 | 21/23 | 0.00% | +40.56% |
| FP16→BF16 | Fitted source model | 19/23 | 18/23 | +6.75% | +108.10% |
| BF16→FP16 | Fitted source model | 23/23 | 21/23 | +14.35% | +88.54% |

The three unmatched measured FP16 source winners failed the target compatibility or workspace check. Two BF16 source winners were API checked in FP16 with unknown latency. The measured-source rule uses source benchmarking on each validation shape, while the fitted-source rule relies on the screened source shortlist and has heavier observed tails. The target proposal generator includes peer heuristic recommendations, which can raise tuple coverage under this specific protocol. Use these findings as evidence for source-based proposals and BF16 adaptation. The data leave substantial workload-level risk for direct deployment without target measurements. [Compatibility and matched penalties](../../laptop-research/phase7ml-partial-results/7f-direct-compatibility.csv)


[Public reproduction guide](../REPRODUCTION.md)
