# Phase 6 pilot — GPU power and cuBLASLt kernel selection

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

**One tuned kernel per workload achieved zero measured regret across all five power limits.** Changing the limit moved latency substantially. The same configuration still won at every limit for each of the six workloads. The larger opportunity on this laptop was choosing a better kernel than cuBLASLt's top recommendation for BF16 decode. [Held-out results](../../laptop-research/llt-results/workloads.csv) · Frozen selections

## Held-out performance

The table shows the fastest validated configuration's latency in microseconds at the lowest and highest reported limits. Heuristic regret is the percentage of additional latency relative to the fastest measured valid kernel at each limit, averaged equally across the five limits. The last column gives the paired latency saving from using the power-independent tuned kernel in place of NVIDIA's fresh recommendation, averaged equally across the five limits, with a pointwise 95% interval across held-out blocks.

| GEMM | Storage | Valid configurations | 55 W, µs | 105 W, µs | Mean heuristic regret | Tuned saving, µs [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| Decode, M=32 | FP16 | 6 | 127.81 | 104.35 | 1.86% | 2.31 [0.11, 4.52] |
| Decode, M=32 | BF16 | 5 | 114.55 | 106.11 | 105.47% | 113.95 [105.27, 122.63] |
| Intermediate, M=128 | FP16 | 5 | 224.63 | 132.99 | 3.93% | 5.90 [4.08, 7.72] |
| Intermediate, M=128 | BF16 | 5 | 355.34 | 267.11 | 11.39% | 32.67 [28.55, 36.78] |
| Square, 1536³ | FP16 | 5 | 312.35 | 218.81 | 0.00% | 0.00 [0.00, 0.00] |
| Square, 1536³ | BF16 | 4 | 305.86 | 226.37 | 2.13% | 5.30 [4.29, 6.32] |

Both projections have N=K=4096. All six workloads requested FP32 accumulation. Blocks 1–2 selected kernels. Blocks 3–5 supplied independent process timings for evaluation. Power-specific and power-independent selection picked the same configuration in all 30 workload–limit combinations, including under the stricter full-precision split-K reduction rule. Their realized difference was zero because both policies executed the same kernel. Regret is relative to the four to six candidates measured per workload. [All kernel rankings and regrets](../../laptop-research/llt-results/rankings.csv) · [Policy comparisons](../../laptop-research/llt-results/policies.csv)



The cache-enabled query on live descriptors, primed at 115 W, returned the same configuration as a fresh cache-disabled query in all 150 workload visits. The heuristic selected the fastest kernel for square FP16 at all five limits. Its largest miss was BF16 decode at 55 W, where it took 284.57 µs against 114.55 µs for the tuned kernel, or 148.43% more latency. Both configurations passed the full-output accuracy check. Across all 30 combinations, heuristic regret had a median of 2.56% and an equal-weight mean of 20.80%. The BF16 decode result explains the large difference between those summaries. [Heuristic selections](../../laptop-research/llt-results/heuristics.csv) · [Paired policy comparisons](../../laptop-research/llt-results/policies.csv)

## Repeatability of ranking changes

Only the third- and fourth-ranked FP16 decode configurations, C and E, exchanged positions in the held-out mean rankings. C placed ahead of E at 65 W. At 85 W and 95 W, E placed ahead of C in **each of the three held-out blocks**. The other five workloads retained their entire rank order over the five limits. Letters identify configurations within a workload. [Kernel identities and ranks](../../laptop-research/llt-results/rankings.csv)

| Reported limit | Paired E minus C, µs | Pointwise 95% CI, µs | Practical margin, µs |
|---:|---:|---:|---:|
| 65 W | +1.06 | [−2.59, +4.70] | 2.42 |
| 85 W | −1.62 | [−3.35, +0.10] | 2.22 |
| 95 W | −1.79 | [−2.90, −0.67] | 2.12 |

The two repeatable reversals fell below the practical margin on both sides. Across the complete family of 610 kernel-pair and power-pair comparisons, no interaction survived the 95% family-wise adjustment. The pilot establishes a repeatable ordering change for two slower configurations and provides no evidence of a practically significant winner change. With three held-out blocks the simultaneous intervals are wide, so small effects remain unresolved. [305 within-limit paired comparisons](../../laptop-research/llt-results/paired_latency.csv) · [610 cross-limit interactions](../../laptop-research/llt-results/power_interactions.csv)



## Operating conditions and restoration

All five one-step LLT actions pointed to the intended preset. The full preset-object comparison found identical CPU settings, fan tables, temperature limits and other custom parameters once name and TGP were removed. Both dynamic-boost values were zero. The active Windows plan stayed Balanced. Every workload passed an under-load full power query, and both current and requested GPU limits matched 55, 65, 85, 95 or 105 W as assigned. Each was 5 W above the configured TGP. The cause of that offset remains unresolved. Complete preset comparison · Raw visits

The 25 visits produced **54,000 individual launch timings** and 10,352 workload telemetry readings. All sampled AC and saver states met the protocol. Temperatures ranged from 50 to 75 °C. Software power capping appeared in 5,061 readings, with zero sampled thermal-slowdown or hardware power-brake flags. Limits are ceilings. Across the five settings, median measured draw during the load probes ranged from 35.47 to 52.35 W. One 65 W probe sampled draw at 67.11 W while the reported limit remained 65 W. [Per-visit telemetry](../../laptop-research/llt-results/telemetry.csv) · [Under-load readings by limit](../../laptop-research/llt-results/load_telemetry.csv)

Each visit restored the original mode and remembered custom preset. After the last visit, a separate LLT read returned **Performance**, its saved custom preset was **GPU100**, and NVIDIA reported **115 W current and requested**. The recovery journal was clear. A subsequent resume skipped all 25 completed visits. Completion checkpoint · Evidence hashes

## Scope and reproduction

This result covers one laptop, one software stack, deterministic inputs, and three shapes in two precisions. Shape selection used ideal arithmetic intensity to span memory-oriented, intermediate and compute-oriented GEMMs. Hardware performance counters were not collected to classify each kernel's bottleneck. The analysis applies to the tested layouts, workspace budget, candidates and timing protocol. The experiment stopped at the pilot.

The earlier archive contains 4,536 factory-mode timing records and two cache-transition probes. The legacy verifier found 85 stable workload visits among the 90 main-series visits. Five had changing limits. The pilot reused the existing benchmarking code and compatible frozen configurations while keeping the factory-mode measurements separate. Historical annotations · Reproduction and recovery instructions · [Power controller](../../laptop-research/legion_power.py) · [Pilot runner](../../laptop-research/llt_pilot.py) · [Analysis](../../laptop-research/llt_analysis.py)


[Public reproduction guide](../REPRODUCTION.md)
