# Results and uncertainty

## Precision and library choice

| Evidence | Observed outcome | Scope |
|---|---|---|
| Stock 4096³ GEMM, two processes | FP32-requested / FP16-requested throughput 0.5649 and 0.5617 | Same FP16 operands. Different library tilings were observed. |
| Dense m16n8k16, two processes | Saturated FP32 / FP16 accumulator instruction rate 0.5030 in each | 16 warps, four chains, register-resident inner loop |
| Fused K=256, normal inputs | 5.34/5.31 ms vs materialized 13.82/13.97 ms and cuBLAS FP32 4.75/4.72 ms | Two processes, same output precision |
| Tuned Lt, M=32 | Won all 18 paired rounds against the tested small tile | Held-out synthetic projection |
| 7B expansion | 108/224 new precision workloads; one retimed limited-pool pick lost 37.03% against the broad pick | Thermal stop; the loss was sensitive to one retiming round |

![Held-out winning latency in microseconds for six workloads under five power ceilings](../figures/power-and-latency.png)

**Power pilot.** Each point is the held-out latency of the winning measured kernel at that ceiling. Each panel has its own latency scale. A single configuration per workload won at all five settings. BF16 decode's mean excess latency for the fresh vendor heuristic was 105.47%, with a 148.43% miss at 55 W. [Ranking table](../laptop-research/llt-results/rankings.csv) · [Pilot methods](studies/PHASE6_LLT.md)

## Retrospective development

On 79 training and 23 validation shape pairs, the ranker with hardware-aware features reduced validation p95 regret from 49.16% to 28.75% at the same tree capacity. The structural ranker’s paired kernel speedup over first strict native was 1.051× (exploratory 95% interval 0.993–1.114×). Its median host scorer cost of 477.5 µs exceeded the one-call GPU saving on every workload. FP16-source adaptation helped typical BF16 selection but its worst matched penalty was +95.28%. [Baseline selections](../laptop-research/phase7ml-partial-results/7c-baseline-selections.csv) · [Transfer results](studies/PHASE7F.md)

With five measured candidates on the restricted native + peer pool, BF16 native order reached 20/23 shapes within 5%, the prior 21/23 and D 21/23. Ten prospective BF16 positions in D's top five still had unknown outcomes. These comparisons reuse validation shapes and condition on archived eligibility. [Restricted results](../laptop-research/phase7h-results/restricted-metrics.csv)

## Prospective development, Phase 8A

Entries give Session A / Session B on the same 12 selected BF16 shapes. The exact vendor was strict on 11/12. The geomean below includes its numerically eligible relaxed result.

| Policy | Within 5%, /12 | p95 regret | Kernel speedup vs exact vendor |
|---|---:|---:|---:|
| Exact vendor | 4 / 4 | 14.06% / 14.82% | 1.000× / 1.000× |
| Union, native order K=5 | 8 / 7 | 23.13% / 30.29% | 1.002× / 0.995× |
| Union, prior K=5 | 10 / 10 | 18.68% / 8.44% | 1.029× / 1.048× |
| Union, ranker D K=5 | 10 / 9 | 33.84% / 24.83% | 1.007× / 1.019× |
| Full strict union | 11 / 10 | 16.91% / 6.32% | 1.032× / 1.051× |

All ten policies selected on all 12 shapes in both sessions. All 1,116 numerical checks passed. The prior picked the full early winner on 11/12 shapes per session, yet 29 of 93 matched candidate latencies varied by >5% between sessions. Native order missed its 10/12 gate. D missed its preference criterion; at K=5 its kernel speedup against the prior was 0.975× with a paired 95% interval of 0.920–1.009×. [Source table](../laptop-research/phase8a-results/metrics.csv) · [Decision](../laptop-research/phase8a-results/acceptance.json)

![Phase 8A paired kernel speedup intervals for ranker D](../figures/paired-uncertainty.png)

Points above one favor D. Resampling used 10,000 draws of the 12 shape IDs with both visits retained. The intervals describe variation within this selected development cohort. [Paired contrasts](../laptop-research/phase8a-results/paired-bootstrap.csv)

**Projected deployment cost.** Prior K=5 tuning cost 56.33/54.83 ms at the median. Full search cost 93.08/97.33 ms. At 10,000 identical-input uses, the cached-wall model favored the prior over full search on 11/12 and 12/12 shapes. Against exact vendor, it favored the prior on 3/12 and 4/12, with one common winner. The kernel-only model favored the prior over vendor on 0/12 in both sessions at that reuse count. [Per-shape break-even estimates](../laptop-research/phase8a-results/break-even.csv)

## Confirmatory evaluation, Phase 8B

**Incomplete due to a changed environment.** Session A stopped during admission on 11 December 2026. A subsequent read-only comparison identified two directly checked mismatches, NVIDIA driver 617.71 versus 582.05 and PyTorch device memory 8,518,041,600 versus 8,546,484,224 bytes. Driver-reported CUDA compatibility also changed from 13.0 to 13.4. PyTorch's CUDA build remained 12.8. The abort preceded the settings transaction, bounded preflight and all reserved-shape workloads. There are zero protected workload checkpoints and no Session B attempt. The 32/40 engineering target in each session remains unevaluated. The 10/12 development results above came from a selected cohort. [Phase 8B status](PHASE8B.md)
