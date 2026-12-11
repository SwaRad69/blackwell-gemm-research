# Phase 7A — Data-efficient cuBLASLt kernel selection on the RTX 5060 Laptop GPU

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

**The infrastructure is suitable for larger-scale collection on this hardware and software stack.** All 120 shape–precision workloads produced 20 validated limited-set candidates and an exact vendor-default timing at a verified 105 W. The broader search found a faster strict-FP32 configuration in one of 12 audited workloads. On that BF16 boundary case, the limited choice took 4.47% longer on two rounds reserved for retiming. [Budget comparison](../../laptop-research/phase7a-results/budget.csv) · Coverage by workload · Completion checkpoint

## What the candidate budget missed

The audit covers six training shapes in both precisions. The table gives the excess latency of the best strict candidate among the first 20 measured configurations relative to the best strict candidate in the expanded pool, using the five-round medians. Each cell gives equal weight to a single shape and precision. The first 20 include the library default even when its intermediate reduction disqualifies it from this comparison.

| M × N × K | FP16 gap | BF16 gap |
|---|---:|---:|
| 96 × 513 × 768 | 0.00% | **4.22%** |
| 1,280 × 2,048 × 2,048 | 0.00% | 0.00% |
| 32 × 2,048 × 2,048 | 0.00% | 0.00% |
| 64 × 1,024 × 1,024 | 0.00% | 0.00% |
| 128 × 384 × 384 | 0.00% | 0.00% |
| 32 × 3,072 × 4,096 | 0.00% | 0.00% |

On the BF16 miss, the expanded pool supplied 30 measurable configurations including the default, leaving 19 strict candidates in the limited comparison and 29 in the expanded comparison. Both picks used algorithm 24. The limited search selected tile 15 with four K partitions. Broader search found tile 17 with two partitions. Selecting on rounds 1–3 and retiming on rounds 4–5 gave **14.314 versus 13.702 µs**. The two budgets selected the same configuration in the other 11 audits. Expanded candidate timing blocks cost 2.91× as much in aggregate across the 12 audits. This ratio excludes pool construction, graph setup, cooling waits and other workload overhead. The audit estimates misses within a finite sampled pool. Six shapes provide little evidence about the tail of regret in a larger population. [Per-workload counts, selections and costs](../../laptop-research/phase7a-results/budget.csv)

## Compatibility, correctness and transfer

The completed run recorded **2,850 measured workload–configuration pairs** from 194,487 unique proposals across workloads. Another 13,622 passed API checks and remained unmeasured. AlgoCheck rejected 174,874 and 3,141 exceeded the workspace budget. Every configuration advanced to the numerical screen passed on the deterministic inputs. Maximum observed relative L2 error was 0.000295 or lower in FP16 and 0.002379 or lower in BF16. Reconstruction reproduced all 120 native default blobs byte for byte. Of those defaults, 102 met the strict split-K rule and 18 used output-precision intermediate reduction. The six historical winners represented five distinct public tuples. Across 120 target workloads, 510 of their 600 distinct workload-level proposals were compatible and measured. Raw candidate outcomes · Coverage

| Transfer direction | Peer proposals across 60 target workloads | Passed API checks | Timed | Source pick also measured in target limited set, across 36 training shapes |
|---|---:|---:|---:|---:|
| FP16 → BF16 | 480 | 459 | 264 | 26 / 36 |
| BF16 → FP16 | 352 | 352 | 266 | 31 / 36 |

Seventeen of the 36 paired training shapes selected the same public configuration in both precisions on rounds 1–3. Among matched source winners, the median retimed penalty was zero in both directions. The maximum was 23.46% moving FP16 → BF16 and 80.58% moving BF16 → FP16. The denominator for these penalties is the target's own three-round pick retimed on the same final two rounds. Sampling variation can give a transferred choice a negative penalty. Missing counterparts have unknown target latency. This supports using the other precision as a source of proposals while measuring the target workload. [Directed winner comparisons](../../laptop-research/phase7a-results/transfer.csv)

## Latency, variability and feature coverage

Across the 36 training shapes, the fastest strict limited-set graph latencies ranged from 2.43 to 376.99 µs for FP16 and 2.81 to 361.36 µs for BF16. Among training workloads where the default also met the strict reduction rule, its median excess latency over the measured strict best was 0.00% for FP16 (31 workloads) and 7.16% for BF16 (29 workloads). Algorithm 21 supplied 30 of 36 strict winners in each precision, across multiple tile and stage IDs. The sample includes unequal numbers of configurations per algorithm family, and the default itself is part of the limited set. Measured configurations





There were **114,000 individually timed eager GEMMs** and **42,750 timed graph replays** covering 684,000 graph GEMMs. Median within-candidate variability, measured as the median absolute deviation across round medians divided by latency, was 0.135%. The 90th percentile was 0.868% and the maximum was 21.02%. Close rankings can depend on the timing mode or the individual rounds. Geometry-dependent features were available for 2,708 of 2,850 measured pairs. The remaining 142 reported an unspecified tile. Timing summary · [Feature definitions](PHASE7A_SCHEMA.md)

## Operating conditions and collection cost

The final session took **402.6 seconds** from initial transaction setup through verified restoration. Workload collection accounted for 381.0 seconds, including 83.0 seconds in 169 cooling pauses. Per-workload receipts occupy 48.1 MiB. The minimum free CUDA memory at a workload start was 6,836 MiB. The stack used 26 enabled SMs, 32 MiB of L2, driver 582.05, PyTorch 2.11.0+cu128 and cuBLASLt 120804. The Windows plan remained Balanced. Operating contract · Workload costs

GPU100 set the configured TGP to 100 W. A full NVIDIA power query under load and another after timing returned **105 W current and requested for all 120 workloads**. All 30,082 saved probe, cooling and timing telemetry observations had AC on, saver off and a 105 W enforced limit. Sampled temperatures were 47–78 °C. Sampled power draw spanned 11.19–99.65 W and SM clocks 180–2,797 MHz, including idle cooling periods. Software power capping appeared in 56 samples. No sampled thermal slowdown or hardware power-brake flags were set. After collection, LLT restored **Performance mode**, remembered custom preset **GPU100**, and **115 W current and requested**. A separate mode and power query confirmed the restoration, the recovery journal was clear, and a resume verified and skipped all 120 receipts. Session and restoration receipt · Verification summary

An initial unpaced attempt stopped at 81 °C during a timing block and restored the initial state. Its 12 completed workloads remain in a separate archive and contribute zero observations to the final tables. The final run restarted the full frozen manifest with passive cooling before the sustained-load probe and between randomized blocks when the temperature reached its trigger. The original 80 °C stop remained active throughout. Interrupted attempt · Original collector snapshot

## Scope of a larger collection

The pilot supports scaling the number of shapes on this laptop. It demonstrated 20 valid candidates per workload, durable checkpoints, complete exception accounting for proposed configurations, usable cross-precision identities, enough repeats to estimate within-session variability, and verified restoration. Retaining a broader-search subset would let a larger collection detect new budget misses. The boundary-case miss, substantial transfer penalties on some shapes and 142 unspecified tiles all affect how downstream labels and features should be interpreted.

The evidence covers one device, software stack, power limit, layout, input seed and final collection session. Numerical validation covers the generated inputs. The measurements characterize repeated, alternating-weight GEMMs with a hot graph or eager launch stream. Independent sessions, cold or production inputs, end-to-end layer latency, other workspace budgets and model-selection performance remain open. Validation and final test shapes are reserved for future shape-disjoint evaluation.

## Experimental design

The pilot freezes 60 shapes and measures both FP16 and BF16 input/output with FP32 compute. The 24 model-derived GEMMs cover attention output and feed-forward projections in MiniLM, BERT-base, OPT-1.3B and ViT-B/16. The remaining shapes cover exact boundaries, one-element tails along each axis and three seeded size regimes. Each workload uses two alternating weight buffers, fixed deterministic inputs and an 8 MiB workspace budget. The largest estimated allocation is 340 MiB, before the additional 512 MiB free-memory margin. Workload manifest · Frozen JSON · [Layer provenance and schema](PHASE7A_SCHEMA.md)

| Shape source | Train | Validation | Final test | Total |
|---|---:|---:|---:|---:|
| Model-derived | 14 | 5 | 5 | 24 |
| Systematic | 11 | 4 | 3 | 18 |
| Seeded random | 11 | 3 | 4 | 18 |
| **Total** | **36** | **12** | **12** | **60** |

Both precisions, all repeats and all configuration attempts inherit the same shape split. The factory-mode and LLT Phase 6 discovery shapes were excluded from final testing. Related model layers and neighboring dimensions can occur in different splits, so this design evaluates transfer to unseen shapes within the sampled families. New-family generalization would require a model- or family-grouped split. Candidate-budget comparisons, cross-precision winner comparisons and performance figures use training shapes. The pilot ends at data collection and descriptive analysis.

### Timing and precision

Each workload queries the default at 105 W with a disabled heuristic cache. Candidate construction also tries opposite-precision recommendations, all six Phase 6 winners and schedules built from device-reported algorithm capabilities. Each candidate must pass target-side API validation, a launch and a full-output numerical comparison before timing. The limited set takes the first 20 successes in the frozen selection order. Six preassigned training shapes admit up to 60. Both budgets share identical measurements for candidates in their intersection. [Candidate generator](../../laptop-research/phase7a_candidates.py) · Raw receipts

Each of five rounds randomizes candidate order. Eight adjacent eager CUDA-event intervals retain per-GEMM variability. Three additional intervals measure replays of a graph containing 16 GEMMs, reducing the influence of Python submission time on small workloads. The primary latency is the median of the five per-round graph medians divided by 16. The CPU FP64 reference is computed from the actual quantized inputs. The relative L2 limits are 0.0007 for FP16 and 0.004 for BF16. The exact vendor default is kept as a comparator when it uses reduced-precision split-K intermediates. Budget and transfer comparisons require compute-type split-K reduction. [Timing implementation](../../laptop-research/phase7a.py) · [Field definitions and formulas](PHASE7A_SCHEMA.md)

### What the features describe

The public configuration contains algorithm, tile, stage, split-K, reduction, swizzle, custom, inner-shape and cluster identifiers. Shape geometry and queried device properties supply estimates of output tile count, edge utilization, wave utilization under a one-CTA-per-SM assumption, arithmetic intensity, operand footprint relative to L2 and within-tile reuse. Unknown tile geometry stays blank. There are no measurements of actual occupancy, internal register use, shared memory, cache hit rate or DRAM traffic. Derived candidate table · [NVIDIA cuBLASLt reference](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#using-the-cublaslt-api)

### Relation to prior work

Hardware-aware features, supervised kernel selection, ranking with uncertainty and cross-precision transfer are established research directions. Chandran et al. study feature construction, ranking and transfer in a much larger CUTLASS space. Prior supervised-learning and low-bit CUTLASS studies also motivate retaining class identities and continuous timings. This pilot addresses the narrower collection question for one laptop, one power limit and configurations exposed by cuBLASLt. [Hardware-Aware Features for CUTLASS Kernel Selection](https://arxiv.org/abs/2609.35587) · [Tailoring CUTLASS GEMM using Supervised Learning](https://doi.org/10.1109/ICCD58817.2023.00077) · [Leveraging Large-Scale Data for Efficient Low-Bit CUTLASS GEMM Optimization via Neural Networks](https://doi.org/10.26599/BDMA.2025.9020065)

Blackwell microbenchmark and CUDA Tile studies give architectural and workload context. Their devices, programming interfaces and measurements do not supply missing kernel properties for this laptop. [Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks](https://arxiv.org/abs/2507.10789) · [Evaluating CUDA Tile for AI Workloads on Hopper and Blackwell GPUs](https://arxiv.org/abs/2604.23466)

## Reproduce, resume and verify

Run from the repository root with the Phase 6 Windows Python environment and the running Legion Toolkit application. Python, the PyTorch wheel's CUDA/cuBLASLt libraries, NVML, NVIDIA-SMI, NumPy and Matplotlib were available on this host. The archived Phase 6 rankings and workload receipts are inputs to the generator.

See the public reproduction guide for available replay commands.

The collector keeps a per-output lock and uses the Phase 6 controller's shared device lock. It journals the original mode, remembered custom preset and full limit pair before changing modes. Each valid workload is written atomically and hashed. Resume checks the design and earlier receipts, resumes at an unfinished workload, and checks the active operating contract before new measurements. After a hard stop the shared controller can recover on AC. The operating changes in this study consisted of selecting the existing GPU100 preset and restoring the starting mode and preset. Frozen design · Operating contract · Recovery procedure


[Public reproduction guide](../REPRODUCTION.md)
