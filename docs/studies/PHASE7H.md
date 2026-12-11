# Phase 7H — Restricted proposals and configuration reuse

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

**Recommendation 2. Prefer a simpler native-guided strategy using native + peer proposals.** Restricting sources preserved D's BF16 top-five selections and reduced the number of unknown candidates. On the same restricted measured pool, native ordering already reaches 20 of 23 BF16 workloads within 5%, and the tuple prior matches D at 21 of 23. D's kernel interval spans parity against native at five benchmarks. Its stronger result versus native at three benchmarks merits retaining D as a comparison for smaller budgets. Prospective selection, validation and elapsed generation cost remain open.

## Scope and method

Phase 7H reuses the 79 training and 23 validation shape pairs and the saved Phase 7G D booster on CPU. Both precisions stay paired by shape. The prior uses training data. The validation set already informed Phase 7C–G, so its results and paired intervals are exploratory. [Frozen protocol](PHASE7H_PROTOCOL.md)

The source sets are native, peer, native + peer, native + peer + historical, and all sources, which adds enumeration. Tuple membership can come from several sources. First origin follows the collector's insertion order. Membership in any retained source is sufficient for inclusion. The analyses use the same native, prior and D ordering rules at requested K of 1, 3 and 5. Native recommendations rank first and unranked candidates use the fixed order by split, workspace, public tuple and textual tag. D sorts by descending frozen prediction with textual-tag ties. [Implementation](../../laptop-research/phase7h.py) · [Validation proposal membership](../../laptop-research/phase7h-results/validation-proposal-membership.csv)

The measured analysis filters the exact Phase 7G strict, screened pool. A prefix uses rounds 1–3 to choose a candidate and rounds 4–5 to evaluate it. The original finite-pool minimum measures the combined effect of source filtering and selection. The restricted minimum isolates selection within the filtered pool. The gap between the two minima measures the effect of removing sources. Empty pools count against coverage and within-threshold rates. Means and tails use workloads with a latency, with the observed count printed next to the total. [Selections](../../laptop-research/phase7h-results/restricted-selections.csv) · [Metrics](../../laptop-research/phase7h-results/restricted-metrics.csv)

The API analysis filters the wider pool at proposal-check time and keeps unknown positions in order. The lower bound counts workloads with a known within-5% candidate. The upper bound gives any as-yet-unmeasured prefix entry a chance to qualify. Known bind failures count separately. Both bounds use the original measured reference, which could move if further candidates were timed. They measure candidate presence, while the measured replay tests the candidate selected by early timing. [API prefixes](../../laptop-research/phase7h-results/api-prefixes.csv) · [Coverage bounds](../../laptop-research/phase7h-results/api-coverage.csv) · [Unknown workload–tuples](../../laptop-research/phase7h-results/prospective-unknowns-k5.csv)

## Measured selection

Native + peer contains a measured candidate within 5% of the original pool minimum on all 46 workloads. Among BF16 workloads, source removal changed the minimum only on `m768-n1536-k2048`, by 2.95%. FP16 retained every original measured minimum. Restricted D K=5 reproduced all-source D's selected tag on all 46 workloads. It benchmarked 111 BF16 candidates versus 115 for all-source D, 136 for restricted full search, and 438 for all-source full search. Four BF16 workloads clipped the requested five to four. [Restricted selections](../../laptop-research/phase7h-results/restricted-selections.csv)

| BF16 ordering, native + peer | K=1 within 5% | K=3 within 5% | K=5 within 5% | K=5 original mean / p95 regret | K=5 restricted mean / p95 regret |
|---|---:|---:|---:|---:|---:|
| Native | 4/23 | 14/23 | 20/23 | 2.85% / 18.33% | 2.72% / 18.33% |
| Tuple prior | 14/23 | 18/23 | 21/23 | 2.60% / 17.75% | 2.47% / 17.75% |
| Frozen D | 18/23 | 20/23 | 21/23 | 2.44% / 17.75% | 2.31% / 17.75% |
| Full restricted search | — | — | 21/23 at full budget | 2.39% / 17.75% at full budget | 2.26% / 17.75% at full budget |

D K=5 clears the provisional 80% target at 91.3% (exploratory 95% interval 78.3%–100%). It changes BF16 mean regret versus native by −0.41 percentage points (−1.39 to +0.17) and gives a kernel speedup of 1.004× (0.998–1.013×). The policies tie on 21 workloads and each wins one. Against the tuple prior, D ties 22 of 23 and changes mean regret by −0.16 points (−0.47 to 0.00). At K=3 D gains six successes over native. The two-success gain over the prior has a paired interval of −8.7 to +26.1 points. [Paired bootstrap](../../laptop-research/phase7h-results/paired-bootstrap.csv)

Native-only native ordering reaches 15 of 23 BF16 at K=5 and full native-only search reaches 16 of 23. Native + peer with native ordering reaches 20 of 23. Peer-only leaves three BF16 workloads empty and D K=5 there reaches 17 of 23. Adding historical winners recovers one more BF16 near-optimal measured tuple and leaves the D K=5 choices identical. FP16 native + peer D and native both reach 22 of 23 at K=5. Native-only D K=5 and full native-only search reach 23 of 23 FP16. The paired FP16 kernel interval for D versus native on the union is 0.990–1.035×. [Precision and source metrics](../../laptop-research/phase7h-results/restricted-metrics.csv)

- On BF16 `m16-n2048-k2048` and `m32-n8192-k2048`, restricted D K=5 contains the retimed best but early timing chooses configurations with 30.81% and 19.18% regret. Full restricted and full original search make those same early choices.
- On BF16 `m144-n640-k640`, restricted D is 1.31% slower than restricted native and full search. At K=3, source restriction raised D's retimed result by 30.81% on `m16-n2048-k2048` relative to all-source D.
- The BF16 peer-only empty workloads are `m192-n768-k513`, `m32-n6145-k4096` and `m80-n1535-k640`. FP16 `m48-n768-k3072` is 9.49% slower with D K=5 than native and full search in the union. [Individual selections](../../laptop-research/phase7h-results/restricted-selections.csv) · [Paired regressions](../../laptop-research/phase7h-results/paired-regressions.csv)

## API pool and generator work

| BF16 API-compatible K=5 policy | Known / positions | Unknown | Fully measured prefixes | Within-5% presence bound |
|---|---:|---:|---:|---:|
| Native-only native | 76 / 98 | 22 | 8 | 17–23 |
| Native + peer native | 90 / 112 | 22 | 8 | 18–23 |
| Native + peer prior | 105 / 112 | 7 | 16 | 23–23 |
| Native + peer D | 102 / 112 | 10 | 15 | 22–23 |
| Native + peer + historical D | 103 / 112 | 9 | 16 | 22–23 |
| All-source D | 69 / 115 | 46 | 3 | 21–23 |

Restricted D has 10 unknown positions across eight BF16 workloads. `m48-n768-k3072` is the one lacking a known near-optimal candidate. Its unresolved tag at rank four is `21.5.1.0.0.0.20.0.0`. The prior has a known near-optimal candidate on every BF16 workload and seven unknown positions may still affect early selection. FP16 union D has 28 unknown positions and a presence bound of 22–23 workloads. The strict proposal-check-compatible archive contains zero known numerical or bind failures on validation. Unknown entries still need target-side execution and numerical checks. [API coverage](../../laptop-research/phase7h-results/api-coverage.csv) · [Unknown positions](../../laptop-research/phase7h-results/prospective-unknowns-k5.csv)

| Source, pooled validation | Unique proposals | Strict API-compatible | Heuristic queries | Target reconstruction checks | Extra vendor checks |
|---|---:|---:|---:|---:|---:|
| Native | 424 | 299 | 138 | 424 | 46 |
| Peer | 324 | 187 | 138 | 324 | 0 |
| Native + peer | 634 | 390 | 276 | 634 | 46 |
| Native + peer + historical | 759 | 451 | 276 | 759 | 46 |
| All sources | 81,546 | 5,386 | 276 | 81,546 | 46 |

The union removes 80,912 unique reconstructions and proposal checks, 99.2% of the archived workload-level total. It also avoids 46 algorithm-ID queries, 1,012 enumeration initializations, and 6,072–8,096 capability queries. The archive resolves at least 81,128 enumeration visits. The collector caps the total at 141,312 across validation. Config writes fall from 652,368 to 5,072 under the original reconstruction path. Full generation took a median 99.0 ms on validation. Per-source elapsed time is unknown, including the relative cost of the 276 heuristic queries retained by the union. [Operation counts](../../laptop-research/phase7h-results/proposal-operation-summary.csv) · [Per-workload operations](../../laptop-research/phase7h-results/proposal-operations.csv)

## Configuration cache

Version 2 keys on dimensions, batch count and strides, separate A/B/C/D storage types and compute and scaling types, transpose, layout, leading dimensions, strides, scalar values and pointer mode, epilogue, aliasing, workspace, alignment requirements, device/runtime identity, operating and arithmetic policies, and selector version and model hash. Actual alignment and available workspace are checked on a prepared-key hit. For the archive-backed examples, recorded operand alignment is a conservative entry-level floor. The workspace floor is the documented cuBLASLt requirement. A less-aligned allocation can fail the entry's compatibility check. [CPU cache](../../laptop-research/phase7h_cache.py) · Archive-backed snapshot · [cuBLASLt matmul reference](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasltmatmul)

Each cache entry stores the public tuple and a 64-byte opaque descriptor bound to the device and software fingerprint. Evidence under the selected configuration records quantized input hash, distribution, full-output reference, relative L2 and maximum absolute errors, tolerance and graph round medians. A new input can return the configuration with `compatible_unverified_input`. Only matching evidence within the requested tolerance yields `exact_input_validated`. Known validation failures and incompatible execution resources have distinct statuses. The caller supplies the current execution contract and the input identity. The prototype has no launch path. [Implementation](../../laptop-research/phase7h_cache.py)

Changing a structural field, driver, library or model version selects a new key. Explicit invalidation removes the configuration and evidence. Replacing a configuration drops its evidence. The JSON snapshot integrity check covers version, contract, configuration and evidence, and writes atomically for a single writer. Stale versions and corrupt snapshots are rejected. Strict fallback requires a cache entry under the same execution and strict arithmetic contract and exact usable evidence. A missing or unverified fallback leaves the request unresolved and requires a separately validated strict configuration before use. [Tests](../../laptop-research/test_phase7h.py)

### Synthetic cache reuse

Each trace has 256 accesses, unbounded capacity and the archived alignment contract. Only the archived input has numerical evidence.

| Synthetic trace | G exact-key hits | H execution-key hits | Validated reuse, either cache |
|---|---:|---:|---:|
| One shape, changing inputs | 0/256 | 255/256 | 0/256 |
| One shape, identical input | 255/256 | 255/256 | 255/256 |
| Two alternating shapes | 254/256 | 254/256 | 254/256 |
| Dynamic dimensions, 23 shapes | 46/256 | 233/256 | 46/256 |

The dynamic trace adds 187 unverified structural hits. Real applications may have lower alignment, other input distributions or capacity limits. Their frequencies are outside this synthetic study. [Trace totals](../../laptop-research/phase7h-results/synthetic-reuse-summary.csv) · [Trace accesses](../../laptop-research/phase7h-results/synthetic-reuse-accesses.csv)

Across eight fresh CPU processes, G key construction took 34.18 µs median and H took 103.45 µs. The prepared G hit took 0.29 µs. H took 5.60 µs for a prepared exact hit, 5.13 µs for an unverified hit and 1.31 µs for a miss. H hit timing includes checking alignment, workspace and evidence. Its exact-hit p95 was 8.76 µs. [CPU timing distributions](../../laptop-research/phase7h-results/cache-timing-summary.csv)

## Cost model

The full generator's elapsed time is archived. Restricted and native-only generation times are unknown. Sensitivity uses 1%, 10% and 50% of the workload's full elapsed time as hypothetical inputs. Comparing restricted D with restricted native cancels generator cost. Comparing with native-only uses a separately chosen native-only time, with parallel fraction rows shown in the cost tables. Exact standalone vendor query cost uses the Phase 7G assumption of 100 µs.

Each simulated miss pays generation, feature and scorer costs, the archived rounds 1–3 benchmark block and allocated graph setup for the measured prefix, an allocated numerical screen per benchmarked candidate, and a fresh prepared key. The vendor uses one validation and zero empirical timing rounds. Each call pays lookup and the archived selected graph latency. Scenario hits with novel input hashes add a numerical screen, with reusable structural ordering. The full-pool CPU scorer and feature medians are assigned to both D policies as a conservative proxy. The base, imperfect-reuse, stress, zero-validation and archived-setup cases vary the unmeasured costs and hit conditions equally across policies. The selected kernel costs come from the measured replay. Cost assumptions · [Components per workload](../../laptop-research/phase7h-results/cost-components.csv) · [Scenario workloads](../../laptop-research/phase7h-results/amortization-workloads.csv)

The generation ceiling is the comparator's estimated total minus the restricted D total with generation set to zero, divided by restricted structural misses. Negative headroom makes break-even infeasible at that horizon, even with free generation. Each row records the kernel delta and the long-run cost slope under its stated reuse assumptions. The totals combine archive GPU measurements and CPU cache timing with unmeasured application costs. [Generation ceilings](../../laptop-research/phase7h-results/affordable-generation.csv) · [Ceiling summary](../../laptop-research/phase7h-results/affordable-generation-summary.csv) · [Amortization summary](../../laptop-research/phase7h-results/amortization-summary.csv)

### BF16 base scenario

The geometric-mean totals across 23 workloads are in milliseconds. This scenario assumes one initial miss and charges restricted and native-only generation 10% of each workload's full-source time.

| Executions | Exact vendor | Native-only top five | Full empirical | All-source D top five | Native + peer D | Native + peer native |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5.32 | 60.54 | 499.00 | 197.50 | 80.05 | 81.30 |
| 1,000 | 39.01 | 91.50 | 531.19 | 230.25 | 109.41 | 110.50 |
| 10,000 | 375.35 | 390.39 | 834.76 | 531.55 | 398.62 | 399.76 |
| 100,000 | 3,738.69 | 3,360.95 | 3,731.65 | 3,421.57 | 3,280.37 | 3,285.77 |

The median signed ceilings below give the maximum affordable generation for native + peer D per miss in milliseconds. In parentheses is the number of BF16 workloads with a nonnegative ceiling. The native-only comparison assumes its 10% generation scenario.

| Executions | Versus exact vendor | Versus native-only | Versus full empirical | Versus all-source D |
|---:|---:|---:|---:|---:|
| 100 | −44.97 (0/23) | −1.11 (10/23) | 361.70 (23/23) | 103.10 (23/23) |
| 1,000 | −43.80 (0/23) | −1.11 (10/23) | 361.70 (23/23) | 103.10 (23/23) |
| 10,000 | −29.22 (5/23) | 8.51 (13/23) | 361.70 (23/23) | 103.10 (23/23) |
| 100,000 | 77.67 (17/23) | 13.32 (13/23) | 361.70 (23/23) | 103.10 (23/23) |

- Restricted D beats full empirical and all-source D on all 23 BF16 workloads at these horizons in the archived-cost scenarios. At matched native + peer generation cost, D's modeled total is lower than native on seven workloads at 100 or 1,000 executions and eight at 10,000 or 100,000 in base reuse.
- At 10,000 executions the 1% and 10% structural-miss scenarios leave no BF16 workload with enough headroom for D to beat vendor even with free generation. At the 10% generation assumption and this horizon, D beats native-only on seven workloads with base reuse, three with 1% misses, and two with 10% misses and quadrupled validation. The exact-vendor comparator can use relaxed reduction and serves as a separate policy.
- On `m144-n640-k640`, D's kernel is 0.123 µs slower than either native ordering and full search. It cannot break even with native-only at 100,000 uses even with free generation under the base comparison. Full empirical still has a higher modeled total at that horizon because it measures more candidates. On `m480-n3072-k768`, D and native-only select the same kernel and benchmark plus scorer costs leave a −32.9 ms ceiling at 100,000. [Per-workload cost bounds](../../laptop-research/phase7h-results/affordable-generation.csv)

These scenarios use archived selection outcomes and hypothesized evaluation costs. Live end-to-end costs and actual cache hit rates remain unmeasured.

## Minimal prospective validation plan

The sequence that preserves the archived native + peer proposal policy starts with target and opposite-precision descriptors and the archived workspace and alignment preferences. Run the three archived heuristic queries per precision and take the first eight deduplicated peer recommendations. Read public tuples and deduplicate the union. Initialize each retained tuple for the target precision, set and read back its public attributes, and run `AlgoCheck` against the target operation, including workspace. A shared native/peer tuple can reuse the check on the identical target reconstruction. Direct use of native opaque blobs would require an equivalence check against the reconstructed tuples. Apply the strict FP32 split-K rule and use the verified target workspace requirement as D's input. The exact top-one vendor blob serves as a separate comparator. [Original generator](../../laptop-research/phase7a_candidates.py) · [cuBLASLt heuristic and compatibility operations](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasltmatmulalgogetheuristic)

A future authorized study could start with the exported BF16 native + peer unknown K=5 pairs and their native-order comparators on development shapes. Capture stage wall time for target and peer heuristics, descriptor reconstruction, compatibility checks, features and ranking, full-output validation, and benchmark rounds separately. Validate every selected target configuration on the archived inputs and on distinct development input distributions before treating structural cache reuse as evidence on those distributions. Use matched requested budgets, retain rejected and unknown outcomes, and record alignment and exact-input evidence before caching. Retiming with an independent process would help adjudicate early-round misselections. Any future execution requires separate authorization and resolution of the thermal stop, with the repository's existing power, cooling, lock and verified-restoration conditions. [Prospective unknown list](../../laptop-research/phase7h-results/prospective-unknowns-k5.csv)

## Reproduce

Use the pinned Windows Python 3.12.7 CPU environment from Phase 7G. The output directories must be new. The independent replay uses the first run's cache timing inputs.

See the public reproduction guide for available replay commands.

Seven CPU tests passed. The independent replay reproduced 20 deterministic artifacts byte for byte using the recorded CPU timing inputs. The all-source controls matched 460 measured Phase 7G selections and 276 API-prefix results. Frozen inputs, D model bytes and the thermal stop marker verified by hash. Verification


[Public reproduction guide](../REPRODUCTION.md)
