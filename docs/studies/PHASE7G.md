# Phase 7G — CPU-only autotuning and deployment feasibility

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

**Recommendation 1. Continue ML-guided autotuning for repeated BF16 workloads as a research direction.** On the screened validation pool, D found a configuration within 5% of the retimed reference on 21 of 23 BF16 workloads with three or five benchmarks. It beat the strongest simple ordering at three benchmarks and was close to full empirical search at five. The wider API pool leaves 40% of D's BF16 top-five latencies unknown. The cost estimates favor D over full empirical search on the screened pool and favor cached vendor for short reuse. FP16 offers weaker evidence for adding ML at five benchmarks. Phase 7G ends with this evidence.

## Design and reproduction

Phase 7G tests whether the frozen hardware-aware ranker reduces the number of empirical checks needed to select a fast GEMM, with BF16 primary and FP16 as a comparison. The 79 training and 23 validation shapes are the same complete FP16/BF16 pairs used in Phase 7C–F. The 23 validation shapes had already informed development decisions. All findings here are exploratory. [Frozen protocol](PHASE7G_PROTOCOL.md)

Only the A and D CPU rankers were fitted from the original lock. Both have 96 depth-four histogram trees and use `rank:ndcg` with the locked relevance cutoffs and seeds. The exact archived top-one choices and retimed latencies are verified per workload. The tuple prior uses training data only. Each policy sees the same strict, numerically screened limited shortlist. Descriptors determine order, then rounds 1–3 determine the winner within each prefix and rounds 4–5 measure that winner. The lowest rounds 4–5 latency in the common measured pool defines regret. The retimed full-pool early winner is the sensitivity reference and the candidate selected by conventional full search. [Original ML lock](../../laptop-research/phase7ml-lock.json) · [Reproduction checks](../../laptop-research/phase7g-results/archived-top1-reproduction.csv)

## Top-K results

The BF16 D ranker reached the provisional 80% target with three benchmarks and remained at **21/23 within 5%** with five. The five-candidate budget avoided 323 of 438 measured BF16 candidates, or 73.7%, and avoided 75% on each of the 16 workloads with 20 eligible candidates. On that subset, 14 of 16 D selections were within 5%. Three candidates avoided 84.2% overall. Full search averaged 19.04 candidates per BF16 workload and 19.65 per FP16 workload. All 890 eligible validation candidates had complete early and retiming rounds. The requested budget of 20 was clipped on seven BF16 and five FP16 workloads. Native ordering needed its deterministic fallback on zero of 46 workloads at K=1 and 21 of 46 at K=5, accounting for 43 of 230 top-five positions. [Top-K metrics](../../laptop-research/phase7g-results/topk-metrics.csv)

### BF16 selections within 5% of the measured finite-pool reference

| Policy | K=1 | K=2 | K=3 | K=5 | K=10 | K=20 |
|---|---:|---:|---:|---:|---:|---:|
| Uniform random | 11.0% | 21.4% | 29.5% | 43.6% | 68.3% | 91.3% |
| Native | 17.4% | 52.2% | 60.9% | 69.6% | 91.3% | 91.3% |
| Tuple prior | 47.8% | 52.2% | 56.5% | 82.6% | 91.3% | 91.3% |
| Structural ranker A | 69.6% | 82.6% | 82.6% | 78.3% | 91.3% | 91.3% |
| Hardware-aware ranker D | 73.9% | 78.3% | **91.3%** | **91.3%** | 91.3% | 91.3% |

The strongest simple BF16 ordering by mean regret at K=3 was native. D reduced mean regret from 7.53% to 2.73%, a paired change of −4.79 percentage points (exploratory 95% interval −8.91 to −1.38). It improved the within-5% rate by 30.4 points (13.0 to 47.8). At K=5 the tuple prior was the strongest simple BF16 ordering. D reduced mean regret from 4.69% to 2.44%, a change of −2.25 points (−5.97 to 0.00), and raised the within-5% rate by 8.7 points (0.0 to 21.7). The D K=5 BF16 success interval is 78.3%–100%. Structural A reached the provisional threshold at K=2 and had a lower p95 at that budget than D, though D at K=3 reached two additional workloads. At K=10 native and D made identical BF16 choices. [Paired bootstrap](../../laptop-research/phase7g-results/paired-bootstrap.csv)

### Five candidates versus full search

Each cell gives mean regret, p95 regret and percentage within 5%.

| Policy | BF16 | FP16 | Pooled |
|---|---:|---:|---:|
| Uniform random | 22.73% / 91.48% / 43.6% | 20.78% / 89.03% / 39.4% | 21.76% / 89.03% / 41.5% |
| Native | 6.22% / 30.66% / 69.6% | 1.53% / 2.90% / 95.7% | 3.87% / 29.12% / 82.6% |
| Tuple prior | 4.69% / 29.65% / 82.6% | 3.50% / 21.61% / 82.6% | 4.10% / 27.16% / 82.6% |
| Structural A | 4.90% / 29.65% / 78.3% | 0.58% / 2.69% / 95.7% | 2.74% / 17.03% / 87.0% |
| Hardware-aware D | 2.44% / 17.75% / 91.3% | 0.58% / 2.69% / 95.7% | 1.51% / 8.34% / 93.5% |
| Full early search | 2.39% / 17.75% / 91.3% | 0.17% / 0.29% / 100% | 1.28% / 4.40% / 95.7% |

D K=5 agreed with full search on 44 of 46 selected tags. Its BF16 mean regret against the full early winner was 0.06% and its worst paired excess latency was 1.31%. Its FP16 mean excess was 0.41% and the largest was 9.49%. On FP16, native, A and D put 22 of 23 workloads within 5%. D's 0.94-point observed improvement in FP16 mean regret versus native had a paired interval of −3.86 to +1.03 points. [Paired intervals](../../laptop-research/phase7g-results/paired-bootstrap.csv)

D K=5 attained 1.215×, 1.174× and 1.194× geomean kernel speedup versus the exact vendor in BF16, FP16 and pooled workloads, respectively. The speedups versus first strict native were 1.181×, 1.096× and 1.138×. Restricting to vendor-strict workloads changed the vendor comparisons to 1.078× on 17 BF16 workloads, 1.070× on 18 FP16 workloads and 1.074× pooled. [Top-K metrics](../../laptop-research/phase7g-results/topk-metrics.csv)

At K=20 every ordering selected the full-search tag on every workload and seed. Linear percentile interpolation can give the random mixture a different p95 at this budget because the mixture repeats each workload 64 times. Seed draws do not increase the number of independent shape observations. [Rankings and selections](../../laptop-research/phase7g-results/topk-selections.csv)



### Workload failures

- BF16 `m16-n2048-k2048` and `m32-n8192-k2048` had 30.81% and 19.18% regret with D K=5. Both prefixes contained the fastest retimed candidate. Early timing selected the same configuration as full search on both workloads. Across BF16, D K=5 contained a within-5% candidate on all 23 workloads and early timing selected one on 21.
- With K=3, BF16 `m48-n768-k3072` missed the best configuration and was 37.47% slower than full search. On `m16-n2048-k2048`, the smaller prefix excluded the full-pool early winner and selected a kernel 23.56% faster on retiming. The identical K=3 and K=5 BF16 success counts mask those changes.
- BF16 `m144-n640-k640` was 1.31% slower than native K=5 and full search with D K=5. D was faster than native on five BF16 workloads and tied on 17.
- FP16 `m48-n768-k3072` had 9.49% regret with D K=5. Its prefix missed the best retimed candidate and native K=5 and full search selected that candidate. D was faster than native on two FP16 workloads and tied on 20. [Per-workload selections](../../laptop-research/phase7g-results/topk-selections.csv) · [All regrets above 10%](../../laptop-research/phase7g-results/topk-failures.csv)

## Candidate-generation audit

The 204 development receipts contain 405,969 unique workload–tuple proposals. First origins were native for 1,857, historical for 661, peer precision for 815 and enumeration for 402,636. The generator made 405,969 reconstruction checks, 204 additional exact-vendor checks and 5,307 bind checks. The 46 validation workloads used 82,493 `AlgoCheck` calls in all, with median 1,139 and range 940–3,093 per workload. They issued 276 heuristic queries and took a median 99.0 ms to construct the archived candidate pool. In validation, 890 of 5,386 strict API-compatible entries have known timing. All 4,496 other latencies remain unknown. [Proposal workload records](../../laptop-research/phase7g-results/proposal-workloads.csv)

| Validation source | First-source proposals | Proposals with source | Strict API-compatible | Strict measured | BF16 workloads with a measured within-5% candidate |
|---|---:|---:|---:|---:|---:|
| Native | 424 | 424 | 299 | 224 | 17/23 |
| Historical winners | 141 | 230 | 166 | 166 | 12/23 |
| Peer precision | 194 | 324 | 187 | 181 | 19/23 |
| Enumeration | 80,787 | 81,128 | 5,212 | 752 | 22/23 |
| Native + historical | 565 | 565 | 376 | 301 | 20/23 |
| Native + peer | 618 | 634 | 390 | 312 | 23/23 |
| Native + historical + peer | 759 | 759 | 451 | 373 | 23/23 |
| All sources | 81,546 | 81,546 | 5,386 | 890 | 23/23 |

Native + peer retained 43 of the 50 measured BF16 within-5% candidates and at least one on every validation workload in both precisions. Adding historical winners retained one additional qualifying BF16 tuple. Enumeration contributed eight exclusive qualifying candidates across the two precisions, six of them BF16. These filters apply to receipts generated with all sources. Their coverage is retrospective and their production generation cost is unmeasured. [Source coverage by split and precision](../../laptop-research/phase7g-results/source-coverage.csv)

The wider API-compatible pool exposes the measurement gap. D's BF16 top-five prefixes had 69 known and 46 unknown retimed latencies across 115 positions. Only 3 of 23 prefixes were fully measured. Native had 88 known and 27 unknown, with 8 of 23 prefixes fully measured. D prefixes contained a known within-5% candidate on 21 BF16 workloads, with a possible upper count of 23 if the unknowns qualify. Native's corresponding bound was 17–23. FP16 D had 62 known and 53 unknown at K=5, with a hit bound of 17–23, compared with native's 20–23. These are coverage bounds for candidate presence. Live selection, validation success and the latency of every unknown entry remain unevaluated. [API-pool bounds](../../laptop-research/phase7g-results/api-pool-summary.csv) · [Full prefixes with missing positions retained](../../laptop-research/phase7g-results/api-pool-prefixes.csv)

## CPU scorer and cache

The 64 fresh-process profiles cover eight independent processes for each combination of model and path. Each process records a first inference on the API pool and five warm sweeps. All tested paths reproduced exact scores and stable rankings on 890 limited and 5,386 API-compatible inputs per model. For D this included 230 and 250 missing feature values, respectively, and 4 and 466 tied scores after the first occurrence. [Equivalence](../../laptop-research/phase7g-results/scorer-equivalence.csv) · [Cold profiles](../../laptop-research/phase7g-results/scorer-cold.csv) · [Warm profiles](../../laptop-research/phase7g-results/scorer-warm.csv)

Warm prepared-score and sort times below are median / p95 in µs. The batched rows divide the elapsed time for a 46-workload call by 46.

| Path | A limited | A API | D limited | D API |
|---|---:|---:|---:|---:|
| Original gather + inplace | 577 / 1,334 | 869 / 1,769 | 702 / 1,773 | 1,148 / 2,118 |
| Contiguous float32 + inplace | 474 / 1,014 | 664 / 1,285 | 530 / 1,163 | 782 / 1,587 |
| New DMatrix + predict | 960 / 1,835 | 1,261 / 2,124 | 1,067 / 1,953 | 1,508 / 2,467 |
| Batched contiguous + inplace | 59 / 86 | 164 / 219 | 72 / 104 | 212 / 272 |

The archived top-one score-and-pick path, which uses `argmax`, took a warm median of 619 µs on the D limited pool. On the wider pool, the D contiguous path measured medians of 36.6 µs for input gathering, 1.1 µs for obtaining contiguous input, 715.0 µs for the prediction call and 23.8 µs for sorting. Explicit DMatrix preparation took 646.6 µs. D already gathers a contiguous full-width matrix in the original path. Its original and contiguous process distributions overlap, so the difference between their medians cannot be attributed to contiguous storage alone. A's structural-column slice has a non-contiguous row stride. A full D API-pool batch took 9.74 ms median across 46 workloads. [Scorer summary](../../laptop-research/phase7g-results/scorer-summary.csv)

Building D's API-pool features took 1,326 µs median, with medians of 893 µs for feature dictionaries, 191 µs for Python rows and 211 µs for float32 conversion. For contiguous D the first prediction and sort took 1.34 ms median and 2.27 ms p95. Loading the model in a fresh process took 5.47 ms median. The imports in the independent profile processes took 4.43 s median on this host, separate from model load and first inference. A prepared cache key took 0.68 µs median to look up on a hit and 0.28 µs on a miss. Canonicalizing and hashing a new key took 38.30 µs. The cost model assumes a resident Python process and a prepared key after the first use. Measured CPU scoring supports an amortized tuning miss in this model. Per-dispatch feature construction and scoring would exceed the archived single-GEMM latency for most workloads. [Feature timings](../../laptop-research/phase7g-results/feature-timing.csv) · [Cache timings](../../laptop-research/phase7g-results/cache-timing.csv) · Cost inputs

## Amortization

The base scenario uses actual archived early-round block costs where available. On BF16, median candidate generation was 103.2 ms for each empirical policy. Median benchmark cost was 293.4 ms for full search, 69.0 ms for native top-five and 42.9 ms for D top-five. Median allocated validation cost was 17.6 ms for full search and 4.7 ms for either top-five policy. D added 2.11 ms for feature construction and the unbatched warm scorer on a cache miss. The two top-five policies use equal candidate counts. Their modeled benchmark cost differs because their selected prefixes have different archived per-candidate block costs. [Archived costs](../../laptop-research/phase7g-results/archived-costs.csv) · [Per-policy components](../../laptop-research/phase7g-results/amortization-workloads.csv)

### BF16 base scenario totals

Totals are geometric means across 23 workloads in milliseconds.

| Repetitions | A. Cached exact vendor | B. Cached full empirical | C. Cached D top-five | Cached native top-five | C wins vs A / B / native top-five |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.19 | 495.33 | 193.72 | 225.98 | 0 / 23 / 19 |
| 10 | 0.49 | 495.61 | 194.01 | 226.26 | 0 / 23 / 19 |
| 100 | 3.21 | 498.35 | 196.88 | 229.15 | 0 / 23 / 19 |
| 1,000 | 30.07 | 525.30 | 224.54 | 257.11 | 0 / 23 / 19 |
| 10,000 | 298.65 | 772.23 | 467.79 | 506.83 | 2 / 23 / 20 |
| 100,000 | 2,984.44 | 3,030.39 | 2,710.42 | 2,820.85 | 9 / 23 / 19 |

- **C versus full empirical B.** C is cheaper on every workload through 100,000 repetitions in all three scenarios under the archived shortlist assumption. In the base case B eventually catches C at approximately 1.24 million calls for BF16 `m144-n640-k640` and 206,042 for FP16 `m48-n768-k3072`, the two shape-precision workloads where B runs a faster kernel. Lower tuning cost explains C's modeled advantage elsewhere.
- **C versus exact vendor A.** The vendor is cheaper on all workloads through 1,000 repetitions in the base case. Under continued reuse, 21 BF16 workloads have a modeled crossover favoring C. Among those workloads the median is 108,995 uses and the range is 5,701–3,052,627. At 100,000 uses C wins on 9 BF16 workloads in the base scenario and 9–10 across the three scenarios. The identical-key reuse assumption includes the validated input hash. Workloads with changing quantized input bytes miss this prototype even if dimensions match.
- **C versus native top-five.** C wins on 19 of 23 BF16 workloads at one call in the base scenario and 18–19 across scenarios. At a matched five-candidate budget, the profile's warm scoring cost matters less than the modeled cost of the particular candidate benchmarks. In FP16, C wins at one call on 15 of 23 in the base scenario and only 8 of 23 in the high scenario with cold model load. FP16 K=5 within-5% coverage is identical for native and D, and their paired kernel interval spans parity.

These costs combine archive GPU blocks and local CPU profiles under the recorded assumptions. They estimate miss amortization for a shared retrospective shortlist. The unknown API-pool outcomes, standalone vendor-query cost, production validation cost and physical cache hit rate prevent a prospective end-to-end estimate. Low, base and high assumptions and per-workload crossover direction are available for each precision and pooled. [Amortization totals](../../laptop-research/phase7g-results/amortization-summary.csv) · [Workload break-even](../../laptop-research/phase7g-results/break-even.csv)

## Reading the artifacts

The Top-K metrics include requested and actual budgets, median, mean, p95 and maximum regret, threshold rates at 1%, 5% and 10%, and geomean kernel speedups against the exact vendor and first strict native. The prefix metrics distinguish finding at least one qualifying configuration, retaining a fraction of all qualifying configurations, and selecting a qualifying configuration using early timings. The strict-compatible vendor subset has separate rows. Per-workload records show every ranked prefix and early choice, with random seed attached. The paired bootstrap resamples shape IDs with both precisions together in the pooled analysis and retains all seed outcomes within each shape. [Top-K metrics](../../laptop-research/phase7g-results/topk-metrics.csv) · [Rankings](../../laptop-research/phase7g-results/topk-rankings.csv) · [Selections](../../laptop-research/phase7g-results/topk-selections.csv) · [Paired intervals](../../laptop-research/phase7g-results/paired-bootstrap.csv)

The proposal audit counts unique tuples by first source and by overlapping membership. The 7A/7B generators both issue three heuristic calls for each of the target and peer precision, and one target algorithm-ID enumeration. A successful reconstruction reaches `AlgoCheck` after initialization, setting public attributes and verifying readback. The exact vendor blob adds a separate check. Every attempted bind adds a check before launch and numerical validation. The distinct API-stage totals follow the archived return stages, plus the generator control flow. The capability-query count has a range because the archived tiles and stages can be fallbacks. [Proposal workload records](../../laptop-research/phase7g-results/proposal-workloads.csv) · [Generator](../../laptop-research/phase7a_candidates.py) · [Bind path](../../laptop-research/power_gemm.py)

Dimensions and storage precision are known at dispatch. Public tuple fields come from a native or historical descriptor or from a proposed enumerated variant. Tile, wave and memory features are deterministic functions of those fields, shape and archived device properties. The target workspace requirement is an input to A and D and comes from the target check for reconstructed proposals. The API wave estimate is recorded but unused by the rankers. A check supplies compatibility evidence and workspace; bind, launch and numerical checks establish eligibility on the archived inputs. [Feature formulas](PHASE7A_SCHEMA.md) · [cuBLASLt AlgoCheck reference](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasltmatmulalgocheck)

The CPU profile runs each path first in fresh Python processes and times the prepared scorer with a fixed 96-tree model. It separates feature dictionaries, Python rows and NumPy conversion from candidate gathering, explicit input preparation, prediction and ranking. Internal inplace input handling is inside the prediction timer. Per-workload batch throughput is the elapsed full-batch time divided by the number of independent workloads, with each workload separately ranked. [Profile implementation](../../laptop-research/phase7g_profile.py) · [XGBoost prediction documentation](https://xgboost.readthedocs.io/en/stable/prediction.html)

The cache prototype keys on dimensions, full operation layout and leading dimensions, individual buffer strides and alignment, precision and scalar/epilogue settings, workspace, device identity, versions, power and operating contract, validation input and tolerance, and policy identity. The snapshot stores the public tuple and stack-specific opaque bytes. A contract or policy change misses, and explicit invalidation removes the exact entry. A version or fingerprint mismatch rejects the snapshot. Cache cost assumes callers reuse a prepared key after a miss. An application that constructs and hashes a key per dispatch would incur the separately measured key-build cost each time. [CPU cache](../../laptop-research/phase7g_cache.py) · [Cache tests](../../laptop-research/test_phase7g.py)

The amortization model assigns the archived full pool-generation cost to both conventional and ML-guided tuning. Base benchmark cost uses elapsed blocks for rounds 1–3 and proportional graph setup. The block timer starts after passive cooling. Validation wall time is allocated across attempted binds. The low scenario uses event intervals plus estimated warmups in place of elapsed blocks and graph setup. The high scenario adds collection setup, including the shared numerical reference, and cold scorer startup for D. Exact-vendor query costs of 10, 100 and 1,000 µs are assumptions because the archive did not time the top-one query separately. Warm and cold CPU terms are measured on the broader archived API pool. Per-call kernel cost is the archived selected rounds 4–5 graph latency. Tuning and execution totals are estimates based on that workload and shortlist archive. [Per-candidate archived costs](../../laptop-research/phase7g-results/archived-costs.csv) · [Cost components and totals](../../laptop-research/phase7g-results/amortization-workloads.csv) · [Crossovers](../../laptop-research/phase7g-results/break-even.csv)

## Reproduce

From the workspace root, use Windows Python 3.12.7 and the pinned `requirements-phase7-cpu.txt` packages. The existing environment uses `.venv/phase7-cpu-deps` as the package directory. The main output directory must be new. The second command using `--verify-against` repeats the deterministic work and uses the first run's measured CPU costs for the reproduced amortization tables.

See the public reproduction guide for available replay commands.

The replay uses the restored development receipts and reads only manifest and design metadata for the reserved final cohort. The 80 °C stop marker and frozen input hashes are retained in the run receipt. Run receipt

All six CPU-only tests passed. An independent run reproduced the saved rankers, all 18,860 selections, every ranking and paired interval, the plot, proposal and cost audit tables, and the amortization outputs. The initial cost CSV comparison exposed last-digit differences between NumPy and Python scalar summation. Converting cost inputs consistently to Python floats before summation made the reused-timing outputs byte-identical. The scorer timing distributions are measured samples and the independent replay shares their recorded cost inputs. Reproduction verification


[Public reproduction guide](../REPRODUCTION.md)
