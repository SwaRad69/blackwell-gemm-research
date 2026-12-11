# Phase 7B — Dataset expansion

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

The 80 °C safeguard stopped collection after 108 of 224 new development workloads. All saved receipts and the restoration verified. The usable expansion added 54 complete development shapes, with 43 for training and 11 for validation. The repeat and stronger final-reference cohorts remain unmeasured. Safety stop · Verified partial dataset

## Frozen design

| Shape source | Phase 7A | Added | Total |
|---|---:|---:|---:|
| Model-derived | 24 | 45 | 69 |
| Systematic | 18 | 45 | 63 |
| Seeded random | 18 | 50 | 68 |
| Total | 60 | 140 | 200 |

There are 120 training shapes, 40 validation shapes and 40 reserved final-test shapes. The model-derived expansion covers attention output, feed-forward expansion and feed-forward contraction with five batch/token settings per checkpoint. Checkpoint geometry was verified as hidden/feed-forward widths of 1,024/4,096 for BERT-large, 2,560/10,240 for OPT-2.7B and 768/3,072 for DistilBERT. The benchmark uses deterministic synthetic operands at those shapes. The systematic strata vary one axis around five centers each. The seeded random strata cover decode, intermediate and large-M regimes with aligned and one-axis-tail cases. [BERT-large config](https://huggingface.co/google-bert/bert-large-uncased/blob/main/config.json) · [OPT-2.7B config](https://huggingface.co/facebook/opt-2.7b/blob/main/config.json) · [DistilBERT config](https://huggingface.co/distilbert/distilbert-base-uncased/blob/main/config.json) · Frozen manifest

The 112 new development shapes yield 224 workload visits. The six archived broad training shapes and 18 new training shapes cover the sampling strata. The two budget comparisons use nested valid candidates in the same timing rounds. The sensitivity comparison selects from rounds 1–3 and retimes those picks on rounds 4–5. Repeat collection independently shuffles timing order for 12 new development shapes while retaining their proposal seeds and input hashes. The final-reference cohort requests up to 120 measurements for all 40 reserved shapes, including the original 12. This is a stronger finite search within the same proposal generator. Candidate exhaustion can make its realized count smaller. Its verifier emits integrity and restoration status without exporting or comparing final-test performance. [Collector](../../laptop-research/phase7b.py) · [Cohort generator](../../laptop-research/phase7b_manifest.py) · [Verifier](../../laptop-research/phase7b_analysis.py)

## Measured coverage and candidate-budget regret

The experiment tested whether the first 20 measured cuBLASLt configurations usually contain a competitive strict-FP32 kernel. The new receipts include 19 model-derived, 16 systematic and 19 random shapes. They cover 2,937 measured workload–configuration pairs and 117,480 eager intervals. All measured pairs passed full-output validation on the fixed inputs. All 108 native defaults were measured and reconstructed byte for byte. Of these, 73 also pass the strict split-K rule. Ninety-nine workloads reached the 20-candidate target. The other nine exhausted the eligible pool at 8–17 configurations. The pool contained 7,741 API-checked but unmeasured proposals. A larger proposal count alone cannot be read as greater measured coverage. [Coverage](../../laptop-research/phase7b-partial-results/coverage.csv)

The new broad audit completed 24 precision workloads across 12 training shapes. The rounds 1–3 pick changed between budgets in one workload. All five-round minima differed in three workloads, with a maximum limited-set regret of 10.53%. The two retimed picks differed by 37.03% in FP16 `M=32, N=768, K=6145` (36.482 vs 26.623 µs). The limited pick's retiming medians were 29.380 and 43.584 µs in the two rounds, versus 26.558 and 26.688 µs for the broad pick. The large retimed penalty therefore has substantial sensitivity to a single round. The direction agrees with the five-round comparison. The broader audit used 2.96× the sampled candidate-block time. Treat this as a sparse-tail result for the observed finite pools. Across the archive and new subset, there are 36 audited precision workloads over 18 training shapes. [New budget audit](../../laptop-research/phase7b-partial-results/budget.csv) · Outlying raw receipt · [Phase 7A budget audit](../../laptop-research/phase7a-results/budget.csv)

The median candidate timing MAD across five round medians was 0.159%, with p90 1.61% and maximum 25.04%. Public tile geometry was available for 2,823 of 2,937 measured pairs. Pool construction took 153 ms at p50 and 225 ms at p95. That includes proposal enumeration, reconstruction, public checks and shortlist ordering in the collector. It is separate from model scorer latency and from launch validation. Verification summary

## Thermal stop and restoration

All 108 saved workloads verified the 105 W current and requested limit with AC present and battery saver off. They had 31,297 retained telemetry observations spanning 49–79 °C. The run spent 158.8 seconds in saved passive cooling pauses. The sustained-load power probe for FP16 `M=1024, N=4096, K=1024` reached 80 °C and raised the safeguard at 105 W, with AC still present. The interrupted workload has no completed candidate timing receipt. The process exited and the controller verified restoration to Performance mode, remembered GPU100 and 115 W current/requested. A separate LLT mode read and NVIDIA power query confirmed the restored state and the recovery journal was clear. Session receipt · Saved stop

The thermal stop closes hardware collection for this cycle. The 200-shape manifest is preserved, with measurements for 114 unique shapes when the Phase 7A archive is included. Phase 7C–7F use 79 training and 23 validation shapes across the two cohorts. The interrupted development prefix was deterministically shuffled. It still represents one new process, and an early hardware stop limits inference about the uncollected workloads. The 12 legacy final-test shapes remain reserved with their Phase 7A measurements. The 28 added final-test shapes and the stronger reference and independent-repeat cohorts have design receipts only.

## Verify the stopped run

Use the original Phase 7A Python environment from the repository root. The verifier checks the frozen shape manifest, receipt hashes, correctly paired precisions, session restoration, validation and timing evidence. It produces a separate partial output. The archived collector retains its shared device lock and hard-stop marker.

See the public reproduction guide for available replay commands.


[Public reproduction guide](../REPRODUCTION.md)
