# Blackwell GEMM research

How much does kernel choice matter for a matrix multiplication on an RTX 5060 Laptop GPU? At a reported 55 W ceiling, the library's fresh recommendation for one BF16 decode projection took 284.57 µs. A validated alternative took 114.55 µs. That observation motivated a practical test: ask cuBLASLt for suggestions at **both** storage precisions, check the suggestions on the target, and time a small shortlist. [Power pilot](docs/studies/PHASE6_LLT.md)

This repository follows the investigation from a stock dense arithmetic benchmark to a prospective BF16 tuning policy on one Windows laptop. GEMM means general matrix multiplication. A *peer proposal* is a schedule suggested for the same shape using FP16 descriptors. The prospective study executes the candidate on BF16 operands with FP32 compute. The measurements concern ordinary user-space arithmetic, library selection and operating limits. Laptop hardware restriction registers were never measured.

![Counts of development shapes reaching the strict latency target in two sessions](figures/development-coverage.png)

**Phase 8A, measured on 12 selected development shapes.** In two independent processes the training-derived tuple prior at budget five reached the 5% target on 10/12 shapes each time. Kernel speedup over the exact vendor default was 1.029× and 1.048×. Full search selected its early winner on rounds 1–3 and could itself miss the held-out minimum. The frozen native-order target and learned-ranker preference criterion both failed. [Results and uncertainty](docs/RESULTS.md)

**Cost to use the result.** Preparing and timing five candidates cost a median 56.33 and 54.83 ms. When the measured preparation and cached dispatch costs were projected over 10,000 identical-input requests, the prior beat exact vendor on 3/12 and 4/12 shapes. These are per-shape projections from measured inputs. [Cost model](docs/METHODOLOGY.md)

**Final evaluation incomplete.** Phase 8B Session A stopped during environment admission before preflight or any protected workload. The laptop reported NVIDIA driver 617.71 in place of the required 582.05 and a different device-memory total. Session B did not start. The 40-shape protocol remains frozen and legacy test timings remain sealed. The findings in this release come from the completed development experiments. [Phase 8B status](docs/PHASE8B.md)

## Reproduce the development result

From the root of this directory with Python 3.12, run:

```sh
python -B tools/verify.py
python -B tools/replay.py prospective
```

The first command checks the distribution against its SHA-256 manifest and frozen design. The second reconstructs all 240 Phase 8A policy rows from field-selected checkpoint data and reproduces all 16 paired bootstrap contrasts. Neither command installs packages.

| Start here | Contents |
|---|---|
| [Research journey](docs/JOURNEY.md) | How the question changed from accumulation rate to tuning cost, with a decision for every phase |
| [Methods](docs/METHODOLOGY.md) and [environment](docs/ENVIRONMENT.md) | Arithmetic, workloads, validation, timing, grouping and operating conditions |
| [Results](docs/RESULTS.md) and [negative results](docs/NEGATIVE_RESULTS.md) | Measured comparisons, repeated validation, uncertainty and cost projections |
| [Data and models](docs/DATA.md) | Public measurements, candidate catalogue, training subsets, frozen boosters and release transformations |
| [Reproduction](docs/REPRODUCTION.md) | CPU replay for each major experiment and plotting commands |
| [Limitations](docs/LIMITATIONS.md) and [references](docs/REFERENCES.md) | Interpretation, prior work, software provenance and redistribution |
| [Release plan](GITHUB_RELEASE_PLAN.md) | Repository provenance, release verification and visibility |

The original Python and CUDA study sources are under [laptop-research](laptop-research/). Public views of the measurements are under [data](data/) and the phase results directories. The standalone manifest covers the actual files in this distribution. Cite this research as Swaroop Hebbar K. The original project material is MIT-licensed. [Citation](CITATION.cff) · [MIT license](LICENSE) · [Third-party acknowledgments](docs/REFERENCES.md)
