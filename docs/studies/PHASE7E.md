# Phase 7E — Data efficiency

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

The hypothesis is that a ranker using hardware-aware features needs fewer measured workloads to achieve useful regret than the same ranker using structural descriptors. Each of five sampling seeds supplies one nested sequence of 10, 25, 50, 100 and all training shapes. Both precisions enter together. Each method at a given seed and budget receives the exact same workload–candidate observations, restricted to the first 20 successfully timed candidates per workload. The learned tuple prior is an additional low-complexity comparison. The curves use a fixed outer validation set and show the median and full range over subset seeds. The full training budget is identical across seeds and measures no subset sensitivity. [Implementation](../../laptop-research/phase7ml.py)

The expansion decision compares 100 shapes with the full budget. It requires improvement in both median and p95 for at least three of five seeds for the same model, with a practical margin of at least one percentage point in median regret or two in p95. The independent repeat provides a scale for timing variability, and a further collection would need to offer practical value relative to the simpler selector. Decision rule

## Observed learning curves

The thermal stop left 79 training shapes, so the available budgets were 10, 25, 50 and 79. Each cell gives median regret and p95 regret, each summarized by its median across the five seeds.

| Training shapes | Tuple prior | Structural ranker | Hardware-aware ranker |
|---:|---:|---:|---:|
| 10 | 11.20% / 91.54% | 6.44% / 91.54% | 7.27% / 91.54% |
| 25 | 10.99% / 90.45% | 5.60% / 74.50% | 4.25% / 65.06% |
| 50 | 9.70% / 89.40% | 5.60% / 55.30% | 2.77% / 38.75% |
| 79 | 10.99% / 125.17% | 4.25% / 49.16% | 2.55% / 28.75% |



The hardware-aware ranker had no aggregate benefit at 10 shapes. At 50 it improved on the structural ranker in median regret in five of five paired subsets and in p95 in three of five. The median-seed 50-shape result also beat the 79-shape structural fit on both metrics on this validation set. The hardware-aware model's p95 at 50 shapes varied from 27.94% to 55.30% across seeds, so the data do not establish a stable sample-saving ratio. The tuple prior failed to improve monotonically. [All learning-curve metrics](../../laptop-research/phase7ml-partial-results/7e-learning-metrics.csv) · [Exact nested subsets and pair counts](../../laptop-research/phase7ml-partial-results/7e-subsets.json)

In an exploratory 50-to-79 comparison, D achieved the prespecified practical margin and improved both metrics for three of five seeds. A did so for two of five. The planned 100-to-all check and independent-repeat comparison were unavailable. The exploratory improvement cannot establish the expansion criterion. The thermal stop separately closes additional collection in this cycle, so the dataset was not expanded beyond the verified partial cohort.


[Public reproduction guide](../REPRODUCTION.md)
