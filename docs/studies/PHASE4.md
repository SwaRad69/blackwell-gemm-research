# Transformer projection GEMMs on the RTX 5060 Laptop GPU

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

**Continue the M=32 native FP32 tiling investigation. Deprioritize runtime selection of two-stage accumulation.** At M=32, a 32-row tile reduced median latency to 104.4 µs with FP32 accumulation in two independent AC processes. The faster tested FP32 library layout took 117.0 and 115.3 µs. Two-stage K=64 on the same tile took 103.5 and 103.7 µs and introduced extra rounding. The larger, reproducible advantage belongs to the implementation and shape. The arithmetic change accounted for under 1 µs of the median difference.

All five problems are synthetic bias-free projections. M counts input rows, K the input width and N the output width. FP16 activations, weights and outputs are held fixed. An FP32 label refers to requested accumulation precision. No deployed model, token latency, accuracy or perplexity was measured.

## 1. Where does extra arithmetic throughput help?

A projection reuses the same weights for each activation row. With one row, each weight supports roughly one multiply-add before the kernel moves on. More rows allow more arithmetic per byte. Prior work demonstrated two-stage accumulation on a square 4096³ Ada workload. The published sm_120 implementation explores shared-memory staging, warp tiles and instruction reuse; the NVIDIA CUTLASS GeForce examples also illustrate architecture-specific kernels, including different precision contracts. None supplies a performance guarantee for the shapes here. [Patterson](https://www.spatters.ca/two-stage-fp16-mma) · [Handwritten Blackwell kernel](https://github.com/waynehacking8/blackwell-tensorcore-kernels/blob/main/src/gemm_mma.cu) · [CUTLASS GeForce examples](https://github.com/NVIDIA/cutlass/tree/main/examples/79_blackwell_geforce_gemm) · [NVIDIA GEMM performance guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)

Each entry is a pair of independent run medians in microseconds, rounded to the nearest microsecond. K=4096 throughout. Each library column gives the lowest median among direct cuBLAS GemmEx, PyTorch mm with contiguous K×N weights, and mm with a transposed view of prepacked N×K weights. This last convention implements a bias-free linear layer with resident weights. Prepacking weights is outside timing for every layout. The initial custom kernel uses a 64×64 tile. Its small-M rows below assume padded activations are already resident; the CSV also reports the cost of copying the incoming activation. Time includes the final output store. Only useful logical FLOPs count.

| M | N | FLOP/byte | Library FP16 | Library FP32 | Custom native FP32 | Two-stage K=64 | Two-stage K=256 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 1.0 | 125 / 103 | 125 / 104 | 131 / 123 | 130 / 110 | 131 / 109 |
| 32 | 4096 | 31.5 | 98 / 98 | 114 / 131 | 118 / 124 | 105 / 104 | 105 / 105 |
| 128 | 4096 | 120.5 | 147 / 132 | 170 / 135 | 205 / 232 | 177 / 150 | 182 / 203 |
| 512 | 4096 | 409.6 | 442 / 453 | 721 / 788 | 955 / 859 | 803 / 742 | 829 / 806 |
| 128 | 14336 | 123.1 | 559 / 467 | 887 / 785 | 1249 / 1129 | 1146 / 1017 | 858 / 1510 |

The two layout runs used AC power, battery saver off, Windows Balanced, and 50 W at every limit snapshot. Temperatures spanned 44–58 °C. Laptop clock variation and dispatch selection matter, particularly on the two larger projections. At M=1 the best FP32 library layout erased the apparent win seen with contiguous K×N weights alone. At M=512 the direction versus FP32 changed between runs. For the wide MLP-like shape, K=1024 sometimes looked fast, but exceeded the pilot 0.1% normal-input relative-error criterion in both runs. The results compare observed dispatches, without an exhaustive cuBLASLt algorithm search. [All interval timings, ranges and errors](../../laptop-research/raw/phase4-shape-summary.csv) · Run 1 · Run 2

### Bandwidth and compute interpretation

The ideal arithmetic intensity is 2MNK / [2(MK + KN + MN)], counting one FP16 read of each input and one FP16 output write. A 128 MiB device copy benchmark counting both read and write measured 264.5 and 263.2 GB/s. Contemporaneous square dense cuBLAS controls measured 24.9 and 32.5 TFLOP/s with FP32 accumulation, 62.5 and 63.0 with FP16 accumulation. The empirical crossover, arithmetic rate divided by bandwidth, was about **94–123 FLOP/byte for FP32** and **236–239 for FP16**.

- **M=1 and M=32 are bandwidth-oriented.** Both load a 32 MiB weight matrix. Alternating two equal-valued allocations puts 64 MiB of weights in circulation against 32 MiB of L2. Their similar times despite 32× different useful arithmetic support the bandwidth interpretation. Launch and grid utilization also matter. The custom kernel physically computes 64 rows even at M=1.
- **The two M=128 cases are near the FP32 crossover and below the FP16 crossover.** The ideal model favors a memory limit for FP16; FP32 is transitional. The wide case streams 112 MiB of weights per call and spans more blocks. Timing variability and differences in library schedules prevent a unique attribution of the observed stalls.
- **M=512 is compute-oriented in the ideal model.** It has enough reuse that arithmetic cost becomes visible, including a large difference between the library precision modes. The custom implementation can still be constrained by repeatedly loading tiles or by scheduling. The copy measurement is a streaming reference; it does not measure actual GEMM DRAM transactions. These classifications are roofline inferences, with no hardware performance counters.

### Interval and error

Across the five normal-input shapes, sampled relative L2 error for two-stage K=16 ranged from **0.0258% to 0.0298%**, for K=64 from **0.0368% to 0.0389%**, and for K=1024 from **0.1173% to 0.1331%**. At M=32, K=16/32/64/128/256/512/1024 gave **0.0298/0.0327/0.0389/0.0480/0.0625/0.0868/0.1216%**. Corresponding sampled maximum absolute errors were **0.100/0.084/0.104/0.136/0.180/0.259/0.447**. FP32 GemmEx gave 0.0212% and 0.069 there. Maximum absolute error need not change monotonically with interval. Increasing the interval delivered little at small M, where weight movement dominates. Per-shape, per-interval median useful throughput, mean and maximum absolute error, relative error and timing spread are in the [summary CSV](../../laptop-research/raw/phase4-shape-summary.csv).

## 2. Does the tile or the accumulator explain the M=32 result?

Halving the CTA height retains each warp's 32×32 output tile, uses two warps in place of four, and accepts M=32 activations directly. It keeps input staging and MMA shape fixed. At M=32 the original tile must compute 32 unused rows; this controlled comparison also charges the copy into its padded input. At M=512 neither tile needs padding, and halving the height doubles the number of block rows that request the same B tiles. This tests reuse as well as the costs of padding and changing warp count.

| M | Method | Run 1 µs | Run 2 µs |
|---:|---|---:|---:|
| 32 | Best tested library FP16 / FP32 | 102.5 / 117.0 | 102.5 / 115.3 |
| 32 | 64-row native FP32 / fused K=64 | 112.6 / 110.9 | 112.6 / 111.0 |
| 32 | 32-row native FP32 / fused K=64 | **104.4 / 103.5** | **104.4 / 103.7** |
| 512 | Best tested library FP16 / FP32 | 344.4 / 556.1 | 355.0 / 595.5 |
| 512 | 64-row native FP32 / fused K=64 | 695.4 / 619.3 | 690.8 / 637.1 |
| 512 | 32-row native FP32 / fused K=64 | 806.5 / 876.8 | 774.8 / 876.8 |

These paired runs used AC with 75 W at every sampled limit. Within each trial, both FP32 library layouts were slower than the 32-row native FP32 kernel on M=32 in **16 of 16** trials. The same tile lost on M=512. Registers per thread remained 70 for native FP32 and 76 for K=64 with zero local bytes. Shared bytes per CTA fell from 19,456 to 14,336. The occupancy API predicts five 128-thread blocks (41.7%) versus six 64-thread blocks (25%). At M=32 the grid has only 64 CTAs for 26 SMs with either tile. At M=512 the grid grows from 512 to 1024 CTAs with the smaller tile. Occupancy percentages alone do not predict the winner. Full outputs on both tile shapes matched bit-for-bit at each tested precision. Runtime bounds and trial-level results are available in the first and second receipts.

## 3. Can input statistics choose precision cheaply enough?

We used M=32 because it showed headroom before layout tuning. The decision was between fused K=256 and cuBLAS FP32. Ground truth used **every one of the 131,072 outputs** against CPU FP64 for 36 matrix pairs, six seeds per case across two processes. A positive label means the fast path produced any nonfinite output, relative L2 above 0.001, or maximum absolute error above 0.5. These are research thresholds for the quantized inputs. They have no demonstrated relationship to logits, token selection or model quality. Both FP32 controls passed on all 36 pairs.

| Challenge | Observed fast-path result |
|---|---|
| Normal | All six passed. Relative error 0.0636–0.0641%, max absolute 0.193–0.220. |
| Reciprocal scaling along K | All six passed with similar errors. Large activation and weight magnitudes occurred at different K positions. Global maxima falsely flagged all six. |
| Opposing halves, one residual term | Relative error 0.408–0.601%, max absolute 0.031–0.057. Small absolute errors mattered because the reference result was small. |
| Same cancellation, reordered second half | Relative error 3.21–4.63%, max absolute 0.183–0.226. Reordering broke a cancellation screen that assumed corresponding positions in the two halves. |
| Dense intermediate overflow | All 131,072 fast outputs nonfinite in each matrix despite a representable exact result. |
| Rare localized overflow | Exactly **one nonfinite output per matrix**. The other outputs had relative error near 0.064%; a global norm restricted to finite entries would conceal the failure. |

Each magnitude screen tests 256 × max|A| × max|B| against 90% of FP16's largest finite value. This bounds the *exact* magnitude of a chunk if the supplied maxima are true. It does not bound relative error under cancellation. Random sampling uses 256 entries per matrix. An additional indicator samples 256 product pairs at the same offset in opposite K halves and compares the magnitude after addition with the original magnitudes. The predictor flags risk when the ratio falls below 0.1. Seeds and addresses are independent of the planted outlier location. Precomputed index tensors favor the sampling approach. The metadata-only screen assumes both maxima already exist as host scalars.

| Screen | True positive | False positive | False negative | True negative | Decision µs | Full selected call µs |
|---|---:|---:|---:|---:|---:|---:|
| Always fused | 0 | 0 | 24 | 12 | 0.4 | 92.5 |
| Existing maxima | 12 | 6 | 12 | 6 | 0.8 | 97.7 |
| Sampled maxima | 6 | 6 | 18 | 6 | 222.8 | 326.6 |
| Sampled maxima + paired cancellation | 12 | 6 | 12 | 6 | 610.2 | 732.2 |
| Existing maxima + paired cancellation | 18 | 6 | 6 | 6 | 167.3 | 313.9 |
| Always cuBLAS FP32 | 24 | 12 | 0 | 0 | 0.4 | 117.5 |

A false negative means accepting a fast result that failed the criterion. Random magnitudes missed all six rare outliers. Existing maxima detected them but missed both cancellation classes. Adding the paired indicator caught aligned cancellation and missed all six permuted cases. In six-seed groups, these counts describe the constructed workload mix, not a deployment failure probability.

Times include actual routing, host-device synchronization and the selected GEMM, measured on one resident weight and a pre-padded activation. They are medians across cases of per-case timing medians, and differ from alternating-weight CUDA-event batches. The median cost to **create** both maxima by scanning the inputs was 496 µs. A producer that exposes metadata on the device may still need to pay for a host decision. A fused on-device selector could reduce overhead; the false negatives would remain unless its information improved. Risk run 1 · Risk run 2

## Research decision

Keep the small-M native FP32 kernel as the candidate for a narrowly scoped contribution. Compare it with a cuBLASLt algorithm search and at least one actual layer's strides, bias or epilogue and weight reuse pattern. If that advantage survives, measure full layer latency. Stop general adaptive two-stage tuning for these five shapes unless a realistic workload supplies both a larger repeatable timing margin and validated error criteria. For M=512 and the wide expansion, the immediate engineering question is how input reuse and library algorithm choice affect native FP32 performance. The current data do not establish a cause for the underlying instruction-rate difference.


[Public reproduction guide](../REPRODUCTION.md)
