# Phase 7 methodological references

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

The following references informed the design.

- Chandran et al. describe shape-grouped cross-validation, within-problem ranking, candidate-induced static features, regret against an exhaustively measured held-out CUTLASS catalogue, and nested cross-precision transfer. Their strongest models use information from CUTLASS schedules that cuBLASLt may leave unspecified. Phase 7 uses public cuBLASLt fields, finite measured pools and missing geometry for unspecified tiles. The reported CUTLASS performance is prior evidence for an experiment, with no assumed effect size on this GPU. [Hardware-Aware Features for CUTLASS Kernel Selection](https://arxiv.org/html/2609.35587v1)
- Jarmusch et al. use controlled microbenchmarks to measure pipeline and memory behavior of an RTX 5080 and compare it with an H100 PCIe. Their results motivate distinguishing tile geometry, cache footprint and traffic. The Phase 7 wave and memory features are estimates, and the device properties used here come from this particular laptop. [Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks](https://arxiv.org/abs/2507.10789v2)
- Guo et al. frame low-bit CUTLASS tile and pipeline selection as supervised classification using a synthetic workload corpus on Ampere devices. This motivates classifying near-best measured candidates as well as predicting continuous regret. Their low-bit kernels and default CUTLASS templates are different from the FP16/BF16 cuBLASLt candidates and vendor baseline here. [Leveraging Large-Scale Data for Efficient Low-Bit CUTLASS GEMM Optimization via Neural Networks](https://www.sciopen.com/article/10.26599/BDMA.2025.9020065)
- Yu et al. train on synthetic shapes and use hardware features, including GPU core count and shared memory, to select CUTLASS tile parameters. Their multi-label thresholds at 99%, 97% and 95% of the best throughput motivate selecting multiple near-best candidates. Their real-workload evaluation motivates model-derived geometry. Public GPU totals do not expose the internal resource demand of a cuBLASLt candidate. [Tailoring CUTLASS GEMM using Supervised Learning](https://doi.org/10.1109/ICCD58817.2023.00077) · [Author institution abstract](https://yonsei.elsevierpure.com/en/publications/tailoring-cutlass-gemm-using-supervised-learning/)
- Yadav et al. compare CuTile across H100 NVL, B200 and RTX PRO 6000 Blackwell Server Edition, measuring FP16 and BF16 workloads in a broader operator and software comparison. Their workload- and device-dependent findings motivate preserving precision and regime breakdowns. Phase 7 measures no CuTile or other device comparisons. [Evaluating CUDA Tile for AI Workloads on Hopper and Blackwell GPUs](https://arxiv.org/abs/2604.23466v2)

ML-based kernel selection, hardware-aware features, learning to rank and cross-precision transfer are established methods. The contribution under study is an empirical assessment of their value at limited measurement budgets on this device and library stack.

| Local PDF | SHA-256 |
|---|---|
| `2609.35587v1.pdf` | `ba5c087ae1c9844a4cadfe9a08848c652b71165169b824adacadc66363bf176ae` |
| `2507.10789v2.pdf` | `4a275aefc53f04da6fb016b2dce3cc9671aa6eaea6cd7f4c7a449976b63507c5` |
| `Leveraging_Large-Scale_Data_for_Efficient_Low-Bit_CUTLASS_GEMM_Optimization_via_Neural_Networks.pdf` | `f6f8e6d0567711dd9ad9644a116c4c7d2ca033fe8e2abc8da59939c1fa161655` |
| `ICCD58817.2023.00077.pdf` | `f202afef992f0771a3423a3c78b7db5b65e71ad85c9a59e51179e4fa927c9887` |
| `2604.23466v2.pdf` | `cb1946c98cbd64c68ec687e780faf239e2268fc286c226aa313d4d22c5eaaf2c` |


[Public reproduction guide](../REPRODUCTION.md)
