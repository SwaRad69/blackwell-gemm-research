# Can the M=32 native kernel beat a tuned library?

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

**The Phase 4 advantage disappears with cuBLASLt tuning.** At M=32, N=K=4096, cuBLASLt finished before the 32-row native kernel in all 18 paired holdout rounds across two processes. Both winning library configurations needed zero workspace. A real MiniLM query projection showed a different benefit from the custom code: its eager Python wrapper completed sooner on this machine, while the tuned library performed the projection faster when launches were replayed from a CUDA Graph.

“FP32” in this study describes the accumulator. The activations, weights, bias where applicable, and returned outputs are FP16. Each timing pair below lists independent process medians in microseconds. Retuning and weight packing happen before timing, as they could for a repeatedly used frozen parameter. [Held-out times and full-output errors](../../laptop-research/raw/phase5-holdout.csv) · Reproduction instructions

## 1. Give the library a chance to disprove the M=32 result

**Hypothesis.** Phase 4 found a useful tile for this shape. A stronger claim would be that the library cannot match it. The library has several ways to tile the same multiplication, and its default choice need only work well on average. Timing other compatible configurations tests the stronger claim without changing our kernel. This is an established benchmarking technique. NVIDIA provides examples of heuristic-based timing and searches over algorithm attributes. [NVIDIA cuBLASLt samples](https://github.com/NVIDIA/CUDALibrarySamples/blob/main/cuBLASLt/README.md) · [NVIDIA on runtime heuristics](https://developer.nvidia.com/blog/introducing-grouped-gemm-apis-in-cublas-and-more-performance-updates/)

**Experiment.** At M=32, query up to 64 heuristic results per layout and workspace budget. Use the model's contiguous N×K weights or a cached contiguous K×N transpose. Both compute the same row-major output. Augment the returned schedules with supported splits of the dot product into 2, 4 and 8 parts, requiring FP32 workspace reduction for split-K. Deduplicate schedules within each layout, validate every measured candidate against all 131,072 CPU FP64 reference outputs and screen by time. Retest the four fastest eligible candidates per layout and budget, deduplicated across budgets. Lock the fastest median from four ranking rounds **before** the nine randomized comparison rounds. Inputs share a deterministic seed across processes, while independent order seeds change execution order. This tests timing reproducibility on the same data. [Search implementation](../../laptop-research/lt_search.py) · [Protocol](../../laptop-research/phase5.py) · [cuBLASLt API](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#using-the-cublaslt-api)

| Scratch budget | Eligible, validated configurations at M=32 | Best N×K ranking time | Best K×N ranking time |
|---:|---:|---:|---:|
| 0 MiB | 20 | 98.90 / 96.72 | 98.57 / 96.74 |
| 1 MiB | 40 | 98.90 / 96.72 | 98.57 / 96.74 |
| 8 MiB | 80 | 98.90 / 96.72 | 98.57 / 96.74 |
| 64 MiB | 80 | 98.90 / 96.72 | 98.57 / 96.74 |

Each row includes schedules that fit smaller budgets. All 80 distinct layout/configuration pairs passed in each process. All belonged to algorithm ID 21, spanning six tile enums and nine stage enums. Additional workspace admitted more schedules but never improved the best ranking median. Both locked winners used tile enum 11 and split 1. Run 1 chose packed K×N with stage enum 14. Run 2 chose the original N×K layout with stage enum 20. Near-ties during selection make a permanent preference for one layout unjustified. The search covers heuristic-returned families and explicit split variants. A faster library setting outside that search would strengthen the case against a custom GPU advantage.

**Held-out result.** Tuned cuBLASLt took **103.28 / 97.36 µs**, the native 32-row kernel **105.26 / 100.58 µs**, and default PyTorch linear **126.26 / 121.61 µs**. Relative to native latency the library saved **1.9% / 3.2%**. The individual batch times overlap across trials, including changes during each run, but the tuned library finished first within every native-versus-Lt pair. The direct Lt and native paths both reused their outputs. Eager PyTorch allocates its output, so the direct comparison carries more weight for a claim about the tile. Historical Phase 4 timings remain valid for those dispatches. The stronger portable claim fails on this GPU. First run · Replication

**Accuracy.** All four M=32 paths had maximum absolute error **0.098672** and relative L2 **0.000209106** against full CPU FP64 products of the stored inputs. Across the eight shapes, tuned relative L2 ranged from 0.000207171 to 0.000209106. The largest absolute error was 0.125902. Error statistics alone do not establish bitwise equality. The acceptance threshold of 0.0006 is a benchmark validation criterion.

**A decision you can make.** If your application requires weights in checkpoint order, compare the N×K finalist column. If weights can be packed, budget an additional 32 MiB per 4096×4096 FP16 weight, or replace the original storage. Neither the winning run with unchanged layout nor the workspace search suggests paying for a transpose solely for this kernel.

## 2. Predict the useful tile height

**Hypothesis.** At small M a 64-row block may perform work for rows nobody requested. At larger M a taller block can reuse a weight tile across more rows. We swept M while keeping both matrix widths fixed at 4096 and retaining the archived Phase 4 kernels. The native timings include copying an incoming activation into a zero-padded allocation on each call when required. Every method alternated two 32 MiB weight allocations of equal values to reduce persistent weight-cache benefits. The shape sweep validated 212 library candidates per process, including the 80 at M=32.

| M | Ideal FLOP/byte | Tuned Lt | Native tile 32×64 | Native tile 64×64 | Default PyTorch |
|---:|---:|---:|---:|---:|---:|
| 8   | 8.0   | 103.1 / 101.2 | 110.9 / 109.3 | 115.3 / 113.3 | 102.9 / 102.9 |
| 16  | 15.9  | 124.7 / 124.7 | 133.1 / 131.9 | 136.2 / 136.1 | 126.3 / 125.6 |
| 24  | 23.7  | 126.1 / 125.9 | 132.4 / 133.5 | 135.0 / 138.5 | 145.1 / 145.6 |
| 32  | 31.5  | 103.3 / 97.4  | 105.3 / 100.6 | 114.3 / 109.8 | 126.3 / 121.6 |
| 48  | 46.9  | 126.8 / 105.5 | 142.3 / 111.2 | 135.8 / 113.6 | 132.5 / 112.1 |
| 64  | 62.1  | 126.8 / 128.6 | 140.2 / 141.1 | 130.4 / 132.2 | 128.7 / 128.9 |
| 96  | 91.7  | 147.2 / 127.1 | 193.3 / 171.7 | 162.4 / 164.7 | 148.1 / 127.5 |
| 128 | 120.5 | 130.0 / 143.8 | 204.3 / 230.7 | 156.2 / 161.1 | 135.8 / 148.6 |

**What the pattern explains.** For block height H, there are ceiling(M/H) row groups that each request the weights, and H × ceiling(M/H) physical rows of arithmetic. At M=32 each tile launches 64 blocks across 26 SMs, but the taller block computes twice as many rows and needs an activation copy. At M=96 the 32-row tile computes exactly 96 rows and requests weights in three groups. The taller tile computes 128 rows but requests weights in only two groups. It wins in both runs. Counting padded rows alone gives the wrong prediction there. The ideal intensity MNK/(MK+KN+MN) counts each FP16 operand once and describes the common workload. Actual traffic depends on staging and cache hits. [NVIDIA GEMM performance guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)

Both kernels used 70 registers per thread and zero local bytes. The narrow tile used 14,336 shared bytes and 64 threads per block with up to six resident blocks per SM (25% thread occupancy). The larger tile used 19,456 bytes and 128 threads with up to five resident blocks (41.7%). These are resource ceilings. The greater theoretical occupancy would always choose the taller kernel, which loses for every M through 32. A retrospective size rule choosing the shorter tile through M=32 and the taller tile above it matches 15 of 16 run medians. M=48 changes winner across processes. The rule describes two kernels at one width on one GPU. No counters measured active residency or DRAM traffic.

**A decision you can make.** M=48 is the case to choose if you want to study prediction uncertainty. Compare the cost of occasionally selecting the slower tile there with the cost of maintaining an autotuner. For delivering latency today, the tuned library beat both custom medians at every swept M.

## 3. Test a real projection and separate GPU work from request latency

**Hypothesis.** Matching 32 rows alone might be insufficient to transfer the Phase 4 result. The query projection of the pretrained all-MiniLM-L6-v2 encoder has K=N=384, a learned bias and one resident 288 KiB weight. Our tile launches only six blocks for this projection on the 26-SM laptop. At this size, Python and driver submission can also cost more than the matrix product.

We reconstructed the first encoder layer's input from checkpoint word, position and token-type embeddings and LayerNorm for a concrete 32-token sentence, including its two boundary tokens. FP16 inference used the learned query weights and bias. All paths returned contiguous [1,32,384] FP16 with strides [12288,384,1]. The input had those same strides, with weight strides [384,1] and bias stride [1]. Native used its cached K×N transpose and added the bias to each FP32 accumulator before the final store. Lt supported both layouts and fused bias. Default PyTorch used its actual F.linear call on the three-dimensional input. Tokenization, embeddings and static preparation were outside the projection timer. Checkpoint revision, SHA-256, tokens, IDs and the activation digest are in each receipt. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [BERT embeddings and query implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/bert/modeling_bert.py) · [Checkpoint reader and bias kernel](../../laptop-research/minilm_projection.py)

We validated 106 configurations on all 12,288 outputs per process and selected the Lt winner using graph timing. Both used the original weight layout, zero workspace and split 1. The following measurements share the same mathematical layer contract. Eager calls allocate a fresh output. Captured calls reuse the addresses reserved during capture. A graph of 16 successive whole projections measures steady-state device work with little Python overhead per projection. One synchronized eager call includes allocation, host dispatch and waiting for completion. [Graph execution in PyTorch](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)

| MiniLM query path | Graph replay per projection | Fresh-output eager batch per projection | Synchronized eager request | Max absolute error | Relative L2 |
|---|---:|---:|---:|---:|---:|
| Tuned cuBLASLt | **2.60 / 2.77** | 30.09 / 42.19 | 56.1 / 81.0 | 0.001943 | 0.00020765 |
| Native 32×64 | 5.91 / 5.92 | **23.39 / 30.23** | **39.2 / 48.2** | 0.001943 | 0.00020765 |
| Default PyTorch linear | 4.11 / 4.20 | 52.96 / 103.27 | 72.8 / 148.4 | 0.003688 | 0.00029288 |

**What transferred.** The custom wrapper completed a fresh eager request sooner in these isolated runs. On device, the tuned projection took 53–56% less time per replayed projection than native. The ordinary framework graph also beat native. The two process medians vary much more for eager submission than repeated graph execution. No full encoder, attention block, application latency or model-quality metric was measured. Real layer run 1 · Real layer run 2

### Try to disprove the eager explanation

We froze the library choices from those runs and launched two more processes. Each used the default stream, 15 randomized rounds, and five synchronized single requests per condition per round. A graph containing exactly one layer call gave all three implementations the same Python replay API. Times below are medians of round medians. Host submission includes output allocation on the eager paths. [Control implementation](../../laptop-research/projection_control.py) · Control 1 · Control 2

| Path | Eager time to submit | Complete eager request | Complete single-graph request |
|---|---:|---:|---:|
| Tuned cuBLASLt | 43.8 / 44.7 | 61.6 / 59.2 | 31.3 / 27.6 |
| Native | 26.5 / 27.1 | **42.5 / 41.8** | 29.7 / 24.0 |
| PyTorch linear | 106.8 / 102.7 | 130.1 / 125.3 | 26.8 / 28.4 |

The eager difference between native and tuned Lt was 19.1 / 17.4 µs, of which 17.3 / 17.6 µs was already visible at return from submission. Host submission can overlap GPU work, so these are observations of call boundaries. They do not decompose kernel cycles. In single-graph requests, native's median was still slightly lower than Lt's, but Lt beat native within 7/15 and 9/15 paired rounds. The fastest complete graph request also changed from framework to native. Choosing a path on a few synchronized calls would give an unstable answer. The much longer replay train clearly favors Lt for sustained work.

The reference used the stored FP16 inputs and FP64 summation before adding bias. A second reference also rounded the dot product to FP16 **before** adding bias and rounded again at the output. The framework output differed from the twice-rounded reference at only 3 of 12,288 elements, versus 3,834 against the once-rounded reference. Native and Lt each differed at 32 elements from the once-rounded reference and 3,834 from the twice-rounded reference. This supports an extra rounding boundary on the tested framework path. Exact library kernel sequencing was not traced. The learned parameter shapes and returned dtype alone would have missed this numerical difference.

**A decision you can make.** Decide which quantity your application cares about: a single eager response or repeated inference through an already captured model. On the first metric, this custom binding saved time in the isolated layer. On the second, the GPU has a better library implementation available. A real encoder could fuse query, key and value or schedule other work between projections, changing both the cache state and the cost of submission.

## Operating conditions and research decision

All six completed processes sampled AC power, Windows Balanced and battery saver off. The two synthetic sweeps read a steady 75 W enforced limit and 43–54 °C. The four real-layer processes read a steady 115 W limit and 42–45 °C. These were automatically selected operating points. All timing comparisons above are within the same power group. Samples detected zero thermal slowdowns. Software power-cap flags were active in 21/124 and 9/124 synthetic snapshots. Clocks varied and snapshots include idle time between short measurements. There is no per-kernel energy estimate. The last user observation of Lenovo mode was Auto in Phase 3. The Phase 5 runs did not independently observe the OEM setting.

**Stop optimizing these two native schedules for these workloads.** Library dispatch and weight layout suffice to explain why the earlier comparison favored custom code. Dispatch overhead remains an application question with a measurable effect at small widths. If an actual MiniLM application becomes the target, the discriminating follow-up is to profile the fraction of warmed inference time spent submitting projections, then test ordinary framework capture on complete requests. If a fraction f of end-to-end time can be sped up by a factor s, total speedup is bounded by 1/(1−f+f/s) with other work fixed. Until f is measured, the isolated layer gives no estimate of sentence-level speedup. The matched MMA throughput observation from Phase 2 remains a separate result with an unknown mechanism.


[Public reproduction guide](../REPRODUCTION.md)
