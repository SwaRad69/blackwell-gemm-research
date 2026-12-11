# Dense GEMM pilot on the RTX 5060 Laptop GPU

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

At 4096³, changing the compute precision while holding both FP16 inputs and the FP16 output fixed reduced median throughput to 0.565× and 0.562× in two fresh processes. The faster path also produced larger numerical errors. This establishes a repeatable library-level difference for this workload.

| Input / requested compute / output | Run 1 median [min, max], TFLOP/s | Run 2 median [min, max], TFLOP/s | Sample relative L2 error, run 1 |
|---|---:|---:|---:|
| FP16 / FP16 / FP16 | 47.53 [46.26, 48.11] | 48.02 [43.38, 48.30] | 0.00238 |
| FP16 / FP32 / FP16 | 26.85 [26.71, 27.34] | 26.97 [25.55, 27.25] | 0.00022 |
| BF16 / FP32 / BF16 | 31.54 [31.33, 31.67] | 31.40 [31.20, 31.55] | 0.00163 |

Each cell summarizes six batches. The relative L2 error divides the norm of the sampled output error by the norm of the separately computed CPU FP64 reference using the quantized inputs. Output rounding contributes to each error. The 1,024 checked entries passed a finite, 5% relative L2 smoke threshold in every batch. Repeated checks use the same positions and seed. This tolerance establishes basic execution correctness for the pilot. It does not qualify a precision mode for a specific ML task. Run 1 · Run 2

### Comparison and attribution

The desktop receipt gives 48.33 / 76.34 = 0.633 for FP16 inputs at 4096³ and 48.76 / 76.34 = 0.639 for BF16 relative to the FP16 reference. Its published peak ratios of 0.5602 and 0.5652 use the best result for each mode across five shapes. The laptop's same-shape BF16 ratios are 0.6635 and 0.6538. Both cards exhibit a precision-dependent gap. Comparing a ratio within each device cancels its SM count, but still includes kernel efficiency and any clock change across modes. The desktop has 36 SMs, 180 W and a different driver/library combination. The receipts lack in-kernel clock measurements for a per-cycle comparison. Desktop receipt

A separate same-shape cuBLAS trace confirms FP16, FP32 and FP32 compute requests in the three cases. cuBLASLt selected tiles of 256×128, 64×64 and 256×64 respectively, with different pipeline stage settings. A tile is the output region a thread block computes. Its dimensions can change reuse, parallelism and throughput. This is a concrete reason the GEMM test cannot isolate an instruction rate. These traces used separate allocations and constant operands outside the timed runs. CUPTI returned INVALID_DEVICE during a separate attempt to identify GPU kernels. The trace contained no CUDA kernel names. Machine instructions remain unverified. cuBLASLt trace · GemmEx excerpt · Profiler receipt

Across the two runs, before/after-batch temperature readings were 44–52 °C. Reported enforced limits were 50–55 W, power readings were 6.53–30.45 W, and SM clock snapshots spanned 180–1882 MHz. Power-cap flags occurred. Thermal slowdown flags stayed inactive at the sample times. The queries bracketed short bursts and sometimes returned cached values. These readings cannot establish sustained clocks, energy per GEMM or performance per watt. AC and Lenovo thermal profile were not recorded. The largest within-mode excursion occurred in the second run's FP16 fast path.

**Open question.** A repeatable GEMM difference is compatible with a half-rate hardware path, different library schedules, or both. Laptop register values, physical fuse encoding, firmware enforcement, driver causality and removable performance headroom remain undetermined.

## Phase 2 — matched dense MMA instructions

At 16 resident warps per SM and four independent accumulator chains per warp, the measured loop sustained **1,016.1 FLOP/SM/cycle with FP16 accumulation and 511.1 with FP32**. The ratio was **0.5030 in both fresh processes**. Both paths used the same dense FP16-input 16×8×16 instruction shape and executed 1,024 warp-wide MMA operations per warp. Every block ran on a distinct SM and every output element matched its exact reference across 192 timed batches.

The table gives the median over four trials in the first process. Each trial uses the median across 26 blocks in the last timed launch. The last column gives the independently replicated ratio, with the order of the precision pair reversed on corresponding trials.

| Warps/SM | Independent chains/warp | FP16 FLOP/SM/cycle | FP32 FLOP/SM/cycle | FP32/FP16 run 1 | Run 2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 138.1 | 117.8 | .8531 | .8544 |
| 1 | 2 | 240.0 | 126.3 | .5262 | .5281 |
| 1 | 4 | 239.9 | 126.9 | .5288 | .5282 |
| 1 | 8 | 239.7 | 126.7 | .5286 | .5280 |
| 8 | 1 | 1002.9 | 508.9 | .5074 | .5075 |
| 8 | 2 | 1009.2 | 510.5 | .5058 | .5059 |
| 8 | 4 | 1008.4 | 510.3 | .5061 | .5062 |
| 8 | 8 | 1008.3 | 509.8 | .5056 | .5056 |
| 16 | 1 | 1013.0 | 510.9 | .5043 | .5044 |
| 16 | 2 | 1016.3 | 511.1 | .5028 | .5029 |
| 16 | 4 | 1016.1 | 511.1 | .5030 | .5030 |
| 16 | 8 | 1015.6 | 510.0 | .5022 | .5023 |

With a single dependent chain, a warp must wait to reuse its accumulator. Adding a second chain gave the isolated FP16 warp substantially more work it could issue while waiting. Scheduling more warps then brought both modes to distinct plateaus. Resource queries gave 22/22/30/36 registers per thread for FP16 at 1/2/4/8 chains, versus 26/26/36/50 for FP32. Every variant reported zero local memory and one resident block per SM at the selected block size. The half-rate ratio persisted across those register counts at matched residency. A difference in cuBLAS tiling, a shortage of independent chains, or a register-induced loss of resident blocks cannot by itself explain this observation. Native scheduling and the underlying execution pipeline remain possible contributors. The experiment cannot identify a physical fuse, a firmware policy or a driver mechanism.

### Timing and code evidence

At 16 warps and four chains, the eight trial medians ranged from **1015.95–1016.15** and **511.04–511.08** FLOP/SM/cycle. Each block divides its useful dense work by its own elapsed SM clock ticks. The ratio of those ticks to elapsed device-global nanoseconds gave median effective frequencies of **2.813 and 2.826 GHz** across trials. Across the entire grid, useful work divided by the earliest block start to latest finish gave median **74.03 and 37.50 TFLOP/s**. In contrast, CUDA events around twelve whole launches included output stores, instrumentation and dispatch gaps, giving medians of **49.37 and 31.46 TFLOP/s**, with ranges **18.68–54.10 and 31.12–31.60**. Use the inner-loop measurements for the instruction question. Use whole-operation measurements for an application. These medians need not come from the same launch.

The counter-derived frequency applies only to the instrumented loop interval. Before/after snapshots sampled 180–1680 MHz, 4.14–8.55 W, 42–43 °C and a 55 W enforced limit during the MMA runs. Short bursts and sensor sampling make those readings unsuitable as per-kernel frequency or energy denominators. The chunked GEMMs sampled 42–49 °C and the same enforced limit. Thermal slowdown flags were inactive at the sample times. Windows reported battery operation and the Balanced power plan during the session.

Both runs loaded byte-identical native binaries. The PTX contains 32 explicit MMA instructions per loop body in each of eight entry points. For each precision at four chains, the native text contains 32 instances of the same low-12-bit instruction signature (0x23c), interleaved with 31 instances of 0x918. A compile-only control reducing the loop body to 16 MMA calls reduced the 0x23c count to exactly 16 in all eight functions. Together with exact per-chain results and the native register/local-memory reports, this supports retention of the intended work. One-chain FP32 has additional encoded instructions. Native register assignments and scheduling can differ. No installed NVIDIA disassembler was found to decode mnemonics or independently identify stall-control fields. Generated PTX · Native count check · Run 1 · Run 2

## Phase 2 — chunked FP16 accumulation in a full GEMM

We tested the performance consequence of computing FP16 partial outputs along K, adding them into an FP32 output-sized buffer and casting the final result to FP16. Both ordinary GEMMs use the same input and final output dtype. All partial GEMMs, accumulator initialization, reduction kernels and final conversion are charged to the chunked method. Each throughput entry below is a median of four batches per process, with three full operations per batch. Relative L2 error is against sampled CPU FP64 dot products on the actual FP16 inputs.

| Method | Normal TFLOP/s, runs 1 / 2 | Normal relative error | Cancellation TFLOP/s, runs 1 / 2 | Cancellation relative error |
|---|---:|---:|---:|---:|
| Full K, FP32 accumulation | 28.98 / 29.17 | 0.0215% | 29.13 / 28.93 | 0.0267% |
| Full K, FP16 accumulation | 49.97 / 49.96 | 0.2376% | 50.40 / 50.16 | 8.4399% |
| FP16 chunks of K=256 | 9.76 / 9.82 | 0.0659% | 9.74 / 9.84 | 0.3800% |
| FP16 chunks of K=1024 | 23.75 / 23.74 | 0.1212% | 23.64 / 23.73 | 0.7948% |

The cancellation case pairs nearly opposite half-products and leaves a rank-one residual. All full outputs were finite. The pilot thresholds were 0.1% relative L2 for normal data and 1% for cancellation. Only FP32 and K=256 passed both. K=256 improved error about 22× over full FP16 in the cancellation case, but took about 14.1 ms versus 4.7 ms for FP32. K=1024 was closer in speed and missed the normal-data threshold. The additional launches, global partial traffic and smaller GEMMs are plausible costs. Their individual contributions were not measured. This is a negative speed result for the tested implementation. A fused kernel could retain partials in registers and needs a separate test against these full-operation baselines. Two-stage accumulation has prior published implementations. Run 1 · Run 2 · [Sam Patterson’s two-stage accumulation experiment](https://www.spatters.ca/two-stage-fp16-mma)

## Phase 3 — one fused GEMM, two accumulation stages

**At K=256, fusion reduced normal-input time from 13.82 to 5.34 ms in run 1 and from 13.97 to 5.31 ms in run 2.** The sampled relative error was identical to the unfused implementation. The matched native FP32 control took 5.79 and 5.78 ms. Optimized cuBLAS FP32 took 4.75 and 4.72 ms and produced smaller errors. All methods had the same contiguous FP16 inputs and FP16 output, 4096³ shape, device-resident buffers and event timing. Sampled normal-input times across all six batches were 5.31–5.34 ms for fused K=256 and 4.72–4.76 ms for cuBLAS FP32.

| Method | Registers/thread | Normal median ms, runs 1 / 2 | Normal error % | Cancellation error % | Overflow case | Wide-range error % |
|---|---:|---:|---:|---:|---|---:|
| Matched native FP32 | 70 | 5.792 / 5.777 | .02151 | .02674 | exact sample | .02151 |
| Fused K=16 | 82 | 5.473 / 5.465 | .02956 | .09782 | exact sample | .02957 |
| Fused K=32 | 78 | 5.369 / 5.365 | .03502 | .12871 | exact sample | .03506 |
| Fused K=64 | 76 | 5.386 / 5.361 | .03871 | .20418 | exact sample | .03871 |
| Fused K=128 | 76 | 5.362 / 5.346 | .04901 | .27792 | all nonfinite | .04901 |
| Fused K=256 | 76 | 5.340 / 5.314 | .06593 | .38005 | all nonfinite | .06610 |
| Fused K=512 | 76 | 5.327 / 5.367 | .08731 | .55194 | all nonfinite | .08731 |
| Fused K=1024 | 76 | 5.314 / 5.303 | .12117 | .79485 | all nonfinite | .12111 |
| cuBLAS FP32 compute | — | 4.751 / 4.724 | .02151 | .02674 | exact sample | .02151 |
| cuBLAS FP16 compute | — | 2.762 / 2.765 | .23757 | 8.43988 | all nonfinite | .23763 |
| Global partials K=256 | — | 13.818 / 13.973 | .06593 | .38005 | all nonfinite | .06610 |
| Global partials K=1024 | — | 5.818 / 5.791 | .12117 | .79485 | all nonfinite | .12111 |

Errors are relative L2 percentages over 1,024 full-length CPU FP64 dot products on the quantized inputs. Each run used three batches per method and distribution. Both runs used the same input seed and differing order seeds. On the analytic overflow case, successful variants produced fully finite matrices and exactly 512 at the sampled positions. Failing variants produced 16,777,216 nonfinite outputs each. On the other three distributions all methods produced finite matrices. The raw receipts include the individual timings, TFLOP/s, p99 absolute errors and telemetry for every distribution. Run 1 · Run 2

**Resources and conditions.** Four warps compute one 64×64 output tile. Both stages for moving inputs use 19,456 shared bytes per block in total. All eight custom kernels reported zero local bytes and five possible resident blocks per SM (20 warps, 41.7% theoretical occupancy). Achieved occupancy and pipeline stall counters were unmeasured. PTX for each entry has 16 static dense MMA instructions per 32-wide input slab, global stores in the output epilogue and no local loads/stores. Both runs compiled identical native binaries. The user reported Lenovo **Auto** in Vantage after the automated WMI query was denied. Windows reported Balanced, battery operation and battery saver throughout the samples, with charge falling from 10% to 9% across runs. All before/after limits were 55 W, temperatures were 43–51 °C and thermal slowdown flags were inactive at the sample times. Power snapshots ranged from 6.47–17.77 W. Results apply to this operating state. [Kernel](../../laptop-research/fused.cu) · Generated PTX

### What the experiments teach

**1. Where the partial sums live.** Phase 2 wrote a whole temporary matrix each time it finished a K chunk. Here each thread keeps its partial and running total beside the arithmetic, writes its answer once, and shares input tiles with its neighbors. This removed enough overhead to give about 2.6× speedup over global K=256 and about 1.09× over the matched FP32 kernel. cuBLAS still won at the tighter accuracy budget. Fusion also changes launch count and GEMM tiling, so the speedup cannot be assigned entirely to memory traffic. **Your next decision:** choose a matrix shape from a real ML layer and see whether the time spent loading inputs leaves enough room for this arithmetic optimization.

**2. When to widen.** A shorter interval moves the partial into FP32 sooner. This can preserve increments that FP16 would round away and prevent a large temporary sum from overflowing. In the overflow test every early product is +512. Sixty-four terms sum to 32,768 and 128 terms to 65,536, above FP16's largest finite value of 65,504. Later negative products bring the mathematical answer back to 512. Widening after overflow is too late. Cancellation also amplified rounding error even when every value was finite. K=64 passed all four pilot checks. No single error budget here establishes suitability for a model. **Your next decision:** supply an application-specific tolerance or a downstream metric, such as the change in a layer's logits, before selecting an interval.

**3. Whether to select precision at runtime.** For a chunk of length L, the sum of absolute products is bounded by L × max|A| × max|B|. A smaller bound can screen for range risk. Relative rounding error also depends on the ratio of the sum of absolute products to the magnitude of their signed sum. Two arrays with similar magnitudes can therefore have very different cancellation errors. Global maxima ignore which K positions coincide. The wide-range test intentionally puts large values of A opposite small values of B, preserving nearly the normal dot products despite the wider input range. Ootomo et al. previously used exponent statistics to select tensor-core computation modes in quantum simulation. [Automatic precision selection study](https://arxiv.org/abs/2303.08989)

We replayed a rule that takes the largest tested length up to 256 satisfying the range bound with a 10% margin and uses cuBLAS FP32 when no length passes. It chose K=256 on normal and cancellation inputs, K=64 on the overflow case and FP32 on the wide-range case. This last choice illustrates the bound's conservatism. The margin is a heuristic, with no guarantee on relative error. As a generous upper bound on selection benefits, a hindsight chooser with free knowledge of every error and timing still selected fused intervals slower than cuBLAS FP32 on **all four cases in both runs**. Against fixed K=64, its largest apparent saving was 0.175 ms. A separate host-decided scan of both resident normal-input matrices cost a median **0.406 ms** over seven warm measurements (0.394–0.537 ms). These costs were measured separately. No adaptive application speedup was observed or claimed. Per-tile metadata already available from an upstream operation could change the economics. **Your next decision:** identify a workload that already tracks activation or weight ranges, then test the rule on unseen inputs and charge every incremental operation. Policy replay and scan

## Phase 4 — transformer-like synthetic projections

On 32×4096×4096, the specialized native FP32 kernel took 104.4 µs in both comparable AC runs. The matched K=64 two-stage kernel took 103.5 and 103.7 µs. Both beat the best tested FP32 library layout, which took 117.0 and 115.3 µs. The tile effect justifies follow-up with native FP32. Across 36 adversarial and control input pairs none of the selective policies achieved zero false negatives. See the [Phase 4 report](PHASE4.md) for all five shapes, roofline attribution, tiling, precision predictors and the continue/change-direction decision. [Full shape and accuracy table](../../laptop-research/raw/phase4-shape-summary.csv)

## Phase 5 — tuned library and pretrained transformer layer

At M=32, N=K=4096, the best validated Lt configurations selected before holdout took **103.28 / 97.36 µs**, versus **105.26 / 100.58 µs** for native. Lt won all 18 paired rounds and beat both native median times at each of eight M values in both independent runs. The M=32 paths had full-output maximum absolute error 0.098672 and relative L2 0.000209106.

On the pretrained MiniLM query, sustained graph time was **2.60 / 2.77 µs** for tuned Lt and **5.91 / 5.92 µs** for native. Both produced maximum absolute error 0.001943 and relative L2 0.00020765. The native wrapper won the default-stream eager request comparison, **42.5 / 41.8 µs** versus **61.6 / 59.2 µs** for tuned Lt. Host submission accounted for most of the difference. A common single-graph submission path changed the ranking across rounds. No full-model speedup was measured. [Phase 5 report](PHASE5.md) · [Per-method medians, ranges and errors](../../laptop-research/raw/phase5-holdout.csv)


[Public reproduction guide](../REPRODUCTION.md)
