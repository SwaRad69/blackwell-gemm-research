# Phase 7A dataset schema, version 1

*Historical study record. Decisions and next steps in this account are dated to the phase. Current project status is in the [release plan](../../GITHUB_RELEASE_PLAN.md).*

The experimental unit is a matrix shape. A workload is one shape in one storage precision. A candidate is a public cuBLASLt configuration applied to that workload. A timing block is one candidate at one randomized position within a round. Join the raw tables with `shape_id`, `dtype` and `tag`. Keep every row sharing a `shape_id` together in future evaluation.

## Files and keys

| File under raw/phase7a-pilot | Record and interpretation |
|---|---|
| `manifest.json` | Ordered array of 60 unique shapes. Each has integer `m,n,k`, a category, a stratum, its frozen split, a Boolean `broad` audit flag and estimated device bytes. The tuple of dimensions determines `shape_id`. |
| `design.json` | Manifest and benchmark source SHA-256 hashes, seed, budget, workspace limit, number of rounds, individual calls and graph sizes. Includes hashes of the earlier sources used to recover winners. |
| `contract.json` | GPU identity, device properties, driver, cuBLASLt, CUDA build, PyTorch, OS, Python, Windows scheme, CPU thread count, heuristic cache capacity, full LLT preset comparison and six archived winner descriptors. |
| `sessions/<time_ns>.json` | Process environment at startup, original OEM mode and remembered custom preset, original reported limits, switch verification history, start/end timestamps, and restoration target verified on normal exit. An interrupted session can also hold an error and pending-journal flag. |
| `cases/<shape_id>-<dtype>.json` | Atomic workload receipt containing the workload descriptor, input hash, device memory check, candidate proposals, capability catalog, validation, raw timings, cooling pauses and operating evidence. Links to its session and the design SHA-256. |
| `progress.json` | Status and one SHA-256 per completed workload receipt. During collection it also identifies the current workload. Completion requires all 120 receipts and restoration. |

The reductions under `phase7a-results` can be regenerated offline. [Collector](../../laptop-research/phase7a.py) · [Manifest generator](../../laptop-research/phase7a_manifest.py) · [Candidate generator](../../laptop-research/phase7a_candidates.py) · [Verifier and reducer](../../laptop-research/phase7a_analysis.py)

## Shape provenance

Real rows record the publisher's checkpoint, layer operation, hidden and feed-forward widths, batch, token count and config URL. Each of the two input settings exercises the attention output projection, feed-forward expansion and feed-forward contraction. In these three operations the `(N,K)` pairs are respectively `(H,H)`, `(F,H)` and `(H,F)`. Language-model batch and token counts are pilot input choices. ViT uses 196 image patches plus the class token per image. All operands are reproducible random tensors in the model-derived shapes. Bias, activations and other model operators are outside the timed GEMM.

| Checkpoint | H | F | Input settings, batch × tokens | Configuration |
|---|---:|---:|---|---|
| all-MiniLM-L6-v2 | 384 | 1,536 | 1 × 16, 1 × 128 | [Sentence Transformers](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/config.json) |
| BERT base uncased | 768 | 3,072 | 1 × 32, 1 × 128 | [Google BERT](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/config.json) |
| OPT-1.3B | 2,048 | 8,192 | 1 × 1, 1 × 32 | [Meta](https://huggingface.co/facebook/opt-1.3b/blob/e8c4fe5a29639d6d8d2859072b537164398f0c21/config.json) |
| ViT-B/16 at 224 px | 768 | 3,072 | 1 × 197, 2 × 197 | [Google checkpoint](https://huggingface.co/google/vit-base-patch16-224/blob/db75733ce9ead4ed3dce26ab87a6ed2f6f565985/config.json) · [Google architecture](https://github.com/google-research/vision_transformer/blob/main/vit_jax/configs/models.py) |

Systematic rows identify the varied axis, boundary center and signed offset. Each axis has two centers and offsets of −1, 0 and +1. Random rows have six draws per decode, intermediate and large-M stratum. The generator defines the dimension grids and excludes duplicates. These regime names describe shape sampling. Arithmetic intensity and measured latency are separate fields.

## Workload and kernel descriptors

- **GEMM contract.** The logical row-major operation is `Y[M,N] = X[M,K] @ W[N,K].T`. Two identical weight buffers alternate. cuBLASLt sees column-major A of size K × N with op T, B of size K × M with op N, and C and D of size N × M sharing an address. The scales are FP32, alpha is one, beta is zero, batch count is one, and the epilogue is the default. Both storage precisions request `CUBLAS_COMPUTE_32F`. Strides and leading dimensions count elements. Pointer alignment gives the largest power of two dividing each actual base address, in bytes.
- **Memory.** The shape estimate budgets two W buffers, X, output, FP64 reference and temporary storage, plus 192 MiB of overhead. The runner checks current CUDA free bytes before each workload with an additional 512 MiB margin. `free_bytes_before` is a device query, while `estimated_device_bytes` is a conservative formula. The workspace allowance is 8 MiB even though the shared Phase 6 handle allocates a larger scratch buffer.
- **Identity.** The textual tag joins nine public integer attributes in this order — algorithm ID, tile ID, split-K count, reduction scheme, CTA swizzle, custom option, stages ID, inner shape ID and cluster shape ID. `config.split` in JSON becomes `split_k` in the candidate CSV; the CSV's `split` is the dataset assignment. Tile and stage values are enum IDs. The measured records also contain the exact target-side opaque blob. Cross-precision matching uses the nine attributes. Byte blobs are stack-specific.
- **Construction.** The cache-disabled heuristic is queried at top-1 under the workspace budget, then at top-32 with 8 MiB and zero workspace. `native:i` indexes the deduplicated union in proposal order. The first eight unique opposite-precision proposals are tried with `peer:i`. All six archived 105 W winners are tried, with `phase6:<case>` identifying their records. Multiple source labels can refer to one configuration. The catalog records algorithm IDs and their publicly reported tile, stage and split-K capabilities.
- **Compatibility.** Each proposed tuple goes through target-dtype `AlgoInit`, typed `ConfigSetAttribute`, public attribute readback and `AlgoCheck`. Results retain the failing stage and return code or state where available. `workspace` is the API requirement in bytes. `api_waves` is the library's returned estimate. `checked` means API-valid but unmeasured, `workspace` means over budget, and `rejected` records a launch or full-output validation failure. Missing latency has no numeric value. Input SHA-256 covers the quantized X and W bytes. Each measured configuration passed a full-output CPU FP64 reference on these operands, with maximum absolute error and relative L2 recorded.
- **Default and strict reduction.** The exact native recommendation is retained with its own reconstruction status and byte comparison. Where the requested FP32 computation splits K, reduction scheme 2 preserves compute-type intermediates. The primary eligible set uses `split_k <= 1 or reduction == 2`. A default with output-precision intermediate reduction can still be timed as a comparator and is marked separately.
- **Budget.** Enumeration cycles across algorithm IDs and samples supported tile/stage combinations and split counts with a recorded seed. It stops after 3,072 enumeration entries or 160 API-valid proposals. Selection prioritizes the default, compatible prior winners and peer proposals, then greedily maximizes the smallest Hamming distance to selected public descriptors. Numerical failures are logged and backfilled in the same order. The first 20 successful candidates form `limited`; up to 40 more form `broad_extra` on the six designated audit shapes. The number of proposals is distinct from the number timed.

The typed configuration attributes, tile enums, reduction schemes, heuristic result, capability queries and reconstruction calls follow the cuBLASLt API. [NVIDIA cuBLAS 12.8 reference](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#using-the-cublaslt-api) · [NVIDIA enum values](https://github.com/NVIDIA/nvmath-python/blob/main/nvmath/bindings/cycublasLt.pxd)

## Measurements, labels and cost

Each `samples[]` entry records the zero-based round and randomized position, candidate tag, and two event series in microseconds. `eager_us` holds eight individual GEMM intervals after eight warmups. `graph_us` holds three individual CUDA Graph replay intervals after one warmup replay. A graph contains 16 alternating-weight GEMMs. Divide a replay interval by 16 to obtain the amortized graph time per GEMM. The 16 operations in one replay share a single timing observation. The eager and graph distributions answer different latency questions.

For each candidate, `candidates.csv` reports the median of the five round medians in each mode. The primary score `graph_us` in the **CSV** is already per GEMM. `select_us` uses the first three graph round medians and `retime_us` the last two. `round_mad_pct` is 100 times the median absolute deviation of the five round medians divided by their median. Raw rounds also support different variability or tie definitions. Telemetry before and after each block includes Unix epoch nanoseconds, AC/battery saver/charge, temperature (°C), SM and memory clocks (MHz), sampled draw and enforced limit (mW), and clock event-reason bits. Under-load and end-of-workload full current/requested readings use watts.

`costs_s` records monotonic seconds for problem setup, pool construction, numerical validation, graph setup, timing including graph setup, passive cooling, and the full workload. Cooling and graph setup overlap the other accounting categories. `sampled_block_s` sums elapsed wall time between before/after telemetry for a candidate, excluding the preceding cooling wait. Session wall time also includes LLT transition, power verification, checkpoint I/O and restoration. The full power probe replays graphs until the power query finishes, so its variable launch count is outside the timing sample count.

| Result | Row unit and intended use |
|---|---|
| `manifest.csv` | Human-readable export of the frozen manifest with shape, split, category, provenance and broad-search assignment. |
| `candidates.csv` | One measured configuration per workload with numerical checks, latency, variability, origin, structural descriptors and analytical features. Link to the raw receipt for measured pointer alignments, strides and individual samples. |
| `coverage.csv` | One row per shape and precision with proposal, valid and measured counts, default and strict eligibility, peer and historical coverage, and timing costs. Source counts overlap. |
| `budget.csv` | One row per broad training workload. The observed gap compares limited and broader strict candidate minima across all five rounds. The second gap chooses a candidate per budget on rounds 1–3 and compares those same picks on rounds 4–5. Positive values favor broader search. |
| `transfer.csv` | One directed precision transfer per training shape and target dtype. Select the strict limited-set winner on source rounds 1–3. If that tuple was also measured in the target limited set, compare it with the target's own selection on target rounds 4–5. Blank gaps identify missing matches. |
| `summary.json` | Verification totals, measurement costs, variability, under-load and timing telemetry ranges, and budget summaries. The two PNGs use training shapes. |

For future classification, select the fastest eligible tag within a workload. Multi-label analyses can select every tag within a declared latency tolerance and report sensitivity to variability. Regression can target individual observations or candidate aggregates. Ranking groups are `(shape_id,dtype)`. A class absent from a workload's measured pool has an unknown rank. Fit preprocessing on training shapes only. Outcome, rank, error, timing cost and post-launch telemetry columns contain information unavailable when selecting an unmeasured kernel.

## Analytical features

Let X, W and Y occupy `2MK`, `2NK` and `2MN` bytes. The hardware fields used below are the queried L2 size and enabled SM count. The candidate's public tile enum identifies API rows × columns. Because D is N × M, API columns give the logical tile height `tm` and API rows give the logical tile width `tn`. Define `gm = ceil(M/tm)` and `gn = ceil(N/tn)`.

| Feature | Definition |
|---|---|
| `flops`, `ideal_bytes`, `intensity_flop_byte` | `2MNK`, `X+W+Y`, and their ratio. Assumes one read per input and one write per output. |
| `x_l2`, `w_l2`, `operands_l2`, `rotated_operands_l2` | X, W, X+W, or X+2W divided by device L2 bytes. |
| `output_tiles`, `tile_utilization` | `gm*gn` and `MN / (gm*tm*gn*tn)`. Edges account for partially filled logical output tiles. |
| `wave_efficiency_1cta` | Let `P = gm*gn*max(1,split_k)` and `S = SM count`. Use `P / (ceil(P/S)*S)`, assuming one concurrent output-tile partition per SM. |
| `x_tile_reuse`, `w_tile_reuse` | `N/gn` logical output columns per active X element, and `M/gm` logical output rows per active W element within a tile, averaged over edges. |

Unknown or unspecified tile geometry gives empty geometry fields. The arithmetic estimates describe ideal logical work, global footprint, boundary waste and reuse opportunity. Actual DRAM or L2 traffic, cache hits, registers, shared memory, achieved occupancy and internal CTA scheduling were unobserved in this experiment.


[Public reproduction guide](../REPRODUCTION.md)
