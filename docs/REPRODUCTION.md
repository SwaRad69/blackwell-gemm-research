# Reproduce the archived experiments

Use the **release directory** as the working directory for these commands. Python 3.12.7 was used for verification. The quick start requires only Python. For feature reconstruction, plotting and the optional CPU model replay, use the archived dependency versions in a dedicated environment. PowerShell example:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r laptop-research/requirements-phase7-cpu.txt
.\.venv\Scripts\Activate.ps1
```

## Offline replay

```sh
python -B tools/verify.py
python -B tools/replay.py early
python -B tools/replay.py power
python -B tools/replay.py development
python -B tools/replay.py shortlist
python -B tools/replay.py prospective
python -B tools/figures.py --output replay-output/figures
```

Use a new figure output directory each time. All paths are resolved inside the release. The manifest covers source, measurements, trained boosters, documentation and figures. Its integrity depends on obtaining the manifest from a trusted release.

| Phase | What to inspect or reproduce |
|---|---|
| 1–3 | `early` computes per-run medians from pilot groups, saturated register-loop trials, materialized chunks and fused kernels. Divide the printed single-accumulation throughput by half-accumulation throughput within each run. Compare normal and cancellation errors in the same records. Historical collectors are `benchmark.py`, `mma_phase2.py`, `chunked_gemm.py` and `fused_gemm.py`. |
| 4–5 | `early` also prints the M=32 rows of the archived shape and projection tables. Phase 4 raw layout, tile and risk projections are in `data/early/`; `transformer_shapes.py`, `transformer_tile.py` and `transformer_risk.py` define the controls. The command below rebuilds the Phase 5 holdout CSV from four sanitized receipts with the original CPU summarizer. Separate single-request samples retain host submission and wall times. |
| 6 | `power` verifies each held-out configuration latency in the published ranking against all 54,000 individual call intervals, using the original block split. `llt_pilot.py` collected the data, and `llt_analysis.py` and `power_analysis.py` define the full operational audit and comparisons. Factory-mode observations and five-limit controlled visits are separate studies. |
| 7A–B | `development` rebuilds every development workload's public candidate representation, early and retimed latencies and features with the original functions, then enforces paired shape splits. Compare the broad training audits in `phase7a-results/budget.csv` and `phase7b-partial-results/budget.csv` under `laptop-research/`. The unavailable repeat and stronger-reference cohorts have no results. |
| 7C–F | Archived rows include choices, selected and reference latencies, split, model and budget. See below for the original fitting and evaluation functions on the public inputs. Kernel selections are deterministic under the pinned protocol. Host timing and its derived costs vary between runs. |
| 7G–H | `shortlist` reconstructs the nonrandom BF16 K=5 winners of the supplied nonempty prefixes on the validation shapes using the public graph rounds. It checks selected tag and retimed latency and prints the within-5% counts. The remaining prefix budgets, API unknowns, source membership, model scoring costs and synthetic cache traces are in the G/H results directories. The original scripts implement the full comparisons, including their private evidence checks. |
| 8A | `prospective` calls the archived scorer and shape-paired bootstrap from `phase8a_analysis.py` on 24 sanitized checkpoint views. All 240 policy rows, including cost fields, and all 16 interval rows must match the published tables. The output files also retain the two gate failures and numerical-validation summary. |
| 8B | `verify.py` checks the publicly distributed sources, protocol bytes and reserved design against the frozen lock. The private verifier additionally authenticates the supporting 8A and safety evidence. The failed admission produced zero protected workload checkpoints. [Admission outcome and frozen operator plan](PHASE8B.md) |

To reconstruct the Phase 5 table, use a fresh output filename. The resulting CSV agrees with the archived holdout table.

```sh
python -B laptop-research/phase5_summary.py phase5-replay.csv data/early/lt-01/receipt.json data/early/lt-02/receipt.json data/early/minilm-01/receipt.json data/early/minilm-02/receipt.json
```

## Optional pinned CPU replay of Phase 7C–F

These commands reuse the existing implementations, fixed seeds and budgets. The adapter replaces private receipt loading with the public development projection and requires an exact match to the original code and package lock, including the Python build on Windows. Run only the historical comparisons you want to reproduce, each with a new output directory.

```sh
python -B tools/replay_ml.py C --output replay-output/7c
python -B tools/replay_ml.py D --output replay-output/7d
python -B tools/replay_ml.py E --output replay-output/7e
python -B tools/replay_ml.py F --output replay-output/7f
```

Compare choices, held-out latencies and regret to the release CSVs. Ignore process-local scorer timings for deterministic comparisons. The published session column is a cohort alias. E uses the five nested seeds and maximum of 79 training shapes. F uses the source/target directions and budgets in the original lock. Exact per-receipt provenance is carried as a SHA-256 on each development line.

## Hardware replication and private evidence

Source is available for each original acquisition. Running historical collectors requires the experiment-specific operating contract, including the model cache for MiniLM and locally built native kernels for later tile comparisons. The historical original file layout also includes private device, authorization, restoration and interrupted-session records. Those records authenticate the private collection. Reconstructing host records or substituting new hashes would invalidate the frozen study. For example, the unmodified 8B collector must share the original device lock and journal across research processes.

This release reports the completed development work. Phase 8B remains incomplete because the environment differs and the failed-attempt latch closes admission. The frozen operator plan is archived for provenance. The public reproduction routes above run on CPU.
