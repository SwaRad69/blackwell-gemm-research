# GitHub release plan

The `blackwell-gemm-research` release candidate packages the completed development experiments, executable CPU replays, original laptop source and sanitized evidence. Phase 8A is complete. Phase 8B stopped during environment admission and has zero protected results. The release destination is the existing private GitHub repository owned by the maintainer. [GitHub repository](https://github.com/SwaRad69/blackwell-gemm-research) [Final evaluation status](docs/PHASE8B.md)

## Proposed repository and documentation

| Location | What ships |
|---|---|
| `README.md`, `CITATION.cff` | Reader entry point with numerical result, figure, CPU quick start, coverage boundary and collective citation metadata |
| `docs/JOURNEY.md`, `METHODOLOGY.md`, `ENVIRONMENT.md` under `docs/` | Phase-by-phase hypothesis, decision and chronology, public API contracts, hardware, software and operating conditions |
| `docs/RESULTS.md`, `NEGATIVE_RESULTS.md`, `LIMITATIONS.md`, `REFERENCES.md` | Tables, interpretation, uncertainty, failed gates, prior work and external licenses |
| `docs/DATA.md`, `REPRODUCTION.md`, `PHASE8B.md`, `studies/` under `docs/` | Dataset/model guide, replay route per major experiment, 8B admission outcome and reading copies of historical reports and protocols |
| `laptop-research/` | Research Python modules, CUDA sources, CPU tests, pinned CPU requirements and locks, development result CSVs, decision receipts and the two project-trained boosters |
| `data/` | Selected early trial records, power pilot launch intervals, paired development workloads, 8A checkpoint views and metadata for the frozen final design |
| `figures/`, `tools/` | PNG and vector SVG figures, reproducible plotting, evidence verification and original-analysis adapters |
| `SHA256SUMS`, `.gitattributes`, `.gitignore` | Exact release file list and SHA-256, byte-preserving Git attributes, exclusions for private inputs and generated outputs |

The research directory in the desktop checkout is untracked. This staging tree contains regular source and data files. It needs no Git submodule, symlink, prior checkout or network connection for the standard-library replays. The historic desktop commit is provenance only.

## Audit and provenance

- All top-level laptop Python and CUDA sources were included from the local research directory. No Linux kernel modules, register/probe utilities, vendor headers, desktop logs, PDFs, library installers, wheels, compiled firmware or CUDA device binaries were selected. The only fitted binary models are the A/D project UBJ files, matched to the Phase 7G reproduction hashes.
- Data selection used receipt and shape allowlists. The 96 pilot and 108 expansion development inputs were hash-checked before field projection. The 12 legacy final shapes were excluded by manifest before reading case contents. Phase 8A exports derive from 24 hash-checked development checkpoints. Power-pilot call intervals derive from hash-indexed visit files. Time-series fields retain experimental units while host paths, physical pointers and per-device identifiers stay outside the projections.
- Historical reports are reading copies. Links to withheld laboratory files are rendered as labels. The exact frozen 8B plan/protocol bytes are supplied separately as text for hash verification. The private archive retains the unchanged protocols, attempts, logs, receipts, approval records and original operating contracts.
- The public verifier checks release checksums, frozen 8B source pins, original plan/protocol text, reserved manifest and lock identity. The private verification and all 11 CPU tests passed after the admission failure. The failed A receipt and latch remain private. B has no attempt, neither shared journal file exists, and preflight and protected scoring were never reached.
- Public replay rebuilt 204 development workloads, verified all Phase 6 held-out ranking rows from 54,000 calls, reproduced 74 Phase 5 holdout rows, checked archived nonrandom BF16 K=5 shortlist winners, and reproduced all 240 Phase 8A policy rows and 16 bootstrap rows. All three figures were rendered and visually reviewed. The optional C–F fitting entry point was import-checked; the release preparation did not refit models or repeat hardware experiments.

## Staging verification

The staging audit covered all 220 manifest entries, including all 57 original top-level Python files and both CUDA sources byte for byte. Local Markdown path references resolved. The audit scanned the staging tree and decompressed data for credentials and host identifiers. It also checked that Git stages exactly the manifest and its checksum index. No matching credential or local identity was found. The detailed failed receipt, operator authorization, stop latch and private audit are outside the release tree.

A clean standalone copy passed `python -B tools/verify.py --strict` and all five public replay modes. The Phase 5 CSV and six rendered PNG/SVG files reproduced byte for byte. The original frozen plan is distributed as a hash-verified historical artifact. No GPU experiment was needed for release verification.

## Licensing and withheld artifacts

The desktop checkout contains a GPL v2 license and conflicting descriptions of the vendored probe's license. The desktop code and probe are outside this release. The staged laptop sources call separately installed libraries. The audit records provenance and exclusions for CUDA, Toolkit, MiniLM, dependencies and research references. The maintainer approved MIT for the original code, documentation, measurements and fitted models and approved attribution to Swaroop Hebbar K. The initial commit supplies the MIT notice and remains in the repository history. [References and attribution](docs/REFERENCES.md)

| Kept outside the public tree | Consequence for reproduction |
|---|---|
| Named operator approvals, original journals, startup failure records, full host telemetry and device IDs | Original admission/restoration verification and live 8B collection belong in the original controlled workspace. Historical facts are documented. |
| Legacy final-test cases, raw 7A combined performance exports, new protected output | Development-only results can be reproduced publicly. No protected outcomes enter public replay. |
| Firmware, vendor DLLs, original opaque algorithm bytes, compiled device images, global package caches | Install external components separately. Rebuilding original device code or rerunning archived acquisition requires the matching compiler/runtime and hardware. |
| MiniLM assets, external papers and third-party packages | Use the pinned snapshot and upstream documentation. We distribute measured derivatives, source and citations. |
| Uncollected 7B repeats/stronger references, missing 8A heuristic lists and exact launch order | These are historical evidence limits. Their absence is disclosed; they are outside the remaining experimental scope. |

## Private repository release and public visibility

The release commit is prepared on top of the existing GitHub main history. The destination MIT LICENSE is carried forward byte for byte. The clean clone uses the byte-preserving Git attributes and the reviewed checksum inventory.

The release verifies with `python -B tools/verify.py --strict` and the five CPU modes in the [reproduction guide](docs/REPRODUCTION.md). The release process checks that remote main resolves to the same commit as the local clone and checks the tracked file set against the manifest. The release scope ends with the private repository. Changing visibility requires a separate maintainer action.
