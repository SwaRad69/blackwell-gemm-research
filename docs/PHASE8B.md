# Phase 8B final evaluation status

**Incomplete.** Session A stopped during environment admission on 11 December 2026. The admission error was `Device, software or Windows contract differs`. Session A initialized CUDA for device discovery and stopped before creating a benchmark stream, changing power settings, running preflight or submitting GEMMs. No protected workload checkpoint was written. Session B did not start.

| Observation | Frozen or historical | Observed during read-only review |
|---|---:|---:|
| NVIDIA driver, checked by the guard | 582.05 | 617.71 |
| PyTorch device memory, checked by the guard | 8,546,484,224 bytes | 8,518,041,600 bytes |
| Driver-reported CUDA compatibility | 13.0 | 13.4 |
| PyTorch CUDA build | 12.8 | 12.8 |
| Original current / requested GPU limit | 115 W / 115 W | 115 W / unavailable |

The detailed environment fields were compared after the interruption because the failed receipt was written before the verifier persisted them. Read-only inspection also found the same GPU, SM count, L2 capacity, compute capability, Python, PyTorch, cuBLASLt version, Windows platform string, Balanced scheme and LLT preset definitions. Current LLT mode was Performance with GPU100 remembered, and enforced power was 115 W. The settings transaction never started, so the attempt required no restoration. The journal was absent and the failed receipt, authorization and stop latch remain in the private archive.

The frozen design still specifies two separately authorized sessions, all 40 reserved shapes, and at least 32/40 shapes within 5% of the strict finite-pool minimum in each session. No 8B score is available. The legacy final-test timings remain sealed. Phase 8A outcomes are from 12 selected development shapes. [Development results](RESULTS.md) · [Frozen protocol](studies/PHASE8B_PROTOCOL.md)

The public verification command is `python -B tools/verify.py`. The byte-exact operator plan is archived with the design. Its historical run commands refer to the original private checkout. The saved latch and consumed Session A label close admission. Any future recovery would require separate review, a matching environment and fresh authorization with the actual operator's name. The release decision concerns the completed development study. [Archived operator plan](../data/frozen/PHASE8B_PLAN.txt)
