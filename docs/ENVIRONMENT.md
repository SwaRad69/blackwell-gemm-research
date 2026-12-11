# Measured environment

| Component | Recorded configuration |
|---|---|
| Laptop | Lenovo Legion 5 15AHP10, 83M0; GeForce RTX 5060 Laptop GPU, GB206 designation, PCI device 10DE:2D19 |
| CUDA device | Compute capability 12.0, 26 enabled SMs, 32 MiB L2, 128-bit interface, 8151 MiB reported framebuffer |
| Host | Windows 11 build 26320, WDDM, NVIDIA driver 582.05 |
| Numeric stack | Python 3.12.7, torch 2.11.0+cu128, CUDA runtime/NVRTC 12.8, cuBLAS 12.8.4, cuBLASLt version integer 120804 |
| Early experiments | Stock modes including battery runs; Phases 4–5 include separate AC controls. Synthetic shape holdout at 75 W and MiniLM projection at 115 W. Inspect conditions per study. |
| Controlled power pilot | Verified reported ceilings of 55, 65, 85, 95 and 105 W. Configured TGP was 5 W lower. The cause of the offset remains unresolved. |
| Phase 7/8 hardware path | Original laptop on AC, saver off, Windows Balanced scheme. Start in Performance mode with remembered GPU100 and reported 115 W current/requested. Verify 105 W at the preset, then restore and verify the original state. |
| Modeling | CPU-only XGBoost 3.4.1, scikit-learn 1.9.1 and NumPy 2.5.3. The full environment and seeds are pinned in the ML lock and constraints file. |

The quick-start evidence check and Phase 8A replay use Python's standard library. Development feature reconstruction requires NumPy, figure generation uses Matplotlib, and the optional original model replay requires the pinned CPU environment. The historical hardware sources also depend on the matching NVIDIA driver, Windows libraries, PyTorch CUDA wheel and Lenovo Legion Toolkit CLI/presets. CUDA, LLT and pretrained model files must be acquired independently. [CPU requirements](../laptop-research/requirements-phase7-cpu.txt) · [Reproduction routes](REPRODUCTION.md)

The table describes the historical measurement environment. At the 8B admission review, the NVIDIA driver was 617.71 and driver-reported CUDA compatibility was 13.4, compared with 582.05 and 13.0 in the archive. The wheel still reported CUDA 12.8 and cuBLASLt 120804. PyTorch's exact device-memory property also differed. The 8B gate stopped before collection. [Admission status and evidence](PHASE8B.md)
