# Hypotheses that failed or remained open

| Question | Discriminating evidence | Decision |
|---|---|---|
| Does the laptop share the desktop restriction register setting? | Laptop CUDA measurements observe arithmetic throughput. Different library schedules also contribute to delivered performance. | Register state and the scheduling contribution remain unknown. |
| Can periodic FP16 widening beat optimized FP32 at the required accuracy? | Materializing K=256 passed both pilot thresholds but cost about three times the FP32 runtime. Fusion recovered much of that time and overflowed on a constructed input. Even a free hindsight interval selector lost to cuBLAS on the four cases. | Close the general speed claim for these implementations. |
| Is adaptive precision cheap and reliable across adversarial inputs? | Global maxima missed cancellation, sampled magnitudes missed localized overflow, and predictor behavior changed with K ordering. | Retain the errors, including nonfinite results. |
| Does the small tile establish a layer-level GPU advantage? | Tuned Lt beat custom tiles at each of eight shapes. Eager submission gains on MiniLM changed under graph execution. | Report host, request and GPU costs separately. |
| Does power-specific tuning pay in this pilot? | Lower-ranked configurations could swap places, below the practical margin. The winning policy selected identical kernels across the five limits. | No measured top-choice benefit on these six workloads. |
| Do twenty proposals suffice everywhere? | Sparse broad audits found misses. The 80 °C stop precluded planned repeat measurements, stronger final references and the 100-to-all learning curve. | Keep the 54 complete new development pairs. Leave the expansion rule unevaluated. |
| Does a more complex selector reliably pay for itself? | Structural learning helped BF16 more than FP16. Feature ablation and transfer had mixed tails. Per-call Python scoring cost exceeded measured GPU savings. | Cached tuning remains workload- and reuse-dependent. |
| Did native order or XGBoost D pass the prospective 8A gates? | Native + peer at five reached 8/12 then 7/12 against a 10/12 target. D's kernel quality and projected cost failed its joint preference rule. | Advance the existing simple prior for the frozen test. Give 8A's prior result its development label. |

The interrupted 7A attempt, 7B thermal stop and initial 8A startup failure remain in the private archive alongside the successful sessions. The initial 8A LLT query failed before preset change or workload submission. Both later replacement sessions restored Performance, remembered GPU100 and 115 W current/requested. [Study chronology](JOURNEY.md)
