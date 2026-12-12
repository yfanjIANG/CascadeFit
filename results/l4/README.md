# Can the small model retain graph execution alongside a larger model?

On a single NVIDIA L4, the standard vLLM 0.34.0 graph configuration failed to start Qwen2.5-1.5B-Instruct at a GPU memory utilization setting of 0.18. Capping sequences at 16 alone still failed. With that cap and capture sizes [1, 2, 4, 8, 16], the engine started twice and retained **98.2%** of the 0.90 default arm's fixed-length throughput. The configured memory fractions are engine budgets, not measured reductions in live memory usage.

![Single-model throughput and paired two-model request latency](comparison.png)

Left panel shows two-run means. Failed starts are listed below. Right panel uses one paired run of 16 requests. Points below the diagonal finished faster with restricted graphs. Three requests used both models. An unchanged grading outcome does not imply identical token sequences.

## Fixed-length measurement

- One Spot g2-standard-8, NVIDIA L4, driver 580.178.04, Torch 2.14.0+cu130, BF16, vLLM 0.34.0. The 1.5B revision was 775b11afaf83e0dc75bd5abaf90133e47b3ec082.
- Eight warmups, 64 timed MATH-500 prompts, seed 42, four waves of 16. Max context 4,096, prefix cache disabled, greedy, ignore EOS, exactly 256 generated tokens each. Compare SHA-256 of ordered input and output token IDs for every request. No accuracy inference from forced-length outputs.
- Each cell ran in a fresh process. The four main arms ran in forward and reverse order. The two additional startup controls ran separately in opposite orders after the first successful restricted run. Two repetitions do not establish hardware-wide reliability.

| Utilization and execution | Max sequences | Round 1 tok/s | Round 2 tok/s | KV token capacity | Changed outputs vs default90 per round |
|---|---:|---:|---:|---:|---:|
| 90% default | 16 | 1,113.1 | 1,108.4 | 598,016 | 0/64 |
| 90% eager | 16 | 635.7 | 638.0 | 606,208 | 36/64 |
| 18% eager | 16 | 646.3 | 631.0 | 12,288 | 36/64 |
| 18% restricted graphs | 16 | 1,091.4 | 1,090.6 | 6,144 | 0/64 |
| 18% default | 16 | failed | failed | estimated maximum context 4,032 | N/A |
| 18% default | automatic | failed | failed | no cache blocks | N/A |

[Raw timing and aggregate hashes](probe.csv) · [Worker diagnostics](startup.txt)

Restricted graphs recovered 1.71× throughput relative to 18% eager. Those execution modes differed in token outputs. Only the comparison with the 90% default arm preserved all observed outputs. The probe deliberately signals a failed global parity check if any arm differs or cannot start. Compare individual arms before interpreting that exit code. Eager mode also disables compilation and associated optimizations. The contrast cannot isolate graph replay alone. The lower KV capacity may constrain longer or concurrent traffic.

## Two resident workers, serial requests

The 1.5B and 7B models occupied the same L4, with utilization budgets of 0.18 and 0.72. The 7B worker stayed eager. Both used max_num_seqs=16. The 1.5B worker ran eager first and with restricted capture second. One request completed before the next started. For both runs the A4 controller targeted 0.50× calibration FLOPs, using the first 16 GSM8K questions of a seed-42 permutation. No labels were supplied to the workers. Times include IPC, generation, scoring and budget updates. Model initialization and post-run grading are excluded from request time. The first requests may include compilation or warmup effects.

| Metric | Eager | Restricted 1.5B |
|---|---:|---:|
| Worker setup, s | 96.45 | 87.10 |
| Sum of request times, s | 233.88 | 166.46 |
| Median request time, s | 8.22 | 4.58 |
| Output tokens across both stages | 7,519 | 7,494 |
| Mean normalized spend | 0.5435 | 0.5427 |
| Escalations | 3 | 3 |
| Strict correct | 12 | 12 |

All 16 paired latencies fell, with **28.8% less total request time**. Eight small-model sequences changed. All three escalations returned identical large-model sequences, leaving five changed final sequences. No per-question grade changed. Both runs exceeded the mean budget target. This small serial comparison has one order and one run per engine. It cannot establish accuracy equivalence, hard budget compliance, concurrent throughput, or a causal latency estimate independent of output length and warmup.

[Paired timings and token digests](live.csv)

## Repeat on a provisioned L4

Use the pinned model revisions, prepared data and calibration artifacts described in the project README. The combined command includes the extra controls in the same sweep. Use an unused output directory. An unsuccessful parity gate is expected on the measured setup. Preserve all logs, including failures.

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=4
python scripts/10_l4_probe.py --run --rounds 2 --controls --out artifacts/probe-repeat
python scripts/11_cascade.py --live --limit 16
python scripts/11_cascade.py --live --limit 16 --graphs
```
