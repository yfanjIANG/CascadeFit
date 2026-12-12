# CascadeFit

**Budget-aware LLM routing on a single GPU** · [Results](results/tables.md) · [L4 benchmarks](results/l4/README.md) · [Quick start](#quick-start) · [MIT](LICENSE)

**When is a second model worth the extra compute?** This project studies that decision on GSM8K, MATH-500 and GSM-Symbolic, then measures the cost of running both stages on a single NVIDIA L4.

A Qwen2.5-1.5B model answers each question once. A router estimates how likely a 7B model is to correct the answer and how much that second pass would cost. A feedback controller adjusts the escalation threshold using observed spending. Training uses labeled calibration examples. The online update needs only costs.

## What improved

| Question | Comparison | Observed result |
|---|---|---|
| Does selective escalation help at matched compute? | GSM8K, 1,319 questions, seed 42, 0.501× prefix-cached FLOPs | 83.32% vs 80.07% for a cost-matched static mixture, +3.25 pp with paired 95% bootstrap interval [+1.95, +4.58] |
| Can we track an average budget? | Same A4 scorer, fixed threshold vs feedback, 21 feasible conditions × 20 orders | Median absolute budget error fell from 0.1280 to 0.0051 calibration-set 7B cost units |
| Can we replay experiments faster? | Local CPU, GSM8K split loading for three models and four cost axes, three paired runs | 11.03 s to 6.01 s median (−45.5%). Identical digest for IDs, correctness, routing features and costs |

[Full tables](results/tables.md) · [Review by condition](results/review.csv) · [Timing and methodology](results/review.md)

## Single-L4 deployment

Restricting CUDA graph capture sizes let the 1.5B stage initialize at an 18% GPU memory budget where default capture failed twice. On 64 fixed-length prompts it retained **98.2% of the 90% baseline throughput** with identical observed token sequences. On a separate two-model run, 16 serial requests finished in **28.8% less total time** with unchanged correctness flags and five changed final sequences. Both runs slightly overspent the target. [See the paired results, controls and limitations](results/l4/README.md).

![L4 benchmark](results/l4/comparison.png)

## Where it breaks

The static reference is the upper concave frontier of fixed policies interpolated at realized cost. The GSM8K gain above compares against that reference. The fixed A4 threshold routinely spent more than requested and achieved higher accuracy than adaptive A4. A simpler uncertainty scorer with the same feedback rule performed similarly. The MATH-500 and GSM-Symbolic results do not establish consistent transfer.

![Accuracy versus cost-matched static policies and L4 throughput under VRAM caps](results/figures/fig4_hardware_translation.png)

The original measurements in this figure ran **one model at a time**. The 1.5B model fell from 438.1 to 227.5 output tokens/s when both the memory allowance and execution mode changed. The capped run used eager execution. This comparison cannot isolate the causes or quantify interference between active models. The USD axes use output lengths and measured steady-state throughput. They exclude cold starts and queuing. The separate two-worker pilot above measures latency directly.

## Quick start

The Python import is `cascade`. The CPU suite checks routing, grading, cost accounting and controller behavior on synthetic inputs. No model download or API key is required.

Run from the repository root with Python 3.12.

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e '.[dev]'
source .venv/bin/activate
pytest -q
```

## Check the reported numbers

With only the Python standard library, recompute the median budget error and serial pilot timing from the included CSV files. This checks the reported aggregates without running inference.

```python
import csv
from statistics import median

with open("results/review.csv") as stream:
    rows = [r for r in csv.DictReader(stream)
            if r["family"] == "ablation" and r["method"] == "decay" and r["mode"] == "A4"]
assert len(rows) == 21
for key in ("fixed_gap", "gap"):
    print(key, round(median(float(r[key]) for r in rows), 4))  # 0.1280, 0.0051

with open("results/l4/live.csv") as stream:
    live = list(csv.DictReader(stream))
for engine in ("eager", "graphs"):
    times = [float(r["elapsed"]) for r in live if r["engine"] == engine]
    assert len(times) == 16
    print(engine, round(sum(times), 2))  # 233.88, 166.46 seconds
```

## Reproduce the experiments

Raw data and inference traces are excluded from Git. With the existing data, graded runs and L4 artifact in place, reproduce the CPU analysis with these commands.

```bash
python scripts/04_eval_routing.py --serving-benchmark artifacts/serving/l4_benchmark.json --output-dir artifacts/review/full
python scripts/06_build_report.py --eval-dir artifacts/review/full --serving-benchmark artifacts/serving/l4_benchmark.json --output-dir artifacts/review/tables
python scripts/07_bench_windows.py
python scripts/08_review.py
python scripts/09_bench_split.py
python scripts/11_cascade.py --budget 0.5
python scripts/11_cascade.py --budget 0.75
```

To regenerate inputs on a suitable GPU host, install the inference extra with `uv pip install -e ".[inference]"`, prepare the data with `scripts/01_prepare_data.py`, run `scripts/02_run_inference.py --all`, grade with `scripts/03_grade_outputs.py --run-dir artifacts/runs/greedy_* artifacts/runs/sample4_*`, and use `scripts/05_benchmark_l4.py --help` for the serving matrix. Regeneration consumes GPU time. Model revisions and protocol settings are in [configs](configs).

## Optional L4 diagnostics

`python scripts/10_l4_probe.py` validates the 8 warmup and 64 timed MATH-500 questions and prints a plan. Add `--run` on an L4 host to launch isolated vLLM 0.34.0 workers. The probe compares default execution and eager at 90% VRAM, then eager and restricted graph capture at 18%. It fixes output length at 256 tokens, disables prefix reuse, reverses order between rounds and compares prompt and output token hashes. OOM or mismatched output blocks a clean comparison. The probe tests a different protocol from the original variable-length benchmark.

`python scripts/11_cascade.py` checks per-request decisions against batch replay. With `--live --limit 16`, it attempts simultaneous residency of two eager vLLM workers on one GPU and serves one request at a time. It needs the GSM calibration data, graded 1.5B and 7B calibration traces and GSM8K test prompts. Model loading, routing and per-request wall times are logged separately. Live execution and replay can differ. A serial smoke test does not establish concurrent throughput or production latency.

## Project layout

- [Library](src/cascade) and [tests](tests) contain the implementation and CPU checks.
- [Scripts](scripts) cover data preparation, inference, grading, replay and GPU measurements.
- [L4 environment](environments/l4-reference.txt) records the original package freeze for reference. Use the extras in `pyproject.toml` for installation.

## Provenance

This is Yifan Jiang’s independent extension of a Columbia University team course project. The code retains shared work on dataset loading, grading, statistics and tests. The individual extension develops budget-aware routing experiments, feedback control, CPU replay optimizations and single-GPU deployment measurements. The release contains aggregate results and selected benchmark records. Datasets and model weights remain subject to their respective terms.

## License

[MIT](LICENSE) for the code in this repository.
