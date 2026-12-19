# CascadeFit

**When is it worth asking a larger model to answer the same question?**

[**Compare all 48 settings**](https://yfanjiang.github.io/CascadeFit/) · [Research note (PDF)](study/CascadeFit.pdf) · [Full results](results/tables.md) · [L4 measurements](results/l4/README.md) · [Reproduce](#quick-start)

On GSM8K, the router sent 337 of 1,319 questions from Qwen2.5-1.5B to 7B. The larger model corrected 142 answers and spoiled 10. At the same estimated compute cost, the cascade answered **83.32%** correctly, compared with **80.07%** for a static mix.

The result changes if you price the same models by throughput. At a half-budget target, the fraction sent to 7B falls from 25.5% to 15.6%. The estimated advantage becomes **−1.70 points** (95% interval −3.63 to +0.24). Both the policy and its cost-matched comparator change. The timing model uses isolated throughput and excludes queuing.

[![The estimated gain falls from 3.25 points under cached FLOPs to −1.70 under two-stage throughput pricing.](study/overview.png)](https://yfanjiang.github.io/CascadeFit/)

Across datasets, the FLOP-based advantage holds at both targets on GSM8K. Both intervals include zero on MATH-500 and GSM-Symbolic. [Cross-dataset figure](study/routing.png) · [All cost models and baselines](results/tables.md)

## The routing decision

1. Run the small model. From its output features, [estimate](src/cascade/routing/policy.py) the probability that a second pass will correct a wrong answer and the extra compute it will take.
2. Ask 7B only when the predicted chance of correction per unit of cost exceeds the current threshold.
3. [Adjust the threshold](src/cascade/routing/controller.py) after each request. Spending above target makes the next escalation harder. The update only needs the observed cost.

## What feedback costs in accuracy

A fixed threshold scored higher in all 21 feasible conditions. It also spent more. Across 20 input orders per condition, feedback cut median absolute budget error from 0.1280 to 0.0051. The median accuracy change was **−3.01 percentage points**.

![Fixed and adaptive thresholds paired across 21 conditions. Feedback tracks budget more closely while sacrificing some accuracy.](study/control.png)

The 420 replays reorder the same saved generations. They measure sensitivity to request order. With feedback, a simple uncertainty score matched or beat the cost-aware score in 16 of 21 condition means. [Controller analysis](results/review.md) · [Condition averages](results/review.csv)

## What actually ran on one L4

At a vLLM memory setting of 0.18, the default CUDA graph configuration failed to start the 1.5B model twice. Capping the batch at 16 sequences was insufficient. Restricting capture sizes to 1, 2, 4, 8 and 16 let it start and retain **98.2%** of the 0.90 reference throughput. The output token sequences matched on all 64 fixed-length prompts.

![Throughput on an NVIDIA L4. Restricted graphs at 18% reached 1,091 tokens per second, close to 1,111 at 90%.](study/l4.png)

The trade-off was KV capacity, down from 598,016 to 6,144 tokens. These fractions are configured budgets. Longer prompts or more simultaneous requests could exhaust the smaller cache. In a separate two-worker pilot, 16 serial requests took 166.46 s with restricted graphs versus 233.88 s in eager mode. Five final sequences changed, with no changes in grading outcomes. [Protocol and raw timings](results/l4/README.md)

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

Run `python study/build.py` with Matplotlib 3.8+ to rebuild the three charts and the PDF from the published tables and CSVs. Verify the [interactive comparison](https://yfanjiang.github.io/CascadeFit/) with `python study/explorer.py --check`. Rebuild its data with `python study/explorer.py` and the overview figure with `python study/overview.py`. The build script also prints the two median budget errors and the paired accuracy change.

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
