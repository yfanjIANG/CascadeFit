# Audit notes

## Budget and accuracy

[review.csv](review.csv) aggregates 1,680 scoring runs and 3,969 controller runs. All reuse the same existing generations. The orders test sequence sensitivity. They are not independent samples of new questions.

The evaluation uses 1,319 GSM8K, 500 MATH-500 and 300 GSM-Symbolic questions. The GSM datasets share 600 calibration examples and math uses 500. Budgets are 0.50 and 0.75 of calibration-set mean 7B greedy cost. The controller uses this training unit throughout. The main results tables use the corresponding evaluation-set 7B mean for retrospective reporting. The three 0.50 capped-VRAM combinations exceed the target before any escalation and are excluded from the feasible comparison.

For each condition, average absolute final spending error over seeds 42–61 and then take the median across 21 conditions. Feedback beats fixed thresholds on 420/420 order comparisons. Fixed thresholds spent more and had higher average accuracy in all 21 conditions. The median accuracy change was −3.01 pp. The budget is an average target, not a hard spending limit.

A2 estimates small-model error, A3 estimates rescue, A4 divides rescue probability by predicted cost, and Net first subtracts the probability of spoiling a correct answer. At the same targets with feedback, A4 beat A2 in 5/21 condition means. Realized costs differ slightly. On GSM8K with 0.50 FLOPs, A4 averaged 83.38% vs 83.32% for A2. The seed-42 A4 run escalated 337 requests, corrected 142 wrong answers and spoiled 10 correct answers. These counts compare with the small model alone.

## Controller stress test

The planned screen required lower final absolute error and lower peak rolling overspend with no more than a 0.5 pp accuracy drop in each family. Hold the initial step constant or anchor the threshold to cumulative debt and compare with decaying dual ascent. Average seeds 202701–202720 within condition and give conditions equal weight. Sort prompts into length quartiles and shuffle within each quartile for ordered families.

| Order | Final error, decay → constant | Worst positive 100-request mean overspend, decay → constant | Accuracy change |
|---|---:|---:|---:|
| Random | 0.00468 → 0.00334 | 0.08010 → 0.05338 | −0.49 pp |
| Short first | 0.02828 → 0.01093 | 0.14178 → 0.07688 | −1.01 pp |
| Long first | 0.02427 → 0.00307 | 0.07018 → 0.06265 | +0.14 pp |

Constant steps fail the short-first accuracy requirement. Anchoring also worsens random-order final error to 0.00939. Decay remains the default. In the CSV, acc and fixed_acc are percentages. Metrics for seed42 and fully sorted orders are separate diagnostics.

## CPU timing

The integrated implementation computes three window features directly from chosen log probabilities and reuses parameter counts keyed by model and YAML content. [Paired timings](windows.csv) cover 3,219 1.5B traces (1,316,880 tokens). All 9,657 window outputs matched the full summary. Median feature time dropped from 609 to 73 ms across six pairs. With decompression and validation it dropped from 1.995 to 1.448 s across four pairs. These are local repeated timings.

[Split measurements](split.jsonl) include loading and aligning three models, grading records already on disk, window overrides and cost accounting. Feature assembly for the digest runs outside the timer. The baseline revision `080432c` belongs to the original private development history. The paired timings are retained for inspection. To measure the current implementation with prepared traces, run `python scripts/09_bench_split.py` in a fresh process.

The full 600-row replay summary matched the previous CSV byte for byte. SHA-256 was `29c2bc787fd514387b75637b9a9d51296a9dfb4a300b9ca2a5294536be89b8ce`. Raw model generation metadata does not pin the original code SHA. The reference revision above identifies the replay implementation only.
