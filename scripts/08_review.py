"""Paired routing and order sensitivity study on the five existing splits."""

from functools import lru_cache
from pathlib import Path
import csv
from collections import defaultdict
from statistics import mean, median
import numpy as np
import yaml

from cascade.accounting.serving import ServingCostModel, load_serving_benchmark
from cascade.data.loaders import assert_disjoint, read_problems_jsonl
from cascade.routing import policy as p
from cascade.routing.controller import OnlineDualBudgetController, OnlineDualConfig
from cascade.routing.evaluator import load_split_bundle

BUDGETS = (0.5, 0.75)
AXES = (
    "flops_prefix_cached",
    "kinetics_eflops",
    "measured_usd_two_stage",
    "measured_usd_colocated",
)


class Alternative(p.CostAware2TierPolicy):
    """Change scoring only. Calibration and feedback use the A4 implementation."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def _fit_scorers(self, bundle, axis):
        self.unit = bundle.cost_unit(axis)
        if self.mode == "Net":
            super()._fit_scorers(bundle, axis)
        small = bundle.models[self.small_model].strict_correct
        large = bundle.models[self.large_model].strict_correct
        targets = {
            "A2": small < 0.5,
            "A3": (small < 0.5) & (large > 0.5),
            "Net": (small > 0.5) & (large < 0.5),
        }
        self.classifier = p._fit_binary_classifier(
            bundle.feature_matrix(self.small_model, self.feature_set),
            targets[self.mode].astype(int),
            seed=self.seed,
            cv_folds=self.cv_folds,
        )

    def predict_components(self, bundle):
        q = p._predict_positive_prob(
            self.classifier, bundle.feature_matrix(self.small_model, self.feature_set)
        )
        if self.mode == "Net":
            rescue, cost = super().predict_components(bundle)
            return rescue - q, cost
        return q, np.full_like(q, self.unit)


def orders(lengths, seed):
    rank = np.argsort(lengths, kind="stable")
    random = np.random.default_rng(seed).permutation(len(rank))
    if seed == 42:
        return {"seed42": random, "sorted": rank, "reverse": rank[::-1]}
    rng = np.random.default_rng(seed)
    blocks = [rng.permutation(x) for x in np.array_split(rank, 4)]
    return {
        "random": random,
        "up": np.concatenate(blocks),
        "down": np.concatenate(blocks[::-1]),
    }


def study(train, test, axis, mode):
    model = p.CostAware2TierPolicy() if mode == "A4" else Alternative(mode)
    model.fit(train, BUDGETS, axis)
    unit = train.cost_unit(axis)
    controllers = {
        key: OnlineDualBudgetController(
            config=OnlineDualConfig(schedule=key)
        ).attach_fitted_policy(model, train, axis)
        for key in (["decay", "constant", "anchor"] if mode == "A4" else ["decay"])
    }
    small = test.models["1.5B"]
    diff = test.models["7B"].strict_correct - small.strict_correct
    lengths = [g.prompt_tokens for g in small.generations]
    for b in BUDGETS:
        fixed = model.route(test, b, axis)
        if not fixed.feasible:
            print("infeasible", test.dataset, axis, b, mode)
            continue

        def record(seed, family, method, trace):
            error = trace.per_q_cost[trace.order] / unit - b
            peak = max(0.0, np.convolve(error, np.ones(100) / 100, "valid").max())
            taken = trace.escalate_mask.astype(bool)
            return dict(
                dataset=test.dataset,
                axis=axis,
                target=b,
                mode=mode,
                seed=seed,
                family=family,
                method=method,
                gap=abs(error.mean()),
                peak=peak,
                acc=100 * trace.realized_acc,
                spent=trace.realized_cost_train_x,
                eval_x=trace.realized_cost_eval_x,
                fixed=fixed_cost,
                fixed_acc=100 * fixed.per_q_acc.mean(),
                rescue=int(((diff == 1) & taken).sum()),
                harm=int(((diff == -1) & taken).sum()),
                escalations=int(taken.sum()),
            )

        fixed_cost = fixed.per_q_cost.mean() / unit
        for seed in range(42, 62):
            yield record(
                seed,
                "ablation",
                "decay",
                controllers["decay"].run_stream(
                    test, budget=b, axis=axis, stream_seed=seed
                ),
            )
        if mode == "A4":
            for seed in [42, *range(202701, 202721)]:
                for family, order in orders(lengths, seed).items():
                    for method, ctrl in controllers.items():
                        yield record(
                            seed,
                            family,
                            method,
                            ctrl.run_stream(
                                test, budget=b, axis=axis, stream_order=order
                            ),
                        )


def summarize(rows, path):
    groups = defaultdict(list)
    keys = ("dataset", "axis", "target", "mode", "family", "method")
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    metrics = (
        "acc",
        "spent",
        "gap",
        "peak",
        "fixed_acc",
        "rescue",
        "harm",
        "escalations",
    )
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*keys, "orders", "fixed_gap", *metrics])
        for key, group in sorted(groups.items()):
            fixed_gap = abs(group[0]["fixed"] - group[0]["target"])
            writer.writerow(
                [
                    *key,
                    len(group),
                    fixed_gap,
                    *(mean(r[m] for r in group) for m in metrics),
                ]
            )
    cells = [g for k, g in groups.items() if k[3:5] == ("A4", "ablation")]
    if len(cells) != 21 or any(len(g) != 20 for g in cells):
        raise ValueError("Unexpected number of feasible reference conditions or orders")
    fixed = [abs(g[0]["fixed"] - g[0]["target"]) for g in cells]
    dual = [mean(r["gap"] for r in g) for g in cells]
    print("Median budget gap (fixed, dual)", median(fixed), median(dual))


def main():
    serving = ServingCostModel(
        load_serving_benchmark("artifacts/serving/l4_benchmark.json")
    )

    @lru_cache(None)
    def load(name, role):
        bundle = load_split_bundle(
            dataset=name,
            split_label=role,
            runs_dir=Path("artifacts/runs"),
            data_dir=Path("data"),
            models_config_path=Path("configs/models.yaml"),
            greedy_template="greedy_{model_lower}_{split}",
            window_size=32,
            serving_cost_model=serving,
        )
        expected = read_problems_jsonl(Path("data") / f"{name}.jsonl")
        if sorted(bundle.question_ids) != sorted(
            row["question_id"] for row in expected
        ):
            raise ValueError(f"Incomplete or misaligned split {name}")
        return bundle

    rows = []
    for entry in yaml.safe_load(Path("configs/routing.yaml").read_text())[
        "benchmarks"
    ].values():
        fit, ev = entry["fit_split"], entry["eval_split"]
        assert_disjoint(
            *(read_problems_jsonl(Path("data") / f"{name}.jsonl") for name in (fit, ev))
        )
        train, test = load(fit, "calibration"), load(ev, "test")
        for axis in AXES:
            print(ev, axis, flush=True)
            for mode in ["A4", "A2", "A3", "Net"]:
                rows.extend(study(train, test, axis, mode))
    out = Path("artifacts/review/streams.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, out.with_name("cells.csv"))
    print(out, len(rows))


if __name__ == "__main__":
    main()
