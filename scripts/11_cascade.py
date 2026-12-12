"""Label-blind serial GSM8K cascade. Replay by default, live two-worker run by opt-in."""

import argparse
from contextlib import ExitStack, contextmanager
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from cascade.accounting.flops import compute_group_flops
from cascade.data.loaders import assert_disjoint, read_problems_jsonl
from cascade.eval.grader import grade_solution
from cascade.inference.runner import VLLMRunner, resolve_run_config
from cascade.routing.controller import OnlineDualBudgetController
from cascade.routing.evaluator import load_split_bundle
from cascade.routing.features import (
    extract_single_pass_features,
    recompute_window_features_from_traces,
)

AXIS = "flops_prefix_cached"


def worker(model, pipe, graphs):
    cfg = resolve_run_config(f"greedy_{model.lower()}_gsm8k_test")
    runner = VLLMRunner(
        cfg,
        Path("artifacts/live") / model,
        gpu_memory_utilization={"1.5B": 0.18, "7B": 0.72}[model],
        enforce_eager=not graphs,
        max_num_seqs=16,
        capture_sizes=[1, 2, 4, 8, 16] if graphs else None,
        fingerprint_tokens=True,
    )
    runner.build_metadata()
    pipe.send("ready")
    while True:
        q = pipe.recv()
        if q is None:
            return
        records, traces = runner.run_wave(0, [(q, [0])])
        rec = records[0]
        if len(traces[0]["tokens"]) != rec.completion_tokens:
            raise ValueError("Missing generation logprobs")
        features = recompute_window_features_from_traces(traces, 32)
        pipe.send(
            (
                rec,
                features[(rec.question_id, 0)],
                runner.last_hashes[(rec.question_id, 0)],
            )
        )


@contextmanager
def resident(model, hashes, graphs=False):
    ctx = mp.get_context("spawn")
    client, server = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(model, server, graphs))
    proc.start()
    server.close()

    def receive():
        if not client.poll(600):
            raise TimeoutError(model)
        return client.recv()

    def request(q):
        client.send(q)
        rec, features, digest = receive()
        hashes[rec.question_id] = digest
        return rec, features

    try:
        if receive() != "ready":
            raise RuntimeError(model)
        yield request
    finally:
        if proc.is_alive():
            try:
                client.send(None)
            except OSError:
                pass
        client.close()
        proc.join(10)
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()


def split(name, role):
    return load_split_bundle(
        dataset=name,
        split_label=role,
        runs_dir=Path("artifacts/runs"),
        data_dir=Path("data"),
        models_config_path=Path("configs/models.yaml"),
        models=("1.5B", "7B"),
        window_size=32,
    )


def serial(questions, small, large, ctrl, budget):
    ok, initial = ctrl.get_frozen_state()["initial_lambdas"][budget]
    if not ok:
        raise ValueError("Infeasible calibration budget")
    lam = initial
    unit = ctrl.get_frozen_state()["train_cost_unit"]
    debt = 0.0
    for i, q in enumerate(questions):
        start = time.perf_counter()
        rec, override = small(q)
        if rec.question_id != q["question_id"] or rec.finish_reason not in (
            "stop",
            "length",
        ):
            raise ValueError("Invalid first stage output")
        route_start = time.perf_counter()
        features = extract_single_pass_features(rec, window_override=override)
        prob, cost = ctrl.policy.predict_features(features[None, :])
        take = bool(prob[0] - lam * (cost[0] / unit) > 0)
        route_s = time.perf_counter() - route_start
        spend = compute_group_flops("1.5B", [rec]) / unit
        final = rec
        if take:
            final, _ = large(q)
            if final.question_id != rec.question_id or final.finish_reason not in (
                "stop",
                "length",
            ):
                raise ValueError("Invalid second stage output")
            spend += compute_group_flops("7B", [final]) / unit
        debt += spend - budget
        lam = ctrl.config.update(lam, initial, i, spend - budget, debt)
        yield (
            dict(
                id=rec.question_id,
                upgrade=take,
                spend=spend,
                lambda_after=lam,
                tokens=rec.completion_tokens + (final.completion_tokens if take else 0),
                route_s=route_s,
                elapsed=time.perf_counter() - start,
            ),
            final,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--graphs",
        action="store_true",
        help="Enable restricted graph capture on 1.5B only",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--budget", type=float, choices=[0.5, 0.75], default=0.5)
    args = parser.parse_args()
    if args.graphs and not args.live:
        parser.error("--graphs requires --live")
    hashes = {"1.5B": {}, "7B": {}}
    budget = args.budget
    questions = read_problems_jsonl(Path("data/gsm8k_test.jsonl"))
    assert_disjoint(read_problems_jsonl(Path("data/gsm8k_train_cal.jsonl")), questions)
    by_id = {q["question_id"]: q for q in questions}
    ids = sorted(by_id)
    n = args.limit if args.limit is not None else (16 if args.live else len(ids))
    if not 0 < n <= len(ids):
        parser.error("invalid limit")
    order = np.random.default_rng(42).permutation(len(ids))[:n]
    inputs = [dict(question_id=ids[i], problem=by_id[ids[i]]["problem"]) for i in order]
    ctrl = OnlineDualBudgetController().fit(
        split("gsm8k_train_cal", "calibration"), [budget], AXIS
    )
    out = Path("artifacts/review") / ("live" if args.live else "serial")
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        start = time.perf_counter()
        if args.live:
            import torch

            if torch.cuda.device_count() != 1:
                raise RuntimeError("Expose one GPU")
            small = stack.enter_context(resident("1.5B", hashes["1.5B"], args.graphs))
            large = stack.enter_context(resident("7B", hashes["7B"]))
        else:
            test = split("gsm8k_test", "test")
            if list(test.question_ids) != ids:
                raise ValueError("Misaligned test IDs")

            def lookup(m):
                data = test.models[m]
                records = {g.question_id: g for g in data.generations}

                def get(q):
                    k = q["question_id"]
                    return records[k], data.window_overrides[(k, 0)]

                return get

            small, large = lookup("1.5B"), lookup("7B")
        setup_s = time.perf_counter() - start
        rows = list(serial(inputs, small, large, ctrl, budget))
    # Compare against a separate batch replay only after all decisions.
    if not args.live:
        ref = ctrl.run_stream(test, budget=budget, axis=AXIS, stream_seed=42)
        np.testing.assert_array_equal(
            [r["upgrade"] for r, _ in rows], ref.escalate_mask[order]
        )
        np.testing.assert_allclose(
            [r["lambda_after"] for r, _ in rows],
            ref.lambda_trajectory[1 : n + 1],
            atol=1e-12,
            rtol=0,
        )
    for r, final in rows:
        r["correct"] = grade_solution(
            final.raw_text, by_id[r["id"]]["answer"], "gsm8k_test", final.finish_reason
        ).strict_correct
    result = dict(
        live=args.live,
        graphs=args.graphs,
        budget=budget,
        setup_s=setup_s,
        n=n,
        upgrades=sum(r["upgrade"] for r, _ in rows),
        mean_cost=np.mean([r["spend"] for r, _ in rows]),
        accuracy=np.mean([r["correct"] for r, _ in rows]),
    )
    suffix = "-graphs" if args.graphs else ""
    path = out / f"{budget}-{n}{suffix}.json"
    path.write_text(
        json.dumps(
            dict(summary=result, token_hashes=hashes, requests=[r for r, _ in rows]),
            indent=2,
        )
    )
    print(result, path)


if __name__ == "__main__":
    main()
