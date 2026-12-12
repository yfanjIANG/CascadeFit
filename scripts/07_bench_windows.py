"""Paired local timing of the complete summary vs window-only replay path."""

import csv
import time
from pathlib import Path

from cascade.inference.logprobs import TokenSignal, read_traces_gz, summarize_logprobs
from cascade.routing.features import (
    recompute_window_features_from_traces as window_only,
)


def full_summary(traces, window_size):
    result = {}
    for row in traces:
        signals = [TokenSignal(*token) for token in row["tokens"]]
        stats = summarize_logprobs(signals, window_size=window_size)
        result[(row["question_id"], row["sample_idx"])] = {
            name: getattr(stats, name)
            for name in (
                "bottom10_window_conf",
                "min_window_conf",
                "tail32_mean_logprob",
            )
        }
    return result


def main():
    paths = sorted(Path("artifacts/runs").glob("greedy_1.5b_*/traces.jsonl.gz"))
    if len(paths) != 5:
        raise ValueError("Expected five greedy 1.5B trace files")

    def read():
        return [r for path in paths for r in read_traces_gz(path)]

    data = read()
    ref = full_summary(data, 32)
    if not data or len(ref) != len(data) or ref != window_only(data, 32):
        raise ValueError("Empty traces, duplicate IDs or feature mismatch")
    print(len(data), "records,", sum(len(t["tokens"]) for t in data), "tokens")
    out = Path("artifacts/review/cpu.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "pair", "method", "seconds"])
        for scope, repeats in [("features", 6), ("read_validate_features", 4)]:
            for i in range(repeats):
                funcs = [full_summary, window_only]
                if i % 2:
                    funcs.reverse()
                for fn in funcs:
                    start = time.perf_counter()
                    value = fn(data if scope == "features" else read(), 32)
                    elapsed = time.perf_counter() - start
                    if value != ref:
                        raise ValueError("Window output changed during measurement")
                    writer.writerow([scope, i, fn.__name__, elapsed])
    print(out)


if __name__ == "__main__":
    main()
