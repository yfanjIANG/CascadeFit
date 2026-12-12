"""Time one real split in a fresh interpreter; run with PYTHONPATH=.../src."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
from cascade.routing.evaluator import load_split_bundle
from cascade.accounting.serving import ServingCostModel, load_serving_benchmark

if __name__ == "__main__":
    serving = ServingCostModel(
        load_serving_benchmark("artifacts/serving/l4_benchmark.json")
    )
    start = time.perf_counter()
    b = load_split_bundle(
        dataset="gsm8k_test",
        split_label="test",
        runs_dir=Path("artifacts/runs"),
        data_dir=Path("data"),
        models_config_path=Path("configs/models.yaml"),
        greedy_template="greedy_{model_lower}_{split}",
        window_size=32,
        serving_cost_model=serving,
    )
    seconds = time.perf_counter() - start
    if len(set(b.question_ids)) != 1319 or len(b.question_ids) != 1319:
        raise ValueError("Incomplete GSM8K split")
    digest = hashlib.sha256(json.dumps(b.question_ids).encode())
    for model, data in sorted(b.models.items()):
        for array in (
            data.strict_correct,
            b.feature_matrix(model, "local_rich"),
            *map(data.costs.get, sorted(data.costs)),
        ):
            digest.update(np.asarray(array, dtype="<f8").tobytes())
    print(
        json.dumps(
            dict(
                source=str(Path(load_split_bundle.__code__.co_filename)),
                seconds=seconds,
                sha256=digest.hexdigest(),
            )
        )
    )
