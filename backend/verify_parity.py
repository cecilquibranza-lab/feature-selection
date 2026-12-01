"""Compare the instrumented engine against the untouched supplied CLIs."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import threading
from pathlib import Path

import numpy as np

from engine import (
    ExperimentConfig,
    FitnessEvaluator,
    prepare_data,
    run_algorithm,
)

ROOT = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_instrumented(algorithm: str, data, config):
    gate = threading.Event()
    gate.set()
    result = {}

    def observer(message):
        if message.get("type") == "result":
            result.update(message)

    run_algorithm(
        algorithm,
        data,
        config,
        observer,
        gate,
        threading.Event(),
        lambda: False,
    )
    return result


def assert_equal(label: str, expected, actual) -> None:
    if expected != actual:
        raise AssertionError(f"{label} mismatch: expected {expected!r}, got {actual!r}")


def compare(algorithm: str, reference, data, config) -> None:
    evaluator = reference.FitnessEvaluator(
        X=data.X_dev,
        y=data.y_dev,
        folds=data.folds,
        rmse_all=data.rmse_all,
        feature_penalty=config.feature_penalty,
        cache={},
    )
    if algorithm == "simple":
        expected = reference.run_ga(
            evaluator=evaluator,
            population_size=config.population_size,
            budget=config.budget,
            seed=config.seed,
        )
    else:
        expected = reference.run_ga(
            evaluator=evaluator,
            population_size=config.population_size,
            budget=config.budget,
            seed=config.seed,
            method="CG-GA",
            relevance=data.relevance,
            redundancy=data.redundancy,
        )
    actual = run_instrumented(algorithm, data, config)
    actual_history = [point["best_fitness"] for point in actual["history"]]

    assert_equal(f"{algorithm} chromosome", expected.best_mask.tolist(), actual["best_chromosome"])
    assert_equal(f"{algorithm} selected count", int(expected.best_mask.sum()), actual["selected_count"])
    assert_equal(f"{algorithm} requests", expected.requests, actual["requests"])
    if not np.isclose(expected.best_fitness, actual["best_fitness"], rtol=0, atol=1e-12):
        raise AssertionError(
            f"{algorithm} fitness mismatch: {expected.best_fitness} != {actual['best_fitness']}"
        )
    if not np.allclose(expected.best_so_far, actual_history, rtol=0, atol=1e-12):
        mismatch = int(np.flatnonzero(~np.isclose(expected.best_so_far, actual_history))[0])
        raise AssertionError(
            f"{algorithm} convergence mismatch at request {mismatch + 1}: "
            f"{expected.best_so_far[mismatch]} != {actual_history[mismatch]}"
        )
    print(
        f"PASS {algorithm}: J={actual['best_fitness']:.12f}, "
        f"features={actual['selected_count']}, requests={actual['requests']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    data = prepare_data(ROOT / "data" / "industrial_dataset.csv")
    config = ExperimentConfig(
        population_size=args.population,
        budget=args.budget,
        seed=args.seed,
    )
    simple = load_module("reference_simple_ga", ROOT / "original" / "simple_ga.py")
    cg = load_module("reference_cg_ga", ROOT / "original" / "cg_ga.py")
    compare("simple", simple, data, config)
    compare("cg-ga", cg, data, config)
    print("All deterministic parity checks passed.")


if __name__ == "__main__":
    main()
