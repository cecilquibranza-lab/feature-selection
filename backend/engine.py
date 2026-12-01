"""Instrumented, deterministic GA engine.

The operators and random-number call order mirror the supplied command-line
implementations. Observers receive already-computed state and never evaluate a
candidate or consume randomness.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

FEATURE_COLUMNS = [f"Feature{i}" for i in range(1, 51)]
N_FEATURES = 50
Algorithm = Literal["simple", "cg-ga"]
Observer = Callable[[dict], None]


@dataclass(frozen=True)
class ExperimentConfig:
    population_size: int = 40
    budget: int = 2000
    feature_penalty: float = 0.10
    seed: int = 100
    threshold: float = 1.05
    tournament_size: int = 3
    crossover_probability: float = 0.90
    mutation_probability: float = 0.80


@dataclass
class FitnessEvaluator:
    X: np.ndarray
    y: np.ndarray
    folds: Sequence[tuple[np.ndarray, np.ndarray]]
    feature_penalty: float
    rmse_all: float
    cache: dict
    unique_evaluations: int = 0
    requests: int = 0
    last_cv_rmse: float | None = None
    last_cache_hit: bool = False

    def evaluate(self, mask: np.ndarray) -> float:
        key = tuple(mask.tolist())
        self.requests += 1
        if key in self.cache:
            self.last_cache_hit = True
            self.last_cv_rmse = self.cache[key][1]
            return self.cache[key][0]

        selected = np.flatnonzero(mask)
        if selected.size == 0:
            raise ValueError("Fitness cannot evaluate an empty mask.")
        fold_rmses = []
        for train_idx, valid_idx in self.folds:
            model = LinearRegression()
            model.fit(self.X[np.ix_(train_idx, selected)], self.y[train_idx])
            prediction = model.predict(self.X[np.ix_(valid_idx, selected)])
            fold_rmses.append(
                float(np.sqrt(mean_squared_error(self.y[valid_idx], prediction)))
            )
        cv_rmse = float(np.mean(fold_rmses))
        fitness = (cv_rmse / self.rmse_all) + (
            self.feature_penalty * selected.size / N_FEATURES
        )
        self.cache[key] = (fitness, cv_rmse)
        self.unique_evaluations += 1
        self.last_cv_rmse = cv_rmse
        self.last_cache_hit = False
        return fitness


@dataclass
class PreparedData:
    X_dev: np.ndarray
    X_test: np.ndarray
    y_dev: np.ndarray
    y_test: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]]
    rmse_all: float
    relevance: np.ndarray
    redundancy: np.ndarray


def load_data(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_csv(csv_path)
    data.columns = [
        str(column).strip() or f"Unnamed: {index}"
        for index, column in enumerate(data.columns)
    ]
    missing = [column for column in FEATURE_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    if "Target" not in data.columns:
        raise ValueError("Missing Target column.")
    if data[FEATURE_COLUMNS + ["Target"]].isna().any().any():
        raise ValueError("The dataset contains missing values.")
    return (
        data[FEATURE_COLUMNS].to_numpy(dtype=np.float64),
        data["Target"].to_numpy(dtype=np.float64),
    )


def prepare_data(csv_path: str | Path) -> PreparedData:
    X, y = load_data(csv_path)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, shuffle=True
    )
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X_dev))
    fold_rmses = []
    for train_idx, valid_idx in folds:
        model = LinearRegression()
        model.fit(X_dev[train_idx], y_dev[train_idx])
        prediction = model.predict(X_dev[valid_idx])
        fold_rmses.append(
            float(np.sqrt(mean_squared_error(y_dev[valid_idx], prediction)))
        )
    relevance = np.array(
        [
            abs(float(np.corrcoef(X_dev[:, index], y_dev)[0, 1]))
            if np.std(X_dev[:, index]) > 0
            else 0.0
            for index in range(N_FEATURES)
        ]
    )
    redundancy = np.abs(np.corrcoef(X_dev, rowvar=False))
    redundancy = np.nan_to_num(redundancy, nan=0.0)
    np.fill_diagonal(redundancy, 0.0)
    return PreparedData(
        X_dev=X_dev,
        X_test=X_test,
        y_dev=y_dev,
        y_test=y_test,
        folds=folds,
        rmse_all=float(np.mean(fold_rmses)),
        relevance=relevance,
        redundancy=redundancy,
    )


def mask_key(mask: np.ndarray) -> tuple[int, ...]:
    return tuple(mask.tolist())


def mask_is_better(
    candidate: np.ndarray,
    candidate_fitness: float,
    incumbent: np.ndarray,
    incumbent_fitness: float,
) -> bool:
    return (
        candidate_fitness,
        int(candidate.sum()),
        mask_key(candidate),
    ) < (
        incumbent_fitness,
        int(incumbent.sum()),
        mask_key(incumbent),
    )


def repair_empty(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    repaired = mask.copy()
    if repaired.sum() == 0:
        repaired[rng.integers(0, N_FEATURES)] = 1
    return repaired


def initialize_population(
    algorithm: Algorithm,
    population_size: int,
    relevance: np.ndarray,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    population = []
    weights = 0.05 + relevance
    for _ in range(population_size):
        selected_count = int(rng.integers(5, 31))
        if algorithm == "cg-ga" and rng.random() < 0.75:
            selected = rng.choice(
                N_FEATURES,
                size=selected_count,
                replace=False,
                p=weights / weights.sum(),
            )
        else:
            selected = rng.choice(N_FEATURES, size=selected_count, replace=False)
        mask = np.zeros(N_FEATURES, dtype=np.int8)
        mask[selected] = 1
        population.append(mask)
    return population


def tournament(
    population: Sequence[np.ndarray],
    fitnesses: dict[tuple[int, ...], float],
    rng: np.random.Generator,
    tournament_size: int = 3,
) -> np.ndarray:
    indices = rng.choice(len(population), size=tournament_size, replace=False)
    candidates = [population[int(index)] for index in indices]
    winner = candidates[0]
    winner_fitness = fitnesses[mask_key(winner)]
    for candidate in candidates[1:]:
        candidate_fitness = fitnesses[mask_key(candidate)]
        if mask_is_better(candidate, candidate_fitness, winner, winner_fitness):
            winner = candidate
            winner_fitness = candidate_fitness
    return winner.copy()


def uniform_crossover(
    parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    exchange = rng.random(N_FEATURES) < 0.5
    return np.where(exchange, parent_a, parent_b).astype(np.int8)


def random_bit_flip(
    mask: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    child = mask.copy()
    bit = int(rng.integers(0, N_FEATURES))
    previous = int(child[bit])
    child[bit] = 1 - child[bit]
    return child, {
        "feature_index": bit,
        "from": previous,
        "to": int(child[bit]),
        "type": "random",
        "raw_weight": 1.0,
        "probability": 1.0 / N_FEATURES,
    }


def redundancy_for_mask(mask: np.ndarray, redundancy: np.ndarray) -> np.ndarray:
    selected = np.flatnonzero(mask)
    maxima = np.zeros(N_FEATURES, dtype=np.float64)
    for index in range(N_FEATURES):
        others = selected[selected != index]
        if others.size:
            maxima[index] = np.max(redundancy[index, others])
    return maxima


def mutation_context(
    mask: np.ndarray,
    relevance: np.ndarray,
    redundancy: np.ndarray,
    operation: Literal["add", "remove"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eligible = np.flatnonzero(mask == (0 if operation == "add" else 1))
    maxima = redundancy_for_mask(mask, redundancy)
    if operation == "add":
        weights = (0.05 + relevance[eligible]) * (1.0 - 0.7 * maxima[eligible])
    else:
        weights = (0.05 + 1.0 - relevance[eligible]) * (1.0 + maxima[eligible])
    weights = np.maximum(weights, 1e-12)
    probabilities = weights / weights.sum()
    return eligible, weights, probabilities


def guided_bit_flip(
    mask: np.ndarray,
    relevance: np.ndarray,
    redundancy: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    child = mask.copy()
    selected_count = int(child.sum())
    if rng.random() < 0.30:
        return random_bit_flip(child, rng)
    possible_add = selected_count < N_FEATURES
    possible_remove = selected_count > 1
    if possible_add and possible_remove:
        operation = "add" if rng.random() < 0.5 else "remove"
    elif possible_add:
        operation = "add"
    else:
        operation = "remove"
    eligible, weights, probabilities = mutation_context(
        child, relevance, redundancy, operation
    )
    chosen = int(rng.choice(eligible, p=probabilities))
    choice_position = int(np.flatnonzero(eligible == chosen)[0])
    previous = int(child[chosen])
    child[chosen] = 1 if operation == "add" else 0
    return child, {
        "feature_index": chosen,
        "from": previous,
        "to": int(child[chosen]),
        "type": "guided",
        "operation": operation,
        "raw_weight": float(weights[choice_position]),
        "probability": float(probabilities[choice_position]),
    }


def population_diversity(population: Sequence[np.ndarray]) -> float:
    if len(population) < 2:
        return 0.0
    matrix = np.stack(population)
    total = 0.0
    pairs = 0
    for index in range(len(matrix) - 1):
        distances = np.mean(matrix[index + 1 :] != matrix[index], axis=1)
        total += float(distances.sum())
        pairs += len(distances)
    return total / pairs


def evaluate_test_mask(data: PreparedData, mask: np.ndarray) -> tuple[float, float]:
    selected = np.flatnonzero(mask)
    model = LinearRegression()
    model.fit(data.X_dev[:, selected], data.y_dev)
    prediction = model.predict(data.X_test[:, selected])
    return (
        float(np.sqrt(mean_squared_error(data.y_test, prediction))),
        float(r2_score(data.y_test, prediction)),
    )


def run_algorithm(
    algorithm: Algorithm,
    data: PreparedData,
    config: ExperimentConfig,
    observer: Observer,
    run_gate: Event,
    stop_event: Event,
    step_tokens: Callable[[], bool],
) -> dict:
    rng = np.random.default_rng(config.seed)
    started = time.perf_counter()
    evaluator = FitnessEvaluator(
        X=data.X_dev,
        y=data.y_dev,
        folds=data.folds,
        feature_penalty=config.feature_penalty,
        rmse_all=data.rmse_all,
        cache={},
    )
    population = initialize_population(
        algorithm, config.population_size, data.relevance, rng
    )
    fitnesses: dict[tuple[int, ...], float] = {}
    best_mask = population[0].copy()
    best_fitness = float("inf")
    best_cv_rmse = float("nan")
    history: list[dict] = []
    generation = 0
    last_mutation = None
    current_population: list[np.ndarray] = []
    waiting_seconds = 0.0

    def wait_for_permission() -> bool:
        nonlocal waiting_seconds
        wait_started = time.perf_counter()
        while not stop_event.is_set():
            if run_gate.wait(timeout=0.05):
                waiting_seconds += time.perf_counter() - wait_started
                return True
            if step_tokens():
                waiting_seconds += time.perf_counter() - wait_started
                return True
        waiting_seconds += time.perf_counter() - wait_started
        return False

    def publish(
        child: np.ndarray,
        current_fitness: float,
        population_view: Sequence[np.ndarray],
        mutation: dict | None,
        status: str = "running",
    ) -> None:
        frequencies = (
            np.mean(np.stack(population_view), axis=0)
            if population_view
            else child.astype(float)
        )
        redundancy_values = redundancy_for_mask(best_mask, data.redundancy)
        add_weights = np.zeros(N_FEATURES)
        remove_weights = np.zeros(N_FEATURES)
        mutation_probabilities = np.zeros(N_FEATURES)
        if algorithm == "cg-ga":
            for operation, destination in (
                ("add", add_weights),
                ("remove", remove_weights),
            ):
                eligible, weights, probabilities = mutation_context(
                    best_mask, data.relevance, data.redundancy, operation
                )
                destination[eligible] = weights
                mutation_probabilities[eligible] = probabilities
        record = {
            "algorithm": algorithm,
            "generation": generation,
            "requests": evaluator.requests,
            "unique_evaluations": evaluator.unique_evaluations,
            "cache_hits": evaluator.requests - evaluator.unique_evaluations,
            "best_chromosome": best_mask.astype(int).tolist(),
            "current_offspring": child.astype(int).tolist(),
            "best_fitness": best_fitness,
            "current_fitness": current_fitness,
            "mean_fitness": float(
                np.mean(
                    [
                        fitnesses[mask_key(mask)]
                        for mask in population_view
                        if mask_key(mask) in fitnesses
                    ]
                )
            )
            if population_view
            else current_fitness,
            "selected_count": int(best_mask.sum()),
            "current_cv_rmse": evaluator.last_cv_rmse,
            "population": [mask.astype(int).tolist() for mask in population_view],
            "population_fitnesses": [
                fitnesses.get(mask_key(mask)) for mask in population_view
            ],
            "selection_frequencies": frequencies.tolist(),
            "relevance": data.relevance.tolist(),
            "redundancy": redundancy_values.tolist(),
            "addition_weights": add_weights.tolist(),
            "removal_weights": remove_weights.tolist(),
            "mutation_probabilities": mutation_probabilities.tolist(),
            "population_diversity": population_diversity(population_view),
            "mutation_event": mutation,
            "elapsed_seconds": time.perf_counter() - started - waiting_seconds,
            "status": status,
        }
        history.append(
            {
                "requests": evaluator.requests,
                "best_fitness": best_fitness,
                "selected_count": int(best_mask.sum()),
                "diversity": record["population_diversity"],
            }
        )
        record["history_point"] = history[-1]
        observer(record)

    for index, mask in enumerate(population):
        if not wait_for_permission():
            return {"status": "stopped"}
        fitness = evaluator.evaluate(mask)
        fitnesses[mask_key(mask)] = fitness
        if mask_is_better(mask, fitness, best_mask, best_fitness):
            best_mask = mask.copy()
            best_fitness = fitness
            best_cv_rmse = evaluator.last_cv_rmse or float("nan")
        current_population = population[: index + 1]
        publish(mask, fitness, current_population, None)

    while evaluator.requests < config.budget and not stop_event.is_set():
        generation += 1
        next_population = [best_mask.copy()]
        while (
            len(next_population) < config.population_size
            and evaluator.requests < config.budget
        ):
            if not wait_for_permission():
                return {"status": "stopped"}
            parent_a = tournament(
                population, fitnesses, rng, config.tournament_size
            )
            parent_b = tournament(
                population, fitnesses, rng, config.tournament_size
            )
            child = (
                uniform_crossover(parent_a, parent_b, rng)
                if rng.random() < config.crossover_probability
                else parent_a.copy()
            )
            child = repair_empty(child, rng)
            last_mutation = None
            if rng.random() < config.mutation_probability:
                if algorithm == "cg-ga":
                    child, last_mutation = guided_bit_flip(
                        child, data.relevance, data.redundancy, rng
                    )
                else:
                    child, last_mutation = random_bit_flip(child, rng)
            child = repair_empty(child, rng)
            fitness = evaluator.evaluate(child)
            fitnesses[mask_key(child)] = fitness
            if mask_is_better(child, fitness, best_mask, best_fitness):
                best_mask = child.copy()
                best_fitness = fitness
                best_cv_rmse = evaluator.last_cv_rmse or float("nan")
            next_population.append(child)
            publish(child, fitness, next_population, last_mutation)
        population = next_population

    test_rmse, test_r2 = evaluate_test_mask(data, best_mask)
    result = {
        "algorithm": algorithm,
        "status": "finished",
        "config": asdict(config),
        "best_chromosome": best_mask.astype(int).tolist(),
        "best_fitness": best_fitness,
        "best_cv_rmse": best_cv_rmse,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "selected_count": int(best_mask.sum()),
        "requests": evaluator.requests,
        "unique_evaluations": evaluator.unique_evaluations,
        "cache_hits": evaluator.requests - evaluator.unique_evaluations,
        "runtime_seconds": time.perf_counter() - started - waiting_seconds,
        "history": history,
    }
    observer({"type": "result", **result})
    return result
