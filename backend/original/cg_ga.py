import argparse
import os
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split


FEATURE_COLUMNS = [f"Feature{i}" for i in range(1, 51)]
N_FEATURES = 50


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

    def evaluate(self, mask: np.ndarray) -> float:
        key = tuple(mask.tolist())
        self.requests += 1
        if key in self.cache:
            return self.cache[key]

        selected = np.flatnonzero(mask)
        if selected.size == 0:
            raise ValueError("Fitness cannot evaluate an empty mask.")

        fold_rmses = []
        for train_idx, valid_idx in self.folds:
            model = LinearRegression()
            model.fit(self.X[np.ix_(train_idx, selected)], self.y[train_idx])
            pred = model.predict(self.X[np.ix_(valid_idx, selected)])
            fold_rmses.append(
                float(np.sqrt(mean_squared_error(self.y[valid_idx], pred)))
            )

        cv_rmse = float(np.mean(fold_rmses))
        fitness = (cv_rmse / self.rmse_all) + (
            self.feature_penalty * selected.size / N_FEATURES
        )
        self.cache[key] = fitness
        self.unique_evaluations += 1
        return fitness


@dataclass
class GARunResult:
    method: str
    seed: int
    best_mask: np.ndarray
    best_fitness: float
    requests: int
    unique_evaluations: int
    runtime: float
    best_so_far: list[float]


def mask_key(mask: np.ndarray) -> tuple[int, ...]:
    return tuple(mask.tolist())


def mask_is_better(
    candidate: np.ndarray,
    candidate_fitness: float,
    incumbent: np.ndarray,
    incumbent_fitness: float,
) -> bool:
    candidate_k = int(candidate.sum())
    incumbent_k = int(incumbent.sum())
    return (
        candidate_fitness,
        candidate_k,
        mask_key(candidate),
    ) < (
        incumbent_fitness,
        incumbent_k,
        mask_key(incumbent),
    )


def repair_empty(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mask = mask.copy()
    if mask.sum() == 0:
        mask[rng.integers(0, N_FEATURES)] = 1
    return mask


def mixed_initial_population(
    population_size: int,
    relevance: np.ndarray,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    population = []
    weights = 0.05 + relevance
    for _ in range(population_size):
        k = int(rng.integers(5, 31))
        if rng.random() < 0.75:
            chosen = rng.choice(
                N_FEATURES, size=k, replace=False, p=weights / weights.sum()
            )
        else:
            chosen = rng.choice(N_FEATURES, size=k, replace=False)
        mask = np.zeros(N_FEATURES, dtype=np.int8)
        mask[chosen] = 1
        population.append(mask)
    return population


def uniform_initial_population(
    population_size: int, rng: np.random.Generator
) -> list[np.ndarray]:
    population = []
    for _ in range(population_size):
        k = int(rng.integers(5, 31))
        chosen = rng.choice(N_FEATURES, size=k, replace=False)
        mask = np.zeros(N_FEATURES, dtype=np.int8)
        mask[chosen] = 1
        population.append(mask)
    return population


def tournament(
    population: Sequence[np.ndarray],
    fitnesses: dict[tuple[int, ...], float],
    rng: np.random.Generator,
) -> np.ndarray:
    indices = rng.choice(len(population), size=3, replace=False)
    candidates = [population[int(i)] for i in indices]

    winner = candidates[0]
    winner_fitness = fitnesses[mask_key(winner)]
    for candidate in candidates[1:]:
        candidate_fitness = fitnesses[mask_key(candidate)]
        if mask_is_better(
            candidate, candidate_fitness, winner, winner_fitness
        ):
            winner = candidate
            winner_fitness = candidate_fitness
    return winner.copy()


def uniform_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    exchange = rng.random(N_FEATURES) < 0.5
    return np.where(exchange, parent_a, parent_b).astype(np.int8)


def random_bit_flip(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    child = mask.copy()
    bit = int(rng.integers(0, N_FEATURES))
    child[bit] = 1 - child[bit]
    return child


def redundancy_for_mask(mask: np.ndarray, redundancy: np.ndarray) -> np.ndarray:
    selected = np.flatnonzero(mask)
    maxima = np.zeros(N_FEATURES, dtype=np.float64)
    for i in range(N_FEATURES):
        others = selected[selected != i]
        if others.size:
            maxima[i] = np.max(redundancy[i, others])
    return maxima


def guided_bit_flip(
    mask: np.ndarray,
    relevance: np.ndarray,
    redundancy: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    child = mask.copy()
    k = int(child.sum())
    if rng.random() < 0.30:
        return random_bit_flip(child, rng)

    possible_add = k < N_FEATURES
    possible_remove = k > 1
    if possible_add and possible_remove:
        operation = "add" if rng.random() < 0.5 else "remove"
    elif possible_add:
        operation = "add"
    else:
        operation = "remove"

    if operation == "add":
        eligible = np.flatnonzero(child == 0)
        maxima = redundancy_for_mask(child, redundancy)
        weights = (0.05 + relevance[eligible]) * (
            1.0 - 0.7 * maxima[eligible]
        )
    else:
        eligible = np.flatnonzero(child == 1)
        maxima = redundancy_for_mask(child, redundancy)
        weights = (0.05 + 1.0 - relevance[eligible]) * (
            1.0 + maxima[eligible]
        )

    weights = np.maximum(weights, 1e-12)
    chosen = int(rng.choice(eligible, p=weights / weights.sum()))
    child[chosen] = 1 if operation == "add" else 0
    return child


def run_ga(
    evaluator: FitnessEvaluator,
    population_size: int,
    budget: int,
    seed: int,
    method: str,
    relevance: np.ndarray | None = None,
    redundancy: np.ndarray | None = None,
) -> GARunResult:
    rng = np.random.default_rng(seed)
    started = time.perf_counter()

    if method == "CG-GA":
        if relevance is None or redundancy is None:
            raise ValueError("CG-GA requires relevance and redundancy arrays.")
        population = mixed_initial_population(
            population_size, relevance, rng
        )
    elif method == "Simple GA":
        population = uniform_initial_population(population_size, rng)
    else:
        raise ValueError(f"Unknown method: {method}")

    fitnesses = {}
    best_mask = population[0].copy()
    best_fitness = evaluator.evaluate(best_mask)
    fitnesses[mask_key(best_mask)] = best_fitness
    best_so_far = [best_fitness]

    for mask in population[1:]:
        fitness = evaluator.evaluate(mask)
        fitnesses[mask_key(mask)] = fitness
        if mask_is_better(mask, fitness, best_mask, best_fitness):
            best_mask = mask.copy()
            best_fitness = fitness
        best_so_far.append(best_fitness)

    while evaluator.requests < budget:
        next_population = [best_mask.copy()]

        while (
            len(next_population) < population_size
            and evaluator.requests < budget
        ):
            parent_a = tournament(population, fitnesses, rng)
            parent_b = tournament(population, fitnesses, rng)

            if rng.random() < 0.90:
                child = uniform_crossover(parent_a, parent_b, rng)
            else:
                child = parent_a.copy()

            child = repair_empty(child, rng)
            if rng.random() < 0.80:
                if method == "CG-GA":
                    child = guided_bit_flip(
                        child, relevance, redundancy, rng
                    )
                else:
                    child = random_bit_flip(child, rng)
            child = repair_empty(child, rng)

            child_fitness = evaluator.evaluate(child)
            fitnesses[mask_key(child)] = child_fitness
            if mask_is_better(child, child_fitness, best_mask, best_fitness):
                best_mask = child.copy()
                best_fitness = child_fitness
            best_so_far.append(best_fitness)
            next_population.append(child)

        population = next_population

    return GARunResult(
        method=method,
        seed=seed,
        best_mask=best_mask,
        best_fitness=best_fitness,
        requests=evaluator.requests,
        unique_evaluations=evaluator.unique_evaluations,
        runtime=time.perf_counter() - started,
        best_so_far=best_so_far,
    )


def evaluate_test_mask(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    selected = np.flatnonzero(mask)
    model = LinearRegression()
    model.fit(X_dev[:, selected], y_dev)
    pred = model.predict(X_test[:, selected])
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)
    return float(rmse), float(r2)


def load_data(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_csv(csv_path)
    missing = [col for col in FEATURE_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    if "Target" not in data.columns:
        raise ValueError("Missing Target column.")
    if data[FEATURE_COLUMNS + ["Target"]].isna().any().any():
        raise ValueError("The dataset contains missing values.")

    X = data[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = data["Target"].to_numpy(dtype=np.float64)
    return X, y


def save_best_so_far_plot(
    results: Iterable[GARunResult], output_path: str
) -> None:
    grouped: dict[str, list[list[float]]] = {}
    for result in results:
        grouped.setdefault(result.method, []).append(result.best_so_far)

    plt.figure(figsize=(8, 5))
    for method, histories in grouped.items():
        max_len = max(len(history) for history in histories)
        padded = np.full((len(histories), max_len), np.nan)
        for i, history in enumerate(histories):
            padded[i, : len(history)] = history
        mean = np.nanmean(padded, axis=0)
        plt.plot(range(1, len(mean) + 1), mean, label=method)

    plt.xlabel("Cumulative candidate evaluation requests")
    plt.ylabel("Best-so-far fitness J")
    plt.title("Best-so-far fitness")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Correlation-Guided Genetic Algorithm for feature selection."
    )
    parser.add_argument(
        "--csv",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "industrial_dataset (1).csv",
        ),
    )
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--penalty", type=float, default=0.10)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--simple-ga", action="store_true")
    parser.add_argument(
        "--output-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
    )
    args = parser.parse_args()

    X, y = load_data(args.csv)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        shuffle=True,
    )

    folds = list(
        KFold(n_splits=5, shuffle=True, random_state=42).split(X_dev)
    )

    all_fold_rmses = []
    for train_idx, valid_idx in folds:
        model = LinearRegression()
        model.fit(X_dev[train_idx], y_dev[train_idx])
        pred = model.predict(X_dev[valid_idx])
        all_fold_rmses.append(
            float(np.sqrt(mean_squared_error(y_dev[valid_idx], pred)))
        )
    rmse_all = float(np.mean(all_fold_rmses))

    relevance = np.array(
        [
            abs(float(np.corrcoef(X_dev[:, i], y_dev)[0, 1]))
            if np.std(X_dev[:, i]) > 0
            else 0.0
            for i in range(N_FEATURES)
        ]
    )
    redundancy = np.abs(np.corrcoef(X_dev, rowvar=False))
    redundancy = np.nan_to_num(redundancy, nan=0.0)
    np.fill_diagonal(redundancy, 0.0)

    methods = ["CG-GA"]
    if args.simple_ga:
        methods.append("Simple GA")

    results = []
    os.makedirs(args.output_dir, exist_ok=True)

    for method in methods:
        for run_number, seed in enumerate(
            range(100, 100 + args.runs)
        ):
            evaluator = FitnessEvaluator(
                X=X_dev,
                y=y_dev,
                folds=folds,
                feature_penalty=args.penalty,
                rmse_all=rmse_all,
                cache={},
            )
            result = run_ga(
                evaluator=evaluator,
                population_size=args.population,
                budget=args.budget,
                seed=seed,
                method=method,
                relevance=relevance if method == "CG-GA" else None,
                redundancy=redundancy if method == "CG-GA" else None,
            )
            results.append(result)
            print(
                f"{method} run {run_number + 1}/{args.runs}, seed={seed}: "
                f"J={result.best_fitness:.6f}, "
                f"features={int(result.best_mask.sum())}"
            )

    summary_rows = []
    mask_rows = []
    for method in methods:
        method_results = [
            result for result in results if result.method == method
        ]
        test_metrics = [
            evaluate_test_mask(
                X_dev, y_dev, X_test, y_test, result.best_mask
            )
            for result in method_results
        ]
        test_rmse = [metric[0] for metric in test_metrics]
        test_r2 = [metric[1] for metric in test_metrics]

        summary_rows.append(
            {
                "Method": method,
                "Test RMSE mean": np.mean(test_rmse),
                "Test RMSE std": np.std(test_rmse, ddof=1)
                if len(test_rmse) > 1 else 0.0,
                "Test R2 mean": np.mean(test_r2),
                "Test R2 std": np.std(test_r2, ddof=1)
                if len(test_r2) > 1 else 0.0,
                "Features mean": np.mean(
                    [int(result.best_mask.sum()) for result in method_results]
                ),
                "Features std": np.std(
                    [int(result.best_mask.sum()) for result in method_results],
                    ddof=1,
                ) if len(method_results) > 1 else 0.0,
                "Final J mean": np.mean(
                    [result.best_fitness for result in method_results]
                ),
                "Final J std": np.std(
                    [result.best_fitness for result in method_results],
                    ddof=1,
                ) if len(method_results) > 1 else 0.0,
                "Runtime mean seconds": np.mean(
                    [result.runtime for result in method_results]
                ),
                "Unique evaluations mean": np.mean(
                    [result.unique_evaluations for result in method_results]
                ),
            }
        )

        for result in method_results:
            test_rmse_value, test_r2_value = evaluate_test_mask(
                X_dev, y_dev, X_test, y_test, result.best_mask
            )
            mask_rows.append(
                {
                    "Method": method,
                    "Seed": result.seed,
                    "Final J": result.best_fitness,
                    "Features": int(result.best_mask.sum()),
                    "Test RMSE": test_rmse_value,
                    "Test R2": test_r2_value,
                    "Requests": result.requests,
                    "Unique evaluations": result.unique_evaluations,
                    "Runtime seconds": result.runtime,
                    "Mask": "".join(
                        str(int(bit)) for bit in result.best_mask
                    ),
                }
            )

    all_mask = np.ones(N_FEATURES, dtype=np.int8)
    all_test_rmse, all_test_r2 = evaluate_test_mask(
        X_dev, y_dev, X_test, y_test, all_mask
    )
    summary_rows.append(
        {
            "Method": "All features",
            "Test RMSE mean": all_test_rmse,
            "Test RMSE std": 0.0,
            "Test R2 mean": all_test_r2,
            "Test R2 std": 0.0,
            "Features mean": 50.0,
            "Features std": 0.0,
            "Final J mean": 1.0 + args.penalty,
            "Final J std": 0.0,
            "Runtime mean seconds": 0.0,
            "Unique evaluations mean": 1.0,
        }
    )

    summary = pd.DataFrame(summary_rows)
    run_details = pd.DataFrame(mask_rows)
    convergence_rows = []
    for result in results:
        for request, fitness in enumerate(result.best_so_far, start=1):
            convergence_rows.append(
                {
                    "Method": result.method,
                    "Seed": result.seed,
                    "CandidateRequest": request,
                    "BestSoFarJ": fitness,
                }
            )
    convergence = pd.DataFrame(convergence_rows)

    summary_path = os.path.join(args.output_dir, "ga_summary.csv")
    runs_path = os.path.join(args.output_dir, "ga_run_details.csv")
    convergence_path = os.path.join(
        args.output_dir, "cg_ga_convergence_history.csv"
    )
    plot_path = os.path.join(args.output_dir, "ga_best_so_far.png")

    summary.to_csv(summary_path, index=False)
    run_details.to_csv(runs_path, index=False)
    convergence.to_csv(convergence_path, index=False)
    save_best_so_far_plot(results, plot_path)

    print("\nDevelopment RMSE with all features:", f"{rmse_all:.6f}")
    print(
        "Held-out all-feature baseline:",
        f"RMSE={all_test_rmse:.6f}, R2={all_test_r2:.6f}",
    )
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nSaved {summary_path}")
    print(f"Saved {runs_path}")
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
