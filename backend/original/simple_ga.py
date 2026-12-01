import argparse
import os
import time
from dataclasses import dataclass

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
    folds: list[tuple[np.ndarray, np.ndarray]]
    rmse_all: float
    feature_penalty: float
    cache: dict
    requests: int = 0
    unique_evaluations: int = 0

    def evaluate(self, mask: np.ndarray) -> float:
        key = tuple(mask.tolist())
        self.requests += 1

        if key in self.cache:
            return self.cache[key]

        selected = np.flatnonzero(mask)
        fold_rmses = []

        for train_idx, valid_idx in self.folds:
            model = LinearRegression()
            model.fit(self.X[np.ix_(train_idx, selected)], self.y[train_idx])
            pred = model.predict(self.X[np.ix_(valid_idx, selected)])
            fold_rmses.append(
                float(np.sqrt(mean_squared_error(self.y[valid_idx], pred)))
            )

        cv_rmse = float(np.mean(fold_rmses))
        fitness = (
            cv_rmse / self.rmse_all
            + self.feature_penalty * selected.size / N_FEATURES
        )

        self.cache[key] = fitness
        self.unique_evaluations += 1
        return fitness


@dataclass
class RunResult:
    seed: int
    best_mask: np.ndarray
    best_fitness: float
    requests: int
    unique_evaluations: int
    runtime: float
    test_rmse: float
    test_r2: float
    best_so_far: list[float]


def mask_key(mask: np.ndarray) -> tuple[int, ...]:
    return tuple(mask.tolist())


def is_better(
    candidate_mask: np.ndarray,
    candidate_fitness: float,
    incumbent_mask: np.ndarray,
    incumbent_fitness: float,
) -> bool:
    return (
        candidate_fitness,
        int(candidate_mask.sum()),
        mask_key(candidate_mask),
    ) < (
        incumbent_fitness,
        int(incumbent_mask.sum()),
        mask_key(incumbent_mask),
    )


def repair_empty(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mask = mask.copy()
    if mask.sum() == 0:
        mask[int(rng.integers(0, N_FEATURES))] = 1
    return mask


def initialize_population(
    population_size: int, rng: np.random.Generator
) -> list[np.ndarray]:
    population = []

    for _ in range(population_size):
        k = int(rng.integers(5, 31))
        selected = rng.choice(N_FEATURES, size=k, replace=False)
        mask = np.zeros(N_FEATURES, dtype=np.int8)
        mask[selected] = 1
        population.append(mask)

    return population


def tournament(
    population: list[np.ndarray],
    fitnesses: dict[tuple[int, ...], float],
    rng: np.random.Generator,
) -> np.ndarray:
    indices = rng.choice(len(population), size=3, replace=False)
    candidates = [population[int(i)] for i in indices]

    winner = candidates[0]
    winner_fitness = fitnesses[mask_key(winner)]

    for candidate in candidates[1:]:
        candidate_fitness = fitnesses[mask_key(candidate)]
        if is_better(
            candidate,
            candidate_fitness,
            winner,
            winner_fitness,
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


def random_mutation(
    mask: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    child = mask.copy()
    bit = int(rng.integers(0, N_FEATURES))
    child[bit] = 1 - child[bit]
    return child


def run_ga(
    evaluator: FitnessEvaluator,
    population_size: int,
    budget: int,
    seed: int,
) -> RunResult:
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    population = initialize_population(population_size, rng)
    fitnesses = {}

    best_mask = population[0].copy()
    best_fitness = evaluator.evaluate(best_mask)
    fitnesses[mask_key(best_mask)] = best_fitness
    best_so_far = [best_fitness]

    for mask in population[1:]:
        fitness = evaluator.evaluate(mask)
        fitnesses[mask_key(mask)] = fitness
        if is_better(mask, fitness, best_mask, best_fitness):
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
                child = random_mutation(child, rng)

            child = repair_empty(child, rng)
            child_fitness = evaluator.evaluate(child)
            fitnesses[mask_key(child)] = child_fitness

            if is_better(
                child,
                child_fitness,
                best_mask,
                best_fitness,
            ):
                best_mask = child.copy()
                best_fitness = child_fitness
            best_so_far.append(best_fitness)

            next_population.append(child)

        population = next_population

    runtime = time.perf_counter() - started
    return RunResult(
        seed=seed,
        best_mask=best_mask,
        best_fitness=best_fitness,
        requests=evaluator.requests,
        unique_evaluations=evaluator.unique_evaluations,
        runtime=runtime,
        test_rmse=0.0,
        test_r2=0.0,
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
    r2 = float(r2_score(y_test, pred))
    return rmse, r2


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


def save_plot(
    histories: list[list[float]],
    output_path: str,
) -> None:
    max_length = max(len(history) for history in histories)
    padded = np.full((len(histories), max_length), np.nan)
    for i, history in enumerate(histories):
        padded[i, : len(history)] = history

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, padded.shape[1] + 1),
        np.nanmean(padded, axis=0),
        label="Simple GA",
    )
    plt.xlabel("Cumulative candidate evaluation requests")
    plt.ylabel("Best-so-far fitness J")
    plt.title("Simple GA Best-so-far Fitness")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standard Simple GA for feature selection."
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

    results = []
    for run_number, seed in enumerate(range(100, 100 + args.runs)):
        evaluator = FitnessEvaluator(
            X=X_dev,
            y=y_dev,
            folds=folds,
            rmse_all=rmse_all,
            feature_penalty=args.penalty,
            cache={},
        )
        result = run_ga(
            evaluator=evaluator,
            population_size=args.population,
            budget=args.budget,
            seed=seed,
        )

        result.test_rmse, result.test_r2 = evaluate_test_mask(
            X_dev,
            y_dev,
            X_test,
            y_test,
            result.best_mask,
        )
        results.append(result)

        print(
            f"Simple GA run {run_number + 1}/{args.runs}, seed={seed}: "
            f"J={result.best_fitness:.6f}, "
            f"features={int(result.best_mask.sum())}"
        )

    summary_rows = [
        {
            "Method": "Simple GA",
            "Test RMSE mean": np.mean([r.test_rmse for r in results]),
            "Test RMSE std": np.std(
                [r.test_rmse for r in results], ddof=1
            ) if args.runs > 1 else 0.0,
            "Test R2 mean": np.mean([r.test_r2 for r in results]),
            "Test R2 std": np.std(
                [r.test_r2 for r in results], ddof=1
            ) if args.runs > 1 else 0.0,
            "Features mean": np.mean(
                [int(r.best_mask.sum()) for r in results]
            ),
            "Features std": np.std(
                [int(r.best_mask.sum()) for r in results], ddof=1
            ) if args.runs > 1 else 0.0,
            "Final J mean": np.mean(
                [r.best_fitness for r in results]
            ),
            "Final J std": np.std(
                [r.best_fitness for r in results], ddof=1
            ) if args.runs > 1 else 0.0,
            "Runtime mean seconds": np.mean(
                [r.runtime for r in results]
            ),
            "Unique evaluations mean": np.mean(
                [r.unique_evaluations for r in results]
            ),
        }
    ]

    all_mask = np.ones(N_FEATURES, dtype=np.int8)
    all_test_rmse, all_test_r2 = evaluate_test_mask(
        X_dev,
        y_dev,
        X_test,
        y_test,
        all_mask,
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

    run_rows = []
    for result in results:
        run_rows.append(
            {
                "Seed": result.seed,
                "Final J": result.best_fitness,
                "Features": int(result.best_mask.sum()),
                "Test RMSE": result.test_rmse,
                "Test R2": result.test_r2,
                "Requests": result.requests,
                "Unique evaluations": result.unique_evaluations,
                "Runtime seconds": result.runtime,
                "Mask": "".join(
                    str(int(bit)) for bit in result.best_mask
                ),
            }
        )

    convergence_rows = []
    for result in results:
        for request, fitness in enumerate(result.best_so_far, start=1):
            convergence_rows.append(
                {
                    "Method": "Simple GA",
                    "Seed": result.seed,
                    "CandidateRequest": request,
                    "BestSoFarJ": fitness,
                }
            )

    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(
        args.output_dir,
        "simple_ga_summary.csv",
    )
    runs_path = os.path.join(
        args.output_dir,
        "simple_ga_run_details.csv",
    )
    plot_path = os.path.join(
        args.output_dir,
        "simple_ga_best_so_far.png",
    )
    convergence_path = os.path.join(
        args.output_dir,
        "simple_ga_convergence_history.csv",
    )

    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(run_rows).to_csv(runs_path, index=False)
    pd.DataFrame(convergence_rows).to_csv(
        convergence_path,
        index=False,
    )
    save_plot(
        [result.best_so_far for result in results],
        plot_path,
    )

    print(
        "\nDevelopment RMSE with all features:",
        f"{rmse_all:.6f}",
    )
    print(
        "Held-out all-feature baseline:",
        f"RMSE={all_test_rmse:.6f}, R2={all_test_r2:.6f}",
    )
    print("\nSummary:")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved {summary_path}")
    print(f"Saved {runs_path}")
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
