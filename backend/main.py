from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from dataset_analysis import create_dataset_analysis
from engine import ExperimentConfig, prepare_data, run_algorithm

ROOT = Path(__file__).resolve().parent
DATASET = Path(
    os.environ.get(
        "GA_DATASET_PATH", ROOT / "data" / "industrial_dataset (1).csv"
    )
)
DATA = prepare_data(DATASET)
dataset_overview, dataset_analysis, dataset_feature_detail, dataset_records, dataset_csv = (
    create_dataset_analysis(DATASET)
)

app = FastAPI(title="GA Evolution Engine", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConfigPayload(BaseModel):
    population_size: int = Field(40, ge=4, le=200)
    budget: int = Field(2000, ge=40, le=100000)
    feature_penalty: float = Field(0.10, ge=0, le=10)
    seed: int = Field(100, ge=0)
    seed_count: int = Field(10, ge=1, le=20)
    threshold: float = 1.05
    tournament_size: int = Field(3, ge=2, le=200)
    crossover_probability: float = Field(0.90, ge=0, le=1)
    mutation_probability: float = Field(0.80, ge=0, le=1)

    @model_validator(mode="after")
    def validate_tournament_size(self):
        if self.tournament_size > self.population_size:
            raise ValueError("Tournament size cannot exceed population size.")
        return self


class CreatePayload(BaseModel):
    algorithms: list[str] = ["simple", "cg-ga"]
    config: ConfigPayload = ConfigPayload()


class Experiment:
    def __init__(
        self, algorithms: list[str], config: ExperimentConfig, seed_count: int
    ):
        self.id = str(uuid.uuid4())
        self.algorithms = algorithms
        self.config = config
        self.seed_count = seed_count
        self.seed_values = list(range(config.seed, config.seed + seed_count))
        self.messages: queue.Queue[dict] = queue.Queue()
        self.gates = {name: threading.Event() for name in algorithms}
        self.stops = {name: threading.Event() for name in algorithms}
        self.steps = {name: 0 for name in algorithms}
        self.locks = {name: threading.Lock() for name in algorithms}
        self.results: dict[str, dict] = {}
        self.threads: dict[str, threading.Thread] = {}

    def consume_step(self, algorithm: str) -> bool:
        with self.locks[algorithm]:
            if self.steps[algorithm] > 0:
                self.steps[algorithm] -= 1
                return True
        return False

    def emit(self, message: dict) -> None:
        self.messages.put(message)
        if message.get("type") == "result":
            self.results[message["algorithm"]] = message

    def start(self) -> None:
        for algorithm in self.algorithms:
            self.gates[algorithm].set()
            thread = threading.Thread(
                target=self.run_seed_group,
                args=(algorithm,),
                daemon=True,
                name=f"ga-{algorithm}-seeds-{self.id}",
            )
            self.threads[algorithm] = thread
            thread.start()

    @staticmethod
    def average_progress(records: list[dict], seed_values: list[int]) -> dict:
        first = records[0]
        averaged = dict(first)
        vector_fields = (
            "best_chromosome",
            "current_offspring",
            "selection_frequencies",
            "relevance",
            "redundancy",
            "addition_weights",
            "removal_weights",
            "mutation_probabilities",
        )
        scalar_fields = (
            "best_fitness",
            "current_fitness",
            "mean_fitness",
            "selected_count",
            "current_cv_rmse",
            "population_diversity",
            "elapsed_seconds",
            "unique_evaluations",
            "cache_hits",
        )
        for field in vector_fields:
            averaged[field] = np.mean(
                np.asarray([record[field] for record in records], dtype=float),
                axis=0,
            ).tolist()
        for field in scalar_fields:
            values = [record[field] for record in records]
            finite_values = [value for value in values if value is not None]
            averaged[field] = (
                float(np.mean(finite_values)) if finite_values else None
            )
        population_arrays = [
            np.asarray(record["population"], dtype=float) for record in records
        ]
        averaged["population"] = np.mean(population_arrays, axis=0).tolist()
        fitness_rows = [record["population_fitnesses"] for record in records]
        averaged["population_fitnesses"] = [
            float(np.mean(values))
            if (values := [
                row[index] for row in fitness_rows if row[index] is not None
            ])
            else None
            for index in range(len(first["population_fitnesses"]))
        ]
        averaged["mutation_event"] = None
        mutations = [record.get("mutation_event") for record in records]
        averaged["mutation_summary"] = {
            "guided_fraction": sum(
                event is not None and event["type"] == "guided"
                for event in mutations
            )
            / len(records),
            "random_fraction": sum(
                event is not None and event["type"] == "random"
                for event in mutations
            )
            / len(records),
        }
        averaged["seed_count"] = len(seed_values)
        averaged["seed_values"] = seed_values
        averaged["history_point"] = {
            "requests": first["history_point"]["requests"],
            "best_fitness": averaged["best_fitness"],
            "selected_count": averaged["selected_count"],
            "diversity": averaged["population_diversity"],
        }
        return averaged

    @staticmethod
    def average_results(results: list[dict], seed_values: list[int]) -> dict:
        results = sorted(results, key=lambda result: result["_seed"])
        if len(results) != len(seed_values) or any(
            result.get("status") != "finished" for result in results
        ):
            return {
                "type": "stopped",
                "status": "stopped",
                "completed_seeds": sum(
                    result.get("status") == "finished" for result in results
                ),
                "seed_count": len(seed_values),
                "seed_values": seed_values,
            }

        averaged = dict(results[0])
        averaged.pop("_seed", None)
        for field in (
            "best_chromosome",
            "best_fitness",
            "best_cv_rmse",
            "test_rmse",
            "test_r2",
            "selected_count",
            "requests",
            "unique_evaluations",
            "cache_hits",
            "runtime_seconds",
        ):
            if field == "best_chromosome":
                averaged[field] = np.mean(
                    np.asarray(
                        [result[field] for result in results], dtype=float
                    ),
                    axis=0,
                ).tolist()
            elif field == "requests":
                averaged[field] = results[0][field]
            else:
                averaged[field] = float(
                    np.mean([result[field] for result in results])
                )
        averaged["type"] = "result"
        averaged["status"] = "finished"
        averaged["seed_count"] = len(seed_values)
        averaged["seed_values"] = seed_values
        averaged["seed_results"] = [
            {
                "seed": seed,
                "best_fitness": result["best_fitness"],
                "test_rmse": result["test_rmse"],
                "test_r2": result["test_r2"],
                "selected_count": result["selected_count"],
                "unique_evaluations": result["unique_evaluations"],
                "cache_hits": result["cache_hits"],
                "runtime_seconds": result["runtime_seconds"],
            }
            for seed, result in zip(seed_values, results)
        ]
        histories = [result["history"] for result in results]
        averaged["history"] = [
            {
                "requests": histories[0][index]["requests"],
                "best_fitness": float(
                    np.mean([history[index]["best_fitness"] for history in histories])
                ),
                "selected_count": float(
                    np.mean([history[index]["selected_count"] for history in histories])
                ),
                "diversity": float(
                    np.mean([history[index]["diversity"] for history in histories])
                ),
            }
            for index in range(len(histories[0]))
        ]
        return averaged

    def run_seed_group(self, algorithm: str) -> None:
        records: list[dict] = []
        record_lock = threading.Lock()
        errors: list[str] = []

        def publish_average() -> None:
            with record_lock:
                batch = records[:]
                records.clear()
            self.emit(self.average_progress(batch, self.seed_values))

        barrier = threading.Barrier(len(self.seed_values), action=publish_average)
        results: list[dict] = []
        results_lock = threading.Lock()

        def run_seed(seed: int) -> None:
            def observe(message: dict) -> None:
                if message.get("type") == "result":
                    return
                with record_lock:
                    records.append(message)
                barrier.wait()

            try:
                result = run_algorithm(
                    algorithm,
                    DATA,
                    replace(self.config, seed=seed),
                    observe,
                    self.gates[algorithm],
                    self.stops[algorithm],
                    lambda: self.consume_step(algorithm),
                )
                result["_seed"] = seed
                with results_lock:
                    results.append(result)
            except Exception as error:
                with results_lock:
                    errors.append(f"{type(error).__name__}: {error}")
                barrier.abort()

        seed_threads = [
            threading.Thread(
                target=run_seed,
                args=(seed,),
                daemon=True,
                name=f"ga-{algorithm}-{seed}-{self.id}",
            )
            for seed in self.seed_values
        ]
        for thread in seed_threads:
            thread.start()
        for thread in seed_threads:
            thread.join()
        if errors:
            self.emit(
                {
                    "type": "error",
                    "algorithm": algorithm,
                    "detail": errors[0],
                }
            )
            return
        aggregate = self.average_results(results, self.seed_values)
        aggregate["algorithm"] = algorithm
        self.emit(aggregate)

    def control(self, action: str, algorithm: str | None) -> None:
        names = [algorithm] if algorithm else self.algorithms
        for name in names:
            if name not in self.algorithms:
                raise HTTPException(404, f"Algorithm {name!r} is not in this experiment")
            if action == "pause":
                self.gates[name].clear()
            elif action == "resume":
                self.gates[name].set()
            elif action in {"step", "step-generation"}:
                self.gates[name].clear()
                with self.locks[name]:
                    self.steps[name] += self.seed_count * (
                        1
                        if action == "step"
                        else self.config.population_size - 1
                    )
            elif action == "stop":
                self.stops[name].set()
                self.gates[name].set()
            else:
                raise HTTPException(400, f"Unknown action: {action}")
        self.emit({"type": "control", "action": action, "algorithm": algorithm})


EXPERIMENTS: dict[str, Experiment] = {}


def get_experiment(experiment_id: str) -> Experiment:
    experiment = EXPERIMENTS.get(experiment_id)
    if not experiment:
        raise HTTPException(404, "Experiment not found")
    return experiment


@app.get("/health")
def health() -> dict:
    return {
        "status": "connected",
        "dataset": DATASET.name,
        "features": 50,
        "development_rows": len(DATA.X_dev),
        "test_rows": len(DATA.X_test),
    }


@app.get("/dataset/overview")
def get_dataset_overview() -> dict:
    return dataset_overview()


@app.get("/dataset/analysis")
def get_dataset_analysis(partition: str = "development") -> dict:
    try:
        return dataset_analysis(partition)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.get("/dataset/features/{feature_name}")
def get_dataset_feature(
    feature_name: str, partition: str = "development"
) -> dict:
    try:
        return dataset_feature_detail(partition, feature_name)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except KeyError as error:
        raise HTTPException(404, "Feature not found") from error


@app.get("/dataset/records")
def get_dataset_records(
    search: str = "",
    sort: str = "Feature1",
    order: str = "asc",
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
) -> dict:
    if order not in {"asc", "desc"}:
        raise HTTPException(422, "Order must be 'asc' or 'desc'.")
    try:
        return dataset_records(search, sort, order, page, page_size)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.get("/dataset/export.csv")
def export_dataset_csv() -> Response:
    return Response(
        content=dataset_csv(),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{DATASET.name}"'
        },
    )


@app.post("/experiments")
def create_experiment(payload: CreatePayload) -> dict:
    algorithms = list(dict.fromkeys(payload.algorithms))
    if not algorithms or any(name not in {"simple", "cg-ga"} for name in algorithms):
        raise HTTPException(422, "Algorithms must contain simple and/or cg-ga")
    experiment = Experiment(
        algorithms=algorithms,
        config=ExperimentConfig(
            **payload.config.model_dump(exclude={"seed_count"})
        ),
        seed_count=payload.config.seed_count,
    )
    EXPERIMENTS[experiment.id] = experiment
    experiment.start()
    return {
        "id": experiment.id,
        "algorithms": algorithms,
        "config": asdict(experiment.config),
        "seed_count": experiment.seed_count,
        "seed_values": experiment.seed_values,
    }


@app.post("/experiments/{experiment_id}/{action}")
def control_experiment(
    experiment_id: str, action: str, algorithm: str | None = None
) -> dict:
    experiment = get_experiment(experiment_id)
    experiment.control(action, algorithm)
    return {"ok": True, "action": action, "algorithm": algorithm}


@app.get("/experiments/{experiment_id}")
def experiment_status(experiment_id: str) -> dict:
    experiment = get_experiment(experiment_id)
    return {
        "id": experiment.id,
        "algorithms": experiment.algorithms,
        "results": experiment.results,
    }


@app.get("/experiments/{experiment_id}/events")
async def experiment_events(experiment_id: str) -> StreamingResponse:
    experiment = get_experiment(experiment_id)

    async def stream():
        while True:
            try:
                message = await asyncio.to_thread(experiment.messages.get, True, 15)
                yield f"data: {json.dumps(message, separators=(',', ':'))}\n\n"
            except queue.Empty:
                yield ": keep-alive\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
