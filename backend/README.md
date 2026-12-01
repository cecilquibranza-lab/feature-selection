# Python GA backend

This service runs the supplied NumPy/scikit-learn implementations. The UI does
not calculate fitness and never substitutes demo values when this service is
offline.

## Run locally

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Then open the Next.js app. It connects to `http://localhost:8000` by default.
For another public endpoint, set `NEXT_PUBLIC_GA_API_URL` before starting or
publishing the frontend.

`GA_DATASET_PATH` can point to another CSV with `Feature1` through `Feature50`
and `Target`. The bundled source is the supplied `industrial_dataset (1).csv`; its feature
and target values are read directly, and whitespace in CSV headers is
normalized before feature lookup.

## Verify against the supplied CLIs

Untouched copies of both supplied scripts are kept in `original/`. With the
environment above active:

```bash
python verify_parity.py
```

This runs seed 100 and budget 2,000 and fails on any discrepancy in the final
chromosome, objective value, selected count, request count, or full
best-so-far convergence history. Use `--budget 200` for a faster smoke check.

## Protocol

- `GET /health` checks connectivity and dataset dimensions.
- `POST /experiments` starts one or both algorithms.
- `GET /experiments/{id}/events` streams real evaluation states using SSE.
- `POST /experiments/{id}/pause|resume|step|step-generation|stop` controls execution.
- `GET /experiments/{id}` returns completed results for JSON/CSV export.
- `GET /dataset/overview` returns dataset dimensions, missing-value counts, and
  the seeded development/test split.
- `GET /dataset/analysis?partition=development|full` returns feature
  distributions, density curves, Pearson correlations, and target relevance
  rankings. The descriptive analysis is cached per partition.
- `GET /dataset/features/{Feature1..Feature50}?partition=development|full`
  returns expanded statistics, feature/target observations, a linear trend, and
  the most correlated other features.
- `GET /dataset/records` supports searchable, sortable, paginated raw records;
  `GET /dataset/export.csv` downloads the source CSV.

The Dataset tab excludes the CSV's `Unnamed: 0` index column from all
feature-analysis calculations. Its algorithm-related default is the
development partition; the feature-selection algorithms continue to use only
the existing development data and never use held-out test values for
optimization.

Experiments accept configurable `tournament_size`, `crossover_probability`,
and `mutation_probability`. `seed_count` runs consecutive seeds starting at
`seed` (1–20, default 10). Progress arrays and final metrics are averaged across
the requested seeds; feature and population maps show per-feature selection
frequency averaged at matching evaluation requests.

Pausing and visualization playback do not consume random numbers. A step grants
exactly one candidate evaluation to each targeted paused algorithm;
`step-generation` grants one normal post-elitism generation.
