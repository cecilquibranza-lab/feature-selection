from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from engine import FEATURE_COLUMNS, load_data


def create_dataset_analysis(csv_path: Path):
    load_data(csv_path)
    source = pd.read_csv(csv_path)
    source.columns = [
        str(column).strip() or f"Unnamed: {index}"
        for index, column in enumerate(source.columns)
    ]
    if "Target" not in source.columns:
        raise ValueError("Missing Target column.")
    missing_features = [name for name in FEATURE_COLUMNS if name not in source.columns]
    if missing_features:
        raise ValueError(f"Missing feature columns: {missing_features}")

    indices = np.arange(len(source))
    development_indices, test_indices = train_test_split(
        indices, test_size=0.20, random_state=42, shuffle=True
    )
    frames = {
        "full": source,
        "development": source.iloc[development_indices].reset_index(drop=True),
    }

    @lru_cache(maxsize=2)
    def analysis(partition: str) -> dict:
        if partition not in frames:
            raise ValueError("Partition must be 'full' or 'development'.")
        frame = frames[partition]
        features = frame[FEATURE_COLUMNS].astype(np.float64)
        target = frame["Target"].astype(np.float64)
        signed_correlations = features.corr().fillna(0.0).to_numpy()
        target_correlations = features.apply(
            lambda column: column.corr(target)
        ).fillna(0.0)
        feature_results = []

        for index, name in enumerate(FEATURE_COLUMNS):
            values = features[name].to_numpy()
            mean = float(np.mean(values))
            standard_deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            minimum = float(np.min(values))
            maximum = float(np.max(values))
            if minimum == maximum:
                minimum -= 0.5
                maximum += 0.5
            histogram_density, histogram_edges = np.histogram(
                values, bins=28, range=(minimum, maximum), density=True
            )
            grid = np.linspace(minimum, maximum, 64)
            if standard_deviation > 0:
                gaussian_density = (
                    np.exp(-0.5 * ((grid - mean) / standard_deviation) ** 2)
                    / (standard_deviation * np.sqrt(2 * np.pi))
                )
                bandwidth = 1.06 * standard_deviation * len(values) ** (-0.2)
                scaled = (grid[:, None] - values[None, :]) / bandwidth
                kde_density = np.exp(-0.5 * scaled**2).mean(axis=1) / (
                    bandwidth * np.sqrt(2 * np.pi)
                )
            else:
                gaussian_density = np.zeros_like(grid)
                kde_density = np.zeros_like(grid)
            signed_target_correlation = float(target_correlations.iloc[index])

            feature_results.append(
                {
                    "name": name,
                    "mean": mean,
                    "median": float(np.median(values)),
                    "variance": float(np.var(values, ddof=1)) if len(values) > 1 else 0.0,
                    "standard_deviation": standard_deviation,
                    "minimum": float(np.min(values)),
                    "maximum": float(np.max(values)),
                    "q1": float(np.quantile(values, 0.25)),
                    "q3": float(np.quantile(values, 0.75)),
                    "skewness": float(features[name].skew()),
                    "kurtosis": float(features[name].kurt()),
                    "missing_values": int(frame[name].isna().sum()),
                    "target_correlation": signed_target_correlation,
                    "absolute_target_correlation": abs(signed_target_correlation),
                    "histogram": {
                        "edges": histogram_edges.tolist(),
                        "density": histogram_density.tolist(),
                    },
                    "curve_x": grid.tolist(),
                    "gaussian_density": gaussian_density.tolist(),
                    "kde_density": kde_density.tolist(),
                }
            )

        ranking = sorted(
            feature_results,
            key=lambda item: item["absolute_target_correlation"],
            reverse=True,
        )
        return {
            "partition": partition,
            "records": len(frame),
            "features": feature_results,
            "correlation_matrix": signed_correlations.tolist(),
            "target_ranking": [
                {
                    "name": item["name"],
                    "signed_correlation": item["target_correlation"],
                    "absolute_correlation": item["absolute_target_correlation"],
                }
                for item in ranking
            ],
        }

    def feature_detail(partition: str, feature_name: str) -> dict:
        result = analysis(partition)
        if feature_name not in FEATURE_COLUMNS:
            raise KeyError(feature_name)
        frame = frames[partition]
        selected = frame[FEATURE_COLUMNS].astype(np.float64)
        values = selected[feature_name]
        target = frame["Target"].astype(np.float64)
        correlations = selected.corrwith(values).fillna(0.0)
        related = [
            {"name": name, "correlation": float(correlations[name])}
            for name in FEATURE_COLUMNS
            if name != feature_name
        ]
        related.sort(key=lambda item: abs(item["correlation"]), reverse=True)
        slope, intercept = np.polyfit(values.to_numpy(), target.to_numpy(), 1)
        return {
            "partition": partition,
            "feature": next(
                item for item in result["features"] if item["name"] == feature_name
            ),
            "observations": values.tolist(),
            "target": target.tolist(),
            "trendline": {
                "slope": float(slope),
                "intercept": float(intercept),
            },
            "most_correlated_features": related[:5],
        }

    def overview() -> dict:
        return {
            "filename": csv_path.name,
            "records": int(len(source)),
            "input_features": len(FEATURE_COLUMNS),
            "target": "Target",
            "missing_values": int(source.isna().sum().sum()),
            "feature_missing_values": {
                name: int(source[name].isna().sum()) for name in FEATURE_COLUMNS
            },
            "development_records": int(len(development_indices)),
            "test_records": int(len(test_indices)),
            "columns": source.columns.tolist(),
        }

    def records(search: str, sort: str, order: str, page: int, page_size: int) -> dict:
        if sort not in source.columns:
            raise ValueError(f"Unknown sort column: {sort}")
        frame = source
        if search:
            search_lower = search.casefold()
            matching = frame.astype(str).apply(
                lambda column: column.str.casefold().str.contains(
                    search_lower, regex=False, na=False
                )
            )
            frame = frame.loc[matching.any(axis=1)]
        frame = frame.sort_values(
            by=sort, ascending=order == "asc", kind="mergesort"
        )
        total = len(frame)
        start = (page - 1) * page_size
        rows = frame.iloc[start : start + page_size]
        normalized_rows = [
            {
                key: None if pd.isna(value) else value.item() if hasattr(value, "item") else value
                for key, value in row.items()
            }
            for row in rows.to_dict(orient="records")
        ]
        return {
            "columns": source.columns.tolist(),
            "rows": normalized_rows,
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    def csv_text() -> str:
        return source.to_csv(index=False)

    return overview, analysis, feature_detail, records, csv_text
