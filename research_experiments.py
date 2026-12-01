"""Reproducible chronological comparison of load-forecasting models.

Example (UCI raw TXT):
  python research_experiments.py --data data/raw/household_power_consumption.txt

Smoke-test without an external dataset (results are synthetic, not research evidence):
  python research_experiments.py --demo-synthetic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from data_pipeline import load_hourly_load, make_one_step_features

FEATURE_COLUMNS = [
    "load_current_kw", "load_24h_ago_kw", "load_168h_ago_kw",
    "rolling_mean_24h_kw", "rolling_std_24h_kw", "hour", "day_of_week",
    "is_weekend", "month", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]


def make_demo_series(days: int = 420, seed: int = 42) -> pd.Series:
    """Create a clearly synthetic household-like hourly series for smoke tests."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=days * 24, freq="h")
    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()
    daily = 0.35 + 0.22 * np.exp(-0.5 * ((hour - 8) / 2.0) ** 2) + 0.42 * np.exp(-0.5 * ((hour - 20) / 2.8) ** 2)
    weekly = np.where(dow >= 5, 0.92, 1.0)
    seasonal = 0.06 * np.sin(2 * np.pi * np.arange(len(idx)) / (24 * 365))
    values = 1.15 * daily * weekly + seasonal + rng.normal(0, 0.045, len(idx))
    return pd.Series(np.maximum(values, 0.03), index=idx, name="load_kw")


def chronological_split(X: pd.DataFrame, y: pd.Series, train_fraction=0.70, validation_fraction=0.15):
    n = len(X)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))
    if train_end < 100 or validation_end - train_end < 24 or n - validation_end < 24:
        raise ValueError("Not enough rows for chronological train/validation/test partitions.")
    return (
        X.iloc[:train_end], y.iloc[:train_end],
        X.iloc[train_end:validation_end], y.iloc[train_end:validation_end],
        X.iloc[validation_end:], y.iloc[validation_end:],
    )


def calculate_metrics(actual, predicted) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    nonzero = np.abs(actual) > 1e-8
    mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100) if nonzero.any() else float("nan")
    return {
        "MAE_kW": float(mean_absolute_error(actual, predicted)),
        "RMSE_kW": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "MAPE_pct": mape,
    }


def build_models(random_state=42):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from xgboost import XGBRegressor
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=220, max_depth=16, min_samples_leaf=2,
            random_state=random_state, n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=350, max_depth=5, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
            objective="reg:squarederror", random_state=random_state,
            n_jobs=4, tree_method="hist",
        ),
    }


def run_experiment(hourly: pd.Series, output_dir: str | Path, data_label: str):
    from joblib import dump
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y = make_one_step_features(hourly)
    X = X[FEATURE_COLUMNS]
    X_train, y_train, X_val, y_val, X_test, y_test = chronological_split(X, y)

    models = build_models()
    comparison_rows = []
    prediction_frame = pd.DataFrame(index=y_test.index)
    prediction_frame["actual_kw"] = y_test

    # Transparent non-ML baselines: last observed hour and same hour previous day.
    baseline_features = {
        "Persistence (last hour)": "load_current_kw",
        "Seasonal naive (24h)": "load_24h_ago_kw",
    }
    for name, feature in baseline_features.items():
        val_pred = X_val[feature].to_numpy()
        test_pred = X_test[feature].to_numpy()
        prediction_frame[name] = test_pred
        comparison_rows.append({"Model": name, "Partition": "Validation", **calculate_metrics(y_val, val_pred)})
        comparison_rows.append({"Model": name, "Partition": "Test", **calculate_metrics(y_test, test_pred)})

    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model
        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)
        prediction_frame[name] = test_pred
        comparison_rows.append({"Model": name, "Partition": "Validation", **calculate_metrics(y_val, val_pred)})
        comparison_rows.append({"Model": name, "Partition": "Test", **calculate_metrics(y_test, test_pred)})
        dump(model, output_dir / (name.lower().replace(" ", "_") + ".joblib"))

    metrics = pd.DataFrame(comparison_rows)
    metrics.to_csv(output_dir / "model_comparison.csv", index=False)
    prediction_frame.to_csv(output_dir / "test_predictions.csv", index_label="timestamp")

    test_metrics = metrics[metrics["Partition"] == "Test"].sort_values("RMSE_kW")
    best = test_metrics.iloc[0].to_dict()
    summary = {
        "dataset": data_label,
        "target": "next-hour mean active power (kW)",
        "rows_after_feature_engineering": int(len(X)),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "train_period": [str(X_train.index.min()), str(X_train.index.max())],
        "validation_period": [str(X_val.index.min()), str(X_val.index.max())],
        "test_period": [str(X_test.index.min()), str(X_test.index.max())],
        "best_test_model_by_rmse": str(best["Model"]),
        "best_test_metrics": {k: float(best[k]) for k in ["MAE_kW", "RMSE_kW", "R2", "MAPE_pct"]},
        "methodology": "Chronological 70/15/15 split; models fitted on train only; validation used for reporting; final comparison on held-out test period.",
        "caveat": "Household dataset results are not grid-level validation. Synthetic demo results are not empirical evidence.",
    }
    (output_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot a representative 7-day window from the test period.
    plot_count = min(24 * 7, len(prediction_frame))
    plot_df = prediction_frame.iloc[:plot_count]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(plot_df.index, plot_df["actual_kw"], label="Actual", linewidth=2.2)
    for name in ["XGBoost", "Random Forest", "Linear Regression", "Persistence (last hour)"]:
        if name in plot_df:
            ax.plot(plot_df.index, plot_df[name], label=name, linewidth=1.25)
    ax.set_title("Next-hour household load forecasting – held-out test sample")
    ax.set_xlabel("Time")
    ax.set_ylabel("Mean active power (kW)")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(test_metrics["Model"], test_metrics["RMSE_kW"])
    ax.set_title("Held-out test RMSE by forecasting model")
    ax.set_ylabel("RMSE (kW) – lower is better")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "test_rmse_comparison.png", dpi=180)
    plt.close(fig)

    return summary, metrics


def main():
    parser = argparse.ArgumentParser(description="Chronological load forecasting model comparison")
    parser.add_argument("--data", default="data/raw/household_power_consumption.txt", help="Path to UCI TXT or timestamp/load CSV")
    parser.add_argument("--target-column", default=None, help="Load column for generic CSV files")
    parser.add_argument("--output", default="outputs/research", help="Directory for metrics, plots and fitted models")
    parser.add_argument("--demo-synthetic", action="store_true", help="Run a synthetic smoke test; not valid as real-data evidence")
    args = parser.parse_args()

    if args.demo_synthetic:
        hourly = make_demo_series()
        label = "SYNTHETIC DEMO – not empirical data"
        print("WARNING: running synthetic demo data. Do not report these results as real-world validation.")
    else:
        hourly = load_hourly_load(args.data, args.target_column)
        label = f"UCI household power consumption or user-supplied file: {args.data}"

    summary, metrics = run_experiment(hourly, args.output, label)
    print("\nForecasting experiment completed")
    print(metrics.to_string(index=False))
    print(f"\nBest test model by RMSE: {summary['best_test_model_by_rmse']}")
    print(f"Outputs saved to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
