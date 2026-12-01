"""Run stepwise predictor selection and Store Sales forecasts."""

from importlib.metadata import version
from pathlib import Path
import platform

import pandas as pd

from .selection import forecast_selected, select_predictors


def prepare_run(results_dir, train_days):
    """Make the stepwise results folder for the selected training window."""
    if train_days not in (365, None):
        raise ValueError("Use 365 for the recent window or None for all available dates.")
    window = "recent_365_days" if train_days == 365 else "all_history"
    out = Path(results_dir) / window / "stepwise"
    out.mkdir(parents=True, exist_ok=True)
    packages = ["numpy", "pandas", "pyarrow", "scipy", "statsforecast", "joblib"]
    versions = {name: version(name) for name in packages}
    versions["python"] = platform.python_version()
    pd.Series(versions, name="version").to_csv(out / "package_versions.csv", index_label="package")
    return out


def choose_predictors(panel, train_days, out, series_per_group=2, workers=4,
                      max_steps=4, min_improvement=0.0005):
    """Return the selected predictors and their pooled F1–F3 score."""
    label, columns, sample, details, ranking = select_predictors(
        panel, train_days, series_per_group=series_per_group, n_jobs=workers,
        max_steps=max_steps, min_improvement=min_improvement
    )
    sample.to_csv(out / "selection_series.csv", index=False)
    details.to_csv(out / "selection_details.csv", index=False)
    ranking.to_csv(out / "selection_scores.csv")
    path = ranking.dropna(subset=["selection_step"]).sort_values("selection_step")
    path.to_csv(out / "selection_path.csv")
    return label, columns, float(ranking.loc[label, "selection_rmsle"])


def forecast_period(panel, cutoff, train_days, columns, workers=4):
    """Forecast the next 16 days for every store and family at this cutoff."""
    return forecast_selected(panel, pd.Timestamp(cutoff), columns, train_days, n_jobs=workers)

