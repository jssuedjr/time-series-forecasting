"""Save the significance forecasts and compare the holdout with the saved stepwise run."""

import numpy as np
import pandas as pd

from shared_code.backtest import kaggle as bt
from .results import KEYS, compare_reference, make_submission, save_validation


def check_selection_sample(sample, stepwise_dir):
    """Check that both methods use the same store–family series and sales groups."""
    saved = pd.read_csv(stepwise_dir / "selection_series.csv", float_precision="round_trip")
    fields = [*bt.K, "sales_group"]
    current = sample.sort_values(bt.K).reset_index(drop=True)
    saved = saved.sort_values(bt.K).reset_index(drop=True)
    if (len(saved) != 8 or list(current[fields].itertuples(index=False, name=None))
            != list(saved[fields].itertuples(index=False, name=None))):
        raise ValueError("The selection series or sales groups differ from the saved stepwise sample.")
    if not np.allclose(current.mean_log_sales, saved.mean_log_sales, rtol=1e-12, atol=1e-12):
        raise ValueError("The sales levels differ from the saved stepwise sample.")


def save_holdout_comparison(validation, fits, label, train_days, out):
    """Score the 16 holdout dates and read the same-window Stepwise selection score."""
    stepwise = out.parent / "stepwise"
    saved = pd.read_csv(stepwise / "validation_scores.csv", float_precision="round_trip").iloc[0]
    window = "All available dates" if train_days is None else f"Recent {train_days} days"
    if (saved.training_window != window or saved.predictor_choice != "Stepwise selection"
            or saved.final_validation_rows != len(validation) or len(validation) != 28512):
        raise ValueError("Check the saved stepwise training window and number of holdout rows.")
    reference = stepwise / "validation_predictions.parquet"
    if reference.is_file():
        comparison = compare_reference(validation, reference)
        if abs(comparison["bella_reference_rmsle"] - saved.final_validation_rmsle) > 1e-12:
            raise ValueError("The saved stepwise score differs from its forecasts.")

    score = save_validation(validation, out, label, "Significance selection", train_days)
    fits.to_csv(out / "validation_fits.csv", index=False)
    fields = ["predictor_choice", "predictors", "final_validation_rows", "final_validation_rmsle"]
    table = pd.DataFrame([{field: row[field] for field in fields} for row in (score, saved)])
    table.to_csv(out / "holdout_comparison.csv", index=False)
    return table


def save_test_forecasts(test_forecasts, test_fits, data_dir, out):
    """Save each Kaggle test forecast and its submission ID."""
    dates = pd.date_range(bt.TEST_CUTOFF + pd.Timedelta(days=1), periods=bt.H)
    if (len(test_forecasts) != 28512 or test_forecasts.duplicated(KEYS).any()
            or not np.array_equal(pd.DatetimeIndex(test_forecasts.date.unique()).sort_values(), dates)
            or not test_forecasts.groupby(bt.K, observed=True).size().eq(bt.H).all()):
        raise ValueError("Expected 16 test forecasts for each of the 1,782 store–family series.")
    submission = make_submission(test_forecasts, data_dir, out)
    test_forecasts.to_parquet(out / "test_predictions.parquet", index=False)
    test_fits.to_csv(out / "test_fits.csv", index=False)
    return submission
