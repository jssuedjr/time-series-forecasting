"""Checks for significance selection on the shared store sales development data."""

import numpy as np
import pandas as pd
import pytest

from kaggle_comp.src.data.preprocess_data import _daily_features
from kaggle_comp.src.selection import PREDICTOR_GROUPS, WEEKDAYS, sample_series
from kaggle_comp.src.significance import select_significance
from shared_code.backtest import kaggle as bt


@pytest.fixture(scope="module")
def panel():
    dates = pd.date_range("2016-04-01", "2017-08-15")
    calendar = _daily_features(dates)
    rng = np.random.default_rng(29)
    frames = []
    for store in range(1, 13):
        frame = calendar.assign(store_nbr=store, family="GROCERY I", observed=True, store_started=True)
        for columns in PREDICTOR_GROUPS.values():
            for column in columns:
                if column not in frame:
                    frame[column] = 0.0
        frame["work_day"] = frame["dow_1"]  # Varies, but duplicates a required weekday.
        frame["holiday"] = (np.arange(len(frame)) % 17 == 0).astype(float)
        frame["hol_national"] = frame["holiday"]
        frame["log_promo"] = rng.uniform(size=len(frame))
        frame["log_promo_lag1"] = frame.log_promo.shift(1, fill_value=0)
        # Promotion acts with a lag. The model should also retain its required parent.
        log_sales = (4 + store / 8 + 2 * frame.log_promo_lag1 + frame.earthquake
                     + frame.sin2 - 0.3 * frame.cos2 + frame.holiday
                     + rng.normal(0, 0.12, size=len(frame)))
        frame["sales"] = np.expm1(log_sales)
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    result["id"] = np.arange(len(result))
    return result


@pytest.mark.parametrize("days, first_date", [(365, "2016-06-13"), (None, "2016-04-01")])
def test_group_tests_and_training_windows(panel, days, first_date):
    _, columns, sample, results = select_significance(panel, days)
    pd.testing.assert_frame_equal(sample.reset_index(drop=True), sample_series(panel, 2).reset_index(drop=True))
    assert len(sample) == 8
    tests = results.set_index("group")
    assert set(tests.index) == set(PREDICTOR_GROUPS)
    assert (pd.to_datetime(tests.development_start) == pd.Timestamp(first_date)).all()
    assert (pd.to_datetime(tests.development_end) == bt.HOLDOUT["HOLDOUT"]).all()
    days_used = (bt.HOLDOUT["HOLDOUT"] - pd.Timestamp(first_date)).days + 1
    assert tests.n_rows.eq(days_used * len(sample)).all()
    assert tests.alpha.eq(0.05).all()
    assert tests.loc["annual pair 2", "test_df"] == 2
    assert tests.loc["annual pair 2", "p_value"] < 0.05
    assert tests.loc["previous promotion", "p_value"] < 0.05
    assert tests.loc["promotion", "status"] == "kept as parent"
    assert tests.loc["annual pair 1", "status"] == "kept as parent"
    assert set(WEEKDAYS + ["sin1", "cos1", "sin2", "cos2", "log_promo", "log_promo_lag1"]) <= set(columns)
    assert bool(tests.loc["holiday", "selected"]) != bool(tests.loc["holiday by area", "selected"])
    assert "work_day" not in columns and pd.isna(tests.loc["make-up workday", "p_value"])
    assert ("earthquake" in columns) == (days is None)


def test_screen_cannot_see_holdout_or_earlier_recent_window_sales(panel):
    original = select_significance(panel, 365)
    altered = panel.copy()
    outside = ~altered.date.between("2016-06-13", bt.HOLDOUT["HOLDOUT"])
    altered.loc[outside, ["sales", "log_promo"]] = 10000.0
    altered.loc[outside, "payday"] = 1 - altered.loc[outside, "payday"]
    repeat = select_significance(altered, 365)
    assert repeat[:2] == original[:2]
    pd.testing.assert_frame_equal(repeat[2], original[2])
    pd.testing.assert_frame_equal(repeat[3], original[3])
