# AMS 586 — Backshifters

This repository contains our time-series forecasting project. The Store Sales study predicts daily sales for 54 Ecuadorian stores and 33 product families. We compare two ways to select predictors—stepwise selection and significance selection—and two amounts of training history—the most recent 365 days and all available dates.

Each of the four models fits `log(1 + sales)` separately for each store–family series, using selected calendar and promotion predictors with seasonal ARIMA errors. All four use `AutoARIMA(season_length=7, ic="bic")`: the seasonal period is one week, and BIC chooses the ARIMA orders. The predictor selection method and training window are the two parts of the comparison that change.

## Set up Python

Use Python 3.11 or later. Open a terminal in the repository root, the folder containing this README and `pyproject.toml`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,kaggle]"
python -m ipykernel install --user --name ams586 --display-name "Python (AMS 586)"
python -m jupyter lab
```

On Windows, activate the environment with `.venv\Scripts\activate` instead of `source .venv/bin/activate`. In Jupyter, select the **Python (AMS 586)** kernel. The installation includes the notebook tools and StatsForecast 2.0.3 used for the Store Sales models.

## Add the competition data

Download the files from [Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) and put them in `kaggle_comp/data/`:

- `train.csv`
- `test.csv`
- `stores.csv`
- `holidays_events.csv`
- `oil.csv`
- `transactions.csv`
- `sample_submission.csv`

The model notebooks build their predictors from the sales, store, and holiday files. The EDA notebook also uses oil prices and transaction counts. `sample_submission.csv` supplies the order of IDs for the submission file.

An existing `processed.parquet` can also be used by the model loader, which prefers it when present. Keep `stores.csv` and `holidays_events.csv` alongside it so the detailed calendar predictors can be rebuilt. A separate preprocessing notebook is not required. The competition data are excluded from Git.

## Run the notebooks

All six notebooks are directly inside `kaggle_comp/`. Run each notebook's cells from top to bottom.

| Notebook | Purpose |
| --- | --- |
| [eda.ipynb](kaggle_comp/eda.ipynb) | Explore sales patterns, seasonality, promotions, stores, and other available data. |
| [03_baseline_random_walk.ipynb](kaggle_comp/03_baseline_random_walk.ipynb) | Evaluate a simple reference forecast that repeats the last observed sales value. |
| [store_sales.ipynb](kaggle_comp/store_sales.ipynb) | Stepwise selection with the most recent 365 days of training data. |
| [store_sales_all_history.ipynb](kaggle_comp/store_sales_all_history.ipynb) | Stepwise selection with all available training dates. |
| [store_sales_significance.ipynb](kaggle_comp/store_sales_significance.ipynb) | Significance selection with the most recent 365 days. |
| [store_sales_significance_all_history.ipynb](kaggle_comp/store_sales_significance_all_history.ipynb) | Significance selection with all available training dates. |

Start with EDA and the random-walk baseline for the presentation. To reproduce the four-model comparison, run the two stepwise notebooks, followed by the two significance notebooks. Each significance notebook reads the saved stepwise selection sample and validation score for the same training window. Keep those results in place.

The four forecasting notebooks refit the selected models through August 15, 2017 and predict August 16–31 for Kaggle. In the stepwise notebooks, set `MAKE_SUBMISSION = False` if you only want validation results. The significance notebooks separate validation and final submission into sections, so you can stop after validation there. Reduce `WORKERS` in the setup cell if the fits use too much memory.

## How the comparison works

**Stepwise selection** starts with weekday indicators. It tests additions, removals, and allowed replacements of predictor groups, keeping a change when it improves the selection RMSLE by at least 0.0005. The notebooks allow up to four accepted changes. The candidate groups cover promotions, holidays, events, paydays, trend, and annual seasonality.

**Significance selection** tests the same candidate groups using a pooled regression on development data, with a separate intercept for each sampled series. It uses a 5% threshold and uncertainty estimates that account for dependence across series and up to seven daily lags. Related terms are kept together when required; for example, a previous-day promotion term requires the current promotion term. These tests select the predictors; the final forecasts use the same AutoARIMA fitting code as stepwise selection.

Both methods use the same eight store–family series for predictor selection, sampled from four sales-level groups. After selection, the chosen predictor list is fitted to all 1,782 store–family series. The recent window uses up to 365 calendar days through each forecast cutoff. The all-history window uses the available training dates since each store began selling.

| Stage | Forecast dates | Use |
| --- | --- | --- |
| F1 | June 13–28, 2017 | Stepwise selection |
| F2 | June 29–July 14, 2017 | Stepwise selection |
| F3 | July 15–30, 2017 | Stepwise selection |
| Final holdout | July 31–August 15, 2017 | Compare the four selected models on all series |
| Kaggle test | August 16–31, 2017 | Produce the competition submission |

Significance selection uses development observations through July 30; it does not use the final holdout. The holdout contains 28,512 forecasts: 1,782 series over 16 days.

We evaluate predictions with **RMSLE**, the root mean squared difference between `log(1 + predicted sales)` and `log(1 + actual sales)`. Lower is better. The sampled selection scores, final holdout scores, and Kaggle leaderboard scores answer different questions and should be reported separately.

## Find the results

The four model folders are under [`kaggle_comp/results/bella_settings/`](kaggle_comp/results/bella_settings/). This directory name is retained so existing results continue to work; its contents are the stepwise and significance experiments described above.

| Model | Folder within `bella_settings/` | Saved holdout RMSLE |
| --- | --- | ---: |
| Stepwise, recent 365 days | `recent_365_days/stepwise/` | 0.44538 |
| Stepwise, all history | `all_history/stepwise/` | 0.44713 |
| Significance, recent 365 days | `recent_365_days/significance/` | 0.47328 |
| Significance, all history | `all_history/significance/` | 0.46402 |

These are the recorded final holdout scores in the saved result tables, not Kaggle leaderboard scores.

| File | Contents |
| --- | --- |
| `validation_scores.csv` | Selected predictors and the overall holdout RMSLE. |
| `validation_by_day.csv`, `validation_by_family.csv` | Holdout scores by date and product family. |
| `selection_series.csv` | The eight series used for predictor selection. |
| `selection_path.csv` | Accepted stepwise changes, in order. |
| `selection_scores.csv`, `selection_details.csv` | Stepwise candidate scores and the underlying series/fold results. |
| `significance_tests.csv` | Significance tests, p-values, and final selection decisions. |
| `holdout_comparison.csv` | Significance versus stepwise holdout scores for one training window. |
| `validation_fits.csv`, `test_fits.csv` | Per-series ARIMA orders, predictors, fit notes, and diagnostics. |
| `validation_predictions.parquet`, `test_predictions.parquet` | Individual forecasts with their store, family, and date. |
| `submission.csv` | The `id,sales` file to upload to Kaggle. |

The stepwise notebooks also save an example validation plot and package versions. When results for both training windows are available, they write `training_window_comparison_stepwise.csv` and `training_window_by_family_stepwise.csv` directly inside `bella_settings/`.

GitHub contains the selection and score tables and the four `submission.csv` files from the completed runs. Each submission has 28,512 rows with the columns `id` and `sales`, ready to upload to Kaggle. Use the submission in the folder for the model and training window you want to evaluate. Running the notebooks creates or updates the outputs locally. Parquet forecast files are excluded by `kaggle_comp/results/.gitignore`. Each model uses the same output filenames in its own folder, so check the folder before choosing a submission.

The supporting random-walk notebook writes its submission separately to `kaggle_comp/results/random_walk/submission.csv` and displays its validation scores in the notebook.

## Code and checks

`kaggle_comp/src/` contains data preparation, predictor selection, model fitting, and result-writing functions. `shared_code/backtest/kaggle.py` defines the evaluation dates, RMSLE, and random-walk backtest. The separate stock-forecasting work remains in `stock_pred/`, with its shared model and evaluation utilities in `shared_code/`.

Run the tests from the repository root:

```bash
python -m pytest
```

The tests check the code using small examples. They do not download the competition data or reproduce the full forecasting scores.
