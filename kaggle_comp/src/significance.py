"""Choose predictor groups using pooled significance tests before the holdout."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from statsmodels.stats.sandwich_covariance import cov_nw_groupsum

from shared_code.backtest import kaggle as bt
from .selection import FOURIER, PREDICTOR_GROUPS, WEEKDAYS, _training_log_sales, sample_series


ALPHA = 0.05
HAC_LAGS = 7
ALTERNATIVES = (("holiday", "holiday by area"), ("event", "event types"))
PARENTS = {
    "previous promotion": "promotion",
    "day after payday": "payday",
    "day after payday on a weekend": "day after payday",
    "annual pair 2": "annual pair 1",
}


def _development_data(panel, train_days):
    """Use the same sample and the unique rows available to F1–F3 selection."""
    sample = sample_series(panel, series_per_group=2)
    keys = pd.MultiIndex.from_frame(sample[bt.K])
    source = panel.loc[pd.MultiIndex.from_frame(panel[bt.K]).isin(keys)].copy()
    end = max(bt.FOLDS.values()) + pd.Timedelta(days=bt.H)
    source = source.loc[source.date.le(end)]
    training = source.date.le(max(bt.FOLDS.values())) & source.store_started
    if train_days is not None:
        training &= source.date.gt(min(bt.FOLDS.values()) - pd.Timedelta(days=train_days))
    groups = {}
    for name, columns in PREDICTOR_GROUPS.items():
        available = [c for c in columns if c in source and source.loc[training, c].nunique() > 1]
        if available:
            groups[name] = available

    pieces = []
    for series_number, (_, series) in enumerate(source.groupby(bt.K, observed=True, sort=True)):
        series = series.sort_values("date").copy()
        use = pd.Series(False, index=series.index)
        longest_training = 0
        for cutoff in bt.FOLDS.values():
            before = series.date.le(cutoff) & series.store_started
            if train_days is not None:
                before &= series.date.gt(cutoff - pd.Timedelta(days=train_days))
            use |= before | (series.date.gt(cutoff) & series.date.le(cutoff + pd.Timedelta(days=bt.H)))
            longest_training = max(longest_training, int(before.sum()))
        rows = series.loc[use].copy()
        if rows.empty:
            continue
        rows["sales"] = rows.sales.where(rows.observed)
        rows["log_sales"] = _training_log_sales(rows)
        rows["series_number"] = series_number
        # Match the annual-term guard used by the per-series forecast function.
        if longest_training < 365:
            for column in FOURIER:
                if column in rows:
                    rows[column] = 0.0
        pieces.append(rows)
    if not pieces:
        raise ValueError("No development observations are available for significance selection.")
    development = pd.concat(pieces, ignore_index=True)
    if development.duplicated([*bt.K, "date"]).any():
        raise ValueError("Development rows must appear once per store, family and date.")
    return sample, development, groups


def _append_independent(frame, columns, design, names):
    """Append columns only when they add an independent effect to the design."""
    basis = np.linalg.qr(design, mode="reduced")[0]
    kept, dropped = [], []
    for column in columns:
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Development predictor {column} has missing or infinite values.")
        values = values - values.mean()
        scale = np.linalg.norm(values)
        if scale == 0:
            dropped.append(column)
            continue
        values = values / scale
        remainder = values - basis @ (basis.T @ values)
        remainder -= basis @ (basis.T @ remainder)
        norm = np.linalg.norm(remainder)
        tolerance = np.finfo(float).eps * max(design.shape)
        if norm <= tolerance:
            dropped.append(column)
            continue
        design = np.column_stack((design, values))
        basis = np.column_stack((basis, remainder / norm))
        names.append(column)
        kept.append(column)
    return design, names, kept, dropped


def _test_group(frame, target, groups, primary, intercepts):
    nuisance = list(primary)
    for aggregate, detailed in ALTERNATIVES:
        if target in (aggregate, detailed):
            nuisance = [name for name in nuisance if name not in (aggregate, detailed)]
    nuisance = [name for name in nuisance if name != target]
    nuisance_columns = WEEKDAYS + [c for name in nuisance for c in groups[name]]
    design, names, _, _ = _append_independent(
        frame, nuisance_columns, intercepts.copy(), [f"series_{i}" for i in range(intercepts.shape[1])]
    )
    conditioning_columns = names[intercepts.shape[1]:].copy()
    start = design.shape[1]
    design, names, tested, dropped = _append_independent(frame, groups[target], design, names)
    result = {
        "conditioning_groups": ", ".join(nuisance),
        "conditioning_columns": ", ".join(conditioning_columns),
        "design_columns": ", ".join(names),
        "tested_columns": ", ".join(tested),
        "dropped_columns": ", ".join(dropped),
        "test_df": len(tested),
        "wald_statistic": np.nan,
        "p_value": np.nan,
        "status": "no independent variation",
    }
    if not tested:
        return result
    if len(frame) <= design.shape[1]:
        result["status"] = "insufficient observations"
        return result
    fit = sm.OLS(frame.log_sales.to_numpy(dtype=float), design).fit()
    days = (frame.date - frame.date.min()).dt.days.to_numpy(dtype=int)
    covariance = cov_nw_groupsum(fit, nlags=HAC_LAGS, time=days, use_correction="hac")
    group_covariance = covariance[start:, start:]
    group_covariance = (group_covariance + group_covariance.T) / 2
    if not np.isfinite(group_covariance).all():
        result["status"] = "coefficient uncertainty could not be estimated"
        return result
    eigenvalues = np.linalg.eigvalsh(group_covariance)
    tolerance = np.finfo(float).eps * len(tested) * max(1.0, np.max(np.abs(eigenvalues)))
    if eigenvalues.min() <= tolerance:
        result["status"] = "coefficient uncertainty could not be estimated"
        return result
    coefficients = np.asarray(fit.params)[start:]
    statistic = float(coefficients @ np.linalg.solve(group_covariance, coefficients))
    p_value = float(chi2.sf(max(0.0, statistic), len(tested)))
    result.update(wald_statistic=statistic, p_value=p_value,
                  status="significant" if p_value < ALPHA else "not significant")
    return result


def _chosen_groups(tests, groups):
    selected = set(tests.loc[tests.p_value.lt(ALPHA), "group"])
    order = {name: i for i, name in enumerate(PREDICTOR_GROUPS)}
    p_values = tests.set_index("group").p_value
    for aggregate, detailed in ALTERNATIVES:
        if aggregate in selected and detailed in selected:
            keep = min((aggregate, detailed), key=lambda name: (p_values[name], len(groups[name]), order[name]))
            removed = detailed if keep == aggregate else aggregate
            selected.remove(removed)
            tests.loc[tests.group.eq(removed), "status"] = "exclusive alternative selected"
    for child in list(selected):
        ancestors = []
        parent = PARENTS.get(child)
        while parent is not None:
            ancestors.append(parent)
            parent = PARENTS.get(parent)
        if any(parent not in groups for parent in ancestors):
            selected.remove(child)
            tests.loc[tests.group.eq(child), "status"] = "required parent unavailable"
    for child in list(selected):
        parent = PARENTS.get(child)
        while parent is not None:
            if parent not in selected:
                selected.add(parent)
                tests.loc[tests.group.eq(parent), "status"] = "kept as parent"
            parent = PARENTS.get(parent)
    if "holiday neighbors" in selected and not selected.intersection({"holiday", "holiday by area"}):
        parent = next((name for name in ("holiday", "holiday by area") if name in groups), None)
        if parent is None:
            selected.remove("holiday neighbors")
            tests.loc[tests.group.eq("holiday neighbors"), "status"] = "required parent unavailable"
        else:
            selected.add(parent)
            tests.loc[tests.group.eq(parent), "status"] = "kept as parent"
    tests["selected"] = tests.group.isin(selected)
    return [name for name in groups if name in selected]


def select_significance(panel, train_days):
    """Screen the shared candidate groups once at 5%, using development data only.

    Each test conditions on weekdays, series intercepts and all other groups.
    Aggregate holiday and event flags are the default conditioning choices.
    Their detailed alternatives are tested in separate regressions. The smaller
    p-value wins when both alternatives pass. Parent groups are then retained
    for interactions and delayed effects. The saved p-values refer to the
    screening regressions, before this final choice of predictor groups.
    """
    if train_days not in (365, None):
        raise ValueError("Use 365 for the recent window or None for all available dates.")
    sample, development, groups = _development_data(panel, train_days)
    if not np.isfinite(development.log_sales).all():
        raise ValueError("Development log sales must be finite.")
    primary = list(groups)
    for aggregate, detailed in ALTERNATIVES:
        if aggregate in primary and detailed in primary:
            primary.remove(detailed)
    intercepts = pd.get_dummies(development.series_number, dtype=float).to_numpy()
    common = {
        "alpha": ALPHA, "hac_lags": HAC_LAGS, "n_rows": len(development),
        "n_series": development.series_number.nunique(),
        "development_start": development.date.min(), "development_end": development.date.max(),
    }
    rows = []
    for group, columns in PREDICTOR_GROUPS.items():
        result = dict(group=group, candidate_columns=", ".join(columns),
                      available_columns=", ".join(groups.get(group, [])),
                      conditioning_groups="", conditioning_columns="", design_columns="",
                      tested_columns="", dropped_columns="", test_df=0,
                      wald_statistic=np.nan, p_value=np.nan,
                      status="unavailable in development training", **common)
        if group in groups:
            result.update(_test_group(development, group, groups, primary, intercepts))
        rows.append(result)
    tests = pd.DataFrame(rows)
    chosen = _chosen_groups(tests, groups)
    columns = WEEKDAYS + [column for group in chosen for column in groups[group]]
    label = " + ".join(["weekdays", *chosen])
    return label, columns, sample, tests
