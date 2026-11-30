"""Train, validate and save the demand model.

The original lab drew random hyperparameters, including combinations scikit-learn refuses (penalty "none", or
"elasticnet" with no l1_ratio), so some runs crashed and were skipped. Here a small, valid grid is searched on a
time-based hold-out (the last weeks of the window, never a random split, so no future hour leaks into training).
Every candidate is logged, and the best one is refit on the whole window.

A retrain can weight recent rows more: weight = 0.5 ** (age in days / half-life). That lets the model follow a level
change, such as the growth in demand in 2012, while still seeing every season of the window.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data import FEATURES, TARGET
from jsonlog import log_event

SEED = 7305
GRID = [{"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": 300}
        for lr in (0.05, 0.1) for leaves in (15, 31)]


def recency_weights(stamps: pd.Series, end: pd.Timestamp, half_life_days: float | None) -> np.ndarray | None:
    """1 for a row at `end`, 0.5 for a row one half-life older. None (equal weights) when there is no half-life."""
    if not half_life_days:
        return None
    age_days = (end - stamps).dt.total_seconds().to_numpy() / 86400
    return 0.5 ** (age_days / half_life_days)


def fit(rows: pd.DataFrame, params: dict[str, Any], weights: np.ndarray | None = None):
    model = HistGradientBoostingRegressor(random_state=SEED, **params)
    return model.fit(rows[FEATURES], rows[TARGET], sample_weight=weights)


def scores(actual, predicted) -> dict[str, float]:
    """MAE, RMSE and bias in rentals per hour (bias = mean of predicted minus actual; negative is under-predicting),
    and R²."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return {"mae": round(float(mean_absolute_error(actual, predicted)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(actual, predicted))), 2),
            "bias": round(float(np.mean(predicted - actual)), 2),
            "r2": round(float(r2_score(actual, predicted)), 4) if len(actual) > 1 else None,
            "mean_actual": round(float(actual.mean()), 2), "mean_predicted": round(float(predicted.mean()), 2)}


def baseline_mae(fit_rows: pd.DataFrame, holdout: pd.DataFrame) -> float:
    """A naive model to beat: the average rentals of the same hour on the same kind of day (working or not)."""
    means = fit_rows.groupby(["workingday", "hr"])[TARGET].mean()
    guess = holdout.set_index(["workingday", "hr"]).index.map(means).to_numpy(dtype=float)
    return round(float(mean_absolute_error(holdout[TARGET], np.nan_to_num(guess, nan=fit_rows[TARGET].mean()))), 2)


def save(model, path: Path) -> str:
    """Save with joblib and return the file's SHA-256, logged so a model can be traced to its run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(window: pd.DataFrame, end: pd.Timestamp, holdout_days: int, half_life_days: float | None, version: int,
          reason: str, logger: logging.Logger, model_dir: Path | None) -> tuple[Any, dict[str, Any]]:
    """Search the grid on the window minus its last `holdout_days`, then refit the best on the whole window.
    Returns (model, info); info["holdout_mae"] is the yardstick the monitor compares batches with."""
    split = end - pd.Timedelta(days=holdout_days)
    fit_rows, holdout = window[window["timestamp"] < split], window[window["timestamp"] >= split]
    common = {"model_version": version, "reason": reason, "window_start": window["timestamp"].min(),
              "window_end": end, "half_life_days": half_life_days}
    log_event(logger, "training_started", f"training model v{version} ({reason})", event_time=end,
              rows=len(window), fit_rows=len(fit_rows), holdout_rows=len(holdout), **common)

    candidates = []
    for params in GRID:
        weights = recency_weights(fit_rows["timestamp"], split, half_life_days)
        result = scores(holdout[TARGET], fit(fit_rows, params, weights).predict(holdout[FEATURES]))
        candidates.append((result["mae"], params, result))
        log_event(logger, "candidate_evaluated", f"v{version} candidate {params}: hold-out MAE {result['mae']}",
                  event_time=end, params=params, **{f"holdout_{k}": v for k, v in result.items()}, **common)
    best_mae, best_params, best = min(candidates, key=lambda c: c[0])

    model = fit(window, best_params, recency_weights(window["timestamp"], end, half_life_days))
    info = {"model_version": version, "params": best_params, "holdout_mae": best_mae,
            "baseline_mae": baseline_mae(fit_rows, holdout), "holdout": best}
    if model_dir is not None:
        info["model_sha256"] = save(model, model_dir / f"model_v{version}.joblib")
    log_event(logger, "training_completed",
              f"model v{version}: hold-out MAE {best_mae} (naive baseline {info['baseline_mae']})", event_time=end,
              best_params=best_params, holdout_mae=best_mae, baseline_mae=info["baseline_mae"],
              holdout_rmse=best["rmse"], holdout_r2=best["r2"], holdout_bias=best["bias"],
              model_sha256=info.get("model_sha256"), **common)
    return model, info
