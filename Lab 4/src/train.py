"""Train a model that estimates an abalone's age from its shell measurements, inside Docker.

Counting an abalone's rings means cutting the shell, staining it and using a microscope. The measurements here are
quick to take, so a model that predicts age from them saves that work. Age in years is rings + 1.5 (UCI notes).

Settings come from environment variables, so `docker run -e N_ESTIMATORS=400 ...` changes a run without a rebuild.
The model and its metrics go to OUTPUT_DIR, which is a mounted volume: they outlive the container.
"""

import hashlib
import json
import logging
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("train")

CATEGORICAL = ["sex"]
NUMERIC = ["length", "diameter", "height", "whole_weight", "shucked_weight", "viscera_weight", "shell_weight"]
PARTS = ["shucked_weight", "viscera_weight", "shell_weight"]
SEXES = {"M", "F", "I"}


def settings():
    """Every setting with its default. A setting is read from the environment variable of the same name."""
    return {
        "data_path": os.environ.get("DATA_PATH", "data/abalone.csv"),
        "output_dir": os.environ.get("OUTPUT_DIR", "outputs"),
        "n_estimators": int(os.environ.get("N_ESTIMATORS", "200")),
        "min_samples_leaf": int(os.environ.get("MIN_SAMPLES_LEAF", "5")),
        "test_size": float(os.environ.get("TEST_SIZE", "0.2")),
        "random_state": int(os.environ.get("RANDOM_STATE", "42")),
    }


def validate(df):
    """Drop the rows that cannot be a real abalone, and log how many each rule removed."""
    rules = {
        "sex is not M, F or I": ~df["sex"].isin(SEXES),
        "a measurement is missing": df[NUMERIC + ["rings"]].isna().any(axis=1),
        "height is zero or less": df["height"] <= 0,
        "a part weighs more than the whole abalone": (df[PARTS].gt(df["whole_weight"], axis=0)).any(axis=1),
    }
    bad = pd.Series(False, index=df.index)
    for reason, mask in rules.items():
        if mask.any():
            log.warning("dropping %d rows: %s", mask.sum(), reason)
        bad |= mask
    counts = {reason: int(mask.sum()) for reason, mask in rules.items()}
    counts["total (a row can break more than one rule)"] = int(bad.sum())
    return df[~bad].reset_index(drop=True), counts


def build_model(cfg):
    """One-hot encode sex, pass the measurements through, then a random forest. One object, so predict.py
    applies exactly the same preprocessing."""
    prepare = ColumnTransformer([
        ("sex", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("measurements", "passthrough", NUMERIC),
    ])
    forest = RandomForestRegressor(n_estimators=cfg["n_estimators"], min_samples_leaf=cfg["min_samples_leaf"],
                                   random_state=cfg["random_state"], n_jobs=-1)
    return Pipeline([("prepare", prepare), ("forest", forest)])


def scores(y_true, y_pred):
    return {"mae_years": round(mean_absolute_error(y_true, y_pred), 3),
            "rmse_years": round(root_mean_squared_error(y_true, y_pred), 3),
            "r2": round(r2_score(y_true, y_pred), 3) + 0.0}          # + 0.0 turns -0.0 into 0.0


def main():
    cfg = settings()
    data_path, out = Path(cfg["data_path"]), Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log.info("settings: %s", cfg)

    raw = pd.read_csv(data_path)
    df, dropped = validate(raw)
    log.info("data: %d rows read, %d kept", len(raw), len(df))
    X, y = df[CATEGORICAL + NUMERIC], df["rings"] + 1.5          # age in years

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_state"], stratify=df["sex"])

    model = build_model(cfg).fit(X_train, y_train)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)   # always guesses the average age

    model_scores = scores(y_test, model.predict(X_test))
    baseline_scores = scores(y_test, baseline.predict(X_test))
    within_two = float(np.mean(np.abs(model.predict(X_test) - y_test) <= 2))
    log.info("model    %s", model_scores)
    log.info("baseline %s (always the mean age)", baseline_scores)
    log.info("%.1f%% of test abalone are estimated within 2 years", 100 * within_two)

    joblib.dump(model, out / "model.joblib", compress=3)            # 200 trees are about 10 MB uncompressed
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"file": data_path.name, "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                 "rows_read": len(raw), "rows_used": len(df), "rows_dropped": dropped},
        "split": {"train": len(X_train), "test": len(X_test)},
        "settings": {k: v for k, v in cfg.items() if k not in ("data_path", "output_dir")},
        "model": model_scores,
        "baseline_mean_age": baseline_scores,
        "share_within_2_years": round(within_two, 3),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("saved %s and %s", out / "model.joblib", out / "metrics.json")


if __name__ == "__main__":
    main()
