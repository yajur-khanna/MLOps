"""Train a bike-demand model on 2011, then run it week by week through 2012 and monitor it (the ELK lab's ML job).

Every step writes a JSON event: /logs/training.log for training, /logs/monitoring.log for scoring. Logstash ships
both to Elasticsearch and Kibana charts them. Each scored week records:

  performance   MAE, RMSE and bias against the week's actual rentals (labels arrive after the week), and the MAE
                ratio: the week's MAE divided by the model's own hold-out MAE
  data quality  missing hours (a week should have 168) and rows that break a validation rule
  data drift    the PSI of each watched column against the same calendar month in the model's training window

Alerts (WARNING events, event_type "alert"): performance_degraded when the MAE ratio exceeds MAE_RATIO_LIMIT;
data_quality when more than MISSING_LIMIT of the week's hours are missing; feature_drift when a column's PSI is above
0.25. A batch with fewer than MIN_DRIFT_ROWS rows (the one-day last week of 2012) gets no PSI: too few rows. Retraining is driven by performance only: after CONSECUTIVE degraded weeks the model is retrained on the last
WINDOW_DAYS of labelled data, weighted toward recent weeks (RETRAIN_POLICY=weighted), equally (uniform), or not at
all (never). Drift alone never retrains: a warm week is new weather, not a broken model.

    python src/pipeline.py              # settings from the environment variables in Settings below
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from data import CATEGORICAL, DRIFT_COLUMNS, FEATURES, TARGET, load, validate, weekly_batches
from drift import MAJOR, drift_report, severity
from jsonlog import RUN_ID, get_logger, log_event
from model import scores, train

POLICIES = ("weighted", "uniform", "never")


@dataclass
class Settings:
    data_path: Path = Path(os.environ.get("DATA_PATH", "data/hour.csv"))
    log_dir: Path | None = Path(os.environ.get("LOG_DIR", "logs"))
    model_dir: Path | None = Path(os.environ.get("MODEL_DIR", "models"))
    output_dir: Path | None = Path(os.environ.get("OUTPUT_DIR", "outputs"))
    train_end: str = os.environ.get("TRAIN_END", "2011-11-01")          # the first model: fit before this day
    first_model_end: str = os.environ.get("FIRST_MODEL_END", "2012-01-01")   # ... and validate up to this one
    monitor_start: str = os.environ.get("MONITOR_START", "2012-01-02")       # the first Monday after that
    monitor_end: str = os.environ.get("MONITOR_END", "2013-01-01")
    policy: str = os.environ.get("RETRAIN_POLICY", "weighted")
    half_life_days: float = float(os.environ.get("HALF_LIFE_DAYS", "28"))
    window_days: int = int(os.environ.get("WINDOW_DAYS", "365"))
    holdout_days: int = int(os.environ.get("HOLDOUT_DAYS", "28"))
    mae_ratio_limit: float = float(os.environ.get("MAE_RATIO_LIMIT", "1.5"))
    consecutive: int = int(os.environ.get("CONSECUTIVE", "3"))
    missing_limit: float = float(os.environ.get("MISSING_LIMIT", "0.05"))
    min_drift_rows: int = int(os.environ.get("MIN_DRIFT_ROWS", "72"))      # 3 days: fewer gives an unstable PSI
    sleep_seconds: float = float(os.environ.get("SLEEP_SECONDS", "0"))   # > 0 makes the run look live in Kibana

    def check(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"RETRAIN_POLICY must be one of {POLICIES}, got {self.policy!r}")
        if self.consecutive < 1 or self.mae_ratio_limit <= 1:
            raise ValueError("CONSECUTIVE must be >= 1 and MAE_RATIO_LIMIT > 1")


@dataclass
class State:
    model: object
    info: dict
    reference: pd.DataFrame            # the rows the model was trained on: the drift reference
    degraded_streak: int = 0
    retrains: int = 0
    alerts: dict = field(default_factory=dict)


def reference_for(reference: pd.DataFrame, month: int) -> pd.DataFrame:
    """The same calendar month of the training window, so seasons are not reported as drift."""
    same = reference[reference["mnth"] == month]
    return same if len(same) else reference


def alert(state: State, logger: logging.Logger, kind: str, message: str, week: pd.Timestamp, **fields) -> None:
    state.alerts[kind] = state.alerts.get(kind, 0) + 1
    log_event(logger, "alert", message, level=logging.WARNING, event_time=week, alert_type=kind, **fields)


def run(settings: Settings, train_log: logging.Logger, monitor_log: logging.Logger) -> dict:
    """Train the first model, then score and monitor each week. Returns the run summary."""
    settings.check()
    raw = load(settings.data_path)
    data, broken = validate(raw)
    log_event(train_log, "data_validated", f"{len(data)} of {len(raw)} rows pass every rule",
              event_time=raw["timestamp"].min(), rows_read=len(raw), rows_kept=len(data), rule_failures=broken,
              data_file=settings.data_path.name)

    first_end = pd.Timestamp(settings.first_model_end)
    holdout_days = (first_end - pd.Timestamp(settings.train_end)).days
    window = data[data["timestamp"] < first_end]
    model, info = train(window, first_end, holdout_days, None, 1, "initial", train_log, settings.model_dir)
    state = State(model=model, info=info, reference=window)

    weekly = []
    for week, batch, expected in weekly_batches(data, settings.monitor_start, settings.monitor_end):
        if batch.empty:
            alert(state, monitor_log, "data_quality", f"week {week.date()} has no rows", week, missing_share=1.0)
            continue
        version = state.info["model_version"]
        predicted = state.model.predict(batch[FEATURES])
        perf = scores(batch[TARGET], predicted)
        ratio = round(perf["mae"] / state.info["holdout_mae"], 3)
        degraded = ratio > settings.mae_ratio_limit
        missing_share = round(1 - len(batch) / expected, 4)
        if len(batch) >= settings.min_drift_rows:
            psi = drift_report(reference_for(state.reference, week.month), batch, DRIFT_COLUMNS, CATEGORICAL)
            drift_status = "measured"
        else:                                    # a day or two is too few rows for a stable PSI: not measured
            psi, drift_status = {c: None for c in DRIFT_COLUMNS}, "too_few_rows"
        drifted = sorted(c for c, v in psi.items() if v is not None and v > MAJOR)
        weekly.append({"week": str(week.date()), "rows": len(batch), "mae": perf["mae"], "model_version": version})

        measured = [v for v in psi.values() if v is not None]
        log_event(monitor_log, "batch_scored",
                  f"week {week.date()}: MAE {perf['mae']} (x{ratio} of v{version}'s hold-out), "
                  f"{len(drifted)} drifted columns", event_time=week,
                  batch_week=str(week.date()), model_version=version, rows=len(batch), expected_rows=expected,
                  missing_share=missing_share, mae_ratio=ratio, holdout_mae=state.info["holdout_mae"],
                  performance_status="degraded" if degraded else "ok", psi=psi, drift_status=drift_status,
                  psi_severity={c: severity(v) for c, v in psi.items() if v is not None}, drifted_features=drifted,
                  psi_max=max(measured) if measured else None, **perf)

        if missing_share > settings.missing_limit:
            alert(state, monitor_log, "data_quality",
                  f"week {week.date()}: {expected - len(batch)} of {expected} hours missing", week,
                  missing_share=missing_share, rows=len(batch), expected_rows=expected, batch_week=str(week.date()))
        for column in drifted:
            alert(state, monitor_log, "feature_drift", f"week {week.date()}: {column} PSI {psi[column]}", week,
                  feature=column, psi_value=psi[column], batch_week=str(week.date()), model_version=version)
        state.degraded_streak = state.degraded_streak + 1 if degraded else 0
        if degraded:
            alert(state, monitor_log, "performance_degraded",
                  f"week {week.date()}: MAE {perf['mae']} is {ratio}x the hold-out MAE "
                  f"({state.degraded_streak} week(s) in a row)", week, mae=perf["mae"], mae_ratio=ratio,
                  degraded_streak=state.degraded_streak, batch_week=str(week.date()), model_version=version)

        if settings.policy != "never" and state.degraded_streak >= settings.consecutive:
            end = week + pd.Timedelta(days=7)                          # this week's labels are now known
            window = data[(data["timestamp"] >= end - pd.Timedelta(days=settings.window_days))
                          & (data["timestamp"] < end)]
            half_life = settings.half_life_days if settings.policy == "weighted" else None
            log_event(monitor_log, "retrain_triggered",
                      f"{state.degraded_streak} degraded weeks in a row: retraining v{version + 1} "
                      f"({settings.policy})", level=logging.WARNING, event_time=week, from_version=version,
                      to_version=version + 1, policy=settings.policy, degraded_streak=state.degraded_streak,
                      batch_week=str(week.date()))
            state.model, state.info = train(window, end, settings.holdout_days, half_life, version + 1,
                                            f"{settings.consecutive} degraded weeks", train_log, settings.model_dir)
            state.reference, state.degraded_streak = window, 0
            state.retrains += 1
        if settings.sleep_seconds:
            time.sleep(settings.sleep_seconds)

    rows = sum(w["rows"] for w in weekly)
    summary = {"run_id": RUN_ID, "policy": settings.policy, "weeks": len(weekly), "rows_scored": rows,
               "mae_2012": round(sum(w["rows"] * w["mae"] for w in weekly) / rows, 2), "retrains": state.retrains,
               "final_model_version": state.info["model_version"], "alerts": state.alerts,
               "first_model_holdout_mae": info["holdout_mae"], "first_model_baseline_mae": info["baseline_mae"],
               "settings": {k: str(v) for k, v in asdict(settings).items()}}
    log_event(monitor_log, "monitoring_finished",
              f"{summary['weeks']} weeks scored, 2012 MAE {summary['mae_2012']}, {state.retrains} retrains",
              event_time=settings.monitor_end, **{k: v for k, v in summary.items() if k != "run_id"})
    return summary


def main() -> None:
    settings = Settings()
    log_dir = settings.log_dir
    train_log = get_logger("train", log_dir / "training.log" if log_dir else None, stream="training")
    monitor_log = get_logger("monitor", log_dir / "monitoring.log" if log_dir else None, stream="monitoring")
    summary = run(settings, train_log, monitor_log)
    if settings.output_dir:
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        (settings.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
