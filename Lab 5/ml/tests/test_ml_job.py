"""Tests for the ML job: JSON logging, data checks, drift, the model helpers and a short end-to-end run.

    docker compose run --rm ml python -m pytest -q
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data import FEATURES, load, validate, weekly_batches
from drift import MAJOR, psi, severity
from jsonlog import RESERVED, JsonFormatter, get_logger, iso_time, log_event
from model import recency_weights, scores

DATA = Path(__file__).resolve().parent.parent / "data" / "hour.csv"


@pytest.fixture(scope="module")
def data():
    return load(DATA)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# ------------------------------------------------------------------------------------------------ JSON logging
def test_every_line_is_json_with_numbers_kept_as_numbers(tmp_path):
    log = get_logger("t1", tmp_path / "x.log", stream="monitoring", console=False)
    log_event(log, "batch_scored", "week scored", event_time="2012-01-02", mae=np.float64(61.25), rows=np.int64(168),
              psi={"temp": 0.7}, drifted_features=["temp"])
    (doc,) = lines(tmp_path / "x.log")
    assert doc["event_type"] == "batch_scored" and doc["stream"] == "monitoring" and doc["level"] == "INFO"
    assert doc["mae"] == 61.25 and isinstance(doc["rows"], int) and doc["psi"] == {"temp": 0.7}
    assert doc["event_time"] == "2012-01-02T00:00:00-05:00"          # Washington DC local midnight


def test_nan_and_infinity_become_null(tmp_path):
    log = get_logger("t2", tmp_path / "x.log", stream="training", console=False)
    log_event(log, "x", "m", a=float("nan"), b=float("inf"), c=[np.nan, 1.0])
    (doc,) = lines(tmp_path / "x.log")
    assert doc["a"] is None and doc["b"] is None and doc["c"] == [None, 1.0]


def test_each_event_gets_its_own_id(tmp_path):
    log = get_logger("t3", tmp_path / "x.log", stream="training", console=False)
    for _ in range(3):
        log_event(log, "x", "m")
    assert len({d["event_id"] for d in lines(tmp_path / "x.log")}) == 3


@pytest.mark.parametrize("name", sorted(RESERVED))
def test_a_field_with_a_reserved_name_is_refused(name):
    record = logging.LogRecord("t4", logging.INFO, __file__, 1, "m", None, None)
    record.fields = {name: 1}
    with pytest.raises(ValueError, match="reserved names"):
        JsonFormatter("training").format(record)


def test_a_time_with_a_zone_keeps_it():
    assert iso_time(pd.Timestamp("2012-07-01T12:00:00Z")) == "2012-07-01T12:00:00+00:00"


# ------------------------------------------------------------------------------------------------ the data
def test_the_real_data_loads_and_every_row_passes(data):
    clean, broken = validate(data)
    assert len(data) == 17379 and len(clean) == len(data) and sum(broken.values()) == 0


@pytest.mark.parametrize("column, value, rule", [
    ("hr", 24, "hr is not 0 to 23"), ("hum", 1.4, "a weather value is outside 0 to 1"),
    ("weathersit", 5, "weathersit is not 1 to 4"), ("cnt", -1, "cnt is negative"),
    ("registered", 999999, "cnt is not casual + registered"), ("temp", np.nan, "a value is missing"),
])
def test_each_rule_sets_a_bad_row_aside(data, column, value, rule):
    bad = data.head(50).copy()
    bad.loc[3, column] = value
    clean, broken = validate(bad)
    assert broken[rule] >= 1 and len(clean) == 49


def test_weekly_batches_cover_every_hour_once(data):
    batches = list(weekly_batches(data, "2012-01-02", "2013-01-01"))
    assert all(week.weekday() == 0 for week, _, _ in batches)
    seen = pd.concat([rows for _, rows, _ in batches])
    expected = data[(data["timestamp"] >= "2012-01-02") & (data["timestamp"] < "2013-01-01")]
    assert len(seen) == len(expected) and seen["timestamp"].is_unique
    assert batches[0][2] == 168 and batches[-1][2] == 24              # the last week is cut at 2013-01-01


def test_hurricane_sandy_week_is_short(data):
    week = {str(w.date()): (len(rows), hours) for w, rows, hours in weekly_batches(data, "2012-10-29", "2012-11-05")}
    rows, hours = week["2012-10-29"]
    assert hours == 168 and rows < 140                                 # 29 and 30 October have 1 and 11 hours


# ------------------------------------------------------------------------------------------------ drift
def test_psi_is_near_zero_for_the_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_finds_a_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(loc=1.0, size=5000)) > MAJOR


def test_psi_for_categories_counts_a_new_category():
    assert psi([1, 1, 2, 2], [1, 1, 2, 2], categorical=True) == pytest.approx(0, abs=1e-9)
    assert psi([1, 1, 2, 2], [3, 3, 3, 3], categorical=True) > MAJOR


def test_psi_needs_values_on_both_sides():
    with pytest.raises(ValueError):
        psi([], [1.0])


def test_severity_bands():
    assert [severity(v) for v in (0.05, 0.15, 0.30)] == ["stable", "moderate", "major"]


# ------------------------------------------------------------------------------------------------ the model helpers
def test_recency_weights_halve_every_half_life():
    end = pd.Timestamp("2012-02-01")
    stamps = pd.Series(pd.to_datetime(["2012-02-01", "2012-01-04", "2011-12-07"]))
    assert recency_weights(stamps, end, 28) == pytest.approx([1.0, 0.5, 0.25])
    assert recency_weights(stamps, end, None) is None


def test_scores_report_under_prediction_as_negative_bias():
    result = scores([10, 20, 30], [5, 15, 25])
    assert result["mae"] == 5 and result["bias"] == -5 and result["mean_actual"] == 20


# ------------------------------------------------------------------------------------------------ end to end
def test_a_short_run_writes_the_events_logstash_expects(tmp_path):
    from pipeline import Settings, run
    settings = Settings(data_path=DATA, log_dir=tmp_path, model_dir=tmp_path / "models", output_dir=None,
                        monitor_end="2012-02-06", policy="weighted")
    train_log = get_logger("e2e_train", tmp_path / "training.log", stream="training", console=False)
    monitor_log = get_logger("e2e_monitor", tmp_path / "monitoring.log", stream="monitoring", console=False)
    summary = run(settings, train_log, monitor_log)
    training, monitoring = lines(tmp_path / "training.log"), lines(tmp_path / "monitoring.log")
    assert {d["event_type"] for d in training} >= {"data_validated", "training_started", "candidate_evaluated",
                                                   "training_completed"}
    scored = [d for d in monitoring if d["event_type"] == "batch_scored"]
    assert len(scored) == summary["weeks"] == 5
    assert all(set(d["psi"]) >= {"temp", "cnt"} and d["mae"] > 0 for d in scored)
    assert summary["retrains"] >= 1                                   # January 2012 is far above the 2011 level
    assert (tmp_path / "models" / "model_v1.joblib").exists()
    assert all(not set(d) & {"event", "host", "log"} for d in training + monitoring)
    assert all(d["drift_status"] == "measured" for d in scored)          # full weeks: PSI is measured
    assert len(FEATURES) == 11
    logging.getLogger("e2e_train").handlers.clear()


def test_a_batch_with_too_few_rows_gets_no_psi(tmp_path):
    from pipeline import Settings, run
    settings = Settings(data_path=DATA, log_dir=tmp_path, model_dir=None, output_dir=None,
                        monitor_start="2012-12-31", monitor_end="2013-01-01", policy="never")
    monitor_log = get_logger("short_monitor", tmp_path / "monitoring.log", stream="monitoring", console=False)
    run(settings, get_logger("short_train", None, stream="training", console=False), monitor_log)
    (scored,) = [d for d in lines(tmp_path / "monitoring.log") if d["event_type"] == "batch_scored"]
    assert scored["rows"] == 24 and scored["drift_status"] == "too_few_rows"
    assert all(v is None for v in scored["psi"].values()) and scored["drifted_features"] == []
    assert not [d for d in lines(tmp_path / "monitoring.log") if d.get("alert_type") == "feature_drift"]
