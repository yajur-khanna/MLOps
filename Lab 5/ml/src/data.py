"""The data: UCI Bike Sharing, hourly rentals in Washington DC, 2011 to 2012 (CC BY 4.0).

Fanaee-T, H. and Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. Progress in
Artificial Intelligence, 1-15. https://doi.org/10.1007/s13748-013-0040-3. Data: https://archive.ics.uci.edu/dataset/275

The model predicts `cnt`, the rentals in one hour, from the calendar and the weather. `casual` and `registered` add
up to `cnt`, so they are never features (they would leak the answer), and `yr` is left out on purpose: the model
does not know which year it is, which is why it degrades when demand grows in 2012.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd

FEATURES = ["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum",
            "windspeed"]
TARGET = "cnt"
DRIFT_COLUMNS = ["temp", "hum", "windspeed", "weathersit", "hr", "workingday", TARGET]   # watched for drift
CATEGORICAL = {"season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"}
REQUIRED = ["dteday", *FEATURES, "casual", "registered", TARGET]

# Each rule names the rows that break it. temp, atemp, hum and windspeed are scaled to 0..1 by UCI.
RULES = {
    "a value is missing": lambda d: d[REQUIRED].isna().any(axis=1),
    "hr is not 0 to 23": lambda d: ~d["hr"].between(0, 23),
    "weekday is not 0 to 6": lambda d: ~d["weekday"].between(0, 6),
    "mnth is not 1 to 12": lambda d: ~d["mnth"].between(1, 12),
    "season is not 1 to 4": lambda d: ~d["season"].between(1, 4),
    "weathersit is not 1 to 4": lambda d: ~d["weathersit"].between(1, 4),
    "holiday or workingday is not 0 or 1": lambda d: ~(d["holiday"].isin([0, 1]) & d["workingday"].isin([0, 1])),
    "a weather value is outside 0 to 1": lambda d: ~d[["temp", "atemp", "hum", "windspeed"]].apply(
        lambda c: c.between(0, 1)).all(axis=1),
    "cnt is negative": lambda d: d[TARGET] < 0,
    "cnt is not casual + registered": lambda d: d[TARGET] != d["casual"] + d["registered"],
}


def load(path: Path | str) -> pd.DataFrame:
    """The hourly CSV, with a timestamp column (the day plus the hour). Raises if a required column is missing."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df["dteday"] = pd.to_datetime(df["dteday"])
    df["timestamp"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    return df.sort_values("timestamp").reset_index(drop=True)


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """(the rows that pass every rule, {rule: rows that break it}). A bad row is set aside, never silently fixed."""
    bad = pd.Series(False, index=df.index)
    counts = {}
    for rule, test in RULES.items():
        broken = test(df).fillna(True)
        counts[rule] = int(broken.sum())
        bad |= broken
    return df[~bad].reset_index(drop=True), counts


def weekly_batches(df: pd.DataFrame, start: str, end: str) -> Iterator[tuple[pd.Timestamp, pd.DataFrame, int]]:
    """(week start, the rows of that week, the hours the week should have) for each Monday-to-Sunday week in
    [start, end). The last week is cut at `end`, so its expected hours are fewer."""
    first, stop = pd.Timestamp(start), pd.Timestamp(end)
    week = first - pd.Timedelta(days=first.weekday())                # back to a Monday
    while week < stop:
        lo, hi = max(week, first), min(week + pd.Timedelta(days=7), stop)
        rows = df[(df["timestamp"] >= lo) & (df["timestamp"] < hi)]
        yield week, rows, int((hi - lo) / pd.Timedelta(hours=1))
        week += pd.Timedelta(days=7)
