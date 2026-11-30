"""Measured data drift: the population stability index (PSI) of each watched column, batch against reference.

The original lab picked 5% of each batch, changed those rows itself and logged "drift detected": it never measured
anything. Here each weekly batch is compared with the same calendar month of the model's training window, so normal
seasons are not reported as drift (a July week is compared with last July, not with the whole year).

    PSI = sum over bins of (current share - reference share) * ln(current share / reference share)

Bins are the reference's deciles for a numeric column and one bin per value for a categorical one. By the usual rule
of thumb, below 0.10 is stable, 0.10 to 0.25 a moderate shift and above 0.25 a major shift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MODERATE, MAJOR = 0.10, 0.25
EPSILON = 1e-4                 # an empty bin gets this share, so the logarithm is defined


def psi(reference, current, categorical: bool = False, bins: int = 10) -> float:
    """The PSI of `current` against `reference`. Both must hold at least one value."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("PSI needs at least one value on each side")
    if categorical:
        values = np.union1d(np.unique(ref), np.unique(cur))
        ref_share = np.array([np.mean(ref == v) for v in values])
        cur_share = np.array([np.mean(cur == v) for v in values])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        ref_share = np.histogram(ref, edges)[0] / len(ref)
        cur_share = np.histogram(cur, edges)[0] / len(cur)
    ref_share = np.clip(ref_share, EPSILON, None)
    cur_share = np.clip(cur_share, EPSILON, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def severity(value: float, moderate: float = MODERATE, major: float = MAJOR) -> str:
    if value > major:
        return "major"
    return "moderate" if value > moderate else "stable"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
                 categorical: set[str]) -> dict[str, float]:
    """{column: PSI, rounded to 4 places} for each watched column."""
    return {c: round(psi(reference[c], current[c], categorical=c in categorical), 4) for c in columns}
