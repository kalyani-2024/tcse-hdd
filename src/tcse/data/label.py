"""Horizon labels (report Section IV-B, Eq. 1), post-failure removal and censoring.

Days are integers (days since 1970-01-01). ``fail`` is the drive's failure
day, or NO_FAIL for drives that never fail in the observation period.

    y(H)_{i,t} = 1  iff the failure day lies in (t, t + H]

Rows on or after the failure day are removed (no post-failure information),
and rows whose label window (t, t + H] passes the end of the labelled period
are removed (right-censoring: a drive failing after the period ends would
otherwise be labelled healthy).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NO_FAIL = int(np.iinfo(np.int32).max)
EPOCH = np.datetime64("1970-01-01", "D")


def to_days(dates) -> np.ndarray:
    """Dates (strings, datetime64, Timestamps) -> int32 days since 1970-01-01."""
    d = np.asarray(pd.to_datetime(pd.Series(list(dates))).to_numpy(), dtype="datetime64[D]")
    return (d - EPOCH).astype(np.int32)


def label_rows(day: np.ndarray, fail: np.ndarray, horizon: int, label_end: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (keep, y) for rows with record day ``day`` and drive failure day ``fail``.

    keep : bool mask of rows that are labelled (not post-failure, not censored)
    y    : int8 labels (only meaningful where keep is True; 0 elsewhere)
    """
    day = np.asarray(day, dtype=np.int64)
    fail = np.asarray(fail, dtype=np.int64)
    has = fail != NO_FAIL
    post = has & (day >= fail)
    censored = day + horizon > label_end
    keep = ~post & ~censored
    y = (keep & has & (fail > day) & (fail <= day + horizon)).astype(np.int8)
    return keep, y


def label_frame(df: pd.DataFrame, horizon: int, label_end) -> pd.DataFrame:
    """DataFrame wrapper: columns ``date`` and ``fail_date`` (NaT = never fails).
    Returns the kept rows with an added ``y`` column."""
    day = to_days(df["date"])
    fd = pd.to_datetime(df["fail_date"])
    fail = np.where(fd.isna().to_numpy(), NO_FAIL,
                    to_days(fd.fillna(pd.Timestamp("1970-01-01"))).astype(np.int64))
    keep, y = label_rows(day, fail, horizon, int(to_days([label_end])[0]))
    out = df.loc[keep].copy()
    out["y"] = y[keep]
    return out.reset_index(drop=True)
