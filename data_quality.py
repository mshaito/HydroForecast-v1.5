"""Calendar-aware quality checks for monthly hydrological modeling."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _month(value):
    return pd.Timestamp(value).to_period("M").to_timestamp()


def _day_index(values):
    # The supported daily format is a calendar date; keep the date in its
    # recorded local offset, rather than shifting measurements across days.
    dates = [pd.Timestamp(x) for x in values]
    if any(pd.isna(x) for x in dates):
        raise ValueError("All observation dates must be valid.")
    return pd.DatetimeIndex([x.tz_localize(None).normalize() if x.tz is not None
                             else x.normalize() for x in dates])


def monthly_quality(daily, start, end, min_coverage=0.90, *, requested_boundaries=True, today=None):
    """Return a monthly series plus transparent counts that include unavailable months.

    For online retrieval, requested partial boundary months are excluded.
    Daily CSV has no explicit requested interval, so its boundary months are
    judged using their observed day coverage. All unfinished calendar months
    are excluded. No missing observations are filled.
    """
    if not 0 < min_coverage <= 1:
        raise ValueError("Minimum coverage must be between 0 and 100%.")
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if start > end:
        raise ValueError("Invalid historical data range.")
    current = _month(pd.Timestamp.today() if today is None else today)
    index = pd.date_range(_month(start), _month(end), freq="MS", name="date")
    s = pd.Series(pd.to_numeric(daily, errors="coerce").to_numpy(),
                  index=_day_index(daily.index), name="observed")
    if s.index.has_duplicates:
        raise ValueError("Duplicate daily dates detected. Provide one daily mean per date.")
    s = s.loc[(s.index >= start) & (s.index <= end)].sort_index()
    valid = s.where(np.isfinite(s) & (s >= 0))
    groups = valid.groupby(valid.index.to_period("M").to_timestamp())
    rawgroups = s.groupby(s.index.to_period("M").to_timestamp())
    q = pd.DataFrame(index=index)
    q["expected_days"] = index.days_in_month
    q["received_days"] = rawgroups.size().reindex(index, fill_value=0).astype(int)
    q["valid_days"] = groups.count().reindex(index, fill_value=0).astype(int)
    q["invalid_days"] = q["received_days"] - q["valid_days"]
    q["missing_days"] = q["expected_days"] - q["received_days"]
    q["coverage_pct"] = q["valid_days"] / q["expected_days"] * 100
    q["mean_valid_days"] = groups.mean().reindex(index)
    q["status"] = "Usable"
    q.loc[q["valid_days"] == 0, "status"] = "No valid observations"
    q.loc[(q["valid_days"] > 0) &
          (q["valid_days"] < np.ceil(q["expected_days"]*min_coverage-1e-9)),
          "status"] = "Below minimum coverage"
    if requested_boundaries:
        if start.day != 1:
            q.loc[index[0], "status"] = "Partial requested boundary"
        if end.day != end.days_in_month:
            q.loc[index[-1], "status"] = "Partial requested boundary"
    q.loc[q.index >= current, "status"] = "Unfinished or future month"
    q["usable"] = q["status"].eq("Usable")
    q["observed"] = q["mean_valid_days"].where(q["usable"])
    return q["observed"].rename("observed"), q


def monthly_csv_quality(dates, values):
    """Validate one supplied value/month; daily completeness is unknown."""
    idx = _day_index(dates).to_period("M").to_timestamp()
    if idx.has_duplicates:
        raise ValueError("Monthly CSV contains duplicate months. Select Daily observations only for daily records.")
    if len(idx)==0:
        raise ValueError("The CSV contains no observations.")
    s = pd.Series(pd.to_numeric(values, errors="coerce").to_numpy(), index=idx).sort_index()
    q = s.to_frame("provided_value").asfreq("MS")
    q.index.name = "date"
    q["provided_month"] = q.index.isin(idx)
    q["status"] = "Usable"
    q.loc[~q["provided_month"], "status"] = "Missing month"
    q.loc[q["provided_month"] & (~np.isfinite(q["provided_value"]) |
                                 (q["provided_value"] < 0)), "status"] = "Invalid monthly value"
    q["usable"] = q["status"].eq("Usable")
    q["observed"] = q["provided_value"].where(q["usable"])
    return q["observed"].rename("observed"), q


def csv_monthly(frame, frequency, min_coverage=0.90, today=None):
    """Use the existing date/observed schema for both daily and monthly CSV."""
    if not {"date","observed"}.issubset(frame.columns):
        raise ValueError("CSV must contain date and observed columns. Use YYYY-MM-DD dates.")
    if frame.empty:
        raise ValueError("The CSV contains no observations.")
    if frequency == "Monthly observations":
        return monthly_csv_quality(frame["date"], frame["observed"])
    if frequency != "Daily observations":
        raise ValueError("Unknown CSV frequency.")
    idx = _day_index(frame["date"])
    daily = pd.Series(pd.to_numeric(frame["observed"], errors="coerce").to_numpy(), index=idx)
    # In a daily CSV the file cannot establish whether a missing boundary day
    # was outside the requested interval, so evaluate all calendar days.
    return monthly_quality(daily, idx.min(), idx.max(), min_coverage,
                           requested_boundaries=False, today=today)


def contiguous_usable(y):
    """Trim unusable edges explicitly, but never bridge missing interior months."""
    first, last = y.first_valid_index(), y.last_valid_index()
    if first is None or last is None:
        raise ValueError("No usable months after data quality checks. Review the quality table.")
    series = y.loc[first:last].asfreq("MS")
    if series.isna().any():
        gaps = series[series.isna()].index.strftime("%b %Y")
        example = ", ".join(gaps[:6])
        raise ValueError(f"Your usable history contains {len(gaps)} interior gap(s), e.g. {example}. "
                         "Choose a continuous date range or correct the source data; no imputation is performed.")
    return series.rename("observed")
