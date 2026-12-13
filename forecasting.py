"""Predict four weekly totals from a single series with time-ordered backtests."""

from datetime import timedelta

import numpy as np
import pandas as pd

HORIZON = 4
MIN_FIT = 16
MIN_WEEKS = MIN_FIT + 2 * HORIZON
MAX_WEEKS = 104


def weekly_totals(frame, date, measure):
    """Use end-aligned weeks so a partial calendar week never becomes a full target."""
    if not date or date not in frame:
        raise ValueError(
            "Choose a dataset with a date column. Use dates like 2025-01-31."
        )
    if (
        not measure
        or measure not in frame
        or not pd.api.types.is_numeric_dtype(frame[measure])
    ):
        raise ValueError(
            "Choose a numeric column that can be summed, such as Revenue or Units."
        )
    day = frame[date].dt.normalize()
    if day.isna().any():
        raise ValueError(
            "Some rows are missing a date. Fill in the dates or filter out those rows."
        )
    last = day.max().date()
    available = ((last - day.min().date()).days + 1) // 7
    count = min(available, MAX_WEEKS)
    if count < MIN_WEEKS:
        raise ValueError(
            f"Use at least {MIN_WEEKS} weeks of data. Your current selection spans {available} full weeks. Try a wider date range."
        )
    age = last.toordinal() - day.map(lambda x: x.toordinal())
    week = count - 1 - age // 7
    keep = week >= 0
    values = frame.loc[keep, measure]
    if not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError(
            "Some values are missing or invalid. Check the selected measure in Dataset."
        )
    totals = values.groupby(week[keep]).sum().reindex(range(count))
    if totals.isna().any():
        raise ValueError(
            "At least one whole week has no records. Verify the missing weeks or choose a continuous date range."
        )
    if not np.isfinite(totals).all() or totals.abs().max() > 1e24:
        raise ValueError(
            "Weekly totals are too large for this model. Rescale the measure and try again."
        )
    if last.toordinal() + 28 > last.max.toordinal():
        raise ValueError("There is no room for four more weeks after this date.")
    ends = [
        (last + timedelta(weeks=i + 1 - count)).isoformat()
        for i in range(count + HORIZON)
    ]
    return totals.to_numpy(dtype=float), ends, int(count * 7 - day[keep].nunique())


def predict(history):
    """Train direct multi-output Ridge regression using only data before the cutoff."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def features(i):
        return [i, history[i - 1], history[i - 4 : i].mean()]

    # An origin i targets [i, i+4). All of its labels must precede the cutoff.
    origins = range(4, len(history) - HORIZON + 1)
    x = [features(i) for i in origins]
    y = [history[i : i + HORIZON] for i in origins]
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(x, y)
    estimates = model.predict([features(len(history))])[0]
    baseline = np.full(HORIZON, history[-4:].mean())
    return estimates, baseline


def backtest(y):
    """Score up to four non-overlapping forecasts, retraining at each origin."""
    splits = min(4, (len(y) - MIN_FIT) // HORIZON)
    if splits < 2:
        raise ValueError("At least two validation periods are needed.")
    rows = []
    for start in range(len(y) - splits * HORIZON, len(y), HORIZON):
        forecast, baseline = predict(y[:start])
        actual = y[start : start + HORIZON]
        rows.extend(zip(actual, forecast, baseline))
    detail = np.asarray(rows)
    errors = np.abs(detail[:, :1] - detail[:, 1:]).mean(axis=0)
    return detail, errors


def weekly_forecast(frame, date, measure):
    """Return data for the plot, the downloadable table and the audit view."""
    y, ends, missing = weekly_totals(frame, date, measure)
    scores, errors = backtest(y)
    estimate, baseline = predict(y)
    n = len(y)
    start = n - len(scores)
    return {
        "weeks": n,
        "missingDays": missing,
        "previous": float(y[-HORIZON:].sum()),
        "history": list(map(list, zip(ends[:n], y.tolist()))),
        "future": [
            [ends[n + i], float(estimate[i]), float(baseline[i])]
            for i in range(HORIZON)
        ],
        "mae": errors.tolist(),
        "validation": [
            [ends[start + i], *row] for i, row in enumerate(scores.tolist())
        ],
    }


def forecast_frame(result, measure):
    out = pd.DataFrame(
        result["future"], columns=["Week ending", "Ridge estimate", "4-week mean"]
    )
    out.insert(1, "Measure", measure)
    return out.round(2)
