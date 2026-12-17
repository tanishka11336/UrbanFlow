"""Speed analytics on a wide (timestamp x sensor) table. Speed is not traffic volume."""
import numpy as np
import pandas as pd

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def filter_wide(wide, sensors=None, start=None, end=None):
    """Filter by sensor list and inclusive calendar dates."""
    out = wide
    if start is not None:
        out = out[out.index >= pd.Timestamp(start)]
    if end is not None:
        out = out[out.index < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return out[list(sensors)] if sensors else out


def overall_stats(wide) -> dict:
    values = wide.to_numpy(dtype=float)
    values = values[~np.isnan(values)]
    if not values.size:
        return {}
    p5, p25, p50, p75, p95 = np.percentile(values, [5, 25, 50, 75, 95])
    return {"readings": int(values.size), "mean": values.mean(), "median": p50, "min": values.min(),
            "max": values.max(), "p5": p5, "p25": p25, "p75": p75, "p95": p95}


def sensor_stats(wide) -> pd.DataFrame:
    """Per-sensor statistics, slowest mean speed first."""
    table = pd.DataFrame({"mean": wide.mean(), "median": wide.median(), "min": wide.min(),
                          "max": wide.max(), "readings": wide.count(),
                          "missing_pct": wide.isna().mean() * 100})
    return table.rename_axis("sensor_id").sort_values("mean").reset_index()


def network_series(wide) -> pd.Series:
    """Mean speed across the selected sensors at each timestamp."""
    return wide.mean(axis=1)


def period_stats(wide, by: str) -> pd.DataFrame:
    """Statistics of all readings grouped by 'hour', 'dayofweek' or 'date'."""
    keys = {"hour": wide.index.hour, "dayofweek": wide.index.day_of_week, "date": wide.index.date}
    rows = []
    for key, group in wide.groupby(keys[by]):
        stats = overall_stats(group)
        if stats:
            rows.append({by: DAY_NAMES[key] if by == "dayofweek" else key,
                         **{k: stats[k] for k in ("mean", "median", "min", "max", "readings")}})
    return pd.DataFrame(rows)


def weekday_hour_matrix(wide) -> pd.DataFrame:
    series = network_series(wide)
    matrix = series.groupby([series.index.day_of_week, series.index.hour]).mean().unstack()
    matrix.index = [DAY_NAMES[i] for i in matrix.index]
    return matrix
