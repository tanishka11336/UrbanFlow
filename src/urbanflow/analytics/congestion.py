"""Project-defined low-speed proxy. This is NOT an official congestion score.

low_speed_share = readings with speed < threshold / non-missing readings * 100
"""
import numpy as np
import pandas as pd

from .traffic import DAY_NAMES


def _share_by(wide, keys) -> pd.Series:
    low = (wide < wide.attrs.get("threshold", np.inf)).sum(axis=1)
    counts = wide.notna().sum(axis=1)
    return low.groupby(keys).sum() / counts.groupby(keys).sum().replace(0, np.nan) * 100


def low_speed_share(wide, threshold: float, by: str) -> pd.Series:
    """Share (%) of readings below ``threshold`` grouped by 'hour', 'dayofweek', 'sensor' or 'timestamp'."""
    if by == "sensor":
        below = (wide < threshold).sum()
        return below / wide.count().replace(0, np.nan) * 100
    frame = wide.copy()
    frame.attrs["threshold"] = threshold
    keys = {"hour": wide.index.hour, "dayofweek": wide.index.day_of_week, "timestamp": wide.index}
    share = _share_by(frame, keys[by])
    if by == "dayofweek":
        share.index = [DAY_NAMES[i] for i in share.index]
    return share.rename("low_speed_share_pct")


def rush_and_weekend_summary(wide, threshold: float, rush_hours) -> pd.DataFrame:
    """Compare weekday/weekend and rush/non-rush mean speed and low-speed share."""
    hours, weekend = wide.index.hour, wide.index.day_of_week >= 5
    rush = np.zeros(len(wide), dtype=bool)
    for start, end in rush_hours:
        rush |= (hours >= start) & (hours < end)
    rows = []
    for day_label, day_mask in (("Weekday", ~weekend), ("Weekend", weekend)):
        for label, mask in (("Rush hours", day_mask & rush), ("Other hours", day_mask & ~rush)):
            values = wide[mask].to_numpy(dtype=float)
            values = values[~np.isnan(values)]
            if values.size:
                rows.append({"day_type": day_label, "window": label, "mean_speed": values.mean(),
                             "low_speed_share_pct": (values < threshold).mean() * 100,
                             "readings": int(values.size)})
    return pd.DataFrame(rows)


def top_periods(wide, threshold: float, n: int = 10) -> pd.DataFrame:
    """Timestamps with the largest share of sensors below the threshold."""
    share = low_speed_share(wide, threshold, "timestamp").dropna()
    top = share.sort_values(ascending=False).head(n)
    return pd.DataFrame({"timestamp": top.index, "low_speed_share_pct": top.to_numpy()})
