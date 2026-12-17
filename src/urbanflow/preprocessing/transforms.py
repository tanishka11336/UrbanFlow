"""Turn confirmed source layouts into analysis-ready tables."""
import pandas as pd

from .cleaning import drop_duplicates, parse_timestamps, to_numeric
from ..data.validation import find_time_column

LONG_ALIASES = {
    "sensor": ("sensor_id", "node_id", "sensor"),
    "value": ("speed", "value", "traffic_speed", "x_t+0_d0"),
}


def metr_to_wide(frame: pd.DataFrame, zero_is_missing: bool = True) -> tuple[pd.DataFrame, dict]:
    """Return a timestamp-indexed table with one speed column per sensor, plus a cleaning summary.

    Accepts wide layouts (timestamp + sensor columns) or long layouts
    (timestamp, sensor id, speed). Anything else raises ValueError.
    """
    time_col = find_time_column(frame)
    if time_col is None:
        raise ValueError(f"No timestamp column found. Columns: {[str(c) for c in frame.columns][:10]}")
    rows_before = len(frame)
    frame, duplicates = drop_duplicates(frame)
    lower = {str(c).lower(): c for c in frame.columns}
    sensor = next((lower[a] for a in LONG_ALIASES["sensor"] if a in lower), None)
    value = next((lower[a] for a in LONG_ALIASES["value"] if a in lower), None)
    stamps, bad_times = parse_timestamps(frame[time_col])
    frame = frame.assign(**{time_col: stamps}).dropna(subset=[time_col])

    invalid = conflicting = 0
    if sensor is not None and value is not None:
        values, invalid = to_numeric(frame[value])
        long = pd.DataFrame({"timestamp": frame[time_col], "sensor_id": frame[sensor].astype(str),
                             "speed": values})
        conflicting = int(long.duplicated(["timestamp", "sensor_id"]).sum())
        wide = long.drop_duplicates(["timestamp", "sensor_id"]).pivot(
            index="timestamp", columns="sensor_id", values="speed")
    else:
        columns = {}
        for col in frame.columns:
            if col == time_col:
                continue
            values, bad = to_numeric(frame[col])
            if values.notna().any():
                columns[str(col)] = values
                invalid += bad
        if not columns:
            raise ValueError("No numeric sensor columns found.")
        wide = pd.DataFrame(columns).set_axis(pd.DatetimeIndex(frame[time_col]), axis=0)
        conflicting = int(wide.index.duplicated().sum())
        wide = wide[~wide.index.duplicated()]

    wide = wide.sort_index().rename_axis(index="timestamp", columns="sensor_id")
    negative = int((wide < 0).sum().sum())
    zeros = int((wide == 0).sum().sum())
    wide = wide.mask(wide < 0)
    if zero_is_missing:
        wide = wide.mask(wide == 0)
    summary = {
        "rows_before": rows_before, "timestamps_after": len(wide), "sensors": wide.shape[1],
        "duplicate_rows_removed": duplicates, "repeated_timestamp_keys_removed": conflicting,
        "unparseable_timestamps": bad_times, "invalid_numeric_values": invalid,
        "negative_values_set_missing": negative,
        "zero_values_set_missing": zeros if zero_is_missing else 0,
        "missing_readings_after": int(wide.isna().sum().sum()),
    }
    return wide, summary


def wide_to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Tidy (timestamp, sensor_id, speed) table; missing readings stay missing."""
    return wide.reset_index().melt(id_vars="timestamp", var_name="sensor_id", value_name="speed")
