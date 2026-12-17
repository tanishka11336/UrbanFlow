"""TomTom city-level indicators. Columns are mapped only when they exist in the file."""
import re

import pandas as pd

from ..preprocessing.cleaning import normalize_columns, to_numeric

INDICATORS = ("speed", "free_flow_speed", "congestion_level", "travel_time_per_10km")
MPH_TO_KMH = 1.609344


def match_columns(columns) -> dict:
    """Map normalised source column names to UrbanFlow indicator names."""
    found = {}
    for col in columns:
        if "free" in col and "speed" in col:
            key = "free_flow_speed"
        elif "congestion" in col:
            key = "congestion_level"
        elif "travel" in col and "10" in col:
            key = "travel_time_per_10km"
        elif "speed" in col:
            key = "speed"
        elif col in {"city", "city_name"}:
            key = "city"
        elif col in {"region_label", "region"}:
            key = "region"
        elif col in {"datetime", "timestamp", "date_time"}:
            key = "timestamp"
        elif col == "date":
            key = "date"
        elif col in {"time", "hour"}:
            key = "time"
        else:
            continue
        found.setdefault(key, col)
    return found


def _minutes(series: pd.Series, column: str) -> pd.Series:
    """Travel time in minutes from '12 min 30 s' text or numbers with a unit in the header."""
    if not pd.api.types.is_numeric_dtype(series):
        text = series.astype("string").str.lower()
        if text.str.contains("min", na=False).any():
            mins = pd.to_numeric(text.str.extract(r"(\d+(?:\.\d+)?)\s*min")[0], errors="coerce")
            secs = pd.to_numeric(text.str.extract(r"(\d+(?:\.\d+)?)\s*s(?:ec)?\b")[0], errors="coerce")
            return mins.astype(float) + secs.astype(float).fillna(0) / 60
    values = to_numeric(series)[0]
    return values / 60 if re.search(r"(^|_)(s|sec|secs|seconds)($|_)", column) else values


def standardize(raw: pd.DataFrame, default_city: str) -> tuple[pd.DataFrame, list[str]]:
    """Return (table with standard names, warnings). Speeds are converted to km/h when labelled."""
    frame, originals = normalize_columns(raw.drop_duplicates())
    found = match_columns(frame.columns)
    warnings = []
    out = pd.DataFrame(index=frame.index)
    city_col = found.get("city") or found.get("region")
    out["city"] = frame[city_col].astype(str) if city_col else default_city
    if not city_col:
        warnings.append(f"No city column; city '{default_city}' taken from the file name.")
    if "timestamp" in found:
        out["timestamp"] = pd.to_datetime(frame[found["timestamp"]], errors="coerce", format="mixed")
    elif "date" in found:
        text = frame[found["date"]].astype(str)
        if "time" in found:
            clock = frame[found["time"]].astype(str)
            clock = clock.where(~clock.str.fullmatch(r"\d{1,2}"), clock + ":00")
            text = text + " " + clock
        out["timestamp"] = pd.to_datetime(text, errors="coerce", format="mixed")
    elif "time" in found:
        parsed = pd.to_datetime(frame[found["time"]], errors="coerce", format="mixed")
        if parsed.notna().any():
            out["timestamp"] = parsed
        else:
            warnings.append("No date/time column recognised; period comparisons are unavailable.")
    else:
        warnings.append("No date/time column recognised; period comparisons are unavailable.")
    for name in INDICATORS:
        if name not in found:
            warnings.append(f"Field not present: {name}.")
            continue
        col = found[name]
        if name == "travel_time_per_10km":
            out[name] = _minutes(frame[col], col)
            continue
        values, invalid = to_numeric(frame[col])
        if invalid:
            warnings.append(f"{invalid} invalid values in '{originals[col]}'.")
        if name.endswith("speed"):
            if "mph" in col or "mi_h" in col:
                values = values * MPH_TO_KMH
            elif not re.search(r"km_h|kmh|kph", col):
                warnings.append(f"Unit of '{originals[col]}' is not stated; confirm it is km/h.")
        out[name] = values
    if not any(n in out for n in INDICATORS):
        raise ValueError(f"No recognised indicator columns. Columns found: {list(originals.values())}")
    return out, warnings


def common_period(frame: pd.DataFrame) -> pd.DataFrame:
    """Restrict all cities to the date range that every city covers."""
    if "timestamp" not in frame:
        raise ValueError("No timestamps; periods cannot be aligned.")
    dated = frame.dropna(subset=["timestamp"])
    spans = dated.groupby("city")["timestamp"].agg(["min", "max"])
    start, end = spans["min"].max(), spans["max"].min()
    if pd.isna(start) or start > end:
        raise ValueError("The cities have no overlapping period, so they are not directly comparable.")
    return dated[dated["timestamp"].between(start, end)]


def city_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean of each indicator per city; indicators a city lacks stay blank."""
    cols = [c for c in INDICATORS if c in frame]
    return frame.groupby("city")[cols].mean().reset_index()


def weekday_weekend(frame: pd.DataFrame, indicator: str) -> pd.DataFrame:
    """Mean indicator per city for weekdays and weekends."""
    data = frame.dropna(subset=["timestamp", indicator])
    day_type = data["timestamp"].dt.dayofweek.map(lambda d: "Weekend" if d >= 5 else "Weekday")
    return data.groupby(["city", day_type.rename("day_type")])[indicator].mean().unstack().reset_index()


def hourly_profile(frame: pd.DataFrame, indicator: str) -> pd.DataFrame:
    data = frame.dropna(subset=["timestamp", indicator])
    return data.groupby([data["timestamp"].dt.hour.rename("hour"), "city"])[indicator].mean().unstack()
