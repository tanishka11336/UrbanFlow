"""Reproducible cleaning steps. Missing values are flagged, never zero-filled."""
import re

import pandas as pd

MISSING_TOKENS = {"", "-", "--", "na", "n/a", "nan", "null", "none", "..", "nil"}


def normalize_name(name) -> str:
    """'Speed (km/h)' -> 'speed_km_h'. Originals are kept in the returned mapping."""
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_") or "column"


def normalize_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    mapping, seen = {}, {}
    names = []
    for col in frame.columns:
        base = normalize_name(col)
        seen[base] = seen.get(base, 0) + 1
        name = base if seen[base] == 1 else f"{base}_{seen[base]}"
        names.append(name)
        mapping[name] = str(col)
    out = frame.copy()
    out.columns = names
    return out, mapping


def drop_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    out = frame.drop_duplicates().reset_index(drop=True)
    return out, len(frame) - len(out)


def to_numeric(series: pd.Series) -> tuple[pd.Series, int]:
    """Parse numbers like '1,234' or '45%'. Returns (values, count of invalid entries)."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float), 0
    text = series.astype("string").str.strip()
    text = text.mask(text.str.lower().isin(MISSING_TOKENS))
    values = pd.to_numeric(text.str.replace(r"[,%]", "", regex=True), errors="coerce")
    return values.astype(float), int((values.isna() & text.notna()).sum())


def parse_timestamps(series: pd.Series) -> tuple[pd.Series, int]:
    """Returns (timestamps, count of present-but-unparseable values)."""
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    return parsed, int((parsed.isna() & series.notna()).sum())
