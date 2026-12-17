"""India road-accident aggregates. No coordinates or street-level detail are assumed."""
import re

import numpy as np
import pandas as pd

from ..preprocessing.cleaning import to_numeric

# Summary rows must be excluded from rankings, otherwise they double count.
TOTAL_PATTERN = r"^(?:grand\s+|sub[\s-]*)?total|^all[\s-]*india|^india$|^%\s*share"
YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def label_columns(frame: pd.DataFrame) -> list[str]:
    """Text columns that can act as state / category labels."""
    labels = []
    for col in frame.columns:
        values, invalid = to_numeric(frame[col])
        if invalid > 0.5 * max(1, frame[col].notna().sum()):
            labels.append(col)
    return labels


def value_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric columns, excluding serial numbers."""
    labels = set(label_columns(frame))
    serial = re.compile(r"^\s*(s[l]?\.?\s*n[o]?\.?|sr\.?\s*no\.?|serial.*|rank.*)\s*$", re.I)
    return [c for c in frame.columns if c not in labels and not serial.match(str(c))]


def split_totals(frame: pd.DataFrame, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = frame[label].astype(str).str.strip().str.lower().str.contains(TOTAL_PATTERN, regex=True)
    return frame[~mask], frame[mask]


def year_of(column) -> int | None:
    """Year in a column header, only if exactly one year appears."""
    years = YEAR.findall(str(column))
    return int(years[0]) if len(years) == 1 else None


def ranking(frame: pd.DataFrame, label: str, value: str, top: int | None = None) -> pd.DataFrame:
    """Rank labels by a reported value, excluding total rows."""
    body, _ = split_totals(frame, label)
    out = pd.DataFrame({label: body[label], value: to_numeric(body[value])[0]}).dropna()
    out = out.sort_values(value, ascending=False).reset_index(drop=True)
    return out.head(top) if top else out


def yoy_change(frame: pd.DataFrame, label: str, earlier: str, later: str) -> pd.DataFrame:
    """Percentage change between two comparable year columns: (later - earlier) / earlier * 100."""
    body, _ = split_totals(frame, label)
    a, b = to_numeric(body[earlier])[0], to_numeric(body[later])[0]
    out = pd.DataFrame({label: body[label], earlier: a, later: b,
                        "change_pct": (b - a) / a.replace(0, np.nan) * 100})
    return out.dropna().sort_values("change_pct", ascending=False).reset_index(drop=True)


def trend_table(frame: pd.DataFrame, label: str, columns: list[str], names) -> pd.DataFrame:
    """Year (rows) by state/category (columns) from year-named value columns."""
    body = frame[frame[label].isin(list(names))].drop_duplicates(label).set_index(label)
    out = pd.DataFrame({year_of(c): to_numeric(body[c])[0] for c in columns}).T
    out.index = out.index.astype(str)
    return out


def ratio_table(frame: pd.DataFrame, label: str, numerator: str, denominator: str) -> pd.DataFrame:
    """numerator per 100 units of denominator, e.g. fatalities per 100 accidents.

    Refuses columns whose headers name different years.
    """
    y1, y2 = year_of(numerator), year_of(denominator)
    if y1 and y2 and y1 != y2:
        raise ValueError(f"Columns refer to different years ({y1} vs {y2}); ratio is not meaningful.")
    body, _ = split_totals(frame, label)
    num, den = to_numeric(body[numerator])[0], to_numeric(body[denominator])[0]
    out = pd.DataFrame({label: body[label], numerator: num, denominator: den,
                        "per_100": num / den.replace(0, np.nan) * 100})
    return out.dropna().sort_values("per_100", ascending=False).reset_index(drop=True)
