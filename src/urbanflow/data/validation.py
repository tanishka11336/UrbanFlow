"""Dataset profiling and data-dictionary helpers."""
import pandas as pd


def find_time_column(frame: pd.DataFrame) -> str | None:
    """Return the first column that looks like a timestamp, or None."""
    for col in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[col]):
            return col
    for col in frame.columns:
        name = str(col).strip().lower()
        if name in {"timestamp", "datetime", "date_time", "t0_timestamp", "date", "time", "unnamed: 0"}:
            sample = frame[col].dropna().head(50).astype(str)
            if len(sample) and pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9:
                return col
    return None


def profile(frame: pd.DataFrame, filename: str, source: str) -> dict:
    """Summarise the actual dimensions, gaps and date range of a table."""
    date_range = None
    time_col = find_time_column(frame)
    if time_col is not None:
        stamps = pd.to_datetime(frame[time_col], errors="coerce", format="mixed").dropna()
        if len(stamps):
            date_range = f"{stamps.min()} to {stamps.max()}"
    return {"filename": filename, "source": source, "rows": len(frame), "columns": frame.shape[1],
            "date_range": date_range, "missing_values": int(frame.isna().sum().sum())}


def column_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-column types, missing counts and an example value."""
    return pd.DataFrame({
        "column": [str(c) for c in frame.columns],
        "dtype": [str(t) for t in frame.dtypes],
        "missing": frame.isna().sum().to_numpy(),
        "example": [str(frame[c].dropna().iloc[0]) if frame[c].notna().any() else "" for c in frame.columns],
    })
