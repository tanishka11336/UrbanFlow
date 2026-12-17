"""File discovery and readers for CSV, Excel, Parquet and HDF5 sources."""
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
SUPPORTED = {".csv", ".xlsx", ".xls", ".parquet", ".h5", ".hdf5"}


class DataLoadError(Exception):
    """Raised with a user-readable message when a file cannot be loaded."""


def discover(folder: Path) -> list[Path]:
    """Return supported data files under ``folder`` (recursive, sorted)."""
    if not folder.is_dir():
        return []
    results = []
    for p in folder.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED:
            continue
        rel_parts = p.relative_to(folder).parts
        # Skip macOS AppleDouble/resource-fork files and hidden/cache directories.
        if p.name.startswith("._") or "__MACOSX" in rel_parts or any(part.startswith(".") for part in rel_parts):
            continue
        results.append(p)
    return sorted(results)


def _decode(values):
    return [v.decode() if isinstance(v, bytes) else v for v in values]


def read_hdf5(path: Path) -> pd.DataFrame:
    """Read a pandas fixed-format HDF5 table (the METR-LA.h5 layout) with h5py."""
    import h5py

    with h5py.File(path, "r") as handle:
        groups = [k for k in handle if isinstance(handle[k], h5py.Group) and "axis1" in handle[k]]
        if not groups:
            raise DataLoadError(f"{path.name}: unsupported HDF5 layout (keys: {list(handle)}).")
        group = handle[groups[0]]
        index = group["axis1"][:]
        # pandas stores datetimes as integers with the unit recorded in the 'kind' attribute.
        kind = group["axis1"].attrs.get("kind", b"")
        kind = kind.decode() if isinstance(kind, bytes) else str(kind)
        if kind.startswith("datetime"):
            unit = kind[kind.find("[") + 1:-1] if "[" in kind else "ns"
            index = pd.to_datetime(index, unit=unit)
        frames = []
        block = 0
        while f"block{block}_values" in group:
            frames.append(pd.DataFrame(group[f"block{block}_values"][:], index=index,
                                       columns=_decode(group[f"block{block}_items"][:])))
            block += 1
        if not frames:
            raise DataLoadError(f"{path.name}: no data blocks found.")
        frame = pd.concat(frames, axis=1)[_decode(group["axis0"][:])]
    return frame.rename_axis("timestamp").reset_index()


def read_table(path: Path, nrows: int | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """Read any supported file into a DataFrame, raising DataLoadError on failure."""
    path = Path(path)
    suffix = path.suffix.lower()
    if not path.is_file():
        raise DataLoadError(f"File not found: {path}")
    if suffix not in SUPPORTED:
        raise DataLoadError(f"Unsupported file type '{suffix}' for {path.name}.")
    try:
        if suffix == ".csv":
            try:
                return pd.read_csv(path, nrows=nrows, usecols=columns, low_memory=False)
            except UnicodeDecodeError:
                return pd.read_csv(path, nrows=nrows, usecols=columns, low_memory=False, encoding="latin-1")
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path, nrows=nrows)
        frame = pd.read_parquet(path, columns=columns) if suffix == ".parquet" else read_hdf5(path)
        if isinstance(frame.index, pd.DatetimeIndex):
            frame = frame.rename_axis("timestamp").reset_index()
        return frame if nrows is None else frame.head(nrows)
    except DataLoadError:
        raise
    except Exception as exc:
        log.exception("Failed to read %s", path)
        raise DataLoadError(f"Could not read {path.name}: {exc}") from exc
