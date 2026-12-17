"""Load-and-clean steps shared by the dashboard and the command line."""
import json
from pathlib import Path

import pandas as pd

from .analytics import city_comparison
from .data import loaders
from .preprocessing import cleaning, transforms

HF_METR_COLUMNS = ["node_id", "t0_timestamp", "x_t+0_d0"]
METR_METADATA_FILES = {"sensor_locations.csv", "distances.csv"}


def metr_timeseries_files(folder: Path) -> list[Path]:
    """Return METR-LA speed time-series files, excluding sensor-graph lookup tables."""
    candidates = [
        p for p in loaders.discover(folder)
        if p.name.lower() not in METR_METADATA_FILES and "sensor_graph" not in p.parts
    ]
    preferred = {"metr_la_hf.parquet": 0, "val.parquet": 1, "test.parquet": 2, "train.parquet": 3}
    return sorted(candidates, key=lambda p: (preferred.get(p.name.lower(), 10), str(p)))


def load_metr(path: Path, zero_is_missing: bool = True):
    path = Path(path)
    columns = None
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        schema_cols = set(pq.read_schema(path).names)
        if set(HF_METR_COLUMNS) <= schema_cols:
            columns = HF_METR_COLUMNS
    return transforms.metr_to_wide(loaders.read_table(path, columns=columns), zero_is_missing)


def load_sensor_locations(folder: Path) -> pd.DataFrame | None:
    """Load METR-LA sensor coordinates mapped to both node_id (0..N) and original sensor_id."""
    loc_paths = [p for p in loaders.discover(folder) if p.name.lower() == "sensor_locations.csv"]
    if not loc_paths:
        return None
    locs = pd.read_csv(loc_paths[0])
    if not {"sensor_id", "latitude", "longitude"} <= set(locs.columns):
        return None
    locs["real_sensor_id"] = locs["sensor_id"].astype(str)
    mapping_paths = list(folder.rglob("adj_mx_mapping.json"))
    if mapping_paths:
        try:
            sensor_ids = json.loads(mapping_paths[0].read_text(encoding="utf-8")).get("sensor_ids", [])
            node_map = {str(sid): str(idx) for idx, sid in enumerate(sensor_ids)}
            locs["node_id"] = locs["real_sensor_id"].map(node_map)
        except Exception:
            locs["node_id"] = locs.index.astype(str)
    else:
        locs["node_id"] = locs.index.astype(str)
    return locs[["node_id", "real_sensor_id", "latitude", "longitude"]].dropna(subset=["latitude", "longitude"])


def load_tomtom(paths: list[Path]):
    """Combine city files. Returns (table or None, messages); bad files do not stop the rest."""
    tables, messages = [], []
    for path in paths:
        try:
            table, warnings = city_comparison.standardize(loaders.read_table(path), path.stem)
        except (loaders.DataLoadError, ValueError) as exc:
            messages.append(f"{path.name}: {exc}")
            continue
        tables.append(table.assign(source_file=path.name))
        messages += [f"{path.name}: {w}" for w in warnings]
    return (pd.concat(tables, ignore_index=True) if tables else None), messages


def load_accident_table(path: Path):
    """Cleaned India table. Original headers are kept because they carry years and definitions."""
    raw = loaders.read_table(path).dropna(axis=1, how="all").dropna(how="all")
    table, duplicates = cleaning.drop_duplicates(raw)
    return table, {"rows_before": len(raw), "rows_after": len(table), "duplicate_rows_removed": duplicates}
