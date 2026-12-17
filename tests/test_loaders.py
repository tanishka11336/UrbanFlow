import h5py
import numpy as np
import pandas as pd
import pytest

from urbanflow.data import loaders, validation


def test_csv_profile(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("timestamp,s1\n2000-01-01 00:00,5\n2000-01-01 00:05,\n")
    frame = loaders.read_table(path)
    info = validation.profile(frame, path.name, "test-only")
    assert (info["rows"], info["columns"], info["missing_values"]) == (2, 2, 1)
    assert info["date_range"].startswith("2000-01-01 00:00")


@pytest.mark.parametrize("unit", ["ns", "us"])
def test_hdf5_pandas_layout(tmp_path, unit):
    path = tmp_path / "t.h5"
    stamps = pd.date_range("2000-01-01", periods=3, freq="5min").as_unit(unit)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("df")
        group["axis0"] = np.array([b"101", b"102"])
        group["axis1"] = stamps.asi8
        group["axis1"].attrs["kind"] = f"datetime64[{unit}]".encode()
        group["block0_items"] = np.array([b"101", b"102"])
        group["block0_values"] = np.arange(6.0).reshape(3, 2)
    frame = loaders.read_table(path)
    assert list(frame.columns) == ["timestamp", "101", "102"]
    assert list(frame["timestamp"]) == list(stamps)


def test_bad_inputs(tmp_path):
    with pytest.raises(loaders.DataLoadError):
        loaders.read_table(tmp_path / "missing.csv")
    bad = tmp_path / "x.pdf"
    bad.write_text("x")
    with pytest.raises(loaders.DataLoadError):
        loaders.read_table(bad)
    assert loaders.discover(tmp_path / "nope") == []


def test_discover_ignores_macosx_and_dot_underscore(tmp_path):
    real = tmp_path / "real.csv"
    real.write_text("a\n1\n")
    (tmp_path / "._real.csv").write_bytes(b"\x00\x05\x16\x07Mac OS X")
    mac_dir = tmp_path / "__MACOSX"
    mac_dir.mkdir()
    (mac_dir / "._real.csv").write_bytes(b"\x00\x05\x16\x07Mac OS X")
    assert loaders.discover(tmp_path) == [real]
