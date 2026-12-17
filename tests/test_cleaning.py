import numpy as np
import pandas as pd
import pytest

from urbanflow.preprocessing import cleaning, transforms


def test_duplicates_and_names():
    frame = pd.DataFrame({"Speed (km/h)": [1, 1, 2]})
    out, removed = cleaning.drop_duplicates(frame)
    assert removed == 1 and len(out) == 2
    renamed, mapping = cleaning.normalize_columns(out)
    assert mapping == {"speed_km_h": "Speed (km/h)"} and list(renamed) == ["speed_km_h"]


def test_invalid_numbers_and_timestamps():
    values, invalid = cleaning.to_numeric(pd.Series(["1,200", "-", "abc", "45%"]))
    assert invalid == 1 and values.iloc[0] == 1200 and values.iloc[3] == 45 and np.isnan(values.iloc[1])
    _, bad = cleaning.parse_timestamps(pd.Series(["2000-01-01", "not a date", None]))
    assert bad == 1


@pytest.mark.parametrize("long_layout", [False, True])
def test_metr_layouts(long_layout):
    times = ["2000-01-01 00:00", "2000-01-01 00:05"]
    if long_layout:
        raw = pd.DataFrame({"timestamp": times * 2, "sensor_id": [1, 1, 2, 2], "speed": [50, 0, 40, None]})
    else:
        raw = pd.DataFrame({"timestamp": times, "1": [50, 0], "2": [40, None]})
    wide, summary = transforms.metr_to_wide(raw)
    assert wide.shape == (2, 2)
    assert summary["zero_values_set_missing"] == 1 and summary["missing_readings_after"] == 2
    assert len(transforms.wide_to_long(wide)) == 4


def test_unknown_layout():
    with pytest.raises(ValueError):
        transforms.metr_to_wide(pd.DataFrame({"a": [1]}))
