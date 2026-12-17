import pandas as pd
import pytest

from urbanflow import pipeline
from urbanflow.analytics import city_comparison, congestion, traffic


def test_stats_and_filters(wide):
    ranked = traffic.sensor_stats(wide)
    assert ranked["mean"].is_monotonic_increasing
    day = traffic.filter_wide(wide, ["a"], "2000-01-03", "2000-01-03")
    assert day.shape == (24, 1)
    assert traffic.overall_stats(day)["mean"] == pytest.approx(wide["a"].iloc[:24].mean())
    assert traffic.weekday_hour_matrix(wide).shape == (7, 24)


def test_low_speed_proxy():
    wide = pd.DataFrame({"a": [10.0, 50.0], "b": [20.0, None]},
                        index=pd.to_datetime(["2000-01-01 08:00", "2000-01-01 09:00"]))
    share = congestion.low_speed_share(wide, 30, "hour")
    assert share.loc[8] == 100 and share.loc[9] == 0
    assert congestion.low_speed_share(wide, 30, "sensor")["a"] == 50
    assert congestion.top_periods(wide, 30, 1)["low_speed_share_pct"].iloc[0] == 100


def test_city_mapping(tmp_path):
    for name in ("alpha", "beta"):
        (tmp_path / f"{name}.csv").write_text(
            "Date,Time,Speed (mph),Congestion Level,Travel time per 10 km\n"
            "2000-01-01,08:00,10,50%,12 min 30 s\n")
    table, _ = pipeline.load_tomtom(sorted(tmp_path.glob("*.csv")))
    summary = city_comparison.city_summary(city_comparison.common_period(table))
    assert list(summary["city"]) == ["alpha", "beta"]
    assert summary["speed"].iloc[0] == pytest.approx(16.09344)
    assert summary["travel_time_per_10km"].iloc[0] == 12.5
    assert "free_flow_speed" not in summary


def test_no_overlap():
    frame = pd.DataFrame({"city": ["a", "b"], "timestamp": pd.to_datetime(["2000-01-01", "2001-01-01"])})
    with pytest.raises(ValueError):
        city_comparison.common_period(frame)


def test_tomtom_iso_time_and_region_label(tmp_path):
    csv_path = tmp_path / "sample_tomtom.csv"
    csv_path.write_text(
        "Region index,Region label,Time,Speed [kmh],Free flow speed [kmh],Congestion level [%],Travel time per 10 km [min]\n"
        "0,Cook County,2025-01-01T08:00,40.0,60.0,50,15.0\n"
    )
    table, messages = pipeline.load_tomtom([csv_path])
    assert messages == []
    assert list(table["city"]) == ["Cook County"]
    assert pd.api.types.is_datetime64_any_dtype(table["timestamp"])


def test_metr_timeseries_skips_sensor_locations(tmp_path):
    sg = tmp_path / "sensor_graph"
    sg.mkdir()
    (sg / "sensor_locations.csv").write_text("sensor_id,latitude,longitude\n1,34.1,-118.2\n")
    ts = tmp_path / "val.parquet"
    pd.DataFrame({"node_id": [0, 1], "t0_timestamp": ["2012-05-01T00:00:00", "2012-05-01T00:00:00"], "x_t+0_d0": [60.0, 55.0]}).to_parquet(ts)
    assert pipeline.metr_timeseries_files(tmp_path) == [ts]
    wide, _ = pipeline.load_metr(ts)
    assert wide.shape == (1, 2)
