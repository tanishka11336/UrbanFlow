import pandas as pd
import pytest

from urbanflow.analytics import forecasting


def test_chronological_scores():
    series = pd.Series(range(400), index=pd.date_range("2000-01-01", periods=400, freq="h"), dtype=float)
    scores, preds = forecasting.evaluate(series, window=3, season_length="1D")
    result = scores.set_index("method")
    assert result.loc["naive", "MAE"] == 1 and result.loc["naive", "RMSE"] == 1
    assert result.loc["moving_average", "MAE"] == 2
    assert result.loc["seasonal_naive", "MAE"] == 24
    assert preds.index.min() == series.index[320]


def test_no_future_leakage(wide):
    series = wide["a"]
    changed = series.copy()
    changed.iloc[-1] += 100
    a = forecasting.baseline_predictions(series, 2, 4, 24).drop(columns="actual")
    b = forecasting.baseline_predictions(changed, 2, 4, 24).drop(columns="actual")
    pd.testing.assert_frame_equal(a, b)


def test_too_short():
    series = pd.Series([1.0] * 10, index=pd.date_range("2000-01-01", periods=10, freq="h"))
    with pytest.raises(forecasting.ForecastError):
        forecasting.evaluate(series)
    with pytest.raises(forecasting.ForecastError):
        forecasting.evaluate(pd.Series([1.0] * 200))
