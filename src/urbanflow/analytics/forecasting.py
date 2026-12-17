"""Statistical baselines (not a trained AI model) with chronological evaluation."""
import numpy as np
import pandas as pd


class ForecastError(ValueError):
    """History is too short or timestamps are unusable."""


def regularize(series: pd.Series) -> tuple[pd.Series, pd.Timedelta]:
    """Place the series on its most common time step so that shifts are time-based."""
    if not isinstance(series.index, pd.DatetimeIndex) or series.index.hasnans:
        raise ForecastError("Forecasting needs valid timestamps.")
    series = series.sort_index()
    series = series[~series.index.duplicated()]
    if len(series) < 3:
        raise ForecastError("History is too short.")
    step = series.index.to_series().diff().dropna().mode().iloc[0]
    return series.asfreq(step), step


def baseline_predictions(series: pd.Series, horizon: int, window: int, season: int | None) -> pd.DataFrame:
    """Predict y[t] using only observations available at t - horizon."""
    known = series.shift(horizon)
    out = {"actual": series, "naive": known,
           "moving_average": known.rolling(window, min_periods=max(1, window // 2)).mean()}
    if season and season >= horizon and len(series) > 2 * season:
        out["seasonal_naive"] = series.shift(season)
    return pd.DataFrame(out)


def evaluate(series: pd.Series, horizon: int = 1, window: int = 12, test_fraction: float = 0.2,
             season_length: str = "7D", min_points: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score all baselines on the last ``test_fraction`` of the timeline.

    Every method is scored on the same timestamps. Returns (scores, test predictions).
    """
    if not 0 < test_fraction < 1 or horizon < 1 or window < 1:
        raise ForecastError("Check test fraction, horizon and window values.")
    series, step = regularize(series)
    if series.count() < min_points:
        raise ForecastError(f"Need at least {min_points} observations; found {series.count()}.")
    season = int(pd.Timedelta(season_length) / step)
    preds = baseline_predictions(series, horizon, window, season if season > 1 else None)
    split = int(len(preds) * (1 - test_fraction))
    test = preds.iloc[split:].dropna()
    if test.empty:
        raise ForecastError("No comparable test observations after removing gaps.")
    rows = []
    for name in test.columns.drop("actual"):
        error = test[name] - test["actual"]
        rows.append({"method": name, "MAE": float(error.abs().mean()),
                     "RMSE": float(np.sqrt((error ** 2).mean())), "test_points": len(test),
                     "test_start": test.index[0], "test_end": test.index[-1]})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True), test
