import pandas as pd
import pytest

from urbanflow.analytics import accidents


@pytest.fixture
def table():
    """Test-only invented values."""
    return pd.DataFrame({"Sl. No.": [1, 2, None], "State/UT": ["A", "B", "Total"],
                         "Accidents 2000": ["1,000", "200", "1,200"],
                         "Accidents 2001": [900, 300, 1200], "Killed 2001": [90, 60, 150]})


def test_columns_and_ranking(table):
    assert accidents.label_columns(table) == ["State/UT"]
    assert "Sl. No." not in accidents.value_columns(table)
    ranked = accidents.ranking(table, "State/UT", "Accidents 2000")
    assert list(ranked["State/UT"]) == ["A", "B"]


def test_change_and_ratio(table):
    change = accidents.yoy_change(table, "State/UT", "Accidents 2000", "Accidents 2001")
    assert change.set_index("State/UT").loc["B", "change_pct"] == 50
    ratio = accidents.ratio_table(table, "State/UT", "Killed 2001", "Accidents 2001")
    assert ratio.set_index("State/UT").loc["A", "per_100"] == 10
    with pytest.raises(ValueError):
        accidents.ratio_table(table, "State/UT", "Killed 2001", "Accidents 2000")


def test_trend(table):
    trend = accidents.trend_table(table, "State/UT", ["Accidents 2000", "Accidents 2001"], ["A"])
    assert list(trend.index) == ["2000", "2001"] and list(trend["A"]) == [1000, 900]
