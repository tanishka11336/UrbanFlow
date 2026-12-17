"""All data built in the tests is SYNTHETIC and TEST-ONLY. It is never read by the app."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


@pytest.fixture
def wide():
    index = pd.date_range("2000-01-03", periods=24 * 28, freq="h")
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.uniform(10, 60, (len(index), 3)), index=index,
                        columns=pd.Index(["a", "b", "c"], name="sensor_id"))
