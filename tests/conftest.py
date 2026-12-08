import json
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def as_array(v):
    """JSON list (null for missing) to a float array."""
    if isinstance(v, list) and v and isinstance(v[0], list):
        return np.array([[np.nan if x is None else x for x in row] for row in v], dtype=float)
    if isinstance(v, list):
        return np.array([np.nan if x is None else x for x in v], dtype=float)
    return np.array(np.nan if v is None else v, dtype=float)


def rel_gap(a, b):
    """Largest absolute gap, relative to the largest absolute reference value (as in WH's tests)."""
    a, b = np.ravel(as_array(a) if isinstance(a, list) else a), np.ravel(as_array(b) if isinstance(b, list) else b)
    assert a.shape == b.shape
    mask = ~(np.isnan(a) & np.isnan(b))
    assert np.array_equal(np.isnan(a), np.isnan(b)), "missing values differ"
    return float(np.max(np.abs(a[mask] - b[mask])) / np.max(np.abs(b[mask])))


@pytest.fixture(scope="session")
def ref_1d():
    with open(FIXTURES / "ref-wh-3.0.0-1d.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def ref_2d():
    with open(FIXTURES / "ref-wh-3.0.0-2d.json", encoding="utf-8") as f:
        return json.load(f)
