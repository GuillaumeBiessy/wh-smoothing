"""Parity of to_frame() with output_to_df() of the R package WH 3.0.0, and of the contour levels of plot()
with those of contour() in WH's plot method, in one and two dimensions.

The positions are compared exactly (they are the inputs, not computations). The other columns are compared
one by one, each relative to its own largest reference value, with the tolerances of the fit they come from
(tests/test_parity_1d.py and tests/test_parity_predict.py): 1e-10 at fixed smoothing parameters (regression,
and maximum likelihood without step-halving), 1e-5 at selected ones. Missing values must sit on the same rows.
The contour levels port pretty() of R: they are compared on the range of WH's own column, at 1e-12 relative.
"""

import json
import warnings

import numpy as np
import pytest
from conftest import FIXTURES, as_array, rel_gap

from wh_smoothing import wh
from wh_smoothing._plot import pretty


def _cases(dim):
    with open(FIXTURES / f"ref-wh-3.0.0-{dim}.json", encoding="utf-8") as f:
        ref = json.load(f)
    return [k for k, c in ref["cases"].items() if "to_frame" in c]


def _replay(case, positions, dims):
    inp = case["inputs"]
    shape = tuple(inp["dim"]) if dims == 2 else None
    data = {k: (np.reshape(as_array(inp[k]), shape, order="F") if dims == 2 else as_array(inp[k]))
            for k in ("d", "ec", "y", "wt") if k in inp}
    kwargs = {k: inp[k] for k in ("q", "criterion", "reg", "step_halving") if k in inp}
    if "lambda" in inp:
        kwargs["lam"] = inp["lambda"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = wh(**data, **kwargs, positions=positions, verbose=0)
    if "newdata" in inp:
        nd = inp["newdata"]
        fit = fit.predict([np.atleast_1d(nd[k]) for k in ("age", "duration")] if dims == 2 else nd)
    return fit


def _check(df, case, n_pos):
    tol = 1e-10 if "lambda" in case["inputs"] else 1e-5
    assert list(df.columns) == case["to_frame_names"]
    ref = case["to_frame"]
    for k in case["to_frame_names"][:n_pos]:
        assert np.array_equal(df[k].to_numpy(), as_array(ref[k])), k
    for k in case["to_frame_names"][n_pos:]:
        assert rel_gap(df[k].to_numpy(), ref[k]) < tol, k


@pytest.mark.parametrize("name", _cases("1d"))
def test_to_frame_1d(ref_1d, name):
    pytest.importorskip("pandas")
    case = ref_1d["cases"][name]
    _check(_replay(case, ref_1d["positions"], 1).to_frame(), case, 1)


@pytest.mark.parametrize("name", _cases("2d"))
def test_to_frame_2d(ref_2d, name):
    pytest.importorskip("pandas")
    case = ref_2d["cases"][name]
    _check(_replay(case, ref_2d["positions"], 2).to_frame(), case, 2)


@pytest.mark.parametrize("name", _cases("2d"))
def test_contour_levels(ref_2d, name):
    case = ref_2d["cases"][name]
    for what, levels in case["contour_levels"].items():
        col = as_array(case["to_frame"][what])
        col = col[np.isfinite(col)]
        got = pretty(col.min(), col.max(), 20)
        assert got.shape == (len(levels),), what
        assert rel_gap(got, levels) < 1e-12, what
