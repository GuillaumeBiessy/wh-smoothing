"""Parity of predict() and vcov() of predicted fits with the R package WH 3.0.0, in one and two dimensions.

Tolerances follow tests/test_parity_1d.py: at fixed smoothing parameters (regression, and maximum likelihood
without step-halving), relative gap below 1e-10 on the predicted values, their standard deviations and the
covariance (diagonal and first row). At selected smoothing parameters the prediction inherits the tolerance
of the selection, 1e-5 relative: far from the observations the variance grows as 1 / lambda, which carries
the gap on lambda itself.

Measured on 2026-12-07: at fixed smoothing parameters, at most 7.3e-14 (1D) and 1.8e-13 (2D) on every
output; at selected ones, 2.3e-8 on the covariance of the 1D fit with q = 3 (the gap on lambda), 3.5e-12 in
2D. The regression fits in 2D give the same covariance as WH to the last bit: their inputs and their
selection path are identical, and the band solves follow the same operations.
"""

import json
import warnings

import numpy as np
import pytest
from conftest import FIXTURES, as_array, rel_gap

from wh_smoothing import wh

OUTPUTS = ["y_pred", "std_y_pred", "vcov_diag", "vcov_first_row"]


def _cases(dim):
    with open(FIXTURES / f"ref-wh-3.0.0-{dim}.json", encoding="utf-8") as f:
        ref = json.load(f)
    return [k for k, c in ref["cases"].items() if "newdata" in c["inputs"]]


def _predict(case, positions, dims):
    inp = case["inputs"]
    shape = tuple(inp["dim"]) if dims == 2 else None
    data = {k: (np.reshape(as_array(inp[k]), shape, order="F") if dims == 2 else as_array(inp[k]))
            for k in ("d", "ec", "y", "wt") if k in inp}
    kwargs = {k: inp[k] for k in ("q", "criterion", "reg", "step_halving") if k in inp}
    if "lambda" in inp:
        kwargs["lam"] = inp["lambda"]
    newdata = inp["newdata"]
    if dims == 2:
        newdata = [np.atleast_1d(newdata[k]) for k in ("age", "duration")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wh(**data, **kwargs, positions=positions, verbose=0).predict(newdata)


def _check(fit, case):
    tol = 1e-10 if "lambda" in case["inputs"] else 1e-5
    V = fit.vcov()
    got = dict(y_pred=np.ravel(fit.y_pred, order="F"), std_y_pred=np.ravel(fit.std_y_pred, order="F"),
               vcov_diag=np.diag(V), vcov_first_row=V[0])
    for k in OUTPUTS:
        assert rel_gap(got[k], case[k]) < tol, k


@pytest.mark.parametrize("name", _cases("1d"))
def test_predict_1d(ref_1d, name):
    case = ref_1d["cases"][name]
    fit = _predict(case, ref_1d["positions"], 1)
    grid = np.union1d(ref_1d["positions"], case["inputs"]["newdata"])
    assert np.array_equal(fit.positions_pred, grid)
    _check(fit, case)


@pytest.mark.parametrize("name", _cases("2d"))
def test_predict_2d(ref_2d, name):
    case = ref_2d["cases"][name]
    fit = _predict(case, ref_2d["positions"], 2)
    nd = case["inputs"]["newdata"]
    for k, key in enumerate(("age", "duration")):
        assert np.array_equal(fit.positions_pred[k], np.union1d(ref_2d["positions"][k], nd[key]))
    _check(fit, case)
