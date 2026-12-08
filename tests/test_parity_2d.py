"""Parity of the two-dimensional fits with the R package WH 3.0.0 (fixtures from tools/make_fixtures.R).

Tolerances are those of the one-dimensional tests (tests/test_parity_1d.py):
- fixed smoothing parameters: relative gap below 1e-10 on every output, with and without step-halving. No
  PIRLS step of these fits is decided at rounding level: the largest gap measured on 2026-12-07 is 3.4e-12
  (residuals, q = (1, 3)), and the fits with and without step-halving coincide;
- selected smoothing parameters: at most 1e-3 effective degree of freedom on sum(edf), and a relative gap
  below 1e-5 on the fitted values (measured: 2.6e-11 degree of freedom, 2.4e-9 on the fitted values).

The selection reproduces the path of stats::optim: Nelder-Mead is ported line by line from R, and its
starting point from stats::uniroot. Measured on 2026-12-07: every selection makes the same number of
evaluations as WH, along a path within 9e-16 in log(lambda) of WH's. The path test keeps a margin of 1e-6 for
other builds of the linear algebra; a single comparison decided otherwise sends the path elsewhere, well
beyond it.
"""

import json
import warnings

import numpy as np
import pytest
from conftest import FIXTURES, as_array, rel_gap

from wh_smoothing import WH2D, WHSingularSystemError, wh

FIELDS = ["y_hat", "std_y_hat", "edf", "res", "wt"]
DIAG = ["dev", "pen", "K", "sum_edf", "n_pos", "AIC", "BIC", "GCV", "REML"]


def inputs(case):
    inp = case["inputs"]
    dim = tuple(inp["dim"])
    data = {k: np.reshape(as_array(inp[k]), dim, order="F") for k in ("d", "ec", "y", "wt") if k in inp}
    kwargs = {k: inp[k] for k in ("q", "criterion", "reg", "step_halving") if k in inp}
    if "lambda" in inp:
        kwargs["lam"] = inp["lambda"]
    return data, kwargs


def run(case, positions):
    data, kwargs = inputs(case)
    dim = tuple(case["inputs"]["dim"])
    pos = positions if dim == (len(positions[0]), len(positions[1])) else positions[::-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wh(**data, **kwargs, positions=pos, verbose=0)


def flat(x):
    return np.ravel(x, order="F")


def _cases(fixed):
    with open(FIXTURES / "ref-wh-3.0.0-2d.json", encoding="utf-8") as f:
        ref = json.load(f)
    return [k for k, c in ref["cases"].items() if ("lambda" in c["inputs"]) == fixed]


@pytest.mark.parametrize("name", _cases(fixed=True))
def test_fixed_lambda(ref_2d, name):
    case = ref_2d["cases"][name]
    fit = run(case, ref_2d["positions"])
    assert isinstance(fit, WH2D)
    assert fit.y_hat.shape == tuple(case["inputs"]["dim"])
    for f in FIELDS:
        assert rel_gap(flat(getattr(fit, f)), case[f]) < 1e-10, f
    assert rel_gap(flat(fit.y), case["y"]) < 1e-12
    for k in DIAG:
        assert fit.diagnosis[k] == pytest.approx(case["diagnosis"][k], rel=1e-10), k
    assert np.allclose(fit.lam, case["lambda"], rtol=1e-15, atol=0)
    assert fit.convergence["inner"]["iterations"] == case["inner_iterations"]


@pytest.mark.parametrize("name", _cases(fixed=False))
def test_selected_lambda(ref_2d, name):
    case = ref_2d["cases"][name]
    fit = run(case, ref_2d["positions"])
    assert abs(np.sum(fit.edf) - np.sum(as_array(case["edf"]))) < 1e-3
    assert rel_gap(flat(fit.y_hat), case["y_hat"]) < 1e-5
    assert fit.convergence["converged"] == case["converged"]
    assert fit.convergence["outer"]["code"] == case["outer"]["code"]
    assert fit.convergence["outer"]["boundary"] == case["outer"]["boundary"]


@pytest.mark.parametrize("name", _cases(fixed=False))
def test_selection_follows_the_path_of_stats_optim(ref_2d, name):
    # lambda_track lists the smoothing parameters in the orientation of the selection (transposed or not)
    case = ref_2d["cases"][name]
    fit = run(case, ref_2d["positions"])
    ref_track = np.reshape(as_array(case["lambda_track"]), (-1, 2))
    track = np.array(fit.lambda_track)
    assert track.shape == ref_track.shape
    assert fit.convergence["outer"]["evaluations"] == case["outer"]["evaluations"]
    assert np.allclose(np.log(track), np.log(ref_track), rtol=0, atol=1e-6)


def test_weights_on_a_single_row_are_refused(ref_2d):
    case = ref_2d["errors"]["single_row"]
    assert case["error"] == "wh_singular_system"
    data, kwargs = inputs(case)
    with pytest.raises(WHSingularSystemError, match="whatever `lam`"):
        wh(**data, **kwargs, positions=ref_2d["positions"], verbose=0)
