"""Parity of the one-dimensional fits with the R package WH 3.0.0 (fixtures from tools/make_fixtures.R).

Tolerances are those calibrated for WH's own non-regression tests (tests/testthat/test-reference.R of WH):
- fixed smoothing parameter: relative gap below 1e-10 on every output. In the maximum likelihood
  framework with step-halving (the default), the last PIRLS step is accepted or halved on a comparison of
  penalized deviances at rounding level: R and Python may decide differently there (measured: R accepts a
  quarter step where Python keeps the previous iterate, 1.2e-9 relative gap on y_hat for q = 3). Both
  iterates sit at the optimum, so the penalized deviance, the REML criterion, the standard errors and the
  degrees of freedom keep the 1e-10 threshold, while the fitted values, residuals and the terms of the
  penalized deviance follow the last step. The cause was checked by counting: 9 of the 443 PIRLS steps of
  these fixtures are reverted in Python, against 8 of 1229 in WH's reference fits, the same order. The
  rounding of the last step also depends on the platform and on the versions of numpy and scipy, which move
  the split of the penalized deviance between its two terms while their sum stays within 1e-13. The
  thresholds of these outputs (LAST_STEP) are the largest gaps measured over the fixtures on Windows x86-64
  and on Linux x86-64 (Python 3.11 with numpy 1.26 and scipy 1.11, Python 3.14 with current versions),
  times 4, the margin of WH's own calibration. The same fits without step-halving check every output at
  1e-10;
- selected smoothing parameter: at most 1e-3 effective degree of freedom on sum(edf), and a relative gap
  below 1e-5 on the fitted values. A selected lambda is only defined up to the tolerances of the
  selection, and a criterion flat around its optimum lets lambda move with no visible effect on the fit.
"""

import json
import warnings

import numpy as np
import pytest
from conftest import FIXTURES, as_array, rel_gap

from wh_smoothing import wh

FIELDS = ["y_hat", "std_y_hat", "edf", "res", "wt"]
DIAG = ["dev", "pen", "K", "sum_edf", "n_pos", "AIC", "BIC", "GCV", "REML"]
# outputs that follow the last PIRLS step, and their thresholds: largest measured gap times 4 (module docstring)
# measured: y_hat 1.2e-9, res 2.8e-8, dev 3.8e-9, pen 2.5e-9, AIC 9.2e-10, BIC 5.5e-10, GCV 3.8e-9
LAST_STEP = {"y_hat": 5e-9, "res": 1.2e-7, "dev": 1.5e-8, "pen": 1e-8, "AIC": 4e-9, "BIC": 2.5e-9, "GCV": 1.5e-8}


def run(case, positions):
    inp = case["inputs"]
    kwargs = {k: inp[k] for k in ("q", "criterion", "reg", "step_halving") if k in inp}
    if "lambda" in inp:
        kwargs["lam"] = inp["lambda"]
    data = {k: as_array(inp[k]) for k in ("d", "ec", "y", "wt") if k in inp}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wh(**data, **kwargs, positions=positions, verbose=0)


def _cases(fixed):
    with open(FIXTURES / "ref-wh-3.0.0-1d.json", encoding="utf-8") as f:
        ref = json.load(f)
    return [k for k, c in ref["cases"].items()
            if k.startswith("1d_") and "newdata" not in c["inputs"] and (("lambda" in c["inputs"]) == fixed)]


@pytest.mark.parametrize("name", _cases(fixed=True))
def test_fixed_lambda(ref_1d, name):
    case = ref_1d["cases"][name]
    inp = case["inputs"]
    fit = run(case, ref_1d["positions"])
    pirls_halving = "d" in inp and not inp.get("reg", False) and inp.get("step_halving", True)
    tol = LAST_STEP if pirls_halving else {}
    for f in FIELDS:
        assert rel_gap(getattr(fit, f), case[f]) < tol.get(f, 1e-10), f
    assert rel_gap(fit.y, case["y"]) < 1e-12
    for k in DIAG:
        assert fit.diagnosis[k] == pytest.approx(case["diagnosis"][k], rel=tol.get(k, 1e-10)), k
    dev_pen = fit.diagnosis["dev"] + fit.diagnosis["pen"]
    assert dev_pen == pytest.approx(case["diagnosis"]["dev"] + case["diagnosis"]["pen"], rel=1e-10)
    assert fit.convergence["inner"]["iterations"] == case["inner_iterations"]


@pytest.mark.parametrize("name", _cases(fixed=False))
def test_selected_lambda(ref_1d, name):
    case = ref_1d["cases"][name]
    fit = run(case, ref_1d["positions"])
    assert abs(np.sum(fit.edf) - np.sum(as_array(case["edf"]))) < 1e-3
    assert rel_gap(fit.y_hat, case["y_hat"]) < 1e-5
    assert fit.convergence["converged"] == case["converged"]


@pytest.mark.parametrize("name", _cases(fixed=False))
def test_selection_follows_the_path_of_stats_optimize(ref_1d, name):
    # Brent's algorithm is ported from R: the first evaluations, before the criterion flattens around its
    # optimum, coincide (measured on 2026-12-07: whole paths within 3.9e-4 in log(lambda), 27 of the 28
    # fits with the same number of evaluations, R's final re-evaluation at the minimum included)
    case = ref_1d["cases"][name]
    fit = run(case, ref_1d["positions"])
    first = 6
    assert np.allclose(np.log(fit.lambda_track[:first]), np.log(case["lambda_track"][:first]), rtol=0, atol=1e-6)
