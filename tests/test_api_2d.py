"""Interface of the two-dimensional fit: inputs, positions, transposition, errors and vcov."""

import warnings

import numpy as np
import pytest

from wh_smoothing import WH2D, WHSingularSystemError, _fit, load_portfolio_LTC, wh


@pytest.fixture(scope="module")
def ltc():
    return load_portfolio_LTC()


def fit_quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wh(*args, verbose=0, **kwargs)


def test_dataset_shape(ltc):
    assert ltc["d"].shape == (30, 15)
    assert ltc["age"][0] == 70 and ltc["age"][-1] == 99
    assert ltc["duration"][0] == 0 and ltc["duration"][-1] == 14


def test_positions_from_argument_dataframe_or_default(ltc):
    fit = wh(ltc["d"], ltc["ec"], lam=[1e1, 1e2], positions=(ltc["age"], ltc["duration"]), verbose=0)
    assert isinstance(fit, WH2D)
    assert np.array_equal(fit.positions[0], ltc["age"]) and np.array_equal(fit.positions[1], ltc["duration"])
    pd = pytest.importorskip("pandas")
    d = pd.DataFrame(ltc["d"], index=ltc["age"].astype(int), columns=ltc["duration"].astype(int))
    fit_pd = wh(d, ltc["ec"], lam=[1e1, 1e2], verbose=0)
    assert np.array_equal(fit_pd.positions[1], ltc["duration"])
    assert np.array_equal(fit_pd.y_hat, fit.y_hat)
    with pytest.warns(UserWarning) as record:
        fit_default = wh(ltc["d"], ltc["ec"], lam=[1e1, 1e2])
    assert [str(w.message)[:31] for w in record] == ["No positions found for d rows, ", "No positions found for d column"]
    assert np.array_equal(fit_default.positions[0], np.arange(1, 31))
    with pytest.raises(ValueError, match="positions of the columns"):
        wh(ltc["d"], ltc["ec"], lam=[1e1, 1e2], positions=(ltc["age"], ltc["age"]), verbose=0)


def test_single_lambda_and_order_apply_to_both_dimensions(ltc):
    fit = wh(ltc["d"], ltc["ec"], lam=30, q=3, positions=(ltc["age"], ltc["duration"]), verbose=0)
    assert np.array_equal(fit.lam, [30.0, 30.0]) and fit.q == (3, 3)


def test_vcov_diagonal_is_the_variance(ltc):
    fit = wh(ltc["d"], ltc["ec"], lam=[1e1, 1e2], positions=(ltc["age"], ltc["duration"]), verbose=0)
    V = fit.vcov()
    assert V.shape == (450, 450)
    assert np.allclose(np.sqrt(np.diag(V)), np.ravel(fit.std_y_hat, order="F"), rtol=1e-10, atol=0)


def test_selection_without_transposition_reaches_the_same_optimum(ltc):
    # the 30 x 15 table is transposed for the selection (narrower band); the same selection on the table as
    # it is starts from the same point, lists lambda_track in the other order and ends at the same optimum
    pos = (ltc["age"], ltc["duration"])
    fit = fit_quiet(ltc["d"], ltc["ec"], positions=pos)
    fit_nt = fit_quiet(ltc["d"], ltc["ec"], positions=pos, auto_transpose=False)
    assert np.allclose(fit.lambda_track[0][::-1], fit_nt.lambda_track[0], rtol=1e-12, atol=0)
    assert abs(np.sum(fit.edf) - np.sum(fit_nt.edf)) < 1e-3
    assert np.max(np.abs(fit.y_hat - fit_nt.y_hat)) / np.max(np.abs(fit.y_hat)) < 1e-5


def test_invalid_inputs(ltc):
    d, ec = ltc["d"], ltc["ec"]
    with pytest.raises(ValueError, match="lam should be of length 2"):
        wh(d, ec, lam=[1, 2, 3], verbose=0)
    with pytest.raises(ValueError, match="q should be an integer vector of length 2"):
        wh(d, ec, q=[1, 2, 3], verbose=0)
    with pytest.raises(ValueError, match="Dimensions of d and ec must match"):
        wh(d, ec[:, :10], verbose=0)
    with pytest.raises(ValueError, match="more than q data points"):
        wh(d[:, :2], ec[:, :2], q=2, lam=1, verbose=0)
    with pytest.raises(ValueError, match="lambda_start_ratio"):
        wh(d, ec, lambda_start_ratio=1.5, verbose=0)
    with pytest.raises(TypeError, match="Unexpected arguments"):
        wh(d, ec, lam=1, tol_crit=1e-6, verbose=0)


def test_selection_without_observed_cells_or_unable_to_start(ltc, monkeypatch):
    with np.errstate(divide="ignore"):
        y = np.log(np.maximum(ltc["d"], 1) / ltc["ec"])
    with pytest.raises(WHSingularSystemError):
        wh(y=y, wt=ltc["d"] * 0, verbose=0)

    def refused(*args, **kwargs):
        raise WHSingularSystemError("fit")

    monkeypatch.setattr(_fit, "fit_fixed_lambda_reg", refused)
    with pytest.raises(WHSingularSystemError, match="cannot start"):
        wh(y=y, wt=ltc["d"], verbose=0)


def test_few_observed_cells_start_from_the_smallest_lambda(ltc):
    # 85 % of empty cells: the share targeted at the start is out of reach
    rng = np.random.default_rng(2)
    wt = ltc["d"].copy()
    wt.flat[rng.choice(wt.size, round(0.85 * wt.size), replace=False)] = 0
    with np.errstate(divide="ignore"):
        y = np.log(np.maximum(ltc["d"], 1) / ltc["ec"])
    fit = fit_quiet(y=y, wt=wt)
    assert np.allclose(fit.lambda_track[0], 1e-6, rtol=1e-12, atol=0)
    assert np.all(np.isfinite(fit.lam)) and np.all(np.isfinite(fit.y_hat))


def test_predict_returns_tables_and_the_fit_inside_the_observed_grid(ltc):
    fit = wh(ltc["d"], ltc["ec"], lam=[1e1, 1e2], positions=(ltc["age"], ltc["duration"]), verbose=0)
    pred = fit.predict([np.arange(60, 110), np.arange(0, 20)])
    assert fit.y_pred is None
    assert pred.y_pred.shape == (50, 20) and pred.std_y_pred.shape == (50, 20)
    assert np.array_equal(pred.y_pred[10:40, :15], fit.y_hat)
    assert pred.vcov().shape == (1000, 1000)
    inside = fit.predict([[75, 76], [2]])
    # the observed positions are added to newdata: inside the observed grid, the prediction is the fit
    assert np.array_equal(inside.y_pred, fit.y_hat) and np.array_equal(inside.vcov(), fit.vcov())
    with pytest.raises(ValueError, match="pair of vectors"):
        fit.predict([np.arange(60, 110)])
