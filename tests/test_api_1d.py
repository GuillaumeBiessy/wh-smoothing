"""Interface of the one-dimensional fit: inputs, positions, errors and vcov."""

import warnings

import numpy as np
import pytest

from wh_smoothing import WHSingularSystemError, load_portfolio_mort, wh


@pytest.fixture(scope="module")
def mort():
    return load_portfolio_mort()


def test_positions_from_argument_or_default(mort):
    fit = wh(mort["d"], mort["ec"], positions=mort["age"], verbose=0)
    assert fit.positions[0] == 50 and fit.positions[-1] == 94
    with pytest.warns(UserWarning, match="No positions found"):
        fit_default = wh(mort["d"], mort["ec"], lam=1e2)
    assert np.array_equal(fit_default.positions, np.arange(1, mort["d"].size + 1))


def test_pandas_index_gives_positions(mort):
    pd = pytest.importorskip("pandas")
    d = pd.Series(mort["d"], index=mort["age"].astype(int))
    fit = wh(d, mort["ec"], lam=1e2, verbose=0)
    assert np.array_equal(fit.positions, mort["age"])


def test_regression_default_when_y_supplied(mort):
    y = np.log(mort["d"] / mort["ec"])
    fit = wh(y=y, wt=mort["d"], positions=mort["age"], lam=1e2, verbose=0)
    assert fit.convergence["inner"]["iterations"] == 0


def test_vcov_diagonal_is_the_variance(mort):
    fit = wh(mort["d"], mort["ec"], positions=mort["age"], verbose=0)
    assert np.allclose(np.sqrt(np.diag(fit.vcov())), fit.std_y_hat, rtol=1e-10, atol=0)


def test_invalid_inputs(mort):
    d, ec = mort["d"], mort["ec"]
    with pytest.raises(ValueError, match="either d or y"):
        wh()
    with pytest.raises(ValueError, match="criterion"):
        wh(d, ec, criterion="ML", verbose=0)
    with pytest.raises(ValueError, match="negative"):
        wh(-d, ec, verbose=0)
    with pytest.raises(ValueError, match="positive wherever d"):
        ec0 = ec.copy()
        ec0[0] = 0
        wh(d, ec0, verbose=0)
    with pytest.raises(ValueError, match="1 or 2 dimensions"):
        wh(np.ones((3, 3, 3)), np.ones((3, 3, 3)), verbose=0)
    with pytest.raises(ValueError, match="lam should be of length 1"):
        wh(d, ec, lam=[1, 2], verbose=0)


def test_too_few_weighted_positions_are_refused():
    y = np.linspace(0, 1, 20)
    wt = np.zeros(20)
    wt[5] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(WHSingularSystemError, match="polynomial trend"):
            wh(y=y, wt=wt, q=2, lam=10, verbose=0)


def test_numerically_singular_system_is_refused(mort):
    y = np.log(mort["d"] / mort["ec"])
    with pytest.raises(WHSingularSystemError, match="numerically singular"):
        wh(y=y, wt=mort["d"] * 1e-15, lam=1e8, positions=mort["age"], verbose=0)


def test_lists_are_accepted(mort):
    fit = wh(list(mort["d"]), tuple(mort["ec"]), lam=1e2, positions=mort["age"], verbose=0)
    ref = wh(mort["d"], mort["ec"], lam=1e2, positions=mort["age"], verbose=0)
    assert np.array_equal(fit.y_hat, ref.y_hat)


def test_null_smoothing_parameter_interpolates(mort):
    # as WH 3.0.0: lambda = 0 is accepted, the fit is the data, K, GCV and REML are infinite
    fit = wh(mort["d"], mort["ec"], lam=0, positions=mort["age"], verbose=0)
    assert np.allclose(fit.y_hat, np.log(mort["d"] / mort["ec"]), rtol=0, atol=1e-12)
    assert fit.diagnosis["sum_edf"] == pytest.approx(mort["d"].size, rel=1e-12)
    assert np.isinf(fit.diagnosis["K"]) and np.isinf(fit.diagnosis["REML"]) and np.isinf(fit.diagnosis["GCV"])


def test_predict_keeps_the_fit_and_checks_newdata(mort):
    fit = wh(mort["d"], mort["ec"], positions=mort["age"], lam=1e2, verbose=0)
    pred = fit.predict([45, 100])
    assert fit.y_pred is None and pred.y_pred.size == 45 + 2
    assert np.array_equal(pred.positions_pred[[0, 1, -1]], [45, 50, 100])
    assert np.allclose(pred.y_pred[1:-1], fit.y_hat, rtol=0, atol=0)
    assert np.array_equal(pred.vcov(pred=False), fit.vcov())
    with pytest.raises(ValueError, match="on the grid of the observations"):
        fit.predict([60.5])
    uneven = wh(mort["d"][:5], mort["ec"][:5], positions=[1, 2, 3, 5, 6], lam=1e2, verbose=0)
    with pytest.raises(ValueError, match="equally spaced"):
        uneven.predict([7])
