"""to_frame() and plot(): names of the columns, optional dependencies, arguments, and plots drawn without
error on fits with and without prediction."""

import sys

import numpy as np
import pytest

from wh_smoothing import load_portfolio_LTC, load_portfolio_mort, wh


@pytest.fixture(scope="module")
def plt():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot

    return matplotlib.pyplot


@pytest.fixture(scope="module")
def fit_1d():
    data = load_portfolio_mort()
    return wh(data["d"], data["ec"], positions=data["age"], verbose=0)


@pytest.fixture(scope="module")
def fit_2d():
    data = load_portfolio_LTC()
    return wh(data["d"], data["ec"], positions=(data["age"], data["duration"]), verbose=0)


def test_dimension_names(fit_1d, fit_2d):
    pytest.importorskip("pandas")
    assert list(fit_1d.to_frame("age").columns) == ["age", "y", "y_hat", "std_y_hat", "res", "edf"]
    df = fit_2d.to_frame("age", "duration")
    assert list(df.columns) == ["age", "duration", "y", "y_hat", "std_y_hat", "res", "edf"]
    with pytest.raises(ValueError, match="dim1"):
        fit_1d.to_frame(["a", "b"])
    with pytest.raises(ValueError, match="dim2"):
        fit_2d.to_frame("age", None)


def test_to_frame_without_pandas(fit_1d, monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="to_frame requires pandas"):
        fit_1d.to_frame()


def test_plot_without_pandas(fit_1d, fit_2d, plt, monkeypatch):
    """Plots need matplotlib only (the extra wh-smoothing[plot]), not pandas."""
    monkeypatch.setitem(sys.modules, "pandas", None)
    fit_1d.plot()
    fit_2d.plot()
    plt.close("all")


def test_plot_without_matplotlib(fit_1d, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match="wh-smoothing\\[plot\\]"):
        fit_1d.plot()


@pytest.mark.parametrize("what", ["fit", "res", "edf"])
@pytest.mark.parametrize("pred", [False, True])
def test_plot_1d(fit_1d, plt, what, pred):
    fit = fit_1d.predict(np.arange(40, 100)) if pred else fit_1d
    ax = fit.plot(what)
    assert ax.get_xlabel() == "x"
    plt.close("all")


def test_plot_1d_trans_and_axes(fit_1d, plt):
    fig, ax = plt.subplots()
    assert fit_1d.plot(trans=np.exp, ax=ax) is ax
    assert ax.get_ylim()[1] < 1  # rates, not log rates
    plt.close(fig)


def test_plot_2d_trans(fit_2d, plt):
    """Unlike WH, the 2D plot applies trans: levels of rates, all positive, instead of log rates."""
    assert np.min(fit_2d.y_hat) < -3
    ax = fit_2d.plot(trans=np.exp)
    # labels of the contour lines: matplotlib < 3.8 keeps its contour sets out of ax.collections
    levels = [float(t.get_text()) for t in ax.texts]
    assert levels and np.min(levels) >= 0 and np.max(levels) < 2
    plt.close("all")


@pytest.mark.parametrize("what", ["y_hat", "std_y_hat", "res", "edf"])
@pytest.mark.parametrize("pred", [False, True])
def test_plot_2d(fit_2d, plt, what, pred):
    fit = fit_2d.predict([np.arange(60, 110), np.arange(0, 20)]) if pred else fit_2d
    ax = fit.plot(what)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("z", "x")
    plt.close("all")


def test_plot_what(fit_1d, fit_2d):
    with pytest.raises(ValueError, match="fit, res, edf"):
        fit_1d.plot("y_hat")
    with pytest.raises(ValueError, match="y_hat, std_y_hat, res, edf"):
        fit_2d.plot("fit")
