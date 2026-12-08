"""Public interface: the :func:`wh` function and the fitted model objects, in one and two dimensions."""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np

from . import _band, _fit, _predict
from ._optim import DBL_EPSILON

VALID_CRITERIA = ("REML", "AIC", "BIC", "GCV")


class WH1D:
    """One-dimensional Whittaker-Henderson fit, returned by :func:`wh`.

    Attributes
    ----------
    positions : ndarray
        Positions of the observations (ages, for instance).
    y : ndarray
        Observations, supplied or computed as ``log(d / ec)`` (``nan`` where they are not defined).
    y_hat, std_y_hat : ndarray
        Fitted values and their standard deviations.
    res : ndarray
        Deviance residuals.
    edf : ndarray
        Effective degrees of freedom of each observation.
    diagnosis : dict
        Effective degrees of freedom of the model (``sum_edf``), deviance, penalty, and the ``AIC``,
        ``BIC``, ``GCV`` and ``REML`` criteria.
    lam : float
        Smoothing parameter, supplied or selected.
    q : int
        Order of the penalty.
    convergence : dict
        ``converged``, ``inner`` (iterations of the maximum likelihood fit) and, when ``lam`` was selected,
        ``outer`` (evaluations of the criterion, failed evaluations, boundary, optimizer code).
    lambda_track : list of float
        Smoothing parameters evaluated during the selection (empty when ``lam`` was supplied).
    """

    def __init__(self, positions: np.ndarray, out: dict):
        self.positions = positions
        self.y = out["y"]
        self.y_hat = out["y_hat"]
        self.std_y_hat = out["std_y_hat"]
        self.res = out["res"]
        self.edf = out["edf"]
        self.diagnosis = out["diagnosis"]
        self.wt = out["wt"]
        self.tXWz = out["tXWz"]
        self.R = out["R"]
        self.lam = out["lam"]
        self.q = out["q"]
        self.convergence = out["convergence"]
        self.lambda_track = out.get("lambda_track", [])
        self.y_pred = self.std_y_pred = self.positions_pred = self.n_pred = self.ind_keep = None

    def predict(self, newdata) -> "WH1D":
        """Extrapolate the fit to new positions (``predict.WH_1d`` of WH).

        ``newdata`` holds positions on the regular grid of the observations, which need not be contiguous; the
        observed positions are added to them. Returns a copy of the fit with ``positions_pred``, ``y_pred`` and
        ``std_y_pred`` on the union of both, sorted. On the observed positions the prediction is the fit
        itself; beyond them, the fitted values are continued as a polynomial of degree ``q - 1`` and their
        variance is that of a random walk of order ``q`` started at the nearest boundary, with innovations of
        variance ``1 / lam``.
        """
        newdata = np.asarray(newdata)
        if not np.issubdtype(newdata.dtype, np.number):
            raise ValueError("newdata should be a vector containing the positions of the predicted values")
        out = copy.copy(self)
        res = _predict.predict_1d(self, newdata)
        out.y_pred, out.std_y_pred = res["y_pred"], res["std_y_pred"]
        out.positions_pred, out.n_pred, out.ind_keep = res["positions_pred"], res["n_pred"], res["ind_keep"]
        return out

    def vcov(self, pred: bool = True) -> np.ndarray:
        """Variance-covariance matrix of the fitted values (dense ``n x n``), or of the predicted values when
        the fit comes from :meth:`predict` and ``pred`` is true."""
        K = _band.dense_inverse_factor(self.R)
        V = K @ K.T
        if not pred or self.n_pred is None:
            return V
        return _predict.vcov_pred_1d(self, V)[np.ix_(self.ind_keep, self.ind_keep)]

    def to_frame(self, dim1: str = "x"):
        """Gather the fit in a pandas DataFrame (``output_to_df`` of WH).

        One row per position, in increasing order, with columns ``dim1`` (the positions), ``y``, ``y_hat``,
        ``std_y_hat``, ``res`` and ``edf``. For a fit returned by :meth:`predict`, the rows cover the predicted
        positions, ``y_hat`` and ``std_y_hat`` hold the predicted values, and ``y``, ``res`` and ``edf`` are
        missing on the new positions. Requires pandas.
        """
        _check_dim_name(dim1, "dim1")
        return _pandas().DataFrame(self._columns(dim1))

    def _columns(self, dim1: str = "x") -> dict:
        """Columns of :meth:`to_frame`, as NumPy arrays (the plots read them without pandas)."""
        if self.y_pred is None:
            pos, y_hat, std_y_hat = self.positions, self.y_hat, self.std_y_hat
        else:
            pos, y_hat, std_y_hat = self.positions_pred, self.y_pred, self.std_y_pred
        observed = np.isin(pos, self.positions)
        columns = {dim1: np.asarray(pos, dtype=float)}
        for name in ("y", "y_hat", "std_y_hat", "res", "edf"):
            if name == "y_hat":
                columns[name] = np.asarray(y_hat, dtype=float)
            elif name == "std_y_hat":
                columns[name] = np.asarray(std_y_hat, dtype=float)
            else:
                columns[name] = _on_observed(observed, getattr(self, name))
        return columns

    def plot(self, what: str = "fit", trans=None, ax=None):
        """Plot the fit (``plot.WH_1d`` of WH). Requires matplotlib.

        ``what`` is ``"fit"`` (observations, fitted values and a band of two standard deviations, on the
        predicted positions for a fit returned by :meth:`predict`), ``"res"`` (deviance residuals) or ``"edf"``
        (effective degrees of freedom). ``trans`` is a function applied to the observations, fitted values and
        band of ``"fit"`` (the identity by default; ``numpy.exp`` shows rates instead of log rates). Draws on
        ``ax`` (a new figure by default) and returns it.
        """
        from ._plot import plot_1d

        return plot_1d(self, what, trans, ax)

    def __repr__(self) -> str:
        pos = self.positions
        return (
            "An object fitted using the wh function\n"
            f"Initial data contains {self.y.size} data points:\n"
            f"  Observation positions:  {pos[0]:g}  to  {pos[-1]:g}\n"
            f"Smoothing parameter selected: {self.lam:.2g}\n"
            f"Associated degrees of freedom: {np.sum(self.edf):.2g}\n"
        )


class WH2D:
    """Two-dimensional Whittaker-Henderson fit, returned by :func:`wh`.

    Attributes
    ----------
    positions : tuple of two ndarray
        Positions of the rows and of the columns of the table (ages and durations, for instance).
    y, y_hat, std_y_hat, res, edf, wt : ndarray
        As for :class:`WH1D`, as matrices with the shape of the table.
    diagnosis : dict
        As for :class:`WH1D`.
    lam : ndarray
        Smoothing parameters of the rows and of the columns, supplied or selected.
    q : tuple of int
        Orders of the penalty in each dimension.
    convergence : dict
        As for :class:`WH1D`.
    lambda_track : list of ndarray
        Smoothing parameters evaluated during the selection (empty when ``lam`` was supplied). When the
        selection runs on the transposed table (which narrows the band of the penalized system), they are
        listed in that transposed order, as in WH.
    """

    def __init__(self, positions: tuple[np.ndarray, np.ndarray], out: dict):
        self.positions = positions
        self.y = out["y"]
        self.y_hat = out["y_hat"]
        self.std_y_hat = out["std_y_hat"]
        self.res = out["res"]
        self.edf = out["edf"]
        self.diagnosis = out["diagnosis"]
        self.wt = out["wt"]
        self.tXWz = out["tXWz"]
        self.R = out["R"]
        self.lam = out["lam"]
        self.q = out["q"]
        self.convergence = out["convergence"]
        self.lambda_track = out.get("lambda_track", [])
        self.y_pred = self.std_y_pred = self.positions_pred = self.R_22 = None

    def predict(self, newdata) -> "WH2D":
        """Extrapolate the fit to new cells (``predict.WH_2d`` of WH).

        ``newdata`` is a pair: new positions of the rows and of the columns, on the regular grids of the
        observations (they need not be contiguous); the observed positions are added to them. Returns a copy of
        the fit with ``positions_pred`` (pair), ``y_pred`` and ``std_y_pred`` (matrices) on the resulting table.
        The new values minimize the penalty given the fit; their variance adds the extrapolation of the
        variance of the fit to the inverse of the penalty of the new cells.
        """
        if (len(newdata) != 2 or not all(np.issubdtype(np.asarray(v).dtype, np.number) for v in newdata)):
            raise ValueError("newdata should be a pair of vectors: positions of the rows and of the columns of the "
                             "predicted values")
        out = copy.copy(self)
        for k, v in _predict.predict_2d(self, newdata).items():
            setattr(out, k, v)
        return out

    def vcov(self, pred: bool = True) -> np.ndarray:
        """Variance-covariance matrix of the fitted values (dense ``p x p``, cells in column-major order), or of
        the predicted values when the fit comes from :meth:`predict` and ``pred`` is true."""
        if pred and self.R_22 is not None:
            return _predict.vcov_pred_2d(self)
        K = _band.dense_inverse_factor(self.R)
        return K @ K.T

    def to_frame(self, dim1: str = "x", dim2: str = "z"):
        """Gather the fit in a pandas DataFrame (``output_to_df`` of WH).

        One row per cell, in column-major order (the rows of the table vary fastest), with columns ``dim1`` and
        ``dim2`` (the positions of the rows and of the columns of the table), ``y``, ``y_hat``, ``std_y_hat``,
        ``res`` and ``edf``. For a fit returned by :meth:`predict`, the rows cover the predicted table,
        ``y_hat`` and ``std_y_hat`` hold the predicted values, and ``y``, ``res`` and ``edf`` are missing on the
        new cells. Requires pandas.
        """
        _check_dim_name(dim1, "dim1")
        _check_dim_name(dim2, "dim2")
        return _pandas().DataFrame(self._columns(dim1, dim2))

    def _columns(self, dim1: str = "x", dim2: str = "z") -> dict:
        """Columns of :meth:`to_frame`, as NumPy arrays (the plots read them without pandas)."""
        if self.y_pred is None:
            (rows, cols), y_hat, std_y_hat = self.positions, self.y_hat, self.std_y_hat
        else:
            (rows, cols), y_hat, std_y_hat = self.positions_pred, self.y_pred, self.std_y_pred
        x = np.tile(np.asarray(rows, dtype=float), len(cols))
        z = np.repeat(np.asarray(cols, dtype=float), len(rows))
        observed = np.isin(x, self.positions[0]) & np.isin(z, self.positions[1])
        columns = {dim1: x, dim2: z}
        for name in ("y", "y_hat", "std_y_hat", "res", "edf"):
            if name == "y_hat":
                columns[name] = np.ravel(y_hat, order="F").astype(float)
            elif name == "std_y_hat":
                columns[name] = np.ravel(std_y_hat, order="F").astype(float)
            else:
                columns[name] = _on_observed(observed, np.ravel(getattr(self, name), order="F"))
        return columns

    def plot(self, what: str = "y_hat", trans=None, ax=None):
        """Plot one element of the fit as contour lines (``plot.WH_2d`` of WH). Requires matplotlib.

        ``what`` is ``"y_hat"`` (fitted values), ``"std_y_hat"`` (their standard deviations), ``"res"``
        (deviance residuals) or ``"edf"`` (effective degrees of freedom), on the predicted table for a fit
        returned by :meth:`predict`. The columns of the table are on the horizontal axis, its rows on the
        vertical one. ``trans`` is a function applied to the plotted values (the identity by default). Draws on
        ``ax`` (a new figure by default) and returns it.
        """
        from ._plot import plot_2d

        return plot_2d(self, what, trans, ax)

    def __repr__(self) -> str:
        rows, cols = self.positions
        return (
            "An object fitted using the wh function\n"
            f"Initial data contains {self.y.size} data points:\n"
            f"  First dimension:  {rows[0]:g}  to  {rows[-1]:g}\n"
            f"  Second dimension:  {cols[0]:g}  to  {cols[-1]:g}\n"
            f"Smoothing parameters selected: {', '.join(f'{v:.2g}' for v in self.lam)}\n"
            f"Associated degrees of freedom: {np.sum(self.edf):.2g}\n"
        )


def _pandas():
    """pandas, imported on first use: it is only needed by ``to_frame``."""
    try:
        import pandas
    except ImportError as e:
        raise ImportError("to_frame requires pandas: pip install pandas") from e
    return pandas


def _check_dim_name(name: Any, arg: str) -> None:
    if not isinstance(name, str):
        raise ValueError(f"{arg} should be a single column name")


def _on_observed(observed: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Values of the observed positions spread over all the positions, missing elsewhere."""
    out = np.full(observed.shape, np.nan)
    out[observed] = values
    return out


def _labels(x: Any) -> list:
    """Positions carried by a pandas input: the index of a Series, the index and columns of a DataFrame."""
    index = getattr(x, "index", None)
    if index is None or callable(index):  # list.index, tuple.index: not positions
        return [None, None]
    columns = getattr(x, "columns", None)
    return [np.asarray(index, dtype=float), None if columns is None else np.asarray(columns, dtype=float)]


def _as_array(x: Any, name: str, dims: int) -> np.ndarray | None:
    if x is None:
        return None
    arr = np.asarray(x, dtype=float)
    if arr.ndim != dims:
        raise ValueError(f"{name} should be a numeric {'vector' if dims == 1 else 'matrix'}")
    return arr


def _check_finite_nonneg(x: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} should not contain missing or infinite values")
    if np.any(x < 0):
        raise ValueError(f"{name} should not contain negative values")


def _extend(v: np.ndarray, dims: int) -> np.ndarray:
    """extend_vector of WH: the last value is repeated up to one value per dimension."""
    return v if v.size >= dims else np.concatenate([v, np.repeat(v[-1], dims - v.size)])


def wh(d=None, ec=None, lam=None, q=2, criterion="REML", reg=None, y=None, wt=None, positions=None,
       verbose=1, **kwargs) -> WH1D | WH2D:
    """Whittaker-Henderson smoothing.

    Python counterpart of the ``WH()`` function of the R package WH 3.0.0 (Biessy, 2025,
    arXiv:2306.06932). Takes observed events ``d`` and central exposures ``ec`` and estimates a smooth
    log-hazard rate, in the maximum likelihood framework (recommended) or in an approximate Gaussian
    (regression) framework. The smoothing parameters are selected by the ``criterion`` unless ``lam`` is
    given. Vectors give a one-dimensional fit (:class:`WH1D`), matrices a two-dimensional one (:class:`WH2D`).

    Parameters
    ----------
    d, ec : array-like
        Observed events and central exposures, vectors or matrices. A pandas Series supplies its index as
        positions, a DataFrame its index and columns.
    lam : float or sequence of float, optional
        Smoothing parameters (``lambda`` in R), one per dimension; a single value applies to both dimensions
        of a table. Selected by ``criterion`` when omitted.
    q : int or sequence of int
        Orders of the penalty, one per dimension: polynomials of degree ``q - 1`` are left unpenalized.
        Default 2.
    criterion : {"REML", "AIC", "BIC", "GCV"}
        Criterion for the selection of the smoothing parameters.
    reg : bool, optional
        Use the regression framework. Defaults to ``True`` when ``y`` is supplied.
    y, wt : array-like, optional
        Observations and weights of the regression framework. ``y`` defaults to ``log(d / ec)`` and ``wt``
        to ``d``.
    positions : array-like or pair of array-like, optional
        Positions of the observations (``names`` of the vectors in R); for a table, the pair of the positions
        of its rows and of its columns (``rownames`` and ``colnames``). Defaults to the labels of a pandas
        input, else to ``1, ..., n`` in each dimension.
    verbose : int
        0 to 3: amount of information printed during the fit.
    **kwargs
        ``tol_dev`` (PIRLS tolerance) and ``step_halving``; for the selection in two dimensions, also
        ``tol_crit`` (relative tolerance of Nelder-Mead), ``lambda_start_ratio`` (default 0.2: average share
        of each observation in its own fitted value targeted by the starting smoothing parameters, strictly
        between 0 and 1) and ``auto_transpose``.
    """
    if d is None and y is None:
        raise ValueError("An observation vector (either d or y) must be supplied")
    if d is not None and y is not None:
        raise ValueError("Only one observation vector (either d or y) must be supplied")

    target = d if d is not None else y
    dims = np.ndim(target)
    if dims > 2:
        raise ValueError("wh only handles smoothing in 1 or 2 dimensions")
    dims = max(dims, 1)

    if reg is None:
        reg = y is not None

    labels = _labels(y if y is not None else d)
    d = _as_array(d, "d", dims)
    ec = _as_array(ec, "ec", dims)
    y = _as_array(y, "y", dims)
    wt = _as_array(wt, "wt", dims)

    if reg:
        if y is None:
            if d is None or ec is None:
                raise ValueError("Either y or both d and ec required in the regression framework")
            if d.shape != ec.shape:
                raise ValueError("Length of d and ec must match" if dims == 1 else "Dimensions of d and ec must match")
            if verbose > 0:
                print("Computing y as log(d / ec)")
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.log(d / ec)
            y[(d == 0) | (ec == 0)] = np.nan
        if wt is None:
            if d is None:
                raise ValueError("Either wt or d needs to be supplied in the regression framework")
            if verbose > 0:
                print("Using d as weights")
            wt = d.copy()
        elif y.shape != wt.shape:
            raise ValueError("Length of y and wt must match" if dims == 1 else "Dimensions of y and wt must match")
    else:
        if d is None:
            raise ValueError("d required in the maximum likelihood framework")
        if ec is None:
            raise ValueError("ec required in the maximum likelihood framework")
        if d.shape != ec.shape:
            raise ValueError("Dimensions of d and ec must match")

    shape = (y if reg else d).shape
    what = "y" if reg else "d"
    if dims == 1:
        positions = [positions]
    elif positions is None:
        positions = [None, None]
    elif len(positions) != 2:
        raise ValueError("positions should be a pair: positions of the rows and positions of the columns")
    else:
        positions = list(positions)
    for k in range(dims):
        if positions[k] is None:
            positions[k] = labels[k]
        if positions[k] is None:
            positions[k] = np.arange(1, shape[k] + 1, dtype=float)
            if verbose > 0:
                part = "" if dims == 1 else (" rows" if k == 0 else " columns")
                warnings.warn(f"No positions found for {what}{part}, setting positions to: 1 - {shape[k]}",
                              stacklevel=2)
        positions[k] = np.asarray(positions[k], dtype=float)
        if positions[k].size != shape[k]:
            raise ValueError("positions should have the length of the observations" if dims == 1 else
                             f"positions of the {'rows' if k == 0 else 'columns'} should match the table")

    if d is not None:
        _check_finite_nonneg(d, "d")
    if ec is not None:
        _check_finite_nonneg(ec, "ec")
    if d is not None and ec is not None and np.any((d > 0) & (ec == 0)):
        raise ValueError("ec should be positive wherever d is positive")
    if reg:
        _check_finite_nonneg(wt, "wt")
        if not np.all(np.isfinite(y[wt > 0])):
            raise ValueError("y should be finite wherever wt is positive")

    if lam is not None:
        lam_arr = np.atleast_1d(np.asarray(lam, dtype=float))
        if lam_arr.size > dims:
            raise ValueError(f"lam should be of length {dims}")
        if lam_arr.size == 0 or not np.all(np.isfinite(lam_arr)) or np.any(lam_arr < 0):
            raise ValueError("lam should only have positive elements")
        lam = _extend(lam_arr, dims)

    if criterion not in VALID_CRITERIA:
        raise ValueError("criterion should be one of: " + ", ".join(VALID_CRITERIA))

    q_arr = np.atleast_1d(np.asarray(q, dtype=float))
    if (q_arr.size == 0 or q_arr.size > dims or np.any(q_arr <= 0)
            or np.max(np.abs(q_arr - np.round(q_arr))) > DBL_EPSILON ** 0.5):
        raise ValueError("q should be an integer of length 1" if dims == 1 else "q should be an integer vector of length 2")
    q = tuple(int(v) for v in _extend(np.round(q_arr), dims))
    if any(m <= k for m, k in zip(shape, q)):
        raise ValueError("Each dimension should contain more than q data points")
    if max(q) > 3 and verbose > 0:
        warnings.warn("Differences of order q > 3 are not recommended and may cause numerical instability",
                      stacklevel=2)

    allowed = {"tol_dev", "step_halving"}
    if dims == 2 and lam is None:
        allowed |= {"tol_crit", "lambda_start_ratio", "auto_transpose"}
    unknown = set(kwargs) - allowed
    if unknown:
        raise TypeError(f"Unexpected arguments: {', '.join(sorted(unknown))}")
    data = dict(reg=reg, q=q, d=d, ec=ec, y=y, wt=wt, verbose=verbose)
    if lam is None:
        outer = _fit.outer_1d if dims == 1 else _fit.outer_2d
        out = outer(criterion=criterion, **data, **kwargs)
    else:
        out = _fit.fixed_lambda(lam=lam, **data, **kwargs)
    if dims == 1:
        out["lam"], out["q"] = float(out["lam"][0]), out["q"][0]
        return WH1D(positions[0], out)
    return WH2D(tuple(positions), out)
