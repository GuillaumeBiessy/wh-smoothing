"""Plots of the fits (``plot.WH_1d`` and ``plot.WH_2d`` of WH), drawn with matplotlib."""

from __future__ import annotations

import math
import sys

import numpy as np

WHATS_1D = ("fit", "res", "edf")
WHATS_2D = ("y_hat", "std_y_hat", "res", "edf")
TITLES_2D = {
    "y_hat": "log - hazard rate",
    "std_y_hat": "standard deviation of log - hazard rate",
    "res": "deviance residuals",
    "edf": "degrees of freedom",
}


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("plot requires matplotlib: pip install wh-smoothing[plot]") from e
    return plt


def _axes(ax):
    if ax is None:
        _, ax = _pyplot().subplots()
    else:
        _pyplot()
    return ax


def _check_what(what, whats):
    if not isinstance(what, str) or what not in whats:
        raise ValueError(f"what should be one of {', '.join(whats)}")


def _padded(lo: float, hi: float) -> tuple[float, float]:
    """Axis limits with the 4 % margin that R adds on each side of the data range."""
    pad = 0.04 * (hi - lo)
    return lo - pad, hi + pad


def _circles(ax, x, y, line: bool = False):
    """Open circles, joined by lines broken around them for R's ``type = "b"``."""
    ax.plot(x, y, linestyle="-" if line else "none", color="black", linewidth=0.8, marker="o",
            markersize=6, markerfacecolor="white" if line else "none", markeredgecolor="black",
            markeredgewidth=0.8)


def plot_1d(fit, what, trans, ax):
    _check_what(what, WHATS_1D)
    ax = _axes(ax)
    df = fit._columns()
    x = df["x"]
    if trans is None:
        trans = _identity
    if what == "fit":
        y_hat, std = df["y_hat"], df["std_y_hat"]
        lower, upper = y_hat - 2 * std, y_hat + 2 * std
        _circles(ax, x, trans(df["y"]))
        ax.plot(x, trans(y_hat), color="blue", linewidth=1)
        for band in (lower, upper):
            ax.plot(x, trans(band), color="red", linewidth=1, linestyle=":")
        ax.set_ylabel("log - hazard rate")
        ax.set_ylim(*_padded(*sorted(trans(np.array([np.nanmin(lower), np.nanmax(upper)])))))
    else:
        values = df[what]
        _circles(ax, x, values, line=True)
        for level in (0, 1) if what == "edf" else (0,):
            ax.axhline(level, color="blue", linestyle="--", linewidth=1)
        ax.set_ylabel("deviance residuals" if what == "res" else "degrees of freedom")
        ax.set_ylim(*_padded(np.nanmin(values), np.nanmax(values)))
    ax.set_xlim(*_padded(x.min(), x.max()))
    ax.set_xlabel("x")
    return ax


def plot_2d(fit, what, trans, ax):
    _check_what(what, WHATS_2D)
    ax = _axes(ax)
    df = fit._columns()
    x, z = np.unique(df["x"]), np.unique(df["z"])
    # rows of the table on the vertical axis, columns on the horizontal one, as in WH
    values = df[what].reshape(len(x), len(z), order="F")
    if trans is not None:
        values = trans(values)
    finite = values[np.isfinite(values)]
    levels = pretty(finite.min(), finite.max(), 20)
    cs = ax.contour(z, x, np.ma.masked_invalid(values), levels=levels, colors="black", linewidths=0.8,
                    linestyles="solid")
    ax.clabel(cs, fontsize=7, fmt=_label)
    ax.set_xlim(*_padded(z.min(), z.max()))
    ax.set_ylim(*_padded(x.min(), x.max()))
    ax.set_xlabel("z")
    ax.set_ylabel("x")
    ax.set_title(TITLES_2D[what])
    return ax


def _identity(v):
    return v


def _label(level: float) -> str:
    return f"{level:.15g}"


def pretty(lo: float, up: float, n: int = 5) -> np.ndarray:
    """Round values covering ``[lo, up]`` in about ``n`` steps (``pretty()`` of R, with its default biases),
    used for the levels of the contour lines as in ``contour()`` of R."""
    min_n = n // 3
    shrink_sml, h = 0.75, 1.5
    h5 = 0.5 + 1.5 * h
    rounding_eps = 1e-10
    dx = up - lo
    if dx == 0 and up == 0:
        cell, i_small = 1.0, True
    else:
        cell = max(abs(lo), abs(up))
        U = 1 + (1 / (1 + h) if h5 >= 1.5 * h + 0.5 else 1.5 / (1 + h5))
        U *= max(1, n) * sys.float_info.epsilon
        i_small = dx < cell * U * 3
    if i_small:
        if cell > 10:
            cell = 9 + cell / 10
        cell *= shrink_sml
        if min_n > 1:
            cell /= min_n
    else:
        cell = dx
        if n > 1:
            cell /= n
    base = 10.0 ** math.floor(math.log10(cell))
    unit = base
    if 2 * base - cell < h * (cell - unit):
        unit = 2 * base
        if 5 * base - cell < h5 * (cell - unit):
            unit = 5 * base
            if 10 * base - cell < h * (cell - unit):
                unit = 10 * base
    ns = math.floor(lo / unit + rounding_eps)
    nu = math.ceil(up / unit - rounding_eps)
    while ns * unit > lo + rounding_eps * unit:
        ns -= 1
    while nu * unit < up - rounding_eps * unit:
        nu += 1
    k = int(0.5 + nu - ns)
    if k < min_n:
        k = min_n - k
        if ns >= 0:
            nu += k // 2
            ns -= k // 2 + k % 2
        else:
            ns -= k // 2
            nu += k // 2 + k % 2
        k = min_n
    return np.linspace(ns * unit, nu * unit, k + 1)
