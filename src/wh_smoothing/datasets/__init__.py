"""Example datasets, shared with the R package WH."""

from __future__ import annotations

from importlib.resources import files

import numpy as np


def load_portfolio_mort() -> dict:
    """Mortality portfolio, one dimension: ``{"age", "d", "ec"}`` as NumPy arrays (ages 50 to 94).

    ``d`` holds the observed deaths and ``ec`` the central exposures, by age.
    """
    path = files(__package__).joinpath("portfolio_mort.csv")
    with path.open("r", encoding="utf-8") as f:
        data = np.loadtxt(f, delimiter=",", skiprows=1)
    return {"age": data[:, 0], "d": data[:, 1], "ec": data[:, 2]}


def load_portfolio_LTC() -> dict:
    """Long-term care portfolio, two dimensions: ``{"age", "duration", "d", "ec"}`` (ages 70 to 99 in rows,
    durations 0 to 14 in columns).

    ``d`` holds the observed events and ``ec`` the central exposures, as ``(30, 15)`` matrices.
    """
    path = files(__package__).joinpath("portfolio_LTC.csv")
    with path.open("r", encoding="utf-8") as f:
        data = np.loadtxt(f, delimiter=",", skiprows=1)
    age = np.unique(data[:, 0])
    duration = np.unique(data[:, 1])
    shape = (age.size, duration.size)
    return {"age": age, "duration": duration,
            "d": np.reshape(data[:, 2], shape, order="F"), "ec": np.reshape(data[:, 3], shape, order="F")}
