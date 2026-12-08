"""Whittaker-Henderson smoothing for the graduation of actuarial tables.

Python counterpart of the R package WH (Biessy, 2025, arXiv:2306.06932).
"""

from ._api import WH1D, WH2D, wh
from ._fit import WHSingularSystemError
from .datasets import load_portfolio_LTC, load_portfolio_mort

__all__ = ["wh", "WH1D", "WH2D", "WHSingularSystemError", "load_portfolio_mort", "load_portfolio_LTC"]
__version__ = "1.0.0"
