"""Writes the figures of docs/vignette.md.

Usage, from the root of the repository, with wh-smoothing and matplotlib installed:
    python tools/make_vignette_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wh_smoothing import load_portfolio_LTC, load_portfolio_mort, wh  # noqa: E402

OUT = Path("docs/figures")


def save(fit, name, what=None):
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    fit.plot(*(() if what is None else (what,)), ax=ax)
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


OUT.mkdir(parents=True, exist_ok=True)
m = load_portfolio_mort()
fit = wh(m["d"], m["ec"], positions=m["age"], verbose=0)
save(fit, "fit-1d")
save(fit.predict(range(40, 100)), "predict-1d")
t = load_portfolio_LTC()
fit_2d = wh(t["d"], t["ec"], positions=(t["age"], t["duration"]), verbose=0)
save(fit_2d, "fit-2d")
save(fit_2d.predict([range(60, 110), range(0, 20)]), "predict-2d-std", "std_y_hat")
print("figures written to", OUT)
