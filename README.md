# wh-smoothing

Whittaker-Henderson smoothing for the graduation of actuarial tables used to quantify life insurance
risks. Python counterpart of the R package [WH](https://cran.r-project.org/package=WH), based on the
methods described in Biessy (2025), [arXiv:2306.06932](https://doi.org/10.48550/arXiv.2306.06932).

Smoothing, extrapolation (`predict`), plots and data-frame output are available in one and two dimensions.
Numerical results are checked against WH 3.0.0. The
[vignette](https://github.com/GuillaumeBiessy/wh-smoothing/blob/main/docs/vignette.md) walks through both
cases.

```
pip install wh-smoothing
```

Install the optional dependencies with `pip install wh-smoothing[plot]` for plots (matplotlib), and pandas
for data frames.

```python
from wh_smoothing import load_portfolio_mort, wh

m = load_portfolio_mort()
fit = wh(m["d"], m["ec"], positions=m["age"])   # maximum likelihood, smoothing parameter selected by REML
fit.y_hat, fit.std_y_hat                         # fitted log-hazard rates and their standard deviations
wh(m["d"], m["ec"], lam=1e2, positions=m["age"]) # fixed smoothing parameter
pred = fit.predict(range(40, 100))               # extrapolation to ages 40 to 99
pred.y_pred, pred.std_y_pred, pred.vcov()
fit.plot(), pred.plot()                          # fit and band of two standard deviations; also "res", "edf"
pred.to_frame("age")                             # pandas DataFrame: age, y, y_hat, std_y_hat, res, edf
```

Two-dimensional tables (ages in rows, durations in columns, for instance) take matrices, with one smoothing
parameter and one order per dimension:

```python
from wh_smoothing import load_portfolio_LTC, wh

t = load_portfolio_LTC()
fit = wh(t["d"], t["ec"], positions=(t["age"], t["duration"]))  # smoothing parameters selected by REML
fit.lam                                                           # one per dimension
wh(t["d"], t["ec"], lam=[1e1, 1e2], q=[1, 3], positions=(t["age"], t["duration"]))
fit.predict([range(60, 110), range(0, 20)]).y_pred                # extrapolated table, 50 x 20
fit.plot()                                                        # contour lines; also "std_y_hat", "res", "edf"
fit.to_frame("age", "duration")                                   # one row per cell
```

## License

GPL (>= 3), as the R package WH.
