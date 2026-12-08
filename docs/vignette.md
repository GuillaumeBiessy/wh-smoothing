# Getting started with wh-smoothing

`wh-smoothing` builds experience tables for life insurance risks (mortality, disability, long-term care,
lapse…) by Whittaker-Henderson smoothing of observed events and exposures, by age or by age and a second
variable such as duration. It follows the statistical framework of Biessy (2025),
[arXiv:2306.06932](https://doi.org/10.48550/arXiv.2306.06932), and gives the same results as the R package
[WH](https://cran.r-project.org/package=WH) 3.0.0.

The function `wh()` takes the number of observed events `d` and the central exposure `ec`, as vectors (one
dimension) or matrices (two dimensions). It smooths the log-hazard rates `log(d / ec)` under the exact Poisson
likelihood of the data, and selects the smoothing parameters by marginal likelihood (REML). Two fictive
datasets come with the package: `portfolio_mort` (deaths of an annuity portfolio by age) and `portfolio_LTC`
(deaths of long-term care claimants by age and duration since the onset of the claim).

Plots need matplotlib (`pip install wh-smoothing[plot]`), data frames need pandas.

## One dimension

```python
from wh_smoothing import load_portfolio_mort, wh

m = load_portfolio_mort()                    # {"age", "d", "ec"}, ages 50 to 94
fit = wh(m["d"], m["ec"], positions=m["age"])
```

```text
Outer procedure completed in 14 iterations, smoothing parameters: 9.33e+03, final LAML: 32.1
```

```python
fit
```

```text
An object fitted using the wh function
Initial data contains 45 data points:
  Observation positions:  50  to  94
Smoothing parameter selected: 9.3e+03
Associated degrees of freedom: 6.8
```

The fitted log-hazard rates `fit.y_hat` come with their standard deviations `fit.std_y_hat`. The plot shows
the observed log-rates, the fit and a band of two standard deviations around it:

```python
fit.plot()
```

![One-dimensional fit](figures/fit-1d.png)

`predict()` extrapolates the fit to new positions, here from ages 50–94 to 40–99. Beyond the observations,
the fit is continued as a polynomial of degree `q - 1` and its uncertainty grows with the distance:

```python
pred = fit.predict(range(40, 100))
pred.plot()
```

![One-dimensional fit extrapolated to ages 40 to 99](figures/predict-1d.png)

`fit.plot("res")` and `fit.plot("edf")` show the deviance residuals and the effective degrees of freedom of
each observation. `to_frame()` gathers the results in a pandas DataFrame, with or without prediction:

```python
fit.to_frame("age").head()
```

```text
    age         y     y_hat  std_y_hat       res       edf
0  50.0 -6.770097 -6.574580   0.088134 -1.030518  0.245568
1  51.0 -6.226206 -6.453074   0.073121  1.482649  0.196025
2  52.0 -6.310310 -6.332170   0.061319  0.142829  0.158183
3  53.0 -6.275312 -6.211469   0.052627 -0.432874  0.132848
4  54.0 -6.325123 -6.090473   0.046626 -1.601312  0.118203
```

## Two dimensions

The same function smooths tables, here with ages in rows and durations in columns, with one smoothing
parameter per dimension:

```python
from wh_smoothing import load_portfolio_LTC, wh

t = load_portfolio_LTC()                     # {"age", "duration", "d", "ec"}, 30 ages x 15 durations
fit_2d = wh(t["d"], t["ec"], positions=(t["age"], t["duration"]))
```

```text
Outer procedure completed in 63 iterations, smoothing parameters: 1.21e+03, 1.09, final LAML: 276
```

The plot draws the contour lines of the fitted log-hazard rates, durations on the horizontal axis and ages
on the vertical one:

```python
fit_2d.plot()
```

![Two-dimensional fit](figures/fit-2d.png)

`predict()` takes a pair of new positions, for the rows and for the columns. `plot("std_y_hat")` shows the
standard deviation of the fit, which grows outside the observed table:

```python
pred_2d = fit_2d.predict([range(60, 110), range(0, 20)])
pred_2d.plot("std_y_hat")
```

![Standard deviation of the two-dimensional fit, extrapolated](figures/predict-2d-std.png)

`fit_2d.to_frame("age", "duration")` returns one row per cell, ages varying fastest.

## Main options and outputs

- `lam` fixes the smoothing parameters instead of selecting them (one per dimension in two dimensions, a
  single value standing for both); `criterion` chooses the selection criterion among `"REML"` (default),
  `"AIC"`, `"BIC"` and `"GCV"`.
- `q` sets the order of the differences penalized (default `2`): polynomials of degree `q - 1` are left
  unpenalized. In two dimensions, it takes one value per dimension.
- `reg=True` smooths the crude log-rates `log(d / ec)` with weights `d` (normal approximation) instead of
  the exact likelihood; observations `y` and weights `wt` may be supplied directly to smooth any other
  quantity.
- `positions` gives the positions of the observations (in two dimensions, a pair: rows and columns); pandas
  inputs carry them in their index (and columns).
- A fit holds the fitted values `y_hat`, their standard deviations `std_y_hat`, the deviance residuals
  `res`, the effective degrees of freedom `edf`, a `diagnosis` of the fit (deviance, penalty, criteria) and
  a `convergence` report. `vcov()` returns the variance-covariance matrix of the fitted or predicted values.

## Reference

Biessy, Guillaume. 2025. "Whittaker-Henderson Smoothing Revisited: A Modern Statistical Framework for
Practical Use." *ASTIN Bulletin: The Journal of the IAA*. <https://arxiv.org/abs/2306.06932>.
