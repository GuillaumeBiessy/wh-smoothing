"""Fitting machinery: penalized regression, PIRLS for the Poisson likelihood, criteria and selection of lambda.

Port of ``R/main.R`` and ``R/tools.R`` of the R package WH 3.0.0, in one and two dimensions. Data of a
two-dimensional fit are handled as vectors in column-major order (first dimension varying fastest), as in R.
"""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np

from . import _band
from ._optim import DBL_EPSILON, UnirootError, nmmin, optimize, uniroot_downx

# Search interval of log(lambda) for Brent's algorithm in 1D, lambda in [1e-6, 1e12].
LOG_LAMBDA_INTERVAL = (-6 * math.log(10), 12 * math.log(10))
# Distance in log(lambda) to an end of that interval under which the selected lambda lies at the boundary.
EDGE_TOL = math.log(10)
# Maximum number of PIRLS iterations.
MAX_ITER = 200
# Numerically singular penalized system A = W + lambda P: refused when 1 / (A_kk Sigma_kk) falls below
# PIVOT_TOL * p on a row k of positive weight (Sigma = A^-1).
PIVOT_TOL = 1e3 * DBL_EPSILON
# Relative rounding floor of a Poisson deviance (times sum(d)), added to the PIRLS stopping threshold.
DEV_FLOOR_REL = DBL_EPSILON
DBL_MAX = sys.float_info.max
# Rank under which the polynomial trend left free by the penalty is taken as undetermined by the weighted cells
# (relative tolerance of the QR decomposition of its orthonormal basis restricted to those cells).
RANK_TOL = 1e-10


class WHSingularSystemError(ValueError):
    """The penalized system cannot be solved in double precision (class ``wh_singular_system`` in R)."""

    MESSAGES = {
        "fit": (
            "the penalized system is numerically singular: the weights `wt` (or exposures `ec`) carry too "
            "little information relative to the penalty for double precision; rescale them or check `lam`"),
        "extrapolation": (
            "the extrapolation system is numerically singular: `newdata` extends too far from the observations "
            "for double precision"),
        "start": (
            "the selection of the smoothing parameters cannot start: the penalized system is numerically "
            "singular at its starting values, the weights `wt` (or exposures `ec`) carry too little information"),
        "not_identified": (
            "the penalized system is singular whatever `lam`: the positions of positive weight `wt` (or exposure "
            "`ec`) do not determine the polynomial trend that the penalty leaves free (degree below `q` in each "
            "dimension); observe more distinct positions, or lower `q`"),
        "not_finite": (
            "the penalized system is not finite: the weights of the iterative fit overflowed; check the scale of "
            "`d` and `ec`, and the starting values if any were supplied"),
    }

    def __init__(self, what: str = "fit"):
        self.what = what
        super().__init__(self.MESSAGES[what])


# Elementwise helpers----

def _sum(x: np.ndarray) -> float:
    """Correctly rounded sum, the double-precision counterpart of R's sum(), which accumulates in extended
    precision. It does not make the PIRLS step-halving decisions taken at rounding level coincide with R's:
    those also depend on the rounding of the band solves."""
    return math.fsum(np.ravel(x).tolist())


def _gcv(n_pos: int, dev: float, sum_edf: float) -> float:
    """GCV criterion; infinite, as in R, when the fit interpolates the data (sum_edf = n_pos)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(n_pos) * dev / (n_pos - sum_edf) ** 2)


def _safe_log(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(x)


def init_y_hat(d: np.ndarray, off: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.where(off == -np.inf, 0.0, np.log(np.maximum(d, 1e-8)) - off)


def compute_z(y_hat: np.ndarray, new_wt: np.ndarray, d: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return y_hat + np.where(new_wt == 0, 0.0, d / new_wt - 1)


def compute_res_deviance(D: np.ndarray, D_hat: np.ndarray) -> np.ndarray:
    """Deviance residuals of a Poisson model."""
    D_diff = D - D_hat
    with np.errstate(divide="ignore", invalid="ignore"):
        log_D_diff = np.where(D == 0, 0.0, D * (np.log(D) - np.log(D_hat)))
    return np.sign(D_diff) * np.sqrt(2 * np.maximum(log_D_diff - D_diff, 0))


def get_tXWz_reg(y: np.ndarray, wt: np.ndarray) -> np.ndarray:
    # a zero weight cancels its observation, which may be missing
    with np.errstate(invalid="ignore"):
        return np.where(wt == 0, 0.0, wt * y)


def compute_res_reg(y: np.ndarray, y_hat: np.ndarray, wt: np.ndarray) -> np.ndarray:
    y = np.where(wt == 0, 0.0, y)
    return np.sqrt(wt) * (y - y_hat)


def get_l_sat(n: int) -> float:
    return -n / 2 * math.log(2 * math.pi)


def _r_mean(x: np.ndarray) -> float:
    """Mean as computed by R: accumulated in extended precision, then refined by the mean of the deviations."""
    x = np.ravel(x)
    s = math.fsum(x.tolist()) / x.size
    if math.isfinite(s):
        s += math.fsum((x - s).tolist()) / x.size
    return s


# Penalty----

class Penalty:
    """Penalty of a grid of ``n`` points (one or two dimensions) with difference orders ``q``.

    Holds the compact penalty of each dimension and, in two dimensions, the eigenvalues ``s`` of the penalty
    attached to each cell (``eigen_dec`` and ``get_model_matrices`` of WH).
    """

    def __init__(self, n: tuple[int, ...], q: tuple[int, ...]):
        self.n = tuple(int(v) for v in n)
        self.q = tuple(int(v) for v in q)
        self.dims = len(self.n)
        self.p = math.prod(self.n)
        if self.dims == 1:
            self.P = _band.create_P_compact(self.n[0], self.q[0])
            self.s = None  # the 1D criterion uses the closed form of log_pdet_P instead of eigenvalues
        else:
            eig = [eigen_dec(m, k) for m, k in zip(self.n, self.q)]
            self.P = (eig[0][0], eig[1][0])
            self.s = (np.tile(eig[0][1], self.n[1]), np.repeat(eig[1][1], self.n[0]))

    def lambda_P(self, lam: np.ndarray) -> np.ndarray:
        if self.dims == 1:
            return lam[0] * self.P
        return _band.combine_P_compact(lam[0] * self.P[0], lam[1] * self.P[1])

    def diag_P(self) -> list[np.ndarray]:
        """Diagonal of the penalty of each dimension, on every cell (2D)."""
        return [np.tile(self.P[0][-1, :], self.n[1]), np.repeat(self.P[1][-1, :], self.n[0])]

    def RESS(self, y_hat: np.ndarray) -> np.ndarray:
        """Residual sums of squares of the differences of order q, in each dimension."""
        if self.dims == 1:
            delta = np.diff(y_hat, n=self.q[0])
            return np.array([_sum(delta * delta)])
        Y = np.reshape(y_hat, self.n, order="F")
        d1 = np.diff(Y, n=self.q[0], axis=0)
        d2 = np.diff(Y, n=self.q[1], axis=1)
        return np.array([_sum(d1 * d1), _sum(d2 * d2)])

    def pen(self, lam: np.ndarray, RESS: np.ndarray) -> float:
        return _sum(lam * RESS)

    def K(self, lam: np.ndarray, R: np.ndarray) -> float:
        if self.dims == 1:
            p, q = self.p, self.q[0]
            # lam = 0 is allowed, as in R: log(0) = -Inf and the criterion is infinite
            log_lam = math.log(lam[0]) if lam[0] > 0 else -math.inf
            log_det_S = (p - q) * log_lam + _band.log_pdet_P(p, q)
        else:
            s1, s2 = self.s
            is_s_pos = (s1 != 0) | (s2 != 0)
            with np.errstate(divide="ignore"):
                log_det_S = _sum(np.log((lam[0] * s1 + lam[1] * s2)[is_s_pos]))
        diag_R = R[-1, :]
        return float(2 * np.sum(np.log(diag_R)) - log_det_S - math.prod(self.q) * math.log(2 * math.pi))


def eigen_dec(n: int, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Compact penalty of order q on n points and its eigenvalues, the q smallest set to 0 (null space)."""
    P = _band.create_P_compact(n, q)
    s = _band.eigenvalues_compact(P)
    s[:q] = 0  # numerical issues without this line
    return P, s


# Criteria----

def compute_REML(dev: float, pen: float, K: float, l_sat: float = 0.0) -> float:
    return (dev + pen) / 2 + K / 2 - l_sat


def get_diagnosis(dev, pen, sum_edf, n_pos, penalty, lam, R, l_sat=0.0) -> dict:
    AIC = dev + 2 * sum_edf
    BIC = dev + math.log(n_pos) * sum_edf
    GCV = _gcv(n_pos, dev, sum_edf)
    K = penalty.K(lam, R)
    REML = compute_REML(dev, pen, K, l_sat)
    return dict(dev=dev, pen=pen, K=K, sum_edf=sum_edf, n_pos=n_pos, AIC=AIC, BIC=BIC, GCV=GCV, REML=REML)


# Penalized solves----

def cholesky_or_singular(C: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(C[-1, :])):
        raise WHSingularSystemError("not_finite")
    R, info = _band.cholesky_compact(C)
    if info != 0 or not np.all(np.isfinite(R[-1, :])):
        raise WHSingularSystemError("fit")
    return R


def is_numerically_singular(R: np.ndarray, wt: np.ndarray, diag_A: np.ndarray) -> bool:
    pos = wt > 0
    if not np.any(pos):
        return True
    tol = PIVOT_TOL * diag_A.size
    if np.min(wt[pos] / diag_A[pos]) >= tol:
        return False
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = 1 / (diag_A[pos] * _band.diag_V_compact(R)[pos])
    return not (np.min(ratio) >= tol)


def fit_pen_reg(wt: np.ndarray, tXWz: np.ndarray, lambda_P: np.ndarray) -> dict:
    A = lambda_P.copy()
    A[-1, :] += wt
    diag_A = A[-1, :].copy()
    R = cholesky_or_singular(A)
    if is_numerically_singular(R, wt, diag_A):
        raise WHSingularSystemError("fit")
    return dict(y_hat=_band.backsolve2(R, tXWz), R=R)


def _qr_rank(M: np.ndarray, tol: float) -> int:
    """Rank of M by the rule of LINPACK ``dqrdc2`` (``qr()`` of R): a column is negligible when the norm of its
    part orthogonal to the columns kept before it falls below ``tol`` times its own norm."""
    n_row, n_col = M.shape
    Q = np.zeros((n_row, 0))
    for j in range(n_col):
        col = M[:, j]
        norm0 = np.linalg.norm(col)
        if norm0 == 0:
            norm0 = 1.0
        r = col - Q @ (Q.T @ col)
        r = r - Q @ (Q.T @ r)
        norm_r = np.linalg.norm(r)
        if norm_r >= tol * norm0 and Q.shape[1] < n_row:
            Q = np.column_stack([Q, r / norm_r])
    return Q.shape[1]


def check_identifiable(pos: np.ndarray, n: tuple[int, ...], q: tuple[int, ...]) -> None:
    """The cells of positive weight must determine the polynomial trend left free by the penalty (degree below
    q in each dimension): otherwise the penalized system is singular whatever the smoothing parameters.

    ``pos``: cells of positive weight, as a vector in column-major order.
    """
    if len(n) == 1:
        ok = np.sum(pos) >= q[0]
    else:
        def basis(m, k):
            x = np.linspace(-1.0, 1.0, m)
            return np.linalg.qr(np.power.outer(x, np.arange(k, dtype=float)))[0]

        B1, B2 = basis(n[0], q[0]), basis(n[1], q[1])
        cells = np.flatnonzero(pos)
        i, j = cells % n[0], cells // n[0]
        M = B1[np.ix_(i, np.tile(np.arange(q[0]), q[1]))] * B2[np.ix_(j, np.repeat(np.arange(q[1]), q[0]))]
        ok = M.shape[0] >= M.shape[1] and _qr_rank(M, RANK_TOL) == M.shape[1]
    if not ok:
        raise WHSingularSystemError("not_identified")


# Fits at fixed lambda----

def fit_fixed_lambda_reg(y, wt, tXWz, lambda_P, penalty, lam) -> dict:
    fit = fit_pen_reg(wt, tXWz, lambda_P)
    res = compute_res_reg(y, fit["y_hat"], wt)
    RESS = penalty.RESS(fit["y_hat"])
    return dict(wt=wt, tXWz=tXWz, y_hat=fit["y_hat"], R=fit["R"], res=res, dev=_sum(res * res),
                RESS=RESS, pen=penalty.pen(lam, RESS))


def _print_fit_infos(procedure, lam, counter, metric, value, old_value=None, valid_step=None,
                     step_factor=None, final=False):
    fmt = lambda v: f"{v:.3g}"  # noqa: E731
    lam_str = ", ".join(fmt(v) for v in np.atleast_1d(lam))
    if final:
        s = f"{procedure} procedure completed in {counter} iterations, smoothing parameters: {lam_str}"
    else:
        s = (f"Starting {procedure} procedure\n" if counter == 1 else "") + \
            f"Iteration {counter}, smoothing parameters: {lam_str}"
    if valid_step is not None:
        s += f" (step-halving factor {fmt(step_factor)})"
    if counter == 1 or final:
        s += f", {'final' if final else 'initial'} {metric}: {fmt(value)}"
    else:
        s += f", {metric}: {fmt(old_value)} => {fmt(value)}"
        if valid_step is not None:
            s += " (accepted)" if valid_step else " (rejected)"
    print(s)


def _get_valid_beta(y_hat, new_y_hat, d, off, penalty, lam, counter, verbose, old_dev_pen, step_halving,
                    halving_tr=1024):
    step_y = new_y_hat - y_hat if counter > 1 else None
    step_factor = 1
    valid = False
    while not valid:
        cand = y_hat + step_y / step_factor if (counter > 1 and step_factor < halving_tr) else y_hat
        with np.errstate(over="ignore"):
            new_wt = np.exp(cand + off)
        res = compute_res_deviance(d, new_wt)
        dev = _sum(res * res)
        RESS = penalty.RESS(cand)
        pen = penalty.pen(lam, RESS)
        dev_pen = dev + pen
        if step_factor == 1:
            full_step_dev_pen = dev_pen
        # a candidate whose penalized deviance is not a number is not an improvement
        valid = counter == 1 or not step_halving or bool(dev_pen <= old_dev_pen)
        if verbose > 1:
            _print_fit_infos("PIRLS", lam, counter, "penalized deviance", dev_pen, old_dev_pen,
                             valid if (counter != 1 and step_halving) else None, step_factor)
        if not valid:
            step_factor *= 2
    reverted = counter > 1 and step_factor >= halving_tr
    if verbose > 0 and reverted:
        print(f"PIRLS step divider reached {halving_tr}. Reverting to initial parameter estimate")
    return dict(y_hat=cand, new_wt=new_wt, res=res, dev=dev, RESS=RESS, pen=pen, dev_pen=dev_pen,
                reverted=reverted, rise=(full_step_dev_pen - old_dev_pen) if reverted else 0.0)


def fit_fixed_lambda_ml(d, off, lambda_P, penalty, lam, verbose, tol_dev, eta_start, step_halving) -> dict:
    y_hat = init_y_hat(d, off) if eta_start is None else eta_start
    with np.errstate(over="ignore"):
        new_wt = np.exp(y_hat + off)
    counter = 0
    dev_pen = math.inf
    sum_d = float(np.sum(d))
    while True:
        counter += 1
        old_dev_pen = dev_pen
        wt = new_wt
        z = compute_z(y_hat, new_wt, d)
        tXWz = wt * z
        fit = fit_pen_reg(wt, tXWz, lambda_P)
        if counter == 1:
            y_hat = fit["y_hat"]
        vb = _get_valid_beta(y_hat, fit["y_hat"], d, off, penalty, lam, counter, verbose, old_dev_pen,
                             step_halving)
        y_hat, new_wt, dev_pen = vb["y_hat"], vb["new_wt"], vb["dev_pen"]
        # the rounding floor lets an exactly null penalized deviance (exact fit) converge
        tol_abs = tol_dev * old_dev_pen + DEV_FLOOR_REL * sum_d
        stalled = vb["reverted"] and not bool(vb["rise"] < tol_abs + tol_dev * sum_d)
        converged = counter > 1 and not stalled and (vb["reverted"] or bool(old_dev_pen - dev_pen < tol_abs))
        if converged or stalled or counter >= MAX_ITER:
            break
    if verbose > 0:
        _print_fit_infos("PIRLS", lam, counter, "penalized deviance", dev_pen, old_dev_pen, final=True)
    return dict(wt=wt, tXWz=tXWz, z=z, y_hat=y_hat, R=fit["R"], res=vb["res"], dev=vb["dev"],
                RESS=vb["RESS"], pen=vb["pen"], iterations=counter, converged=converged, stalled=stalled)


def _flat(x):
    """Column-major vector of a 1D or 2D array (None stays None)."""
    return None if x is None else np.ravel(x, order="F")


def fixed_lambda(*, reg, lam, q, d=None, ec=None, y=None, wt=None, verbose=1,
                 tol_dev=DBL_EPSILON ** 0.5, eta_start=None, step_halving=True) -> dict:
    """Fit at fixed smoothing parameters (``WH_fixed_lambda`` of WH), in one or two dimensions.

    Inputs are vectors (1D) or matrices (2D); ``lam`` and ``q`` hold one value per dimension. ``eta_start`` is
    a column-major vector. Outputs have the shape of the inputs.
    """
    shape = (y if reg else d).shape
    lam = np.asarray(lam, dtype=float)
    penalty = Penalty(shape, q)
    lambda_P = penalty.lambda_P(lam)
    d, ec, y, wt = _flat(d), _flat(ec), _flat(y), _flat(wt)
    pos = (wt != 0) if reg else (ec != 0)
    n_pos = int(np.sum(pos))
    check_identifiable(pos, penalty.n, penalty.q)

    if reg:
        fit = fit_fixed_lambda_reg(y, wt, get_tXWz_reg(y, wt), lambda_P, penalty, lam)
        inner = dict(iterations=0, converged=True)
    else:
        off = np.where(ec == 0, -np.inf, _safe_log(ec))
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where((d == 0) | (ec == 0), np.nan, _safe_log(d) - off)
        fit = fit_fixed_lambda_ml(d, off, lambda_P, penalty, lam, verbose, tol_dev, eta_start, step_halving)
        wt = fit["wt"]
        inner = dict(iterations=fit["iterations"], converged=fit["converged"])
        if not fit["converged"]:
            if fit["stalled"]:
                warnings.warn(
                    f"PIRLS found no step decreasing the penalized deviance at iteration {fit['iterations']} "
                    "and returned its previous estimate, without meeting its convergence criterion",
                    stacklevel=3)
            else:
                warnings.warn(
                    f"PIRLS stopped after {MAX_ITER} iterations without meeting its convergence criterion",
                    stacklevel=3)

    diag_V = _band.diag_V_compact(fit["R"])
    l_sat = get_l_sat(n_pos) if reg else 0.0
    edf = wt * diag_V
    sum_edf = float(np.sum(edf))
    diagnosis = get_diagnosis(fit["dev"], fit["pen"], sum_edf, n_pos, penalty, lam, fit["R"], l_sat)

    def out(v):
        return np.reshape(v, shape, order="F")

    return dict(y=out(y), y_hat=out(fit["y_hat"]), std_y_hat=out(np.sqrt(diag_V)), res=out(fit["res"]),
                edf=out(edf), diagnosis=diagnosis, wt=out(wt), tXWz=fit["tXWz"], R=fit["R"], lam=lam,
                q=penalty.q, convergence=dict(converged=inner["converged"], inner=inner, outer=None))


def _score(criterion, fit, n_pos, penalty, lam, reg):
    """Criterion of an evaluation of the selection (``WH_outer_aux`` of WH)."""
    l_sat = get_l_sat(n_pos) if reg else 0.0
    if criterion != "REML":
        sum_edf = float(np.sum(fit["wt"] * _band.diag_V_compact(fit["R"])))
    if criterion == "AIC":
        return fit["dev"] + 2 * sum_edf
    if criterion == "BIC":
        return fit["dev"] + math.log(n_pos) * sum_edf
    if criterion == "GCV":
        return _gcv(n_pos, fit["dev"], sum_edf)
    return compute_REML(fit["dev"], fit["pen"], penalty.K(lam, fit["R"]), l_sat)


def _boundary_warnings(lam, at_lower, at_upper):
    lam_str = ", ".join(f"{v:.3g}" for v in np.atleast_1d(lam))
    if at_upper:
        warnings.warn(
            f"Selected smoothing parameter ({lam_str}) at the upper boundary of the search interval [1e-6, 1e12]: "
            "the fit is close to the polynomial left unpenalized by the differences of order q", stacklevel=4)
    if at_lower:
        warnings.warn(
            f"Selected smoothing parameter ({lam_str}) at the lower boundary of the search interval [1e-6, 1e12]: "
            "the fit is close to the observations themselves, with almost no smoothing", stacklevel=4)


def outer_1d(*, reg, q, criterion, d=None, ec=None, y=None, wt=None, verbose=1,
             tol_dev=DBL_EPSILON ** 0.5, step_halving=(True, True)) -> dict:
    """Selection of the smoothing parameter by Brent's algorithm, then final fit (``WH_outer`` of WH, 1D)."""
    penalty = Penalty((y if reg else d).shape, q)
    pos = (wt != 0) if reg else (ec != 0)
    n_pos = int(np.sum(pos))
    check_identifiable(pos, penalty.n, penalty.q)
    criterion_display = "LAML" if (criterion == "REML" and not reg) else criterion

    if reg:
        tXWz = get_tXWz_reg(y, wt)
    else:
        off = np.where(ec == 0, -np.inf, _safe_log(ec))

    state = dict(counter=0, n_failed=0, old_score=math.inf, eta_start=None, track=[])

    def aux(log_lambda: float) -> float:
        state["counter"] += 1
        lam = np.array([math.exp(log_lambda)])
        state["track"].append(float(lam[0]))
        lambda_P = penalty.lambda_P(lam)
        try:
            if reg:
                fit = fit_fixed_lambda_reg(y, wt, tXWz, lambda_P, penalty, lam)
            else:
                fit = fit_fixed_lambda_ml(d, off, lambda_P, penalty, lam, verbose - 1, tol_dev,
                                          state["eta_start"], step_halving[1])
        except WHSingularSystemError:
            state["n_failed"] += 1
            if verbose > 1:
                print(f"Iteration {state['counter']} : numerically singular system, criterion set to Inf")
            return DBL_MAX
        if not reg:
            state["eta_start"] = fit["y_hat"]
        score = _score(criterion, fit, n_pos, penalty, lam, reg)
        if verbose > 1:
            _print_fit_infos("optim", lam, state["counter"], criterion_display, score, state["old_score"])
        state["old_score"] = score
        # stats::optimize replaces a value that is not finite by the largest double
        return score if math.isfinite(score) else DBL_MAX

    log_lambda, _ = optimize(aux, *LOG_LAMBDA_INTERVAL)  # Brent (1973), as stats::optimize
    lam = math.exp(log_lambda)
    at_lower = log_lambda <= LOG_LAMBDA_INTERVAL[0] + EDGE_TOL
    at_upper = log_lambda >= LOG_LAMBDA_INTERVAL[1] - EDGE_TOL

    out = fixed_lambda(reg=reg, lam=[lam], q=q, d=d, ec=ec, y=y, wt=wt, verbose=verbose - 1, tol_dev=tol_dev,
                       eta_start=state["eta_start"], step_halving=step_halving[0])
    if verbose > 0:
        _print_fit_infos("Outer", lam, state["counter"], criterion_display, out["diagnosis"][criterion], final=True)
    _boundary_warnings(lam, at_lower, at_upper)
    out["convergence"]["outer"] = dict(evaluations=state["counter"], failed_evaluations=state["n_failed"],
                                       boundary=bool(at_lower or at_upper), code=0)
    out["convergence"]["converged"] = out["convergence"]["inner"]["converged"]
    out["lambda_track"] = state["track"]
    return out


def find_starting_lambda(wt: np.ndarray, diag_P: np.ndarray, ratio: float) -> float:
    """Smoothing parameter at which the average share of each observation in its own fitted value, under the
    penalty of one dimension alone, equals ``ratio`` (``find_starting_lambda`` of WH).

    A ratio out of reach, or a root that ``uniroot`` cannot bracket, gives the smallest lambda of the search
    interval, as in WH.
    """
    lambda_min = math.exp(LOG_LAMBDA_INTERVAL[0])
    if np.sum(wt > 0) / wt.size <= ratio:
        return lambda_min

    def f(x):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return _r_mean(wt / (wt + math.exp(x) * diag_P)) - ratio

    try:
        return math.exp(uniroot_downx(f, *LOG_LAMBDA_INTERVAL))
    except (UnirootError, OverflowError):
        return lambda_min


def outer_2d(*, reg, q, criterion, d=None, ec=None, y=None, wt=None, verbose=1, tol_crit=DBL_EPSILON ** 0.5,
             tol_dev=DBL_EPSILON ** 0.5, step_halving=(True, True), lambda_start_ratio=0.2,
             auto_transpose=True) -> dict:
    """Selection of the smoothing parameters by Nelder-Mead, then final fit (``WH_outer`` of WH, 2D).

    The selection runs on the transposed table when that narrows the band of the penalized system; its
    ``lambda_track`` then lists the smoothing parameters in that transposed order, as in WH.
    """
    n = (y if reg else d).shape
    q = tuple(q)
    auto_transpose = auto_transpose and (q[1] + 1) * n[0] > (q[0] + 1) * n[1]
    d_o, ec_o, y_o, wt_o = d, ec, y, wt
    if auto_transpose:
        d, ec, y, wt = (None if v is None else v.T for v in (d, ec, y, wt))
        n, q = n[::-1], q[::-1]
    if not (isinstance(lambda_start_ratio, (int, float)) and 0 < lambda_start_ratio < 1):
        raise ValueError("lambda_start_ratio should be a number strictly between 0 and 1")
    criterion_display = "LAML" if (criterion == "REML" and not reg) else criterion

    penalty = Penalty(n, q)
    d, ec, y, wt = _flat(d), _flat(ec), _flat(y), _flat(wt)
    pos = (wt != 0) if reg else (ec != 0)
    n_pos = int(np.sum(pos))
    check_identifiable(pos, penalty.n, penalty.q)

    if reg:
        tXWz = get_tXWz_reg(y, wt)
        wt_start = wt
    else:
        off = np.where(ec == 0, -np.inf, _safe_log(ec))
        with np.errstate(over="ignore"):
            wt_start = np.exp(init_y_hat(d, off) + off)
    lam_start = np.array([find_starting_lambda(wt_start, dp, lambda_start_ratio) for dp in penalty.diag_P()])

    state = dict(counter=0, n_failed=0, old_score=math.inf, eta_start=None, track=[])

    def aux(log_lambda: np.ndarray) -> float:
        state["counter"] += 1
        lam = np.exp(log_lambda)
        state["track"].append(lam.copy())
        lambda_P = penalty.lambda_P(lam)
        try:
            if reg:
                fit = fit_fixed_lambda_reg(y, wt, tXWz, lambda_P, penalty, lam)
            else:
                fit = fit_fixed_lambda_ml(d, off, lambda_P, penalty, lam, verbose - 1, tol_dev,
                                          state["eta_start"], step_halving[1])
        except WHSingularSystemError:
            # Nelder-Mead cannot start from a refused system
            if state["counter"] == 1:
                raise WHSingularSystemError("start") from None
            state["n_failed"] += 1
            if verbose > 1:
                print(f"Iteration {state['counter']} : numerically singular system, criterion set to Inf")
            return math.inf
        if not reg:
            state["eta_start"] = fit["y_hat"]
        score = _score(criterion, fit, n_pos, penalty, lam, reg)
        if verbose > 1:
            _print_fit_infos("optim", lam, state["counter"], criterion_display, score, state["old_score"])
        state["old_score"] = score
        return score

    # Nelder and Mead (1965), as stats::optim
    log_lambda, _, code, _ = nmmin(aux, np.log(lam_start), intol=tol_crit)
    lam = np.exp(log_lambda)
    at_lower = bool(np.any(log_lambda <= LOG_LAMBDA_INTERVAL[0] + EDGE_TOL))
    at_upper = bool(np.any(log_lambda >= LOG_LAMBDA_INTERVAL[1] - EDGE_TOL))

    eta_start = state["eta_start"]
    if auto_transpose:
        lam, q = lam[::-1], q[::-1]
        if eta_start is not None:
            eta_start = np.ravel(np.reshape(eta_start, n, order="F").T, order="F")

    out = fixed_lambda(reg=reg, lam=lam, q=q, d=d_o, ec=ec_o, y=y_o, wt=wt_o, verbose=verbose - 1,
                       tol_dev=tol_dev, eta_start=eta_start, step_halving=step_halving[0])
    if verbose > 0:
        _print_fit_infos("Outer", lam, state["counter"], criterion_display, out["diagnosis"][criterion], final=True)
    _boundary_warnings(lam, at_lower, at_upper)
    if code != 0:
        warnings.warn(f"The Nelder-Mead optimization of the smoothing parameters did not converge (convergence code "
                      f"{code})", stacklevel=3)
    out["convergence"]["outer"] = dict(evaluations=state["counter"], failed_evaluations=state["n_failed"],
                                       boundary=at_lower or at_upper, code=code)
    out["convergence"]["converged"] = out["convergence"]["inner"]["converged"] and code == 0
    out["lambda_track"] = state["track"]
    return out
