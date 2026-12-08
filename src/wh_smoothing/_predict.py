"""Extrapolation of a fit beyond its observations (``predict`` and ``vcov(pred = TRUE)`` of WH 3.0.0).

One dimension: beyond the observations, the posterior of the fit is a random walk of order q started at the
nearest boundary. With the state x = (y, its backward differences of order 1 to q - 1) at the last observed
position, each new position adds an innovation of variance 1 / lambda to the difference of order q - 1, which
cumulates upwards. The mean continues the fit as a polynomial of degree q - 1. Only the observed system is
used: no system is solved on the new positions, whose conditioning would grow with their number. The left side
is the right side of the reversed series, whose penalty is the same.
"""

from __future__ import annotations

from math import comb

import numpy as np
from scipy.linalg import solve_triangular

from . import _band, _fit


def get_pred_grid(data: np.ndarray, newdata: np.ndarray) -> dict:
    """Regular grid spanning the observations and ``newdata``: the grid, the (0-based) indices of the
    observations on it, and the indices of the positions to return (the union of both, sorted)."""
    data = np.asarray(data, dtype=float)
    newdata = np.atleast_1d(np.asarray(newdata, dtype=float))
    step = data[1] - data[0] if data.size > 1 else 1.0
    if data.size > 2 and np.any(np.abs(np.diff(data) - step) > 1e-8 * abs(step)):
        raise ValueError("Extrapolation requires equally spaced observation positions")
    k = (np.concatenate([data, newdata]) - data[0]) / step
    if np.any(np.abs(k - np.round(k)) > 1e-8):
        raise ValueError(f"newdata should only contain positions on the grid of the observations (step {step:g})")
    k = np.round(k).astype(int)
    k_min = int(k.min())
    grid = data[0] + step * np.arange(k_min, int(k.max()) + 1)
    return dict(grid=grid, ind_fit=np.arange(data.size) - k_min, keep=np.unique(k) - k_min)


def boundary_diff_coef(q: int) -> np.ndarray:
    """Coefficients (q x q) of the backward differences of order 0 to q - 1 at the last of q positions."""
    Tm = np.zeros((q, q))
    for k in range(q):
        Tm[q - 1 - k:q, k] = [(-1) ** j * comb(k, j) for j in range(k, -1, -1)]
    return Tm


def compact_tail_block(R: np.ndarray, q: int) -> np.ndarray:
    """Bottom-right q x q block of an upper band Cholesky factor of half bandwidth q, in compact storage."""
    p = R.shape[1]
    B = np.zeros((q, q))
    for j in range(q):
        for i in range(j + 1):
            B[i, j] = R[q + i - j, p - q + j]
    return B


def boundary_state(R: np.ndarray, y_hat: np.ndarray, q: int) -> dict:
    """State of the fit at its last position, and its covariance T' A^-1 T = G' G with G = R^-T T. T lives on
    the last q rows, and so does G: only the bottom-right block of R is involved."""
    p = y_hat.size
    Tm = boundary_diff_coef(q)
    G = solve_triangular(compact_tail_block(R, q), Tm, trans="T", lower=False)
    return dict(x=Tm.T @ y_hat[p - q:], C=G.T @ G, G=G)


def reversed_factor_1d(fit) -> np.ndarray:
    """Band Cholesky factor of the observed system of a 1D fit, on the reversed series."""
    A = fit.lam * _band.create_P_compact(fit.wt.size, fit.q)
    A[-1, :] += fit.wt[::-1]
    return _fit.cholesky_or_singular(A)


def boundary_state_1d(fit, side: str) -> dict:
    """State at the right (last) or left (first) boundary of a 1D fit, oriented outwards, with its factor."""
    R = fit.R if side == "right" else reversed_factor_1d(fit)
    y_hat = fit.y_hat if side == "right" else fit.y_hat[::-1]
    return dict(boundary_state(R, y_hat, fit.q), R=R)


def walk_coef(m: int, q: int) -> np.ndarray:
    """m x q coefficients of the walk on the state: the value t steps away is a_t' x, a_t,l = C(t + l - 2, l - 1)."""
    return np.array([[comb(t + l - 2, l - 1) for l in range(1, q + 1)] for t in range(1, m + 1)], dtype=float)


def extrapolate_walk(state: dict, lam: float, m: int) -> dict:
    """Values and variances of the m positions of the walk from a boundary state."""
    q = state["x"].size
    a = walk_coef(m, q)
    innov = np.cumsum(np.array([comb(t - 1 + q - 1, q - 1) for t in range(1, m + 1)], dtype=float) ** 2) / lam
    return dict(y=a @ state["x"], v=np.sum((a @ state["C"]) * a, axis=1) + innov)


def walk_innov_cov(m: int, q: int) -> np.ndarray:
    """m x m covariance of the cumulated innovations of the walk, times lambda:
    Q[s, s + d] = sum_{j = 0}^{s - 1} c_j c_{j + d}, c_j = C(j + q - 1, q - 1)."""
    cj = np.array([comb(j + q - 1, q - 1) for j in range(m)], dtype=float)
    Q = np.zeros((m, m))
    for d in range(m):
        s = np.arange(m - d)
        v = np.cumsum(cj[s] * cj[s + d])
        Q[s, s + d] = v
        Q[s + d, s] = v
    return Q


def predict_1d(fit, newdata) -> dict:
    """Values and standard deviations on the grid of the observations and ``newdata`` (``predict.WH_1d``)."""
    grid = get_pred_grid(fit.positions, newdata)
    ind_fit = grid["ind_fit"]
    n = ind_fit.size
    n_grid = grid["grid"].size
    n_pred = dict(left=int(ind_fit[0]), right=int(n_grid - 1 - ind_fit[-1]))
    y_pred = np.zeros(n_grid)
    std_y_pred = np.zeros(n_grid)
    y_pred[ind_fit] = fit.y_hat
    std_y_pred[ind_fit] = fit.std_y_hat
    for side in ("left", "right"):
        m = n_pred[side]
        if m == 0:
            continue
        walk = extrapolate_walk(boundary_state_1d(fit, side), fit.lam, m)
        rows = ind_fit[n - 1] + 1 + np.arange(m) if side == "right" else np.arange(m)[::-1]
        y_pred[rows] = walk["y"]
        std_y_pred[rows] = np.sqrt(walk["v"])
    keep = grid["keep"]
    return dict(y_pred=y_pred[keep], std_y_pred=std_y_pred[keep], positions_pred=grid["grid"][keep],
                n_pred=n_pred, ind_keep=keep)


def vcov_pred_1d(fit, V: np.ndarray) -> np.ndarray:
    """Full covariance of a predicted 1D fit on its whole grid (left positions, observed, right positions).

    With x_0 the state of a side and S = Cov(y, x_0) = A^-1 T, computed as R^-1 G by one band backward
    substitution: Cov(observed, side step t) = S a_t ; Cov(step s, step t) = a_s' C a_t + Q[s, t] / lambda ;
    Cov(left step s, right step t) = a_s' T_left' A^-1 T_right a_t, the innovations of the two sides being
    independent. Dense by construction, as vcov().
    """
    q, n, n_pred = fit.q, V.shape[0], fit.n_pred
    n_tot = n + n_pred["left"] + n_pred["right"]
    obs = n_pred["left"] + np.arange(n)
    out = np.zeros((n_tot, n_tot))
    out[np.ix_(obs, obs)] = V
    sides = {}
    for side in ("left", "right"):
        m = n_pred[side]
        if m == 0:
            continue
        st = boundary_state_1d(fit, side)
        B = np.zeros((n, q))
        B[n - q:, :] = st["G"]
        S = _band.solve_triangular_compact(st["R"], B)  # side orientation
        if side == "left":
            S = S[::-1, :]                             # data orientation
        a = walk_coef(m, q)
        rows = n_pred["left"] + n + np.arange(m) if side == "right" else np.arange(m)[::-1]
        block = S @ a.T
        out[np.ix_(obs, rows)] = block
        out[np.ix_(rows, obs)] = block.T
        out[np.ix_(rows, rows)] = a @ st["C"] @ a.T + walk_innov_cov(m, q) / fit.lam
        sides[side] = dict(a=a, rows=rows, st=st)
    if len(sides) == 2:
        # T_left' A^-1 T_right = (R^-T T_left)' G_right, R the factor of the right orientation: one forward
        # substitution from the first rows, where T_left lives
        T_left = np.zeros((n, q))
        T_left[:q, :] = boundary_diff_coef(q)[::-1, :]
        H = _band.solve_triangular_compact(fit.R, T_left, transpose=True)[n - q:, :]
        cross = sides["left"]["a"] @ (H.T @ sides["right"]["st"]["G"]) @ sides["right"]["a"].T
        out[np.ix_(sides["left"]["rows"], sides["right"]["rows"])] = cross
        out[np.ix_(sides["right"]["rows"], sides["left"]["rows"])] = cross.T
    return out


# Two dimensions----

def sym_band_matmul(C: np.ndarray, X: np.ndarray, axis: int) -> np.ndarray:
    """Product of the symmetric band matrix ``C`` (compact storage) with ``X`` along ``axis``."""
    X = np.moveaxis(X, axis, 0)
    q = C.shape[0] - 1
    extra = (1,) * (X.ndim - 1)
    Z = C[q, :].reshape(-1, *extra) * X
    for d in range(1, q + 1):
        band = C[q - d, d:].reshape(-1, *extra)  # A[i, i + d], i = 0 .. p - d - 1
        Z[:-d] += band * X[d:]
        Z[d:] += band * X[:-d]
    return np.moveaxis(Z, 0, axis)


def prod_P(lambda_P: tuple[np.ndarray, np.ndarray], Y: np.ndarray) -> np.ndarray:
    """(I ⊗ lambda_1 P_1 + lambda_2 P_2 ⊗ I) vec(Y) for a grid ``Y`` (n1 x n2, or n1 x n2 x k for k vectors),
    as ``get_prod_P_y_compact_cpp`` of WH."""
    return sym_band_matmul(lambda_P[0], Y, 0) + sym_band_matmul(lambda_P[1], Y, 1)


def qr_penalty_new_compact_raw(n_tot, q, lam, new_order: np.ndarray, band: int) -> np.ndarray:
    """Upper factor R (R'R = P_22) of the penalty restricted to the new cells of a 2D extrapolation, by a QR of
    its square root (port of ``qr_penalty_new_compact_cpp`` of WH).

    The rows of X_2, the columns of the new cells in X = [lambda_1^1/2 (I ⊗ D_1) ; lambda_2^1/2 (D_2 ⊗ I)], are
    merged one by one into R by Givens rotations, sorted by their first new cell L: the rows merged before span
    cells up to L + band, so every rotation stays in the window [L, L + band] (George and Heath, 1980). Far from
    the observations P_22 is ill-conditioned: this QR loses sqrt(cond(P_22)) eps where a Cholesky of P_22 would
    lose cond(P_22) eps. ``new_order`` lists the (0-based) grid cells of the new cells in the order of the rows
    of R. R is returned in compact storage with a positive diagonal.
    """
    N1, N2 = n_tot
    q1, q2 = q
    m = new_order.size
    new_idx = np.full(N1 * N2, -1)
    new_idx[new_order] = np.arange(m)

    def diff_coef(qq, scale):
        c = []
        binom = 1.0
        for t in range(qq + 1):
            c.append((-1.0 if (qq - t) % 2 else 1.0) * binom * scale)
            binom = binom * (qq - t) / (t + 1)
        return c

    c1, c2 = diff_coef(q1, np.sqrt(lam[0])), diff_coef(q2, np.sqrt(lam[1]))
    rows = []  # (lead, columns, values) of the rows of X_2, in the order of WH

    def add_row(g0, stride, c):
        cols, vals = [], []
        for t, ct in enumerate(c):
            k = new_idx[g0 + t * stride]
            if k >= 0:
                cols.append(int(k))
                vals.append(ct)
        if cols:
            rows.append((min(cols), cols, vals))

    for j in range(N2):
        for i in range(N1 - q1):
            add_row(i + j * N1, 1, c1)
    for j in range(N2 - q2):
        for i in range(N1):
            add_row(i + j * N1, N1, c2)
    rows.sort(key=lambda r: r[0])  # stable, as std::stable_sort

    bw1 = band + 1
    Rr = np.zeros((m, bw1))  # R(j, j + t) = Rr[j, t]
    filled = np.zeros(m, dtype=bool)
    last_col = np.full(m, -1)
    w = np.zeros(bw1)
    for L, cols, vals in rows:
        hi = min(L + band, m - 1)
        w[:] = 0.0
        for k, v in zip(cols, vals):
            if k > hi:
                raise RuntimeError("Extrapolation row outside the band of its factor")
            w[k - L] = v
        for j in range(L, hi + 1):
            a = w[j - L]
            if a == 0.0:
                continue
            span = hi - j + 1
            if not filled[j]:
                Rr[j, :span] = w[j - L:j - L + span]
                w[j - L:j - L + span] = 0.0
                filled[j] = True
                last_col[j] = hi
                break
            if last_col[j] > hi:
                raise RuntimeError("Extrapolation factor outside its working window")
            r0 = Rr[j, 0]
            rho = np.hypot(r0, a)
            c, s = r0 / rho, a / rho
            Rr[j, 0] = rho
            w[j - L] = 0.0
            if span > 1:
                rt = Rr[j, 1:span].copy()
                wt = w[j - L + 1:j - L + span].copy()
                Rr[j, 1:span] = c * rt + s * wt
                w[j - L + 1:j - L + span] = c * wt - s * rt
            last_col[j] = hi

    C = np.zeros((bw1, m))
    sgn = np.where(Rr[:, 0] < 0.0, -1.0, 1.0)  # an empty row keeps its zero pivot: refused by the caller
    for t in range(bw1):
        j = np.arange(m - t)
        C[band - t, j + t] = sgn[j] * Rr[j, t]
    return C


def qr_penalty_new_compact(n_tot, q, lam, ind_fit: np.ndarray) -> dict:
    """Factor of the penalty of the new cells, numbered along the shorter dimension of the extended grid (band
    min(q_2 n_1, q_1 n_2)); ``perm`` puts the new cells, in grid order, in the order of the rows of R."""
    N = n_tot[0] * n_tot[1]
    new_cells = np.setdiff1d(np.arange(N), ind_fit)
    by_age = q[0] * n_tot[1] < q[1] * n_tot[0]
    band = max(q[0] * n_tot[1], q[1]) if by_age else max(q[1] * n_tot[0], q[0])
    perm = np.lexsort((new_cells // n_tot[0], new_cells % n_tot[0])) if by_age else np.arange(new_cells.size)
    R = qr_penalty_new_compact_raw(n_tot, q, lam, new_cells[perm], band)
    if not np.all(np.isfinite(R)) or not np.all(R[-1, :] > 0):
        raise _fit.WHSingularSystemError("extrapolation")
    return dict(R=R, perm=perm, new_order=new_cells[perm])


def get_y_new_compact(y: np.ndarray, lambda_P, R_22: np.ndarray, n_tot, ind_fit: np.ndarray,
                      new_order: np.ndarray) -> np.ndarray:
    """Values of the new cells, in the order of the rows of R_22: - P_22^-1 P_21 y."""
    y_aug = np.zeros(n_tot[0] * n_tot[1])
    y_aug[ind_fit] = np.ravel(y, order="F")
    y_aux = np.ravel(prod_P(lambda_P, np.reshape(y_aug, n_tot, order="F")), order="F")[new_order]
    return -_band.backsolve2(R_22, y_aux)


def diag_V_pred_compact(R: np.ndarray, lambda_P, R_22: np.ndarray, n_tot, ind_fit: np.ndarray,
                        new_order: np.ndarray, block: int = 256) -> np.ndarray:
    """Extrapolation variance of the new cells without the innovation term: diag(M M'), M = P_22^-1 P_21 R^-1
    (``diag_V_pred_compact_cpp`` of WH). M is read by blocks of rows (one per new cell) or of columns (one per
    observed cell), whichever set is smaller; memory O(N block) beyond the band factors."""
    N = n_tot[0] * n_tot[1]
    p, m = R.shape[1], R_22.shape[1]
    out = np.zeros(m)
    if m <= p:
        for start in range(0, m, block):
            k = np.arange(start, min(start + block, m))
            X = np.zeros((m, k.size))
            X[k, np.arange(k.size)] = 1.0
            X = _band.solve_triangular_compact(R_22, X, transpose=True)
            X = _band.solve_triangular_compact(R_22, X)
            Z = np.zeros((N, k.size))
            Z[new_order] = X
            PZ = np.reshape(prod_P(lambda_P, np.reshape(Z, (*n_tot, k.size), order="F")), (N, k.size), order="F")
            W = _band.solve_triangular_compact(R, PZ[ind_fit], transpose=True)
            out[k] = np.sum(W * W, axis=0)
    else:
        for start in range(0, p, block):
            j = np.arange(start, min(start + block, p))
            W = np.zeros((p, j.size))
            W[j, np.arange(j.size)] = 1.0
            W = _band.solve_triangular_compact(R, W)
            Z = np.zeros((N, j.size))
            Z[ind_fit] = W
            PZ = np.reshape(prod_P(lambda_P, np.reshape(Z, (*n_tot, j.size), order="F")), (N, j.size), order="F")
            X = _band.solve_triangular_compact(R_22, PZ[new_order], transpose=True)
            X = _band.solve_triangular_compact(R_22, X)
            out += np.sum(X * X, axis=1)
    return out


def predict_2d(fit, newdata) -> dict:
    """Values and standard deviations on the grid of the observations and ``newdata`` (``predict.WH_2d``)."""
    grids = [get_pred_grid(fit.positions[k], newdata[k]) for k in range(2)]
    n_tot = tuple(g["grid"].size for g in grids)
    ind_mat = np.reshape(np.arange(n_tot[0] * n_tot[1]), n_tot, order="F")
    ind_fit = np.ravel(ind_mat[np.ix_(grids[0]["ind_fit"], grids[1]["ind_fit"])], order="F")
    ind_keep = np.ravel(ind_mat[np.ix_(grids[0]["keep"], grids[1]["keep"])], order="F")
    lam = np.asarray(fit.lam, dtype=float)
    lambda_P = tuple(lam[k] * _band.create_P_compact(n_tot[k], fit.q[k]) for k in range(2))
    N = n_tot[0] * n_tot[1]
    y_pred = np.zeros(N)
    std_y_pred = np.zeros(N)
    y_pred[ind_fit] = np.ravel(fit.y_hat, order="F")
    std_y_pred[ind_fit] = np.ravel(fit.std_y_hat, order="F")
    if ind_fit.size < N:
        ext = qr_penalty_new_compact(n_tot, fit.q, lam, ind_fit)
        y_pred[ext["new_order"]] = get_y_new_compact(fit.y_hat, lambda_P, ext["R"], n_tot, ind_fit, ext["new_order"])
        std_y_pred[ext["new_order"]] = np.sqrt(
            diag_V_pred_compact(fit.R, lambda_P, ext["R"], n_tot, ind_fit, ext["new_order"])
            + _band.diag_V_compact(ext["R"]))
    else:
        ext = dict(R=np.zeros((1, 0)), perm=np.zeros(0, dtype=int))
    shape = (grids[0]["keep"].size, grids[1]["keep"].size)
    return dict(y_pred=np.reshape(y_pred[ind_keep], shape, order="F"),
                std_y_pred=np.reshape(std_y_pred[ind_keep], shape, order="F"),
                positions_pred=tuple(g["grid"][g["keep"]] for g in grids), lambda_P=lambda_P, R_22=ext["R"],
                perm_22=ext["perm"], ind_fit=ind_fit, ind_keep=ind_keep, n_tot_pred=n_tot)


def vcov_pred_2d(fit) -> np.ndarray:
    """Covariance of the predicted values (``vcov.WH_2d`` with ``pred = TRUE``), dense by construction."""
    K = _band.dense_inverse_factor(fit.R)
    V_11 = K @ K.T
    if fit.R_22.shape[1] == 0:
        return V_11[np.ix_(fit.ind_keep, fit.ind_keep)]
    n_tot = fit.n_tot_pred
    N = n_tot[0] * n_tot[1]
    ind_fit = fit.ind_fit
    is_new = np.ones(N, dtype=bool)
    is_new[ind_fit] = False
    new = np.flatnonzero(is_new)
    perm = fit.perm_22
    back = np.argsort(perm, kind="stable")
    K_aug = np.zeros((N, N))
    K_aug[np.ix_(ind_fit, ind_fit)] = K
    PK = np.reshape(prod_P(fit.lambda_P, np.reshape(K_aug, (*n_tot, N), order="F")), (N, N), order="F")
    P_aux = PK[np.ix_(new, ind_fit)][perm, :]
    A = _band.solve_triangular_compact(fit.R_22, _band.solve_triangular_compact(fit.R_22, P_aux, transpose=True))
    K_22 = _band.dense_inverse_factor(fit.R_22)
    V_22 = (A @ A.T + K_22 @ K_22.T)[np.ix_(back, back)]
    V_12 = -_band.solve_triangular_compact(fit.R, A.T)[:, back]
    V = np.zeros((N, N))
    V[np.ix_(ind_fit, ind_fit)] = V_11
    V[np.ix_(ind_fit, new)] = V_12
    V[np.ix_(new, ind_fit)] = V_12.T
    V[np.ix_(new, new)] = V_22
    return V[np.ix_(fit.ind_keep, fit.ind_keep)]
