"""Optimizers reproducing those of R, so that the selection of the smoothing parameters follows the same path.

``brent_fmin`` is a line-by-line port of ``Brent_fmin`` (R, ``src/library/stats/src/optimize.c``), the
algorithm behind ``stats::optimize``: Brent (1973), as published by Forsythe, Malcolm and Moler (1977).
``nmmin`` ports the Nelder-Mead minimizer of ``stats::optim`` (``src/appl/optim.c``), ``zeroin2`` and
``uniroot_downx`` the root finder of ``stats::uniroot`` (``src/library/stats/src/zeroin.c`` and the R code of
``uniroot``), from R 4.6.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

DBL_EPSILON = 2.220446049250313e-16


def brent_fmin(f: Callable[[float], float], ax: float, bx: float, tol: float = DBL_EPSILON ** 0.25) -> float:
    """Minimize ``f`` on ``[ax, bx]``; same evaluation sequence as ``stats::optimize(f, c(ax, bx), tol = tol)``."""
    c = (3.0 - math.sqrt(5.0)) * 0.5  # squared inverse of the golden ratio
    eps = math.sqrt(DBL_EPSILON)

    a, b = ax, bx
    v = a + c * (b - a)
    w = x = v
    d = e = 0.0
    fx = f(x)
    fv = fw = fx
    tol3 = tol / 3.0

    while True:
        xm = (a + b) * 0.5
        tol1 = eps * abs(x) + tol3
        t2 = tol1 * 2.0

        # stopping criterion
        if abs(x - xm) <= t2 - (b - a) * 0.5:
            break
        p = q = r = 0.0
        if abs(e) > tol1:  # fit parabola
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.0
            if q > 0.0:
                p = -p
            else:
                q = -q
            r = e
            e = d

        if abs(p) >= abs(q * 0.5 * r) or p <= q * (a - x) or p >= q * (b - x):
            # golden-section step
            e = (b - x) if x < xm else (a - x)
            d = c * e
        else:
            # parabolic-interpolation step
            d = p / q
            u = x + d
            # f must not be evaluated too close to ax or bx
            if u - a < t2 or b - u < t2:
                d = tol1
                if x >= xm:
                    d = -d

        # f must not be evaluated too close to x
        if abs(d) >= tol1:
            u = x + d
        elif d > 0.0:
            u = x + tol1
        else:
            u = x - tol1

        fu = f(u)

        # update a, b, v, w and x
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x


def optimize(f: Callable[[float], float], lower: float, upper: float,
             tol: float = DBL_EPSILON ** 0.25) -> tuple[float, float]:
    """``stats::optimize``: Brent's minimum, then one more evaluation of ``f`` there for the objective.

    The extra evaluation matters to callers whose ``f`` has side effects (warm starts, counters).
    """
    x = brent_fmin(f, lower, upper, tol)
    return x, f(x)


# Nelder-Mead----

NM_BIG = 1.0e35  # value given by nmmin to an evaluation that is not finite


def nmmin(f: Callable[[np.ndarray], float], bvec, abstol: float = -math.inf, intol: float = DBL_EPSILON ** 0.5,
          alpha: float = 1.0, bet: float = 0.5, gamm: float = 2.0, maxit: int = 500) -> tuple[np.ndarray, float, int, int]:
    """Nelder and Mead (1965) minimizer, line-by-line port of ``nmmin`` (R, ``src/appl/optim.c``).

    Same evaluation sequence as ``stats::optim(par, f, method = "Nelder-Mead", control = list(reltol = intol))``
    with its default scales. Returns the best vertex, its value, the convergence code of ``optim`` (0, 1 when
    the evaluations exceed ``maxit``, 10 when a shrink does not reduce the simplex) and the number of
    evaluations.
    """
    bvec = [float(v) for v in np.ravel(bvec)]
    n = len(bvec)

    def fminfn(b):
        if not all(math.isfinite(v) for v in b):
            raise ValueError("non-finite value supplied by optim")
        return float(f(np.array(b)))

    if maxit <= 0:
        return np.array(bvec), fminfn(bvec), 0, 0
    # P has n + 1 rows (coordinates, then the value) and n + 2 columns (n + 1 vertices, then the centroid)
    P = [[0.0] * (n + 2) for _ in range(n + 1)]
    fail = 0
    f_val = fminfn(bvec)
    if not math.isfinite(f_val):
        raise ValueError("function cannot be evaluated at initial parameters")
    funcount = 1
    convtol = intol * (abs(f_val) + intol)
    n1 = n + 1
    C = n + 2
    P[n1 - 1][0] = f_val
    for i in range(n):
        P[i][0] = bvec[i]

    L = 1
    size = 0.0
    step = 0.0
    for i in range(n):
        if 0.1 * abs(bvec[i]) > step:
            step = 0.1 * abs(bvec[i])
    if step == 0.0:
        step = 0.1
    for j in range(2, n1 + 1):
        for i in range(n):
            P[i][j - 1] = bvec[i]
        trystep = step
        while P[j - 2][j - 1] == bvec[j - 2]:
            P[j - 2][j - 1] = bvec[j - 2] + trystep
            trystep *= 10
        size += trystep
    oldsize = size
    calcvert = True
    while True:
        if calcvert:
            for j in range(n1):
                if j + 1 != L:
                    for i in range(n):
                        bvec[i] = P[i][j]
                    f_val = fminfn(bvec)
                    if not math.isfinite(f_val):
                        f_val = NM_BIG
                    funcount += 1
                    P[n1 - 1][j] = f_val
            calcvert = False

        VL = P[n1 - 1][L - 1]
        VH = VL
        H = L
        for j in range(1, n1 + 1):
            if j != L:
                f_val = P[n1 - 1][j - 1]
                if f_val < VL:
                    L = j
                    VL = f_val
                if f_val > VH:
                    H = j
                    VH = f_val

        if VH <= VL + convtol or VL <= abstol:
            break

        for i in range(n):
            temp = -P[i][H - 1]
            for j in range(n1):
                temp += P[i][j]
            P[i][C - 1] = temp / n
        for i in range(n):
            bvec[i] = (1.0 + alpha) * P[i][C - 1] - alpha * P[i][H - 1]
        f_val = fminfn(bvec)
        if not math.isfinite(f_val):
            f_val = NM_BIG
        funcount += 1
        VR = f_val
        if VR < VL:
            P[n1 - 1][C - 1] = f_val
            for i in range(n):
                f_val = gamm * bvec[i] + (1 - gamm) * P[i][C - 1]
                P[i][C - 1] = bvec[i]
                bvec[i] = f_val
            f_val = fminfn(bvec)
            if not math.isfinite(f_val):
                f_val = NM_BIG
            funcount += 1
            if f_val < VR:
                for i in range(n):
                    P[i][H - 1] = bvec[i]
                P[n1 - 1][H - 1] = f_val
            else:
                for i in range(n):
                    P[i][H - 1] = P[i][C - 1]
                P[n1 - 1][H - 1] = VR
        else:
            if VR < VH:
                for i in range(n):
                    P[i][H - 1] = bvec[i]
                P[n1 - 1][H - 1] = VR
            for i in range(n):
                bvec[i] = (1 - bet) * P[i][H - 1] + bet * P[i][C - 1]
            f_val = fminfn(bvec)
            if not math.isfinite(f_val):
                f_val = NM_BIG
            funcount += 1
            if f_val < P[n1 - 1][H - 1]:
                for i in range(n):
                    P[i][H - 1] = bvec[i]
                P[n1 - 1][H - 1] = f_val
            elif VR >= VH:
                # shrink towards the best vertex
                calcvert = True
                size = 0.0
                for j in range(n1):
                    if j + 1 != L:
                        for i in range(n):
                            P[i][j] = bet * (P[i][j] - P[i][L - 1]) + P[i][L - 1]
                            size += abs(P[i][j] - P[i][L - 1])
                if size < oldsize:
                    oldsize = size
                else:
                    fail = 10
                    break
        if funcount > maxit:
            break

    fmin = P[n1 - 1][L - 1]
    x = np.array([P[i][L - 1] for i in range(n)])
    if funcount > maxit:
        fail = 1
    return x, fmin, fail, funcount


# Root finding----

DBL_MAX = 1.7976931348623157e308


class UnirootError(ValueError):
    """``stats::uniroot`` stops with an error."""


def zeroin2(f: Callable[[float], float], ax: float, bx: float, fa: float, fb: float, tol: float,
            maxit: int) -> tuple[float, int, float]:
    """Brent's root finder, line-by-line port of ``R_zeroin2`` (R 4.6, ``src/library/stats/src/zeroin.c``).

    Returns the root, the number of iterations used (-1 when it did not converge) and the estimated precision.
    """
    a, b = ax, bx
    c, fc = a, fa
    max_left = maxit + 1
    if fa == 0.0:
        return a, 0, 0.0
    if fb == 0.0:
        return b, 0, 0.0
    while max_left > 0:
        max_left -= 1
        prev_step = b - a
        if abs(fc) < abs(fb):
            # swap data for b to be the best approximation
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol_act = 2 * DBL_EPSILON * abs(b) + tol / 2
        new_step = (c - b) / 2
        if abs(new_step) <= tol_act or fb == 0.0:
            return b, maxit - max_left, abs(c - b)
        # decide if the interpolation can be tried
        if abs(prev_step) >= tol_act and abs(fa) > abs(fb):
            cb = c - b
            if a == c:
                # linear interpolation
                t1 = fb / fa
                p = cb * t1
                q = 1.0 - t1
            else:
                # inverse quadratic interpolation
                q = fa / fc
                t1 = fb / fc
                t2 = fb / fa
                p = t2 * (cb * q * (q - t1) - (b - a) * (t1 - 1.0))
                q = (q - 1.0) * (t1 - 1.0) * (t2 - 1.0)
            if p > 0.0:
                q = -q
            else:
                p = -p
            if p < (0.75 * cb * q - abs(tol_act * q) / 2) and p < abs(prev_step * q / 2):
                new_step = p / q
        if abs(new_step) < tol_act:
            new_step = tol_act if new_step > 0.0 else -tol_act
        a, fa = b, fb
        b += new_step
        fb = f(b)
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c, fc = a, fa
    return b, -1, abs(c - b)


def uniroot_downx(f: Callable[[float], float], lower: float, upper: float, tol: float = DBL_EPSILON ** 0.25,
                  maxiter: int = 1000) -> float:
    """``stats::uniroot(f, c(lower, upper), extendInt = "downX")$root`` (R 4.6), for a decreasing ``f``.

    The interval is extended downwards while ``f(lower) < 0`` and upwards while ``f(upper) > 0``, by steps that
    double. Raises :class:`UnirootError` where ``uniroot`` stops with an error.
    """

    def fcn2(x):
        # value conversion of the C wrapper of zeroin
        v = float(f(x))
        if math.isnan(v):
            return DBL_MAX
        if v == -math.inf:
            return -DBL_MAX
        if v == math.inf:
            return DBL_MAX
        return v

    def truncate(x):
        return max(min(x, DBL_MAX), -DBL_MAX)

    if not lower < upper:
        raise UnirootError("lower < upper  is not fulfilled")
    f_lower = float(f(lower))
    f_upper = float(f(upper))
    if math.isnan(f_lower):
        raise UnirootError("f.lower = f(lower) is NA")
    if math.isnan(f_upper):
        raise UnirootError("f.upper = f(upper) is NA")
    sig = -1.0
    f_low_t = truncate(f_lower)
    f_upp_t = truncate(f_upper)
    do_x = sig * f_low_t > 0 or sig * f_upp_t < 0
    it = 0
    if do_x:

        def delta_of(u):
            return 0.01 * max(1e-4, abs(u))

        delta = delta_of(lower)
        while sig * f_lower > 0:  # isTRUE(): a missing value ends the loop
            it += 1
            if it > maxiter:
                raise UnirootError(f"no sign change found in {it - 1} iterations")
            lower = lower - delta
            f_lower = float(f(lower))
            delta = 2 * delta
        delta = delta_of(upper)
        while sig * f_upper < 0:
            it += 1
            if it > maxiter:
                raise UnirootError(f"no sign change found in {it - 1} iterations")
            upper = upper + delta
            f_upper = float(f(upper))
            delta = 2 * delta

    def sign(x):
        return math.nan if math.isnan(x) else (x > 0) - (x < 0)

    if not sign(f_lower) * sign(f_upper) <= 0:
        raise UnirootError("did not succeed extending the interval endpoints for f(lower) * f(upper) <= 0"
                           if do_x else "f() values at end points not of opposite sign")
    if do_x and it:
        f_low_t = truncate(f_lower)
        f_upp_t = truncate(f_upper)
    root, _, _ = zeroin2(fcn2, lower, upper, f_low_t, f_upp_t, tol, maxiter)
    return root
