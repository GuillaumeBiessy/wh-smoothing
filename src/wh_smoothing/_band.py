"""Banded linear algebra in compact (LAPACK) storage.

A symmetric band matrix ``A`` of half bandwidth ``q`` and size ``p`` is stored as a ``(q + 1, p)`` array ``C``
holding its upper band: ``A[i, j] = C[q + i - j, j]`` for ``i <= j <= i + q``. Its last row is the diagonal.
The upper Cholesky factor ``R`` (``A = R'R``) uses the same storage. Memory stays O(p q) throughout: no dense
``p x p`` matrix is ever formed, except by :func:`dense_inverse_factor`, which serves ``vcov()`` only.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import lapack


def create_P_compact(p: int, q: int) -> np.ndarray:
    """Penalty matrix ``D'D`` of the differences of order ``q`` on ``p`` points, in compact storage."""
    b = np.empty(q + 1)
    b[0] = 1.0
    for k in range(1, q + 1):
        b[k] = -b[k - 1] * (q + 1 - k) / k
    C = np.zeros((q + 1, p))
    for i in range(p - q):
        k_max = min(q, p - 1 - i)
        for k in range(k_max + 1):
            for l in range(k, k_max + 1):
                C[q + k - l, i + l] += b[k] * b[l]
    return C


def log_pdet_P(n: int, q: int) -> float:
    """Log of the product of the nonzero eigenvalues of ``D'D`` (differences of order ``q`` on ``n`` points).

    Closed form ``sum_{k=0}^{q-1} log(C(n+k, 2k+1) / C(2k, k))``, evaluated on exact integers.
    """
    return sum(math.log(math.comb(n + k, 2 * k + 1)) - math.log(math.comb(2 * k, k)) for k in range(q))


def cholesky_compact(C: np.ndarray) -> tuple[np.ndarray, int]:
    """Upper band Cholesky factor of ``C`` (LAPACK ``dpbtrf``). Returns the factor and LAPACK's ``info``."""
    R, info = lapack.dpbtrf(np.asfortranarray(C, dtype=float), lower=0)
    return R, info


def solve_triangular_compact(R: np.ndarray, b: np.ndarray, transpose: bool = False) -> np.ndarray:
    """Solve ``R x = b`` (or ``R' x = b``), ``R`` upper triangular in compact storage (LAPACK ``dtbtrs``)."""
    b = np.asarray(b, dtype=float)
    vector = b.ndim == 1
    B = np.asfortranarray(b.reshape(-1, 1) if vector else b)
    x, info = lapack.dtbtrs(R, B, uplo="U", trans="T" if transpose else "N", diag="N")
    if info != 0:
        raise np.linalg.LinAlgError(f"LAPACK dtbtrs failed with info = {info}")
    return x[:, 0] if vector else x


def backsolve2(R: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve ``R'R x = y``."""
    return solve_triangular_compact(R, solve_triangular_compact(R, np.ravel(y, order="F"), transpose=True))


def band_inverse_compact(R: np.ndarray) -> np.ndarray:
    """Band of ``A^-1`` from the upper Cholesky factor ``R`` of ``A`` (selected inverse).

    Takahashi et al. (1973); Hutchinson and de Hoog (1985). With ``Sigma = R^-1 R^-T``, computed from the
    last row upwards:

        Sigma(i, j) = - sum_{k=i+1}^{i+q} R(i, k) Sigma(k, j) / R(i, i)          for i < j <= i + q
        Sigma(i, i) = (1 / R(i, i) - sum_{k=i+1}^{i+q} R(i, k) Sigma(k, i)) / R(i, i)

    Every ``Sigma(k, j)`` needed lies in the band: O(p q^2) time, O(p q) memory. The ``q x q`` block
    ``Sigma(i+1..i+q, i+1..i+q)`` is kept dense in a sliding window, so each row costs one matrix-vector
    product. The result uses the compact storage of ``R``.
    """
    q = R.shape[0] - 1
    p = R.shape[1]
    S = np.zeros_like(R, dtype=float)
    # window[a, b] = Sigma(i + 1 + a, i + 1 + b) for the current row i, valid on its leading m x m block
    window = np.zeros((q, q))
    offsets = np.arange(1, q + 1)
    for i in range(p - 1, -1, -1):
        rii = R[q, i]
        m = min(q, p - 1 - i)
        if m > 0:
            r = R[q - offsets[:m], i + offsets[:m]]  # R(i, i + 1 .. i + m)
            s_row = -(r @ window[:m, :m]) / rii      # Sigma(i, i + 1 .. i + m)
            s_ii = (1.0 / rii - r @ s_row) / rii
            S[q - offsets[:m], i + offsets[:m]] = s_row
        else:
            s_row = np.empty(0)
            s_ii = 1.0 / (rii * rii)
        S[q, i] = s_ii
        if q > 0:
            # shift the window one row up: Sigma(i .. i + q - 1, i .. i + q - 1)
            keep = min(m, q - 1)
            window[1:keep + 1, 1:keep + 1] = window[:keep, :keep].copy()
            window[0, 0] = s_ii
            window[0, 1:keep + 1] = s_row[:keep]
            window[1:keep + 1, 0] = s_row[:keep]
    return S


def diag_V_compact(R: np.ndarray) -> np.ndarray:
    """Diagonal of ``A^-1`` from the upper Cholesky factor ``R`` of ``A``."""
    return band_inverse_compact(R)[-1, :].copy()


def dense_inverse_factor(R: np.ndarray) -> np.ndarray:
    """Dense ``R^-1`` (``p x p``): only for ``vcov()``, which is dense by construction."""
    return solve_triangular_compact(R, np.eye(R.shape[1]))


def banded_to_compact(A: np.ndarray, q: int) -> np.ndarray:
    """Upper band of a dense matrix, in compact storage (tests and small problems only)."""
    p = A.shape[0]
    C = np.zeros((q + 1, p))
    for j in range(p):
        for i in range(max(0, j - q), j + 1):
            C[q + i - j, j] = A[i, j]
    return C


def compact_to_dense(C: np.ndarray, symmetric: bool = True) -> np.ndarray:
    """Dense matrix from its compact upper band (tests and small problems only)."""
    q = C.shape[0] - 1
    p = C.shape[1]
    A = np.zeros((p, p))
    for j in range(p):
        for i in range(max(0, j - q), j + 1):
            A[i, j] = C[q + i - j, j]
            if symmetric:
                A[j, i] = A[i, j]
    return A


def combine_P_compact(C1: np.ndarray, C2: np.ndarray) -> np.ndarray:
    """Penalty ``I ⊗ C1 + C2 ⊗ I`` of a two-dimensional grid, in compact storage.

    ``C1`` (``p1`` points, order ``q1``) penalizes the first dimension, ``C2`` (``p2`` points, order ``q2``) the
    second one. Cells are numbered with the first dimension varying fastest (column-major order), so the half
    bandwidth is ``p1 * q2``.
    """
    q1, p1 = C1.shape[0] - 1, C1.shape[1]
    q2, p2 = C2.shape[0] - 1, C2.shape[1]
    q_total = p1 * q2
    C = np.zeros((q_total + 1, p1 * p2))
    C[q_total, :] = np.tile(C1[q1, :], p2) + np.repeat(C2[q2, :], p1)
    for k in range(1, q1 + 1):
        row = np.concatenate([np.zeros(k), C1[q1 - k, k:]])
        C[q_total - k, :] = np.tile(row, p2)
    for k in range(1, q2 + 1):
        C[q_total - k * p1, :] = np.repeat(C2[q2 - k, :], p1)
    return C


def eigenvalues_compact(C: np.ndarray) -> np.ndarray:
    """Eigenvalues, in ascending order, of a symmetric band matrix in compact storage (LAPACK ``dsbev``)."""
    w, _, info = lapack.dsbev(np.array(C, dtype=float, order="F"), compute_v=0, lower=0, overwrite_ab=0)
    if info != 0:
        raise np.linalg.LinAlgError(f"LAPACK dsbev failed with info = {info}")
    return w
