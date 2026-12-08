"""Band kernels against the dense algebra they replace, and against the C++ kernels of WH 3.0.0."""

import numpy as np
import pytest
from conftest import as_array, rel_gap

from wh_smoothing import _band


@pytest.mark.parametrize("q", [1, 2, 3])
def test_penalty_matches_dense_differences(q):
    p = 15
    D = np.diff(np.eye(p), n=q, axis=0)
    assert np.allclose(_band.compact_to_dense(_band.create_P_compact(p, q)), D.T @ D, rtol=0, atol=1e-12)


@pytest.mark.parametrize("q", [1, 2, 3])
def test_log_pdet_matches_eigenvalues(q):
    p = 20
    s = np.linalg.eigvalsh(_band.compact_to_dense(_band.create_P_compact(p, q)))
    assert _band.log_pdet_P(p, q) == pytest.approx(np.sum(np.log(s[q:])), rel=1e-10)


@pytest.mark.parametrize("q", [1, 2, 3, 7])
def test_cholesky_solve_and_selected_inverse_match_dense(q):
    rng = np.random.default_rng(q)
    p = 40
    A = 10 * _band.create_P_compact(p, q)
    A[-1, :] += rng.uniform(0.5, 2, p)
    dense = _band.compact_to_dense(A)
    R, info = _band.cholesky_compact(A)
    assert info == 0
    assert np.allclose(_band.compact_to_dense(R, symmetric=False), np.linalg.cholesky(dense).T, atol=1e-10)
    b = rng.normal(size=p)
    assert rel_gap(_band.backsolve2(R, b), np.linalg.solve(dense, b)) < 1e-10
    inv = np.linalg.inv(dense)
    assert rel_gap(_band.band_inverse_compact(R), _band.banded_to_compact(inv, q)) < 1e-10
    K = _band.dense_inverse_factor(R)
    assert rel_gap(K @ K.T, inv) < 1e-10


@pytest.mark.parametrize("key", ["q1", "q2", "q3"])
def test_kernels_match_wh(ref_1d, key):
    k = ref_1d["kernels"][key]
    p, q = k["p"], k["q"]
    assert rel_gap(_band.create_P_compact(p, q), as_array(k["P"])) < 1e-14
    R, info = _band.cholesky_compact(as_array(k["A"]))
    assert info == 0
    assert rel_gap(R, as_array(k["R"])) < 1e-12
    assert rel_gap(_band.band_inverse_compact(as_array(k["R"])), as_array(k["band_inverse"])) < 1e-12
    assert rel_gap(_band.diag_V_compact(as_array(k["R"])), as_array(k["diag_V"])) < 1e-12
    assert _band.log_pdet_P(p, q) == pytest.approx(k["log_pdet_P"], rel=1e-12)


# Two dimensions----

@pytest.mark.parametrize("q", [(1, 1), (2, 3), (3, 2)])
def test_combined_penalty_matches_kronecker_sum(q):
    p1, p2 = 6, 5
    P1 = _band.compact_to_dense(_band.create_P_compact(p1, q[0]))
    P2 = _band.compact_to_dense(_band.create_P_compact(p2, q[1]))
    dense = np.kron(np.eye(p2), 2 * P1) + np.kron(3 * P2, np.eye(p1))
    C = _band.combine_P_compact(2 * _band.create_P_compact(p1, q[0]), 3 * _band.create_P_compact(p2, q[1]))
    assert C.shape == (p1 * q[1] + 1, p1 * p2)
    assert np.array_equal(_band.compact_to_dense(C), dense)


def test_2d_kernels_match_wh(ref_2d):
    from wh_smoothing import _fit
    for name, k in ref_2d["kernels"].items():
        if name.startswith("combine"):
            q1, q2 = k["q"]
            C = _band.combine_P_compact(2 * _band.create_P_compact(k["p"][0], q1),
                                        3 * _band.create_P_compact(k["p"][1], q2))
            assert np.array_equal(C, as_array(k["combined"])), name
        else:
            # dsbev: measured identical to the eigenvalues of WH on 2026-12-07; 1e-12 leaves room for
            # another LAPACK build on the smallest nonzero eigenvalues
            _, s = _fit.eigen_dec(k["n"], k["q"])
            r = as_array(k["s"])
            assert np.array_equal(s == 0, r == 0), name
            assert np.max(np.abs(s - r)) <= 1e-12 * np.max(r), name


def test_starting_lambda_matches_uniroot_of_wh(ref_2d):
    # weights as they are, rescaled by 1e-9 and 1e15 (uniroot extends its interval downwards, then upwards),
    # and with 85 % of empty cells (ratio out of reach); measured identical on 2026-12-07
    from wh_smoothing import _fit
    for name, st in ref_2d["starts"].items():
        penalty = _fit.Penalty(tuple(st["n"]), tuple(st["q"]))
        wt = as_array(st["wt"])
        lam = [_fit.find_starting_lambda(wt, dp, 0.2) for dp in penalty.diag_P()]
        assert np.allclose(np.log(lam), np.log(st["lambda"]), rtol=0, atol=1e-12), name
