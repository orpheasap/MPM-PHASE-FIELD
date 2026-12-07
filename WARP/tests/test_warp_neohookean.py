"""Compressible neo-Hookean stress and energy (plane strain, F33 = 1), evaluated on the device."""
import numpy as np
import warp as wp

from src.warp_hencky import ElasticMaterial, hencky_cauchy_stress
from src.warp_neohookean import (neohookean_cauchy_stress, neohookean_energy_density,
                                 stress_update_neohookean)

# The two-ring material: K = 121.7 MPa, G = 26.1 MPa
K, G, RHO = 121.7e6, 26.1e6, 1010.0
MAT = ElasticMaterial(RHO, 9 * K * G / (3 * K + G), (3 * K - 2 * G) / (2 * (3 * K + G)))
LAM, MU = np.float32(MAT.lam), np.float32(MAT.mu)


@wp.kernel
def _eval(F: wp.array(dtype=wp.mat33), lam: wp.float32, mu: wp.float32,
          sig: wp.array(dtype=wp.mat33), sig_h: wp.array(dtype=wp.mat33),
          psi: wp.array(dtype=wp.float32)):
    p = wp.tid()
    sig[p] = neohookean_cauchy_stress(F[p], lam, mu)
    sig_h[p] = hencky_cauchy_stress(F[p], lam, mu)
    psi[p] = neohookean_energy_density(F[p], lam, mu)


def _evaluate(Fs):
    Fs = np.asarray(Fs, np.float32).reshape(-1, 3, 3)
    n = len(Fs)
    sig, sig_h = wp.zeros(n, dtype=wp.mat33), wp.zeros(n, dtype=wp.mat33)
    psi = wp.zeros(n, dtype=wp.float32)
    wp.launch(_eval, dim=n, inputs=[wp.array(Fs, dtype=wp.mat33), LAM, MU, sig, sig_h, psi])
    return (sig.numpy().astype(np.float64), sig_h.numpy().astype(np.float64),
            psi.numpy().astype(np.float64))


def _plane_strain(F2):
    F = np.eye(3)
    F[:2, :2] = F2
    return F


FINITE = [_plane_strain([[1.08, 0.05], [-0.03, 0.93]]),
          _plane_strain([[0.90, 0.12], [0.07, 1.04]]),
          _plane_strain([[1.02, -0.20], [0.15, 0.97]])]


def test_zero_at_identity():
    sig, _, psi = _evaluate([np.eye(3)])
    assert np.max(np.abs(sig[0])) < 1e-6 * MU
    assert abs(psi[0]) < 1e-6 * MU


def test_stress_symmetric():
    sig, _, _ = _evaluate(FINITE)
    for s in sig:
        assert np.max(np.abs(s - s.T)) < 1e-5 * np.max(np.abs(s))


def test_small_strain_matches_linear_elasticity_and_hencky():
    eps = 1.0e-3 * np.array([[1.0, 0.4], [0.4, -0.6]])
    F = _plane_strain(np.eye(2) + eps)
    sig, sig_h, _ = _evaluate([F])
    e3 = np.zeros((3, 3))
    e3[:2, :2] = eps
    sig_lin = LAM * np.trace(e3) * np.eye(3) + 2.0 * MU * e3
    scale = np.max(np.abs(sig_lin))
    assert np.max(np.abs(sig[0] - sig_lin)) < 1e-2 * scale
    assert np.max(np.abs(sig[0] - sig_h[0])) < 1e-2 * scale


def test_energy_matches_closed_form():
    _, _, psi = _evaluate(FINITE)
    for F, ps in zip(FINITE, psi):
        lnJ = np.log(np.linalg.det(F))
        ref = 0.5 * MU * (np.trace(F @ F.T) - 3.0) - MU * lnJ + 0.5 * LAM * lnJ ** 2
        assert abs(ps - ref) < 1e-4 * abs(ref)


def test_stress_is_derivative_of_energy():
    """sigma = (1/J) dpsi/dF F^T, with dpsi/dF by central differences of the device psi."""
    h = 1.0e-3
    for F in FINITE:
        batch = []
        for i in range(3):
            for j in range(3):
                for sgn in (+1.0, -1.0):
                    Fp = F.copy()
                    Fp[i, j] += sgn * h
                    batch.append(Fp)
        sig, _, psi = _evaluate([F] + batch)
        P = np.zeros((3, 3))
        k = 1
        for i in range(3):
            for j in range(3):
                P[i, j] = (psi[k] - psi[k + 1]) / (2.0 * h)
                k += 2
        sig_fd = P @ F.T / np.linalg.det(F)
        assert np.max(np.abs(sig[0] - sig_fd)) < 1e-2 * np.max(np.abs(sig_fd))


def test_stress_update_kernel():
    n = len(FINITE)
    F = wp.array(np.asarray(FINITE, np.float32), dtype=wp.mat33)
    sigma, J, psi = wp.zeros(n, dtype=wp.mat33), wp.zeros(n, dtype=wp.float32), wp.zeros(
        n, dtype=wp.float32)
    wp.launch(stress_update_neohookean, dim=n, inputs=[F, LAM, MU, sigma, J, psi])
    sig_ref, _, psi_ref = _evaluate(FINITE)
    np.testing.assert_allclose(J.numpy(), [np.linalg.det(f) for f in FINITE], rtol=1e-5)
    np.testing.assert_allclose(sigma.numpy(), sig_ref, rtol=1e-5, atol=1e-3 * MU)
    np.testing.assert_allclose(psi.numpy(), psi_ref, rtol=1e-5)
