"""Axisymmetric uGIMP (Nairn & Guilkey 2015): the closed forms evaluated on the device against
the defining integrals done by quadrature on the host, partition of unity, the planar limit far
from the axis, the truncated values at the axis, and the radial-expansion patch test."""
import numpy as np
import pytest
import warp as wp

from src.warp_gimp import gimp_weights_gradients_2d
from src.warp_gimp_axisym import axisym_stencil_origin, axisym_ugimp_stencil, vec15

DX = 5.0e-6            # square background cell, as in sphere_indentation_axisym.py
HP = 0.25 * DX         # 2 x 2 particles per cell: l_p = 1/2


@wp.kernel
def _stencil(x: wp.array(dtype=wp.vec2), hp: wp.array(dtype=wp.vec2), dx: wp.float32,
             out: wp.array(dtype=vec15), origin: wp.array(dtype=wp.vec2i)):
    p = wp.tid()
    inv_dx = 1.0 / dx
    out[p] = axisym_ugimp_stencil(x[p], dx, inv_dx, hp[p])
    origin[p] = axisym_stencil_origin(x[p], inv_dx, hp[p])


@wp.kernel
def _cpgimp_z(x: wp.array(dtype=wp.vec2), hp: wp.array(dtype=wp.vec2), dx: wp.float32,
              w: wp.array(dtype=wp.vec3), gw: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    s = gimp_weights_gradients_2d(x[p], dx, 1.0 / dx, hp[p][0], hp[p][1])
    w[p] = wp.vec3(s[1], s[3], s[5])
    gw[p] = wp.vec3(s[7], s[9], s[11])


def _eval(x, hp):
    n = len(x)
    xa = wp.array(np.asarray(x, np.float32), dtype=wp.vec2)
    ha = wp.array(np.asarray(hp, np.float32), dtype=wp.vec2)
    out = wp.zeros(n, dtype=vec15)
    origin = wp.zeros(n, dtype=wp.vec2i)
    wp.launch(_stencil, dim=n, inputs=[xa, ha, DX, out, origin])
    return out.numpy().astype(np.float64), origin.numpy()


def _hat(r, ri):
    return np.clip(1.0 - np.abs(r - ri) / DX, 0.0, None)


def _dhat(r, ri):
    inside = np.abs(r - ri) < DX
    return np.where(inside, -np.sign(r - ri) / DX, 0.0)


def _integrate(f, a, b, kinks):
    """Gauss-Legendre over [a, b], split at the hat's kinks (exact for the polynomials here)."""
    pts = np.sort(np.unique(np.concatenate([[a, b], [k for k in kinks if a < k < b]])))
    g, wg = np.polynomial.legendre.leggauss(6)
    total = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        r = 0.5 * (hi - lo) * g + 0.5 * (hi + lo)
        total += 0.5 * (hi - lo) * np.sum(wg * f(r))
    return total


def _reference_r(rp, hp, ri):
    """Defining integrals (Nairn & Guilkey Eqs. 17, 23 and T_ip = int N dr / int r dr) over the
    particle domain truncated at r = 0."""
    a, b = max(0.0, rp - hp), rp + hp
    kinks = [ri - DX, ri, ri + DX]
    int_r = 0.5 * (b * b - a * a)
    S = _integrate(lambda r: r * _hat(r, ri), a, b, kinks) / int_r
    dS = 0.5 * DX * _integrate(lambda r: r * _dhat(r, ri), a, b, kinks) / int_r
    T = _integrate(lambda r: _hat(r, ri), a, b, kinks) / int_r
    return S, dS, T


def _reference_z(zp, hp, zi):
    a, b = zp - hp, zp + hp
    kinks = [zi - DX, zi, zi + DX]
    S = _integrate(lambda z: _hat(z, zi), a, b, kinks) / (b - a)
    dS = 0.5 * DX * _integrate(lambda z: _dhat(z, zi), a, b, kinks) / (b - a)
    return S, dS


RNG = np.random.default_rng(7)
# r / dx: near the axis (truncated and not), the first cells, and far out; z anywhere
R_OVER_DX = np.concatenate([[0.01, 0.1, 0.2, 0.249, 0.25, 0.26, 0.5, 0.75, 0.99, 1.0, 1.1,
                             1.25, 1.5, 2.0, 2.3], RNG.uniform(0.0, 4.0, 40),
                            RNG.uniform(4.0, 90.0, 20)])


@pytest.fixture(scope="module")
def stencil_data():
    n = len(R_OVER_DX)
    x = np.column_stack([R_OVER_DX * DX, RNG.uniform(3.0, 40.0, n) * DX])
    hp = np.tile([HP, HP], (n, 1))
    out, origin = _eval(x, hp)
    return x, hp, out, origin


def test_closed_forms_match_defining_integrals(stencil_data):
    x, hp, out, origin = stencil_data
    for p in range(len(x)):
        for k in range(3):
            ri = (origin[p, 0] + k) * DX
            S, dS, T = _reference_r(x[p, 0], hp[p, 0], ri)
            assert out[p, k] == pytest.approx(S, abs=2e-5), (x[p, 0] / DX, k)
            assert out[p, 3 + k] == pytest.approx(dS, abs=2e-5), (x[p, 0] / DX, k)
            assert out[p, 6 + k] * DX == pytest.approx(T * DX, rel=2e-5, abs=2e-5), \
                (x[p, 0] / DX, k)
            zi = (origin[p, 1] + k) * DX
            Sz, dSz = _reference_z(x[p, 1], hp[p, 1], zi)
            assert out[p, 9 + k] == pytest.approx(Sz, abs=2e-5)
            assert out[p, 12 + k] == pytest.approx(dSz, abs=2e-5)


def test_stencil_covers_the_whole_support(stencil_data):
    """No node outside the 3 x 3 block has a nonzero weight."""
    x, hp, out, origin = stencil_data
    for p in range(len(x)):
        for ri_idx in (origin[p, 0] - 1, origin[p, 0] + 3):
            if ri_idx >= 0:
                assert _reference_r(x[p, 0], hp[p, 0], ri_idx * DX)[0] == pytest.approx(0.0, abs=1e-12)


def test_partition_of_unity_and_zero_gradient_sum(stencil_data):
    _, _, out, _ = stencil_data
    Sr, dSr, Sz, dSz = out[:, 0:3], out[:, 3:6], out[:, 9:12], out[:, 12:15]
    np.testing.assert_allclose(Sr.sum(1), 1.0, atol=1e-5)
    np.testing.assert_allclose(Sz.sum(1), 1.0, atol=1e-5)
    np.testing.assert_allclose(dSr.sum(1), 0.0, atol=1e-5)
    np.testing.assert_allclose(dSz.sum(1), 0.0, atol=1e-5)
    S = Sr[:, :, None] * Sz[:, None, :]
    np.testing.assert_allclose(S.sum((1, 2)), 1.0, atol=1e-5)


def test_truncated_values_at_the_axis():
    """Eqs. (20), (21), (25), (26), (28), (29) for a particle whose domain crosses r = 0."""
    l = 2 * HP / DX
    rp = np.array([0.05, 0.1, 0.2]) * DX
    x = np.column_stack([rp, np.full(3, 10.5 * DX)])
    out, origin = _eval(x, np.tile([HP, HP], (3, 1)))
    assert np.all(origin[:, 0] == 0)
    xi0 = 2 * rp / DX
    np.testing.assert_allclose(out[:, 0], (3 - l - xi0) / 3, atol=1e-6)        # Eq. 20
    np.testing.assert_allclose(out[:, 1], (2 + l + (xi0 - 2)) / 3, atol=1e-6)  # Eq. 21
    np.testing.assert_allclose(out[:, 2], 0.0, atol=1e-7)
    np.testing.assert_allclose(out[:, 3], -0.5, atol=1e-6)                     # Eq. 25
    np.testing.assert_allclose(out[:, 4], 0.5, atol=1e-6)                      # Eq. 26
    np.testing.assert_allclose(out[:, 6] * DX, 4 / (l + xi0) - 1, rtol=1e-5)   # Eq. 28
    np.testing.assert_allclose(out[:, 7] * DX, 1.0, rtol=1e-5)                 # Eq. 29


def test_planar_limit_far_from_the_axis():
    """For n_i >> 1 the r functions approach planar uGIMP, which is the existing cpGIMP z-part
    with the domain held fixed."""
    n = 32
    f = RNG.uniform(0.0, 1.0, n)                  # position within the cell
    x = np.column_stack([(500.0 + f) * DX, (10.0 + f) * DX])
    hp = np.tile([HP, HP], (n, 1))
    out, _ = _eval(x, hp)
    # far-out r-part -> z-part at the same in-cell offset (difference O(1 / n_i))
    np.testing.assert_allclose(out[:, 0:3], out[:, 9:12], atol=2e-4)
    np.testing.assert_allclose(out[:, 3:6], out[:, 12:15], atol=2e-4)
    # z-part = the existing cpGIMP z weights and gradients with the domain held fixed
    w = wp.zeros(n, dtype=wp.vec3)
    gw = wp.zeros(n, dtype=wp.vec3)
    wp.launch(_cpgimp_z, dim=n, inputs=[wp.array(x.astype(np.float32), dtype=wp.vec2),
                                        wp.array(hp.astype(np.float32), dtype=wp.vec2),
                                        DX, w, gw])
    np.testing.assert_allclose(out[:, 9:12], w.numpy(), atol=2e-5)
    np.testing.assert_allclose(out[:, 12:15] * 2.0 / DX, gw.numpy(), rtol=1e-4, atol=1.0)


def test_radial_expansion_patch():
    """Nodal velocity v_r = c r_i: the r-gradient and the hoop rate both give c, at every
    distance from the axis (truncated domains included)."""
    out, origin = _eval(np.column_stack([R_OVER_DX * DX, np.full(len(R_OVER_DX), 8.3 * DX)]),
                        np.tile([HP, HP], (len(R_OVER_DX), 1)))
    ri = (origin[:, 0:1] + np.arange(3)[None, :]) * DX
    Sz_sum = out[:, 9:12].sum(1)
    eps_rr = (ri * (2.0 / DX) * out[:, 3:6]).sum(1) * Sz_sum
    eps_tt = (ri * out[:, 6:9]).sum(1) * Sz_sum
    np.testing.assert_allclose(eps_rr, 1.0, atol=2e-5)
    np.testing.assert_allclose(eps_tt, 1.0, atol=2e-5)
