"""Johnson-Cook / Mie-Grueneisen stress update of the axisymmetric elastoplastic Taylor bar,
checked kernel by kernel on a handful of particles: the EOS pressure, the radial return onto the
flow stress, and the rotation of the rotation-free stress back to Cauchy stress."""
import numpy as np
import pytest
import warp as wp

from src.warp_usl_ep_axisym import JohnsonCookMaterial, stress_update_jc_axisym

MAT = JohnsonCookMaterial(rho=8940.0, E=115e9, nu=0.31, A=65e6, B=356e6, n=0.37, C=0.013,
                          eps_dot_0=1.0, c0=3933.0, S_alpha=1.5, Gamma0=0.0)
DT = 1.0e-8


def _mat33(a):
    return wp.mat33(*np.asarray(a, np.float32).ravel())


def _launch(F_h, L_h, s_dev_h, eps_p_h, rigid_body=False):
    """One launch of stress_update_jc_axisym on n particles of one body; returns numpy arrays."""
    n = len(F_h)
    f32 = np.float32
    arr = dict(
        F=wp.array(np.asarray(F_h, f32), dtype=wp.mat33),
        L=wp.array(np.asarray(L_h, f32), dtype=wp.mat33),
        body=wp.zeros(n, dtype=wp.int32),
        rigid=wp.array(np.array([int(rigid_body)], np.int32), dtype=wp.int32),
        vol0=wp.array(np.full(n, 1.0e-9, f32), dtype=wp.float32),
        s_dev=wp.array(np.asarray(s_dev_h, f32), dtype=wp.mat33),
        eps_p=wp.array(np.asarray(eps_p_h, f32), dtype=wp.float32),
        eps_dot=wp.zeros(n, dtype=wp.float32),
        sigma=wp.zeros(n, dtype=wp.mat33),
        J=wp.zeros(n, dtype=wp.float32),
        w=wp.zeros(1, dtype=wp.float32),
    )
    wp.launch(stress_update_jc_axisym, dim=n,
              inputs=[arr['F'], arr['L'], arr['body'], arr['rigid'], arr['vol0'], f32(DT),
                      f32(MAT.G), f32(MAT.A), f32(MAT.B), f32(MAT.n), f32(MAT.C),
                      f32(MAT.eps_dot_0), f32(MAT.K_eos), f32(MAT.S_alpha), f32(MAT.Gamma0), 0,
                      arr['s_dev'], arr['eps_p'], arr['eps_dot'], arr['sigma'], arr['J'],
                      arr['w']])
    return {k: a.numpy().astype(np.float64) for k, a in arr.items()}


def _mg_mean_stress(J):
    eta = 1.0 / J
    mu = eta - 1.0
    return -MAT.K_eos * mu * eta / (eta - MAT.S_alpha * mu) ** 2


def _flow_stress(eps_p, rate):
    return (MAT.A + MAT.B * eps_p ** MAT.n) * (1.0 + MAT.C * np.log(max(rate, 1.0)))


def test_gamma0_must_be_zero():
    with pytest.raises(ValueError):
        JohnsonCookMaterial(8940.0, 115e9, 0.31, 65e6, 356e6, 0.37, 0.013, 1.0, 3933.0, 1.5, 2.0)


def test_mie_gruneisen_pressure_under_pure_dilatation():
    Js = np.array([0.85, 0.95, 1.0, 1.03])
    F = np.array([np.eye(3) * j ** (1.0 / 3.0) for j in Js])
    out = _launch(F, np.zeros((4, 3, 3)), np.zeros((4, 3, 3)), np.zeros(4))
    np.testing.assert_allclose(out['J'], Js, rtol=1e-5)
    for k, J in enumerate(Js):
        expected = _mg_mean_stress(J) * np.eye(3)
        np.testing.assert_allclose(out['sigma'][k], expected,
                                   atol=1e-4 * MAT.K_eos * abs(1.0 - J) + 1.0)
    # compression gives a negative mean stress (positive pressure)
    assert out['sigma'][0, 0, 0] < 0.0 and out['sigma'][3, 0, 0] > 0.0


def test_radial_return_follows_the_flow_stress():
    """Isochoric straining at a fixed rate with F = I: elastic up to A (times the rate factor),
    then the equivalent stress sits on the flow stress of the previous plastic strain, and the
    total equivalent strain rate splits into plastic flow plus elastic loading."""
    rate = 2.0e5
    L = rate * np.diag([-1.0, 0.5, 0.5])          # eps_dot = rate, hoop included
    s = np.zeros((1, 3, 3))
    ep = np.zeros(1)
    yielded = False
    q_prev = 0.0
    for k in range(1000):
        out = _launch([np.eye(3)], [L], s, ep)
        s_new, ep_new = out['s_dev'], out['eps_p']
        dev = s_new[0]
        q = np.sqrt(1.5 * np.sum(dev * dev))
        assert np.isclose(out['eps_dot'][0], rate, rtol=1e-4)
        assert abs(np.trace(dev)) < 1e-6 * max(q, 1.0)
        if ep_new[0] > ep[0]:
            yielded = True
            np.testing.assert_allclose(q, _flow_stress(ep[0], rate), rtol=1e-4)
            # d eps_p + d q / (3 G) = eps_dot dt
            np.testing.assert_allclose(ep_new[0] - ep[0] + (q - q_prev) / (3.0 * MAT.G),
                                       rate * DT, rtol=2e-2)
        else:
            assert not yielded, "a loaded particle never unyields at a constant rate"
            np.testing.assert_allclose(q, 3.0 * MAT.G * rate * DT * (k + 1), rtol=1e-3)
        s, ep, q_prev = s_new, ep_new, q
    assert yielded and ep[0] > 0.0
    # J = 1: no pressure, Cauchy stress = deviatoric stress
    np.testing.assert_allclose(out['sigma'][0], s[0], atol=1e-6 * q)


def test_stress_is_rotated_back():
    th = 0.4
    c, sn = np.cos(th), np.sin(th)
    R = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    s0 = np.diag([20e6, -30e6, 10e6]) + 5e6 * (np.eye(3)[[1, 0, 2]] - np.diag([0, 0, 1.0]))
    s0[2, 2] = -(s0[0, 0] + s0[1, 1])
    out = _launch([R], [np.zeros((3, 3))], [s0], np.zeros(1))
    np.testing.assert_allclose(out['s_dev'][0], s0, atol=1.0)
    np.testing.assert_allclose(out['sigma'][0], R @ s0 @ R.T, atol=50.0)


def test_rigid_particles_are_skipped():
    out = _launch([np.eye(3) * 0.9], [np.eye(3)], np.zeros((1, 3, 3)), np.zeros(1),
                  rigid_body=True)
    assert out['J'][0] == 1.0 and np.all(out['sigma'] == 0.0) and out['eps_p'][0] == 0.0


def _flat_contact_step(p2g, grid_update, v_layer=(0.0, -1.0)):
    """A deformable layer falling at 1 m/s onto a flat static anvil, one P2G + grid update;
    returns the deformable body's grid velocities at nodes both bodies reach, by column."""
    from src.warp_usl_contact import reset_grid_bodies
    dx, h = 1.0e-4, 0.5e-4
    nx, ny = 24, 16
    n_nodes = (nx + 1) * (ny + 1)
    lattice = lambda z0, rows: np.array([[(i + 0.5) * h, z0 + (j + 0.5) * h]
                                         for i in range(40) for j in range(rows)])
    x_anvil = lattice(2 * dx, 4)                    # top face at z = 4 dx
    x_layer = lattice(4.5 * dx, 4)                  # half a cell above it
    X = np.concatenate([x_layer, x_anvil]).astype(np.float32)
    body = np.r_[np.zeros(len(x_layer)), np.ones(len(x_anvil))].astype(np.int32)
    m = (MAT.density * h * h * X[:, 0]).astype(np.float32)
    v = np.zeros_like(X); v[body == 0] = v_layer
    f32 = np.float32
    g = {k: wp.zeros(2 * n_nodes, dtype=t) for k, t in
         (('m', wp.float32), ('mv', wp.vec2), ('f', wp.vec2), ('nh', wp.vec2), ('vo', wp.vec2),
          ('vn', wp.vec2))}
    wp.launch(reset_grid_bodies, dim=2 * n_nodes, inputs=[g['m'], g['mv'], g['f'], g['nh']])
    wp.launch(p2g, dim=len(X),
              inputs=[wp.array(X, dtype=wp.vec2), wp.array(v, dtype=wp.vec2),
                      wp.array(m, dtype=wp.float32), wp.array(m / MAT.density, dtype=wp.float32),
                      wp.array(np.ones(len(X), f32), dtype=wp.float32),
                      wp.zeros(len(X), dtype=wp.mat33),
                      wp.array(np.full((len(X), 2), h / 2, f32), dtype=wp.vec2),
                      wp.array(body, dtype=wp.int32),
                      wp.array(np.array([0, 1], np.int32), dtype=wp.int32),
                      f32(dx), nx, n_nodes, g['m'], g['mv'], g['f'], g['nh']])
    grid_update(g, f32(1e-9), nx, n_nodes, f32(1e-6 * MAT.density * dx ** 3),
                f32(1e-6 * MAT.density * dx))
    gm = g['m'].numpy().reshape(2, ny + 1, nx + 1)
    vn = g['vn'].numpy().reshape(2, ny + 1, nx + 1, 2)
    both = (gm[0] > 1e-6 * MAT.density * dx ** 3) & (gm[1] > 1e-6 * MAT.density * dx ** 3)
    return vn[0], both


def test_flat_anvil_stops_the_approach_at_every_column_including_the_axis():
    from src.warp_usl_ep_axisym import p2g_axisym_ep, grid_update_contact_axisym_ep

    def update(g, dt, nx, n_nodes, m_eps, n_eps):
        wp.launch(grid_update_contact_axisym_ep, dim=n_nodes,
                  inputs=[g['m'], g['mv'], g['f'], g['nh'],
                          wp.array(np.array([0, 1], np.int32), dtype=wp.int32), dt, nx, n_nodes,
                          2, m_eps, n_eps, 0, g['vo'], g['vn'], wp.zeros(1, dtype=wp.float32)])

    vn, both = _flat_contact_step(p2g_axisym_ep, update)
    both[:, 18:] = False                    # the anvil's outer corner (r = 20 dx) has a real tilt
    assert both[:, 0].any() and both.sum() > 10
    # no approach left anywhere, and no sideways kick from a tilted normal
    np.testing.assert_allclose(vn[both][:, 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(vn[both][:, 0], 0.0, atol=1e-6)


def test_mass_weighted_normal_leaks_near_the_axis():
    """The frozen p2g_axisym + grid_update_contact_axisym (n_hat = sum m_p G) leave part of the
    approach on the first columns: the defect the _ep kernels fix."""
    from src.warp_usl_contact_axisym import p2g_axisym, grid_update_contact_axisym

    def update(g, dt, nx, n_nodes, m_eps, n_eps):
        wp.launch(grid_update_contact_axisym, dim=n_nodes,
                  inputs=[g['m'], g['mv'], g['f'], g['nh'],
                          wp.array(np.array([0, 1], np.int32), dtype=wp.int32), dt, nx, n_nodes,
                          2, m_eps, np.float32(n_eps * 1e-4), np.float32(0.0), -1, 0, g['vo'],
                          g['vn'], wp.zeros(1, dtype=wp.float32), wp.zeros(1, dtype=wp.float32)])

    vn, both = _flat_contact_step(p2g_axisym, update)
    assert np.min(vn[both[:, 0], 0, 1]) < -0.3     # over 30 % of the approach left on the axis


def _friction_update(mu_rigid):
    from src.warp_usl_ep_axisym import grid_update_contact_axisym_ep_friction

    def update(g, dt, nx, n_nodes, m_eps, n_eps):
        wp.launch(grid_update_contact_axisym_ep_friction, dim=n_nodes,
                  inputs=[g['m'], g['mv'], g['f'], g['nh'],
                          wp.array(np.array([0, 1], np.int32), dtype=wp.int32), dt, nx, n_nodes,
                          2, m_eps, n_eps, np.float32(0.0), np.float32(mu_rigid), 0, g['vo'],
                          g['vn'], wp.zeros(1, dtype=wp.float32), wp.zeros(1, dtype=wp.float32)])
    return update


@pytest.mark.parametrize("v_r, expected_v_r", [(0.2, 0.0), (2.0, 1.5)])
def test_friction_against_the_anvil_sticks_or_slips(v_r, expected_v_r):
    """Approach 1 m/s, mu = 0.5: sliding at 0.2 m/s sticks, at 2 m/s it slips and keeps
    2 - 0.5 x 1 m/s. The axis column always has v_r = 0."""
    from src.warp_usl_ep_axisym import p2g_axisym_ep
    vn, both = _flat_contact_step(p2g_axisym_ep, _friction_update(0.5), v_layer=(v_r, -1.0))
    both[:, 18:] = False
    np.testing.assert_allclose(vn[both][:, 1], 0.0, atol=1e-5)
    off_axis = both.copy(); off_axis[:, 0] = False
    np.testing.assert_allclose(vn[off_axis][:, 0], expected_v_r, atol=1e-4)
    np.testing.assert_allclose(vn[both[:, 0], 0, 0], 0.0, atol=1e-7)


def test_friction_kernel_with_mu_zero_is_the_frictionless_one():
    from src.warp_usl_ep_axisym import p2g_axisym_ep
    vn, both = _flat_contact_step(p2g_axisym_ep, _friction_update(0.0), v_layer=(0.7, -1.0))
    both[:, 18:] = False
    off_axis = both.copy(); off_axis[:, 0] = False
    np.testing.assert_allclose(vn[off_axis][:, 0], 0.7, atol=1e-4)
    np.testing.assert_allclose(vn[both][:, 1], 0.0, atol=1e-5)
