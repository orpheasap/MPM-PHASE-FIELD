"""Frictionless multi-body contact on a hand-built set of nodes: grid_update_contact.

Two bodies, five nodes, per-body fields indexed b * n_nodes + node. Body 0 sits to the left of
the nodes, body 1 to the right. n_hat = sum m_p grad(phi_I)(x_p) points out of its body, so body
0's n_hat is +x and body 1's is -x; the outward normal is n_hat/|n_hat|.
"""
import numpy as np
import warp as wp

from src.warp_usl_contact import grid_update_contact, p2g_bodies

N_NODES, N_BODIES, DT = 5, 2, 1.0e-3
C = 3.0                       # |n_hat|, arbitrary

# node: (m0, v0, nhat0, m1, v1, nhat1)
NODES = [
    # 0: approaching along x, with tangential (y) components that must survive
    (1.0, (1.0, 0.5), (C, 0.0), 2.0, (-1.0, -0.3), (-C, 0.0)),
    # 1: separating along x -> release, untouched
    (1.0, (-1.0, 0.2), (C, 0.0), 2.0, (1.0, 0.1), (-C, 0.0)),
    # 2: one body only -> not a contact node
    (1.5, (2.0, -1.0), (C, 0.0), 0.0, (0.0, 0.0), (0.0, 0.0)),
    # 3: approaching along an oblique, exactly opposite pair of normals
    (0.7, (0.8, 0.9), (C, C), 1.3, (-0.4, -0.2), (-C, -C)),
    # 4: no mass at all
    (0.0, (0.0, 0.0), (0.0, 0.0), 0.0, (0.0, 0.0), (0.0, 0.0)),
]


def _run(force=None):
    m = np.zeros(N_BODIES * N_NODES, np.float32)
    mv = np.zeros((N_BODIES * N_NODES, 2), np.float32)
    nhat = np.zeros_like(mv)
    for n, (m0, v0, nh0, m1, v1, nh1) in enumerate(NODES):
        for b, (mb, vb, nhb) in enumerate(((m0, v0, nh0), (m1, v1, nh1))):
            k = b * N_NODES + n
            m[k] = mb
            mv[k] = mb * np.asarray(vb)
            nhat[k] = nhb
    f = np.zeros_like(mv) if force is None else np.asarray(force, np.float32)
    v_old = wp.zeros(N_BODIES * N_NODES, dtype=wp.vec2)
    v_new = wp.zeros(N_BODIES * N_NODES, dtype=wp.vec2)
    fc = wp.zeros(1, dtype=wp.vec2)
    wp.launch(grid_update_contact, dim=N_NODES,
              inputs=[wp.array(m, dtype=wp.float32), wp.array(mv, dtype=wp.vec2),
                      wp.array(f, dtype=wp.vec2), wp.array(nhat, dtype=wp.vec2),
                      np.float32(DT), N_NODES, N_BODIES, 0, v_old, v_new, fc])
    return (m.astype(np.float64), v_old.numpy().astype(np.float64),
            v_new.numpy().astype(np.float64), fc.numpy()[0].astype(np.float64))


def _slot(b, n):
    return b * N_NODES + n


def test_approaching_normal_velocity_removed_tangential_kept():
    _, _, v_new, _ = _run()
    v0, v1 = v_new[_slot(0, 0)], v_new[_slot(1, 0)]
    # both bodies end with the centre-of-mass normal velocity: (1*1 + 2*(-1)) / 3
    np.testing.assert_allclose([v0[0], v1[0]], [-1.0 / 3.0, -1.0 / 3.0], atol=1e-6)
    # tangential components unchanged (frictionless)
    np.testing.assert_allclose([v0[1], v1[1]], [0.5, -0.3], atol=1e-6)


def test_separating_is_released_untouched():
    _, _, v_new, _ = _run()
    np.testing.assert_allclose(v_new[_slot(0, 1)], [-1.0, 0.2], atol=1e-6)
    np.testing.assert_allclose(v_new[_slot(1, 1)], [1.0, 0.1], atol=1e-6)


def test_single_body_node_untouched():
    force = np.zeros((N_BODIES * N_NODES, 2), np.float32)
    force[_slot(0, 2)] = (30.0, -60.0)
    m, v_old, v_new, _ = _run(force)
    np.testing.assert_allclose(v_old[_slot(0, 2)], [2.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(v_new[_slot(0, 2)],
                               np.array([2.0, -1.0]) + DT * np.array([30.0, -60.0]) / 1.5,
                               atol=1e-6)
    # the absent body and the empty node get zero velocity
    for k in (_slot(1, 2), _slot(0, 4), _slot(1, 4)):
        np.testing.assert_allclose(v_new[k], [0.0, 0.0], atol=0.0)
        np.testing.assert_allclose(v_old[k], [0.0, 0.0], atol=0.0)


def test_momentum_conserved_with_opposite_normals():
    m, v_old, v_new, _ = _run()
    for n in (0, 3):
        p_before = m[_slot(0, n)] * v_old[_slot(0, n)] + m[_slot(1, n)] * v_old[_slot(1, n)]
        p_after = m[_slot(0, n)] * v_new[_slot(0, n)] + m[_slot(1, n)] * v_new[_slot(1, n)]
        np.testing.assert_allclose(p_after, p_before, atol=1e-6)
    # oblique node: relative normal velocity removed, relative tangential velocity kept
    nrm = np.array([1.0, 1.0]) / np.sqrt(2.0)
    tan = np.array([-1.0, 1.0]) / np.sqrt(2.0)
    rel_before = v_old[_slot(0, 3)] - v_old[_slot(1, 3)]
    rel_after = v_new[_slot(0, 3)] - v_new[_slot(1, 3)]
    assert abs(rel_after @ nrm) < 1e-6
    np.testing.assert_allclose(rel_after @ tan, rel_before @ tan, atol=1e-6)


def test_contact_force_on_body_0():
    _, _, _, fc = _run()
    # node 0: body 0 loses 1 * 4/3 of x-momentum; node 3: 0.7 * alpha along (1, 1)/sqrt 2
    nrm = np.array([1.0, 1.0]) / np.sqrt(2.0)
    v_cm3 = (0.7 * np.array([0.8, 0.9]) + 1.3 * np.array([-0.4, -0.2])) / 2.0
    a3 = (np.array([0.8, 0.9]) - v_cm3) @ nrm
    expected = (np.array([4.0 / 3.0, 0.0]) + 0.7 * a3 * nrm) / DT
    np.testing.assert_allclose(fc, expected, rtol=1e-5)


def test_p2g_nhat_points_out_of_the_body():
    """n_hat from p2g_bodies on a block of body-1 particles points outward at every edge."""
    dx, nx = 1.0e-3, 10
    nn = (nx + 1) * (nx + 1)
    h = dx / 2
    xs = np.arange(2e-3 + h / 2, 5e-3, h)
    ys = np.arange(3e-3 + h / 2, 7e-3, h)
    x = np.array([(a, b) for b in ys for a in xs], np.float32)
    n = len(x)
    gm = wp.zeros(2 * nn, dtype=wp.float32)
    gmv, gf, gn = (wp.zeros(2 * nn, dtype=wp.vec2) for _ in range(3))
    wp.launch(p2g_bodies, dim=n,
              inputs=[wp.array(x, dtype=wp.vec2), wp.zeros(n, dtype=wp.vec2),
                      wp.array(np.ones(n, np.float32)), wp.array(np.ones(n, np.float32)),
                      wp.array(np.ones(n, np.float32)), wp.zeros(n, dtype=wp.mat33),
                      wp.array(np.full((n, 2), h / 2, np.float32), dtype=wp.vec2),
                      wp.array(np.ones(n, np.int32)), np.float32(dx), nx, nn, gm, gmv, gf, gn])
    nh = gn.numpy()[nn:]                    # body 1's slots
    assert np.all(gm.numpy()[:nn] == 0.0)   # nothing scattered into body 0
    node = lambda ix, iy: ix + iy * (nx + 1)
    assert nh[node(2, 5)][0] < 0.0          # left edge
    assert nh[node(5, 5)][0] > 0.0          # right edge
    assert nh[node(3, 3)][1] < 0.0          # bottom edge
    assert nh[node(3, 7)][1] > 0.0          # top edge
