# Explicit USL MPM on the GPU with multi-body grid contact, Coulomb friction and static rigid
# bodies (added 2026-12-09, stress_wave_45deg_frictional.py).
#
# Same step as warp_usl_contact.run_warp_contact_solver_linear (linear elastic bodies, each with
# its own material), with three changes:
#
# 1. Friction (Bardenhagen et al. 2001). At a contact node, a body pressing into the others,
#    D = (v_trial - v_cm) . n > 0, is corrected to
#        v = v_trial - D ( n + (mu' / |C|) C t ),   t = (n_y, -n_x),
#        C = dv_x n_y - dv_y n_x  (sliding velocity along t),   mu' = min(mu, |C| / D),
#    so the sliding motion is cut by mu D (slip) or removed entirely (stick). D <= 0 is release.
#    For C = 0 only the normal part is removed.
#
# 2. Rigid bodies (infinite mass, static). Their particles deposit only a presence weight
#    (grid_m) and n_hat into their own slot: no momentum, no force, no G2P. At a node a rigid body
#    reaches, v_cm = 0 (its velocity), every deformable body there is judged along
#    n = -n_hat_rigid / |n_hat_rigid| (minus the rigid body's outward normal) with mu_rigid, and
#    the rigid body itself is never corrected. Nodes without a rigid body behave as in
#    warp_usl_contact (own outward normals, v_cm from the deformable bodies) with mu.
#
# 3. The energy the contact forces dissipate in a step, sum_b m_b (v_trial - v) . v (the contact
#    impulse times the corrected velocity), is summed per step on the device (contact_work), so
#    that E_kin + E_el + W_contact can be checked against E(0). Momentum is conserved at a node,
#    so this equals the impulse times the velocity relative to v_cm: zero for the normal part
#    (relative normal motion is removed), the friction work for the sliding part.
#
# Per-body nodal fields are flat arrays indexed b * n_nodes + node, node = ix + iy * (nx + 1).
# Normal sign: see the warp_usl_contact header (n_hat points out of the body).
# Kernel conventions: docs/parallel.md.
import time as _time

import numpy as np
import warp as wp

from .warp_gimp import gimp_stencil_origin, gimp_weights_gradients_2d, update_gimp_lp_2d
from .warp_usl import GRID_MASS_EPS
from .warp_usl_contact import NORMAL_EPS, reset_grid_bodies, stress_update_linear_elastic
from .vtk_export import write_particles_vtp_fringe


@wp.kernel
def p2g_bodies_rigid(x: wp.array(dtype=wp.vec2),
                     v: wp.array(dtype=wp.vec2),
                     mass: wp.array(dtype=wp.float32),
                     vol0: wp.array(dtype=wp.float32),
                     J: wp.array(dtype=wp.float32),
                     sigma: wp.array(dtype=wp.mat33),
                     lp: wp.array(dtype=wp.vec2),
                     body: wp.array(dtype=wp.int32),
                     rigid: wp.array(dtype=wp.int32),
                     dx: wp.float32,
                     n_grid_x: wp.int32,
                     n_nodes: wp.int32,
                     grid_m: wp.array(dtype=wp.float32),
                     grid_mv: wp.array(dtype=wp.vec2),
                     grid_f: wp.array(dtype=wp.vec2),
                     grid_nhat: wp.array(dtype=wp.vec2)):
    """warp_usl_contact.p2g_bodies; a rigid body's particle scatters only its mass (as a
    presence weight) and n_hat = sum m_p grad(phi)."""
    p = wp.tid()
    inv_dx = 1.0 / dx
    xp = x[p]
    s = gimp_weights_gradients_2d(xp, dx, inv_dx, lp[p][0], lp[p][1])
    origin = gimp_stencil_origin(xp, inv_dx, lp[p])
    b = body[p]
    offset = b * n_nodes
    is_rigid = rigid[b] != 0

    mp = mass[p]
    mvp = mp * v[p]
    Vp = vol0[p] * J[p]
    sp = sigma[p]
    s2 = wp.mat22(sp[0, 0], sp[0, 1], sp[1, 0], sp[1, 1])

    for i in range(3):
        for j in range(3):
            w = s[2 * i] * s[2 * j + 1]
            grad_w = wp.vec2(s[6 + 2 * i] * s[2 * j + 1], s[2 * i] * s[6 + 2 * j + 1])
            slot = offset + (origin[0] + i) + (origin[1] + j) * (n_grid_x + 1)
            wp.atomic_add(grid_m, slot, w * mp)
            wp.atomic_add(grid_nhat, slot, mp * grad_w)
            if not is_rigid:
                wp.atomic_add(grid_mv, slot, w * mvp)
                wp.atomic_add(grid_f, slot, -Vp * (s2 * grad_w))


@wp.func
def friction_correction(v_trial: wp.vec2, v_cm: wp.vec2, normal: wp.vec2, mu: wp.float32):
    """Coulomb-friction contact correction of one body's trial velocity (release if D <= 0)."""
    dv = v_trial - v_cm
    D = wp.dot(dv, normal)
    if D <= 0.0:
        return v_trial
    C = dv[0] * normal[1] - dv[1] * normal[0]
    v = v_trial - D * normal
    abs_C = wp.abs(C)
    if abs_C > 0.0:
        mu_p = wp.min(mu, abs_C / D)
        t = wp.vec2(normal[1], -normal[0])
        v = v - (D * mu_p * C / abs_C) * t
    return v


@wp.kernel
def grid_update_contact_friction(grid_m: wp.array(dtype=wp.float32),
                                 grid_mv: wp.array(dtype=wp.vec2),
                                 grid_f: wp.array(dtype=wp.vec2),
                                 grid_nhat: wp.array(dtype=wp.vec2),
                                 rigid: wp.array(dtype=wp.int32),
                                 dt: wp.float32,
                                 n_nodes: wp.int32,
                                 n_bodies: wp.int32,
                                 mu: wp.float32,
                                 mu_rigid: wp.float32,
                                 step: wp.int32,
                                 grid_v_old: wp.array(dtype=wp.vec2),
                                 grid_v_new: wp.array(dtype=wp.vec2),
                                 contact_work: wp.array(dtype=wp.float32)):
    """One thread per node: momentum update of the deformable bodies, then the frictional
    contact correction against a rigid body (if one reaches the node) or against the other
    deformable bodies (if two or more reach it). Rigid slots get zero velocity."""
    n = wp.tid()

    m_sys = wp.float32(0.0)
    mv_sys = wp.vec2(0.0, 0.0)
    n_present = int(0)
    rigid_present = int(0)
    nh_rigid = wp.vec2(0.0, 0.0)
    for b in range(n_bodies):
        k = b * n_nodes + n
        m = grid_m[k]
        grid_v_old[k] = wp.vec2(0.0, 0.0)
        grid_v_new[k] = wp.vec2(0.0, 0.0)
        if m > GRID_MASS_EPS:
            if rigid[b] != 0:
                if rigid_present == 0:
                    nh_rigid = grid_nhat[k]
                rigid_present = 1
            else:
                mv = grid_mv[k]
                mv_new = mv + dt * grid_f[k]
                grid_v_old[k] = mv / m
                grid_v_new[k] = mv_new / m      # trial velocity
                m_sys += m
                mv_sys += mv_new
                n_present += 1

    if n_present == 0:
        return

    if rigid_present != 0:
        nh_len = wp.length(nh_rigid)
        if nh_len <= NORMAL_EPS:
            return
        normal = -nh_rigid / nh_len             # outward normal of the deformable body
        v_cm = wp.vec2(0.0, 0.0)                # static rigid body
        for b in range(n_bodies):
            k = b * n_nodes + n
            m = grid_m[k]
            if rigid[b] == 0 and m > GRID_MASS_EPS:
                v_trial = grid_v_new[k]
                v_corr = friction_correction(v_trial, v_cm, normal, mu_rigid)
                grid_v_new[k] = v_corr
                wp.atomic_add(contact_work, step,
                              m * wp.dot(v_trial - v_corr, v_corr))
        return

    if n_present < 2:
        return

    v_cm = mv_sys / m_sys
    for b in range(n_bodies):
        k = b * n_nodes + n
        m = grid_m[k]
        if rigid[b] == 0 and m > GRID_MASS_EPS:
            nh = grid_nhat[k]
            nh_len = wp.length(nh)
            if nh_len > NORMAL_EPS:
                normal = nh / nh_len            # outward normal of body b
                v_trial = grid_v_new[k]
                v_corr = friction_correction(v_trial, v_cm, normal, mu)
                grid_v_new[k] = v_corr
                wp.atomic_add(contact_work, step,
                              m * wp.dot(v_trial - v_corr, v_corr))


@wp.kernel
def g2p_bodies_rigid(x: wp.array(dtype=wp.vec2),
                     v: wp.array(dtype=wp.vec2),
                     F: wp.array(dtype=wp.mat33),
                     lp: wp.array(dtype=wp.vec2),
                     body: wp.array(dtype=wp.int32),
                     rigid: wp.array(dtype=wp.int32),
                     grid_v_old: wp.array(dtype=wp.vec2),
                     grid_v_new: wp.array(dtype=wp.vec2),
                     dx: wp.float32,
                     n_grid_x: wp.int32,
                     n_nodes: wp.int32,
                     dt: wp.float32,
                     alpha: wp.float32):
    """warp_usl_contact.g2p_bodies; particles of a (static) rigid body are left untouched."""
    p = wp.tid()
    b = body[p]
    if rigid[b] != 0:
        return
    inv_dx = 1.0 / dx
    xp = x[p]
    s = gimp_weights_gradients_2d(xp, dx, inv_dx, lp[p][0], lp[p][1])
    origin = gimp_stencil_origin(xp, inv_dx, lp[p])
    offset = b * n_nodes

    v_pic = wp.vec2(0.0, 0.0)
    dv_flip = wp.vec2(0.0, 0.0)
    L = wp.mat22(0.0)
    for i in range(3):
        for j in range(3):
            w = s[2 * i] * s[2 * j + 1]
            grad_w = wp.vec2(s[6 + 2 * i] * s[2 * j + 1], s[2 * i] * s[6 + 2 * j + 1])
            slot = offset + (origin[0] + i) + (origin[1] + j) * (n_grid_x + 1)
            vn = grid_v_new[slot]
            v_pic += w * vn
            dv_flip += w * (vn - grid_v_old[slot])
            L += wp.outer(vn, grad_w)

    v[p] = alpha * (v[p] + dv_flip) + (1.0 - alpha) * v_pic
    x[p] = xp + dt * v_pic

    dF = wp.mat33(1.0 + dt * L[0, 0], dt * L[0, 1], 0.0,
                  dt * L[1, 0], 1.0 + dt * L[1, 1], 0.0,
                  0.0, 0.0, 1.0)
    F[p] = dF * F[p]


def run_warp_contact_solver_friction(mesh, particles, body_id, n_bodies, rigid, materials, mu,
                                     mu_rigid, dtime, time, alpha, vtk_output_dir, vtk_interval,
                                     lp0, fringe_value):
    """Explicit USL MPM of linear elastic bodies (each with its own material) and static rigid
    bodies, with Coulomb-friction grid contact, on the device.

    mesh       — background grid (src.mesh2D.Mesh), square cells, origin at (0, 0). No essential
                 BCs; particle domains are clamped to [dx, L - dx] in both directions.
    particles  — seeded src.particle.ParticleSet (positions, velocities, mass, volume, F = I).
                 A rigid body's particle mass only weights its normal; its velocity must be zero.
                 Positions, velocities and deformation_gradient are overwritten with the final
                 state at the end of the run.
    body_id    — (n,) integer body of each particle, in [0, n_bodies).
    rigid      — (n_bodies,) bool: which bodies are static rigid bodies.
    materials  — list of n_bodies src.warp_hencky.ElasticMaterial (lam, mu used); None for a
                 rigid body.
    mu         — friction coefficient at nodes shared by deformable bodies only.
    mu_rigid   — friction coefficient at nodes a rigid body reaches.
    fringe_value — in-plane principal stress difference per isochromatic fringe (Pa), for VTK.
    lp0        — (n, 2) initial particle-domain half-widths.

    The run takes floor(time / dtime) steps. Output (VTK, energy overall and per body, cumulative
    contact work) happens at t = 0 and every `vtk_interval` steps, plus the last step. Returns a
    dict of results, including the final Cauchy stress 'sigma' (n, 3, 3).
    """
    if not np.isclose(mesh.deltax, mesh.deltay):
        raise ValueError("cpGIMP needs square background cells")
    body_id = np.asarray(body_id, dtype=np.int32)
    if body_id.min() < 0 or body_id.max() >= n_bodies:
        raise ValueError("body_id must lie in [0, n_bodies)")
    rigid = np.asarray(rigid, dtype=bool)
    if rigid.shape != (n_bodies,) or len(materials) != n_bodies:
        raise ValueError("rigid and materials need one entry per body")
    if any(m is None for b, m in enumerate(materials) if not rigid[b]):
        raise ValueError("every deformable body needs a material")
    if np.any(particles.velocities[rigid[body_id]] != 0.0):
        raise ValueError("rigid bodies are static: their particles must start at rest")

    dx = float(mesh.deltax)
    n_grid_x, n_grid_y = mesh.numx, mesh.numy
    n_nodes = (n_grid_x + 1) * (n_grid_y + 1)
    n_slots = n_bodies * n_nodes
    n_p = particles.count
    nsteps = int(np.floor(time / dtime))
    Lx, Ly = n_grid_x * dx, n_grid_y * dx

    f32 = np.float32
    F0 = np.zeros((n_p, 3, 3), f32)
    F0[:, 0, 0] = particles.deformation_gradient[:, 0]
    F0[:, 0, 1] = particles.deformation_gradient[:, 1]
    F0[:, 1, 0] = particles.deformation_gradient[:, 2]
    F0[:, 1, 1] = particles.deformation_gradient[:, 3]
    F0[:, 2, 2] = 1.0

    lam_b = np.array([0.0 if m is None else m.lam for m in materials], dtype=np.float64)
    mu_b = np.array([0.0 if m is None else m.mu for m in materials], dtype=np.float64)

    # ----- upload once -----
    x = wp.array(particles.positions.astype(f32), dtype=wp.vec2)
    v = wp.array(particles.velocities.astype(f32), dtype=wp.vec2)
    mass = wp.array(particles.mass.astype(f32), dtype=wp.float32)
    vol0 = wp.array(particles.volume.astype(f32), dtype=wp.float32)
    body = wp.array(body_id, dtype=wp.int32)
    rigid_d = wp.array(rigid.astype(np.int32), dtype=wp.int32)
    lam = wp.array(lam_b[body_id].astype(f32), dtype=wp.float32)
    mu_p = wp.array(mu_b[body_id].astype(f32), dtype=wp.float32)
    F = wp.array(F0, dtype=wp.mat33)
    lp0_d = wp.array(np.asarray(lp0, f32), dtype=wp.vec2)
    lp = wp.zeros(n_p, dtype=wp.vec2)
    sigma = wp.zeros(n_p, dtype=wp.mat33)
    J = wp.zeros(n_p, dtype=wp.float32)
    psi = wp.zeros(n_p, dtype=wp.float32)

    grid_m = wp.zeros(n_slots, dtype=wp.float32)
    grid_mv = wp.zeros(n_slots, dtype=wp.vec2)
    grid_f = wp.zeros(n_slots, dtype=wp.vec2)
    grid_nhat = wp.zeros(n_slots, dtype=wp.vec2)
    grid_v_old = wp.zeros(n_slots, dtype=wp.vec2)
    grid_v_new = wp.zeros(n_slots, dtype=wp.vec2)
    contact_work = wp.zeros(max(nsteps, 1), dtype=wp.float32)

    dt_f, dx_f, alpha_f = f32(dtime), f32(dx), f32(alpha)
    mu_f, mu_rigid_f = f32(mu), f32(mu_rigid)
    clamp = (f32(dx), f32(Lx - dx), f32(dx), f32(Ly - dx))

    # Rigid particles keep F = I, hence zero stress and lp = lp0: the shared kernels are harmless.
    def update_domain_and_stress():
        wp.launch(update_gimp_lp_2d, dim=n_p, inputs=[F, lp, lp0_d, x, *clamp])
        wp.launch(stress_update_linear_elastic, dim=n_p, inputs=[F, lam, mu_p, sigma, J, psi])

    update_domain_and_stress()

    deformable_p = ~rigid[body_id]
    mass_h = np.where(deformable_p, particles.mass, 0.0)
    vol0_h = particles.volume
    vtk_entries = []
    energy_times = []
    kinetic_b, elastic_b, work_out = [], [], []

    def output(step):
        t = step * dtime
        xh, vh = x.numpy(), v.numpy()
        psih = psi.numpy().astype(np.float64)
        ek_p = 0.5 * mass_h * np.sum(vh.astype(np.float64) ** 2, axis=1)
        ee_p = vol0_h * psih
        energy_times.append(t)
        kinetic_b.append(np.bincount(body_id, weights=ek_p, minlength=n_bodies))
        elastic_b.append(np.bincount(body_id, weights=ee_p, minlength=n_bodies))
        work_out.append(contact_work.numpy()[:step].astype(np.float64).sum())
        if vtk_output_dir is not None:
            fname = write_particles_vtp_fringe(xh, sigma.numpy(), body_id, fringe_value,
                                               step, t, vtk_output_dir)
            vtk_entries.append((t, fname))

    output(0)
    wp.synchronize()
    t_start = _time.perf_counter()

    for step in range(nsteps):
        wp.launch(reset_grid_bodies, dim=n_slots, inputs=[grid_m, grid_mv, grid_f, grid_nhat])
        wp.launch(p2g_bodies_rigid, dim=n_p,
                  inputs=[x, v, mass, vol0, J, sigma, lp, body, rigid_d, dx_f, n_grid_x, n_nodes,
                          grid_m, grid_mv, grid_f, grid_nhat])
        wp.launch(grid_update_contact_friction, dim=n_nodes,
                  inputs=[grid_m, grid_mv, grid_f, grid_nhat, rigid_d, dt_f, n_nodes, n_bodies,
                          mu_f, mu_rigid_f, step, grid_v_old, grid_v_new, contact_work])
        wp.launch(g2p_bodies_rigid, dim=n_p,
                  inputs=[x, v, F, lp, body, rigid_d, grid_v_old, grid_v_new, dx_f, n_grid_x,
                          n_nodes, dt_f, alpha_f])
        update_domain_and_stress()

        if (step + 1) % vtk_interval == 0 or step + 1 == nsteps:
            output(step + 1)

    wp.synchronize()
    wall_time = _time.perf_counter() - t_start

    # ----- one final copy for post-processing -----
    Fh = F.numpy()
    particles.positions = x.numpy().astype(np.float64)
    particles.velocities = v.numpy().astype(np.float64)
    particles.deformation_gradient = np.column_stack(
        [Fh[:, 0, 0], Fh[:, 0, 1], Fh[:, 1, 0], Fh[:, 1, 1]]).astype(np.float64)

    kinetic_b, elastic_b = np.array(kinetic_b), np.array(elastic_b)
    kinetic, elastic = kinetic_b.sum(axis=1), elastic_b.sum(axis=1)
    return {
        'vtk_entries':         vtk_entries,
        'energy_times':        np.array(energy_times),
        'kinetic':             kinetic,
        'elastic':             elastic,
        'total':               kinetic + elastic,
        'contact_work':        np.array(work_out),
        'kinetic_per_body':    kinetic_b,
        'elastic_per_body':    elastic_b,
        'nsteps':              nsteps,
        'wall_time':           wall_time,
        'J':                   J.numpy().astype(np.float64),
        'sigma':               sigma.numpy().astype(np.float64),
    }
