# Explicit axisymmetric (r-z) USL MPM on the GPU with frictionless grid contact against moving
# rigid bodies (added 2026-12-13, sphere_indentation_axisym.py).
#
# Axisymmetric uGIMP after Nairn & Guilkey (IJNME 2015), basis in warp_gimp_axisym.py. Positions
# are (r, z); everything per particle and per node is per radian:
#
#   m_p = rho A_p r_p,   V_p = A_p r_p J                         (mass, volume per radian)
#   f_i = - sum_p V_p ( s_rr G_r + s_rz G_z + s_tt T_ip ,  s_rz G_r + s_zz G_z )
#   L_p = sum_i v_i (x) G_ip,   d(u_r / r) = dt sum_i v_ir T_ip
#   F  <- [[1 + dt L_rr, dt L_rz, 0], [dt L_zr, 1 + dt L_zz, 0], [0, 0, 1 + dt sum v_ir T]] F
#
# so F[2, 2] is the hoop stretch and the small-strain stress update of warp_usl_contact
# (stress_update_linear_elastic, eps = sym(F) - I, 3 x 3) gives sigma[2, 2] = sigma_tt. The
# particle domain keeps its seeded size (uGIMP).
#
# Contact as in warp_usl_contact_friction with mu = 0, except that rigid bodies move: every rigid
# body translates along z with one prescribed velocity v_z(t), given per step by the host, so at a
# node a rigid body reaches v_cm = (0, v_z) and the deformable body is judged along
# -n_hat_rigid / |n_hat_rigid|. Without a rigid body, two or more deformable bodies meet as in
# warp_usl_contact (own outward normals, centre-of-mass velocity), frictionless.
#
# Boundary conditions on the grid (after the contact correction): v_r = 0 on the axis column
# (ir = 0), and a roller v_z = 0 on every node row at or below `roller_row`.
#
# Forces, summed per step on the device: the contact force on the deformable bodies,
# F_contact = 2 pi sum m (v_corr - v_trial) / dt, and the roller reaction
# F_roller = 2 pi sum m (0 - v_z) / dt (z components; whole 3-D body, in N).
#
# Masses per radian are tiny (rho dx^3 ~ 1e-12 kg at dx = 5 um), so the empty-node and
# undefined-normal thresholds are relative and passed in, not warp_usl.GRID_MASS_EPS.
# Kernel conventions: docs/parallel.md.
import time as _time

import numpy as np
import warp as wp

from .warp_gimp_axisym import axisym_stencil_origin, axisym_ugimp_stencil
from .warp_usl_contact import reset_grid_bodies, stress_update_linear_elastic
from .vtk_export import write_particles_vtp_axisym

TWO_PI = wp.constant(6.283185307179586)


@wp.kernel
def p2g_axisym(x: wp.array(dtype=wp.vec2),
               v: wp.array(dtype=wp.vec2),
               mass: wp.array(dtype=wp.float32),
               vol0: wp.array(dtype=wp.float32),
               J: wp.array(dtype=wp.float32),
               sigma: wp.array(dtype=wp.mat33),
               hp: wp.array(dtype=wp.vec2),
               body: wp.array(dtype=wp.int32),
               rigid: wp.array(dtype=wp.int32),
               dx: wp.float32,
               n_grid_x: wp.int32,
               n_nodes: wp.int32,
               grid_m: wp.array(dtype=wp.float32),
               grid_mv: wp.array(dtype=wp.vec2),
               grid_f: wp.array(dtype=wp.vec2),
               grid_nhat: wp.array(dtype=wp.vec2)):
    """One thread per particle: mass, n_hat = sum m G into the particle's own body slot; momentum
    and internal force (with the hoop term) only for deformable bodies."""
    p = wp.tid()
    inv_dx = 1.0 / dx
    xp = x[p]
    s = axisym_ugimp_stencil(xp, dx, inv_dx, hp[p])
    origin = axisym_stencil_origin(xp, inv_dx, hp[p])
    b = body[p]
    offset = b * n_nodes
    is_rigid = rigid[b] != 0

    mp = mass[p]
    mvp = mp * v[p]
    Vp = vol0[p] * J[p]
    sp = sigma[p]
    g = 2.0 * inv_dx

    for i in range(3):
        for j in range(3):
            w = s[i] * s[9 + j]
            grad_w = wp.vec2(g * s[3 + i] * s[9 + j], g * s[i] * s[12 + j])
            t_w = s[6 + i] * s[9 + j]
            slot = offset + (origin[0] + i) + (origin[1] + j) * (n_grid_x + 1)
            wp.atomic_add(grid_m, slot, w * mp)
            wp.atomic_add(grid_nhat, slot, mp * grad_w)
            if not is_rigid:
                wp.atomic_add(grid_mv, slot, w * mvp)
                fr = sp[0, 0] * grad_w[0] + sp[0, 1] * grad_w[1] + sp[2, 2] * t_w
                fz = sp[1, 0] * grad_w[0] + sp[1, 1] * grad_w[1]
                wp.atomic_add(grid_f, slot, -Vp * wp.vec2(fr, fz))


@wp.func
def frictionless_correction(v_trial: wp.vec2, v_cm: wp.vec2, normal: wp.vec2):
    """Remove the normal part of the approach velocity (release if D <= 0)."""
    D = wp.dot(v_trial - v_cm, normal)
    if D <= 0.0:
        return v_trial
    return v_trial - D * normal


@wp.kernel
def grid_update_contact_axisym(grid_m: wp.array(dtype=wp.float32),
                               grid_mv: wp.array(dtype=wp.vec2),
                               grid_f: wp.array(dtype=wp.vec2),
                               grid_nhat: wp.array(dtype=wp.vec2),
                               rigid: wp.array(dtype=wp.int32),
                               dt: wp.float32,
                               n_grid_x: wp.int32,
                               n_nodes: wp.int32,
                               n_bodies: wp.int32,
                               mass_eps: wp.float32,
                               normal_eps: wp.float32,
                               rigid_vz: wp.float32,
                               roller_row: wp.int32,
                               step: wp.int32,
                               grid_v_old: wp.array(dtype=wp.vec2),
                               grid_v_new: wp.array(dtype=wp.vec2),
                               f_contact: wp.array(dtype=wp.float32),
                               f_roller: wp.array(dtype=wp.float32)):
    """One thread per node: momentum update of the deformable bodies, frictionless contact
    (against a moving rigid body if one reaches the node, else between deformable bodies), then
    the axis and roller conditions. Rigid slots get the rigid velocity."""
    n = wp.tid()
    ir = n % (n_grid_x + 1)
    iz = n // (n_grid_x + 1)

    m_sys = wp.float32(0.0)
    mv_sys = wp.vec2(0.0, 0.0)
    n_present = int(0)
    rigid_present = int(0)
    nh_rigid = wp.vec2(0.0, 0.0)
    v_rigid = wp.vec2(0.0, rigid_vz)
    for b in range(n_bodies):
        k = b * n_nodes + n
        m = grid_m[k]
        grid_v_old[k] = wp.vec2(0.0, 0.0)
        grid_v_new[k] = wp.vec2(0.0, 0.0)
        if m > mass_eps:
            if rigid[b] != 0:
                if rigid_present == 0:
                    nh_rigid = grid_nhat[k]
                rigid_present = 1
                grid_v_old[k] = v_rigid
                grid_v_new[k] = v_rigid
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
        if nh_len > normal_eps:
            normal = -nh_rigid / nh_len         # outward normal of the deformable body
            for b in range(n_bodies):
                k = b * n_nodes + n
                m = grid_m[k]
                if rigid[b] == 0 and m > mass_eps:
                    v_trial = grid_v_new[k]
                    v_corr = frictionless_correction(v_trial, v_rigid, normal)
                    grid_v_new[k] = v_corr
                    wp.atomic_add(f_contact, step, TWO_PI * m * (v_corr[1] - v_trial[1]) / dt)
    elif n_present >= 2:
        v_cm = mv_sys / m_sys
        for b in range(n_bodies):
            k = b * n_nodes + n
            m = grid_m[k]
            if rigid[b] == 0 and m > mass_eps:
                nh = grid_nhat[k]
                nh_len = wp.length(nh)
                if nh_len > normal_eps:
                    grid_v_new[k] = frictionless_correction(grid_v_new[k], v_cm, nh / nh_len)

    # axis and roller (deformable slots only)
    for b in range(n_bodies):
        k = b * n_nodes + n
        m = grid_m[k]
        if rigid[b] == 0 and m > mass_eps:
            vn = grid_v_new[k]
            if ir == 0:
                vn = wp.vec2(0.0, vn[1])
            if iz <= roller_row:
                wp.atomic_add(f_roller, step, -TWO_PI * m * vn[1] / dt)
                vn = wp.vec2(vn[0], 0.0)
            grid_v_new[k] = vn


@wp.kernel
def g2p_axisym(x: wp.array(dtype=wp.vec2),
               v: wp.array(dtype=wp.vec2),
               F: wp.array(dtype=wp.mat33),
               hp: wp.array(dtype=wp.vec2),
               body: wp.array(dtype=wp.int32),
               rigid: wp.array(dtype=wp.int32),
               grid_v_old: wp.array(dtype=wp.vec2),
               grid_v_new: wp.array(dtype=wp.vec2),
               dx: wp.float32,
               n_grid_x: wp.int32,
               n_nodes: wp.int32,
               dt: wp.float32,
               alpha: wp.float32,
               rigid_vz: wp.float32):
    """One thread per particle: FLIP/PIC blend, position, F update with the hoop stretch.
    Rigid particles translate with the prescribed velocity."""
    p = wp.tid()
    b = body[p]
    if rigid[b] != 0:
        vr = wp.vec2(0.0, rigid_vz)
        v[p] = vr
        x[p] = x[p] + dt * vr
        return
    inv_dx = 1.0 / dx
    xp = x[p]
    s = axisym_ugimp_stencil(xp, dx, inv_dx, hp[p])
    origin = axisym_stencil_origin(xp, inv_dx, hp[p])
    offset = b * n_nodes
    g = 2.0 * inv_dx

    v_pic = wp.vec2(0.0, 0.0)
    dv_flip = wp.vec2(0.0, 0.0)
    L = wp.mat22(0.0)
    hoop = wp.float32(0.0)
    for i in range(3):
        for j in range(3):
            w = s[i] * s[9 + j]
            grad_w = wp.vec2(g * s[3 + i] * s[9 + j], g * s[i] * s[12 + j])
            t_w = s[6 + i] * s[9 + j]
            slot = offset + (origin[0] + i) + (origin[1] + j) * (n_grid_x + 1)
            vn = grid_v_new[slot]
            v_pic += w * vn
            dv_flip += w * (vn - grid_v_old[slot])
            L += wp.outer(vn, grad_w)
            hoop += vn[0] * t_w

    v[p] = alpha * (v[p] + dv_flip) + (1.0 - alpha) * v_pic
    xn = xp + dt * v_pic
    x[p] = wp.vec2(wp.max(xn[0], 0.0), xn[1])

    dF = wp.mat33(1.0 + dt * L[0, 0], dt * L[0, 1], 0.0,
                  dt * L[1, 0], 1.0 + dt * L[1, 1], 0.0,
                  0.0, 0.0, 1.0 + dt * hoop)
    F[p] = dF * F[p]


def run_warp_axisym_contact_solver(mesh, particles, body_id, n_bodies, rigid, materials,
                                   rigid_vz, dtime, time, alpha, roller_row, lp0,
                                   vtk_output_dir, vtk_interval):
    """Explicit axisymmetric USL MPM of linear elastic bodies and rigid bodies moving along z,
    with frictionless grid contact, on the device.

    mesh       — background grid (src.mesh2D.Mesh) in (r, z), square cells, origin at (0, 0):
                 node column 0 is the axis. Particles must stay at least one cell (plus their
                 half-width) inside the other three edges.
    particles  — seeded src.particle.ParticleSet in (r, z): positions, velocities, mass and
                 volume PER RADIAN (m_p = rho A_p r_p, V_p = A_p r_p), F = I. A rigid body's
                 particle mass only weights its normal. Positions, velocities and
                 deformation_gradient are overwritten with the final state at the end.
    body_id    — (n,) integer body of each particle, in [0, n_bodies).
    rigid      — (n_bodies,) bool: which bodies are rigid. Every rigid body moves with rigid_vz.
    materials  — list of n_bodies src.warp_hencky.ElasticMaterial (lam, mu used); None for a
                 rigid body.
    rigid_vz   — callable t -> v_z (m/s) of the rigid bodies; evaluated at mid-step on the host.
    roller_row — v_z = 0 on every node row iz <= roller_row (None: no roller).
    lp0        — (n, 2) particle-domain half-widths (r, z), held fixed (uGIMP).
    alpha      — FLIP fraction of the FLIP/PIC blend (1: pure FLIP).

    The run takes floor(time / dtime) steps. VTK output happens at t = 0 and every
    `vtk_interval` steps plus the last (vtk_output_dir None: none). Returns a dict with the
    per-step histories 't' (end of step), 'rigid_disp' (rigid-body z displacement, <= 0 going
    down), 'f_contact' and 'f_roller' (z forces on the deformable bodies over the full
    revolution, N), and the final 'sigma' (n, 3, 3; [2, 2] = hoop), 'J', 'vtk_entries'.
    """
    if not np.isclose(mesh.deltax, mesh.deltay):
        raise ValueError("axisymmetric uGIMP needs square background cells")
    body_id = np.asarray(body_id, dtype=np.int32)
    if body_id.min() < 0 or body_id.max() >= n_bodies:
        raise ValueError("body_id must lie in [0, n_bodies)")
    rigid = np.asarray(rigid, dtype=bool)
    if rigid.shape != (n_bodies,) or len(materials) != n_bodies:
        raise ValueError("rigid and materials need one entry per body")
    if any(m is None for b, m in enumerate(materials) if not rigid[b]):
        raise ValueError("every deformable body needs a material")
    lp0 = np.asarray(lp0, dtype=np.float64)
    if np.any(lp0 > 0.5 * mesh.deltax + 1e-15):
        raise ValueError("uGIMP formulas need particle domains at most one cell wide")
    if np.any(particles.positions[:, 0] < 0.0):
        raise ValueError("particles must lie at r >= 0")

    dx = float(mesh.deltax)
    n_grid_x, n_grid_y = mesh.numx, mesh.numy
    n_nodes = (n_grid_x + 1) * (n_grid_y + 1)
    n_slots = n_bodies * n_nodes
    n_p = particles.count
    nsteps = int(np.floor(time / dtime))

    f32 = np.float32
    F0 = np.zeros((n_p, 3, 3), f32)
    F0[:, 0, 0] = particles.deformation_gradient[:, 0]
    F0[:, 0, 1] = particles.deformation_gradient[:, 1]
    F0[:, 1, 0] = particles.deformation_gradient[:, 2]
    F0[:, 1, 1] = particles.deformation_gradient[:, 3]
    F0[:, 2, 2] = 1.0

    lam_b = np.array([0.0 if m is None else m.lam for m in materials], dtype=np.float64)
    mu_b = np.array([0.0 if m is None else m.mu for m in materials], dtype=np.float64)
    rho_ref = max(m.density for m in materials if m is not None)
    mass_eps = f32(1.0e-6 * rho_ref * dx ** 3)        # far below any occupied node's mass
    normal_eps = f32(1.0e-6 * rho_ref * dx ** 2)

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
    hp = wp.array(lp0.astype(f32), dtype=wp.vec2)
    sigma = wp.zeros(n_p, dtype=wp.mat33)
    J = wp.zeros(n_p, dtype=wp.float32)
    psi = wp.zeros(n_p, dtype=wp.float32)

    grid_m = wp.zeros(n_slots, dtype=wp.float32)
    grid_mv = wp.zeros(n_slots, dtype=wp.vec2)
    grid_f = wp.zeros(n_slots, dtype=wp.vec2)
    grid_nhat = wp.zeros(n_slots, dtype=wp.vec2)
    grid_v_old = wp.zeros(n_slots, dtype=wp.vec2)
    grid_v_new = wp.zeros(n_slots, dtype=wp.vec2)
    f_contact = wp.zeros(max(nsteps, 1), dtype=wp.float32)
    f_roller = wp.zeros(max(nsteps, 1), dtype=wp.float32)

    dt_f, dx_f, alpha_f = f32(dtime), f32(dx), f32(alpha)
    roller = -1 if roller_row is None else int(roller_row)

    def update_stress():
        wp.launch(stress_update_linear_elastic, dim=n_p, inputs=[F, lam, mu_p, sigma, J, psi])

    update_stress()

    vtk_entries = []

    def output(step):
        if vtk_output_dir is None:
            return
        t = step * dtime
        fname = write_particles_vtp_axisym(x.numpy(), v.numpy(), sigma.numpy(), body_id,
                                           step, t, vtk_output_dir)
        vtk_entries.append((t, fname))

    # prescribed rigid velocity per step (host side, no device round-trip)
    t_mid = (np.arange(nsteps) + 0.5) * dtime
    vz_steps = np.array([rigid_vz(t) for t in t_mid], dtype=np.float64)

    output(0)
    wp.synchronize()
    t_start = _time.perf_counter()

    for step in range(nsteps):
        vz = f32(vz_steps[step])
        wp.launch(reset_grid_bodies, dim=n_slots, inputs=[grid_m, grid_mv, grid_f, grid_nhat])
        wp.launch(p2g_axisym, dim=n_p,
                  inputs=[x, v, mass, vol0, J, sigma, hp, body, rigid_d, dx_f, n_grid_x, n_nodes,
                          grid_m, grid_mv, grid_f, grid_nhat])
        wp.launch(grid_update_contact_axisym, dim=n_nodes,
                  inputs=[grid_m, grid_mv, grid_f, grid_nhat, rigid_d, dt_f, n_grid_x, n_nodes,
                          n_bodies, mass_eps, normal_eps, vz, roller, step, grid_v_old,
                          grid_v_new, f_contact, f_roller])
        wp.launch(g2p_axisym, dim=n_p,
                  inputs=[x, v, F, hp, body, rigid_d, grid_v_old, grid_v_new, dx_f, n_grid_x,
                          n_nodes, dt_f, alpha_f, vz])
        update_stress()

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

    return {
        't':           (np.arange(nsteps) + 1) * dtime,
        'rigid_disp':  np.cumsum(vz_steps * dtime),
        'f_contact':   f_contact.numpy()[:nsteps].astype(np.float64),
        'f_roller':    f_roller.numpy()[:nsteps].astype(np.float64),
        'vtk_entries': vtk_entries,
        'nsteps':      nsteps,
        'wall_time':   wall_time,
        'J':           J.numpy().astype(np.float64),
        'sigma':       sigma.numpy().astype(np.float64),
        'F33':         Fh[:, 2, 2].astype(np.float64),
    }
