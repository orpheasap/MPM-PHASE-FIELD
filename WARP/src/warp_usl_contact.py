# Explicit USL MPM on the GPU with frictionless multi-body grid contact.
#
# Follows the contact formulation step by step (Steps A-E): every body keeps its own mass,
# momentum, force and mass gradient on the background grid; at a contact node each body's trial
# velocity is judged against the centre-of-mass velocity along that body's own outward normal,
# and only the normal part of a body pressing into the others is removed (release otherwise).
#
# One step: reset per-body grid -> p2g_bodies -> grid_update_contact (momentum update, contact
# correction) -> g2p_bodies (FLIP/PIC blend, position and F update) -> convected particle domain
# update -> neo-Hookean stress update.
#
# Per-body nodal fields are flat arrays indexed b * n_nodes + node, with node = ix + iy * (nx + 1).
#
# Normal sign (departure from the formulation's section 2.3, agreed 2026-12-08): n_hat =
# sum m_p grad(phi_I)(x_p) is taken with the shape-function gradient with respect to the particle
# position, which points from the particle towards node I. At a body's surface n_hat therefore
# points OUT of the body (it is minus the gradient of the body's mass field), so the outward unit
# normal is n = +n_hat/|n_hat|. The formulation's n = -n_hat/|n_hat| would swap contact and release.
# Kernel conventions: docs/parallel.md. State stays on the device; the host reads it back only on
# output steps.
import time as _time

import numpy as np
import warp as wp

from .warp_gimp import gimp_stencil_origin, gimp_weights_gradients_2d, update_gimp_lp_2d
from .warp_neohookean import stress_update_neohookean
from .warp_usl import GRID_MASS_EPS
from .vtk_export import write_particles_vtp_contact, write_particles_vtp_fringe

# Below this |n_hat| (kg/m per unit thickness) a body's normal is undefined: no correction.
NORMAL_EPS = wp.constant(1.0e-12)


@wp.kernel
def reset_grid_bodies(grid_m: wp.array(dtype=wp.float32),
                      grid_mv: wp.array(dtype=wp.vec2),
                      grid_f: wp.array(dtype=wp.vec2),
                      grid_nhat: wp.array(dtype=wp.vec2)):
    """One thread per (body, node) slot (Step E: zero every nodal quantity)."""
    n = wp.tid()
    grid_m[n] = 0.0
    grid_mv[n] = wp.vec2(0.0, 0.0)
    grid_f[n] = wp.vec2(0.0, 0.0)
    grid_nhat[n] = wp.vec2(0.0, 0.0)


@wp.kernel
def p2g_bodies(x: wp.array(dtype=wp.vec2),
               v: wp.array(dtype=wp.vec2),
               mass: wp.array(dtype=wp.float32),
               vol0: wp.array(dtype=wp.float32),
               J: wp.array(dtype=wp.float32),
               sigma: wp.array(dtype=wp.mat33),
               lp: wp.array(dtype=wp.vec2),
               body: wp.array(dtype=wp.int32),
               dx: wp.float32,
               n_grid_x: wp.int32,
               n_nodes: wp.int32,
               grid_m: wp.array(dtype=wp.float32),
               grid_mv: wp.array(dtype=wp.vec2),
               grid_f: wp.array(dtype=wp.vec2),
               grid_nhat: wp.array(dtype=wp.vec2)):
    """Step A, items 2-7: scatter into the particle's own body slot the mass, momentum,
    internal force -V sigma grad(phi) and n_hat = sum m_p grad(phi) (points out of the body)."""
    p = wp.tid()
    inv_dx = 1.0 / dx
    xp = x[p]
    s = gimp_weights_gradients_2d(xp, dx, inv_dx, lp[p][0], lp[p][1])
    origin = gimp_stencil_origin(xp, inv_dx, lp[p])
    offset = body[p] * n_nodes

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
            wp.atomic_add(grid_mv, slot, w * mvp)
            wp.atomic_add(grid_f, slot, -Vp * (s2 * grad_w))
            wp.atomic_add(grid_nhat, slot, mp * grad_w)


@wp.kernel
def grid_update_contact(grid_m: wp.array(dtype=wp.float32),
                        grid_mv: wp.array(dtype=wp.vec2),
                        grid_f: wp.array(dtype=wp.vec2),
                        grid_nhat: wp.array(dtype=wp.vec2),
                        dt: wp.float32,
                        n_nodes: wp.int32,
                        n_bodies: wp.int32,
                        step: wp.int32,
                        grid_v_old: wp.array(dtype=wp.vec2),
                        grid_v_new: wp.array(dtype=wp.vec2),
                        contact_force: wp.array(dtype=wp.vec2)):
    """One thread per node; everything here is node-local.

    Per body: momentum update and trial velocity (items 9, 11); system mass and momentum
    (12-13). A contact node is one where more than one body has mass. There, each body's trial
    velocity is compared with the centre-of-mass velocity along the body's own outward normal
    n = +n_hat/|n_hat| (see the module header for the sign): alpha = (v_trial - v_cm) . n; contact (alpha >= 0) removes alpha n,
    release (alpha < 0) leaves it (items 14-18). Writes per-body grid_v_old (v^t) and grid_v_new
    (corrected). A body with no mass at the node gets zero velocity there.

    The momentum removed from body 0 at contact nodes, divided by dt, is summed into
    contact_force[step] (N per unit thickness): the contact force body 0 resists with.
    """
    n = wp.tid()

    # ----- Step A, items 9-13 -----
    m_sys = wp.float32(0.0)
    mv_sys = wp.vec2(0.0, 0.0)
    n_present = int(0)
    for b in range(n_bodies):
        k = b * n_nodes + n
        m = grid_m[k]
        if m > GRID_MASS_EPS:
            mv = grid_mv[k]
            mv_new = mv + dt * grid_f[k]
            grid_v_old[k] = mv / m
            grid_v_new[k] = mv_new / m          # trial velocity
            m_sys += m
            mv_sys += mv_new
            n_present += 1
        else:
            grid_v_old[k] = wp.vec2(0.0, 0.0)
            grid_v_new[k] = wp.vec2(0.0, 0.0)

    if n_present < 2:
        return

    # ----- Step B: contact node -----
    v_cm = mv_sys / m_sys
    for b in range(n_bodies):
        k = b * n_nodes + n
        m = grid_m[k]
        if m > GRID_MASS_EPS:
            nh = grid_nhat[k]
            nh_len = wp.length(nh)
            if nh_len > NORMAL_EPS:
                normal = nh / nh_len            # outward normal of body b
                v_trial = grid_v_new[k]
                a = wp.dot(v_trial - v_cm, normal)
                if a >= 0.0:                    # contact; a < 0 is release
                    grid_v_new[k] = v_trial - a * normal
                    if b == 0:
                        wp.atomic_add(contact_force, step, m * a * normal / dt)


@wp.kernel
def g2p_bodies(x: wp.array(dtype=wp.vec2),
               v: wp.array(dtype=wp.vec2),
               F: wp.array(dtype=wp.mat33),
               lp: wp.array(dtype=wp.vec2),
               body: wp.array(dtype=wp.int32),
               grid_v_old: wp.array(dtype=wp.vec2),
               grid_v_new: wp.array(dtype=wp.vec2),
               dx: wp.float32,
               n_grid_x: wp.int32,
               n_nodes: wp.int32,
               dt: wp.float32,
               alpha: wp.float32):
    """Steps C-D (items 20-23): warp_usl.g2p, reading only the particle's own body slot."""
    p = wp.tid()
    inv_dx = 1.0 / dx
    xp = x[p]
    s = gimp_weights_gradients_2d(xp, dx, inv_dx, lp[p][0], lp[p][1])
    origin = gimp_stencil_origin(xp, inv_dx, lp[p])
    offset = body[p] * n_nodes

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


def run_warp_contact_solver(mesh, particles, body_id, n_bodies, material, dtime, time, alpha,
                            vtk_output_dir, vtk_interval, lp0):
    """Explicit USL MPM of several elastic bodies with frictionless grid contact, on the device.

    mesh       — background grid (src.mesh2D.Mesh), square cells, origin at (0, 0). No walls and
                 no essential BCs; particle domains are clamped to [dx, L - dx] in both directions.
    particles  — seeded src.particle.ParticleSet (positions, velocities, mass, volume, F = I).
                 Its positions, velocities and deformation_gradient are overwritten with the
                 final state at the end of the run.
    body_id    — (n,) integer body of each particle, in [0, n_bodies).
    n_bodies   — number of bodies; per-body nodal fields hold n_bodies * n_nodes slots.
    material   — src.warp_hencky.ElasticMaterial (only lam and mu are used: neo-Hookean stress).
    lp0        — (n, 2) initial particle-domain half-widths.

    Output (VTK, energy overall and per body) happens at t = 0 and every `vtk_interval` steps,
    plus the last step. The contact force on body 0 is accumulated on the device every step.
    Returns a dict of results.
    """
    if not np.isclose(mesh.deltax, mesh.deltay):
        raise ValueError("cpGIMP needs square background cells")
    body_id = np.asarray(body_id, dtype=np.int32)
    if body_id.min() < 0 or body_id.max() >= n_bodies:
        raise ValueError("body_id must lie in [0, n_bodies)")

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

    # ----- upload once -----
    x = wp.array(particles.positions.astype(f32), dtype=wp.vec2)
    v = wp.array(particles.velocities.astype(f32), dtype=wp.vec2)
    mass = wp.array(particles.mass.astype(f32), dtype=wp.float32)
    vol0 = wp.array(particles.volume.astype(f32), dtype=wp.float32)
    body = wp.array(body_id, dtype=wp.int32)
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
    contact_force = wp.zeros(nsteps, dtype=wp.vec2)

    lam, mu = f32(material.lam), f32(material.mu)
    dt_f, dx_f, alpha_f = f32(dtime), f32(dx), f32(alpha)
    clamp = (f32(dx), f32(Lx - dx), f32(dx), f32(Ly - dx))

    def update_domain_and_stress():
        wp.launch(update_gimp_lp_2d, dim=n_p, inputs=[F, lp, lp0_d, x, *clamp])
        wp.launch(stress_update_neohookean, dim=n_p, inputs=[F, lam, mu, sigma, J, psi])

    update_domain_and_stress()

    mass_h = particles.mass
    vol0_h = particles.volume
    vtk_entries = []
    energy_times = []
    kinetic_b, elastic_b = [], []           # per output: (n_bodies,) arrays

    def output(step):
        t = step * dtime
        xh, vh = x.numpy(), v.numpy()
        psih = psi.numpy().astype(np.float64)
        ek_p = 0.5 * mass_h * np.sum(vh.astype(np.float64) ** 2, axis=1)
        ee_p = vol0_h * psih
        energy_times.append(t)
        kinetic_b.append(np.bincount(body_id, weights=ek_p, minlength=n_bodies))
        elastic_b.append(np.bincount(body_id, weights=ee_p, minlength=n_bodies))
        if vtk_output_dir is not None:
            fname = write_particles_vtp_contact(xh, vh, sigma.numpy(), J.numpy(), body_id,
                                                step, t, vtk_output_dir)
            vtk_entries.append((t, fname))

    output(0)
    wp.synchronize()
    t_start = _time.perf_counter()

    for step in range(nsteps):
        wp.launch(reset_grid_bodies, dim=n_slots, inputs=[grid_m, grid_mv, grid_f, grid_nhat])
        wp.launch(p2g_bodies, dim=n_p,
                  inputs=[x, v, mass, vol0, J, sigma, lp, body, dx_f, n_grid_x, n_nodes,
                          grid_m, grid_mv, grid_f, grid_nhat])
        wp.launch(grid_update_contact, dim=n_nodes,
                  inputs=[grid_m, grid_mv, grid_f, grid_nhat, dt_f, n_nodes, n_bodies, step,
                          grid_v_old, grid_v_new, contact_force])
        wp.launch(g2p_bodies, dim=n_p,
                  inputs=[x, v, F, lp, body, grid_v_old, grid_v_new, dx_f, n_grid_x, n_nodes,
                          dt_f, alpha_f])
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
        'kinetic_per_body':    kinetic_b,
        'elastic_per_body':    elastic_b,
        'total_per_body':      kinetic_b + elastic_b,
        'contact_times':       (np.arange(nsteps) + 1) * dtime,
        'contact_force':       contact_force.numpy().astype(np.float64),
        'nsteps':              nsteps,
        'wall_time':           wall_time,
        'J':                   J.numpy().astype(np.float64),
    }


# ---------------------------------------------------------------------------------------------
# Linear elastic bodies with their own materials (added 2026-12-08, stress_wave_collinear.py).
# Same contact step as run_warp_contact_solver; only the stress update and the output differ:
#
#   eps = sym(F) - I  (3x3, F33 = 1 so eps_zz = 0),   sigma = lam tr(eps) I + 2 mu eps,
#   psi = 1/2 sigma : eps,
#
# with lam and mu read per particle, so every body can have its own material. Geometrically
# linear: valid while rotations stay small.
# ---------------------------------------------------------------------------------------------


@wp.kernel
def stress_update_linear_elastic(F: wp.array(dtype=wp.mat33),
                                 lam: wp.array(dtype=wp.float32),
                                 mu: wp.array(dtype=wp.float32),
                                 sigma: wp.array(dtype=wp.mat33),
                                 J: wp.array(dtype=wp.float32),
                                 psi: wp.array(dtype=wp.float32)):
    """One thread per particle: small-strain plane-strain stress, J = det F, energy density."""
    p = wp.tid()
    Fp = F[p]
    I = wp.identity(n=3, dtype=wp.float32)
    eps = 0.5 * (Fp + wp.transpose(Fp)) - I
    s = lam[p] * wp.trace(eps) * I + 2.0 * mu[p] * eps
    sigma[p] = s
    J[p] = wp.determinant(Fp)
    psi[p] = 0.5 * wp.ddot(s, eps)


def run_warp_contact_solver_linear(mesh, particles, body_id, n_bodies, materials, dtime, time,
                                   alpha, vtk_output_dir, vtk_interval, lp0, fringe_value):
    """Explicit USL MPM of several linear elastic bodies, each with its own material, with
    frictionless grid contact, on the device.

    Arguments as run_warp_contact_solver, except:
    materials    — list of n_bodies src.warp_hencky.ElasticMaterial, one per body (only lam and
                   mu are used: small-strain plane-strain stress).
    fringe_value — in-plane principal stress difference per isochromatic fringe (Pa), for the
                   `fringe` field of the VTK output (src.vtk_export.write_particles_vtp_fringe).

    The run takes floor(time / dtime) steps. Output (VTK, energy overall and per body) happens at
    t = 0 and every `vtk_interval` steps, plus the last step. Returns a dict of results, including
    the final Cauchy stress 'sigma' (n, 3, 3).
    """
    if not np.isclose(mesh.deltax, mesh.deltay):
        raise ValueError("cpGIMP needs square background cells")
    body_id = np.asarray(body_id, dtype=np.int32)
    if body_id.min() < 0 or body_id.max() >= n_bodies:
        raise ValueError("body_id must lie in [0, n_bodies)")
    if len(materials) != n_bodies:
        raise ValueError("materials needs one entry per body")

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

    lam_b = np.array([m.lam for m in materials], dtype=np.float64)
    mu_b = np.array([m.mu for m in materials], dtype=np.float64)

    # ----- upload once -----
    x = wp.array(particles.positions.astype(f32), dtype=wp.vec2)
    v = wp.array(particles.velocities.astype(f32), dtype=wp.vec2)
    mass = wp.array(particles.mass.astype(f32), dtype=wp.float32)
    vol0 = wp.array(particles.volume.astype(f32), dtype=wp.float32)
    body = wp.array(body_id, dtype=wp.int32)
    lam = wp.array(lam_b[body_id].astype(f32), dtype=wp.float32)
    mu = wp.array(mu_b[body_id].astype(f32), dtype=wp.float32)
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
    contact_force = wp.zeros(nsteps, dtype=wp.vec2)

    dt_f, dx_f, alpha_f = f32(dtime), f32(dx), f32(alpha)
    clamp = (f32(dx), f32(Lx - dx), f32(dx), f32(Ly - dx))

    def update_domain_and_stress():
        wp.launch(update_gimp_lp_2d, dim=n_p, inputs=[F, lp, lp0_d, x, *clamp])
        wp.launch(stress_update_linear_elastic, dim=n_p, inputs=[F, lam, mu, sigma, J, psi])

    update_domain_and_stress()

    mass_h = particles.mass
    vol0_h = particles.volume
    vtk_entries = []
    energy_times = []
    kinetic_b, elastic_b = [], []           # per output: (n_bodies,) arrays

    def output(step):
        t = step * dtime
        xh, vh = x.numpy(), v.numpy()
        psih = psi.numpy().astype(np.float64)
        ek_p = 0.5 * mass_h * np.sum(vh.astype(np.float64) ** 2, axis=1)
        ee_p = vol0_h * psih
        energy_times.append(t)
        kinetic_b.append(np.bincount(body_id, weights=ek_p, minlength=n_bodies))
        elastic_b.append(np.bincount(body_id, weights=ee_p, minlength=n_bodies))
        if vtk_output_dir is not None:
            fname = write_particles_vtp_fringe(xh, sigma.numpy(), body_id, fringe_value,
                                               step, t, vtk_output_dir)
            vtk_entries.append((t, fname))

    output(0)
    wp.synchronize()
    t_start = _time.perf_counter()

    for step in range(nsteps):
        wp.launch(reset_grid_bodies, dim=n_slots, inputs=[grid_m, grid_mv, grid_f, grid_nhat])
        wp.launch(p2g_bodies, dim=n_p,
                  inputs=[x, v, mass, vol0, J, sigma, lp, body, dx_f, n_grid_x, n_nodes,
                          grid_m, grid_mv, grid_f, grid_nhat])
        wp.launch(grid_update_contact, dim=n_nodes,
                  inputs=[grid_m, grid_mv, grid_f, grid_nhat, dt_f, n_nodes, n_bodies, step,
                          grid_v_old, grid_v_new, contact_force])
        wp.launch(g2p_bodies, dim=n_p,
                  inputs=[x, v, F, lp, body, grid_v_old, grid_v_new, dx_f, n_grid_x, n_nodes,
                          dt_f, alpha_f])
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
        'kinetic_per_body':    kinetic_b,
        'elastic_per_body':    elastic_b,
        'total_per_body':      kinetic_b + elastic_b,
        'nsteps':              nsteps,
        'wall_time':           wall_time,
        'J':                   J.numpy().astype(np.float64),
        'sigma':               sigma.numpy().astype(np.float64),
    }
