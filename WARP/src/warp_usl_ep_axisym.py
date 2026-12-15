# Explicit axisymmetric (r-z) USL MPM on the GPU with a Johnson-Cook / Mie-Grueneisen
# elastoplastic material and frictionless grid contact against static rigid bodies
# (added 2026-12-15, taylor_impact/taylor_impact_ep_axisym.py).
#
# Masses, volumes and forces are per radian and the basis is axisymmetric uGIMP (domains held at
# their seeded size), as in warp_usl_contact_axisym. New here:
#
#   p2g_axisym_ep — p2g_axisym with the contact normal taken from the in-plane mass, ρA = m_p / r_p:
#                   n_hat = sum_p (m_p / r_p) G_ip. The per-radian mass m_p = ρ A r grows with r,
#                   so sum_p m_p G_ip tilts the normal of a flat surface toward the axis on the
#                   first node columns (56, 27, 14, 9 degrees at columns 0-3 of a flat plate), and
#                   frictionless contact then lets the striking body leak through near the axis.
#   grid_update_contact_axisym_ep — grid_update_contact_axisym for static rigid bodies without a
#                   roller, with the contact normal on the axis column forced to n_r = 0 (symmetry;
#                   a truncated support still tilts the in-plane-mass normal there).
#   grid_update_contact_axisym_ep_friction — the same with Coulomb friction (Bardenhagen et al.
#                   2001, friction_correction of warp_usl_contact_friction): mu_rigid against a
#                   rigid body, mu between deformable bodies; the energy the contact forces
#                   dissipate in a step (whole revolution, J) is summed on the device.
#   g2p_axisym_ep — the g2p_axisym update (FLIP/PIC blend, position, F with the hoop stretch) that
#                   also stores the full 3 x 3 velocity gradient
#                       L = [[L_rr, L_rz, 0], [L_zr, L_zz, 0], [0, 0, v_r / r]],
#                   v_r / r = sum_i v_ir T_ip, built from the grid velocity after the momentum
#                   update and the contact correction (USL: no re-mapping).
#   stress_update_jc_axisym — the elastoplastic stress update of the MUSL-EP algorithm (steps 24-31),
#                   in full 3 x 3 (the hoop direction is the third diagonal entry, not a plane-
#                   strain constraint), without damage and temperature (D = 0, T* = 0):
#       J = det F,  D = sym L,  F = R U (SVD, R = U_s V_s^T),
#       d = R^T D R,  d' = dev d,  eps_dot = sqrt(2/3 d' : d'),
#       s_trial = s + 2 G dt d',  q = sqrt(3/2 s_trial : s_trial),
#       sigma_f = [A + B eps_p^n] [1 + C ln max(eps_dot / eps_dot_0, 1)],
#       q > sigma_f:  d eps_p = (q - sigma_f) / (3 G),  s = (sigma_f / q) s_trial,
#       p_hat (mean stress, tension positive), with eta = rho / rho_0 = 1 / J, mu = eta - 1:
#           -p_hat = rho_0 c_0^2 mu [eta - Gamma_0 / 2 mu] / [eta - S_alpha mu]^2,
#       sigma = R (s + p_hat I) R^T.
#   The internal-energy term Gamma_0 e of the Mie-Grueneisen EOS is not carried, so the material
#   requires Gamma_0 = 0 (as for OFHC copper in Nguyen et al. 2023, Table 7.1).
#
# Kernel conventions: docs/parallel.md.
import time as _time

import numpy as np
import warp as wp

from .warp_gimp_axisym import axisym_stencil_origin, axisym_ugimp_stencil
from .warp_usl_contact import reset_grid_bodies
from .warp_usl_contact_axisym import TWO_PI, frictionless_correction
from .warp_usl_contact_friction import friction_correction
from .vtk_export import write_particles_vtp_axisym_ep


class JohnsonCookMaterial:
    """Johnson-Cook flow stress (no thermal softening) with a Mie-Grueneisen EOS (Gamma_0 = 0).

    rho (kg/m^3), E (Pa), nu; A, B (Pa), n, C, eps_dot_0 (1/s): sigma_f = [A + B eps_p^n]
    [1 + C ln max(eps_dot / eps_dot_0, 1)]; c0 (m/s), S_alpha, Gamma0: Mie-Grueneisen.
    wave_speed is the dilatational speed with the EOS bulk stiffness rho c0^2 (for the CFL).
    """

    def __init__(self, rho, E, nu, A, B, n, C, eps_dot_0, c0, S_alpha, Gamma0):
        if Gamma0 != 0.0:
            raise ValueError("the internal-energy term is not carried: Gamma0 must be 0")
        self.density = rho
        self.E, self.nu = E, nu
        self.G = E / (2.0 * (1.0 + nu))
        self.K = E / (3.0 * (1.0 - 2.0 * nu))
        self.A, self.B, self.n, self.C, self.eps_dot_0 = A, B, n, C, eps_dot_0
        self.c0, self.S_alpha, self.Gamma0 = c0, S_alpha, Gamma0
        self.K_eos = rho * c0 ** 2
        self.wave_speed = np.sqrt((self.K_eos + 4.0 * self.G / 3.0) / rho)


@wp.func
def mie_gruneisen_mean_stress(J: wp.float32, rho0_c0sq: wp.float32, s_alpha: wp.float32,
                              gamma0: wp.float32):
    """Mean stress p_hat (tension positive) of the Mie-Grueneisen EOS at eta = 1 / J, e = 0."""
    eta = 1.0 / J
    mu = eta - 1.0
    den = eta - s_alpha * mu
    return -rho0_c0sq * mu * (eta - 0.5 * gamma0 * mu) / (den * den)


@wp.func
def johnson_cook_flow_stress(eps_p: wp.float32, eps_dot: wp.float32, A: wp.float32,
                             B: wp.float32, n_h: wp.float32, C: wp.float32,
                             eps_dot_0: wp.float32):
    """Johnson-Cook flow stress without thermal softening; the rate term is never below 1."""
    rate = wp.max(eps_dot / eps_dot_0, 1.0)
    return (A + B * wp.pow(eps_p, n_h)) * (1.0 + C * wp.log(rate))


@wp.kernel
def p2g_axisym_ep(x: wp.array(dtype=wp.vec2),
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
    """One thread per particle: mass and n_hat = sum (m_p / r_p) G into the particle's own body
    slot; momentum and internal force (with the hoop term) only for deformable bodies."""
    p = wp.tid()
    inv_dx = 1.0 / dx
    xp = x[p]
    s = axisym_ugimp_stencil(xp, dx, inv_dx, hp[p])
    origin = axisym_stencil_origin(xp, inv_dx, hp[p])
    b = body[p]
    offset = b * n_nodes
    is_rigid = rigid[b] != 0

    mp = mass[p]
    m_area = mp / wp.max(xp[0], hp[p][0])          # in-plane mass, rho A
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
            wp.atomic_add(grid_nhat, slot, m_area * grad_w)
            if not is_rigid:
                wp.atomic_add(grid_mv, slot, w * mvp)
                fr = sp[0, 0] * grad_w[0] + sp[0, 1] * grad_w[1] + sp[2, 2] * t_w
                fz = sp[1, 0] * grad_w[0] + sp[1, 1] * grad_w[1]
                wp.atomic_add(grid_f, slot, -Vp * wp.vec2(fr, fz))


@wp.kernel
def grid_update_contact_axisym_ep(grid_m: wp.array(dtype=wp.float32),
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
                                  step: wp.int32,
                                  grid_v_old: wp.array(dtype=wp.vec2),
                                  grid_v_new: wp.array(dtype=wp.vec2),
                                  f_contact: wp.array(dtype=wp.float32)):
    """One thread per node: momentum update of the deformable bodies, frictionless contact against
    a static rigid body if one reaches the node (normal with n_r = 0 on the axis), else between
    deformable bodies; then v_r = 0 on the axis. Rigid slots get zero velocity."""
    n = wp.tid()
    ir = n % (n_grid_x + 1)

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
        if m > mass_eps:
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
        if ir == 0:
            nh_rigid = wp.vec2(0.0, nh_rigid[1])
        nh_len = wp.length(nh_rigid)
        if nh_len > normal_eps:
            normal = -nh_rigid / nh_len         # outward normal of the deformable body
            for b in range(n_bodies):
                k = b * n_nodes + n
                m = grid_m[k]
                if rigid[b] == 0 and m > mass_eps:
                    v_trial = grid_v_new[k]
                    v_corr = frictionless_correction(v_trial, wp.vec2(0.0, 0.0), normal)
                    grid_v_new[k] = v_corr
                    wp.atomic_add(f_contact, step, TWO_PI * m * (v_corr[1] - v_trial[1]) / dt)
    elif n_present >= 2:
        v_cm = mv_sys / m_sys
        for b in range(n_bodies):
            k = b * n_nodes + n
            m = grid_m[k]
            if rigid[b] == 0 and m > mass_eps:
                nh = grid_nhat[k]
                if ir == 0:
                    nh = wp.vec2(0.0, nh[1])
                nh_len = wp.length(nh)
                if nh_len > normal_eps:
                    grid_v_new[k] = frictionless_correction(grid_v_new[k], v_cm, nh / nh_len)

    if ir == 0:
        for b in range(n_bodies):
            k = b * n_nodes + n
            if rigid[b] == 0 and grid_m[k] > mass_eps:
                grid_v_new[k] = wp.vec2(0.0, grid_v_new[k][1])


@wp.kernel
def grid_update_contact_axisym_ep_friction(grid_m: wp.array(dtype=wp.float32),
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
                                           mu: wp.float32,
                                           mu_rigid: wp.float32,
                                           step: wp.int32,
                                           grid_v_old: wp.array(dtype=wp.vec2),
                                           grid_v_new: wp.array(dtype=wp.vec2),
                                           f_contact: wp.array(dtype=wp.float32),
                                           contact_work: wp.array(dtype=wp.float32)):
    """grid_update_contact_axisym_ep with Coulomb friction: mu_rigid against a static rigid body,
    mu between deformable bodies. The contact force (z, whole revolution) and the energy the
    contact forces dissipate, 2 pi sum m (v_trial - v) . v, are summed per step."""
    n = wp.tid()
    ir = n % (n_grid_x + 1)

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
        if m > mass_eps:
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
        if ir == 0:
            nh_rigid = wp.vec2(0.0, nh_rigid[1])
        nh_len = wp.length(nh_rigid)
        if nh_len > normal_eps:
            normal = -nh_rigid / nh_len         # outward normal of the deformable body
            for b in range(n_bodies):
                k = b * n_nodes + n
                m = grid_m[k]
                if rigid[b] == 0 and m > mass_eps:
                    v_trial = grid_v_new[k]
                    v_corr = friction_correction(v_trial, wp.vec2(0.0, 0.0), normal, mu_rigid)
                    if ir == 0:
                        v_corr = wp.vec2(0.0, v_corr[1])
                    grid_v_new[k] = v_corr
                    wp.atomic_add(f_contact, step, TWO_PI * m * (v_corr[1] - v_trial[1]) / dt)
                    wp.atomic_add(contact_work, step,
                                  TWO_PI * m * wp.dot(v_trial - v_corr, v_corr))
    elif n_present >= 2:
        v_cm = mv_sys / m_sys
        for b in range(n_bodies):
            k = b * n_nodes + n
            m = grid_m[k]
            if rigid[b] == 0 and m > mass_eps:
                nh = grid_nhat[k]
                if ir == 0:
                    nh = wp.vec2(0.0, nh[1])
                nh_len = wp.length(nh)
                if nh_len > normal_eps:
                    v_trial = grid_v_new[k]
                    v_corr = friction_correction(v_trial, v_cm, nh / nh_len, mu)
                    if ir == 0:
                        v_corr = wp.vec2(0.0, v_corr[1])
                    grid_v_new[k] = v_corr
                    wp.atomic_add(contact_work, step,
                                  TWO_PI * m * wp.dot(v_trial - v_corr, v_corr))

    if ir == 0:
        for b in range(n_bodies):
            k = b * n_nodes + n
            if rigid[b] == 0 and grid_m[k] > mass_eps:
                grid_v_new[k] = wp.vec2(0.0, grid_v_new[k][1])


@wp.kernel
def g2p_axisym_ep(x: wp.array(dtype=wp.vec2),
                  v: wp.array(dtype=wp.vec2),
                  F: wp.array(dtype=wp.mat33),
                  Lg: wp.array(dtype=wp.mat33),
                  hp: wp.array(dtype=wp.vec2),
                  body: wp.array(dtype=wp.int32),
                  rigid: wp.array(dtype=wp.int32),
                  grid_v_old: wp.array(dtype=wp.vec2),
                  grid_v_new: wp.array(dtype=wp.vec2),
                  dx: wp.float32,
                  n_grid_x: wp.int32,
                  n_nodes: wp.int32,
                  dt: wp.float32,
                  alpha: wp.float32):
    """One thread per particle: FLIP/PIC blend, position, F update with the hoop stretch, and the
    3 x 3 velocity gradient (hoop entry v_r / r). Rigid particles stay where they are."""
    p = wp.tid()
    b = body[p]
    if rigid[b] != 0:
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

    L3 = wp.mat33(L[0, 0], L[0, 1], 0.0,
                  L[1, 0], L[1, 1], 0.0,
                  0.0, 0.0, hoop)
    Lg[p] = L3
    F[p] = (wp.identity(n=3, dtype=wp.float32) + dt * L3) * F[p]


@wp.kernel
def stress_update_jc_axisym(F: wp.array(dtype=wp.mat33),
                            Lg: wp.array(dtype=wp.mat33),
                            body: wp.array(dtype=wp.int32),
                            rigid: wp.array(dtype=wp.int32),
                            vol0: wp.array(dtype=wp.float32),
                            dt: wp.float32,
                            G: wp.float32,
                            A: wp.float32,
                            B: wp.float32,
                            n_h: wp.float32,
                            C: wp.float32,
                            eps_dot_0: wp.float32,
                            rho0_c0sq: wp.float32,
                            s_alpha: wp.float32,
                            gamma0: wp.float32,
                            step: wp.int32,
                            s_dev: wp.array(dtype=wp.mat33),
                            eps_p: wp.array(dtype=wp.float32),
                            eps_dot: wp.array(dtype=wp.float32),
                            sigma: wp.array(dtype=wp.mat33),
                            J: wp.array(dtype=wp.float32),
                            w_plastic: wp.array(dtype=wp.float32)):
    """One thread per particle: hypoelastic J2 radial return on the rotation-free deviatoric
    stress with Johnson-Cook hardening, Mie-Grueneisen pressure, rotation back to Cauchy stress.
    The plastic work of the step (whole revolution, J) is summed into w_plastic[step]."""
    p = wp.tid()
    if rigid[body[p]] != 0:
        J[p] = 1.0
        return
    I3 = wp.identity(n=3, dtype=wp.float32)
    Fp = F[p]
    Jp = wp.determinant(Fp)
    J[p] = Jp

    L = Lg[p]
    Dr = 0.5 * (L + wp.transpose(L))
    U, sv, V = wp.svd3(Fp)
    R = U * wp.transpose(V)

    d = wp.transpose(R) * Dr * R
    dd = d - (wp.trace(d) / 3.0) * I3
    rate = wp.sqrt(2.0 / 3.0 * wp.ddot(dd, dd))
    eps_dot[p] = rate

    s_trial = s_dev[p] + (2.0 * G * dt) * dd
    q = wp.sqrt(1.5 * wp.ddot(s_trial, s_trial))
    ep = eps_p[p]
    sf = johnson_cook_flow_stress(ep, rate, A, B, n_h, C, eps_dot_0)

    s_new = s_trial
    if q > sf:
        dep = (q - sf) / (3.0 * G)
        s_new = (sf / q) * s_trial
        eps_p[p] = ep + dep
        wp.atomic_add(w_plastic, step, TWO_PI * vol0[p] * Jp * sf * dep)
    s_dev[p] = s_new

    p_hat = mie_gruneisen_mean_stress(Jp, rho0_c0sq, s_alpha, gamma0)
    sigma[p] = R * (s_new + p_hat * I3) * wp.transpose(R)


def run_warp_axisym_ep_solver(mesh, particles, body_id, n_bodies, rigid, material, dtime, time,
                              alpha, lp0, vtk_output_dir, vtk_interval):
    """Explicit axisymmetric USL MPM of Johnson-Cook elastoplastic bodies striking static rigid
    bodies, with frictionless grid contact, on the device. Arguments and result: see
    _run_axisym_ep (the result's 'contact_work' is all zero)."""
    return _run_axisym_ep(mesh, particles, body_id, n_bodies, rigid, material, dtime, time,
                          alpha, lp0, vtk_output_dir, vtk_interval, friction=None)


def run_warp_axisym_ep_solver_friction(mesh, particles, body_id, n_bodies, rigid, material, mu,
                                       mu_rigid, dtime, time, alpha, lp0, vtk_output_dir,
                                       vtk_interval):
    """As run_warp_axisym_ep_solver, with Coulomb friction: mu_rigid against the static rigid
    bodies, mu between deformable bodies. The result's 'contact_work' is the energy the contact
    forces dissipate in each step (whole revolution, J)."""
    return _run_axisym_ep(mesh, particles, body_id, n_bodies, rigid, material, dtime, time,
                          alpha, lp0, vtk_output_dir, vtk_interval, friction=(mu, mu_rigid))


def _run_axisym_ep(mesh, particles, body_id, n_bodies, rigid, material, dtime, time, alpha, lp0,
                   vtk_output_dir, vtk_interval, friction):
    """Explicit axisymmetric USL MPM of Johnson-Cook elastoplastic bodies striking static rigid
    bodies, with grid contact, on the device.

    mesh       — background grid (src.mesh2D.Mesh) in (r, z), square cells, origin at (0, 0):
                 node column 0 is the axis. Particles must stay at least one cell (plus their
                 half-width) inside the other three edges.
    particles  — seeded src.particle.ParticleSet in (r, z): positions, velocities, mass and
                 volume PER RADIAN (m_p = rho A_p r_p, V_p = A_p r_p), F = I. A rigid body's
                 particle mass only weights its normal. Positions, velocities and
                 deformation_gradient are overwritten with the final state at the end.
    body_id    — (n,) integer body of each particle, in [0, n_bodies).
    rigid      — (n_bodies,) bool: which bodies are rigid (static).
    material   — JohnsonCookMaterial, shared by every deformable body.
    lp0        — (n, 2) particle-domain half-widths (r, z), held fixed (uGIMP).
    alpha      — FLIP fraction of the FLIP/PIC blend (1: pure FLIP).
    friction   — None: frictionless contact; (mu, mu_rigid): Coulomb friction between deformable
                 bodies and against the rigid bodies.

    The run takes floor(time / dtime) steps. Output (VTK if vtk_output_dir is not None, and the
    kinetic energy) happens at t = 0, every `vtk_interval` steps and at the last step. Returns a
    dict with the per-step histories 't' (end of step), 'f_contact' (z force on the deformable
    bodies over the full revolution, N), 'w_plastic' (plastic work of the step, J) and
    'contact_work' (energy dissipated by the contact forces in the step, J); the
    sampled 'energy_times' and 'kinetic' (J); the final 'sigma' (n, 3, 3; [2, 2] = hoop),
    'eps_p', 'eps_dot', 'J', 'F' (n, 3, 3); 'vtk_entries', 'nsteps' and 'wall_time'.
    """
    if not np.isclose(mesh.deltax, mesh.deltay):
        raise ValueError("axisymmetric uGIMP needs square background cells")
    body_id = np.asarray(body_id, dtype=np.int32)
    if body_id.min() < 0 or body_id.max() >= n_bodies:
        raise ValueError("body_id must lie in [0, n_bodies)")
    rigid = np.asarray(rigid, dtype=bool)
    if rigid.shape != (n_bodies,):
        raise ValueError("rigid needs one entry per body")
    lp0 = np.asarray(lp0, dtype=np.float64)
    if np.any(lp0 > 0.5 * mesh.deltax + 1e-15):
        raise ValueError("uGIMP formulas need particle domains at most one cell wide")
    if np.any(particles.positions[:, 0] < 0.0):
        raise ValueError("particles must lie at r >= 0")

    dx = float(mesh.deltax)
    n_grid_x = mesh.numx
    n_nodes = (n_grid_x + 1) * (mesh.numy + 1)
    n_slots = n_bodies * n_nodes
    n_p = particles.count
    nsteps = int(np.floor(time / dtime))
    deformable = ~rigid[body_id]

    f32 = np.float32
    F0 = np.zeros((n_p, 3, 3), f32)
    F0[:, 0, 0] = particles.deformation_gradient[:, 0]
    F0[:, 0, 1] = particles.deformation_gradient[:, 1]
    F0[:, 1, 0] = particles.deformation_gradient[:, 2]
    F0[:, 1, 1] = particles.deformation_gradient[:, 3]
    F0[:, 2, 2] = 1.0

    rho_ref = material.density
    mass_eps = f32(1.0e-6 * rho_ref * dx ** 3)
    normal_eps = f32(1.0e-6 * rho_ref * dx)          # |n_hat| ~ rho A / dx ~ rho dx

    # ----- upload once -----
    x = wp.array(particles.positions.astype(f32), dtype=wp.vec2)
    v = wp.array(particles.velocities.astype(f32), dtype=wp.vec2)
    mass = wp.array(particles.mass.astype(f32), dtype=wp.float32)
    vol0 = wp.array(particles.volume.astype(f32), dtype=wp.float32)
    body = wp.array(body_id, dtype=wp.int32)
    rigid_d = wp.array(rigid.astype(np.int32), dtype=wp.int32)
    F = wp.array(F0, dtype=wp.mat33)
    Lg = wp.zeros(n_p, dtype=wp.mat33)
    hp = wp.array(lp0.astype(f32), dtype=wp.vec2)
    sigma = wp.zeros(n_p, dtype=wp.mat33)
    s_dev = wp.zeros(n_p, dtype=wp.mat33)
    eps_p = wp.zeros(n_p, dtype=wp.float32)
    eps_dot = wp.zeros(n_p, dtype=wp.float32)
    J = wp.array(np.ones(n_p, f32), dtype=wp.float32)

    grid_m = wp.zeros(n_slots, dtype=wp.float32)
    grid_mv = wp.zeros(n_slots, dtype=wp.vec2)
    grid_f = wp.zeros(n_slots, dtype=wp.vec2)
    grid_nhat = wp.zeros(n_slots, dtype=wp.vec2)
    grid_v_old = wp.zeros(n_slots, dtype=wp.vec2)
    grid_v_new = wp.zeros(n_slots, dtype=wp.vec2)
    f_contact = wp.zeros(max(nsteps, 1), dtype=wp.float32)
    contact_work = wp.zeros(max(nsteps, 1), dtype=wp.float32)
    w_plastic = wp.zeros(max(nsteps, 1), dtype=wp.float32)

    dt_f, dx_f, alpha_f = f32(dtime), f32(dx), f32(alpha)
    mat_args = [f32(material.G), f32(material.A), f32(material.B), f32(material.n),
                f32(material.C), f32(material.eps_dot_0), f32(material.K_eos),
                f32(material.S_alpha), f32(material.Gamma0)]
    m_def = particles.mass * deformable

    vtk_entries, energy_times, kinetic = [], [], []

    def output(step):
        t = step * dtime
        vh = v.numpy().astype(np.float64)
        energy_times.append(t)
        kinetic.append(np.pi * np.sum(m_def * np.sum(vh * vh, axis=1)))   # 2 pi * 1/2 m v^2
        if vtk_output_dir is None:
            return
        fname = write_particles_vtp_axisym_ep(x.numpy(), vh, sigma.numpy(), eps_p.numpy(),
                                              J.numpy(), body_id, step, t, vtk_output_dir)
        vtk_entries.append((t, fname))

    output(0)
    wp.synchronize()
    t_start = _time.perf_counter()

    for step in range(nsteps):
        wp.launch(reset_grid_bodies, dim=n_slots, inputs=[grid_m, grid_mv, grid_f, grid_nhat])
        wp.launch(p2g_axisym_ep, dim=n_p,
                  inputs=[x, v, mass, vol0, J, sigma, hp, body, rigid_d, dx_f, n_grid_x, n_nodes,
                          grid_m, grid_mv, grid_f, grid_nhat])
        if friction is None:
            wp.launch(grid_update_contact_axisym_ep, dim=n_nodes,
                      inputs=[grid_m, grid_mv, grid_f, grid_nhat, rigid_d, dt_f, n_grid_x,
                              n_nodes, n_bodies, mass_eps, normal_eps, step, grid_v_old,
                              grid_v_new, f_contact])
        else:
            wp.launch(grid_update_contact_axisym_ep_friction, dim=n_nodes,
                      inputs=[grid_m, grid_mv, grid_f, grid_nhat, rigid_d, dt_f, n_grid_x,
                              n_nodes, n_bodies, mass_eps, normal_eps, f32(friction[0]),
                              f32(friction[1]), step, grid_v_old, grid_v_new, f_contact,
                              contact_work])
        wp.launch(g2p_axisym_ep, dim=n_p,
                  inputs=[x, v, F, Lg, hp, body, rigid_d, grid_v_old, grid_v_new, dx_f, n_grid_x,
                          n_nodes, dt_f, alpha_f])
        wp.launch(stress_update_jc_axisym, dim=n_p,
                  inputs=[F, Lg, body, rigid_d, vol0, dt_f, *mat_args, step,
                          s_dev, eps_p, eps_dot, sigma, J, w_plastic])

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
        't':            (np.arange(nsteps) + 1) * dtime,
        'f_contact':    f_contact.numpy()[:nsteps].astype(np.float64),
        'w_plastic':    w_plastic.numpy()[:nsteps].astype(np.float64),
        'contact_work': contact_work.numpy()[:nsteps].astype(np.float64),
        'energy_times': np.array(energy_times),
        'kinetic':      np.array(kinetic),
        'vtk_entries':  vtk_entries,
        'nsteps':       nsteps,
        'wall_time':    wall_time,
        'sigma':        sigma.numpy().astype(np.float64),
        'eps_p':        eps_p.numpy().astype(np.float64),
        'eps_dot':      eps_dot.numpy().astype(np.float64),
        'J':            J.numpy().astype(np.float64),
        'F':            Fh.astype(np.float64),
    }
