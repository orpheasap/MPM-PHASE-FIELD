# Axisymmetric uGIMP basis for the Warp backbone (added 2026-12-13, sphere_indentation_axisym.py).
#
# Nairn & Guilkey, "Axisymmetric form of the generalized interpolation material point method",
# IJNME 2015 (DOI 10.1002/nme.4792), section 2.1, transcribed as written:
#
#   S_ip = S_r(xi_p, n_i) S_z(eta_p)                                        (16)
#   G_ip = ( (2/dr) dS_r(xi_p, n_i) S_z(eta_p),  (2/dr) S_r(xi_p, n_i) dS_z(eta_p) )   (22)
#   T_ip = S_planar(xi_p) S_z(eta_p) / r_p                                   (27)
#
# with xi = 2 (r - r_i) / dr, eta = 2 (z - z_i) / dz, n_i = r_i / dr and l_p the particle-domain
# half-width in these dimensionless units (l_p = 2 hp / dr for a physical half-width hp).
# S_r and dS_r are Eqs. (19) and (24); S_z, dS_z and S_planar are planar uGIMP (Eqs. 19 and 24
# without the 1/(2 n_i + xi_p) terms). When the particle domain crosses the axis (r_p < hp) it is
# truncated at r = 0 (Eqs. 20, 21, 25, 26, 28, 29): node n_i = -1 gets nothing, n_i = 0 and 1
# take the truncated values, the rest are unaffected.
#
# uGIMP only: the particle domain keeps its seeded size (no convection). The grid must have a node
# column on the axis (r = 0), square cells, and l_p <= 1 (domain at most one cell wide).
# The stencil is the same 3 x 3 node block as cpGIMP, starting at axisym_stencil_origin.
import warp as wp

# (Sr0, Sr1, Sr2, dSr0, dSr1, dSr2, Tr0, Tr1, Tr2, Sz0, Sz1, Sz2, dSz0, dSz1, dSz2)
# Node (i, j) of the stencil has  S = Sr_i Sz_j,  G = ((2/dx) dSr_i Sz_j, (2/dx) Sr_i dSz_j),
# T = Tr_i Sz_j  (Tr carries the 1/r_p, in 1/m).
vec15 = wp.types.vector(length=15, dtype=wp.float32)


@wp.func
def ugimp_planar_1d(xi: wp.float32, l: wp.float32):
    """Planar uGIMP weight and d/dxi-weight (Nairn & Guilkey Eqs. 19, 24 without the 1/(2n+xi)
    terms) of a node at dimensionless distance xi from the particle."""
    S = wp.float32(0.0)
    dS = wp.float32(0.0)
    if xi <= -2.0 - l or xi >= 2.0 + l:
        S = 0.0
        dS = 0.0
    elif xi < -2.0 + l:
        S = (2.0 + l + xi) * (2.0 + l + xi) / (8.0 * l)
        dS = (2.0 + l + xi) / (4.0 * l)
    elif xi < -l:
        S = (2.0 + xi) / 2.0
        dS = 0.5
    elif xi < l:
        S = ((4.0 - l) * l - xi * xi) / (4.0 * l)
        dS = -xi / (2.0 * l)
    elif xi < 2.0 - l:
        S = (2.0 - xi) / 2.0
        dS = -0.5
    else:
        S = (2.0 + l - xi) * (2.0 + l - xi) / (8.0 * l)
        dS = -(2.0 + l - xi) / (4.0 * l)
    return wp.vec2(S, dS)


@wp.func
def ugimp_axisym_r(xi: wp.float32, n: wp.int32, l: wp.float32, dr: wp.float32):
    """(S_r, dS_r, T_r) of node n_i = n for a particle at dimensionless distance xi
    (Nairn & Guilkey Eqs. 19-21, 24-29). T_r = S_planar / r_p in 1/m (times S_z gives T_ip)."""
    a = 2.0 * wp.float32(n) + xi           # 2 r_p / dr
    S = wp.float32(0.0)
    dS = wp.float32(0.0)
    T = wp.float32(0.0)
    if n < 0:
        return wp.vec3(0.0, 0.0, 0.0)
    if a < l and n <= 1:
        # particle domain crosses the axis: truncated at r = 0
        if n == 0:
            if xi >= 0.0:
                S = (3.0 - l - xi) / 3.0                         # Eq. (20)
                dS = -0.5                                        # Eq. (25)
                T = (4.0 / (l + xi) - 1.0) / dr                  # Eq. (28) / S_z
        else:
            if xi >= -2.0:
                S = (2.0 + l + xi) / 3.0                         # Eq. (21)
                dS = 0.5                                         # Eq. (26)
                T = 1.0 / dr                                     # Eq. (29) / S_z
        return wp.vec3(S, dS, T)

    if xi <= -2.0 - l or xi >= 2.0 + l:
        return wp.vec3(0.0, 0.0, 0.0)
    if xi < -2.0 + l:
        S = (2.0 + l + xi) * (2.0 + l + xi) / (8.0 * l) * (1.0 - (2.0 * (1.0 - l) + xi) / (3.0 * a))
        dS = (2.0 + l + xi) / (4.0 * l) * (1.0 - (2.0 - l + xi) / (2.0 * a))
    elif xi < -l:
        S = (2.0 + xi) / 2.0 + l * l / (6.0 * a)
        dS = 0.5
    elif xi < l:
        S = ((4.0 - l) * l - xi * xi) / (4.0 * l) + xi * (xi * xi - 3.0 * l * l) / (12.0 * l * a)
        dS = -xi / (2.0 * l) - (l * l - xi * xi) / (4.0 * l * a)
    elif xi < 2.0 - l:
        S = (2.0 - xi) / 2.0 - l * l / (6.0 * a)
        dS = -0.5
    else:
        S = (2.0 + l - xi) * (2.0 + l - xi) / (8.0 * l) * (1.0 + (2.0 * (1.0 - l) - xi) / (3.0 * a))
        dS = -(2.0 + l - xi) / (4.0 * l) * (1.0 + (2.0 - l - xi) / (2.0 * a))
    T = ugimp_planar_1d(xi, l)[0] / (0.5 * dr * a)               # Eq. (27) / S_z
    return wp.vec3(S, dS, T)


@wp.func
def axisym_stencil_origin(xp: wp.vec2, inv_dx: wp.float32, hp: wp.vec2):
    """Lower-left node (ir, iz) of the particle's 3x3 stencil; ir is clamped to the axis column
    (a truncated domain starts at r = 0, and int() rounds toward zero)."""
    ir = wp.max(wp.int32(0), wp.int32(wp.floor((xp[0] - hp[0]) * inv_dx)))
    iz = wp.int32(wp.floor((xp[1] - hp[1]) * inv_dx))
    return wp.vec2i(ir, iz)


@wp.func
def axisym_ugimp_stencil(xp: wp.vec2, dx: wp.float32, inv_dx: wp.float32, hp: wp.vec2):
    """S_r, dS_r, T_r, S_z, dS_z of the three stencil nodes in r and z (layout: vec15).
    hp: physical particle-domain half-widths (r, z)."""
    origin = axisym_stencil_origin(xp, inv_dx, hp)
    lr = 2.0 * hp[0] * inv_dx
    lz = 2.0 * hp[1] * inv_dx
    out = vec15()
    for k in range(3):
        nr = origin[0] + k
        xi = 2.0 * (xp[0] - wp.float32(nr) * dx) * inv_dx
        r = ugimp_axisym_r(xi, nr, lr, dx)
        out[k] = r[0]
        out[3 + k] = r[1]
        out[6 + k] = r[2]
        eta = 2.0 * (xp[1] - wp.float32(origin[1] + k) * dx) * inv_dx
        z = ugimp_planar_1d(eta, lz)
        out[9 + k] = z[0]
        out[12 + k] = z[1]
    return out
