# %%
# =============================================================================
#  Pre-notched plate  --  Explicit USL-MPM with the ANISOTROPIC TWO-FIELD
#  phase-field fracture model for 3D-printed layered materials.
#
#  uGIMP counterpart of `Yvonnet_plate.py`.  Same physics, same solver, same
#  section ordering and printed output -- the two files are meant to be read
#  side by side -- but this one hard-codes three different choices:
#
#    * the uGIMP basis and the nine-cell connectivity in ALL THREE loops
#      (particle-to-grid, damage residual assembly, grid-to-particle), so the
#      lumped pseudo-mass is built from exactly the node set that the residuals
#      it normalises are assembled on;
#    * a PADDED background grid -- a ring of empty cells all round the plate --
#      so a particle domain near a loaded surface always lands on nodes that
#      exist instead of quietly depositing weight off the end of the grid;
#    * a FOUR-ROW pre-notch instead of two, because the wider uGIMP support
#      bridges a two-row notch once particles convect, which would let the crack
#      faces exchange momentum and diffuse damage across a free surface.
#
#  The particle domain half-widths are set once at seeding from the cell size
#  and the particles-per-cell count and are never convected with the deformation
#  gradient: this is uGIMP, not cpGIMP.
#
#  Output goes to its own directory and its own checkpoint, so re-running the
#  hat-basis driver -- which clears `vtk_output_Yvonnet` on startup -- cannot
#  destroy these results.  `resume_Yvonnet_gimp.py` continues from that
#  checkpoint.
#
#  Two damage fields are carried per material point:
#    * d(x)      -- BULK layer damage        (isotropic, AT2 crack density)
#    * alpha(x)  -- interfacial MICRO damage  (anisotropic, oriented by layers)
#
#  Constitutive law (Sec. 3-4 of the .tex):
#      sigma   = g(d) * C_a(alpha, theta) : eps ,      g(d) = (1 - d)^2
#      C_a(alpha,theta) = T_sig(theta) C'(alpha) T_sig(theta)^T          (eq. 33)
#      C'(alpha)_ij     = a1_ij + a2_ij (1 - alpha)^2                    (eq. 7.8)
#      dC_a/dalpha      = -2(1-alpha) T_sig A2 T_sig^T                   (eq. 34)
#      omega_a(theta)   = I + xi * P_a ,  P_a = e1' (x) e1'              (eq. 41)
#
#  Two dissipative micro-forces (eta_d dot d, eta_alpha dot alpha) turn the two
#  elliptic stationarity conditions into parabolic Allen-Cahn evolutions marched
#  by explicit forward Euler on lumped pseudo-masses (Sec. 6):
#      d_I^{t+dt}     = d_I    - dt/(eta_d     m_I) F_I^d
#      alpha_I^{t+dt} = alpha_I- dt/(eta_alpha m_I) F_I^alpha
#
#  *** UNITS: SI throughout -> m, N, Pa, kg, s. ***
# =============================================================================
# --- Case-folder bootstrap (docs/adr/0003): put the sub-project root on sys.path so `src` imports,
#     and make this case folder the working directory so outputs land here from wherever it is run.
import os, sys
_CASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_CASE_DIR))
os.chdir(_CASE_DIR)
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
# ---------------------------------------------------------------------------------------------------

import os
import numpy as np
import matplotlib.pyplot as plt
import shutil

from src.mesh2D import Mesh
from src.particle import ParticleSet
from src.lagrange_basis import lagrange_basis_Q4
from src.quadrature import gauss_2D
from src.solver_utilities import (
    NodeState, get_gimp2d_shape, build_particle_element_map, build_gimp_element_map,
)
from src.vtk_export import write_pvd, write_particles_vtp_aniso
from src.yvonnet_model import DEFAULT_PARAMS, build_padded_model


np.set_printoptions(precision=4, suppress=True)


def print_section(title):
    divider = "=" * 70
    print(f"\n{divider}\n{title}\n{divider}")


# =============================================================================
#  All physical inputs live in one place (src/yvonnet_model.DEFAULT_PARAMS),
#  extended here with the four inputs the uGIMP basis needs: the number of
#  particles per cell, both particle domain half-widths and the pad width.
#  This exact dict is written into the checkpoint so resume_Yvonnet_gimp.py can
#  rebuild an identical material model, grid AND basis without redefining
#  anything.  build_model() ignores the extra keys.
# =============================================================================
params = dict(DEFAULT_PARAMS)
params['ppc']       = 1                      # particles per cell, one per cell
params['lpx']       = params['hx'] / 2.0     # particle domain half-width in x
params['lpy']       = params['hy'] / 2.0     # particle domain half-width in y
params['pad_cells'] = 2                      # ring of empty cells round the plate

E, nu, rho             = params['E'], params['nu'], params['rho']
theta_deg, xi          = params['theta_deg'], params['xi']
gc_d, gc_alpha         = params['gc_d'], params['gc_alpha']
Lx, Ly, hx, hy         = params['Lx'], params['Ly'], params['hx'], params['hy']
ell_d, ell_alpha       = params['ell_d'], params['ell_alpha']
sigma, notch_length    = params['sigma'], params['notch_length']
CFL                    = params['CFL']
ppc                    = params['ppc']
lpx, lpy               = params['lpx'], params['lpy']
pad_cells              = params['pad_cells']

model    = build_padded_model(params)
material = model['material']
C_aniso  = model['C_aniso']
M2       = model['M2']
omega_a  = model['omega_a']
mesh     = model['mesh']
numx, numy, h_e = model['numx'], model['numy'], model['h_e']       # PADDED grid
plate_numx      = model['plate_numx']                              # PLATE only
plate_numy      = model['plate_numy']
plate_origin    = model['plate_origin']

print_section("Material Properties (SI)")
print(f"E = {E:.4g} Pa,  nu = {nu},  rho = {rho:.4g} kg/m^3")
print("Isotropic plane-stress elasticity matrix [Pa]:")
print(material.elasticity_matrix)

print_section("Anisotropic Layer Model")
print(f"Layer angle theta = {theta_deg} deg,  anisotropy penalty xi = {xi}")
print("C_a(alpha=0, theta) [Pa]  (should equal isotropic plane-stress matrix):")
print(C_aniso(0.0))
print(f"Max |C_a(0)-C_iso| = {np.max(np.abs(C_aniso(0.0)-material.elasticity_matrix)):.3e} Pa")
print("C_a(alpha=1, theta) [Pa]  (interphase fully debonded):")
print(C_aniso(1.0))
print("omega_a(theta):")
print(omega_a)
print(f"lambda_max(omega_a) = 1 + xi = {1.0 + xi:.1f}")

print_section("Fracture Properties (SI)")
print(f"gc_d     = {gc_d:.4g} N/m   (bulk layer)")
print(f"gc_alpha = {gc_alpha:.4g} N/m   (interface)")

print_section("Background Grid (SI)  -- padded")
print(f"Plate:    {Lx} x {Ly} m,  cells {plate_numx} x {plate_numy}")
print(f"Pad:      {pad_cells} cells on all four sides")
print(f"Grid:     {numx} x {numy} cells,  h = {hx:.4g} m")
print(f"Plate origin in grid coordinates: {plate_origin}")
print(f"Nodes:    {mesh.nodeCount},  Elements: {mesh.elemCount}")
print(f"ell_d = ell_alpha = {ell_d:.4g} m")

print_section("uGIMP Basis")
print(f"Particles per cell: {ppc}")
print(f"Particle domain half-widths: lpx = {lpx:.4g} m,  lpy = {lpy:.4g} m")
print(f"Support half-width: {(hx + lpx)/hx:.2f} cells in x,  {(hy + lpy)/hy:.2f} cells in y")
print("Fixed at the seeded value for the whole run (uGIMP, not cpGIMP).")


# =============================================================================
#  Particle initialisation  (1 particle per background cell)
#  Seeded over the PLATE extent with the PLATE cell counts, then translated by
#  the plate origin so that reference positions and volumes are recorded in
#  grid coordinates.
# =============================================================================
noX, noY, ngp = plate_numx, plate_numy, ppc
W, Q  = gauss_2D(ngp)
pmesh = Mesh(Lx, Ly, noX, noY)
pCount_max = noX * noY * len(W)

all_pos  = np.zeros((pCount_max, 2))
all_vol  = np.zeros(pCount_max)
all_mass = np.zeros(pCount_max)

pid = 0
for e in range(pmesh.elemCount):
    sctr = pmesh.element[e, :]
    pts  = pmesh.node[sctr, :]
    for q in range(len(W)):
        N, dNdxi = lagrange_basis_Q4(Q[q, :])
        J0    = dNdxi.T @ pts
        detJ0 = np.linalg.det(J0)
        a     = W[q] * detJ0
        all_pos[pid, :] = N.T @ pts
        all_vol[pid]    = a
        all_mass[pid]   = a * rho
        pid += 1


# ----- Pre-notch: remove FOUR plate rows straddling y = Ly/2, x in [0, notch] --
#  Four rows leave the nearest surviving particles two and a half cells either
#  side of the crack line, so their uGIMP supports end a full cell short of each
#  other.  Two rows would let the supports touch and, under convection, bridge.
notch_rows   = 4
notch_row_lo = plate_numy // 2 - notch_rows // 2
notch_row_hi = notch_row_lo + notch_rows - 1

def _in_notch(x, y):
    iy = int(np.floor(y / hy))
    return (x <= notch_length) and (notch_row_lo <= iy <= notch_row_hi)

keep = np.array([not _in_notch(all_pos[p, 0], all_pos[p, 1])
                 for p in range(pCount_max)], dtype=bool)
n_removed = int(np.sum(~keep))

print_section("Notch")
print(f"Crack line:  y = {Ly/2:.4g} m  (plate rows iy in "
      f"{{{notch_row_lo}..{notch_row_hi}}}, {notch_rows} rows)")
print(f"Notch span:  x in [0, {notch_length}] m")
print(f"Removed:     {n_removed} particles")


# ----- Build ParticleSet -----
#  Positions are translated into grid coordinates BEFORE set_initial_state(),
#  so the reference configuration is recorded on the padded grid.
pCount = int(np.sum(keep))
particles = ParticleSet(pCount)
particles.positions[:]            = all_pos[keep] + plate_origin
particles.volume[:]               = all_vol[keep]
particles.mass[:]                 = all_mass[keep]
particles.deformation_gradient[:] = np.tile([1.0, 0.0, 0.0, 1.0], (pCount, 1))
particles.set_initial_state()

# Field state:  particles.phase  holds the BULK damage d,
#               particles.history holds H (bulk driving energy, max 1/2 eps:C_a:eps),
#               local array alpha_p holds the interfacial damage alpha.
particles.phase[:]   = 0.0
particles.history[:] = 0.0
alpha_p = np.zeros(pCount)        # interfacial micro damage alpha in [0,1]

print_section("Particle Initialization")
print(f"Active particles: {pCount}  (of {pCount_max} before notch)")
print(f"Total mass:       {np.sum(particles.mass):.6e} kg")


# =============================================================================
#  Neumann BCs -- symmetric tension sigma on top and bottom edges  (SI)
#  Detected in PLATE-local coordinates: the outermost plate rows carry the load,
#  not the outermost grid rows, which are empty pad.
# =============================================================================
neumann_traction_y = np.zeros(pCount)

for p in range(pCount):
    iy = int(np.floor((particles.positions[p, 1] - plate_origin[1]) / hy))
    iy = max(0, min(iy, plate_numy - 1))
    if iy == plate_numy - 1:    # top row -> +y traction
        particles.neumann_particles[p] = True
        neumann_traction_y[p]          =  sigma / hy
    elif iy == 0:               # bottom row -> -y traction
        particles.neumann_particles[p] = True
        neumann_traction_y[p]          = -sigma / hy

print_section("Boundary Conditions")
print(f"sigma = {sigma:.4g} Pa  -- no Dirichlet constraints")
print(f"Top particles (up): {int(np.sum(neumann_traction_y > 0))},  "
      f"bottom (dn): {int(np.sum(neumann_traction_y < 0))}")


# ----- Element-Particle mapping + nine-cell uGIMP connectivity -----
#  The grid is Eulerian, so the connectivity is built once here and reused by
#  all three loops.  Using the same node set in each is what makes the lumped
#  pseudo-mass match the residuals it normalises.
particles.pElems, particles.mpoints = build_particle_element_map(particles.positions, mesh)
gimp_emap  = build_gimp_element_map(mesh)
node_state = NodeState(mesh.nodeCount)


# =============================================================================
#  Solver parameters -- three explicit stability limits (Sec. 7 of the .tex)
#  (all derived quantities come from build_padded_model(); padding changes the
#  grid extent and nothing else, so these are identical to Yvonnet_plate.py's)
# =============================================================================
C_max         = model['C_max']
c_d           = model['c_d']
dt_u          = model['dt_u']
eta_d         = model['eta_d']
eta_alpha     = model['eta_alpha']
dt_d_crit     = model['dt_d_crit']
dt_alpha_crit = model['dt_alpha_crit']
dtime         = model['dtime']

nsteps = 100
tfinal = dtime * nsteps

print_section("Solver Parameters (three-way CFL)")
print(f"C_max (max eig C_a(0)):    {C_max:.4e} Pa")
print(f"Wave speed c_d:            {c_d:.4e} m/s")
print(f"(1) elastodynamic  dt_u        = {dt_u:.4e} s")
print(f"(2) bulk-damage    dt_d_crit   = {dt_d_crit:.4e} s")
print(f"(3) interfacial    dt_alpha_crit = {dt_alpha_crit:.4e} s")
print(f"eta_d     = {eta_d:.4e} Pa*s")
print(f"eta_alpha = {eta_alpha:.4e} Pa*s   (shared viscosity; ratio eta_alpha/eta_d = {eta_alpha/eta_d:.3f})")
print(f"Ordering: dt_alpha_crit < dt_d_crit = dt_u ?  {dt_alpha_crit < dt_d_crit and np.isclose(dt_d_crit, dt_u)}")
print(f"dtime (SF = {CFL}):         {dtime:.4e} s")
print(f"Total time:                {tfinal:.4e} s,  steps = {nsteps}")

shutil.rmtree('results/vtk_output_Yvonnet_gimp', ignore_errors=True)


# %%
# =============================================================================
#  Main explicit USL-MPM loop with two phase fields  (Algorithm 1 of the .tex)
# =============================================================================
tol         = 1e-24            # zero-mass guard [kg]
tol_pm      = 1e-30            # zero pseudo-mass guard [m^2]
vtk_dir     = 'results/vtk_output_Yvonnet_gimp'
vtk_interval = 50

ta, ka, sa, dda, aa = [], [], [], [], []   # time, kinetic, strain, max d, max alpha
vtk_entries = []
I_mat       = np.eye(2)
mpoints     = particles.mpoints
t           = 0.0

# Extra grid arrays for the interfacial field (bulk field reuses node_state.phase
# and node_state.damage_force; the shared pseudo-mass m_I = sum_p N_I V0).
alpha_grid = np.zeros(mesh.nodeCount)   # grid interfacial field alpha_I
alpha_num  = np.zeros(mesh.nodeCount)   # sum_p N_I V0 alpha_p
F_alpha    = np.zeros(mesh.nodeCount)   # interfacial nodal force F_I^alpha

for istep in range(nsteps):
    node_state.reset()
    alpha_grid.fill(0.0)
    alpha_num.fill(0.0)
    F_alpha.fill(0.0)

    # --- P2G: momentum + both damage projections -------------------------------
    for e in range(mesh.elemCount):
        esctr = gimp_emap[e]
        for pid in mpoints[e]:
            stress = particles.stress[pid]          # degraded Cauchy stress g(d) sigma_0
            d_p    = particles.phase[pid]
            a_p    = alpha_p[pid]
            V0     = particles.initial_volume[pid]
            for idn in esctr:
                dx      = particles.positions[pid] - mesh.node[idn]
                N, dNdx = get_gimp2d_shape(dx, hx, hy, lpx, lpy)
                if N == 0.0:
                    continue

                node_state.mass[idn]              += N * particles.mass[pid]
                node_state.momentum[idn]          += N * particles.mass[pid] * particles.velocities[pid]
                node_state.internal_force[idn, 0] -= particles.volume[pid] * (stress[0]*dNdx[0] + stress[2]*dNdx[1])
                node_state.internal_force[idn, 1] -= particles.volume[pid] * (stress[2]*dNdx[0] + stress[1]*dNdx[1])
                if particles.neumann_particles[pid]:
                    node_state.external_force[idn, 1] += neumann_traction_y[pid] * N * particles.volume[pid]

                # Shared pseudo-mass m_I = sum_p N_I V0  and mass-weighted fields
                node_state.pseudo_mass[idn] += N * V0
                node_state.phase_num[idn]   += N * V0 * d_p     # bulk d numerator
                alpha_num[idn]              += N * V0 * a_p      # interfacial alpha numerator

    # --- Grid damage fields:  field_I = (sum_p N_I V0 field_p) / m_I ------------
    has_pm = node_state.pseudo_mass > tol_pm
    node_state.phase[has_pm] = node_state.phase_num[has_pm] / node_state.pseudo_mass[has_pm]
    alpha_grid[has_pm]       = alpha_num[has_pm]      / node_state.pseudo_mass[has_pm]

    # --- Assemble both damage residuals F_I^d, F_I^alpha  (need grid gradients) -
    for e in range(mesh.elemCount):
        esctr = gimp_emap[e]
        for pid in mpoints[e]:
            V0    = particles.initial_volume[pid]
            d_p   = particles.phase[pid]
            H_p   = particles.history[pid]
            eps_p = particles.strain[pid]           # Voigt [exx, eyy, gxy]

            # grid gradients of d and alpha at the particle
            grad_d = np.zeros(2)
            grad_a = np.zeros(2)
            shp = []
            for idn in esctr:
                dx      = particles.positions[pid] - mesh.node[idn]
                N, dNdx = get_gimp2d_shape(dx, hx, hy, lpx, lpy)
                if N == 0.0:
                    continue
                grad_d += dNdx * node_state.phase[idn]
                grad_a += dNdx * alpha_grid[idn]
                shp.append((idn, N, dNdx))

            # Interfacial driving energy  G^alpha = (1-alpha) g(d) eps:M2:eps  (eq. 39)
            g_d      = (1.0 - d_p) ** 2                       # g(d)
            G_alpha  = (1.0 - alpha_p[pid]) * g_d * float(eps_p @ (M2 @ eps_p))

            # anisotropic flux omega_a . grad(alpha)
            omega_grad_a = omega_a @ grad_a

            for idn, N, dNdx in shp:
                # Bulk d residual (AT2):  (gc_d/ell_d) d N + gc_d ell_d (dN.grad d)
                #                          - 2(1-d) N H            (eqs. 24, 26)
                node_state.damage_force[idn] += (
                    (gc_d / ell_d) * d_p * N
                    + gc_d * ell_d * (dNdx @ grad_d)
                    - 2.0 * (1.0 - d_p) * N * H_p
                ) * V0

                # Interfacial alpha residual (anisotropic):
                #   (gc_a/ell_a) alpha N + gc_a ell_a (dN . omega_a grad alpha)
                #   - G^alpha N                                    (eqs. 25, 27)
                F_alpha[idn] += (
                    (gc_alpha / ell_alpha) * alpha_p[pid] * N
                    + gc_alpha * ell_alpha * (dNdx @ omega_grad_a)
                    - G_alpha * N
                ) * V0

    # --- Update momenta (no Dirichlet BCs) -------------------------------------
    node_state.momentum += (node_state.internal_force + node_state.external_force) * dtime

    # --- Explicit grid damage updates (forward Euler on pseudo-mass) -----------
    d_grid_new = node_state.phase.copy()
    a_grid_new = alpha_grid.copy()
    d_grid_new[has_pm] -= (dtime / eta_d)     * node_state.damage_force[has_pm] / node_state.pseudo_mass[has_pm]
    a_grid_new[has_pm] -= (dtime / eta_alpha) * F_alpha[has_pm]                 / node_state.pseudo_mass[has_pm]

    # --- G2P: kinematics + map back both fields + stress/history (USL) ---------
    k = 0.0
    u = 0.0
    for e in range(mesh.elemCount):
        esctr = gimp_emap[e]
        for pid in mpoints[e]:
            Lp    = np.zeros((2, 2))
            d_new = 0.0
            a_new = 0.0
            for idn in esctr:
                dx      = particles.positions[pid] - mesh.node[idn]
                N, dNdx = get_gimp2d_shape(dx, hx, hy, lpx, lpy)
                if N == 0.0:
                    continue

                if node_state.mass[idn] > tol:
                    particles.velocities[pid] += dtime * N * (node_state.internal_force[idn] + node_state.external_force[idn]) / node_state.mass[idn]
                    particles.positions[pid]  += dtime * N * node_state.momentum[idn] / node_state.mass[idn]
                    vI = node_state.momentum[idn] / node_state.mass[idn]
                else:
                    vI = np.zeros(2)

                Lp    += np.outer(vI, dNdx)
                d_new += N * d_grid_new[idn]
                a_new += N * a_grid_new[idn]

            # Map back, clamp to [0,1], enforce irreversibility (pointwise max)
            d_new = min(max(d_new, 0.0), 1.0)
            a_new = min(max(a_new, 0.0), 1.0)
            d_new = max(particles.phase[pid], d_new)     # d_{t+dt} >= d_t
            a_new = max(alpha_p[pid],         a_new)     # alpha_{t+dt} >= alpha_t
            particles.phase[pid] = d_new
            alpha_p[pid]         = a_new

            # Kinematics.  Note that the particle domain half-widths lpx, lpy are
            # NOT updated from F here: uGIMP keeps them at their seeded value.
            F = (I_mat + Lp * dtime) @ particles.deformation_gradient[pid].reshape(2, 2)
            particles.deformation_gradient[pid] = F.reshape(4)
            particles.volume[pid]               = np.linalg.det(F) * particles.initial_volume[pid]
            dEps     = 0.5 * dtime * (Lp + Lp.T)
            dEps_vec = np.array([dEps[0, 0], dEps[1, 1], 2.0 * dEps[0, 1]])
            particles.strain[pid] += dEps_vec

            # Stress update (last): sigma_0 = C_a(alpha) : eps (total),  sigma = g(d) sigma_0
            eps_vec = particles.strain[pid]
            C_a     = C_aniso(a_new)
            sig0    = C_a @ eps_vec
            particles.eff_stress[pid] = sig0
            particles.stress[pid]     = ((1.0 - d_new) ** 2) * sig0

            # History field for bulk damage:  H = max 1/2 eps:C_a(alpha):eps
            psi_e0 = 0.5 * float(eps_vec @ sig0)
            if psi_e0 > particles.history[pid]:
                particles.history[pid] = psi_e0

            k += 0.5 * (particles.velocities[pid, 0]**2 + particles.velocities[pid, 1]**2) * particles.mass[pid]
            u += 0.5 * particles.volume[pid] * particles.stress[pid] @ particles.strain[pid]

    ta.append(t); ka.append(k); sa.append(u)
    dda.append(float(np.max(particles.phase)))
    aa.append(float(np.max(alpha_p)))

    if istep % vtk_interval == 0:
        # Fields written: velocity, von_mises, phase_d (=d), phase_a (=alpha), history.
        fname = write_particles_vtp_aniso(
            particles.positions, particles.velocities, particles.stress,
            particles.phase, alpha_p, particles.history,
            istep, t, vtk_dir,
        )
        vtk_entries.append((t, fname))

    _, mpoints = build_particle_element_map(particles.positions, mesh)
    t += dtime

print("\nSolver completed.")
print(f"Steps: {nsteps},  VTK frames: {len(vtk_entries)}")
print(f"Max bulk damage d reached:        {max(dda):.4f}")
print(f"Max interfacial damage alpha:     {max(aa):.4f}")


# ----- Checkpoint -----
_ckpt = os.path.join(vtk_dir, 'checkpoint.npz')
np.savez_compressed(
    _ckpt,
    pCount               = np.array(pCount),
    positions            = particles.positions,
    velocities           = particles.velocities,
    mass                 = particles.mass,
    volume               = particles.volume,
    deformation_gradient = particles.deformation_gradient,
    stress               = particles.stress,
    eff_stress           = particles.eff_stress,
    strain               = particles.strain,
    phase                = particles.phase,     # bulk damage d
    alpha                = alpha_p,             # interfacial damage alpha
    history              = particles.history,
    initial_positions    = particles.initial_positions,
    initial_volume       = particles.initial_volume,
    neumann_particles    = particles.neumann_particles,
    neumann_traction_y   = neumann_traction_y,
    params               = np.array(params, dtype=object),   # physical inputs + ppc, lpx, lpy, pad_cells
    t                    = np.array(t),
    istep_start          = np.array(nsteps),
    ta = np.array(ta), ka = np.array(ka), sa = np.array(sa),
    dda = np.array(dda), aa = np.array(aa),
    vtk_times  = np.array([e[0] for e in vtk_entries]),
    vtk_fnames = np.array([e[1] for e in vtk_entries]),
)
print(f"Checkpoint saved  ->  {_ckpt}")

pvd_path = write_pvd(vtk_dir, vtk_entries)
print(f"VTK output: {pvd_path}")

solver_results = {
    'time': np.array(ta), 'kinetic': np.array(ka), 'strain': np.array(sa),
    'bulk_damage': np.array(dda), 'interf_damage': np.array(aa),
    'vtk_entries': vtk_entries,
}


# %%  ----- Post-processing (optional) -----
SHOW_PLOTS = False
if SHOW_PLOTS:
    t_us  = solver_results['time'] * 1e6
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].plot(t_us, solver_results['kinetic']); axes[0].set_title('Kinetic energy')
    axes[1].plot(t_us, solver_results['strain']);  axes[1].set_title('Strain energy')
    axes[2].plot(t_us, solver_results['bulk_damage']);   axes[2].set_title('Max bulk d')
    axes[3].plot(t_us, solver_results['interf_damage']); axes[3].set_title('Max interfacial alpha')
    for ax in axes:
        ax.set_xlabel('Time [us]')
    plt.tight_layout(); plt.show()

    fig, (axd, axa) = plt.subplots(2, 1, figsize=(14, 10))
    scd = axd.scatter(particles.positions[:, 0], particles.positions[:, 1],
                      s=1.0, c=particles.phase, cmap='inferno', vmin=0, vmax=1, rasterized=True)
    plt.colorbar(scd, ax=axd, label='bulk damage d'); axd.set_aspect('equal')
    axd.set_title(f'Bulk damage d  (theta = {theta_deg} deg)')
    sca = axa.scatter(particles.positions[:, 0], particles.positions[:, 1],
                      s=1.0, c=alpha_p, cmap='viridis', vmin=0, vmax=1, rasterized=True)
    plt.colorbar(sca, ax=axa, label='interfacial damage alpha'); axa.set_aspect('equal')
    axa.set_title(f'Interfacial damage alpha  (theta = {theta_deg} deg)')
    plt.tight_layout(); plt.show()
