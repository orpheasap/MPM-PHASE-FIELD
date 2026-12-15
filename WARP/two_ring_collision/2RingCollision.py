# %%
# Two identical elastic rings flying at each other at 30 m/s, colliding through frictionless
# multi-body grid contact and bouncing apart. Geometry: temp/2rings_geometry.md; contact:
# temp/frictionless_contact_formulation.md (USL, Steps A-E) -- both in the repo-root temp/, local only.
# SI units, plane strain, compressible neo-Hookean, cpGIMP, FLIP/PIC blend, no walls.
# --- Case-folder bootstrap (docs/adr/0003): put the sub-project root on sys.path so `src` imports,
#     and make this case folder the working directory so outputs land here from wherever it is run.
import os, sys
_CASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_CASE_DIR))
os.chdir(_CASE_DIR)
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
# ---------------------------------------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import shutil
import warp as wp

from src.warp_hencky import ElasticMaterial
from src.mesh2D import Mesh
from src.particle import ParticleSet
from src.lagrange_basis import lagrange_basis_Q4
from src.quadrature import gauss_2D
from src.plot_utils import plot_mpm_domain
from src.warp_usl_contact import run_warp_contact_solver
from src.vtk_export import write_pvd

np.set_printoptions(precision=3, suppress=True)
wp.init()
wp.set_device("cuda:0")


def print_section(title):
    divider = "=" * 70
    print(f"\n{divider}\n{title}\n{divider}")


# ----- Material — compressible neo-Hookean, given by K and G -----
K   = 121.7e6   # Pa
G   = 26.1e6    # Pa
rho = 1010.0    # kg/m³
E   = 9.0 * K * G / (3.0 * K + G)
nu  = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G))

material = ElasticMaterial(rho, E, nu)       # for lambda, mu and the P-wave speed only

print_section("Material Properties — compressible neo-Hookean (plane strain)")
print(f"rho = {rho} kg/m³,  K = {K:.3e} Pa,  G = {G:.3e} Pa")
print(f"E = {E:.3e} Pa,  nu = {nu:.4f}")
print(f"lambda = {material.lam:.3e} Pa,  mu = {material.mu:.3e} Pa")
print(f"P-wave speed: {material.wave_speed:.2f} m/s")

# ----- Geometry (temp/2rings_geometry.md, mm -> m) -----
mm    = 1e-3
l, w  = 200 * mm, 150 * mm
r_in  = 30 * mm
r_out = 40 * mm
v0    = 30.0                                  # m/s, each ring
centres    = [np.array([l / 4, w / 2]), np.array([3 * l / 4, w / 2])]
velocities = [np.array([+v0, 0.0]), np.array([-v0, 0.0])]
n_bodies   = 2

# ----- Background grid: exactly the domain, square 0.5 mm cells, no walls -----
dx         = 0.5 * mm
numx, numy = int(round(l / dx)), int(round(w / dx))     # 400 × 300
mesh = Mesh(l, w, numx, numy)
print_section("Background Grid")
print(f"Domain: {l/mm:.0f} mm × {w/mm:.0f} mm")
print(f"Grid:   {numx} × {numy}  ({mesh.deltax/mm:.2f} mm cells), no walls")

# ----- Particles: per ring, a Cartesian particle mesh over its bounding box, 1 GP per element,
# keeping only the points in the annulus r_in <= |x - c| <= r_out -----
h_p    = 0.25 * mm                            # particle-mesh element → 2 × 2 particles per cell
n_elem = int(round(2 * r_out / h_p))          # 320 per direction
ngp    = 1
W, Q   = gauss_2D(ngp)

pos_list, vol_list, vel_list, body_list = [], [], [], []
for b in range(n_bodies):
    pmesh = Mesh(2 * r_out, 2 * r_out, n_elem, n_elem)
    pmesh.node += centres[b] - r_out
    pts = pmesh.node[pmesh.element]                         # (ne, 4, 2)
    for q in range(len(W)):
        N, dNdxi = lagrange_basis_Q4(Q[q])
        xq = np.einsum('k,ekd->ed', N.ravel(), pts)
        J0 = np.einsum('ki,ekd->eid', dNdxi, pts)
        a  = W[q] * np.linalg.det(J0)
        r  = np.linalg.norm(xq - centres[b], axis=1)
        keep = (r >= r_in) & (r <= r_out)
        pos_list.append(xq[keep])
        vol_list.append(a[keep])
        vel_list.append(np.tile(velocities[b], (keep.sum(), 1)))
        body_list.append(np.full(keep.sum(), b, dtype=np.int32))
    print(f"Ring {b + 1} (body {b}): centre ({centres[b][0]/mm:.0f}, {centres[b][1]/mm:.0f}) mm, "
          f"v = ({velocities[b][0]:+.0f}, {velocities[b][1]:.0f}) m/s, "
          f"{body_list[-1].size} particles")

body_id = np.concatenate(body_list)
pCount  = body_id.size
particles = ParticleSet(pCount)
particles.positions  = np.concatenate(pos_list)
particles.volume     = np.concatenate(vol_list)
particles.mass       = particles.volume * rho
particles.velocities = np.concatenate(vel_list)
particles.deformation_gradient = np.tile([1.0, 0.0, 0.0, 1.0], (pCount, 1))
particles.set_initial_state()

# cpGIMP particle domain: half the particle-mesh element in each direction
lp0 = np.tile([h_p / 2, h_p / 2], (pCount, 1))

print_section("Particle Initialisation")
print(f"Particles:    {particles.count}  (body 0: {np.sum(body_id == 0)}, "
      f"body 1: {np.sum(body_id == 1)})")
print(f"Total mass:   {np.sum(particles.mass):.4f} kg/m  "
      f"(exact annuli: {2 * rho * np.pi * (r_out**2 - r_in**2):.4f} kg/m)")
print(f"Particle domain lp0: {lp0[0, 0]/mm:.3f} × {lp0[0, 1]/mm:.3f} mm (half-widths)")

# ----- Visualise initial configuration -----
# The grid is drawn without its 120 000 cell outlines (one plot call each in plot_mesh).
print_section("Visualisation — Initial Configuration")
fig, ax = plot_mpm_domain(mesh.node, mesh.element[:0], particles.positions, figsize=(10, 7.5))
ax.set_title(f'Two-Ring Collision — Initial  (v₀ = {v0:.0f} m/s)', fontsize=12, fontweight='bold')
ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
plt.tight_layout(); plt.show()

# ----- Solver setup -----
dtcrit = mesh.deltax / material.wave_speed
dtime  = 0.5 * dtcrit
time   = 4e-3                               # s — fixed end time; raise it to see the rebound
gap    = l / 2 - 2 * r_out
t_touch = gap / (2 * v0)

print_section("Solver")
print(f"CFL dt:      {dtcrit:.3e} s")
print(f"Using dt:    {dtime:.3e} s  (CFL × 0.5)")
print(f"Total time:  {time*1e3:.3f} ms  ({int(np.floor(time / dtime))} steps)")
print(f"Surfaces touch (no contact) at t = gap / 2v₀ = {t_touch*1e3:.3f} ms")

out_dir = 'results/vtk_output_2rings'
shutil.rmtree(out_dir, ignore_errors=True)

# %%
solver_results = run_warp_contact_solver(
    mesh=mesh,
    particles=particles,
    body_id=body_id,
    n_bodies=n_bodies,
    material=material,
    dtime=dtime,
    time=time,
    alpha=0.99,
    vtk_output_dir=out_dir,
    vtk_interval=20,
    lp0=lp0,
)

print_section("Solver Complete")
nsteps   = solver_results['nsteps']
pvd_path = write_pvd(out_dir, solver_results['vtk_entries'])
print(f"VTK steps saved: {len(solver_results['vtk_entries'])}  →  {pvd_path}")
print(f"Time loop: {solver_results['wall_time']:.3f} s for {nsteps} steps "
      f"({solver_results['wall_time']/nsteps*1e3:.2f} ms/step, incl. output)")

# ----- Energy and contact-force histories -----
e_times = solver_results['energy_times']
E_kin, E_el, E_tot = solver_results['kinetic'], solver_results['elastic'], solver_results['total']
Ek_b, Ee_b, Et_b = (solver_results['kinetic_per_body'], solver_results['elastic_per_body'],
                    solver_results['total_per_body'])
np.savetxt('results/energy_history_contact.csv',
           np.column_stack([e_times * 1e6, E_kin, E_el, E_tot,
                            Ek_b[:, 0], Ee_b[:, 0], Et_b[:, 0],
                            Ek_b[:, 1], Ee_b[:, 1], Et_b[:, 1]]),
           header='time_us,kinetic_J_per_m,elastic_J_per_m,total_J_per_m,'
                  'kinetic_body0,elastic_body0,total_body0,'
                  'kinetic_body1,elastic_body1,total_body1',
           delimiter=',', comments='')
print(f"Energy history saved → results/energy_history_contact.csv  ({len(e_times)} snapshots)")

# x-component of the momentum removed from body 0 at contact nodes per unit time (N/m):
# positive while the left ring is pushed back by the right one.
c_times = solver_results['contact_times']
F_c     = solver_results['contact_force'][:, 0]
np.savetxt('results/contact_force_history.csv',
           np.column_stack([c_times * 1e6, F_c]),
           header='time_us,contact_force_body0_N_per_m',
           delimiter=',', comments='')
print(f"Contact force history saved → results/contact_force_history.csv  ({len(c_times)} steps)")

nonzero = np.nonzero(np.abs(F_c) > 0.0)[0]
if nonzero.size:
    first = nonzero[0]
    print(f"First nonzero contact force: step {first + 1}, t = {c_times[first]*1e3:.4f} ms")
    print(f"Peak contact force: {F_c.max():.4e} N/m at t = {c_times[np.argmax(F_c)]*1e3:.4f} ms")
else:
    print("Contact force is zero over the whole run.")

print(f"Mean x-velocity: body 0 {particles.velocities[body_id == 0, 0].mean():+.3f} m/s, "
      f"body 1 {particles.velocities[body_id == 1, 0].mean():+.3f} m/s")
print(f"Final J range: [{solver_results['J'].min():.4f}, {solver_results['J'].max():.4f}]")

# ----- Check: energy balance -----
print_section("Checks")
print(f"Start: E_kin = {E_kin[0]:.4f}, E_el = {E_el[0]:.4f}, E_tot = {E_tot[0]:.4f} J/m")
print(f"End:   E_kin = {E_kin[-1]:.4f}, E_el = {E_el[-1]:.4f}, E_tot = {E_tot[-1]:.4f} J/m")
energy_err = abs(E_tot[-1] - E_tot[0]) / E_kin[0]
energy_ok  = energy_err <= 0.05
print(f"[{'PASS' if energy_ok else 'FAIL'}] Energy: drift |E_tot(end) - E_tot(0)| / E_kin(0) = "
      f"{energy_err*100:.2f} %  (limit 5 %)")

# %%
print_section("Visualisation — Final Configuration")
fig, ax = plot_mpm_domain(mesh.node, mesh.element[:0], particles.positions, figsize=(10, 7.5))
ax.set_title(f'Two-Ring Collision — t = {nsteps * dtime * 1e3:.3f} ms',
             fontsize=12, fontweight='bold')
ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
plt.tight_layout(); plt.show()
