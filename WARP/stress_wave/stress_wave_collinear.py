# %%
# Stress-wave propagation through four identical collinear disks struck from the right by a
# thin striker at 5.6 m/s, after Kakouris, Chatzis & Triantafyllou (arXiv 2403.13534, sec. 4.5.1)
# and de Vaucorbeil & Nguyen (CMAME 373, 2021). Isochromatic fringes at t = 65.9 us:
#     sigma_f = 1 - sin^2(k_f (sigma_1 - sigma_2)),  k_f = pi / 0.07 GPa,
#     sigma_1 - sigma_2 = 2R = sqrt(4 tau_xy^2 + (sigma_x - sigma_y)^2).
# SI units, plane strain, linear elastic (small strain), cpGIMP, FLIP/PIC blend, frictionless
# multi-body grid contact, no walls. t = 0 is the moment of impact (striker touching disk 4).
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
from src.warp_usl_contact import run_warp_contact_solver_linear
from src.vtk_export import write_pvd, isochromatic_fringe

np.set_printoptions(precision=3, suppress=True)
wp.init()
wp.set_device("cuda:0")


def print_section(title):
    divider = "=" * 70
    print(f"\n{divider}\n{title}\n{divider}")


def material_from_K_G(rho, K, G):
    """ElasticMaterial (rho, E, nu) from bulk and shear moduli."""
    E  = 9.0 * K * G / (3.0 * K + G)
    nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G))
    return ElasticMaterial(rho, E, nu)


# ----- Materials — linear elastic, given by K and G (kg/mm³ -> kg/m³) -----
disk_mat    = material_from_K_G(1.9e-6 * 1e9, 102.0e9, 72.0e9)
striker_mat = material_from_K_G(1.9e-4 * 1e9, 10.2e9, 7.2e9)

print_section("Material Properties — linear elastic (plane strain)")
for name, m in [("Disks", disk_mat), ("Striker", striker_mat)]:
    print(f"{name:8s} rho = {m.density:9.0f} kg/m³,  K = {m.K:.3e} Pa,  G = {m.G:.3e} Pa,  "
          f"E = {m.E:.3e} Pa,  nu = {m.nu:.4f},  c_p = {m.wave_speed:8.1f} m/s")

# ----- Geometry -----
mm      = 1e-3
R       = 50 * mm                 # disk radius
t_s     = 5 * mm                  # striker thickness (x)
h_s     = 2 * R                   # striker height (y)
v0      = 5.6                     # m/s, striker, towards -x
x0      = 5 * mm                  # left margin before disk 1
l, w    = 420 * mm, 120 * mm      # background grid
y_c     = w / 2
n_disks = 4
centres = [np.array([x0 + R + 2 * R * i, y_c]) for i in range(n_disks)]   # touching disks
x_s     = x0 + 2 * R * n_disks    # striker's left face = rightmost point of disk 4
n_bodies = n_disks + 1            # bodies 0-3: disks, left to right; body 4: striker
materials = [disk_mat] * n_disks + [striker_mat]

# ----- Background grid: square 0.5 mm cells, no walls -----
dx         = 0.5 * mm
numx, numy = int(round(l / dx)), int(round(w / dx))     # 840 × 240
mesh = Mesh(l, w, numx, numy)
print_section("Background Grid")
print(f"Domain: {l/mm:.0f} mm × {w/mm:.0f} mm")
print(f"Grid:   {numx} × {numy}  ({mesh.deltax/mm:.2f} mm cells), no walls")

# ----- Particles: Cartesian particle mesh, 1 GP per element (2 × 2 particles per cell) -----
h_p = 0.25 * mm
W, Q = gauss_2D(1)


def seed(Lx, Ly, origin, keep_fn):
    """Gauss points of a particle mesh over [origin, origin + (Lx, Ly)] that keep_fn accepts."""
    pmesh = Mesh(Lx, Ly, int(round(Lx / h_p)), int(round(Ly / h_p)))
    pmesh.node += origin
    pts = pmesh.node[pmesh.element]                          # (ne, 4, 2)
    xs, vs = [], []
    for q in range(len(W)):
        N, dNdxi = lagrange_basis_Q4(Q[q])
        xq = np.einsum('k,ekd->ed', N.ravel(), pts)
        J0 = np.einsum('ki,ekd->eid', dNdxi, pts)
        a  = W[q] * np.linalg.det(J0)
        keep = keep_fn(xq)
        xs.append(xq[keep]); vs.append(a[keep])
    return np.concatenate(xs), np.concatenate(vs)


pos_list, vol_list, vel_list, body_list = [], [], [], []
for b, c in enumerate(centres):
    xq, a = seed(2 * R, 2 * R, c - R, lambda xq, c=c: np.linalg.norm(xq - c, axis=1) <= R)
    pos_list.append(xq); vol_list.append(a)
    vel_list.append(np.zeros_like(xq))
    body_list.append(np.full(len(a), b, dtype=np.int32))
    print(f"Disk {b + 1} (body {b}): centre ({c[0]/mm:.0f}, {c[1]/mm:.0f}) mm, {len(a)} particles")

xq, a = seed(t_s, h_s, np.array([x_s, y_c - h_s / 2]), lambda xq: np.ones(len(xq), bool))
pos_list.append(xq); vol_list.append(a)
vel_list.append(np.tile([-v0, 0.0], (len(a), 1)))
body_list.append(np.full(len(a), n_disks, dtype=np.int32))
print(f"Striker (body {n_disks}): {t_s/mm:.0f} × {h_s/mm:.0f} mm, left face at x = {x_s/mm:.0f} mm, "
      f"v = ({-v0:+.1f}, 0) m/s, {len(a)} particles")

body_id = np.concatenate(body_list)
pCount  = body_id.size
rho_p   = np.array([m.density for m in materials])[body_id]
particles = ParticleSet(pCount)
particles.positions  = np.concatenate(pos_list)
particles.volume     = np.concatenate(vol_list)
particles.mass       = particles.volume * rho_p
particles.velocities = np.concatenate(vel_list)
particles.deformation_gradient = np.tile([1.0, 0.0, 0.0, 1.0], (pCount, 1))
particles.set_initial_state()

lp0 = np.tile([h_p / 2, h_p / 2], (pCount, 1))   # cpGIMP half-widths

print_section("Particle Initialisation")
m_disks = particles.mass[body_id < n_disks].sum()
m_str   = particles.mass[body_id == n_disks].sum()
print(f"Particles:    {pCount}")
print(f"Disk mass:    {m_disks:.4f} kg/m  (exact: {n_disks * disk_mat.density * np.pi * R**2:.4f})")
print(f"Striker mass: {m_str:.4f} kg/m  (exact: {striker_mat.density * t_s * h_s:.4f})")

# ----- Solver setup: dt chosen so that the run ends exactly at t_end -----
t_end  = 65.9e-6
dtcrit = mesh.deltax / max(m.wave_speed for m in materials)
nsteps = int(np.ceil(t_end / (0.5 * dtcrit)))
dtime  = t_end / nsteps
fringe_value = 0.07e9          # Pa per fringe: k_f = pi / 0.07 GPa

print_section("Solver")
print(f"CFL dt:      {dtcrit:.3e} s")
print(f"Using dt:    {dtime:.3e} s  (CFL × {dtime/dtcrit:.3f})")
print(f"End time:    {t_end*1e6:.1f} us  ({nsteps} steps)")
print(f"Disk P-wave travel by t_end: {disk_mat.wave_speed * t_end / mm:.0f} mm "
      f"(chain length {2 * R * n_disks / mm:.0f} mm)")

out_dir = 'results/vtk_output_stress_wave'
shutil.rmtree(out_dir, ignore_errors=True)

# %%
solver_results = run_warp_contact_solver_linear(
    mesh=mesh,
    particles=particles,
    body_id=body_id,
    n_bodies=n_bodies,
    materials=materials,
    dtime=dtime,
    time=t_end + 0.5 * dtime,      # floor(time / dtime) = nsteps, robust to round-off
    alpha=0.99,
    vtk_output_dir=out_dir,
    vtk_interval=20,
    lp0=lp0,
    fringe_value=fringe_value,
)

print_section("Solver Complete")
assert solver_results['nsteps'] == nsteps
pvd_path = write_pvd(out_dir, solver_results['vtk_entries'])
print(f"VTK steps saved: {len(solver_results['vtk_entries'])}  →  {pvd_path}")
print(f"Time loop: {solver_results['wall_time']:.3f} s for {nsteps} steps "
      f"({solver_results['wall_time']/nsteps*1e3:.2f} ms/step, incl. output)")
for b in range(n_bodies):
    print(f"Body {b}: mean x-velocity {particles.velocities[body_id == b, 0].mean():+.3f} m/s")
print(f"Final J range: [{solver_results['J'].min():.6f}, {solver_results['J'].max():.6f}]")

# ----- Check: energy balance -----
E_kin, E_el, E_tot = solver_results['kinetic'], solver_results['elastic'], solver_results['total']
print_section("Checks")
print(f"Start: E_kin = {E_kin[0]:.4f}, E_el = {E_el[0]:.4f}, E_tot = {E_tot[0]:.4f} J/m")
print(f"End:   E_kin = {E_kin[-1]:.4f}, E_el = {E_el[-1]:.4f}, E_tot = {E_tot[-1]:.4f} J/m")
energy_err = abs(E_tot[-1] - E_tot[0]) / E_kin[0]
print(f"[{'PASS' if energy_err <= 0.05 else 'FAIL'}] Energy: drift |E_tot(end) - E_tot(0)| / "
      f"E_kin(0) = {energy_err*100:.2f} %  (limit 5 %)")

# %%
print_section("Visualisation — Isochromatic fringes")
sigma_f = isochromatic_fringe(solver_results['sigma'], fringe_value)
xp      = particles.positions
disks   = body_id < n_disks
fig, ax = plt.subplots(figsize=(14, 4.5))
ax.set_aspect('equal')
ax.set_xlim(0, l / mm); ax.set_ylim(0, w / mm)
ax.set_facecolor('white')
ax.set_title(f'Isochromatic fringes  σ_f = 1 − sin²(k_f (σ₁ − σ₂)),  '
             f't = {nsteps * dtime * 1e6:.1f} μs', fontsize=12, fontweight='bold')
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
plt.tight_layout()
# Square markers one particle spacing wide, so the particles tile the bodies without gaps.
fig.canvas.draw()
pt_per_mm = ax.get_window_extent().width / fig.dpi * 72 / (l / mm)
s_mark = (1.1 * h_p / mm * pt_per_mm) ** 2
ax.scatter(xp[disks, 0] / mm, xp[disks, 1] / mm, c=sigma_f[disks], cmap='gray',
           vmin=0.0, vmax=1.0, s=s_mark, marker='s', linewidths=0, rasterized=True)
ax.scatter(xp[~disks, 0] / mm, xp[~disks, 1] / mm, c='0.6', s=s_mark, marker='s',
           linewidths=0, rasterized=True)
fig.savefig('figures/stress_wave_collinear_fringes.png', dpi=300)
print("Fringe plot saved → figures/stress_wave_collinear_fringes.png")
plt.show()
