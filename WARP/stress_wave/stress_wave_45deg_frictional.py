# %%
# Stress-wave propagation through five disks (r = 50 mm) packed at 45° inside a rigid box, struck
# on the bottom-right disk by a thin striker at 5.6 m/s, after Kakouris, Chatzis & Triantafyllou
# (arXiv 2403.13534, sec. 4.5.2). Coulomb friction (Bardenhagen et al. 2001): mu = 0.5 between
# deformable bodies, frictionless against the box. Isochromatic fringes at t = 65.9 us:
#     sigma_f = 1 - sin^2(k_f (sigma_1 - sigma_2)),  k_f = pi / 0.07 GPa.
# SI units, plane strain, linear elastic (small strain), cpGIMP, FLIP/PIC blend. The box (left,
# bottom and top walls, open on the right) is one static rigid body. t = 0 is the impact.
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
from src.warp_usl_contact_friction import run_warp_contact_solver_friction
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
mu_contact  = 0.5               # between deformable bodies (disks, striker)
mu_wall     = 0.0               # against the rigid box

print_section("Material Properties — linear elastic (plane strain)")
for name, m in [("Disks", disk_mat), ("Striker", striker_mat)]:
    print(f"{name:8s} rho = {m.density:9.0f} kg/m³,  K = {m.K:.3e} Pa,  G = {m.G:.3e} Pa,  "
          f"E = {m.E:.3e} Pa,  nu = {m.nu:.4f},  c_p = {m.wave_speed:8.1f} m/s")
print(f"Friction: mu = {mu_contact} between deformable bodies, {mu_wall} against the box")

# ----- Geometry: box interior [0, x_end] × [0, H] shifted by `o`; 45° contacts -----
mm  = 1e-3
R   = 50 * mm
s2R = np.sqrt(2.0) * R            # centre offset along each axis between touching disks at 45°
o   = 2.5 * mm                    # box interior corner in grid coordinates
t_w = 0.5 * mm                    # wall thickness: one background cell
l, w = 400 * mm, 180 * mm         # background grid
H    = R + s2R + R                # box interior height: top disks touch the top wall
centres = [np.array([o + R + 2 * s2R * i, o + R]) for i in range(3)] + \
          [np.array([o + R + s2R + 2 * s2R * i, o + R + s2R]) for i in range(2)]
n_disks = len(centres)            # bodies 0-2 bottom row, 3-4 top row (left to right)
t_s, h_s, v0 = 5 * mm, 2 * R, 5.6                    # striker: thickness, height, speed (-x)
x_s = centres[2][0] + R                              # striker's left face touches disk 3
x_end = l - 2 * mm                                   # walls run to here (box open on the right)

b_striker, b_box = n_disks, n_disks + 1
n_bodies  = n_disks + 2
rigid     = np.array([False] * (n_disks + 1) + [True])
materials = [disk_mat] * n_disks + [striker_mat, None]

# ----- Background grid: square 0.5 mm cells -----
dx         = 0.5 * mm
numx, numy = int(round(l / dx)), int(round(w / dx))     # 800 × 360
mesh = Mesh(l, w, numx, numy)
print_section("Background Grid")
print(f"Domain: {l/mm:.0f} mm × {w/mm:.0f} mm")
print(f"Grid:   {numx} × {numy}  ({mesh.deltax/mm:.2f} mm cells)")
print(f"Box interior: {(x_end - o)/mm:.1f} mm × {H/mm:.2f} mm, walls {t_w/mm:.1f} mm thick, "
      f"open on the right")

# ----- Particles: Cartesian particle mesh, 1 GP per element (2 × 2 particles per cell) -----
h_p = 0.25 * mm
W, Q = gauss_2D(1)


def seed(Lx, Ly, origin, keep_fn=None):
    """Gauss points of a particle mesh over [origin, origin + (Lx, Ly)] that keep_fn accepts."""
    pmesh = Mesh(Lx, Ly, max(1, int(round(Lx / h_p))), max(1, int(round(Ly / h_p))))
    pmesh.node += origin
    pts = pmesh.node[pmesh.element]                          # (ne, 4, 2)
    xs, vs = [], []
    for q in range(len(W)):
        N, dNdxi = lagrange_basis_Q4(Q[q])
        xq = np.einsum('k,ekd->ed', N.ravel(), pts)
        J0 = np.einsum('ki,ekd->eid', dNdxi, pts)
        a  = W[q] * np.linalg.det(J0)
        keep = np.ones(len(xq), bool) if keep_fn is None else keep_fn(xq)
        xs.append(xq[keep]); vs.append(a[keep])
    return np.concatenate(xs), np.concatenate(vs)


pos_list, vol_list, vel_list, body_list, rho_list = [], [], [], [], []


def add_body(xq, a, b, vel, rho):
    pos_list.append(xq); vol_list.append(a)
    vel_list.append(np.tile(vel, (len(a), 1)))
    body_list.append(np.full(len(a), b, dtype=np.int32))
    rho_list.append(np.full(len(a), rho))


for b, c in enumerate(centres):
    xq, a = seed(2 * R, 2 * R, c - R, lambda xq, c=c: np.linalg.norm(xq - c, axis=1) <= R)
    add_body(xq, a, b, [0.0, 0.0], disk_mat.density)
    print(f"Disk {b + 1} (body {b}): centre ({(c[0]-o)/mm:6.1f}, {(c[1]-o)/mm:6.1f}) mm in the box, "
          f"{len(a)} particles")

xq, a = seed(t_s, h_s, np.array([x_s, o]))
add_body(xq, a, b_striker, [-v0, 0.0], striker_mat.density)
print(f"Striker (body {b_striker}): {t_s/mm:.0f} × {h_s/mm:.0f} mm on the floor, left face at "
      f"x = {(x_s-o)/mm:.1f} mm, v = ({-v0:+.1f}, 0) m/s, {len(a)} particles")

# Rigid box: left wall (covering both corners), floor and ceiling. Its particle masses only
# weight its normal.
walls = [seed(t_w, H + 2 * t_w, np.array([o - t_w, o - t_w])),          # left
         seed(x_end - o, t_w, np.array([o, o - t_w])),                   # bottom
         seed(x_end - o, t_w, np.array([o, o + H]))]                     # top
xq = np.concatenate([p for p, _ in walls]); a = np.concatenate([v for _, v in walls])
add_body(xq, a, b_box, [0.0, 0.0], disk_mat.density)
print(f"Box (body {b_box}, rigid): {len(a)} particles")

body_id = np.concatenate(body_list)
pCount  = body_id.size
particles = ParticleSet(pCount)
particles.positions  = np.concatenate(pos_list)
particles.volume     = np.concatenate(vol_list)
particles.mass       = particles.volume * np.concatenate(rho_list)
particles.velocities = np.concatenate(vel_list)
particles.deformation_gradient = np.tile([1.0, 0.0, 0.0, 1.0], (pCount, 1))
particles.set_initial_state()

lp0 = np.tile([h_p / 2, h_p / 2], (pCount, 1))   # cpGIMP half-widths

print_section("Particle Initialisation")
m_disks = particles.mass[body_id < n_disks].sum()
m_str   = particles.mass[body_id == b_striker].sum()
print(f"Particles:    {pCount}")
print(f"Disk mass:    {m_disks:.4f} kg/m  (exact: {n_disks * disk_mat.density * np.pi * R**2:.4f})")
print(f"Striker mass: {m_str:.4f} kg/m  (exact: {striker_mat.density * t_s * h_s:.4f})")

# ----- Solver setup: dt chosen so that the run ends exactly at t_end -----
t_end  = 65.9e-6
dtcrit = mesh.deltax / max(m.wave_speed for m in materials if m is not None)
nsteps = int(np.ceil(t_end / (0.5 * dtcrit)))
dtime  = t_end / nsteps
fringe_value = 0.07e9          # Pa per fringe: k_f = pi / 0.07 GPa

print_section("Solver")
print(f"CFL dt:      {dtcrit:.3e} s")
print(f"Using dt:    {dtime:.3e} s  (CFL × {dtime/dtcrit:.3f})")
print(f"End time:    {t_end*1e6:.1f} us  ({nsteps} steps)")

out_dir = 'results/vtk_output_stress_wave_45deg'
shutil.rmtree(out_dir, ignore_errors=True)

# %%
solver_results = run_warp_contact_solver_friction(
    mesh=mesh,
    particles=particles,
    body_id=body_id,
    n_bodies=n_bodies,
    rigid=rigid,
    materials=materials,
    mu=mu_contact,
    mu_rigid=mu_wall,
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
for b in range(n_disks + 1):
    vb = particles.velocities[body_id == b].mean(axis=0)
    print(f"Body {b}: mean velocity ({vb[0]:+.3f}, {vb[1]:+.3f}) m/s")
deform = ~rigid[body_id]
print(f"Final J range (deformable): [{solver_results['J'][deform].min():.6f}, "
      f"{solver_results['J'][deform].max():.6f}]")
box_moved = np.abs(particles.positions[~deform]
                   - np.concatenate(pos_list)[~deform].astype(np.float32)).max()
print(f"Box particle displacement: {box_moved:.1e} m (static rigid body)")

# ----- Check: energy balance with the energy dissipated by contact (friction) -----
E_kin, E_el = solver_results['kinetic'], solver_results['elastic']
W_c = solver_results['contact_work']
print_section("Checks")
print(f"Start: E_kin = {E_kin[0]:.4f}, E_el = {E_el[0]:.4f} J/m")
print(f"End:   E_kin = {E_kin[-1]:.4f}, E_el = {E_el[-1]:.4f}, W_contact = {W_c[-1]:.4f} J/m")
energy_err = abs(E_kin[-1] + E_el[-1] + W_c[-1] - E_kin[0] - E_el[0]) / E_kin[0]
print(f"[{'PASS' if energy_err <= 0.05 else 'FAIL'}] Energy: |E_kin + E_el + W_contact - E(0)| / "
      f"E_kin(0) = {energy_err*100:.2f} %  (limit 5 %)")

# %%
print_section("Visualisation — Isochromatic fringes")
sigma_f = isochromatic_fringe(solver_results['sigma'], fringe_value)
xp      = particles.positions
disks   = body_id < n_disks
fig, ax = plt.subplots(figsize=(14, 6.8))
ax.set_aspect('equal')
ax.set_xlim(0, l / mm); ax.set_ylim(0, w / mm)
ax.set_facecolor('white')
ax.set_title(f'Isochromatic fringes  σ_f = 1 − sin²(k_f (σ₁ − σ₂)),  μ = {mu_contact},  '
             f't = {nsteps * dtime * 1e6:.1f} μs', fontsize=12, fontweight='bold')
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
plt.tight_layout()
# Square markers one particle spacing wide, so the particles tile the bodies without gaps.
fig.canvas.draw()
pt_per_mm = ax.get_window_extent().width / fig.dpi * 72 / (l / mm)
s_mark = (1.1 * h_p / mm * pt_per_mm) ** 2
ax.scatter(xp[disks, 0] / mm, xp[disks, 1] / mm, c=sigma_f[disks], cmap='gray',
           vmin=0.0, vmax=1.0, s=s_mark, marker='s', linewidths=0, rasterized=True)
for b, colour in [(b_striker, '0.6'), (b_box, 'k')]:
    sel = body_id == b
    ax.scatter(xp[sel, 0] / mm, xp[sel, 1] / mm, c=colour, s=s_mark, marker='s',
               linewidths=0, rasterized=True)
fig.savefig('figures/stress_wave_45deg_frictional_fringes.png', dpi=300)
print("Fringe plot saved → figures/stress_wave_45deg_frictional_fringes.png")
plt.show()
