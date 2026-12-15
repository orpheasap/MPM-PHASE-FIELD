# %%
# Taylor impact with friction at the anvil: an OFHC-copper bar (D0 = 7.6 mm, L0 = 25.4 mm) strikes a flat rigid anvil at
# V0 = 190 m/s and mushrooms plastically; modelled axisymmetrically in (r, z).
#
# SI units, axisymmetric uGIMP (Nairn & Guilkey 2015), USL, FLIP/PIC blend (alpha = 0.99).
# Material (Nguyen, de Vaucorbeil & Bordas, "The Material Point Method: Theory, Implementations
# and Applications", Springer 2023, Table 7.1): Johnson-Cook flow stress without damage and
# temperature, eps_dot_0 = 1 /s (not in the table); Mie-Grueneisen EOS with Gamma0 = 0. Stress
# update: hypoelastic radial return on the rotation-free stress, in full 3 x 3 with the hoop
# component (src/warp_usl_ep_axisym.py). The anvil is a static rigid body; grid contact with
# Coulomb friction (Bardenhagen et al. 2001), mu = 0.15 between the bar and the anvil: no measured
# value exists for this test, 0.15 is a typical kinetic value for copper sliding fast on hardened
# steel (below the static dry 0.3-0.5). Same as taylor_impact_ep_axisym.py otherwise.
# Axis: v_r = 0.
#
# The reference is the experiment in the same book (D = 13.5 mm, W = 10.1 mm, L = 16.2 mm, see
# README). The final shape is measured from the particles, each particle's edge taken at its
# centre plus its particle-domain half-width scaled by its stretch:
#     L = max(z + h_z) - min(z - h_z),   D = 2 max(r + h_r),
#     W = 2 max(r + h_r) over the particles within one particle spacing of z_bottom + 0.2 L0,
# and compared with the shape error (Eq. 7.1)
#     Delta = 1/3 (|dL| / L_T + |dD| / D_T + |dW| / W_T).
# Mesh series of 10, 20 and 40 cells across the bar radius. Checks: Delta <= 0.05 on the finest
# mesh (published: Sulsky 0.10, Karamelo 0.04), Delta converged to 0.01 between the two finest
# meshes, the bar at rest at the end (kinetic energy below 1 % of the initial), and the contact
# impulse equal to the bar's momentum change.
# --- Case-folder bootstrap (docs/adr/0003): put the sub-project root on sys.path so `src` imports,
#     and make this case folder the working directory so outputs land here from wherever it is run.
import os, sys
_CASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_CASE_DIR))
os.chdir(_CASE_DIR)
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
# ---------------------------------------------------------------------------------------------------

import shutil

import matplotlib.pyplot as plt
import numpy as np
import warp as wp

from src.mesh2D import Mesh
from src.particle import ParticleSet
from src.warp_usl_ep_axisym import JohnsonCookMaterial, run_warp_axisym_ep_solver_friction
from src.vtk_export import write_pvd

np.set_printoptions(precision=3, suppress=True)
wp.init()
wp.set_device("cuda:0")


def print_section(title):
    divider = "=" * 70
    print(f"\n{divider}\n{title}\n{divider}")


# ----- Material — OFHC copper, Table 7.1 -----
mm = 1e-3
copper = JohnsonCookMaterial(rho=8940.0, E=115e9, nu=0.31,
                             A=65e6, B=356e6, n=0.37, C=0.013, eps_dot_0=1.0,
                             c0=3933.0, S_alpha=1.5, Gamma0=0.0)

# ----- Bar, impact, experiment -----
D0, L0, V0 = 7.6 * mm, 25.4 * mm, 190.0
R0 = D0 / 2
EXP = dict(L=16.2 * mm, D=13.5 * mm, W=10.1 * mm)
PUBLISHED = dict(Sulsky=0.10, Karamelo=0.04)
alpha = 0.99
t_end = 100e-6
cfl = 0.3

# ----- Anvil (static rigid body) -----
R_anvil = 10.0 * mm          # wider than the final foot (D/2 = 6.75 mm)
anvil_cells = 2              # thickness in cells
gap_cells = 2                # bar starts this many cells above the anvil
mu_anvil = 0.15              # Coulomb friction, bar on anvil

print_section("Problem")
print(f"Bar:   D0 = {D0/mm:.1f} mm, L0 = {L0/mm:.1f} mm, V0 = {V0} m/s")
print(f"Copper: rho = {copper.density} kg/m³, E = {copper.E/1e9:.0f} GPa, nu = {copper.nu}, "
      f"G = {copper.G/1e9:.1f} GPa")
print(f"JC:    A = {copper.A/1e6:.0f} MPa, B = {copper.B/1e6:.0f} MPa, n = {copper.n}, "
      f"C = {copper.C}, eps_dot_0 = {copper.eps_dot_0} /s")
print(f"MG:    c0 = {copper.c0} m/s, S_alpha = {copper.S_alpha}, Gamma0 = {copper.Gamma0}, "
      f"rho0 c0² = {copper.K_eos/1e9:.0f} GPa")
print(f"Dilatational wave speed (CFL): {copper.wave_speed:.0f} m/s")
print(f"Friction: mu = {mu_anvil} between the bar and the anvil")
print(f"Experiment: L = {EXP['L']/mm} mm, D = {EXP['D']/mm} mm, W = {EXP['W']/mm} mm")

# Cells across the bar radius. Full run, 2026-12-15: see README for timings.
CELLS_ACROSS_RADIUS = [10, 20, 40]
VTK_CELLS = 20                     # VTK output only for this mesh


def seed_lattice(h, r_max, z_lo, z_hi):
    """Particle centres of an (r, z) lattice of spacing h over [0, r_max] x [z_lo, z_hi]."""
    r = (np.arange(int(round(r_max / h))) + 0.5) * h
    z = z_lo + (np.arange(int(round((z_hi - z_lo) / h))) + 0.5) * h
    rr, zz = np.meshgrid(r, z, indexing='ij')
    return np.column_stack([rr.ravel(), zz.ravel()])


def final_shape(xb, Fb, lpb):
    """L, D, W of the bar from its particles (edges = centre +/- half-width x stretch)."""
    h_r = lpb[:, 0] * Fb[:, 0, 0]
    h_z = lpb[:, 1] * Fb[:, 1, 1]
    z_bot = np.min(xb[:, 1] - h_z)
    L = np.max(xb[:, 1] + h_z) - z_bot
    D = 2.0 * np.max(xb[:, 0] + h_r)
    spacing = 2.0 * lpb[0, 1]
    band = np.abs(xb[:, 1] - (z_bot + 0.2 * L0)) <= spacing
    W = 2.0 * np.max(xb[band, 0] + h_r[band])
    return L, D, W, z_bot


def shape_error(L, D, W):
    return (abs(L - EXP['L']) / EXP['L'] + abs(D - EXP['D']) / EXP['D']
            + abs(W - EXP['W']) / EXP['W']) / 3.0


def run_case(n_cells):
    dx = R0 / n_cells
    name = f"cells{n_cells}"
    print_section(f"Mesh {name}: dx = {dx/mm:.4f} mm")
    pad = 2 * dx
    z_anvil_bot = pad
    z_anvil_top = z_anvil_bot + anvil_cells * dx
    z_bar_bot = z_anvil_top + gap_cells * dx
    z_bar_top = z_bar_bot + L0
    numx = int(round(R_anvil / dx)) + 2
    numy = int(np.ceil((z_bar_top + 2 * pad) / dx))
    mesh = Mesh(numx * dx, numy * dx, numx, numy)

    h = dx / 2                                  # 2 x 2 particles per cell
    x_bar = seed_lattice(h, R0, z_bar_bot, z_bar_top)
    x_anv = seed_lattice(h, R_anvil, z_anvil_bot, z_anvil_top)
    xq = np.concatenate([x_bar, x_anv])
    body_id = np.concatenate([np.zeros(len(x_bar), np.int32), np.ones(len(x_anv), np.int32)])
    n_p = len(xq)

    particles = ParticleSet(n_p)
    particles.positions = xq
    particles.volume = h * h * xq[:, 0]                          # per radian
    particles.mass = copper.density * particles.volume           # anvil: weights its normal only
    vel = np.zeros((n_p, 2))
    vel[body_id == 0, 1] = -V0
    particles.velocities = vel
    particles.deformation_gradient = np.tile([1.0, 0.0, 0.0, 1.0], (n_p, 1))
    particles.set_initial_state()
    lp0 = np.tile([h / 2, h / 2], (n_p, 1))

    nsteps = int(np.ceil(t_end / (cfl * dx / copper.wave_speed)))
    dtime = t_end / nsteps
    print(f"Grid: {numx} × {numy} cells; particles: {len(x_bar)} bar + {len(x_anv)} anvil")
    print(f"dt = {dtime:.3e} s (CFL × {dtime*copper.wave_speed/dx:.3f}), {nsteps} steps")

    out_dir = None
    if n_cells == VTK_CELLS:
        out_dir = f'results/vtk_output_taylor_ep_friction/{name}'
        shutil.rmtree(out_dir, ignore_errors=True)
    m_bar0 = 2 * np.pi * particles.mass[body_id == 0].sum()
    v_bar0 = particles.velocities[body_id == 0].copy()
    m_bar_p = particles.mass[body_id == 0]

    res = run_warp_axisym_ep_solver_friction(
        mesh=mesh, particles=particles, body_id=body_id, n_bodies=2,
        rigid=np.array([False, True]), material=copper, mu=0.0, mu_rigid=mu_anvil, dtime=dtime, time=t_end + 0.5 * dtime,
        alpha=alpha, lp0=lp0, vtk_output_dir=out_dir, vtk_interval=max(1, nsteps // 120))
    assert res['nsteps'] == nsteps
    if out_dir is not None:
        write_pvd(out_dir, res['vtk_entries'])
    print(f"Time loop: {res['wall_time']:.1f} s ({res['wall_time']/nsteps*1e3:.2f} ms/step)")

    bar = body_id == 0
    xb, Fb, lpb = particles.positions[bar], res['F'][bar], lp0[bar]
    L, D, W, z_bot = final_shape(xb, Fb, lpb)
    err = shape_error(L, D, W)

    ke0, ke_end = res['kinetic'][0], res['kinetic'][-1]
    impulse = np.sum(res['f_contact']) * dtime                   # upward, on the bar
    dp = 2 * np.pi * np.sum(m_bar_p * (particles.velocities[bar, 1] - v_bar0[:, 1]))
    w_p = np.sum(res['w_plastic'])
    w_c = np.sum(res['contact_work'])
    print(f"L = {L/mm:.2f} mm, D = {D/mm:.2f} mm, W = {W/mm:.2f} mm  →  shape error = {err:.4f}")
    print(f"max eps_p = {res['eps_p'][bar].max():.3f};  KE_end / KE_0 = {ke_end/ke0*100:.2f} %;  "
          f"plastic work / KE_0 = {w_p/ke0*100:.1f} %;  friction work / KE_0 = {w_c/ke0*100:.2f} %")
    print(f"contact impulse = {impulse:.4f} N s, bar momentum change = {dp:.4f} N s "
          f"(m V0 = {m_bar0*V0:.4f} N s)")

    np.savetxt(f'results/taylor_ep_friction_{name}_history.csv',
               np.column_stack([res['t'], res['f_contact'], res['w_plastic'], res['contact_work']]),
               delimiter=',', header='t_s,F_contact_N,W_plastic_step_J,W_contact_step_J',
               comments='')
    np.savetxt(f'results/taylor_ep_friction_{name}_final.csv',
               np.column_stack([xb, res['eps_p'][bar], Fb[:, 0, 0], Fb[:, 1, 1]]), delimiter=',',
               header='r_m,z_m,eps_p,F_rr,F_zz', comments='')
    return dict(name=name, n_cells=n_cells, dx=dx, L=L, D=D, W=W, err=err, z_bot=z_bot,
                ke_ratio=ke_end / ke0, impulse=impulse, dp=dp, mv0=m_bar0 * V0, xb=xb,
                eps_p=res['eps_p'][bar], z_bar_bot=z_bar_bot, energy_t=res['energy_times'],
                kinetic=res['kinetic'])


results = [run_case(n) for n in CELLS_ACROSS_RADIUS]

# %%
print_section("Checks")
print(f"{'mesh':>8s} {'dx (mm)':>8s} {'L (mm)':>7s} {'D (mm)':>7s} {'W (mm)':>7s} "
      f"{'|dL|/L':>7s} {'|dD|/D':>7s} {'|dW|/W':>7s} {'Delta':>7s}")
print(f"{'exp.':>8s} {'':>8s} {EXP['L']/mm:7.2f} {EXP['D']/mm:7.2f} {EXP['W']/mm:7.2f}")
for r in results:
    print(f"{r['name']:>8s} {r['dx']/mm:8.4f} {r['L']/mm:7.2f} {r['D']/mm:7.2f} {r['W']/mm:7.2f} "
          f"{abs(r['L']-EXP['L'])/EXP['L']:7.4f} {abs(r['D']-EXP['D'])/EXP['D']:7.4f} "
          f"{abs(r['W']-EXP['W'])/EXP['W']:7.4f} {r['err']:7.4f}")
print("Published shape error: " + ", ".join(f"{k} {v:.2f}" for k, v in PUBLISHED.items()))

finest, second = results[-1], results[-2]
print(f"[{'PASS' if finest['err'] <= 0.05 else 'FAIL'}] shape error on the finest mesh "
      f"({finest['name']}) = {finest['err']:.4f}  (limit 0.05)")
d_err = abs(finest['err'] - second['err'])
print(f"[{'PASS' if d_err < 0.01 else 'FAIL'}] shape error converged: |Delta({finest['name']}) - "
      f"Delta({second['name']})| = {d_err:.4f}  (limit 0.01)")
for r in results:
    print(f"[{'PASS' if r['ke_ratio'] < 0.01 else 'FAIL'}] {r['name']}: bar at rest, "
          f"KE_end / KE_0 = {r['ke_ratio']*100:.2f} %  (limit 1 %)")
for r in results:
    q = abs(r['impulse'] - r['dp']) / r['mv0']
    print(f"[{'PASS' if q < 0.02 else 'FAIL'}] {r['name']}: |contact impulse - momentum change| "
          f"/ m V0 = {q*100:.2f} %  (limit 2 %)")

# %%
print_section("Plot")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6.5), gridspec_kw=dict(width_ratios=[1, 1.1]))
r = finest
z0 = r['z_bot']
sc = ax1.scatter(r['xb'][:, 0] / mm, (r['xb'][:, 1] - z0) / mm, c=r['eps_p'], s=0.3,
                 cmap='viridis', rasterized=True)
fig.colorbar(sc, ax=ax1, label='equivalent plastic strain')
ax1.plot([R0 / mm, R0 / mm, 0], [0, L0 / mm, L0 / mm], color='0.6', ls=':', lw=1.2,
         label='initial bar')
ax1.plot([EXP['D'] / 2 / mm] * 2, [0, 1.5], 'r-', lw=2, label='experiment D/2, W/2, L')
ax1.plot([EXP['W'] / 2 / mm] * 2, [0.2 * L0 / mm - 0.75, 0.2 * L0 / mm + 0.75], 'r-', lw=2)
ax1.plot([0, 1.5], [EXP['L'] / mm] * 2, 'r-', lw=2)
ax1.set_aspect('equal')
ax1.set_xlabel('r (mm)'); ax1.set_ylabel('z above the struck face (mm)')
ax1.set_title(f"Final shape, {r['name']}, μ = {mu_anvil} (Δ̄ = {r['err']:.3f})")
ax1.legend(frameon=False, fontsize=8, loc='upper right')

dxs = np.array([q['dx'] for q in results]) / mm
ax2.semilogx(dxs, [q['err'] for q in results], 'o-', color='tab:red', label='this code')
for (k, v), ls in zip(PUBLISHED.items(), ('--', '-.')):
    ax2.axhline(v, color='0.5', ls=ls, lw=1, label=f'{k} ({v:.2f})')
ax2.set_xticks(dxs, [f'{d:.3g}' for d in dxs])
ax2.minorticks_off()
ax2.set_ylim(bottom=0)
ax2.set_xlabel('cell size Δr (mm)'); ax2.set_ylabel('shape error Δ̄, Eq. 7.1')
ax2.set_title('Shape error vs cell size')
ax2.legend(frameon=False)
fig.tight_layout()
fig.savefig('figures/taylor_impact_ep_axisym_friction.png', dpi=200)
print("Plot saved → figures/taylor_impact_ep_axisym_friction.png")
plt.show()
