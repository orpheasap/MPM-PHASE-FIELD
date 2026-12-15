# %%
# Hertz indentation: a rigid sphere (d = 0.4 mm) pressed into an elastic copper cylinder
# (D = 1.0 mm, L = 0.6 mm), modelled axisymmetrically in (r, z). Since the force needed for a
# penetration delta of a rigid sphere into an elastic half-space is known,
#     F = 4/3 E / (1 - nu^2) sqrt(d / 2) delta^(3/2),
# this checks how well the grid contact predicts contact forces, for delta = 0 .. 12 um.
#
# SI units, axisymmetric uGIMP (Nairn & Guilkey 2015, src/warp_gimp_axisym.py), small-strain
# linear elasticity with the hoop component, frictionless grid contact, FLIP/PIC blend
# (alpha = 0.9). The sphere is a rigid body of particles driven down with a prescribed velocity,
# ramped smoothly from 0 to v0 over t_ramp. Axis: v_r = 0; bottom face: roller; outer side free.
# The reference is the analytic Hertz force (docs/adr/0002). Error per mesh (Eq. 4.2 of the
# source paper):
#     e = max_delta |F_sim(delta) - F_th(delta)| / F_th(delta_m),
# delta_m being the penetration where |F_sim - F_th| is largest.
#
# Two penetration conventions, as two series of cases (hard-coded) over cells of
# 20, 10, 5, 2.5 and 1.25 um:
#   'onset'   — the sphere starts 2 cells above the cylinder and delta is its travel since
#               contact onset, the first step with a nonzero contact force (the experimental
#               convention: zero at first contact). Grid contact switches on about one cell
#               before the surfaces meet; measured this way that early start is not counted as
#               penetration. This is a measurement convention; the contact algorithm is the
#               same in both series.
#   'tangent' — the sphere starts tangent to the top face and delta is its geometric
#               penetration (travel), so the early start shows up as extra force.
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
from src.warp_hencky import ElasticMaterial
from src.warp_usl_contact_axisym import run_warp_axisym_contact_solver
from src.vtk_export import write_pvd

np.set_printoptions(precision=3, suppress=True)
wp.init()
wp.set_device("cuda:0")


def print_section(title):
    divider = "=" * 70
    print(f"\n{divider}\n{title}\n{divider}")


# ----- Problem (Fig. 19): copper cylinder, rigid sphere -----
mm, um = 1e-3, 1e-6
cyl = ElasticMaterial(8.94e-6 * 1e9, 115.0e9, 0.31)     # rho kg/mm^3 -> kg/m^3
R_cyl, L_cyl = 0.5 * mm, 0.6 * mm                       # cylinder radius, height
R_s = 0.2 * mm                                          # sphere radius (d = 0.4 mm)
delta_max = 12 * um
v0, t_ramp = 1.0, 2.0e-6                                # m/s; smooth ramp 0 -> v0
alpha = 0.9                                             # FLIP fraction of the FLIP/PIC blend

E_star = cyl.E / (1.0 - cyl.nu ** 2)


def hertz_force(delta):
    """Rigid sphere on an elastic half-space (N)."""
    return 4.0 / 3.0 * E_star * np.sqrt(R_s) * np.clip(delta, 0.0, None) ** 1.5


def sphere_vz(t):
    """Prescribed sphere velocity (m/s, downward negative): 1/2 (1 - cos) ramp, then v0."""
    if t < t_ramp:
        return -v0 * 0.5 * (1.0 - np.cos(np.pi * t / t_ramp))
    return -v0


def time_for_travel(s):
    """Time at which the sphere has travelled s (s >= v0 t_ramp / 2)."""
    return s / v0 + 0.5 * t_ramp


print_section("Problem")
print(f"Cylinder: R = {R_cyl/mm:.2f} mm, L = {L_cyl/mm:.2f} mm, E = {cyl.E/1e9:.0f} GPa, "
      f"nu = {cyl.nu}, rho = {cyl.density:.0f} kg/m³, c_p = {cyl.wave_speed:.0f} m/s")
print(f"Sphere:   R = {R_s/mm:.2f} mm, rigid, frictionless")
print(f"Loading:  v0 = {v0} m/s after a {t_ramp*1e6:.1f} us ramp, delta_max = {delta_max/um:.0f} um, "
      f"alpha = {alpha}")
print(f"Hertz:    F({delta_max/um:.0f} um) = {hertz_force(delta_max):.2f} N, "
      f"a = {np.sqrt(R_s*delta_max)/um:.1f} um")

# Full run: all 10 cases, roughly 20-25 min on the GPU, most of it the two 1.25 um cases
# (~770k particles, ~100k steps each). On 2026-12-13 only the onset cases at 20, 10, 5 and 2.5 um
# were run (about 3 min); the tangent series and 1.25 um are still to do, see
# .scratch/warp-axisym-hertz/issues/04-onset-delta-and-convergence.md. For a quick check, drop
# 1.25 um from MESHES (the checks then use 2.5 um as the finest mesh).
MESHES = [20 * um, 10 * um, 5 * um, 2.5 * um, 1.25 * um]
# (series, cell size, starting gap in cells)
CASES = [("onset", dx, 2) for dx in MESHES] + [("tangent", dx, 0) for dx in MESHES]
VTK_DX = 2.5 * um              # VTK output only for this mesh
N_BLOCKS = 120                 # force histories are averaged over this many blocks of steps


def seed_lattice(h, r_max, z_lo, z_hi, keep_fn=None):
    """Particle centres of an (r, z) lattice of spacing h over [0, r_max] x [z_lo, z_hi]."""
    r = (np.arange(int(round(r_max / h))) + 0.5) * h
    z = z_lo + (np.arange(int(round((z_hi - z_lo) / h))) + 0.5) * h
    rr, zz = np.meshgrid(r, z, indexing='ij')
    xq = np.column_stack([rr.ravel(), zz.ravel()])
    if keep_fn is not None:
        xq = xq[keep_fn(xq)]
    return xq


def run_case(series, dx, gap_cells):
    name = f"{series}_dx{dx/um:g}"
    print_section(f"Case {name}: dx = {dx/um:g} um, starting gap = {gap_cells} cells")
    gap = gap_cells * dx
    pad = 2 * dx
    z0 = pad                                   # cylinder bottom (roller row)
    z_top = z0 + L_cyl
    z_c = z_top + gap + R_s                    # sphere centre
    numx = int(round(R_cyl / dx)) + 2          # axis at node column 0, pad on the outside
    numy = int(round((z_c + R_s + pad) / dx))
    mesh = Mesh(numx * dx, numy * dx, numx, numy)
    roller_row = int(round(z0 / dx))

    h = dx / 2                                  # 2 x 2 particles per cell
    x_cyl = seed_lattice(h, R_cyl, z0, z_top)
    x_sph = seed_lattice(h, R_s, z_c - R_s, z_c + R_s,
                         lambda q: q[:, 0] ** 2 + (q[:, 1] - z_c) ** 2 <= R_s ** 2)
    xq = np.concatenate([x_cyl, x_sph])
    body_id = np.concatenate([np.zeros(len(x_cyl), np.int32), np.ones(len(x_sph), np.int32)])
    n_p = len(xq)

    particles = ParticleSet(n_p)
    particles.positions = xq
    particles.volume = h * h * xq[:, 0]                       # per radian
    particles.mass = cyl.density * particles.volume           # sphere: weights its normal only
    particles.velocities = np.zeros((n_p, 2))
    particles.deformation_gradient = np.tile([1.0, 0.0, 0.0, 1.0], (n_p, 1))
    particles.set_initial_state()
    lp0 = np.tile([h / 2, h / 2], (n_p, 1))

    print(f"Grid: {numx} × {numy} cells; particles: {len(x_cyl)} cylinder + {len(x_sph)} sphere")

    # run until the sphere has travelled gap + delta_max (+ margin: contact starts early)
    t_end = time_for_travel(gap + delta_max + (0.5 * um if gap_cells > 0 else 0.0))
    nsteps = int(np.ceil(t_end / (0.5 * dx / cyl.wave_speed)))
    dtime = t_end / nsteps
    print(f"dt = {dtime:.3e} s (CFL × {dtime*cyl.wave_speed/dx:.3f}), {nsteps} steps, "
          f"t_end = {t_end*1e6:.2f} us")

    out_dir = None
    if np.isclose(dx, VTK_DX):
        out_dir = f'results/vtk_output_sphere_axisym/{name}'
        shutil.rmtree(out_dir, ignore_errors=True)
    res = run_warp_axisym_contact_solver(
        mesh=mesh, particles=particles, body_id=body_id, n_bodies=2,
        rigid=np.array([False, True]), materials=[cyl, None], rigid_vz=sphere_vz,
        dtime=dtime, time=t_end + 0.5 * dtime, alpha=alpha, roller_row=roller_row, lp0=lp0,
        vtk_output_dir=out_dir, vtk_interval=max(1, nsteps // 24))
    assert res['nsteps'] == nsteps
    if out_dir is not None:
        write_pvd(out_dir, res['vtk_entries'])
    print(f"Time loop: {res['wall_time']:.1f} s ({res['wall_time']/nsteps*1e3:.2f} ms/step)")

    # travel at the start of each step = the configuration that step's contact force acts on
    travel = np.concatenate([[0.0], -res['rigid_disp'][:-1]])
    f_c_all = -res['f_contact']                       # force on the sphere, upward
    touching = np.nonzero(res['f_contact'] != 0.0)[0]
    if len(touching) == 0:
        raise RuntimeError(f"{name}: no contact force during the run")
    k_on = touching[0]
    onset_gap = gap - travel[k_on]                    # geometric gap when the force appears
    print(f"Contact onset: step {k_on}, geometric gap {onset_gap/um:+.3f} um "
          f"= {onset_gap/dx:+.2f} cells")

    delta_all = travel - travel[k_on] if series == "onset" else travel - gap
    keep = np.arange(nsteps) >= k_on
    keep &= delta_all <= delta_max
    idx = np.nonzero(keep)[0]
    blocks = np.array_split(idx, N_BLOCKS)
    t = np.array([res['t'][b].mean() for b in blocks])
    delta = np.array([delta_all[b].mean() for b in blocks])
    f_c = np.array([f_c_all[b].mean() for b in blocks])
    f_b = np.array([res['f_roller'][b].mean() for b in blocks])
    f_h = hertz_force(delta)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(f_h > 0, (f_c - f_h) / f_h, np.nan)

    # Eq. 4.2
    diff = np.abs(f_c - f_h)
    m = int(np.argmax(diff))
    e = diff[m] / f_h[m]

    csv = f'results/sphere_indentation_axisym_{name}.csv'
    np.savetxt(csv, np.column_stack([t, delta, f_c, f_b, f_h, rel]), delimiter=',',
               header='t_s,delta_m,F_contact_N,F_roller_N,F_hertz_N,rel_err', comments='')
    print(f"History → {csv}")
    print(f"delta = {delta[-1]/um:.2f} um: F_contact = {f_c[-1]:.2f} N, F_roller = {f_b[-1]:.2f} N, "
          f"Hertz = {f_h[-1]:.2f} N")
    print(f"e (Eq. 4.2) = {e*100:.2f} % at delta_m = {delta[m]/um:.2f} um")
    return dict(name=name, series=series, dx=dx, delta=delta, f_c=f_c, f_b=f_b, f_h=f_h,
                e=e, delta_m=delta[m], onset_gap=onset_gap)


results = [run_case(*c) for c in CASES]

# %%
print_section("Checks")


def series_of(s):
    return [r for r in results if r['series'] == s]


rates = {}
for s in ("onset", "tangent"):
    rs = series_of(s)
    dxs = np.array([r['dx'] for r in rs])
    es = np.array([r['e'] for r in rs])
    rates[s] = np.polyfit(np.log(dxs), np.log(es), 1)[0]
    print(f"{s}:")
    for r in rs:
        print(f"    dx = {r['dx']/um:5.2f} um: e = {r['e']*100:7.2f} %  at delta_m = "
              f"{r['delta_m']/um:5.2f} um,  onset gap = {r['onset_gap']/r['dx']:+.2f} cells")
    print(f"    fitted rate (log e vs log dx) = {rates[s]:.2f}")

finest = min(series_of("onset"), key=lambda r: r['dx'])
print(f"[{'PASS' if rates['onset'] >= 0.9 else 'FAIL'}] onset: convergence rate "
      f"{rates['onset']:.2f}  (limit >= 0.9)")
print(f"[{'PASS' if finest['e'] < 0.05 else 'FAIL'}] onset: e(dx = {finest['dx']/um:g} um) = "
      f"{finest['e']*100:.2f} %  (limit 5 %)")
for r in results:
    q = abs(r['f_b'][-1] - r['f_c'][-1]) / r['f_c'][-1]
    print(f"[{'PASS' if q < 0.02 else 'FAIL'}] {r['name']:16s}: |F_roller - F_contact| / F_contact "
          f"at delta = {r['delta'][-1]/um:.2f} um = {q*100:.2f} %  (limit 2 %, quasi-static)")

# %%
print_section("Plot")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
d_line = np.linspace(0.0, delta_max, 200)
ax1.plot(d_line / um, hertz_force(d_line), 'k-', lw=2, label='Hertz (analytic)')
colours = {5 * um: 'tab:blue', 2.5 * um: 'tab:orange', 1.25 * um: 'tab:green'}
for r in results:
    c = next((v for k, v in colours.items() if np.isclose(k, r['dx'])), None)
    if c is None:
        continue
    ls = '-' if r['series'] == 'onset' else '--'
    ax1.plot(r['delta'] / um, r['f_c'], color=c, ls=ls, lw=1.4,
             label=f"Δr = {r['dx']/um:g} µm, {r['series']}")
ax1.set_xlabel('penetration δ (µm)'); ax1.set_ylabel('contact force F (N)')
ax1.set_title('Rigid sphere on an elastic cylinder (axisymmetric)')
ax1.set_xlim(0, delta_max / um); ax1.set_ylim(bottom=0); ax1.legend(frameon=False, fontsize=8)

for s, mk, c in (("onset", 'o-', 'tab:red'), ("tangent", 's--', '0.4')):
    rs = series_of(s)
    ax2.semilogx([r['dx'] / um for r in rs], [100 * r['e'] for r in rs], mk, color=c,
               label=f"{s} (rate {rates[s]:.2f})")
ax2.set_ylim(bottom=0)
ax2.set_xticks([m / um for m in MESHES], [f'{m/um:g}' for m in MESHES])
ax2.minorticks_off()
ax2.axhline(5, color='0.7', lw=0.8)
ax2.set_xlabel('cell size Δr (µm)'); ax2.set_ylabel('e, Eq. 4.2 (%)')
ax2.set_title('Error vs cell size (grey: 5 %)')
ax2.legend(frameon=False)
fig.tight_layout()
fig.savefig('figures/sphere_indentation_axisym.png', dpi=200)
print("Plot saved → figures/sphere_indentation_axisym.png")
plt.show()
