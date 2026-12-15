# Parallel conventions for the Warp backbone

How Warp code in `WARP/src/` is written. These are implementation conventions, not domain terms —
domain vocabulary lives in the root `CONTEXT.md`.

## State lives on the device

- Particles are seeded on the host with the numpy backbone (particle mesh, Gauss points) and
  uploaded to `wp.array`s **once**, before the time loop.
- The whole time loop runs on the device. The host does not read particle or grid data inside a
  step.
- The host copies data back (`.numpy()`) **only on output steps**: VTK snapshots, tracked-particle
  samples, energy samples — all on the same `vtk_interval`. Explicit steps between outputs make no
  host round-trips.
- At the end of the run, one final copy feeds the post-processing (metrics, plots).

## Precision

- **float32** throughout: `wp.float32`, `wp.vec2`, `wp.mat22`, `wp.mat33`. Do not mix in
  `float64`; a kernel that needs it is a decision to raise, not to slip in.
- Kernels ported from GeoWarp are retyped from `float64`/`vec2d`/`mat33d`. GeoWarp's `+1e-8`
  cell-index nudges are below float32 resolution and become no-ops; that is accepted.

## Reproducibility

Runs are reproducible **to round-off, not bitwise**. P2G scatters with `wp.atomic_add`, whose order
varies between launches, so float32 results differ in the last bits from run to run. Checks and
tests compare with tolerances, never with equality.

## Kernel shape

- **One thread per particle** for P2G, G2P and constitutive updates; **one thread per node** for
  grid reset and grid updates (momentum update, rigid wall).
- P2G loops over the particle's 3×3 cpGIMP stencil from its lower-left support corner (GeoWarp
  style) and writes nodal quantities with `wp.atomic_add`. G2P loops over the same stencil and only
  reads the grid, so it needs no atomics for grid data; per-step scalar diagnostics (e.g. φ_max,
  viscous dissipation) may still be reduced into a per-step device array with `wp.atomic_max` /
  `wp.atomic_add`.
- Nodes are indexed flat: `ix + iy * (n_grid_x + 1)`.
- The background grid has **square cells** (one `dx`) — the cpGIMP kernel assumes it.
- Shape functions are `@wp.func`s shared by P2G and G2P, so both see the same weights.

## Module layout

- `warp_gimp.py` — cpGIMP weights/gradients and the convected, clamped particle-domain update
  (ported from GeoWarp).
- `warp_hencky.py` — Hencky elastic stress and the elastic material parameters.
- `warp_usl.py` — the USL step kernels and the `run_warp_solver` time loop.
- `warp_phasefield.py` — AT2 `@wp.func`s (g, g′, w, w′) and the bulk-damage kernels
  `grid_phase_project` and `damage_residual`. Each sits behind a device-wide barrier (∇φ needs
  every φ_I, the φ update needs every F_I), so each is its own kernel.
- `warp_small_strain.py` — plane-strain elasticity matrix and `stress_update_pf` (small-strain
  hypoelastic ε, σ₀, degraded σ, history field).
- `warp_usl_pf.py` — the USL step kernels with bulk damage and nominal traction, and the
  `run_warp_pf_solver` time loop.
- `warp_usl_aniso.py` — the two-field (bulk damage d + anisotropic interfacial damage α) USL step
  of the Yvonnet plate, SI units, plane stress: two-field reset, `p2g_aniso`,
  `grid_two_field_project`, `damage_residual_two_field` (one gather of ∇d, ∇α, d̃, α̃; scatters
  F^d and F^α; writes both crack surface energies), `grid_update_aniso`, `g2p_aniso`, the
  total-strain `stress_update_aniso` (σ₀ = C_a(α) : ε recomputed each step), and the
  `run_warp_aniso_solver` time loop.
- `warp_usl_aniso_plast.py` — the elastoplastic Yvonnet plate: plane-stress J2 plasticity with
  linear isotropic hardening on the effective stress. The `plane_stress_return` `@wp.func` (a
  closest-point return with the full C_a(α), Newton on the plastic multiplier, fixed iteration
  cap), the `stress_update_aniso_plast` kernel (plastic strain, equivalent plastic strain,
  elastic strain εe, per-step plastic work and maximum equivalent plastic strain on the
  device), and the `run_warp_aniso_plast_solver` time loop. Every other step kernel is imported unchanged from
  `warp_usl_aniso.py`; `damage_residual_two_field` is fed εe in place of ε.
- `warp_neohookean.py` — compressible neo-Hookean (Bonet & Wood / Simo) plane-strain `@wp.func`s
  `neohookean_cauchy_stress` and `neohookean_energy_density` (3×3 F, F₃₃ = 1), and the
  `stress_update_neohookean` kernel (same signature as `warp_usl.stress_update`).
- `warp_usl_contact.py` — frictionless multi-body grid contact, USL: per-body nodal fields as flat
  arrays indexed `b * n_nodes + node` (`n_bodies` is an argument), `reset_grid_bodies`,
  `p2g_bodies` (mass, momentum, internal force and n̂ = Σ m_p ∇φ_I(x_p) into the particle's own
  body slot), `grid_update_contact` (one thread per node: momentum update, contact nodes,
  centre-of-mass velocity, per-body outward normal n = +n̂/|n̂| — n̂ points out of the body —,
  contact or release; the contact force on body 0 is accumulated per step on the device),
  `g2p_bodies`, and the `run_warp_contact_solver` time loop. Added alongside: the
  `stress_update_linear_elastic` kernel (small strain, λ and μ read per particle) and the
  `run_warp_contact_solver_linear` time loop, where every body has its own linear elastic material
  and the VTK output carries the isochromatic fringe (`vtk_export.write_particles_vtp_fringe`).
- `warp_usl_contact_friction.py` — multi-body grid contact with Coulomb friction (Bardenhagen et
  al. 2001: stick or slip by μ′ = min(μ, |C|/D)) and static rigid bodies: `p2g_bodies_rigid`
  (a rigid particle scatters only a presence weight and n̂), `grid_update_contact_friction` (one
  thread per node; at a node a rigid body reaches, v_cm = 0 and every deformable body is judged
  along −n̂_rigid with `mu_rigid`, otherwise as `grid_update_contact` with `mu`; the energy the
  contact forces dissipate is summed per step on the device), `g2p_bodies_rigid` (skips rigid
  particles), and the `run_warp_contact_solver_friction` time loop (linear elastic bodies, fringe
  VTK output).
- `warp_gimp_axisym.py` — axisymmetric uGIMP after Nairn & Guilkey (2015), transcribed as
  written: `ugimp_planar_1d`, `ugimp_axisym_r` (S_r, dS_r and T_r = S_planar / r_p, with the
  truncated domain at the axis), `axisym_stencil_origin` (clamped to the axis column) and
  `axisym_ugimp_stencil` (all 3 + 3 nodes in one `vec15`). Domains keep their seeded size.
- `warp_usl_contact_axisym.py` — axisymmetric (r, z) USL with frictionless grid contact against
  moving rigid bodies: `p2g_axisym` (per-radian mass, hoop term σ_θθ T_ip in the internal force),
  `grid_update_contact_axisym` (rigid nodes take the prescribed velocity; axis v_r = 0 and a
  roller row; per-step contact and roller forces × 2π on the device; relative mass and normal
  thresholds, since per-radian masses are ~1e-12 kg), `g2p_axisym` (F₃₃ updated by the hoop
  rate; rigid particles translate), and `run_warp_axisym_contact_solver`. The stress update is
  `warp_usl_contact.stress_update_linear_elastic`, unchanged: with F₃₃ ≠ 1 it gives σ_θθ.
- `warp_usl_ep_axisym.py` — axisymmetric (r, z) USL with a Johnson-Cook / Mie-Grüneisen
  elastoplastic material (no damage, no temperature, Γ₀ = 0) striking static rigid bodies.
  `JohnsonCookMaterial`, the `mie_gruneisen_mean_stress` and `johnson_cook_flow_stress`
  `@wp.func`s, `p2g_axisym_ep` (as `p2g_axisym`, but the contact normal comes from the in-plane
  mass, n̂ = Σ (m_p / r_p) ∇S: the per-radian Σ m_p ∇S of `p2g_axisym` tilts a flat surface's
  normal toward the axis), `grid_update_contact_axisym_ep` (static rigid bodies, no roller, normal
  with n_r = 0 on the axis column), `grid_update_contact_axisym_ep_friction` (the same with
  Coulomb friction, `warp_usl_contact_friction.friction_correction`, μ_rigid against a rigid body;
  per-step contact work × 2π on the device), `g2p_axisym_ep` (as `g2p_axisym`, also storing the 3×3
  velocity gradient with L_θθ = v_r/r; rigid particles stay put), `stress_update_jc_axisym`
  (full 3×3 hypoelastic update: SVD polar decomposition, radial return on
  the rotation-free deviatoric stress, rotation back; per-step plastic work × 2π on the device),
  and the `run_warp_axisym_ep_solver` / `run_warp_axisym_ep_solver_friction` time loops.
- `phasefield.py` — host-side phase-field constants, copied from `serial_py/src/phasefield.py`.

New capabilities arrive as new `warp_*.py` modules or new functions (after the freeze, see
`../CLAUDE.md`).
