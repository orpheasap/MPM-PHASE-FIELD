# 01 — Two elastic rings colliding: frictionless multi-body contact on the GPU

Status: done (awaiting review)

**Spec:** the `## Spec` section below holds every physics, kernel, output and check decision
(agreed in a grilling session, 2026-12-08). Read `WARP/CLAUDE.md` and `WARP/docs/parallel.md`
first. The geometry is `temp/2rings_geometry.md`; the contact algorithm is
`temp/frictionless_contact_formulation.md` (USL, Steps A–E). Everything that is not contact
(cpGIMP basis, convected clamped particle domain, FLIP/PIC blend, seeding, output style) comes
from `WARP/CopperTaylorImpact_warp.py` and `WARP/src/warp_usl.py`.
Branch: `warp-first-try`. Run in the `pepaenv` conda env from `WARP/`.

**What to build:** A researcher runs `python 2RingCollision.py` from `WARP/` and gets two
identical elastic rings (annuli) flying at each other at 30 m/s, colliding through frictionless
grid contact and bouncing apart. The run writes a ParaView series with a body id per particle, an
energy-history CSV and a contact-force CSV, and ends by printing the energy balance.

Only new files, one appended writer and doc additions. Every existing `WARP/src/warp_*.py`
module and every existing driver stay **untouched** (backbone frozen since 2026-10-25).

- `WARP/src/warp_neohookean.py` (new): compressible neo-Hookean `@wp.func`s (stress, energy)
  and a `stress_update_neohookean` kernel.
- `WARP/src/warp_usl_contact.py` (new): the multi-body contact USL step kernels and
  `run_warp_contact_solver(...)`.
- `WARP/src/vtk_export.py`: **append** `write_particles_vtp_contact` (fields of
  `write_particles_vtp_elastic` plus `body_id`).
- `WARP/2RingCollision.py` (new): the driver, modelled on `CopperTaylorImpact_warp.py`.
- `WARP/tests/test_warp_neohookean.py` and `WARP/tests/test_warp_usl_contact.py` (new).
- `WARP/docs/parallel.md`: add both new modules to the module list (additive).
- `WARP/README.md`: add a row for `2RingCollision.py` to the Drivers table (additive).

## Spec

### Units, material, geometry
- **SI throughout** (m, kg, s, Pa). Convert the geometry file's mm to m in the driver.
- K = 121.7e6 Pa, G = 26.1e6 Pa, ρ = 1010 kg/m³ (= 1010e-12 kg/mm³), v₀ = 30 m/s.
  The driver derives E = 9KG/(3K+G) ≈ 73.1 MPa and ν = (3K−2G)/(2(3K+G)) ≈ 0.40 and builds
  the existing `ElasticMaterial(rho, E, nu)` from `src.warp_hencky` (for λ, μ and the P-wave
  speed); it does not use the Hencky stress.
- **Constitutive model: compressible neo-Hookean (Bonet & Wood / Simo), plane strain, F₃₃ = 1:**
  σ = (μ/J)(b − I) + (λ ln J / J) I,  ψ = μ/2 (tr b − 3) − μ ln J + λ/2 (ln J)², b = F Fᵀ,
  computed with the 3×3 `F` (F₃₃ = 1). Energy is per unit reference volume.
- Domain [0, 0.200] × [0, 0.150] m. Ring 1 (left) centre (0.050, 0.075), v = (+v₀, 0); ring 2
  (right) centre (0.150, 0.075), v = (−v₀, 0). r_in = 0.030, r_out = 0.040 m. No initial rotation.

### Discretisation
- Background grid exactly the domain: **dx = 0.5 mm**, 400 × 300 cells (square cells, as cpGIMP
  needs). **No walls** (no rigid wall, no essential BCs). Particle domains are clamped to
  [dx, L − dx] in both directions, as in `run_warp_solver`.
- **Seeding:** for each ring, a Cartesian particle mesh (`src.mesh2D.Mesh`) over the ring's
  bounding box with 0.25 mm elements, 1 Gauss point each (→ 2 × 2 particles per grid cell); keep
  only points with r_in ≤ ‖x − c‖ ≤ r_out. Volume = element area, mass = ρ·volume. lp0 = half the
  particle-mesh element in each direction. Ring 1 particles get body id 0, ring 2 body id 1.
- dt = 0.5 · dx / wave_speed (≈ 0.64 µs). **Fixed small end time T = 0.5 ms** to begin with
  (first contact is at ≈ 0.33 ms); it is a hard-coded constant the researcher will raise later.
- FLIP/PIC blend **α = 0.99**, as in the reference.

### Contact (follow `temp/frictionless_contact_formulation.md` literally)
- **Number of bodies is general** in the backbone: per-body nodal fields stored as flat arrays
  indexed `b * n_nodes + node`; `n_bodies` is an argument. The driver hard-codes 2.
- `p2g_bodies` (one thread per particle): scatter into the particle's own body slot the mass,
  momentum, internal force −V σ ∇φ, and the mass gradient n̂ = Σ m_p ∇φ (Step A, items 2–7).
- `grid_update_contact` (one thread per node; everything is node-local so it is one kernel):
  per body, momentum update and trial velocity ṽ⁽ᵇ⁾ (items 9, 11); system mass and momentum
  (12–13); a node is a **contact node** if more than one body has m⁽ᵇ⁾ > GRID_MASS_EPS; there,
  v_cm = system momentum / system mass, **per-body outward normal** n⁽ᵇ⁾ = −n̂⁽ᵇ⁾/|n̂⁽ᵇ⁾| (each body
  its own normal — not the collinear variant; guard |n̂| ≈ 0 by skipping the correction),
  α = (ṽ⁽ᵇ⁾ − v_cm)·n⁽ᵇ⁾, correct ṽ⁽ᵇ⁾ − α n⁽ᵇ⁾ if α ≥ 0 (contact), leave it if α < 0 (release).
  Write per-body grid_v_old (= v⁽ᵇ⁾ᵗ) and grid_v_new (corrected). Nodes with no mass for a body
  get zero velocity for that body.
- **Contact force history:** per step, accumulate on the device the momentum removed from
  body 0 at contact nodes divided by dt (a vec2 or its x-component; per unit thickness).
- `g2p_bodies` (one thread per particle): identical to `g2p` in `warp_usl.py` but reading only
  the particle's own body slot. Then `update_gimp_lp_2d` (reused unchanged) and the neo-Hookean
  stress update.
- Early contact (supports overlapping before surfaces touch) is accepted; it is a known artefact
  recorded in `CONTEXT.md` under *contact node*. No gap/penetration check.

### Outputs
- VTK every `vtk_interval` steps to `vtk_output_2rings/` with `write_particles_vtp_contact`
  (velocity, stress, J, body_id) and `simulation.pvd` via `write_pvd`.
- `energy_history_contact.csv`: time, kinetic, elastic, total, overall and per body (J/m).
- `contact_force_history.csv`: time, contact force on body 0 (N/m).
- Initial and final configuration plots with `plot_mpm_domain`, as in the reference driver.

### Checks (energy balance only)
- Print E_kin, E_el, E_tot at start and end, and the drift |E_tot(end) − E_tot(0)| / E_kin(0)
  with PASS/FAIL against 5 %. No momentum, symmetry, rebound or edge checks.

### Tests
- neo-Hookean: σ = 0 and ψ = 0 at F = I; σ symmetric; for a small strain it matches linear
  elasticity (and the Hencky stress) to tolerance; σ agrees with a finite-difference derivative
  of ψ (σ = (1/J) ∂ψ/∂F Fᵀ).
- contact grid kernel on a hand-built node set: two bodies approaching along a normal → normal
  relative velocity removed, tangential velocity unchanged; two bodies separating → untouched;
  a node with one body → untouched; system momentum at a contact node conserved when the two
  normals are exactly opposite.
- Tolerances, never equality (`docs/parallel.md`).

**Acceptance criteria:**
- [x] `python 2RingCollision.py` runs to completion (T = 0.5 ms) in `pepaenv` on the CUDA device
      (headless with `MPLBACKEND=Agg`).
- [x] `vtk_output_2rings/simulation.pvd` opens and shows the rings in contact by the end, each
      particle carrying `body_id`.
- [x] `energy_history_contact.csv` and `contact_force_history.csv` are written; the contact force
      is zero before ≈ 0.3 ms and nonzero after.
- [x] The energy-balance check prints its numbers and pass/fail. Whether or not it passes, report
      in `## Comments`: the numbers, particle count, nsteps, dt, ms/step, the first step with a
      nonzero contact force, and the peak contact force.
- [x] No host↔device copies inside the time loop except on output steps.
- [x] `python CopperTaylorImpact_warp.py` still runs.
- [x] `git diff -- WARP/src/` shows only the two new modules and the appended VTK writer.
- [x] New and existing WARP pytests pass (`pytest tests` from `WARP/`).

## Comments

### 2026-12-08 — implementation (agent)

**One departure from the spec, agreed with the researcher before it was made: the normal sign.**
The formulation (§2.3) says n̂ = Σ m_p ∇φ_I(x_p) "points into the body", so n = −n̂/|n̂|.
With our cpGIMP gradients, which are taken with respect to the particle position, n̂ points **out**
of the body. It is minus the gradient of the mass field. On a block of particles the right-edge node
gave n̂ = (+4000, 0). Taken literally, −n̂/|n̂| is inward, and contact and release swap.
- Literal run (n = −n̂/|n̂|): first contact force at 0.343 ms, after the surfaces had already
  overlapped. Energy drift 10.8 % (FAIL); mean v_x +25.31 / −24.84 m/s (asymmetric).
- Agreed: **n = +n̂/|n̂|** in `grid_update_contact`. The reason is in the module header and in
  `docs/parallel.md`. `test_p2g_nhat_points_out_of_the_body` pins the direction, and the
  hand-built contact tests use the real convention. `temp/frictionless_contact_formulation.md` §2.3
  is **not** edited; it still states the wrong direction.

Other notes:
- `plot_mpm_domain` is called with `mesh.element[:0]`, i.e. without the 400 × 300 cell outlines.
  `plot_mesh` draws one `ax.plot` per element (120 000 calls), which would be slow and paint the
  axes black.
- Contact force = the x-component of the momentum removed from body 0 at contact nodes, divided
  by dt. It is positive while the left ring is pushed back. The device stores the full vec2.
- Seeding is vectorised over the `Mesh` elements (same Q4 Gauss-point formula as the reference
  loop).
- `GRID_MASS_EPS` is imported unchanged from `src.warp_usl`. Bodies with m ≤ GRID_MASS_EPS at a
  node are left out of the system mass and momentum.

**Results** (`python 2RingCollision.py`, pepaenv, RTX 4060 Laptop, `MPLBACKEND=Agg`):
- Particles: 70 416 (35 208 per ring); total mass 4.4450 kg/m (exact annuli 4.4422).
- dt = 6.351e-7 s (0.5 CFL, P-wave speed 393.64 m/s); nsteps = 787 (T = 0.5 ms).
- Time loop 4.37 s → **5.56 ms/step** incl. output (41 VTK snapshots, every 20 steps).
- First nonzero contact force: **step 500, t = 0.3176 ms**. Early-contact estimate, supports
  overlapping: 0.3167 ms; surfaces touch at 0.333 ms. The force is exactly 0 for t < 0.3 ms and
  nonzero on 288 steps after.
- Peak contact force: **2.139e5 N/m at t = 0.367 ms**. The rings are still in contact at T:
  45.5 kN/m, and the outermost particle centres are 0.67 mm apart at x ≈ 100 mm.
- Energy: start E_kin = 2000.25, E_el = 0, E_tot = 2000.25 J/m; end E_kin = 1633.47,
  E_el = 323.86, E_tot = 1957.33 J/m → **drift 2.15 % of E_kin(0): PASS** (limit 5 %).
  Per body at the end: 978.67 / 978.67 J/m (symmetric); mean v_x +23.80 / −23.80 m/s.
- Final J range [0.886, 1.050].
- `vtk_output_2rings/simulation.pvd`: 41 steps; point arrays velocity, von_mises, pressure, J,
  body_id.
- Host↔device copies happen only in `output()` (t = 0, every `vtk_interval`, last step) plus
  the one final copy.
- `python CopperTaylorImpact_warp.py`: still runs; all three checks PASS (drift 4.46 %).
- `git diff -- WARP/src/`: only `vtk_export.py` (+26 lines, `write_particles_vtp_contact`
  appended). New untracked files: `warp_neohookean.py`, `warp_usl_contact.py`.
- `pytest tests` from `WARP/`: 44 passed (12 new: 6 neo-Hookean, 6 contact).

