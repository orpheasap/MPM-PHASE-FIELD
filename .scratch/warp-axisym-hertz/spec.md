# Axisymmetric Hertz indentation on the GPU

Agreed in a grilling session, 2026-12-13. Branch `warp-first-try`. Run in the `pepaenv` env from
`WARP/`.

## Goal

Assess how well grid contact predicts contact forces: a rigid sphere pressed into an elastic
cylinder, compared with the analytic Hertz force for penetrations δ = 0–12 µm.

## Problem (Fig. 19 of the supplied paper)

- Cylinder: D = 1.0 mm, L = 0.6 mm, E = 115 GPa, ν = 0.31, ρ = 8.94e-6 kg/mm³ (8940 kg/m³).
- Rigid sphere, d = 0.4 mm. Frictionless.
- Reference: F = 4/3 · E/(1−ν²) · √(d/2) · δ^{3/2} (≈ 99.7 N at 12 µm; a = √(Rδ) ≈ 49 µm).
- The analytic solution replaces `serial_py/` as the reference (ADR 0002).

## Decisions

| # | Decision |
|---|---|
| Q1 | In `WARP/`. |
| Q2/Q11 | Axisymmetric **uGIMP** exactly as Nairn & Guilkey (IJNME 2015, Eqs. 16–29), domain truncated at r = 0, domain size held fixed (no cpGIMP convection; no home-grown mechanics). Grid has a node column on the axis. |
| Q3 | The sphere is a body of particles in the multi-velocity grid contact (mass-gradient normals), extended to a **moving rigid body**. |
| Q4 | Prescribed sphere velocity, ½(1−cos) ramp 0 → 1 m/s over 2 µs, then constant; no artificial damping beyond the FLIP/PIC blend. One-off check at 0.5 m/s. |
| Q5 | Axis v_r = 0; bottom roller (v_z = 0); outer side free. |
| Q6 | F = contact reaction: 2π Σ m (v_corr − v_trial)/Δt over contact nodes; the roller reaction is logged as a cross-check. |
| Q7 | Frictionless. |
| Q8 | Small-strain linear elastic with the hoop component (F₃₃ from the hoop rate). |
| Q9 | Square cells 5 µm baseline, 2 × 2 particles per cell; mesh study 10 / 5 / 2.5 µm. |
| Q10 | Sphere = full half-disc of particles at the same spacing. |
| Q12 | FLIP/PIC α = 0.9; comparison run at α = 1.0. |
| Q13 | New modules `warp_gimp_axisym.py`, `warp_usl_contact_axisym.py`; frozen modules only imported. |
| Q14 | No gap: the sphere starts tangent to the top face; δ = prescribed sphere displacement. |
| Q15 | CSV per case (t, δ, F_contact, F_roller, F_Hertz, rel. error), PNG F–δ + error, VTK in `vtk_output_sphere_axisym/<case>/`. Driver `sphere_indentation_axisym.py`. |
| Q16 | One driver, hard-coded case list. |
| Q17 | Tests: closed forms vs defining integrals, partition of unity, planar limit, truncated values, radial-expansion patch. |
| Q18/Q19 | ADR 0002 (supersedes the serial_py-reference part of 0001); CLAUDE.md files updated; CONTEXT.md terms. |
| Q20 | Pass: 2.5 µm mesh within 5 % of Hertz for δ ≥ 3 µm; error falls with refinement; roller vs contact force within 2 % at 12 µm. Results reported as they are, no tuning. |
| Q21 | No new branch; not committed by the agent. |
| Q22 | (2026-12-13, after the first runs) Error per mesh is the source paper's Eq. 4.2, e = max_δ \|F_sim − F_th\| / F_th(δ_m); small-δ inconsistencies are not a concern in themselves. |
| Q23 | Convergence plot e–Δr, log-log, Δr = 20, 10, 5, 2.5, 1.25 µm. Pass: fitted rate ≥ 0.9 and e(1.25 µm) < 5 %. |
| Q24 | Contact algorithm left as is (no switch in the backbone). Driver-only remedy tried first: the sphere starts 2 cells above the cylinder and δ is measured from contact onset (first step with a contact force). The tangent / geometric-δ series is kept as the baseline. A nodal gap check is the fallback if this misses 5 %. |

## Issues

- `issues/01-axisym-ugimp-basis.md`
- `issues/02-axisym-contact-solver.md`
- `issues/03-hertz-driver-and-runs.md`
- `issues/04-onset-delta-and-convergence.md`
