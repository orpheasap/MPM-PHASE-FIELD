# 03 — Hertz indentation driver and runs

Status: superseded by `04-onset-delta-and-convergence.md` (Eq. 4.2 error, e–Δr study, onset δ).
The results below are the first runs (tangent start, geometric δ, old error measure).

Spec: `../spec.md` (Q4, Q9, Q12, Q14–Q16, Q20).

## What was built

`WARP/sphere_indentation_axisym.py`: Fig. 19 geometry in SI, the sphere tangent to the top face
at t = 0, a ½(1−cos) velocity ramp from 0 to 1 m/s over 2 µs, run until δ = 12 µm (t_end = 13 µs),
dt = 0.5 Δx/c_p. Hard-coded cases: Δr = 10, 5 and 2.5 µm at α = 0.9, and 5 µm at α = 1.0. Force
histories are block-averaged (120 blocks) into `sphere_indentation_axisym_<case>.csv`, plotted in
`sphere_indentation_axisym.png`, with VTK in `vtk_output_sphere_axisym/<case>/`.

## Results (2026-12-13)

| Case | F at δ = 11.95 µm | Hertz | mean rel. err (δ ≥ 3 µm) | early-contact offset |
|---|---|---|---|---|
| Δr = 10 µm, α = 0.9 | 225.0 N | 99.1 N | 200 % | 8.70 µm = 0.87 cells |
| Δr = 5 µm, α = 0.9 | 165.2 N | 99.1 N | 114 % | 4.85 µm = 0.97 cells |
| Δr = 2.5 µm, α = 0.9 | 132.7 N | 99.1 N | 57 % | 2.56 µm = 1.03 cells |
| Δr = 5 µm, α = 1.0 | 165.2 N | 99.1 N | — | 4.86 µm = 0.97 cells |

Checks:
- **FAIL**: Δr = 2.5 µm within 5 % of Hertz for δ ≥ 3 µm (max 118 %, 34 % at 12 µm).
- PASS: the error falls with refinement, roughly halving with Δr.
- PASS: the roller reaction matches the contact force within 0.1–0.5 % at 12 µm (quasi-static).
- α = 0.9 vs 1.0: within 0.2 % of F_Hertz, so the PIC damping does not drive the result.
- One-off quasi-static check (driver edited to v0 = 0.5 m/s, Δr = 5 µm, then restored): F differs
  from the 1 m/s run by at most 5 % of F_Hertz for δ ≥ 3 µm (162.3 vs 165.2 N at 12 µm); the
  roller and contact forces agree to 0.07 %.

## Diagnosis

The mechanics look right. The forces balance, the result doesn't depend on rate or damping, and
the basis passes its tests. The error is the known early contact of multi-velocity grid contact:
contact acts at every node both bodies reach, about one cell before the surfaces touch. So:

- F_sim ≈ F_Hertz(δ + ~1 cell): the offset is 0.87–1.03 cells on every mesh;
- at small δ, F grows linearly, like a flat punch of radius a_eff ≈ √(2RΔr). For example, at
  Δr = 2.5 µm and δ = 0.41 µm, 2E*·a_eff·δ = 3.2 N, against 3.6 N simulated.

Nothing was tuned. Getting within 5 % needs a contact-detection criterion that switches contact on
only when the surfaces actually meet, which changes the contact algorithm. That is a decision for
the user. Options include Nairn's displacement or volume checks (Nairn 2013), a gap/cut-off
distance from the particle positions, or penalty contact against the analytic sphere (option (b)
of Q3).
