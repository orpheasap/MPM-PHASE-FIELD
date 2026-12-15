# 04 — Eq. 4.2 error, e–Δr study, δ from contact onset

Status: partial. The full run is still to do (see "Next: full run").

Spec: `../spec.md` (Q22–Q24).

## What changed

Only `WARP/sphere_indentation_axisym.py`; the backbone is untouched.
- **Two series.**
  - `onset`: the sphere starts 2 cells above the cylinder, and δ is its travel since the first
    step with a nonzero contact force.
  - `tangent`: the earlier setup, a tangent start with geometric δ.
- **Meshes:** Δr = 20, 10, 5, 2.5, 1.25 µm, all at α = 0.9.
- **Error:** Eq. 4.2 per case, a fitted rate per series, and a log-log e–Δr plot.
- **Checks:** for `onset`, rate ≥ 0.9 and e(finest) < 5 %; roller vs contact force within 2 %.

## Results so far (2026-12-13, partial run: onset at 20, 10, 5, 2.5 µm)

| Δr | e (Eq. 4.2) | δ_m | F at δ ≈ 11.95 µm (Hertz 99.1 N) | roller vs contact |
|---|---|---|---|---|
| 20 µm | 34.6 % | 11.95 µm | 133.4 N (+35 %) | 0.5 % |
| 10 µm | 26.0 % | 11.75 µm | 124.1 N (+25 %) | 1.0 % |
| 5 µm | 26.2 % | 6.45 µm | 105.7 N (+6.6 %) | 0.5 % |
| 2.5 µm | 25.1 % | 3.15 µm | 101.1 N (+2.0 %) | 1.1 % |

Fitted rate 0.14. **Both checks FAIL** on the meshes run so far: the rate is below 0.9, and e is
25 % at 2.5 µm.

Earlier `tangent` runs, for comparison (issue 03, same physics, recomputed with Eq. 4.2):
127 / 67 / 34 % at Δr = 10 / 5 / 2.5 µm, rate 0.96, always with δ_m ≈ 12 µm.

**Reading.** Measuring δ from onset removes the one-cell offset where the user cares most, at
large δ. At 12 µm the force goes from +34 % (tangent) to +2 % at 2.5 µm, and the error there
halves with each refinement.

What remains is an excess of a few newtons at small δ. At 2.5 µm it is about 3 N around
δ = 2–4 µm, where the curve is closer to linear than to δ^{3/2}. The roller reaction matches it,
so this is quasi-static and not an impact transient. Because Eq. 4.2 normalises by F_th(δ_m),
the worst point moves to smaller δ as the mesh is refined (11.95 → 3.15 µm). So e stays near
25 % even though the absolute error |ΔF|max falls (about 10 N at 5 µm, 3.3 N at 2.5 µm).

## Next: full run

- Run `python sphere_indentation_axisym.py` from `WARP/` with nothing changed: 10 cases, about
  20–25 min. It adds onset at 1.25 µm and the whole tangent series (20 → 1.25 µm), and it
  regenerates `sphere_indentation_axisym.png`.
- The PNG now in `WARP/` is the partial plot: onset at 4 meshes, plus tangent e from issue 03.
  The full run overwrites it.
- Things to read off:
  - whether e(1.25 µm) keeps falling or stays near 25 %;
  - where δ_m lands;
  - the onset gap per case in cells (printed), which measures the early contact directly.
- If e stays near 25 %, the remaining small-δ excess is the next thing to address. Candidate:
  the nodal gap check from the planning discussion (contact only where the particle domains
  actually meet). The user wanted a light-touch fix, so ask before changing the backbone.
