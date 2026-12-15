# 01 — Axisymmetric uGIMP basis (Nairn & Guilkey 2015)

Status: done (awaiting review)

Spec: `../spec.md` (Q2, Q11, Q17).

## What was built

- `WARP/src/warp_gimp_axisym.py` (new): `ugimp_planar_1d`, `ugimp_axisym_r` (Eqs. 19, 24, 27 and
  the truncated forms 20, 21, 25, 26, 28, 29), `axisym_stencil_origin` (r origin clamped to the
  axis column; `floor` rather than `int()`, which rounds toward zero), `axisym_ugimp_stencil`.
  The stencil is the same 3 × 3 node block as cpGIMP, since S_r reaches ±(Δr + h_p).
- `WARP/tests/test_warp_gimp_axisym.py` (new), 6 tests, all passing:
  - closed forms (device) vs the defining integrals (Eq. 17, Eq. 23, T = ∫N dr / ∫r dr) by
    Gauss quadrature on the host, at 75 radial positions including truncated domains;
  - no node outside the 3 × 3 block has weight;
  - ΣS = 1, ΣdS = 0;
  - truncated values at the axis;
  - far from the axis (n_i = 500) the r-functions approach planar uGIMP, and the z-part equals
    the existing cpGIMP z weights with a fixed domain;
  - radial-expansion patch v_r = c r: ε_rr = ε_θθ = c everywhere, truncation included.

The quadrature test confirms the paper's closed forms as printed (the T_ip⁽⁰⁾ "x_p" in Eq. 28 is
read as ξ_p).
