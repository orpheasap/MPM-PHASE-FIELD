# Hertz indentation — axisymmetric

A rigid sphere (d = 0.4 mm) is pressed 0–12 µm into an elastic copper cylinder (D = 1.0 mm,
L = 0.6 mm), modelled axisymmetrically in (r, z). Axisymmetric uGIMP (Nairn & Guilkey 2015),
small-strain elasticity with the hoop component, frictionless grid contact against a moving rigid
body.

**Reference:** the analytic Hertz force F = 4/3 E/(1−ν²) √(d/2) δ^(3/2). The driver runs a
mesh-refinement series (cells of 20 down to 1.25 µm) under two penetration conventions. It prints
PASS/FAIL on the convergence rate, on the error at the finest mesh, and on the roller-reaction
consistency.

| File | What it does |
|---|---|
| `sphere_indentation_axisym.py` | Runs every mesh of both series, prints the checks, plots force against penetration. |

```bash
python WARP/hertz_indentation/sphere_indentation_axisym.py
```

**Output:** `results/vtk_output_sphere_axisym/<series_dx>/`,
`results/sphere_indentation_axisym_<series_dx>.csv`; plot in
`figures/sphere_indentation_axisym.png`.
