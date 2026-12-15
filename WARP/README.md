# WARP — GPU-parallel MPM with NVIDIA Warp

The GPU staging ground of the MPM phase-field project. Explicit MPM kernels are written in
[NVIDIA Warp](https://nvidia.github.io/warp/) and grown here step by step, aiming at a Warp port
of the anisotropic phase-field plate. Each driver is checked against an analytic or published
reference named in its header (`../docs/adr/0002-...`); the serial numpy project in
`../serial_py/` is no longer the reference.

## Drivers

| Driver | Backbone | What it runs |
|---|---|---|
| `CopperTaylorImpact_warp.py` | Warp (`src/warp_*.py`) | Elastic copper Taylor bar, USL with FLIP/PIC blend, Hencky elasticity, cpGIMP basis, rigid wall. |
| `2RingCollision.py` | Warp (`src/warp_*.py`) | Two neo-Hookean elastic rings colliding at ±30 m/s, frictionless multi-body grid contact, USL with FLIP/PIC blend, cpGIMP basis, no walls. |
| `stress_wave_collinear.py` | Warp (`src/warp_*.py`) | Four collinear linear elastic disks (r = 50 mm) struck by a thin striker at 5.6 m/s, frictionless grid contact; isochromatic fringes at t = 65.9 μs (after Kakouris et al. 2024 / de Vaucorbeil & Nguyen 2021). |
| `stress_wave_45deg_frictional.py` | Warp (`src/warp_*.py`) | Five disks (r = 50 mm) packed at 45° in a rigid box, bottom-right disk struck by a thin striker at 5.6 m/s; Coulomb friction μ = 0.5 between bodies, frictionless box (static rigid body); isochromatic fringes at t = 65.9 μs. |
| `sphere_indentation_axisym.py` | Warp (`src/warp_*.py`) | Rigid sphere (d = 0.4 mm) pressed 0–12 µm into an elastic copper cylinder, axisymmetric uGIMP (Nairn & Guilkey 2015), frictionless grid contact against a moving rigid body; contact force vs the analytic Hertz force at cells of 10, 5 and 2.5 µm. |

Run from this directory, in the `pepaenv` env:

```bash
python CopperTaylorImpact_warp.py
```

VTK output is a `.vtp` series plus `simulation.pvd` for ParaView, written every `vtk_interval`
steps (not every step).

## Layout

- `src/` — the backbone: the Warp routines (`warp_*.py`) and the numpy setup/output helpers the
  Warp drivers use (mesh, particles, basis, quadrature, phase-field parameters, VTK, plots).
- `docs/parallel.md` — how the Warp code is written (device state, float32, atomics, kernels).
- `docs/musl-ep-algorithm.md` — the MUSL elasto-plastic algorithm (Johnson-Cook +
  Mie-Grüneisen) of the former numpy Taylor bar, kept as the reference for a Warp plasticity port.
- `geowarp_clone/` — local, git-ignored reference copy of
  [GeoWarp](https://doi.org/10.1016/j.advengsoft.2025.104072) (MIT), the source of the cpGIMP
  kernels. Not imported.

Rules for working here: `CLAUDE.md`. Glossary: `../CONTEXT.md`.
