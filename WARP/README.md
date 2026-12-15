# WARP — GPU-parallel MPM with NVIDIA Warp

The GPU staging ground of the MPM phase-field project. Explicit MPM kernels are written in
[NVIDIA Warp](https://nvidia.github.io/warp/) and grown here step by step, aiming at a Warp port
of the anisotropic phase-field plate. Each driver is checked against an analytic or published
reference named in its header (`../docs/adr/0002-...`); the serial numpy project in
`../serial_py/` is no longer the reference.

## Cases

Each benchmark is a case folder with its drivers, a `README.md` naming its reference, and
`reference/`, `figures/` and `results/` subfolders (`../docs/adr/0003-...`).

| Case | What it runs |
|---|---|
| [`taylor_impact/`](taylor_impact/README.md) | OFHC-copper Taylor impact on a rigid anvil, frictionless and with Coulomb friction; axisymmetric uGIMP, Johnson-Cook plasticity with a Mie-Grüneisen EOS; final shape vs experiment (Nguyen et al. 2023). |
| [`two_ring_collision/`](two_ring_collision/README.md) | Two neo-Hookean rings colliding at ±30 m/s, frictionless multi-body grid contact. |
| [`stress_wave/`](stress_wave/README.md) | Disks struck by a striker at 5.6 m/s, isochromatic fringes at t = 65.9 µs: four collinear disks (frictionless), and five disks at 45° in a rigid box (Coulomb friction). After Kakouris et al. 2024 / de Vaucorbeil & Nguyen 2021. |
| [`hertz_indentation/`](hertz_indentation/README.md) | Rigid sphere pressed into an elastic cylinder, axisymmetric uGIMP; force vs the analytic Hertz force over a mesh series. |
| [`notched_plate_pf/`](notched_plate_pf/README.md) | Pre-notched plate, AT2 phase-field fracture. |
| [`yvonnet_plate/`](yvonnet_plate/README.md) | Anisotropic two-field phase-field plate, elastic and with J2 plasticity (after Li, Yvonnet et al. 2021). |

Run a driver from anywhere, in the `pepaenv` env. Its output lands in its own case's `results/`:

```bash
python WARP/taylor_impact/taylor_impact_ep_axisym.py
cd WARP; python -m pytest tests          # tests run from WARP/
```

VTK output is a `.vtp` series plus `simulation.pvd` for ParaView, written every `vtk_interval`
steps (not every step).

## Layout

- `src/` — the backbone: the Warp routines (`warp_*.py`) and the numpy setup/output helpers the
  Warp drivers use (mesh, particles, basis, quadrature, phase-field parameters, VTK, plots).
- `docs/parallel.md` — how the Warp code is written (device state, float32, atomics, kernels).
- `tests/` — unit tests for the backbone.
- `docs/musl-ep-algorithm.md` — the MUSL elasto-plastic algorithm (Johnson-Cook +
  Mie-Grüneisen) of the former numpy Taylor bar, kept as the reference for a Warp plasticity port.
- `geowarp_clone/` — local, git-ignored reference copy of
  [GeoWarp](https://doi.org/10.1016/j.advengsoft.2025.104072) (MIT), the source of the cpGIMP
  kernels. Not imported.

Rules for working here: `CLAUDE.md`. Glossary: `../CONTEXT.md`.
