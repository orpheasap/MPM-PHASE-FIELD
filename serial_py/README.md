# serial_py — serial numpy MPM

The serial (numpy) implementation of phase-field fracture with the material point method, kept as
the readable reference implementation of the algorithms. GPU results in `../WARP/` are checked
against analytic and published references instead (`../docs/adr/0002-...`).

## Cases

Each benchmark is a case folder with its drivers, a `README.md`, and `reference/`, `figures/` and
`results/` subfolders (`../docs/adr/0003-...`).

| Case | What it runs |
|---|---|
| [`notched_plate_pf/`](notched_plate_pf/README.md) | Pre-notched plate, single-field phase-field fracture, plus its resume driver. |
| [`notched_plate_el/`](notched_plate_el/README.md) | The same plate, linear elastic (no damage). |
| [`notched_plate_aniso_layer/`](notched_plate_aniso_layer/README.md) | Pre-notched plate, layered anisotropic phase field (bulk + interfacial damage), plus resume and an older scratch driver. |
| [`yvonnet_plate/`](yvonnet_plate/README.md) | Smaller anisotropic plate with Yvonnet-style toughness: hat-basis and uGIMP runs, their resumes, and the energy-budget plots. |
| [`sandbox/`](sandbox/README.md) | Scratch scripts that aren't a case. |

Run a driver from anywhere. Its output and checkpoint live in its own case's `results/`, so the
`resume*.py` drivers always find them:

```bash
python serial_py/notched_plate_pf/pre_noched_plate_PF.py
python serial_py/notched_plate_pf/resume.py
cd serial_py; python -m pytest tests     # tests run from serial_py/
```

## Layout

- `src/` — the backbone: mesh, particles, basis, quadrature, materials, phase-field model, solver
  utilities, VTK export, plots.
- `tests/` — unit tests for the backbone.
- `documentation/` — LaTeX write-ups of the explicit USL MPM phase-field algorithms.

Rules for working here: `CLAUDE.md`. Glossary: `../CONTEXT.md`.
