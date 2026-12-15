# WARP — GPU sub-project

`WARP/` is where this project's MPM is grown on the GPU with NVIDIA Warp. The aim is a Warp port
of the anisotropic phase-field plate; the elastic copper Taylor bar is the warm-up. WARP is now the
main line of development: each driver is checked against an analytic or published reference that
it names in its header, not against `../serial_py/` — see
`../docs/adr/0002-warp-results-are-checked-against-analytic-and-published-references.md`
(superseding that part of `../docs/adr/0001-warp-is-a-gpu-staging-ground.md`).

## Project rules

### Self-contained

- Drivers live in case folders, `WARP/<case>/`, each starting with the case-folder bootstrap header
  (`../docs/adr/0003-each-benchmark-is-a-case-folder.md`). A new benchmark gets a new case folder,
  with `README.md`, `reference/`, `figures/` and `results/`, laid out like the existing ones. Tests
  are run from `WARP/` (`python -m pytest tests`).
- Code here imports only from `WARP/src/` (and third-party packages). Never import from
  `../serial_py/src/`; if a serial helper is needed, copy it into `WARP/src/`.
- `geowarp_clone/` is a read-only, git-ignored reference copy of GeoWarp (MIT). Never import from
  it and never edit it. Routines ported from it are copied into `WARP/src/` with a header crediting
  GeoWarp (Zhao et al. 2026, MIT).

### The WARP backbone and when it freezes

`WARP/src/` holds two generations of code:

- **The numpy helpers** (`mesh2D.py`, `particle.py`, `lagrange_basis.py`, `quadrature.py`,
  `phasefield.py`, `vtk_export.py`, `plot_utils.py`): host-side setup and output used by the Warp
  drivers. Frozen: only additive changes. (The numpy Taylor bar `CopperTaylorImpact.py` and its
  `material.py` / `solver1.py` were removed on 2026-10-25; they live in git history.)
- **The Warp backbone** (`warp_*.py`). It **may be refactored freely until the first milestone —
  the elastic Taylor impact passing its checks — is reached.** From then on it follows the same
  additive rule as `serial_py/src/`: new capabilities arrive as new modules or functions, existing
  signatures and behaviour stay untouched, and every Warp driver keeps running. Record the freeze
  date here when it happens.

Freeze date: **2026-10-25** — the elastic Taylor bar passed all three checks (energy drift < 5 %
after refining to 0.5 mm cells, commit `7a1c629`). `warp_gimp.py`, `warp_hencky.py` and
`warp_usl.py` now take additive changes only; new capabilities go into new `warp_*.py` modules.
The elastic Taylor driver `taylor_impact/CopperTaylorImpact_warp.py` that reached this milestone
was replaced on 2026-12-15 by the elastoplastic axisymmetric `taylor_impact_ep_axisym.py`; it
lives in git history (last at commit `01a198e`). The backbone it used stays.

### Drivers hard-code their choices

As in `serial_py/`: no runtime flags, basis selectors or config switches. A driver picks its kernels,
material, transfer scheme and output by hard-coding them; switching is done by editing the driver.

### Parallel conventions

Read `docs/parallel.md` before writing or changing any kernel.

## Environment

Run everything in the `pepaenv` conda env (warp-lang 1.18, pyvista, meshio; CUDA device present).
The default `python` on this machine has none of these.

## Docs

- `README.md` — what WARP is and how to run it.
- `docs/parallel.md` — device, precision, kernel and host-sync conventions.
- `docs/musl-ep-algorithm.md` — the MUSL elasto-plastic algorithm of the former numpy
  `CopperTaylorImpact.py` (removed; see git history), kept as the reference for a Warp plasticity
  port.
- `docs/plastic_aniso_layer_PF_MPM_explicit.tex/.pdf`: theory for the plastic Yvonnet plate. Kept
  local on purpose (git-ignored) until the project documentation moves into a wiki; don't start
  tracking them.
- Glossary: the root `../CONTEXT.md` (single context — use its terms, e.g. *rigid wall*,
  *particle domain*, *convected particle domain*, *pad ring*).
