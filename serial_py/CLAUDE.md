# serial_py — serial numpy sub-project

`serial_py/` is the project's serial (numpy) MPM: the phase-field and anisotropic phase-field
plates, the Yvonnet plate, and their resume drivers. It is kept as the **readable reference
implementation** of the algorithms, the place to read how a method works without GPU machinery.
It is no longer the oracle for Warp results (`../docs/adr/0002-...`) and is not extended to mirror
WARP features. It is not frozen: drivers and layout may change, but `src/` stays additive (below).
See `../docs/adr/0003-each-benchmark-is-a-case-folder.md`.

## Project rules

### Self-contained

- Drivers live in case folders, `serial_py/<case>/`, each starting with the case-folder bootstrap
  header (`../docs/adr/0003-...`). Tests are run from `serial_py/` (`python -m pytest tests`).
- Code here imports only from `serial_py/src/` (and third-party packages). Never import from
  `../WARP/`.

### `src/` is an additive backbone

`src/` is the backbone library: reusable routines only. Changes to it must be **purely additive**.
Every existing driver (all the `.py` files in the case folders: `notched_plate_pf/`,
`notched_plate_el/`, `notched_plate_aniso_layer/`, `yvonnet_plate/`, `sandbox/`) must keep running
with the same results — including drivers written before a new
feature existed.

The reason is reproducibility: old simulation scripts must stay runnable indefinitely, while new
capabilities accumulate in `src/` as options rather than replacements.

When adding a capability, create a new module in `src/` (or new functions in an existing one) and
leave existing signatures and behaviour untouched — `git diff HEAD -- serial_py/src/` should show
no changes to pre-existing functions. Then edit only the specific driver(s) named in the request.

### Drivers hard-code their choices

The scripts *outside* `src/` are the applications, and they pick which backbone routines to call by
hard-coding them. Do not add runtime flags, basis selectors, or config switches so a driver can
choose at run time — switching is done by editing the driver.

## Docs

- `README.md` — what is here and how to run it; each case folder has its own `README.md`.
- `documentation/` — LaTeX write-ups of the explicit USL MPM phase-field algorithms.
- Glossary: the root `../CONTEXT.md` (single context — use its terms).
