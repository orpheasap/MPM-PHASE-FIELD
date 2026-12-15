# MPM_PHASE_FIELD

## Layout

The repo holds two self-contained sub-projects, each with its own backbone (`src/`), drivers,
tests, `CLAUDE.md` and `README.md`:

- **`serial_py/`** — the serial numpy MPM project, kept as the readable reference implementation of
  the algorithms; not extended to mirror WARP. Rules in `serial_py/CLAUDE.md`; read it before
  touching anything under `serial_py/`.
- **`WARP/`** — the GPU (NVIDIA Warp) project and the main line of development. Its results are
  checked against analytic or published references, not against `serial_py/`. Rules in
  `WARP/CLAUDE.md`; read it before touching anything under `WARP/`. See
  `docs/adr/0001-warp-is-a-gpu-staging-ground.md` and
  `docs/adr/0002-warp-results-are-checked-against-analytic-and-published-references.md`.

Neither imports from the other: `serial_py/` never imports from `WARP/`, and `WARP/` never imports
from `serial_py/src/` (a helper it needs is copied into `WARP/src/`). Both sub-projects use the
package name `src`, so run each test suite from inside its own directory, never one `pytest` over
the whole repo.

Shared across both, at the repo root: `CONTEXT.md` (the glossary), `docs/` (ADRs and agent docs),
`.scratch/` (issues), `README.md` and `screenshots/`.

## Project rules (both sub-projects)

### Backbones are additive

A sub-project's `src/` is its backbone library: reusable routines only. Once frozen, changes to it
must be **purely additive**, and every existing driver must keep running unchanged — including
drivers written before a new feature existed. The reason is reproducibility: old simulation scripts
must stay runnable indefinitely, while new capabilities accumulate in `src/` as options rather than
replacements. The details (what is frozen, and since when) are in each sub-project's `CLAUDE.md`.

### Drivers hard-code their choices

The scripts *outside* `src/` are the applications, and they pick which backbone routines to call by
hard-coding them. Do not add runtime flags, basis selectors, or config switches so a driver can
choose at run time — switching is done by editing the driver.

### Every benchmark is a case folder

Each benchmark problem is a **case** (see `CONTEXT.md`) with its own folder,
`<sub-project>/<case>/`. It holds:

- the drivers and plot scripts;
- `README.md`: the problem, its reference, the files and how to run them;
- `reference/`: imported data from papers and experiments (committed);
- `figures/`: plots worth keeping (committed);
- `results/`: everything a driver writes, such as VTK series, CSVs and `checkpoint.npz` (git-ignored).

Variants of the same problem (resumes, mesh series, another basis or material law) stay in the
same case. `src/`, `tests/` and the docs stay at the sub-project level. See
`docs/adr/0003-each-benchmark-is-a-case-folder.md`.

**Never commit VTK output or checkpoints** (`*.vtu`, `*.vtp`, `*.pvd`, `*.npz`): they are huge.
`.gitignore` blocks them everywhere; don't force-add them.

### Drivers anchor themselves to their case folder

Every driver begins with the case-folder bootstrap header (copy it from any existing driver). It
puts the sub-project root on `sys.path`, so `from src.X import ...` works, and `chdir`s into the
driver's case folder. Drivers run from anywhere, e.g. `python serial_py/yvonnet_plate/resume_Yvonnet.py`,
and their relative output paths (`results/...`, `figures/...`) always land in their own case.

## Agent skills

### Issue tracker

Issues live as markdown files under `.scratch/<feature>/` in this repo. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical triage roles, using the default label strings. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context — `CONTEXT.md` at the root plus `docs/adr/`. See `docs/agents/domain.md`.
