# Each benchmark is a case folder, and drivers anchor themselves to it

Status: accepted, 2026-12-15. Replaces the "drivers live at the sub-project root and run from it"
rule of the root, `WARP/` and `serial_py/` CLAUDE.md files. Amends ADR 0002 on `serial_py/`'s
status.

Every run is now benchmarked against a reference, so the drivers of one problem, its plots, the
published or experimental data it is compared with, and its results belong together. In both
sub-projects, each benchmark problem is a **case** (see `CONTEXT.md`): a folder
`<sub-project>/<case>/` holding the drivers and plot scripts, a `README.md` (the problem, its
reference and how to run it), `reference/` (imported data, committed), `figures/` (plots worth
keeping, committed) and `results/` (everything a driver writes, never committed). Variants of a
problem, such as resumes, mesh series, another basis or a plastic law, stay in the same case.
`src/`, `tests/` and the docs stay at the sub-project level.

Every driver starts with a short bootstrap header: it puts the sub-project root on `sys.path`, so
`from src.X import ...` works, then `chdir`s into its own case folder. A driver can therefore be run
from anywhere, its relative output paths always land in its own case, and a resume driver always
finds its checkpoint. A relative path given on a driver's command line is resolved against the case
folder.

## Considered options

- **`PYTHONPATH` or a `.pth` file in the conda env:** no edits to drivers, but it breaks silently in
  a fresh environment. Both sub-projects also use the package name `src`, so they would collide.
- **Installing each sub-project as a package:** the same collision, and heavier.
- **Keeping "run from the case folder" as a rule instead of `chdir`:** this was the old convention,
  and it produced checkpoints that couldn't be found and outputs left in the wrong directory.

## Consequences

- A new driver copies the bootstrap header from an existing one, and writes its output into
  `results/` and its plots into `figures/`.
- `serial_py/` is no longer frozen: its drivers and layout may change, and it is kept as the
  readable reference implementation of the algorithms. Its `src/` stays additive.
