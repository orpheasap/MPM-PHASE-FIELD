# WARP results are checked against analytic and published references, not against serial_py

Status: accepted, 2026-12-13. Supersedes the "serial numpy project stays the reference" part of
ADR 0001; the rest of 0001 (two self-contained sub-projects, no imports across them, additive
backbones) stands. Its
"serial_py/ stays frozen" consequence is amended by ADR 0003: serial_py's drivers and layout may
change; its `src/` stays additive.

ADR 0001 made `serial_py/` the oracle that every Warp result is checked against. The WARP
sub-project has since moved past what `serial_py/` can do: multi-body grid contact with friction,
rigid bodies, elastoplastic Yvonnet plates, and now an axisymmetric model, none of which has a
serial counterpart. Writing a numpy twin of each new capability only to compare against it would
double the work for no gain, and for several benchmarks a better reference already exists.

So WARP is now the main line of development, and a Warp result is checked against whatever
independent reference the problem has: an analytic solution (Hertz indentation, wave speeds,
energy conservation), or published numerical or experimental results (the stress-wave fringe
patterns, the Taylor bar). Where a serial run already exists it may still be used as a
cross-check, but writing one is no longer an objective.

## Consequences

- Each driver states its reference in its header and prints its checks (PASS/FAIL with the
  limit) against it.
- `serial_py/` stays runnable and frozen under its own rules; it is no longer extended to mirror
  WARP features.
- The root `CLAUDE.md`, `WARP/CLAUDE.md` and `WARP/README.md` say this instead of "serial_py is
  the reference".
