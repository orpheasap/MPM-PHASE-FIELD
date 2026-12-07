Implement the ticket `.scratch/warp-two-ring-contact/issues/01-two-ring-collision-warp.md` in
this repo: two elastic rings colliding with frictionless multi-body grid contact, on the GPU. The
ticket is fully specified. Build exactly what its `## Spec` says, and stop and ask before departing
from it.

Read these first, in this order:
1. `CLAUDE.md`, then `WARP/CLAUDE.md`. They set the backbone freeze and the additive-only rule.
   There are no runtime flags: drivers hard-code their choices.
2. `WARP/docs/parallel.md`, the kernel conventions: float32, state kept on the device, host copies
   only on output steps.
3. The ticket.
4. `temp/2rings_geometry.md` (the geometry) and `temp/frictionless_contact_formulation.md` (the
   contact algorithm, Steps A–E). Implement the contact algorithm literally, with a separate
   outward normal for each body.
5. `WARP/CopperTaylorImpact_warp.py` and `WARP/src/warp_usl.py`. The new driver and the new
   module follow their structure. Reuse `src.warp_gimp` unchanged.
6. `CONTEXT.md`, the glossary. Use its terms in comments and docstrings: *body*, *contact node*,
   *centre-of-mass velocity*, *release*, *particle domain*, *support*, *background grid*.

Hard constraints:
- Do not modify any existing `WARP/src/warp_*.py` file or any existing driver. `vtk_export.py`
  gets one appended function and nothing else.
- Never import from `serial_py/` or `WARP/geowarp_clone/`.
- Run everything from `WARP/` in the `pepaenv` conda env, with `MPLBACKEND=Agg` for the drivers.

Suggested order:
1. Write the tests for the neo-Hookean functions and the contact grid kernel.
2. Write the two modules.
3. Write the driver.
4. Do the full run.
5. Do the acceptance checks last.

When you finish, tick the acceptance criteria in the ticket and append your results under
`## Comments`. Set `Status: done (awaiting review)`. Do not commit unless asked.
