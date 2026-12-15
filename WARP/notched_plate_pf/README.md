# Pre-notched plate — AT2 phase-field fracture

Dynamic crack growth from a notch in a plate, using an explicit USL-MPM with the AT2 phase field
(ℓ = 0.25 mm, Gc = 3e-3 N/mm), on a cpGIMP basis with a convected particle domain. This is the Warp
port of `serial_py/notched_plate_pf/pre_noched_plate_PF.py` (Algorithm 1 of
`serial_py/documentation/explicit_USL_MPM_PF.tex`).

**Reference:** the energy budget (K + U + Γ + D against the external work) and the crack path. The
driver prints PASS/FAIL for both. The serial case of the same name can be used as a cross-check.

| File | What it does |
|---|---|
| `pre_noched_plate_PF_warp.py` | Runs the plate (T = 60 µs) and prints the checks. |

```bash
python WARP/notched_plate_pf/pre_noched_plate_PF_warp.py
```

**Output:** `results/vtk_output_PF_warp/`, `results/energy_history_PF_warp.csv`,
`results/crack_tip_PF_warp.csv`.
