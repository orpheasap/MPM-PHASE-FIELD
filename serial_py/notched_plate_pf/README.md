# Pre-notched plate — single-field phase-field fracture

Dynamic crack growth and branching from a notch in a plate, using an explicit USL-MPM with a
variational phase field. It follows Algorithm 1 of `serial_py/documentation/explicit_USL_MPM_PF.tex`.
The Warp port is `WARP/notched_plate_pf/`.

| File | What it does |
|---|---|
| `pre_noched_plate_PF.py` | Fresh run; writes the VTK series and `checkpoint.npz`. |
| `resume.py` | Continues the run from the checkpoint in batches (`PF_NSTEPS`, default 4). |

```bash
python serial_py/notched_plate_pf/pre_noched_plate_PF.py
python serial_py/notched_plate_pf/resume.py
```

**Output:** `results/vtk_output/` (VTK series, `simulation.pvd`, `checkpoint.npz`).
