# Yvonnet plate — anisotropic two-field phase field

The layered anisotropic plate of `notched_plate_aniso_layer/` at a smaller size (10 mm × 10 mm),
with Yvonnet-style toughness parameters. Two damage fields are carried per particle (bulk d,
interfacial α); SI units. Theory: `serial_py/documentation/aniso_layer_PF_MPM_explicit.tex`. The
physical inputs live in `src/yvonnet_model.py`, so a fresh run and its resume build the same model.
The Warp port is `WARP/yvonnet_plate/`.

**Reference:** Li, Yvonnet et al., CMAME 386 (2021) 114086.

| File | What it does |
|---|---|
| `Yvonnet_plate.py` | Fresh run, Lagrange (hat) basis; writes the VTK series and `checkpoint.npz`. |
| `resume_Yvonnet.py` | Continues that run in batches (`PF_NSTEPS`, default 10). |
| `Yvonnet_plate_gimp.py` | The same plate on a uGIMP basis with a padded background grid; its own output folder. |
| `resume_Yvonnet_gimp.py` | Continues the GIMP run. |
| `plot_energy_budget.py` | Energy-budget figures from a checkpoint (default: the hat-basis run). `--save figures` writes PNGs into `figures/`. |

```bash
python serial_py/yvonnet_plate/Yvonnet_plate.py
python serial_py/yvonnet_plate/resume_Yvonnet.py
python serial_py/yvonnet_plate/plot_energy_budget.py --save figures
```

**Output:** `results/vtk_output_Yvonnet/` and `results/vtk_output_Yvonnet_gimp/` (VTK series,
`simulation.pvd`, `checkpoint.npz`).
