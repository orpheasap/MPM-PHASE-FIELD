# Pre-notched plate — layered anisotropic phase field

A pre-notched plate of a layered material. Two damage fields are carried per particle: bulk damage
d and interfacial damage α, oriented by the layers (θ = 60°). The crack turns to follow the layers.
Theory: `serial_py/documentation/aniso_layer_PF_MPM_explicit.tex` (Li et al. 2021, recast as
explicit USL-MPM).

| File | What it does |
|---|---|
| `pre_noched_plate_PF_aniso_layer.py` | Fresh run; writes the VTK series and `checkpoint.npz`. |
| `resume_aniso.py` | Continues the run from the checkpoint in batches (`PF_NSTEPS`, default 4). |
| `_aniso_main_test.py` | Older compact scratch driver for the same model. It writes to the same output folder, so it overwrites the main run. |

```bash
python serial_py/notched_plate_aniso_layer/pre_noched_plate_PF_aniso_layer.py
python serial_py/notched_plate_aniso_layer/resume_aniso.py
```

**Output:** `results/vtk_output_aniso/` (VTK series, `simulation.pvd`, `checkpoint.npz`).
