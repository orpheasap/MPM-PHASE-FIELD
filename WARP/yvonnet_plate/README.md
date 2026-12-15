# Yvonnet plate — anisotropic two-field phase field (elastic and elastoplastic)

A pre-notched plate of a 3D-printed layered material. Two damage fields are carried per particle:
bulk damage d (isotropic) and interfacial damage α (oriented by the layers). Explicit USL-MPM on a
cpGIMP basis with a convected particle domain. The plastic variant adds plane-stress J2 plasticity
with linear isotropic hardening on the effective stress.

**Reference:** Li, Yvonnet et al., CMAME 386 (2021) 114086. Each driver prints a PASS/FAIL check
on the energy budget. The serial case `serial_py/yvonnet_plate/` can be used as a cross-check for
the elastic run.

| File | What it does |
|---|---|
| `Yvonnet_plate_warp.py` | Elastic anisotropic plate (T = 20 µs), the Warp port of `serial_py/yvonnet_plate/Yvonnet_plate.py`. |
| `Yvonnet_plate_plast_warp.py` | The same plate and load with J2 plasticity (T = 30 µs). Theory: `WARP/docs/plastic_aniso_layer_PF_MPM_explicit.tex` (local only). |

```bash
python WARP/yvonnet_plate/Yvonnet_plate_warp.py
python WARP/yvonnet_plate/Yvonnet_plate_plast_warp.py
```

**Output:** `results/vtk_output_Yvonnet_warp/`, `results/energy_history_Yvonnet_warp.csv`;
`results/vtk_output_Yvonnet_plast_warp/`, `results/energy_history_Yvonnet_plast_warp.csv`.
