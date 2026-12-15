# Pre-notched plate — linear elastic

The same pre-notched plate as `notched_plate_pf/` without damage: the elastic baseline the
phase-field driver was adapted from. Units: mm, N, s, tonne (stress in MPa).

| File | What it does |
|---|---|
| `pre_noched_plate_el.py` | Runs the elastic plate. |

```bash
python serial_py/notched_plate_el/pre_noched_plate_el.py
```

**Output:** `results/vtk_output/`.
