# Stress waves through disks struck by a striker

Linear elastic disks (r = 50 mm) struck by a thin striker at 5.6 m/s. Stress waves travel through
the contacts, and the isochromatic fringe pattern at t = 65.9 µs is compared with the published
one. Plane strain, small strain, cpGIMP, FLIP/PIC blend, multi-body grid contact.

**Reference:** Kakouris, Chatzis & Triantafyllou, arXiv 2403.13534, sec. 4.5.1 and 4.5.2; de
Vaucorbeil & Nguyen, CMAME 373 (2021). Each driver also prints a PASS/FAIL energy check (≤ 5 %).

| File | What it does |
|---|---|
| `stress_wave_collinear.py` | Four collinear disks, frictionless contact, no walls (sec. 4.5.1). |
| `stress_wave_45deg_frictional.py` | Five disks packed at 45° in a rigid box; Coulomb friction μ = 0.5 between disks, frictionless box (sec. 4.5.2). |

```bash
python WARP/stress_wave/stress_wave_collinear.py
python WARP/stress_wave/stress_wave_45deg_frictional.py
```

**Output:** `results/vtk_output_stress_wave/`, `results/vtk_output_stress_wave_45deg/`; fringe plots
in `figures/`. Put the published fringe images in `reference/`.
