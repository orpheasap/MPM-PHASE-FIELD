# Two-ring collision

Two identical compressible neo-Hookean rings fly at each other at ±30 m/s, collide through
frictionless multi-body grid contact and bounce apart. Plane strain, cpGIMP, FLIP/PIC blend, no
walls.

**Reference:** energy conservation. The driver prints PASS/FAIL on the energy drift relative to the
initial kinetic energy.

| File | What it does |
|---|---|
| `2RingCollision.py` | Runs the collision and prints the check. |
| `plot_2rings_energy.py` | Plots kinetic, elastic and total energy from the driver's CSV. |

```bash
python WARP/two_ring_collision/2RingCollision.py
python WARP/two_ring_collision/plot_2rings_energy.py
```

**Output:** `results/vtk_output_2rings/`, `results/energy_history_contact.csv`,
`results/contact_force_history.csv`; plot in `figures/energy_history_contact.png`.
