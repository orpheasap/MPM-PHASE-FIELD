# Taylor impact — elastic copper bar

An elastic OFHC-copper Taylor bar hits a rigid wall and rebounds. USL with a FLIP/PIC blend,
Hencky elasticity, cpGIMP basis. This is the warm-up case whose passing checks froze the Warp
backbone (2026-10-25).

**Reference:** elastic bar theory. Energy drift ≤ 5 % of the initial kinetic energy; contact time
within 15 % of 2L/c_bar; rebound velocity ≥ 0.8 V0. The driver prints PASS/FAIL for each.

| File | What it does |
|---|---|
| `CopperTaylorImpact_warp.py` | Runs the impact and prints the checks. |

```bash
python WARP/taylor_impact/CopperTaylorImpact_warp.py     # from anywhere, in pepaenv
```

**Output:** `results/vtk_output_warp/` (ParaView series), `results/particle_history_warp.csv`,
`results/energy_history_warp.csv`.
