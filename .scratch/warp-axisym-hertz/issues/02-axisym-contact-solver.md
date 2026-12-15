# 02 — Axisymmetric USL with frictionless contact against a moving rigid body

Status: done (awaiting review)

Spec: `../spec.md` (Q3–Q8, Q13).

## What was built

- `WARP/src/warp_usl_contact_axisym.py` (new): `p2g_axisym`, `grid_update_contact_axisym`,
  `g2p_axisym`, `run_warp_axisym_contact_solver`.
  - Per-radian mass and volume (m_p = ρA_p r_p); internal force with the hoop term σ_θθ T_ip;
    F₃₃ ← (1 + Δt Σ v_ir T_ip) F₃₃.
  - Stress: `warp_usl_contact.stress_update_linear_elastic`, imported unchanged (its 3 × 3
    ε = sym(F) − I gives ε_θθ = F₃₃ − 1).
  - Contact: frictionless; at a node a rigid body reaches, v_cm = prescribed rigid velocity
    (0, v_z(t)), normal −n̂_rigid/|n̂_rigid|; otherwise deformable–deformable as in
    `warp_usl_contact`. Rigid particles translate with v_z(t), given per step by the host.
  - BCs after contact: v_r = 0 on the axis column, v_z = 0 on rows ≤ roller_row.
  - Per-step forces on the device: contact z force and roller reaction, × 2π.
  - Empty-node and normal thresholds are relative (1e-6 ρΔx³, 1e-6 ρΔx²): per-radian masses
    (~1e-12 kg) sit below `warp_usl.GRID_MASS_EPS` = 1e-12.
- `WARP/src/vtk_export.py`: appended `write_particles_vtp_axisym` (σ_rr, σ_zz, σ_rz, σ_θθ,
  von Mises, velocity, body id).

No frozen module was edited; existing drivers are unaffected.
