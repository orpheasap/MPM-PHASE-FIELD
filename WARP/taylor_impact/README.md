# Taylor impact — elastoplastic OFHC-copper bar, axisymmetric

An OFHC-copper bar ($D_0 = 7.6$ mm, $L_0 = 25.4$ mm) strikes a flat rigid anvil at
$V_0 = 190$ m/s and mushrooms plastically. Modelled axisymmetrically in $(r, z)$:

- axisymmetric uGIMP (Nairn & Guilkey 2015), as in `hertz_indentation/`;
- USL with a FLIP/PIC blend, $\alpha = 0.99$;
- grid contact against the anvil, a static rigid body;
- Johnson-Cook plasticity with a Mie-Grüneisen equation of state, **without damage and
  temperature effects**.

There are two drivers. One has a frictionless anvil. The other has Coulomb friction between the
bar and the anvil.

**Reference:** the experiment reported in V. P. Nguyen, A. de Vaucorbeil, S. Bordas, *The Material
Point Method: Theory, Implementations and Applications*, Springer 2023, Chapter 7 (Table 7.1 and
Eq. 7.1). Published shape errors for comparison: Sulsky's code $\bar\Delta = 0.10$, Karamelo
$\bar\Delta = 0.04$.

## Material — Table 7.1

| Material | | Johnson-Cook | | EOS (Mie-Grüneisen) | |
|---|---|---|---|---|---|
| Density $\rho$ | 8940 kg/m³ | $A$ | 65 MPa | $c_0$ | 3933 m/s |
| Young's modulus $E$ | 115 GPa | $B$ | 356 MPa | $S_\alpha$ | 1.5 |
| Poisson's ratio $\nu$ | 0.31 | $C$ | 0.013 | $\Gamma_0$ | 0 |
| | | $n$ | 0.37 | | |

Not in the table:

- **Reference strain rate:** $\dot\varepsilon_0 = 1\ \mathrm{s}^{-1}$.
- **No temperature:** the thermal-softening factor $1 - (T^*)^m$ is 1.
- **No damage:** $D \equiv 0$.
- **No internal energy:** since $\Gamma_0 = 0$, the internal energy never enters the pressure, so
  it is not carried.
- **Time step:** $\rho_0 c_0^2 = 138$ GPa is stiffer than $K = 101$ GPa from $E$ and $\nu$, so the
  time step uses the dilatational speed with the EOS stiffness,

$$
c = \sqrt{\frac{\rho_0 c_0^2 + \tfrac{4}{3} G}{\rho_0}} \approx 4690\ \text{m/s}, \qquad
\Delta t = 0.3\, \frac{\Delta r}{c}.
$$

## Constitutive update

The update runs under USL: the velocity gradient comes from the grid velocity after the momentum
update and the contact correction, with no re-mapping. All tensors are full $3 \times 3$, with the
hoop direction as the third diagonal entry. It is a real kinematic component
($L_{\theta\theta} = v_r / r$), not a plane-strain constraint.

**Kinematics.**

$$
\mathbf{L} = \begin{bmatrix} L_{rr} & L_{rz} & 0 \\ L_{zr} & L_{zz} & 0 \\ 0 & 0 & v_r/r \end{bmatrix},
\qquad
\mathbf{F} \leftarrow (\mathbf{I} + \Delta t\, \mathbf{L})\, \mathbf{F},
\qquad
J = \det \mathbf{F}, \qquad \rho = \rho_0 / J.
$$

**Rotation-free strain rate.** With the polar decomposition $\mathbf{F} = \mathbf{R}\mathbf{U}$
from the SVD $\mathbf{F} = \mathbf{U}_s \boldsymbol{\Sigma} \mathbf{V}_s^{T}$,
$\mathbf{R} = \mathbf{U}_s \mathbf{V}_s^{T}$:

$$
\mathbf{D} = \tfrac{1}{2}\left(\mathbf{L} + \mathbf{L}^{T}\right), \qquad
\mathbf{d} = \mathbf{R}^{T} \mathbf{D}\, \mathbf{R}, \qquad
\mathbf{d}' = \mathbf{d} - \tfrac{1}{3}\operatorname{tr}(\mathbf{d})\, \mathbf{I}, \qquad
\dot\varepsilon = \sqrt{\tfrac{2}{3}\, \mathbf{d}' : \mathbf{d}'}.
$$

**Elastic trial and flow stress.**

$$
\mathbf{s}_{\text{trial}} = \mathbf{s} + 2G\, \Delta t\, \mathbf{d}', \qquad
q = \sqrt{\tfrac{3}{2}\, \mathbf{s}_{\text{trial}} : \mathbf{s}_{\text{trial}}}, \qquad
\sigma_f = \left[A + B\, \varepsilon_p^{\,n}\right]
\left[1 + C \ln \max\!\left(\frac{\dot\varepsilon}{\dot\varepsilon_0},\, 1\right)\right].
$$

**Radial return.** If $q > \sigma_f$:

$$
\Delta\varepsilon_p = \frac{q - \sigma_f}{3G}, \qquad
\varepsilon_p \leftarrow \varepsilon_p + \Delta\varepsilon_p, \qquad
\mathbf{s} = \frac{\sigma_f}{q}\, \mathbf{s}_{\text{trial}};
$$

otherwise $\mathbf{s} = \mathbf{s}_{\text{trial}}$.

**Pressure (Mie-Grüneisen).** With $\eta = \rho / \rho_0 = 1/J$ and $\mu = \eta - 1$, the mean
stress $\hat p$ (tension positive) is

$$
-\hat p = \frac{\rho_0 c_0^2\, \mu \left[\eta - \tfrac{\Gamma_0}{2}\, \mu\right]}
{\left[\eta - S_\alpha\, \mu\right]^2}.
$$

**Cauchy stress.**

$$
\boldsymbol{\sigma} = \mathbf{R}\left(\mathbf{s} + \hat p\, \mathbf{I}\right)\mathbf{R}^{T}.
$$

## Contact with the anvil

The contact normal is built from the in-plane mass,

$$
\hat{\mathbf{n}}_I = \sum_p \frac{m_p}{r_p}\, \nabla S_{Ip},
$$

with its $r$-component set to zero on the axis column.

Building it from the mass per radian, $\sum_p m_p \nabla S_{Ip}$, does not work, because
$m_p = \rho A_p r_p$ grows with $r$. That tilts a flat surface's normal toward the axis: by 56°,
27°, 14° and 9° at node columns 0–3. The bar's corner on the axis then leaks into the anvil, a few
axis particles are driven to $r \to 0$ and stretched along $z$, and $\bar\Delta$ rises to 0.07.

**Friction** (`taylor_impact_ep_axisym_friction.py`): Coulomb friction after Bardenhagen et al.
(2001). At a contact node where the bar presses into the anvil,
$D = \mathbf{v}_{\text{trial}} \cdot \mathbf{n} > 0$, the sliding speed is
$C = \mathbf{v}_{\text{trial}} \cdot \mathbf{t}$, and

$$
\mathbf{v} = \mathbf{v}_{\text{trial}} - D\left(\mathbf{n} + \frac{\mu'}{|C|}\, C\, \mathbf{t}\right),
\qquad \mu' = \min\!\left(\mu, \frac{|C|}{D}\right),
$$

so sliding is cut by $\mu D$ (slip) or removed entirely (stick).

No measured friction coefficient exists for this test. The driver takes $\mu = 0.15$, a typical
kinetic value for copper sliding fast on hardened steel. It is below the static dry 0.3–0.5,
because the foot slides at tens of m/s.

## Benchmark — shape error (Eq. 7.1)

$$
\bar\Delta = \frac{1}{3}\left[\frac{|\Delta L|}{L_T} + \frac{|\Delta D|}{D_T} + \frac{|\Delta W|}{W_T}\right]
$$

- $D$: the foot diameter at the struck face;
- $W$: the bulge diameter at height $0.2\,L_0$ above the struck face;
- $L$: the final length;
- subscript $T$: the experimental value.

|                | Experiment |
|----------------|-----------:|
| Diameter $D$ [mm] | 13.5 |
| Bulge $W$ [mm]    | 10.1 |
| Length $L$ [mm]   | 16.2 |
| $\bar\Delta$ [–]  | n/a |

The same values are in `reference/experiment_ofhc_copper.csv`.

**How the shape is measured from the particles.** Particles are points, so each particle's edge
is taken at its centre plus its particle-domain half-width scaled by its stretch,
$h_r = l_r F_{rr}$ and $h_z = l_z F_{zz}$. Then

$$
L = \max_p (z_p + h_z) - \min_p (z_p - h_z), \qquad
D = 2 \max_p (r_p + h_r),
$$

and $W = 2 \max (r_p + h_r)$ over the particles within one particle spacing of
$z_{\text{bottom}} + 0.2\, L_0$. The shape is taken at $t = 120\ \mu$s, when the bar has come to
rest.

**Checks** (each driver prints PASS/FAIL), over a mesh series of 10, 20 and 40 cells across the bar
radius ($\Delta r = 0.38$, 0.19, 0.095 mm, $2 \times 2$ particles per cell):

- $\bar\Delta \le 0.05$ on the finest mesh;
- $\bar\Delta$ converged: it changes by less than 0.01 between the two finest meshes;
- the bar is at rest at the end: kinetic energy below 1 % of the initial;
- the contact impulse on the bar equals its momentum change, to 2 % of $m V_0$.

## Status (2026-12-15)

**Frictionless anvil** (`taylor_impact_ep_axisym.py`):

| mesh | $L$ (mm) | $D$ (mm) | $W$ (mm) | $\bar\Delta$ |
|---|---|---|---|---|
| 10 cells | 16.72 | 14.58 | 9.78 | 0.048 |
| 20 cells | 16.73 | 14.62 | 9.75 | 0.050 |
| 40 cells | 16.84 | 14.55 | 9.73 | 0.051 |

Converged, but the finest-mesh check **fails** by 0.001. The foot spreads about 8 % too wide on
the frictionless anvil.

**Anvil with friction, $\mu = 0.15$** (`taylor_impact_ep_axisym_friction.py`):

| mesh | $L$ (mm) | $D$ (mm) | $W$ (mm) | $\bar\Delta$ |
|---|---|---|---|---|
| 10 cells | 16.88 | 13.63 | 9.94 | 0.022 |
| 20 cells | 16.90 | 13.58 | 9.92 | 0.022 |
| 40 cells | 16.99 | 13.47 | 9.91 | 0.024 |

All checks pass. Friction holds the foot to within 0.2 % of the measured $D$ and dissipates about
4 % of the impact energy, against about 95 % for plastic work. What remains is $L$, about 5 % long,
and $W$, about 2 % narrow.

## Files

| File | What it does |
|---|---|
| `taylor_impact_ep_axisym.py` | Frictionless anvil: runs the mesh series, prints the checks, plots the final shape and $\bar\Delta$ against cell size. |
| `taylor_impact_ep_axisym_friction.py` | The same with Coulomb friction $\mu = 0.15$ at the anvil. |
| `reference/experiment_ofhc_copper.csv` | The measured final shape. |

```bash
python WARP/taylor_impact/taylor_impact_ep_axisym.py            # from anywhere, in pepaenv
python WARP/taylor_impact/taylor_impact_ep_axisym_friction.py   # ~10 s of time loop each
```

**Output:**

- `results/vtk_output_taylor_ep[_friction]/cells20/`: a ParaView series with velocity, von Mises
  stress, pressure, equivalent plastic strain and $J$;
- `results/taylor_ep[_friction]_<mesh>_history.csv`: contact force and plastic work per step,
  plus contact work in the friction run;
- `results/taylor_ep[_friction]_<mesh>_final.csv`: the final bar particles;
- plots in `figures/taylor_impact_ep_axisym[_friction].png`.

The elastic plane-strain Taylor bar that froze the Warp backbone (`CopperTaylorImpact_warp.py`)
was replaced by these drivers on 2026-12-15; it is in git history (commit `01a198e`).
