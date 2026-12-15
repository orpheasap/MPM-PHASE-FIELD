# MPM Phase Field

Material point method simulations of fracture in elastic plates, where damage evolves as a
phase field. This file is the project's glossary: one agreed meaning per term, so that the
vocabulary in drivers, backbone routines, issues and discussion stays consistent.

## Language

### Organisation

**Case**:
One benchmark problem — a geometry, a loading and the reference it is checked against — together
with every driver that runs it, every script that plots it, the reference data it is compared to
and the results it produces. Variants of the same problem (mesh refinements, resumes, a different
basis or material law) belong to the same case.
_Avoid_: simulation (one run of a driver), benchmark (as a noun), example, test
_Not to be confused with_: a single run of a driver, which is one simulation inside a case.

### Discretisation

**Background grid**:
The fixed Cartesian mesh of cells and nodes that momentum and damage are solved on. It
never moves and never deforms; it is scratch space that is reset every step, and it carries
no state between steps.
_Avoid_: Eulerian mesh, computational mesh, grid mesh
_Not to be confused with_: the particle mesh, which is a seeding device and not a solution
space.

**Particle mesh**:
The mesh laid over the material at the start of a run purely to place particles and give
each one an initial volume. It is discarded once seeding is done — nothing is ever solved
on it, and it plays no part in the time loop.
_Avoid_: material mesh, Lagrangian mesh
_Not to be confused with_: the background grid, which persists for the whole run and is
where the equations are actually assembled.

**Particle**:
A material point carrying the state of the body: position, mass, volume, deformation,
stress and the damage fields. Particles move with the material and are the only carrier of
state that survives a step.
_Avoid_: material point, marker, node

**Particle domain**:
The rectangular patch of material a particle is taken to occupy, described by a half-width
in each direction. A particle is a point for the physics but a patch for the interpolation.
Whether the patch is held fixed at its seeded size or convected with the deformation is a
choice a driver makes. Near the edge of the background grid, or against a rigid wall, the
patch may be clamped — shrunk so that it does not cross the edge — without changing the
particle's mass or volume; only its reach for interpolation shrinks.
_Avoid_: particle volume, particle footprint, cell of the particle

**Convected particle domain**:
A particle domain whose half-widths follow the stretch of the material in each direction,
so that the patch lengthens or thins as the particle deforms. It is the alternative to a
domain held at its seeded size.
_Avoid_: deformed domain, updated domain

**Support**:
The region over which a particle's shape function is nonzero — equivalently, the set of
grid nodes that particle can exchange anything with. Support is wider than the particle
domain: it is the domain spread by the reach of the interpolation, so a particle with a
domain one cell wide can still have a support several cells across.
_Avoid_: stencil, influence region, footprint

**Connectivity**:
The map from a background cell to the grid nodes that a particle in that cell may reach.
It is a property of the grid and the choice of interpolation, not of the particles, so it
is built once and reused. Near the grid border it holds fewer nodes, because the missing
neighbours do not exist.
_Avoid_: element map, node list, stencil map

**Pad ring**:
A band of background cells added around the outside of the material, containing no
particles at any point in the run. Its purpose is to give particles near the material's
surface real nodes to reach, so that nothing a particle deposits falls off the end of the
grid.
_Avoid_: ghost cells, halo, buffer zone

**Notch**:
The pre-existing crack introduced into the plate before the run starts, formed by leaving
a region unseeded so that no material occupies it. It is a hole in the body, not a damaged
region: it exists in the initial geometry rather than emerging from the damage fields.
_Avoid_: pre-crack, slit, initial flaw

**Rigid wall**:
An immovable, frictionless boundary that material may separate from but never pass through.
It acts on the background grid, not on particles: on the wall's row of nodes it blocks only
motion into the wall, leaving motion along it and away from it free. Because the grid
carries it, contact begins once a particle's support reaches the wall, slightly before the
material itself touches.
_Avoid_: floor, rigid floor, contact boundary
_Not to be confused with_: a fixed (Dirichlet) boundary, which holds the material in place
and would not let it rebound.

### Contact

**Body**:
A set of particles that keeps its own velocity field on the background grid, separate from
every other body's, so that two bodies can approach, touch and separate instead of sticking
together. A run with a single body has no contact at all; material of one body never
contacts itself.
_Avoid_: object, part, material (a body is not defined by what it is made of)

**Contact node**:
A background-grid node that more than one body reaches in the same step. Only at contact
nodes can bodies push on each other. Because the grid decides it, contact begins once two
bodies' supports overlap, slightly before the material surfaces themselves touch, and it
ends slightly after they part, the same early-contact effect a rigid wall has.
_Avoid_: contact point, interface node

**Centre-of-mass velocity**:
The velocity a contact node would have if every body there moved together as one: the
total momentum of all bodies at the node divided by their total mass. Each body's motion at
the node is judged relative to it.
_Avoid_: common velocity, system velocity, mean velocity

**Release**:
The state of a body at a contact node where it is moving away from the others, relative to
the centre-of-mass velocity. A released body is left untouched; only a body pressing into
the others has the normal part of its relative motion removed, and, when there is friction,
part or all of its sliding motion too (see stick and slip).
_Avoid_: separation, detachment, lift-off

**Stick**:
The state of a body pressing into the others at a contact node whose sliding motion,
relative to the centre-of-mass velocity, is small enough for friction to remove it
entirely: the body moves with the others along the surface as well as across it.
_Avoid_: adhesion, no-slip, bonding

**Slip**:
The state of a body pressing into the others at a contact node whose sliding motion is too
large for friction to stop: friction removes only as much as the friction coefficient times
the pressing motion allows, and the body keeps sliding. Without friction every pressing
body slips freely.
_Avoid_: sliding contact, skid

**Rigid body**:
A body of infinite mass taking part in contact. It only marks where its surface is and which
way it faces; the other bodies never move it, and at its nodes the centre-of-mass velocity
is its own velocity. A body touching it is judged along the rigid body's own surface
direction rather than its own.
_Avoid_: rigid particles, obstacle, boundary body
_Not to be confused with_: rigid wall, which acts on a row of grid nodes and needs no body
of its own.

**Moving rigid body**:
A rigid body whose motion is prescribed rather than fixed: it is driven along a given velocity
history, whatever the other bodies do, and at its nodes the centre-of-mass velocity is that
prescribed velocity. The force it takes to keep it on its path is the contact force the other
bodies feel.
_Avoid_: indenter body, driven body, kinematic body
_Not to be confused with_: striker, which is deformable and only starts with a velocity.

**Early-contact offset**:
How much further a body would have to be pressed in, in the exact solution, to feel the force
grid contact already gives it. Contact acts at every node two bodies share, roughly one cell
before the surfaces touch, so the computed force runs ahead of the true one by about one cell of
penetration, and the offset shrinks with the cell size. Measuring penetration from contact
onset rather than from geometric touching leaves the offset out of the penetration.
_Avoid_: contact gap, detection error

**Contact onset**:
The first step in which a contact force appears between two bodies. Because grid contact starts
early, it comes slightly before the surfaces geometrically touch; penetration measured from it
is the experimental convention, where zero is set at first contact.
_Avoid_: first touch, impact time

**Striker**:
The body that delivers the impact to the others: it alone carries the initial velocity,
while the bodies it strikes start at rest.
_Avoid_: impactor, projectile, hammer

### Axisymmetric model

**Axisymmetric model**:
A body of revolution loaded symmetrically about its axis, solved on one half-plane: the radius r
across, the axis direction z up, the axis itself the left edge of the background grid. Nothing
varies around the axis, so the third direction appears only as the hoop components of strain and
stress.
_Avoid_: 2.5-D, cylindrical model, r-z plane strain

**Mass per radian**:
The mass a particle stands for in an axisymmetric model: its density times its area times its
distance from the axis, i.e. the mass of its ring of revolution divided by 2π. Every particle and
nodal mass, volume, momentum and force in the axisymmetric model is per radian; a force on the
whole body is 2π times it.
_Avoid_: ring mass, mass per unit angle

**Hoop strain**:
The stretch of a ring of material around the axis: its radial displacement divided by its
distance from the axis. It is the strain an axisymmetric body has that a plane body does not,
and the hoop stress it produces pushes back on the radial motion.
_Avoid_: circumferential strain, theta strain, out-of-plane strain

**Hertz indentation**:
A rigid sphere pressed into an elastic half-space without friction, whose contact force is known
in closed form, growing with the penetration to the power three halves. It is the benchmark for
how well grid contact predicts contact forces.
_Avoid_: Hertzian test, sphere test, ball indentation

**Taylor impact**:
A solid cylinder fired end-on at a flat rigid target, which it strikes and flattens against,
mushrooming plastically at the struck end. The final shape of the bar is compared with
experiment; it is the benchmark for elastoplastic flow at high strain rate.
_Avoid_: Taylor test, Taylor bar test, rod impact

**Anvil**:
The flat rigid body a Taylor bar strikes. It is held still and wide enough that the bar never
reaches its edge, so to the bar it is an endless flat target it can press into or lift off.
_Avoid_: target, plate, base
_Not to be confused with_: rigid wall, which acts on a row of grid nodes and is not a body.

**Shape error**:
The mean relative error of a Taylor impact's final shape against experiment: the average, over
the final length, the foot diameter and the bulge diameter, of each one's distance from its
measured value divided by that measured value. The bulge is the diameter one fifth of the
original length above the struck end.
_Avoid_: Delta-bar, shape mismatch, geometric error

### Solution fields

**Isochromatic fringe**:
A dark band in a stress plot, mimicking photoelasticity, where the in-plane principal stress
difference is a whole multiple of the material's fringe value. The bands crowd together
where the stress changes fast, so they trace the shape of the stress wave.
_Avoid_: fringe order, stress fringe, photoelastic band

**Pseudo-mass**:
The nodal weight used to normalise the damage fields, accumulated from particle volumes
rather than particle masses. It plays the role that lumped mass plays for momentum, but
for the damage problem, which has no inertia of its own.
_Avoid_: phase mass, damage mass, lumped mass

**Bulk damage**:
The damage field describing degradation of the material itself, running from intact to
fully broken. It is the field whose localised bands are read as the crack path.
_Avoid_: phase field, macro damage, d

**Interfacial damage**:
A second, separate damage field describing degradation of the internal interfaces within
the material — the debonding of an oriented microstructure rather than failure of the bulk
around it. It evolves on its own toughness and length scale, and drives the material's
stiffness anisotropically, whereas bulk damage degrades it uniformly.
_Avoid_: micro damage, interface phase field, alpha
_Not to be confused with_: bulk damage. A point can be fully debonded at its interfaces
while its surrounding bulk is still intact.

**History field**:
The running maximum, over a particle's past, of its undamaged elastic energy density. It is
what drives bulk damage, and because it never decreases, unloading cannot heal a crack.
_Avoid_: H, driving force, psi-plus

### Plasticity

**Plastic strain**:
The part of a particle's strain that is permanent — what would remain if the stress were
removed. The total strain is split into an elastic part, which alone carries stress and stored
energy, and this plastic part, which neither stores energy nor drives damage. It changes volume
not at all.
_Avoid_: permanent strain, inelastic strain
_Not to be confused with_: equivalent plastic strain, which is a scalar measure of how much
plastic flow has accumulated, not the strain itself.

**Equivalent plastic strain**:
The scalar running total of plastic flow at a particle: it only ever grows, whatever direction
the plastic strain moves in, and it is what sets how far the yield stress has risen.
_Avoid_: accumulated plastic strain, p, PEEQ

**Yield stress**:
The equivalent stress at which an intact, never-yielded particle first flows plastically.
Yielding is judged on the undegraded (effective) stress, so bulk damage does not move the
yield point.
_Avoid_: sigma_y
_Not to be confused with_: flow stress, which is where the particle flows now; the yield stress
is the flow stress before any plastic flow has happened.

**Flow stress**:
The equivalent stress at which a particle flows plastically at this moment. It rises with the
particle's equivalent plastic strain and, in a rate-dependent material, with how fast it is
being strained. A particle whose equivalent stress stays below it deforms elastically.
_Avoid_: current yield stress, yield limit, sigma_f
_Not to be confused with_: yield stress, its starting value.

**Hardening modulus**:
The rate at which the yield stress rises with equivalent plastic strain — linear isotropic
hardening, the same in every direction. It belongs to the linear-hardening material only; a
material whose flow stress follows a curve has no single hardening modulus.
_Avoid_: H (the history field already owns that letter), plastic modulus, tangent modulus

### Energy accounting

**Crack surface energy**:
The energy stored in the damage field itself — the smeared stand-in for the surface energy of
a real crack, obtained by weighting a damage field's regularised crack density by its
toughness. There is one per damage field, so a two-field run has a bulk and an interfacial
crack surface energy, each on its own toughness and length scale. It is a state function: it
depends only on the current damage fields, never on the path taken to reach them.
_Avoid_: dissipated energy, damage energy, surface energy
_Not to be confused with_: viscous dissipation, which is also irreversible but is a cost of
the numerical scheme rather than a property of the crack.

**Viscous dissipation**:
The energy consumed by the micro-forces that turn the damage stationarity conditions into
evolution equations. It is an artefact of the regularisation, not a physical fracture cost,
and it vanishes as the damage rates go to zero — so a run in which it is comparable to the
crack surface energy is one whose viscosities are distorting the physics rather than merely
stabilising the march. Unlike crack surface energy it accumulates over time, and so cannot be
recovered from a snapshot of the fields.
_Avoid_: dissipated energy, damping energy, numerical dissipation
_Not to be confused with_: crack surface energy.

**Plastic work**:
The work the stress does on the plastic strain, summed over the run. It lumps together the part
of plastic flow that is dissipated as heat and the part locked into hardening; neither comes
back as elastic energy. Like viscous dissipation it accumulates over time and cannot be read
from a snapshot of the fields.
_Avoid_: plastic dissipation, plastic energy
_Not to be confused with_: viscous dissipation, which belongs to the damage fields, not to the
deformation.

**Energy budget**:
The named set of terms — kinetic, stored elastic, the crack surface energies, viscous
dissipation and, in an elastoplastic run, plastic work — that is weighed against the work done by the applied loads. The comparison is a
drift diagnostic rather than a conservation law: the model deliberately contains steps that
neither store nor account for energy, so the budget is expected to miss, and it is the *size*
of the miss that carries the information.
_Avoid_: dissipated energy, energy balance, energy conservation, closure
