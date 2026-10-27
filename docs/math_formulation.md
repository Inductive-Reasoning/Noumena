# Mathematical Formulation

This document describes the mathematical formulation for the three physics types supported by Noumena: Electrostatics, Magnetostatics, and Magnetoquasistatics.

## Axisymmetric Coordinate System

We use cylindrical coordinates (r, z, $\phi$) where:
- r is the radial distance from the axis of symmetry
- z is the axial coordinate
- $\phi$ is the azimuthal angle

For axisymmetric problems, all field quantities are independent of $\phi$ ($\partial / \partial\phi = 0$).

Note: r and z are **meters**. The formulation is SI throughout: material
properties are per-meter ($\varepsilon_0$ in F/m, $\mu_0$ in H/m) and the measure below uses
r as a physical length, so the unit of the mesh is part of the formulation
rather than a presentation choice. See
[Units](config_reference.md#units).

## Integration Measure and Output Units

The geometry modes differ only in the measure applied during assembly, and
that difference propagates directly into the units of every extracted quantity.
The full convention, including which $2\pi$ factors are *not* part of the
measure, is given under "Integration Measure Convention" below.

- **Axisymmetric.** Revolving the meridional (r, z) domain through the full
  azimuthal angle gives the volume element $dV = 2\pi r \, dr \, dz$, and the
  meridional boundary element $2\pi r \, ds$. Every axisymmetric integrator applies
  this measure, so energies, charges, and flux linkages are absolute quantities
  for the complete revolved body. Coupling matrices are therefore in farads,
  henries, and ohms.

- **Planar.** The model is translationally invariant in the out-of-plane
  direction and represents an infinitely long structure. Assembly integrates
  over the cross-section only, which is equivalent to taking a unit out-of-plane
  depth. Extracted quantities are consequently **per unit length**: capacitance
  in F/m, inductance in H/m, and resistance in Ohm/m. To obtain absolute values
  for a structure of finite length $L$, multiply by $L$ (valid only where end
  effects are negligible, which is the assumption the planar model already
  makes).

- **3D.** Assembly integrates over the true volume of a
  3D mesh, so extracted quantities are absolute (F, H, Ohm). Electrostatics
  keeps its scalar potential; the magnetic formulations above are
  scalar-potential 2D reductions, so 3D magnetics uses separate solvers in a
  vector (H(curl)) potential (the "3D Form" sections).

The measure, the matching scalar integrators, the required mesh dimension and
the output units are all defined in one place, `GeometryModel`
(`src/solvers/geometry_model.hpp`).

No extrusion length is configurable, so planar results are always reported per
unit length. Output labels reflect this: `PhysicsSolver::CouplingUnitLabel`
appends `/m` in planar mode only, so a written matrix is never ambiguous about which
convention produced it.

## 1. Electrostatics

### Strong Form

The electrostatic problem solves for the electric potential $V(r,z)$:

$$ -\nabla \cdot \left( \varepsilon \nabla V \right) = \rho $$

where:
- $V$ is the electric potential [V]
- $\varepsilon = \varepsilon_r \varepsilon_0$ is the permittivity [F/m]
- $\rho$ is the space charge density [C/m³]
- $\varepsilon_0 = 8.854 × 10^{-12}$ F/m is the permittivity of free space

Note that the source term is $\rho$, not $\rho/\varepsilon_0$: the absolute permittivity $\varepsilon$
already appears inside the divergence, so dividing by $\varepsilon_0$ as well would be
dimensionally inconsistent. ($\rho/\varepsilon_0$ belongs to the homogeneous free-space form
$-\nabla^2 V = \rho/\varepsilon_0$, which is a different equation.)

### Weak Form

Find $V \in H^1$ such that for all test functions $v$:
$$ \int_\Omega \nabla \cdot \left( \epsilon \nabla V \right)v\,d\Omega = \int_\Omega \rho d\Omega $$
$$ \int_\Omega \varepsilon \nabla V \cdot \nabla v \, d\Omega = \int_\Omega \rho v \, d\Omega + \int_{\partial \Omega} g v \, dS $$

**Implementation status:** no domain charge integrator is assembled, so the
solver evaluates the source-free case $ \rho = 0$, i.e. a Laplace problem driven
entirely by terminal and boundary data. The $\int_{\Omega} \rho v\, d\Omega$ term is retained above
to document the complete formulation, not to describe present behavior.

### Axisymmetric Form

In cylindrical coordinates with axisymmetry:

$$ \int^{z_{max}} \int^{r_{max}} \epsilon \left( \partial V / \partial r \cdot \partial v / \partial r + \partial V / \partial z \cdot \partial v / \partial z \right) \cdot 2 \pi r \, dr \, dz $$

The factor $2\pi r$ comes from the volume element in cylindrical coordinates when integrating over the full azimuthal angle. The implementation applies this measure
in full; see [Integration Measure Convention](#integration-measure-convention).

### Derived Quantities

After solving for $V$:

**Electric field:**
$$
\vec{E} = -\nabla V = -\left(\frac{\partial V}{\partial r} \hat{r} + \frac{\partial V}{\partial z} \hat{z}\right)
$$

**Energy density:**
$$
u = \frac{1}{2} \varepsilon |\vec{E}|^2
$$

### Boundary Conditions

- **Dirichlet:** $V = V_0$ on $\partial \Omega_D$ (e.g., electrode surfaces)
- **Neumann:** $\hat{n} \cdot (\varepsilon \nabla V) = g$ on $\partial \Omega_N$. The configured value
  is this outward natural flux and is added to the weak-form boundary RHS.
  A zero value is the implicit natural condition and requires no assembled term.
- **Robin:** $\hat{n} \cdot (\varepsilon \nabla V) + \alpha V = g$ on $\partial \Omega_R$, with $\alpha = \text{ robin coefficient } \ge 0$ and $g = \text{value}$. It adds $\int \alpha V v \, dS$ to the operator (under the
  geometry's measure) and $\int g v \, dS$ to the RHS. A terminal's charge is the
  residual of its DOFs under the whole operator, $Q = (K_0 + R) V$ (coupling
  runs have no load): the basis functions of a terminal's edge DOFs reach onto
  any Robin boundary next to it, and leaving $R$ out would count the flux
  through those Robin faces as terminal charge.

For axisymmetric problems, a nonzero Neumann load is integrated with the
meridional boundary measure $2\pi r \, ds$, the same full measure carried by the
stiffness operator.

## 2. Magnetostatics

### Strong Form

The magnetostatic problem solves for the magnetic vector potential $A(r,z)$. In 2D axisymmetry, only the azimuthal component $A_\phi$ is non-zero:

$$ \nabla \times (\nu \nabla \times \vec{A}) = \vec{J} $$

where:
- $\vec{A} = A_\phi(r,z) \, \hat{\phi}$ is the magnetic vector potential [Wb/m or T·m]
- $\nu = 1/\mu$ is the reluctivity [H⁻¹/m]
- $\mu = \mu_r \mu_0$ is the permeability [H/m]
- $\mu_0 = 4\pi \times 10^{-7}$  H/m is the permeability of free space
- $\vec{J} = J_\phi(r,z) \,\hat{\phi}$ is the current density [A/m²]

### Weak Form

Find $\vec{A}$ such that for all test functions $v$:
$$ \int_{\Omega} \nu \left( \nabla \times \vec{A} \right) \cdot \left( \nabla \times v \right) \partial \Omega = \int_{\Omega} \vec{J} \cdot \partial \Omega $$


### Axisymmetric Form

The curl of the azimuthal vector potential is:
$$ 
\begin{align*} 
\nabla \times \vec{A} = \nabla \times \left( A_\phi \, \hat{\phi} \right) &= -\partial A_\phi / \partial z \, \hat{r} + \left( 1/r \,\, \partial \left(rA_\phi\right)/\partial r \right) \hat{z} \\
&= -\partial A_\phi / \partial z \, \hat{r} + \left(A_\phi / r + \partial A_\phi / \partial r \right) \hat{z}
\end{align*}$$

The weak form becomes:
$$ \int^{z_{max}} \int^{r_{max}} \nu \left[ \left( \partial A_\phi / \partial z \right) \left( \partial v / \partial z \right) + \left( \partial A_\phi / \partial r + A_\phi / r \right) \left( \partial v / \partial r + v/r \right) \right] \cdot 2 \pi r \, dr \, dz = \int^{z_{max}} \int^{r_{max}} J_\phi \cdot v \cdot 2 \pi r \, dr \, dz $$


### Behavior at r = 0

Two distinct questions are easy to conflate here, and the distinction determines
what the code may legitimately do.

**The constrained solution is regular.** Axis regularity forces $A_\phi \rightarrow 0$
linearly as $r \rightarrow 0$, so for the physical solution
$$ \lim_{r \rightarrow 0} A_\phi / r = \partial A_\phi / \partial r |_{r=0} $$

exists and is finite, and the axial flux density has the exact limit
$B_z \rightarrow 2 \partial A_\phi / \partial r$.

**Individual basis functions are not.** A single Lagrange shape function need
not vanish at $r = 0$, so no such limit exists for it. Along an axis edge,
the integral of $N_j N_k / r$ genuinely diverges logarithmically when both
functions have nonzero trace there. At an isolated axis vertex, the shrinking
area makes this integral finite, but generally nonpolynomial. Neither case
justifies substituting the constrained-solution limit into individual shapes.

Assembly therefore does **not** clamp or substitute anything. Standard interior
quadrature keeps $r > 0$ even on elements that touch the axis, so the $1/r$ term
is integrated as written. Regularity is delivered instead by essential-BC
elimination of $A_\phi = 0$ on the axis, which removes exactly the divergent basis
directions along axis edges. The $B_z \rightarrow 2 \partial A_\phi / \partial r$ limit is applied only during field recovery
(`ComputeElementFlux` and `MagneticFieldCoefficient`), which operates on the
constrained solution where the limit is valid.

Quadrature order for the $1/r$ term is chosen from element geometry rather than
basis degree (`src/axisym/radial_quadrature.hpp`): mapped to the reference
interval, $1/r$ has a pole at $−(1 + 2s)$ with $s = r_{min}/h$, and the order that
reaches a relative accuracy of $10^{-10}$ grows like $\ln (10^{10})/\ln \rho$ as the element
nears the axis. The same rule serves every axisymmetric integrand with a $1/r$
factor: the curl-curl term, a massive conductor's DC conductance
$G = \int \sigma /(2 \pi r) dA$ (exactly $ \sigma h \ln(b/a)/(2 \pi)$ for a rectangular ring) and the loss
of its drive field $V/(2 \pi r)$. Its weights are positive and its points interior
at every order: on triangles past MFEM's highest positive-weight table (order
25) it is a collapsed Gauss rule, and MFEM's order-16 triangle table, which has
a point on an edge, is skipped. The added order is capped at 120, which binds
only where $r_{min}/h \lt 10^{-2}$; the solver warns about such elements.
Refining the innermost band radially reduces $h$ and improves this ratio;
widening it would make the quadrature harder.

An element meeting the axis has that contact factored out first: $r = \lambda q$,
where $\lambda$ is the reference distance from the axis edge or isolated axis
vertex, and $q$ is smooth and positive. Along an axis edge the retained shape
functions vanish and cancel $ \lambda $ . At an isolated axis vertex — a triangle or
quadrilateral corner — a rule collapsed onto that vertex has a Jacobian
proportional to $\lambda$. Either way what remains is a polynomial times $1/q$, and
the estimate above, applied to $q$ instead of $r$, sets the added order. An
element clear of the axis is just $\lambda=1$, so one rule covers affine,
bilinear and curved elements alike, and the warning judges every element by
the same ratio. Axis contact uses the solver's mesh-scale tolerance, so
roundoff-level axis coordinates are treated as contact; the radius itself is
never clamped. $q$ is sampled, not bounded, so on strongly curved maps the
order is a heuristic rather than a guaranteed error bound.

### Derived Quantities

**Magnetic flux density:**
$$ \vec{B} = \nabla \times \vec{A} = \left[ - \partial A_\phi / \partial z, \, \left( A_\phi / r + \partial A_\phi / \partial r \right), \, 0 \right] \,\text{in}\, \left( r, z, \phi \right) \,\text{components}$$

**Magnetic field:**
$$ \vec{H} = \nu \vec{B} $$

**Energy density:**
$$ u = \frac{1}{2} \vec{B} \cdot \vec{H} = \frac{1}{2} \nu |\vec{B}|^2 $$

### Boundary Conditions

- **Dirichlet:** $A_\phi = A_0$ on $\partial\Omega_D$ (e.g., far-field boundaries, symmetry planes)
- **Neumann:** The configured `value` is the outward natural flux $g$; zero is
  implicit and nonzero data contributes to the boundary RHS. In the planar
  scalar formulation, `g = ν n̂ · ∇A_z`. In the axisymmetric curl-curl
  formulation,
  `g = ν[n_r(∂A_φ/∂r + A_φ/r) + n_z ∂A_φ/∂z]`. The `A_φ/r` contribution is
  part of the radial natural flux and cannot be replaced by `n̂ · (ν∇A_φ)`.
- **Robin:** Electrostatics only; the magnetic solvers reject it.

For an axisymmetric magnetic problem that reaches $r = 0$, regularity requires
$A_\phi = 0$ on the axis. The solver detects that boundary and applies this
essential constraint automatically; it is not a natural Neumann condition.

### 3D Form

`geometry_type: 3d` uses a separate formulation (`MagnetostaticSolver3D`),
because in 3D the potential is a full vector field:
$$ \nabla \times \left( \nu \nabla \times \vec{A} \right) = \vec{J},\,\,\,\vec{A} \in H(curl),\,\,\, \vec{B} = \nabla \times \vec{A}$$

$\vec{A}$ is discretized with Nédélec (edge) elements, so the tangential component of
$\vec{A}$, and therefore the normal component of $\vec{B}$, is continuous across every face.
Boundary conditions are homogeneous only: `dirichlet` 0 means $\hat{n} \times \vec{A}=0$ (flux
tangent: $\vec{B} \cdot \hat{n} = 0$), and `neumann` 0 or no entry means the natural $\hat{n}\times \vec{H} = 0$
(flux normal). In an eddy-current solve an $\hat{n}\times \vec{A} = 0$ wall also acts as a
perfect electrical contact for any conductor touching it (see the 3D
magnetoquasistatic form).

The curl-curl operator is singular: it annihilates every gradient.

- `iterative` (MPI/HYPRE build): CG preconditioned by hypre's AMS solves the
  singular system directly. It is consistent because every load is projected
  (below). Afterward the gradient part of $\vec{A}$ is removed,
  $\vec{A} \leftarrow \vec{A} - G \psi$ with $\left( G^T MG \right) \psi = G^T MA$, which is the discrete Coulomb gauge.
- `direct`: the factorization needs a nonsingular matrix, so the discrete
  Coulomb gauge is imposed by a Lagrange multiplier $p$ in the matching H1
  space (constant on each connected piece of the $\hat{n} \times \vec{A}=0$ walls, zero on the first):

  $$ \begin{bmatrix} K & MG \\ G^T M & 0 \end{bmatrix} \begin{bmatrix} A \\ p \end{bmatrix} = \begin{bmatrix} b \\ 0 \end{bmatrix} $$

  i.e. $\int \vec{A} \cdot \nabla q = 0$ for every such $q$. Testing the first row with $G\psi$ gives $\left( G^T MG \right) p  = G^T b = 0$ for a projected load, so $p = 0$ and $K A = b$ holds
  unperturbed; the multiplier only selects the gauge. The system is symmetric
  indefinite and factored by LU (STRUMPACK with MC64 matching, which pivots
  past the zero block). With no $\hat{n} \times \vec{A}=0$ wall one multiplier is dropped,
  removing the constant.

  $\psi$ and $p$ are zero on the walls only up to a constant on each connected
  piece: when the $\hat{n} \times \vec{A}=0$ boundary comes in separate pieces (two opposite
  faces, or a cavity wall and the outer box), a potential that is 1 on one
  piece and 0 on the others has a gradient with zero tangential trace on
  every wall, which curl-curl annihilates too. Each piece but the first
  therefore carries one unknown of its own, in the projection and in the
  gauge; without it the gauged system would be singular.

Every current terminal is a conductor with a direction field `w = −∇v`,
from a unit conduction potential `v` (analytic `w = φ̂ / (Θr)` for
`azimuthal`, `Θ` the conductor's angular extent: `2π` for a full ring, less
for a sector bounded by symmetry planes; solved on the conductor for `electrodes` and `cut`, with `σ`
weighting for a massive conductor). A stranded conductor of `N` turns
(`turns`, default 1) carries `J = (N I / A_cs) w / |w|` with `A_cs = ∫|w| dV`
(for azimuthal, `∫ dV / (Θr)`, the meridional area), `I` the current in each
turn; a massive one its DC distribution
`J = σ w I / G` with `G = ∫σ|w|² dV` its conductance. Each unit-current
load `b` is made discretely divergence-free before use: with `G` the discrete
gradient from the matching H1 space and `M_c` the Nédélec mass matrix over the
terminal's own conductor, `(GᵀM_cG) ψ = Gᵀ b` and `b' = b − M_c G ψ`, with `ψ`
free on the conductor's DOFs except where it touches an `n × A = 0` wall. Then
`Gᵀ b' = 0` for every gradient of the mesh (`b'` only sees a gradient through
the conductor's DOFs), and the correction `−∇ψ` stays inside the conductor with
no normal flux at its surface, so any imbalance is redistributed within it
rather than made up by current in the surroundings. It carries no current
along the path (`∫∇ψ·w = 0` for the harmonic path `w`). The fraction of the
current density removed is reported when above 2%.

The stranded direction `w/|w|` is not divergence-free in general, even though
`w` is: `∇·(w/|w|) = −(w/|w|)·∇ln|w|`, which vanishes only where `|w|` is
constant along each field line (an azimuthal path, a straight bar). On a
solved path through a cut or between electrodes `|w|` varies along the field
lines wherever the conductor turns at different radii across its section --
a racetrack's corners, where it grows like `1/r` inward -- and the projection
then removes that part, so the source is the projected field rather than a
uniform winding current. In TEAM 7's racetrack coil this is 2.6% on any mesh
(see `examples/team7/README.md` for the measurements), 4.7% in TEAM 21a's.
The removed fraction does not bound the error of any output; measured,
solving with the exact winding current instead moves TEAM 7's fields by
0.12-0.17% and the TEAM 21a losses by 0.3-0.4%. A construction that avoids it is an open issue. The flux linkage of
terminal `k` is `λ_k = ∫ A · J_k dV = b'_k · A` (with `J_k` its unit-current
density), and the inductance matrix `L = B'ᵀ K⁻¹ B'` is symmetric by
construction.

## 3. Magnetoquasistatics (Eddy Currents)

### Strong Form

The time-harmonic magnetoquasistatic problem includes eddy current effects:

$$ \nabla \times \left( \nu \nabla \times \vec{A} \right) + j \omega \sigma \vec{A} = \vec{J}_{s} $$

where:
- $\omega = 2 \pi f$ is the angular frequency [rad/s]
- $\sigma$ is the electrical conductivity [S/m]
- $\vec{J}_{s}$ is the applied current density [A/m²]

For time-harmonic fields ($e^{j\omega t}$), $\vec{A}$ becomes complex: $\vec{A} = \vec{A}_{real} + j \vec{A}_{imag} $.
A terminal's excitation is the peak phasor $I = \text{value} \cdot e^{j\cdot\text{phase}}$, so the
sources, and with them the solution, are complex too.

### Weak Form

Find complex $A_\phi \in H^1$ such that for all test functions $v$:
$$ \int_\Omega \nu \left( \nabla \times \vec{A} \right) \cdot \left( \nabla \times \vec{v} \right) \, d\Omega + j \omega \int_\Omega \sigma \vec{A} \cdot \vec{v} \, d \Omega = \int_\Omega \vec{J_s} \cdot \vec{v} \, d\Omega$$

The basis and test functions are real, so whether $\vec{v}$ is conjugated makes no
difference; the resulting matrix is complex symmetric, not Hermitian.

### Axisymmetric Form

This becomes a complex-valued system:
$$ [K \, + \, j \omega M] \, [A]=[F] $$

where:
- $K$ is the stiffness matrix (curl-curl term)
- $M$ is the mass matrix (conductivity term)
- $F$ is the source term

with $K$ and $M$ integrated under the measure $2\pi r \, dr \, dz$. Splitting $ [A] = [A_R] + j[A_I] $ and $ [F] = [F_R] + j[F_I] $
 gives the real system the
solver assembles:
$$ K A_R - \omega M A_I = F_R \\
K A_I + \omega M A_R = F_I
$$

that is, $ [K,\, -\omega M;\, \omega M,\, K] $, which is not symmetric even though $K$ and $M$ are.

### Physical Interpretation

The real and imaginary parts of $A_\phi$ represent:
- **Real part:** Component in phase with the driving current
- **Imaginary part:** Component 90° out of phase, produced by the eddy currents

### Derived Quantities

**Complex magnetic flux density:**
$$ \vec{B} = \vec{B}_{real} + j \vec{B}_{imag} = \nabla \times \vec{A} $$

**Magnitude (`B_Magnitude`):**
$$ |\vec{B}|=\sqrt{|\vec{B}_{real}|^2+|\vec{B}_{imag}|^2} $$

With peak phasors this is $\sqrt{2}$ times the RMS of $B(t)$ for a field whose
direction rotates in time (elliptical polarization) it is not the time peak
of $|B(t)|$ either.

**Time-domain fields:**
```
B⃗(t) = Re{B⃗ e^{jωt}} = B⃗_real cos(ωt) - B⃗_imag sin(ωt)
```

**Power loss density (Joule heating):**

The loss density is set by the total electric field in the conductor,
$P=\frac{1}{2} \sigma | \vec{E} |^2$ |. That field is not $-j\omega \vec{A}$ everywhere:
$$ \vec{E} = \vec{E}_{drive} - j\omega \vec{A} $$

where $\vec{E}_{drive}$ is the scalar-potential or port-drive contribution. Hence
$$ P = \frac{1}{2}\sigma |\vec{E}_{drive}-j\omega\vec{A}|^2 $$

The frequently quoted simplification
$$ P = \frac{1}{2}\sigma \omega^2 |\vec{A}|^2 $$

is the special case $\vec{E}_{drive}=0$. It is valid in induction-only regions, but
**not** in massive or open-current regions, which are driven by a port and carry
a nonzero $\vec{E}_{drive}$. Using the simplified form there omits the drive term and
the cross term, and so misstates the loss.

**Implementation status:** implemented. `MqsLossDensityCoefficient`
(`src/mqs_loss_density_coefficient.hpp`) evaluates the general expression above
and is exported as the field `P_Loss`; `MagnetoquasistaticSolver::
ComputeRegionLosses()` integrates it per region and reports per-region and total
dissipation for field scenarios.

**Phasor convention:** peak (amplitude), matching the common convention in
commercial AC/DC and eddy-current tools. This is why the time-average factor $\frac{1}{2}$
appears explicitly above, and it is consistent with the coupling extraction
$R = Re(V/I)$ and $L = Im(V/I)/\omega$, which are amplitude ratios. Switching to RMS
would change every reported loss by exactly a factor of two; three independent
tests pin the convention.

**Scope:** every region with $\sigma\gt 0$ is reported, not only those owning a port
unknown. The $j\omega\sigma$ mass term induces eddy currents in any conductive material, so
a flux shield or a steel brace dissipates real power while appearing in no
coupling matrix. Regions are classified by the constraint they carry:

| Region kind | Port unknown | $\vec{E}_{drive}$ |
|---|---|---|
| Massive terminal | yes | solved port voltage |
| `current_constraint: open` | yes (pins net current to zero) | solved voltage enforcing that constraint |
| No constraint, $\sigma\gt 0$ | none | zero |

The per-attribute drive table is zero-initialized and written only where a port
exists, so unported conductors reduce to the $P=\frac{1}{2}\sigma\omega^2 |\vec{A}|^2$ special case
through the general expression rather than through a separate code path. Note
that this makes the "frequently quoted simplification" above exactly correct for
unported conductors, and wrong only for driven ones.

Stranded terminals dissipate nothing here. A stranded conductor is a winding of
insulated strands in series: the connection fixes every strand's current and
none crosses between strands, so its current is the imposed source alone and
the $j\omega\sigma A$ term is omitted there, whatever the material's $\sigma$ (which is the
wire conductivity, relevant to the winding's own resistance and in-strand
losses, neither of which is modeled).

**Verification:** the DC limit gives $P \rightarrow I^2/(2\,G_{dc})$ for a single massive port,
and global power balance $\sum_{regions}P=\frac{1}{2} Re(\sum_p V_p I_p^*)$ holds to
discretization error (measured relative gap 3.0e-3, falling to 7.4e-4 under 2x
radial refinement — second-order convergence to exact balance). Unported and
open-current regions dissipate while contributing no net port current, so they
appear on the left of that identity and not the right.

### Boundary Conditions

Same essential/natural split as magnetostatics:
- **Dirichlet:** The configured real value constrains $A_\phi$; the imaginary
  boundary value is currently zero.
- **Neumann:** The configured real outward natural flux is assembled into the
  real field RHS. A zero value remains implicit.
- **Robin:** Electrostatics only; the magnetic solvers reject it.

### 3D Form

`geometry_type: 3d` (`MagnetoquasistaticSolver3D`) solves for the complex
Nédélec potential $A$ with the same conductors and boundary conditions as 3D
magnetostatics:
$$ \nabla \times \left( \nu \nabla \times \vec{A} \right)+j\omega\sigma \vec{A} = \vec{J}_s + \sigma V \vec{w} $$

- Stranded terminals are sources $\vec{J}_s = N\vec{I}(\vec{w}/|\vec{w}|)/\vec{A}_{cs} $, projected as in
  magnetostatics.
- A massive terminal is a port: in the conductor $\vec{E}=V\vec{w}-j\omega\vec{A}$, and the
  voltage $V$ is the unknown that makes its net current $\int\sigma\vec{E} \cdot \vec{w} dV = \vec{I}$,
  i.e. $G V - j\omega c^T \vec{A} = \vec{I}$ with $c_i=\int\sigma\vec{w}\cdot N_i\, dV$. The block system is the
  same `MqsMassivePortOperator` as in 2D.
- Every other conducting region carries $-j\omega\sigma A$. $A$ is the modified
  potential of the A-formulation: in a conductor its gradient part carries the
  electric scalar potential, so the eddy current is weakly divergence-free with
  no normal component at the conductor surface, with no extra unknown.

In the nonconducting regions curl-curl alone is singular. `direct` gauges it
with the multiplier above, restricted so that the eddy-current equations are
untouched: inside a conductor $j\omega\sigma \vec{A}$ already determines $\vec{A}$, and charge
conservation makes $\sigma\vec{A}$, not $\vec{A}$, divergence-free, so the multiplier is one
constant on each conductor (one unknown for a conductor touching no
$\hat{n}\times\vec{A}=0$ wall; one that does shares the value of the wall pieces it
touches, joining them into one). The gradients that vanish on every
conductor, the null space of $K+j\omega M_\sigma$, are then exactly the ones
constrained.

`iterative` solves a regularized system instead. Tested with a gradient, the
regularized equation is $\int(\beta+j\omega\sigma)\vec{A}\cdot\nabla\psi = 0 $, so $\beta$ enters charge conservation in and at the surface
of every conductor, off by a relative $\beta/{\omega\sigma}$. The static $\beta$ is harmless for
good conductors but not for weak ones (it overstated the loss of a 1 S/m block
at 50 Hz by 68%), and confining it to the nonconducting regions does not help,
since the surface term remains. MQS therefore uses $\beta = 10^{-6}\min\left( v_{min}/L^2, \omega_{min}\sigma_{min} \right)$ over all scenario frequencies and
conducting regions, which keeps $\beta/(\omega\sigma) \leq 10^{-6}$, floored at $10^{-6}$ of the
static weight to stay above round-off (with a warning if the floor binds).
$beta$ is fixed: neither `solver_tolerance` nor mesh refinement reduces its
effect, and $\beta/(\omega\sigma) \leq 10^{-6}$ bounds the charge-conservation error, not the
error of fields or impedances, which also depends on the geometry; the tests
do not include a study of the results' sensitivity to $\beta$.

`direct` factors the complex field block $K+j\omega M_\sigma$ once per frequency with STRUMPACK's
multifrontal LU and takes the ports through the Schur complement $D-B_r F^{-1} B_c$ (without
STRUMPACK, Eigen's sparse LU of the complex system); `iterative` is flexible GMRES,
which stops on the true residual, preconditioned by PRESB, $[K,\, -\omega M_\sigma;\,\,\omega M_\sigma,\,\, K+2\omega M_\sigma] $, applied with two AMS solves with $K+\omega M_\sigma$, plus
the exact inverse of the port corner. With exact inner solves PRESB's
preconditioned eigenvalues lie in $[1/2,\,1]$ at every frequency; on TEAM 7 it
needs less than half the iterations of the block-diagonal $\text{diag}\!\left(K+\omega M_\sigma,\,K+\omega M_\sigma \right) $.

Coupling rows: a massive terminal's $Z=V/I$ from its solved voltage, a
stranded terminal's $Z=j\omega\lambda$ with $\lambda=b'\cdot A$; $R=Re\:Z$, $L=Im\:Z/\omega$.
The loss density is $\frac{1}{2}\sigma |V \vec{w}-j\omega \vec{A}|^2$. For the discrete solution the total loss
equals the real input power $\frac{1}{2}Re\left( \sum_k V_k I_k^*\right)$ (with $V_k=j\omega \lambda_k$ for a
stranded terminal) by the Galerkin energy identity, but only as exactly as the
quadratures agree: $G$, the port columns $c$ and the loss integral use their own
rules. Those are exact only for polynomial integrands, and many are not: an
azimuthal path $w=\phi/(\theta r)$ makes $G$ and the loss rational even on affine
elements, and curved elements add rational Jacobian factors, so in 3D the
balance holds to quadrature error. (Axisymmetric 2D runs integrate $G$ and the
loss with the geometry-aware radial rule, and their balance holds to round-off.) Stranded regions do not conduct in the field solve,
so they add nothing to either side.

**Conductors touching an $\hat{n}\times\vec{A}=0$ wall.** $\hat{n}\times\vec{A}=0$ makes the tangential
$\vec{E}=-j\omega\vec{A}$ vanish on the wall, so the wall behaves like a perfect electrical
contact: eddy current may flow from a conductor into it and return elsewhere
through it. That is right on a symmetry plane that current crosses normally,
but on an outer box it shorts the conductor's surface to the box. MQS warns
when a conductor touches such a wall outside its own electrodes.

## Finite Element Discretization

Electrostatics (2D and 3D) and the 2D magnetic formulations use $H^1$-conforming
(Lagrange) finite elements for their scalar unknowns ($V$, $A_z$, $A_\phi$). The 3D
magnetic formulations use H(curl)-conforming Nédélec elements for the vector
potential, with tangential continuity and edge/face degrees of freedom (see
"3D Form" above). For the scalar spaces:

- **Basis functions:** $\phi_i(r,z)$ with $C^0$ continuity
- **Degrees of freedom:** Nodal values
- **Integration:** Gauss quadrature with elevated order. The $2\pi r$ weight is
  polynomial and raises the exact order by a fixed amount; the $1/r$ term is not
  polynomial and its cost depends on element geometry (see "Quadrature order for
  the $1/r$ term" above).

### Special Considerations for Axisymmetry

1. **Axis handling:** Assembly applies no limit or clamp at $r = 0$. Interior
   quadrature keeps $r\gt0$, and the $A_\phi / r$ limit is used only during field
   recovery on the constrained solution. See "Behavior at r = 0" above for why
   an assembly-time substitution would be invalid.
2. **Integration weight:** Include the full $2\pi r$ factor in all volume integrals
3. **Boundary conditions:** Electrostatic axis symmetry is natural. The magnetic $A_\phi$ formulation does **not** enforce $A_\phi = 0$ automatically; the
   condition is imposed as an essential BC on the detected axis boundary, and
   doing so is what makes the $1/r$ term well posed.

### Integration Measure Convention

Revolving a meridional $(r, z)$ domain through the full azimuthal angle gives the
volume element $2\pi r\,dr\,dz$ and the boundary element $2\pi r\,ds$. **Every
axisymmetric integrator applies the full measure**, obtained from the single
definition `Axisymmetric::Measure(r)` in `src/axisymmetric_measure.hpp`:

| Term | File |
|---|---|
| ES stiffness | `axisymmetric_diffusion_integrator.hpp` |
| MS/MQS curl-curl | `axisymmetric_curl_curl_integrator.hpp` |
| MQS sigma mass | `axisymmetric_mass_integrator.hpp` |
| Domain source | `axisymmetric_lf_integrator.hpp` |
| Neumann load | `axisymmetric_boundary_lf_integrator.hpp` |

Nothing is factored out and restored later. Consequently every assembled matrix,
every right-hand side, and every derived quantity is in SI units and is directly
comparable to a hand calculation: a gathered terminal charge is coulombs, $G_{dc}$
is siemens, a flux linkage is webers. Adding a new derived quantity requires no
knowledge of any normalization convention.

Two $2\pi$ factors in the code are **not** part of this measure and must not be
routed through the helper:

- `AxisymmetricConductanceCoeff`'s `1/(2*pi*r)`, which is physical - it comes
  from `E_phi = V/(2*pi*r)` for an azimuthal conductor.
- `omega = 2*pi*f`, a temporal frequency conversion.

The historical alternative - omitting the global `2*pi` from every integrator and
reintroducing it in each derived quantity - is mathematically equivalent but was
abandoned: it required six separate scale factors at call sites (some multiplying
by `2*pi`, some dividing), left intermediate quantities in non-physical units,
and made the physical normalization hard to audit.

## Conventions and Recurring Pitfalls

**Give each mesh attribute exactly one reporting owner.** A terminal and a region
routinely share an entity group, since a massive port's conductor is usually also
declared as a material region. Aggregating per-region results by both names
independently double-counts the shared attribute. The per-region values were
individually correct while the total was exactly twice the truth, which is the
kind of error that survives a casual review of the output.

**Distinguish the solution from the basis functions.** This is the single most
recurrent trap in the axisymmetric formulation. $A_\phi /r$ has a finite limit for
the *constrained solution* but not for an *individual shape function*. Anything
that holds only after essential-BC elimination belongs in post-processing, never
in assembly. D3 and finding M4 were both this confusion.

**Non-polynomial terms are not covered by a polynomial order rule.** The $1/r$ factor's quadrature cost is governed by the element's geometric ratio $r_{min}/\text{width}$, not by basis degree. A degree-only heuristic is structurally
blind to the hard case rather than merely loosely tuned (M5).

**Carry the full physical measure everywhere.** Factoring a constant out of
assembly and restoring it downstream is mathematically equivalent but was the
direct cause of four separate findings. Intermediate quantities should be
readable in SI units at every stage.

**State the extrusion convention in any reported value.** Planar results are per
unit length and axisymmetric results are absolute; identical numbers mean
different things (M6). Units belong in the label, not in the reader's memory.

**A quantity that cannot be computed accurately should say so.** Where the
capped $1/r$ quadrature rule cannot reach its accuracy target, the solver warns
at setup with the offending element rather than silently returning a degraded
result.
