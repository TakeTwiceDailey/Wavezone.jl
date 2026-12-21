# Equations

Wavezone solves wave equations as first-order systems in flux-conservative form. This page follows
the notation of [DaileyDBE](@cite). Every system is written with its principal part on the left and
source-like terms on the right.

Greek indices run over spacetime and Latin indices over space. The metric is ``g_{\mu\nu}``, with
covariant derivative ``\nabla_\mu``. On a slice of constant time, ``n^\mu`` is the future-directed
unit normal, ``\gamma_{ij}`` the 3-metric with determinant ``\gamma``, ``\alpha`` the lapse and
``\beta^i`` the shift. The 3-divergence is

```math
\bar\nabla_i f^i = \frac{1}{\sqrt\gamma}\,\partial_i\left(\sqrt\gamma\,f^i\right).
```

## Scalar field

The massless Klein–Gordon equation is

```math
\nabla^\mu\nabla_\mu\psi = 0 .
```

With the auxiliary variables ``\Psi \equiv -n^\mu\partial_\mu\psi`` and
``\psi_i \equiv \partial_i\psi`` it becomes the first-order system

```math
\begin{aligned}
\partial_t\psi &= \beta^i\psi_i - \alpha\Psi, \\
\partial_t\psi_i + \partial_i\left(\alpha\Psi - \beta^j\psi_j\right) &= 0, \\
\partial_t\Psi + \bar\nabla_i\left(\alpha\psi^i - \beta^i\Psi\right) &= 0 .
\end{aligned}
```

The first equation defines ``\Psi``, the second states that time and space derivatives commute, and
the third is the Klein–Gordon equation. The code evolves the five fields
``(\psi, \psi_i, \Psi)``.

The same system describes every part of the grid:

| Region | Lapse, shift and 3-metric |
|:--|:--|
| Cube and outer patches | flat space: ``\alpha = 1``, ``\beta^i = 0``, ``\gamma_{ij} = \delta_{ij}`` |
| [Body-fitted shells](grid.md#Body-fitted-shells) | flat space, with the velocity of the body as the shift: ``\beta^i = v_{\rm b}^i(t)`` |
| [Hyperboloidal layer](hyperboloidal.md) | functions of the radius, for a rescaled field |

### Mass and sources

With a mass ``m`` and a source ``Q``, the equation is
``\nabla^\mu\nabla_\mu\psi = m^2\psi - Q``, and only the last line of the system changes:

```math
\partial_t\Psi + \bar\nabla_i\left(\alpha\psi^i - \beta^i\Psi\right) = \alpha\left(m^2\psi - Q\right).
```

The mass is the `m` keyword of [`solve`](@ref). It defaults to zero, and a hyperboloidal layer
requires it to be zero. Sources act inside the cube; see
[Sources and scatterers](../using/sources.md).

## Electromagnetic field

The sourceless Maxwell equations for the 4-potential ``A_\mu``, with the Faraday tensor
``F_{\mu\nu} = 2\nabla_{[\mu}A_{\nu]}``, are

```math
\nabla^\mu F_{\mu\nu} = 0 .
```

They become wave equations in a generalized Lorenz gauge with a gauge source function
``\mathcal H``:

```math
\nabla^\mu A_\mu = \mathcal H, \qquad
\nabla^\mu\nabla_\mu A_\nu = \nabla_\nu\mathcal H + R_{\nu\mu}A^\mu .
```

The classical Lorenz gauge is ``\mathcal H = 0``. With
``\Psi_\mu \equiv -n^\nu\partial_\nu A_\mu`` and ``\psi_{i\mu} \equiv \partial_i A_\mu``, every
component obeys the system of the scalar field:

```math
\begin{aligned}
\partial_t A_\mu &= \beta^i\psi_{i\mu} - \alpha\Psi_\mu, \\
\partial_t\psi_{i\mu} + \partial_i\left(\alpha\Psi_\mu - \beta^j\psi_{j\mu}\right) &= 0, \\
\partial_t\Psi_\mu + \bar\nabla_i\left(\alpha\psi^i{}_\mu - \beta^i\Psi_\mu\right)
  &= \alpha\left(\partial_\mu\mathcal H + \mathcal S_\mu\right).
\end{aligned}
```

The term ``\mathcal S_\mu`` collects the Christoffel symbols ``\Gamma^\lambda{}_{\mu\nu}``, with
``\Gamma^\lambda \equiv g^{\mu\nu}\Gamma^\lambda{}_{\mu\nu}``:

```math
\mathcal S_\mu \equiv 2\left(n^\beta\,\Gamma^\lambda{}_{\beta\mu}\Psi_\lambda
  + \gamma^{ij}\,\Gamma^\lambda{}_{j\mu}\psi_{i\lambda}\right)
  + \left(\partial_\mu\Gamma^\lambda\right)A_\lambda .
```

It vanishes for the Cartesian components of ``A_\mu`` in flat space. The structure mirrors the
generalized harmonic form of the Einstein equations [Lindblom2006](@cite).

The code evolves the 20 fields ``(A_\mu, \psi_{i\mu}, \Psi_\mu)``. The initial condition selects the
system: with an electromagnetic one, such as [`PotentialMagneticDipolePulseIC`](@ref) or
[`BinaryChargeDipoleIC`](@ref), `solve` evolves the 4-potential. The operators, grids and time
integrators are the same.

## Constraint damping

### Derivative constraint

The first-order system is equivalent to the wave equation only while the derivative constraints
vanish,

```math
\mathcal C_i \equiv \partial_i\psi - \psi_i = 0 .
```

Without damping they obey ``\partial_t\mathcal C_i = 0``: violations do not propagate, and
accumulate where they are produced. Damping terms are therefore added to the right-hand sides,

```math
\begin{aligned}
\partial_t\psi_i &= \cdots + \gamma_2\,\alpha\,\mathcal C_i, \\
\partial_t\Psi &= \cdots - \gamma_2\,\beta^i\mathcal C_i,
\end{aligned}
```

which makes violations decay, ``\partial_t\mathcal C_i = -\gamma_2\,\alpha\,\mathcal C_i``. The
electromagnetic system has the same terms, with
``\mathcal C_{i\mu} \equiv \partial_i A_\mu - \psi_{i\mu}``. Where the shift is not zero, in the
body-fitted shells and in the layer, the code leaves out the term in ``\partial_t\Psi``, which
keeps that equation in flux-conservative form.

Damping matters for stability as well. With embedded boundaries and boundary order 3 or higher,
undamped runs develop slowly growing modes. With ``\gamma_2 h = 0.1`` every operator tested in
[DaileySBP](@cite) was stable over long times; see [Validation](../validation.md). The rate is the
`con_damp` keyword of `solve`, and its default is 0.1. It can be raised near moving bodies with
`damp_peak`, `damp_radius` and `damp_width`.

### Gauge constraint

The electromagnetic system has the gauge constraint
``\mathcal C \equiv \nabla^\mu A_\mu - \mathcal H`` in addition. Its violations travel as waves. The
damped equation is

```math
\nabla^\mu\nabla_\mu A_\nu = \nabla_\nu\mathcal H + R_{\nu\mu}A^\mu + \gamma_0\,n_\nu\,\mathcal C ,
```

which adds one term to the evolution of ``\Psi_\mu``:

```math
\partial_t\Psi_\mu = \cdots + \gamma_0\,\alpha\,n_\mu\,\mathcal C , \qquad
\mathcal C = n^\mu\Psi_\mu + \gamma^{ij}\psi_{ij} - \Gamma^\mu A_\mu - \mathcal H .
```

Since ``n_\mu = -\alpha\,\delta^t_\mu``, only the equation for ``\Psi_t`` changes. In flat space the
constraint then obeys a damped wave equation,

```math
-\partial_t^2\mathcal C + \partial^i\partial_i\mathcal C = \gamma_0\,\partial_t\mathcal C .
```

The rate ``\gamma_0`` is the `γ0` keyword of the electromagnetic initial conditions.

## Characteristics and boundary conditions

The history of a boundary is a timelike surface in spacetime, with outward unit normal ``r^\mu``.
Boundary conditions are stated for observers who move with the surface, with four-velocity
``u^\mu`` tangent to it. The two define the null vectors

```math
\ell^\mu = \frac{u^\mu + r^\mu}{\sqrt2}, \qquad k^\mu = \frac{u^\mu - r^\mu}{\sqrt2},
```

and, with ``\sigma_{\mu\nu} = g_{\mu\nu} + 2\ell_{(\mu}k_{\nu)}``, the characteristic modes

```math
U^+ \equiv k^\mu\partial_\mu\psi, \qquad
U^- \equiv \ell^\mu\partial_\mu\psi, \qquad
U^\perp_\mu \equiv \sigma_\mu{}^\nu\partial_\nu\psi .
```

``U^+`` leaves the domain and ``U^-`` enters it, so a boundary condition may only prescribe
``U^-``. For a surface at rest in flat space they reduce to
``U^\pm = (-\Psi \mp r^i\psi_i)/\sqrt2``. Because the construction uses the motion of the surface, it
holds for moving and rotating bodies too.

Wavezone sets ``U^-`` in three ways:

- **Exact data.** ``U^-`` is taken from a known solution. This is the default for initial
  conditions that have one.
- **Absorbing and reflecting surfaces.** ``U^{-\rm BC} = -\kappa\,U^+``.
- **Interfaces.** ``U^-`` is taken from the neighbouring grid block.

The coefficient ``\kappa`` sets the energy flux through the surface, as measured by its observers:

```math
r^\mu T_{\mu\nu}u^\nu = -\tfrac12\left(1-\kappa^2\right)\left(U^+\right)^2 .
```

The surface absorbs for ``|\kappa| < 1``, and ``\kappa = 0`` is purely outgoing. On a surface at
rest, ``\kappa = 1`` is the Dirichlet condition ``\partial_t\psi = 0`` and ``\kappa = -1`` the
Neumann condition ``r^i\psi_i = 0``.

### Electromagnetic field

The modes ``U^\pm_\mu`` carry a free index, so there are four incoming components:

- ``k^\mu U^-_\mu`` is set such that the gauge constraint vanishes at the boundary.
- ``\ell^\mu U^{-\rm BC}_\mu = -\kappa_g\,k^\mu U^+_\mu`` controls the gauge waves. With
  ``\kappa_g = 0`` none enter.
- The two components tangent to the surface carry the radiation. With the electric and magnetic
  fields of the surface's observers and
  ``W^\pm_\mu \equiv \sigma_\mu{}^\nu E_\nu \pm \varepsilon_\mu{}^\nu B_\nu``, the condition is

```math
W^-_\mu = \kappa\left[\cos\theta\;\sigma_\mu{}^\nu - \sin\theta\;\varepsilon_\mu{}^\nu\right]W^+_\nu .
```

Here ``\varepsilon_{\mu\nu}`` is the area form of the surface, ``\kappa`` sets the reflected amplitude
and ``\theta`` rotates the polarization. ``\kappa = 0`` absorbs, and ``\kappa = 1`` with
``\theta = \pi`` is a perfect conductor. [`BinaryAbsorberPotentialIC`](@ref) and
[`BinaryScatteringIC`](@ref) take these coefficients.
