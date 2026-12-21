# Hyperboloidal layer

Radiation is defined at infinity, but a grid is finite. A hyperboloidal layer resolves this: in a
shell around the near zone, the coordinates are changed so that a finite radius corresponds to
future null infinity, ``\mathscr I^+`` ("scri"). Nothing changes inside. The construction follows
[Zenginoglu2008](@cite) and [Zenginoglu2011](@cite).

## Coordinates

Let ``\rho`` be the radius on the grid. The layer starts at ``\rho = \rho_0`` (`onset`) and ends at
``\rho = \rho^+`` (`scri`). Its width is ``\Delta = \rho^+ - \rho_0``. Inside it,

```math
\Omega = 1 - \exp\left(1 - \frac{\Delta}{\rho-\rho_0}\right), \qquad
r = \frac{\rho}{\Omega}, \qquad
t = \tau + r - \rho .
```

At ``\rho = \rho_0`` we have ``\Omega = 1``, and all derivatives of ``\Omega`` vanish, so the layer joins
the interior smoothly. At ``\rho = \rho^+`` we have ``\Omega = 0`` and ``r = \infty``.

The time coordinate is chosen such that ``t - r = \tau - \rho``. Outgoing waves therefore look the
same on the grid as they would in the original coordinates, with speed 1. They are neither
stretched nor compressed, and need no more resolution near scri than elsewhere.

![Metric functions and characteristic speeds through the layer.](../assets/layer_profile.svg)

*Coefficients of the equations across a layer, with their limits at scri. The incoming speed
``c_-`` goes to zero there. Figure from [DaileyDBE](@cite).*

## Equations in the layer

Since fields fall off as ``1/r``, the code evolves a rescaled field in the conformal metric,

```math
g_{\mu\nu} = \Omega^2\eta_{\mu\nu}, \qquad \phi = \Omega^{-1}\psi ,
```

which has a finite limit at scri. With ``\phi_i \equiv \partial_i\phi`` and
``\Phi \equiv -n^\mu\partial_\mu\phi``, the system is that of the
[interior](equations.md#Scalar-field), with a potential ``V`` and tapered constraint damping as the
only additions:

```math
\begin{aligned}
\partial_\tau\phi &= \beta^i\phi_i - \alpha\Phi, \\
\partial_\tau\phi_i + \partial_i\left(\alpha\Phi - \beta^j\phi_j\right)
  &= \gamma_2\,\frac{\Omega^2}{\gamma_{\rho\rho}}\,\mathcal C_i, \\
\partial_\tau\Phi + \bar\nabla_i\left(\alpha\phi^i - \beta^i\Phi\right) &= V\phi ,
\end{aligned}
```

where ``\mathcal C_i = \partial_i\phi - \phi_i``. With
``\mathcal L \equiv \Omega - \rho\,\partial_\rho\Omega`` and the radial unit vector
``\hat\rho^i``, the metric functions are

```math
\begin{aligned}
\gamma_{ij} &= \delta_{ij} + \left(\gamma_{\rho\rho}-1\right)\hat\rho_i\hat\rho_j, &
\gamma_{\rho\rho} &= 2\mathcal L - \Omega^2, \\
\alpha &= \frac{\mathcal L}{\sqrt{\gamma_{\rho\rho}}}, &
\beta^i &= -\frac{\mathcal L-\Omega^2}{\gamma_{\rho\rho}}\,\hat\rho^i ,
\end{aligned}
```

and the potential and the radial speeds are

```math
V = -\frac{\Omega\left(2\mathcal L\,\partial_\rho\Omega
  + \rho\,\Omega\,\partial_\rho^2\Omega\right)}
  {\rho\,\mathcal L^2\sqrt{\gamma_{\rho\rho}}}, \qquad
c_+ = 1, \qquad c_- = -\frac{\Omega^2}{\gamma_{\rho\rho}} .
```

All of these stay finite at scri. The code never computes ``r = \rho/\Omega`` there; it uses the
analytic limits.

At scri the incoming speed is zero, so nothing enters the grid and **no outer boundary condition is
needed**. The layer requires a massless field, because a massive field does not reach null
infinity.

## Placing the layer

[`HyperboloidalLayerSpec`](@ref) offers two placements:

| | [`EmbeddedLayer`](@ref) | [`AlignedLayer`](@ref) |
|:--|:--|:--|
| Blocks | cube and 6 patches | cube and 12 patches |
| Onset | anywhere inside the patches | on the boundary between the two sets of patches |
| Radial points | `nr` | `nr` inside the onset, `nr2` in the layer |
| Condition | the onset must enclose the cube: ``\rho_0 > \sqrt3\,l/2`` | the onset is the outer radius of the first patches |

`EmbeddedLayer` gives the smaller grid and is the usual choice. For the default cube, `l = 100`, a
compact setup is

```julia
layer = HyperboloidalLayerSpec(onset=90.0, scri=120.0, placement=EmbeddedLayer())
```

A narrower layer saves points, but its coefficients vary faster and must still be resolved.

## Electromagnetic fields

For the 4-potential, the layer can store either of two sets of components:

- [`InertialPotential`](@ref) keeps the Cartesian components ``A_\mu`` of the interior and rescales
  each like a scalar field, ``\phi_\mu = \Omega^{-1}A_\mu``. The binary problems of
  [DaileyDBE](@cite) use this form.
- [`CovectorPotential`](@ref) uses the components in the layer's own coordinates and the Lorenz
  condition of the conformal metric.

In the first form, with ``\phi_{i\mu} \equiv \partial_i\phi_\mu`` and
``\mathcal C_{i\mu} = \partial_i\phi_\mu - \phi_{i\mu}``, the system is

```math
\begin{aligned}
\partial_\tau\phi_\mu &= \beta^i\phi_{i\mu} - \alpha\Phi_\mu, \\
\partial_\tau\phi_{i\mu} + \partial_i\left(\alpha\Phi_\mu - \beta^j\phi_{j\mu}\right)
  &= \gamma_2\,\frac{\Omega^2}{\gamma_{\rho\rho}}\,\mathcal C_{i\mu}, \\
\partial_\tau\Phi_\mu + \bar\nabla_i\left(\alpha\phi^i{}_\mu - \beta^i\Phi_\mu\right)
  &= V\phi_\mu + \frac{\alpha}{\Omega^3}\,\partial_\mu\mathcal H
  + \gamma_0\,\frac{\alpha}{\Omega}\,\xi_\mu\,\mathcal C .
\end{aligned}
```

The gauge damping acts along the Killing vector ``\xi^\mu = (\partial_\tau)^\mu`` of the layer.

The initial condition chooses the form, and the diagnostics belong to one form each; see
[Diagnostics](../using/diagnostics.md#Electromagnetic-fields). The full derivation of the second
form is in the repository, in `docs/notes/maxwell_potential_hyperboloidal/`.
