# Diagnostics

Diagnostics are requested with keywords of [`solve`](@ref) and returned as fields of the
[`WaveResult`](@ref). Fields of diagnostics that were not requested are `nothing`.

| Keyword | Specification | Result field | Measures |
|:--|:--|:--|:--|
| `scri_diagnostics` | [`ScriDiagnosticSpec`](@ref) | `radiation` | scalar radiation at null infinity |
| `interaction_diagnostics` | [`InteractionDiagnosticSpec`](@ref) | `interaction` | work of an incoming-wave source in the cube |
| `slice_charge_diagnostics` | [`SliceChargeDiagnosticSpec`](@ref) | `slice_charges` | energy and angular momentum on a time slice |
| `absorber_flux_diagnostics` | [`AbsorberFluxDiagnosticSpec`](@ref) | `absorber_flux` | flux through absorbing excision surfaces |
| `layer_energy_diagnostics` | [`LayerEnergyDiagnosticSpec`](@ref) | `layer_energy` | energy budget and constraints with a layer |
| `scri_error_diagnostics` | [`ScriErrorDiagnosticSpec`](@ref) | `scri_error` | error at null infinity against an exact solution |
| `maxwell_diagnostics` | [`MaxwellDiagnosticSpec`](@ref) | `maxwell` | electromagnetic energy, flux and charge |
| `maxwell_scri_diagnostics` | [`MaxwellScriDiagnosticSpec`](@ref) | `maxwell_scri` | electromagnetic radiation at null infinity |

Every specification has an `every` keyword: the number of time steps between samples. On a GPU some
diagnostics copy data to the host, so sample them sparsely.

## Radiation at null infinity

With a [hyperboloidal layer](../methods/hyperboloidal.md) the outermost grid points lie at null
infinity, and the radiation is read off there:

```julia
result = solve(prob, Asymmetric(DP52()), RK53(); n=61, layer=layer, excise=false,
               scri_diagnostics=ScriDiagnosticSpec(lmax=4))
rad = result.radiation
rad.radiated_energy[end]
```

The basic quantities are the radiation field and its time derivative, the news:

```math
\mathcal F = \lim_{r\to\infty} r\psi = \rho^+\phi\big|_{\mathscr I^+}, \qquad
\mathcal N = \partial_\tau\mathcal F .
```

The energy and angular momentum they carry away are

```math
\dot E = \oint \mathcal N^2\,d\Omega, \qquad
\dot J_z = -\oint \mathcal N\,\partial_\phi\mathcal F\,d\Omega .
```

Fluxes are positive outwards. [`RadiationDiagnostics`](@ref) holds their time series and integrals,
and the modes ``\mathcal F_{\ell m}`` and ``\mathcal N_{\ell m}`` up to `lmax`. The modes use
orthonormal complex spherical harmonics with the Condon–Shortley phase.
[`scri_mode_index`](@ref) gives the column of a mode:

```julia
news_11 = rad.news_modes[:, scri_mode_index(1, 1)]
```

`docs/notes/radiation_diagnostics.md` in the repository derives these formulas and their quadrature.

For a system that rotates with angular velocity ``\Omega``, pass `rotation_rate`. The combination
``\dot E - \Omega\dot J_z`` is then recorded as `helical_flux`.

## Closing an energy budget

Energy that enters through a source must be in the field, absorbed, or radiated. Four diagnostics
together check this: `interaction` for the work of the source, `absorber_flux` for the loss at
absorbing surfaces, `slice_charges` for what is still on the grid, and `radiation` for what has left.
Use the same `every` and `rotation_rate` for all of them. How well the budget closes measures the
quality of a run, also when no exact solution is known.

`interaction_diagnostics` needs `excise=false`, because it integrates over the whole cube, and
`absorber_flux_diagnostics` needs body-fitted shells. A run therefore uses one or the other.
[Scattering off a binary](sources.md#Scattering-off-a-binary) has no source in the cube and uses
the second.

## Electromagnetic fields

Which diagnostics apply depends on how the layer stores the potential, which the initial condition
decides:

| Layer form | Diagnostics |
|:--|:--|
| [`CovectorPotential`](@ref) | [`MaxwellDiagnosticSpec`](@ref) |
| [`InertialPotential`](@ref) | [`MaxwellScriDiagnosticSpec`](@ref), [`LayerEnergyDiagnosticSpec`](@ref) |

`solve` refuses combinations that do not match. The electromagnetic diagnostics use Heaviside–Lorentz
units. Powers in Gaussian units are smaller by a factor ``4\pi``.
