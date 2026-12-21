# Sources and scatterers

A [`WaveProblem`](@ref) combines initial data with a *model*. The default model,
[`VacuumWave`](@ref), adds nothing to the wave equation. Other models add a term inside the
Cartesian cube. The surrounding patches and the hyperboloidal layer stay source-free, so everything
measured at null infinity has left the interaction region.

## Writing a source

To add a source ``Q`` to ``\partial_t^2\psi - \nabla^2\psi + m^2\psi = Q``, define a type and one
method:

```julia
using Wavezone

struct PulsedBall <: AbstractWaveModel
    strength::Float64
    radius::Float64
end

function Wavezone.cartesian_source(model::PulsedBall, U, x, t, params)
    q = 1 - (x[1]^2 + x[2]^2 + x[3]^2)/model.radius^2
    Q = q > 0 ? model.strength*q^6*sin(0.2t) : 0.0
    return Wavezone.StateVector(0, 0, 0, 0, -Q)
end

layer = HyperboloidalLayerSpec(onset=90.0, scri=120.0, placement=EmbeddedLayer())
prob = WaveProblem(ZeroInitialData(); model=PulsedBall(0.1, 20.0), l=100.0, tmax=150.0)
result = solve(prob, Asymmetric(DP52()), RK53(); n=41, layer=layer, excise=false,
               scri_diagnostics=ScriDiagnosticSpec(lmax=2))
```

- The method returns the right-hand side of the first-order system. ``Q`` enters the fifth component
  with a minus sign, because ``\Psi = -\partial_t\psi``.
- The source must vanish before the surface of the cube, here for `radius < l/2`.
- The function runs inside the compute kernels. To work on a GPU it must not allocate, and the model
  must be an immutable type with concrete fields.

[`CompositeWaveModel`](@ref) adds two models together.

## Incoming waves

There are two ways to send a multipole wave inwards:

- [`IncomingMultipolePulseIC`](@ref) is initial data: a compact shell of incoming radiation inside
  the cube. It suits short, broadband pulses.
- [`IncomingMultipoleInjector`](@ref) is a source on a spherical shell inside the cube. It creates
  the incoming wave on its inner side and nothing on its outer side, and waves coming back pass
  through it unchanged. It suits long signals with a narrow frequency band.

```julia
pulse = IncomingMultipolePulseIC(amplitude=1.0, center=80.0, width=30.0,
                                 frequency=0.15, ell=1, m=1)
injector = IncomingMultipoleInjector(pulse; inner_radius=28.0, outer_radius=46.0)
prob = WaveProblem(ZeroInitialData(); model=injector, l=100.0, tmax=260.0)
```

The pulse must reach the outer radius of the injector only after ``t = 0``: here it starts at
``80 - 30 = 50 > 46``. [`IncomingMultipoleToneBurstIC`](@ref) gives a signal with a long constant
part between smooth ramps. [`incoming_profile_energy`](@ref) returns the exact incoming energy, to
normalize a scattering experiment.

## Scattering off a binary

[`BinaryScatteringIC`](@ref) sends an incident wave onto two absorbing bodies on a circular orbit.
The incident wave ``\psi_{\rm inc}`` is known in closed form, so only the scattered part of the field,

```math
\psi_{\rm s} = \psi - \psi_{\rm inc} ,
```

is evolved. It starts from zero and is driven by the bodies' surfaces, where the
[absorbing boundary condition](../methods/equations.md) holds for the total field ``\psi``. The incident
wave is never put on the grid, so its pulse may be longer than the grid is wide.

```julia
l, n = 100.0, 81
h = l/(n - 1)
pulse = PolynomialPulseIC(center=110.0, halfwidth=70.0, frequency=0.5/21, m=1)
ic = BinaryScatteringIC(RegularScalarDipole(pulse); R=21.0, ω=0.5/21)
layer = HyperboloidalLayerSpec(onset=120.0, scri=150.0, placement=EmbeddedLayer())

result = solve(WaveProblem(ic; l=l, tmax=350.0), Asymmetric(DP52()), RK53();
               n=n, nr=n, CFL=1.6, layer=layer, damp_peak=5.0, gauge_damp_peak=5.0,
               inner_shell=true, R3_in=8.8, R3_out=8.8 + 5.6h, nr3=9, na3=11,
               max_cfl_penalty=99.0,
               scri_diagnostics=ScriDiagnosticSpec(lmax=4, every=10),
               absorber_flux_diagnostics=AbsorberFluxDiagnosticSpec(every=10))

absorbed = -result.absorber_flux.energy_work[end]/incoming_profile_energy(pulse)
```

This run takes about 1000 time steps. Use a [GPU](backends.md) for it, or a smaller `tmax` to try it out.

- [`RegularScalarDipole`](@ref) gives a scalar wave. [`RegularHertzDipole`](@ref) gives an
  electromagnetic wave of electric or magnetic parity; use
  [`MaxwellScriDiagnosticSpec`](@ref) for its radiation.
- `Z=1` absorbs and `Z=0` reflects. For the electromagnetic wave, `κ=0` absorbs and `κ=1` is a
  perfect conductor.
- `spin` is the angular velocity of each body about its own centre. Give the same value to
  [`AbsorberFluxDiagnosticSpec`](@ref) as `rotation_rate`.
- The bodies need body-fitted shells, so `inner_shell=true` is required.
- The pulse must reach the bodies only after ``t = 0``. Here it starts at ``110 - 70 = 40``, and the
  bodies' surfaces extend to ``21 + 8.8 = 29.8``.

The radiation diagnostics record the scattered part alone. The surface diagnostics use the total field,
and list the incident wave's own share separately.

Waves with ``\omega < m\Omega`` can gain energy from absorbing bodies that rotate or orbit. This is
rotational superradiance; [Wong2019](@cite) treats a black-hole binary.

!!! warning "Prescribed charges do not scatter"
    [`BinaryScalarChargeIC`](@ref) is the field of two charges on prescribed orbits. The equation is
    linear, so a wave added to it passes through undisturbed.

## New initial data

An exact solution needs a subtype of [`AbstractInitialCondition`](@ref) and a method of
`Wavezone.fU`. Initial data without a known solution need `Wavezone.seed_fU` instead. The docstring
of [`AbstractInitialCondition`](@ref) lists what excision and hyperboloidal layers require in
addition.

## Details

The derivations are in the repository:

- `docs/incoming_radiation.md`: the incoming multipoles and the injector
- `docs/incident_energy_normalization.md`: the incoming energy
