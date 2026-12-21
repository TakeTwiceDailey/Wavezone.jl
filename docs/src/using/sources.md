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

## A rotating absorber

[`OrbitingBinaryAbsorber`](@ref) models two absorbing bodies on a circular orbit, as a smooth
coefficient ``a(t, x^i)`` in

```math
\Box\psi = a\,(\partial_t + \Omega\,\partial_\phi)\,\psi .
```

The absorption acts in the rotating frame. Waves with ``\omega < m\Omega`` therefore gain energy from
the rotation instead of losing it, which is rotational superradiance; [Wong2019](@cite) treats a
black-hole binary.

```julia
absorber = OrbitingBinaryAbsorber(alpha0=0.05, orbit_radius=12.0, core_radius=2.0,
                                  outer_radius=8.0, omega=0.04)
model = CompositeWaveModel(injector, absorber)
```

`scripts/validate_binary_scattering.jl` runs a complete scattering experiment with this model and
checks its energy balance.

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
- `docs/binary_scattering.md`: the absorber and its energy balance
