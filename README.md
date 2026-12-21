<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo/wavezone-lockup-tagline-dark.svg">
    <img alt="Wavezone.jl: scalar and electromagnetic wave evolution on hyperboloidal slices" src="logo/wavezone-lockup-tagline.svg" width="650">
  </picture>
</p>

# Wavezone.jl

Wavezone.jl solves scalar and electromagnetic wave equations in three dimensions
with high-order finite differences. It runs on CPUs and NVIDIA GPUs through
[ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl), supports
static and moving excision boundaries, and can carry radiation to future null
infinity with a hyperboloidal layer.

This is research code. Bug reports and questions are welcome as GitHub issues,
but support is not guaranteed and the API may change.

### Domain
<img src="Meshblocks.png" width="200" height="200" style="float:right; padding: 10px;">

The basic domain has 7 three-dimensional blocks: a central Cartesian cube
surrounded by 6 curvilinear cubed-sphere patches. A grid-aligned
hyperboloidal layer adds a second set of 6 patches; an embedded-onset layer
uses the original 7 blocks and changes only smooth equation coefficients
inside the outer patches. Within the Cartesian block, a closed convex inner
boundary may be embedded in the regular grid and may move (for example, the
two orbiting excision surfaces used by the binary scalar-charge problem).

### Spatial Discretization

This code uses high order finite difference operators. They are upwind summation by parts operators that are designed for wave-like problems, up to 9th order accuracy in the interior, and up to 4th order accurate at the boundaries. These operators can support convex embedded boundaries in the inner block of the domain by way of interpolation.

### Time Integration

Several low-storage explicit Runge-Kutta methods are provided, up to 5th order
accurate.

The operators are described in [arXiv:2607.14403](https://arxiv.org/abs/2607.14403);
moving excision, the hyperboloidal layer and the electromagnetic system in
[arXiv:2612.12985](https://arxiv.org/abs/2612.12985). Equation names in the source
comments, such as "Eq. absorbing-scalar", are LaTeX labels in the arXiv sources.

## Requirements

Julia **1.13** or newer (`Project.toml` compat `julia = "1.13"`). The
committed `Manifest.toml` is resolved for 1.13 and uses manifest format 2.1,
which earlier Julia versions cannot read. With [juliaup](https://github.com/JuliaLang/juliaup):

```
juliaup add 1.13
juliaup default 1.13
```

The GPU backend needs an NVIDIA GPU supported by CUDA.jl.

## Installation

```
git clone https://github.com/TakeTwiceDailey/Wavezone.jl.git
cd Wavezone.jl
julia -t auto --project=.
```

```julia
using Pkg
Pkg.instantiate()   # first time only
```

## Usage

```julia
using Wavezone

# Quick start: a small, short plane-wave run compared with the exact solution.
prob = WaveProblem(PlaneWaveIC(); tmax=5.0)
result = solve(prob, Asymmetric(DP52()), RK53(); n=32, CFL=0.3, excise=false, save=false)
result.final_L2_error

# A higher-order run with the default static excision sphere. By default,
# solve() saves its output in 3D_wave_data/.
# Every spatial operator is passed as Asymmetric(kernel) or Centered(kernel)
# -- see "Spatial operators" below.
prob = WaveProblem(PlaneWaveIC())
result = solve(prob, Asymmetric(DP84()), RK205(); n=96, CFL=0.8)

# A different spatial operator per region -- e.g. dispersion-preserving in
# the outer shell's radial direction, a different family in the transverse
# directions, left uniform in the inner cube:
op = WaveOperator(Asymmetric(DP84()), OuterDirectionalOperator(radial=Asymmetric(DP63Dispersive()), transverse=Asymmetric(DP63())))
result = solve(prob, op, RK184(); n=96)
```

`run_simulation(res)`, with `res` from 1 to 6, is a shortcut for a much larger
problem: two orbiting scalar charges with excision, at `n=81` to `n=181`.
Defaults for `tmax`, `CFL`, the mass and `res` are in `WaveConfig.toml`; keyword
arguments override them. Runnable scripts are in [`examples/`](examples/).

`result` is a `WaveResult` holding the final simulation time. Its `L2`/`L∞`
error fields contain analytic errors when the complete model/initial-data pair has
a reference solution, and are `nothing` for initial-data-only problems.

### Spatial operators

Every spatial operator is a `SpatialOperatorKernel` (`DP21` through `DP94`,
plus `DP42Dispersive`/`DP52Dispersive`/`DP63Dispersive`/`DP73Dispersive`)
wrapped in `Asymmetric(...)` (the standard upwind/downwind, energy-stable
scheme) or `Centered(...)`. `WaveOperator`/`DirectionalOperator`/
`OuterDirectionalOperator` compose these to mix operators per region or
per axis, as in the example above.

### Initial-data-only problems and Cartesian source models

`WaveProblem` separates initial data from the equation model. The default
`VacuumWave()` preserves the source-free solver exactly; a compact model can
add a pointwise lower-order term to the Cartesian RHS:

```julia
struct MySource <: AbstractWaveModel
    strength::Float64
    radius::Float64
end

function Wavezone.cartesian_source(model::MySource, U, x, t, params)
    q = 1-(x[1]^2+x[2]^2+x[3]^2)/model.radius^2
    # Compact and smooth enough for a basic source; choose radius<l/2.
    Q = q > 0 ? model.strength*q^6 : 0.0
    return Wavezone.StateVector(0, 0, 0, 0, -Q)
end

prob = WaveProblem(my_initial_data; model=MySource(0.1, 20.0), tmax=20.0)
```

The hook returns a first-order RHS. Since the stored momentum is
`Ψ=-∂tψ`, a second-order source
`∂t²ψ-∇²ψ+m²ψ=Q` contributes `- Q` to its fifth component.
Initial-data-only types implement `Wavezone.seed_fU`; for a layer they also
implement `Wavezone.hyperboloidal_seed_fU` and opt in with
`Wavezone.supports_hyperboloidal_layer`. With `excise=false` and a
hyperboloidal exterior, neither an exact spacetime solution nor finite-radius
outer-boundary data are required. `compute_error` defaults to whether a
reference is available.

### Controlled incoming multipoles

Scattering experiments can launch a compact, purely incoming
sectoral multipole entirely inside the Cartesian block:

```julia
ic = IncomingMultipolePulseIC(
    amplitude=1e-3, center=38.0, width=8.0,
    frequency=0.4, ell=1, m=1)
prob = WaveProblem(ic; l=100.0, tmax=100.0)
layer = HyperboloidalLayerSpec(
    onset=90.0, scri=120.0, placement=EmbeddedLayer())
result = solve(prob, Asymmetric(DP52()), RK53();
               n=25, nr=25, layer=layer, excise=false)
```

For longer, narrower-band signals, `IncomingMultipoleInjector` applies the
matched wave-equation source on a smooth Cartesian annulus. Use it with
`ZeroInitialData()` and `excise=false`; it can later be combined with a
Cartesian scatterer through `CompositeWaveModel`.
`IncomingMultipoleToneBurstIC` supplies a compact `C7` turn-on/off with an
independently adjustable constant-amplitude plateau for production frequency
scans. The derivation, support
conditions, sign conventions, and recommended controls are in
[`docs/incoming_radiation.md`](docs/incoming_radiation.md).

### Orbiting binary absorber and balance diagnostics

`OrbitingBinaryAbsorber` provides two compact corotating interaction regions
for the open scattering problem.  It implements
`Box(psi)=alpha*(partial_t+Omega*partial_phi)psi` only in the Cartesian block.
`InteractionDiagnosticSpec` integrates the absorber and injector work with
the tensor-product SBP norm and exposes the complete helical balance through
`WaveResult.interaction`. `SliceChargeDiagnosticSpec` supplies the physical
energy, angular momentum, and helical charge remaining on the complete
hyperboloidal slice through `WaveResult.slice_charges`, so the balance can be
checked before the grid has fully cleared. The construction, signs, safety
conditions, and paired validation script are documented in
[`docs/binary_scattering.md`](docs/binary_scattering.md).  The independent
analytic incident-energy normalization and its finite-radius flux derivation
are in
[`docs/incident_energy_normalization.md`](docs/incident_energy_normalization.md).

### Embedded/moving excision boundary and the binary-orbiting-charge IC

```julia
# A closed, convex region can be excised from the inner cube's Cartesian
# grid -- static or moving (orbiting/translating). BinaryScalarChargeIC's
# excision surfaces orbit at its own R/ω (set on the IC itself, not solve()).
prob = WaveProblem(BinaryScalarChargeIC(R=20.0, m=0.0, φ=0.23))
result = solve(prob, Asymmetric(DP52()), RK53();
               n=64, CFL=0.3, m=0.0, excise=true)
```

This is the exact retarded field of two prescribed orbiting scalar charges.
The configured problem is massless; a nonzero Klein–Gordon mass and its tail
integral remain available for finite-radius Cauchy runs.

`excise=false` disables the embedded boundary entirely (a plain wave
equation on the full cubed-sphere domain). For a plain (non-orbiting) IC
like `PlaneWaveIC`, a static excision sphere is centered at the origin by
default, or set in motion via `solve(...; R_orbit=...)`.

### Stationary hyperboloidal layers

The massless flat wave equation has one shared, conformally regular
hyperboloidal formulation with two grid placements. Choose the placement
explicitly with `HyperboloidalLayerSpec`.

`AlignedLayer` puts the layer onset on the spherical interface between two
sets of cubed-sphere patches:

```julia
ic = OutgoingDipolePulseIC(Amp=1.0, r0=100.0, width=60.0)
layer = HyperboloidalLayerSpec(
    onset=125.0, scri=150.0, placement=AlignedLayer())
prob = WaveProblem(ic; l=100.0, tmax=20.0)

result = solve(prob, Asymmetric(DP52()), RK53();
               n=49, nr=49, nr2=49, CFL=0.1,
               layer=layer, excise=false, save=false)
```

`EmbeddedLayer` keeps the original seven-block grid. Only scri is a grid
boundary; the onset `R` is a smooth radial coefficient transition inside
the existing outer patches:

```julia
layer = HyperboloidalLayerSpec(
    onset=90.0, scri=120.0, placement=EmbeddedLayer())

result = solve(prob, Asymmetric(DP52()), RK53();
               n=49, nr=49, CFL=0.1,
               layer=layer, excise=false, save=false)
```

For the embedded placement, `R` must strictly enclose the Cartesian cube
(`R > sqrt(3)l/2`), while `S` is the spherical outer grid boundary. The
timestep is selected from a pointwise mapped-characteristic-speed scan.
The historical `hyperboloidal_layer=true`/`Rout2=...` spelling remains as
an aligned-placement compatibility path, but new code should use the
explicit layer specification.

For either placement, writing `R = onset`, `S = scri`, and

```text
chi   = (rho-R)/(S-R)
sigma = exp(1-1/chi)
Omega = 1-sigma
r     = rho/Omega
t     = tau + r-rho,
```

gives `t-r = tau-rho`. The switch and all of its derivatives match their
Cauchy values at `rho=R`. At `rho=S`, `Omega=0`; the outgoing radial
characteristic speed is one and the incoming speed is zero, so no outer
boundary condition or radial SAT is imposed. `OutgoingDipolePulseIC` and
the massless `BinaryScalarChargeIC` provide exact regular compact states.
The binary evaluator imposes a separately derived `Omega=0` state at scri,
including the `Omega'(S)` contribution to its radial derivative, without
constructing divergent physical coordinates.

The actual moving-source problem can be evolved through scri without any
source-dependent change to the layer equation or SATs:

```julia
ic = BinaryScalarChargeIC(m=0.0, φ=0.23, seed=:eternal)
layer = HyperboloidalLayerSpec(
    onset=90.0, scri=120.0, placement=EmbeddedLayer())
prob = WaveProblem(ic; l=100.0, tmax=200.0)
result = solve(prob, Asymmetric(DP52()), RK53();
               n=61, nr=61, CFL=0.3, m=0.0, layer=layer,
               excise=true,
               visualize=true, save=false)
```

For this combination `visualize=true` renders one full compact-domain view
of the regular radiation amplitude `rho*u`, including the Cartesian cube,
moving excision surfaces, layer onset, and scri. The exponential transition
must have enough points across it; narrowing the layer without increasing
resolution can leave a run pre-asymptotic. See
[`docs/hyperboloidal_layer.md`](docs/hyperboloidal_layer.md) for the
construction and `scripts/validate_hyperboloidal_binary.jl` for the canonical
short validation/visualization driver.

### Radiation diagnostics at future null infinity

An enabled hyperboloidal layer can extract the regular radiation field,
news, scalar spherical-harmonic modes, and canonical scalar energy/angular-
momentum fluxes directly at scri:

```julia
diagnostics = ScriDiagnosticSpec(
    lmax=4, every=1, rotation_rate=ic.ω)

result = solve(prob, Asymmetric(DP52()), RK53();
               n=61, nr=61, CFL=0.3, layer=layer,
               excise=true, save=true,
               scri_diagnostics=diagnostics)

rad = result.radiation
@show rad.radiated_energy[end]
@show rad.radiated_angular_momentum[end,3]
```

Fluxes are positive outward. Modes use orthonormal complex `Y_lm` with the
Condon--Shortley phase. When `save=true`, the time series and their explicit
convention metadata are written under the HDF5 `scri` group. The complete
derivation, cubed-sphere SBP surface measure, sign checks, and exact dipole
oracle are in
[`docs/radiation_diagnostics.md`](docs/radiation_diagnostics.md).

### Electromagnetic waves

The electromagnetic 4-potential in Lorenz gauge is evolved by the same
operators; choosing an electromagnetic initial condition selects it. See
[`docs/maxwell_potential_layer.md`](docs/maxwell_potential_layer.md).

### Backend selection (CPU/GPU)

The compute backend is a load-time [Preferences.jl](https://github.com/JuliaPackaging/Preferences.jl)
setting, not a `solve()` argument (kernels are compiled for one backend at a
time):

```julia
using Preferences
Preferences.set_preferences!(Wavezone, "backend" => "GPU")  # or "CPU"
```

Requires restarting Julia to take effect. Defaults to `"CPU"` if unset.

### Running the test suite

```
julia --project=. scripts/run_tests.jl
```

The tests run on the CPU whatever backend you have selected. Where `nvidia-smi`
works, they also start a GPU process and compare its results with the CPU's.

### Profiling (GPU)

```
julia -t auto --project=. scripts/profile_gpu.jl
```

Wraps `total_rhs_update!` in `CUDA.@profile` (CUDA.jl's own built-in
profiler, no separate `nsys`/`ncu` install required) and prints a
kernel-by-kernel timing breakdown -- edit the parameters at the top of the
script to profile a different operator/algorithm/resolution/mass
combination. See [CUDA.jl's profiling
docs](https://cuda.juliagpu.org/stable/development/profiling/) for
hardware-level detail beyond kernel timing (occupancy, achieved memory
bandwidth, register/local-memory usage), which needs Nsight Compute/Systems
installed separately.

## Citation

If you use Wavezone.jl in your research, please cite the relevant paper:

- C. Dailey, *Upwind embedded boundary SBP operators: New high order numerical
  schemes for excision boundaries on Cartesian grids*,
  [arXiv:2607.14403](https://arxiv.org/abs/2607.14403).
- C. Dailey, A. Zenginoğlu and S. Bernuzzi, *Scalar and electromagnetic wave
  binary superradiance via a dynamic boundary excision method on hyperboloidal
  slices*, [arXiv:2612.12985](https://arxiv.org/abs/2612.12985).

## License

MIT -- see [LICENSE](LICENSE).
