# Getting started

## Installation

Wavezone.jl needs Julia 1.13 or newer. With [juliaup](https://github.com/JuliaLang/juliaup):

```
juliaup add 1.13
juliaup default 1.13
```

Start Julia with one thread per CPU core, `julia -t auto`, and install the package once:

```julia
using Pkg
Pkg.add(url="https://github.com/TakeTwiceDailey/Wavezone.jl")
```

To run the examples and scripts, or to change the code, clone the repository instead:

```
git clone https://github.com/TakeTwiceDailey/Wavezone.jl.git
cd Wavezone.jl
julia -t auto --project=. -e 'using Pkg; Pkg.instantiate()'
julia -t auto --project=.
```

## A first run

A run takes three things: a problem, a spatial operator and a time integrator. This one evolves a
plane wave to ``t = 5`` and compares it with the exact solution. The output below was produced
when this page was built.

```@example first
using Wavezone

prob = WaveProblem(PlaneWaveIC(); tmax=5.0)
result = solve(prob, Asymmetric(DP52()), RK53(); n=32, CFL=0.3, excise=false, save=false)
result.final_L2_error
```

- [`WaveProblem`](@ref) holds the initial condition, the size of the domain and the final time.
- [`DP52`](@ref) is an operator of 5th order in the interior and 2nd order at boundaries.
  [`Asymmetric`](@ref) selects the upwind scheme, which is the one to use.
- [`RK53`](@ref) is a 5-stage, 3rd-order Runge–Kutta method.
- `n` is the number of grid points along each side of the central cube.

[`solve`](@ref) returns a [`WaveResult`](@ref). Its errors are relative: `final_L2_error = 0.01`
means one per cent of the norm of the exact solution. They are `nothing` when the problem has no
exact solution to compare with.

!!! note "Defaults to know about"
    `solve` excises a sphere from the centre of the cube unless you pass `excise=false`, and it
    writes its results to `3D_wave_data/` unless you pass `save=false`. Without further
    keywords, a run uses `tmax=20`, `CFL=0.8`, a massless field and `n=81`. In a clone of the
    repository you can change these defaults in `WaveConfig.toml`; an installed package cannot be
    edited, so pass the keywords.

## Choosing an operator and a time integrator

These pairs are a good starting point. The accuracy at boundaries limits the overall order, so
the integrator only has to match that.

| Operator | Integrator | Use |
|:--|:--|:--|
| `Asymmetric(DP52())` | `RK53()` | quick runs and exploration |
| `Asymmetric(DP73())` | `RK184()` | production |
| `Asymmetric(DP94())` | `RK205()` | highest accuracy, at high resolution |

An operator needs a minimum number of points across the grid: a run that is too coarse stops with
an error that says so. See [Operators and time stepping](methods/operators.md) for the whole
family.

## Next steps

- [Plane wave past an excised sphere](tutorials/plane_wave.md) measures convergence orders.
- [A pulse to null infinity](tutorials/pulse_to_scri.md) uses the hyperboloidal layer and
  measures radiated energy.
- [CPU and GPU](using/backends.md) explains how to run on a GPU.
