<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo/wavezone-lockup-tagline-dark.svg">
    <img alt="Wavezone.jl: scalar and electromagnetic wave evolution on hyperboloidal slices" src="logo/wavezone-lockup-tagline.svg" width="650">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/TakeTwiceDailey/Wavezone.jl/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/TakeTwiceDailey/Wavezone.jl/actions/workflows/tests.yml/badge.svg?branch=master"></a>
  <a href="https://taketwicedailey.github.io/Wavezone.jl/dev/"><img alt="Docs" src="https://img.shields.io/badge/docs-dev-blue.svg"></a>
  <a href="https://arxiv.org/abs/2607.14403"><img alt="arXiv:2607.14403" src="https://img.shields.io/badge/arXiv-2607.14403-b31b1b.svg"></a>
  <a href="https://arxiv.org/abs/2612.12985"><img alt="arXiv:2612.12985" src="https://img.shields.io/badge/arXiv-2612.12985-b31b1b.svg"></a>
</p>

# Introduction

Wavezone.jl evolves scalar and electromagnetic waves in three dimensions with
high-order finite differences on CPUs and GPUs via **[ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl)**. Moving boundaries can be excised
from the grid in the near zone and a hyperboloidal layer carries the radiation to
future null infinity in the wave zone, where it is measured directly.

**[Read the documentation](https://taketwicedailey.github.io/Wavezone.jl/dev/)**
for installation, tutorials, the numerical methods and the API.

## Quick start

With Julia 1.13 or newer, started with `julia -t auto`:

```julia
using Pkg
Pkg.add(url="https://github.com/TakeTwiceDailey/Wavezone.jl")
```

```julia
using Wavezone

prob = WaveProblem(PlaneWaveIC(); tmax=5.0)
result = solve(prob, Asymmetric(DP52()), RK53(); n=32, CFL=0.3, excise=false, save=false)
result.final_L2_error
```

This is research code. Questions and bug reports are welcome as GitHub issues,
but support is not guaranteed and the API may change.

## Citation

If you use Wavezone.jl in your research, please cite the relevant paper:

- C. Dailey, *Upwind embedded boundary SBP operators: New high order numerical
  schemes for excision boundaries on Cartesian grids*,
  [arXiv:2607.14403](https://arxiv.org/abs/2607.14403).
- C. Dailey, A. Zenginoğlu and S. Bernuzzi, *Scalar and electromagnetic wave
  binary superradiance via a dynamic boundary excision method on hyperboloidal
  slices*, [arXiv:2612.12985](https://arxiv.org/abs/2612.12985).

## License

MIT; see [LICENSE](LICENSE).
