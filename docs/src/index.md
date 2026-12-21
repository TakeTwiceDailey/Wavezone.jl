```@raw html
---
layout: home

hero:
  text: 3D wave evolutions on an unbounded domain
  image:
    light: /wavezone-lockup-tagline.svg
    dark: /wavezone-lockup-tagline-dark.svg
    alt: Wavezone.jl
  actions:
    - theme: brand
      text: Getting started
      link: /getting_started
    - theme: alt
      text: Methods
      link: /methods/equations
    - theme: alt
      text: Validation
      link: /validation

features:
  - title: Embedded boundaries
    details: Closed convex and dynamic boundaries embedded on a regular Cartesian grid. 
    link: /methods/grid
  - title: High-order SBP operators
    details: Upwind summation-by-parts operators, up to 9th order inside and 4th order at boundaries.
    link: /methods/operators
  - title: Future null infinity on the grid
    details: A hyperboloidal layer carries outgoing radiation to infinity, where it is measured directly.
    link: /methods/hyperboloidal
  - title: Scalar and electromagnetic
    details: The scalar wave equation and the Maxwell 4-potential share the same operators and grid.
    link: /methods/equations
  - title: Radiation diagnostics
    details: Waveform modes, energy and angular momentum fluxes, and energy budgets.
    link: /using/diagnostics
  - title: CPUs and GPUs
    details: One source for CPUs and GPUs based on ParallelStencil.jl, in single or double precision.
    link: /using/backends
---
```

## What is Wavezone.jl?

Wavezone.jl evolves scalar and electromagnetic waves in three dimensions with high-order finite
differences. A Cartesian cube holds the near zone, where bodies can be excised and can move. Six
cubed-sphere patches around it carry the radiation outwards in the wavezone. With a hyperboloidal layer the
outermost grid points lie at future null infinity, so the radiation is read off there, without
extrapolation and without an artificial outer boundary.

The embedded-boundary operators are derived in [DaileySBP](@cite). The moving excision, the
hyperboloidal layer and the electromagnetic system are described in [DaileyDBE](@cite).

This is research code: questions and bug reports are welcome on GitHub, but support is not
guaranteed and the interface may change.

## Citing

If you use Wavezone.jl, please cite the paper or papers whose methods you use:

- C. Dailey, *Upwind embedded boundary SBP operators: New high order numerical schemes for
  excision boundaries on Cartesian grids*,
  [arXiv:2607.14403](https://arxiv.org/abs/2607.14403).
- C. Dailey, A. Zenginoğlu and S. Bernuzzi, *Scalar and electromagnetic wave binary
  superradiance via a dynamic boundary excision method on hyperboloidal slices*,
  [arXiv:2612.12985](https://arxiv.org/abs/2612.12985).
