# Validation

The results on this page come from the two papers that describe the methods. The test suite
repeats smaller versions of many of these checks; run it with
`julia --project=. scripts/run_tests.jl`.

## A static excised sphere

A plane wave crosses the grid with a sphere excised from the cube, and is compared with the exact
solution at ``t = 500`` [DaileySBP](@cite). The error falls at a rate of about ``b + 1.5`` or better
for every operator, where ``b`` is the boundary order. The design rate is ``b + 1``.

![Relative error against resolution for the eight standard operators, on logarithmic axes.](assets/convergence_operators.svg)

*Standard operators, `DP21` to `DP94`. Dashed lines show the rate ``b + 1.5``.*

![Relative error against resolution for the four dispersive operators.](assets/convergence_dispersive.svg)

*Dispersion-relation-preserving operators, with the same reference lines.*

The two figures come from [DaileySBP](@cite).

## Long evolutions

The same problem was evolved to ``t = 10^4``, about 33 crossings of the domain, at the lowest
resolution. With constraint damping the error of every operator stays within 0.3 % of its early
mean. Without damping, some operators with boundary order 3 or higher grow slowly.

![Error over time for all operators, normalized by its early mean.](assets/long_runs.png)

*Undamped runs in colour, damped runs in grey. Figure from [DaileySBP](@cite).*

## Moving bodies and null infinity

![Magnetic field and field lines of two orbiting charged dipoles, from the bodies to null infinity.](assets/em_binary.png)

*The exact electromagnetic field of two orbiting charges with magnetic dipoles, scaled by the
physical radius. The outer edge of panels (a) and (b) is null infinity.*

This is the most demanding test: two excised bodies orbit at half the speed of light, each in its
own body-fitted shell, and the radiation leaves through a hyperboloidal layer. The exact solution is
known everywhere, including at null infinity. The runs cover two orbits, for scalar charges and for
electromagnetic sources.

![Relative errors against resolution for scalar and electromagnetic binaries, over the whole grid and at null infinity.](assets/convergence_binary.svg)

*Errors averaged over the last orbit: over the whole grid (top) and at null infinity only (bottom).
Dashed lines have the design order ``b + 1``. The bars span the smallest and largest error over the
orbit.*

![Error against GPU time for the three operators.](assets/cost.svg)

*Error against wall time on one NVIDIA A100 with 80 GB.*

The figures in this section come from [DaileyDBE](@cite).

## Limits of these results

- No energy estimate is known for embedded boundaries in two or three dimensions, so stability there
  rests on tests like these.
- Errors at null infinity converge less regularly than errors over the whole grid, as the bars in the
  figure show.
- The tests in this page use convex excised regions that are well resolved and well separated.
