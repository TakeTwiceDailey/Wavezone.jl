# Plane wave past an excised sphere

This tutorial evolves a problem with a known solution, measures the error, and checks that it falls
at the expected rate. It is the standard first check for a new operator, a new grid or a new
machine.

## The problem

A plane wave crosses the domain. A sphere is excised from the centre of the cube, and the exact wave
is imposed on its surface and on the outer boundary. The sphere should therefore leave no trace, and
everything that differs from the plane wave is numerical error.

```julia
using Wavezone

prob = WaveProblem(PlaneWaveIC(); l=100.0, Rout=150.0, tmax=20.0)
result = solve(prob, Asymmetric(DP52()), RK53(); n=64, CFL=0.3, save=false)
result.final_L2_error
```

`l` is the side of the cube and `Rout` the radius of the outer boundary. Excision is on by default,
with a sphere of radius `l/14`.

## A convergence test

Run the same problem at several resolutions and fit the slope of the error:

```julia
ns = [48, 56, 64, 80]
errors = [solve(prob, Asymmetric(DP52()), RK53(); n=n, CFL=0.3, save=false).final_L2_error
          for n in ns]
```

The grid spacing is `l/(n-1)`. An operator with boundary order ``b`` should converge at order
``b + 1``.

![Relative error against resolution for three operators, with reference lines at the design orders.](../assets/tutorial_plane_wave.png)

*Dashed lines have the design order ``b + 1`` and pass through the last point of each series.*

| Operator | Integrator | n = 48 | n = 56 | n = 64 | n = 80 | Fitted order | Design order |
|:--|:--|--:|--:|--:|--:|--:|--:|
| `DP52` | `RK53` | 1.180e-03 | 6.630e-04 | 4.033e-04 | 1.767e-04 | 3.66 | 3 |
| `DP73` | `RK184` | 9.068e-04 | 4.155e-04 | 2.211e-04 | 7.830e-05 | 4.70 | 4 |
| `DP84` | `RK205` | 7.130e-04 | 2.817e-04 | 1.278e-04 | 3.559e-05 | 5.77 | 5 |

All three operators converge faster than their design order at these resolutions. That is common for
smooth waves on moderate grids, and the rate can drop as the grid is refined further. An order *below*
the design order would be a warning sign: the grid may be too coarse, or something is wrong.

The figure and the table are made by `docs/scripts/plane_wave.jl`. It runs on the CPU in about
17 minutes on a laptop.

## Things to try

- Pass `excise=false` to see how much of the error comes from the excised sphere.
- Compare `result.cartesian_L2_error`, the error in the cube alone, with the total.
- Move the sphere with `R_orbit=15.0`. The exact solution does not change.
- Lower `CFL`. If the error stays the same, it comes from the grid and not from the time step.
