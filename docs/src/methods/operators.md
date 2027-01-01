# Operators and time stepping

## Summation by parts

A summation-by-parts (SBP) operator is a finite-difference derivative that satisfies a discrete
form of integration by parts. With it, the energy argument that shows a wave equation to be
well-posed can be repeated on the grid, which gives a stable scheme.

Wavezone uses *upwind* SBP operators [Mattsson2017](@cite). They come in pairs,

```math
D^\pm = H^{-1}\left(Q^\pm + \tfrac12 B\right), \qquad Q^+ = -(Q^-)^T ,
```

where ``H`` is a diagonal matrix of quadrature weights and ``B`` picks out the boundary values.
The pair satisfies

```math
u^T H D^+ v + (D^- u)^T H v = u^T B v .
```

The scheme [`Asymmetric`](@ref) uses ``D^-`` for the gradient and ``D^+`` for the divergence, and
adds dissipation with ``\tfrac12(D^+ - D^-)``. Compared with a centered scheme, this represents
short waves on the grid much better.

## Embedded boundaries

![A Cartesian grid cut by an elliptical boundary. Each grid line that meets the ellipse is cut there, and the insets show the offset of the boundary from the last grid point.](../assets/embedded_boundary.svg)

*A boundary cut through a Cartesian grid. Every grid line that meets it is cut there. Figure from
[DaileyDBE](@cite).*

The boundary of an excised region does not pass through grid points. On each grid line the
operators take the boundary position as a parameter: the offset ``\alpha`` between the boundary and
the last point of the line, in units of the grid spacing ``h``,

```math
x_l = x_1 - \alpha_l h, \qquad x_r = x_n + \alpha_r h .
```

``H``, ``Q^\pm`` and ``B`` are polynomials in ``\alpha``, chosen so that the SBP property and the
order of accuracy hold for every offset in the operator's range. For positive ``\alpha`` the
boundary value is extrapolated from the grid, and for negative ``\alpha`` it is interpolated. In
three dimensions the operators are applied line by line.

The two boundaries of a line each need as many points as the operator's closure is wide: 4, 8, 12 or
16 points in total for boundary order 1, 2, 3 or 4. A line between two excised bodies, or between a
body and a face of the cube, can be shorter than that. It then takes the widest of `DP73`, `DP52` and `DP31` that fits, over its whole length, so
that 4 points are enough for every operator. Each line still has the SBP property, at the order of the
operator it takes.

!!! warning "What is proven and what is tested"
    In one dimension the embedded scheme has an energy estimate, so it is provably stable. No such
    estimate is known in two or three dimensions with an embedded boundary. There, stability has
    been established by eigenvalue analysis in two dimensions and long evolutions in three, and
    it relies on [constraint damping](equations.md#Constraint-damping) [DaileySBP](@cite).

## The operator family

`DPpb` has order ``p`` in the interior and order ``b`` at boundaries. The table lists the range of
``\alpha`` and the largest spectral radius over that range, for the scheme `Asymmetric` uses on the
one-dimensional wave system, without and with constraint damping [DaileySBP](@cite). A smaller
spectral radius allows a larger time step.

| Operator | Range of ``\alpha`` | No damping | ``\gamma_2 h = 0.1`` |
|:--|:--|--:|--:|
| [`DP21`](@ref) | ``[0, 1)`` | 5.65 | 5.65 |
| [`DP31`](@ref) | ``[-1/5, 4/5)`` | 1.89 | 1.93 |
| [`DP42`](@ref) | ``[-1/2, 1/2)`` | 3.76 | 3.76 |
| [`DP52`](@ref) | ``[-1/2, 1/2)`` | 1.66 | 1.92 |
| [`DP63`](@ref) | ``[-3/5, 2/5)`` | 3.01 | 3.01 |
| [`DP73`](@ref) | ``[-3/5, 2/5)`` | 1.74 | 2.37 |
| [`DP84`](@ref) | ``[-2/3, 1/3)`` | 2.58 | 3.26 |
| [`DP94`](@ref) | ``[-2/3, 1/3)`` | 2.03 | 2.94 |
| [`DP42Dispersive`](@ref) | ``[-1/2, 1/2)`` | 4.16 | 4.16 |
| [`DP52Dispersive`](@ref) | ``[-1/2, 1/2)`` | 4.21 | 4.21 |
| [`DP63Dispersive`](@ref) | ``[-3/5, 2/5)`` | 4.24 | 4.24 |
| [`DP73Dispersive`](@ref) | ``[-3/5, 2/5)`` | 4.24 | 4.24 |

Three things follow from this:

- The odd orders cost the same per step as the even order below them and allow larger time steps.
  Prefer `DP52` to `DP42`, `DP73` to `DP63` and `DP94` to `DP84`.
- `DP21` is inefficient: `DP31` has the same stencil width and roughly a third of its spectral
  radius.
- The `Dispersive` variants trade order of accuracy for a better dispersion relation. At equal
  stencil width they are less accurate at these resolutions, but they keep the speed of short
  waves right, which helps when waves cross a large part of the grid.

Different regions and directions can use different operators:

```julia
op = WaveOperator(
    Asymmetric(DP84()),                                    # the cube
    OuterDirectionalOperator(radial=Asymmetric(DP63Dispersive()),
                             transverse=Asymmetric(DP63())))   # the outer patches
```

## Boundary terms

Boundary conditions and the coupling between grid blocks are imposed weakly, by simultaneous
approximation terms (SATs) [Carpenter1999](@cite). Such a term drives the boundary value of the
solution towards a target state ``U^{\rm BC}``:

```math
\partial_t U = L(U) + \tau_{\rm SAT}\,H_\alpha^{-1} e\left(U^{\rm BC} - e^T U\right),
```

where ``e^T U`` is the value of the solution at the boundary. In ``U^{\rm BC}`` only the incoming
characteristic is replaced; see [Equations](equations.md#Characteristics-and-boundary-conditions).

A shell that moves with a body uses the *flux form SAT*. In the shell's own coordinates the body's
velocity ``\boldsymbol v`` is a shift, which changes the characteristic fields and their speeds. The
penalty acts on the incoming field of those shifted equations, at its speed
``1 + \boldsymbol s\cdot\boldsymbol v`` for a face with outward normal ``\boldsymbol s``. With this
rate, a seam between two blocks that move together cannot add energy.

With boundary order ``b``, the expected order of convergence of the solution is ``b + 1``.

## Time stepping

The integrators are explicit low-storage Runge–Kutta methods [Ketcheson2010](@cite),
[Parsani2013](@cite). `RKso` has ``s`` stages and order ``o``. The first group below needs four
copies of the state, the second three.

| Storage | Methods |
|:--|:--|
| 3S* | `RK32`, `RK53`, `RK94`, `RK105`, `RK173`, `RK184`, `RK205` |
| 2S* | `RK33`, `RK54` |

Methods with many stages have large stability regions. They allow larger time steps, which more
than pays for the extra stages.

The time step is set by the `CFL` keyword of [`solve`](@ref), whose meaning depends on the grid:

- On the plain grid, ``\Delta t = \mathrm{CFL}\cdot h`` with ``h`` the grid spacing of the cube.
- With an embedded hyperboloidal layer, ``\Delta t = \mathrm{CFL}\cdot h / \lambda``, where
  ``\lambda`` is the largest sum of the wave speeds along the three grid directions. The cube alone
  has ``\lambda = 3``, so the same `CFL` gives a step at least three times smaller than on the
  plain grid, and larger values of `CFL` are stable.
- Body-fitted shells reduce the step further if their spacing requires it.

The largest stable `CFL` depends on both the operator and the integrator. On the plain grid,
[DaileySBP](@cite) observed limits of 2.1 for `DP52` and 1.2 for `DP94`, both with an 18-stage,
4th-order method.
