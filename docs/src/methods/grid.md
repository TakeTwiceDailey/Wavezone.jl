# Grid and excision

## The blocks

```@raw html
<GridSchematic />
```

*A slice through the grid, with a sphere excised from the cube. The dots are the points that the cube
and the patches share. The slice meets four of the six patches; the others lie above and below it.*

The domain has 7 blocks: a Cartesian cube of side `l`, and six cubed-sphere patches that fill the
space between the cube and a sphere. The patches share their boundary points with the cube and with
each other.

| Keyword | Meaning |
|:--|:--|
| `n` | points along each side of the cube, and along both angular directions of the patches |
| `nr` | radial points of the patches (default: `n`) |
| `l` | side of the cube (default: 100), given to [`WaveProblem`](@ref) |
| `Rout` | outer radius (default: `3l`), given to [`WaveProblem`](@ref) |

With a [hyperboloidal layer](hyperboloidal.md), the layer sets the outer radius instead of `Rout`.
A layer that starts on a block boundary adds six more patches, with `nr2` radial points.

The number of points grows as `n^3 + 6 n^2 nr`, so with `nr = n` most of them are in the patches.

## Excision

A closed convex region can be cut out of the cube. It is described by a level set
``\varphi(t, x^i)`` that is positive in the computational domain and zero on the surface. On every
grid line that meets the surface, the solver finds the crossing with a polynomial of the same
degree as the operator's boundary order, and hands the resulting offset to the
[embedded operators](operators.md#Embedded-boundaries).

With `excise=true`, the default, and an initial condition without its own geometry, the region is a
sphere at the centre of the cube. Its radius is `r_exc`, by default `l/14`. `R_orbit` sets it on a
circular orbit. Initial conditions for binaries bring their own geometry and motion.

The region must be convex and stay inside the cube. For every operator, an excised sphere must be at
least 4 grid cells from the cube faces, and two spheres at least 5 cells apart. Grid lines in between
that are too short for the operator take a [narrower one](operators.md#Embedded-boundaries), at lower
order. `solve` stops with an error if there is less room.

With body-fitted shells the overlap needs more. With ``b`` the operator's boundary order, the outer
surface of a shell must be ``b + 1`` cells from the cube faces, and ``\sqrt{3}\,b`` cells from the
other body's hole in the cube.

!!! note "Two bodies"
    A binary such as [`BinaryScalarChargeIC`](@ref) is excised as two spheres. The code also contains a
    single smooth surface with two lobes, `two_spheres=false`, which is not supported at the moment.

## Moving boundaries

![Grid values at the stages of a Runge–Kutta step while the boundary moves across a grid point.](../assets/moving_boundary.svg)

*A boundary that moves across grid points during one Runge–Kutta step. Points it uncovers already
carry a consistent history. Figure from [DaileyDBE](@cite).*

When the surface moves, it uncovers grid points that have no history. Wavezone keeps a band of
points inside the surface filled at every Runge–Kutta stage, both with the solution and with its
time derivative. A point that is uncovered can then complete the step like any other. This idea
follows [Gabbard2024](@cite), adapted to explicit methods. The band has two possible sources:

1. **A known solution inside.** The band is filled from an analytic solution. Convergence tests and
   prescribed sources use this.
2. **A body-fitted shell.** When the solution inside is not known, each body carries its own small
   spherical grid.

The surface may not move by more than about one grid cell per step.

## Body-fitted shells

![Left: the equatorial plane with two excised bodies on their orbit inside the cube. Right: a comoving spherical shell overlapping the Cartesian grid.](../assets/grid_layout.svg)

*(a) The grid for a binary, with a hyperboloidal layer outside the dashed circle. (b) A comoving
shell and its overlap with the Cartesian grid. Figure from [DaileyDBE](@cite).*

A shell moves rigidly with its body, without rotating. Its inner surface carries the physical
boundary condition. The Cartesian grid is cut inside the shell, so the two overlap, and each takes
its incoming data from the other by interpolation.

Shells are enabled with `inner_shell=true` and an initial condition that supports them. The
keywords `R3_in` and `R3_out` set the radii, and `shell_gap` sets the
width of the overlap in grid cells.
