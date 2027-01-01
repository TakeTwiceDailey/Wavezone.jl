# Changelog

## Unreleased

- The seams of a moving body's shell now use the flux form SAT: the penalty
  acts at the incoming characteristic speed. Its block seams could add energy
  before, in proportion to the square of the body's speed; now they cannot.
  Static runs are unchanged. In a short moving-binary run the errors changed
  by less than 0.1%.
- Exact boundary data on a moving body's surface now uses the same flux form
  SAT as those seams. Before, it left out a term proportional to the body's
  tangential velocity, and the surface could add energy. Static runs and
  absorbing bodies are unchanged.
- The artificial dissipation in the shells of moving bodies is weighted by the
  cell volume and acts on the fields the shell's energy is built from, so it can
  no longer add energy. In moving-binary runs the errors fell by 5 to 15%, at no
  measurable cost. All other blocks are unchanged.
- Two excised bodies can come closer together. Grid lines between them that are
  too short for the operator now take the widest narrower one that fits (D7-3,
  D5-2 or D3-1), so the spheres only need to be 5 grid cells apart. Before, they
  needed 11 cells with D5-2, 15 with D7-3 and 19 with D9-4. Longer lines are
  unchanged.
- Excised bodies can also come closer to the cube faces, in the same way: 4 grid
  cells for every operator, where D5-2 needed 11, D7-3 15 and D9-4 19. The outer
  surface of a body-fitted shell must be 3, 4 or 5 cells from the faces with
  these operators.
- `solve` now refuses a body-fitted shell whose outer surface is so close to the
  other body that it would read points inside that body. The minimum distance
  between two excised spheres is now checked for every initial condition.

## 0.1.1 (2026-12-29)

- Grid points that lie exactly on the excised sphere are now all treated the
  same way, as inside. Before, round-off decided which of them were evolved,
  so mirror-image points could differ. The default grid has 30 such points at
  `n = 141`. The effect on results is small: in comparison runs with D5-2 and
  D7-3, the error changed by less than one part in a million.
- Wavezone is in Julia's General registry, so the install command is now
  `Pkg.add("Wavezone")`.
- New logo and home-page animation in the documentation.

## 0.1.0 (2026-12-21): first public release

- Scalar and electromagnetic (4-potential) wave equations on a 3D multiblock
  domain: a Cartesian cube, cubed-sphere shells, and body-fitted inner shells.
- Upwind embedded-boundary SBP operators from D2-1 to D9-4, with
  dispersion-optimized D4-2, D5-2, D6-3 and D7-3.
- Low-storage Runge-Kutta schemes up to fifth order.
- Static and moving excision boundaries, including two orbiting bodies.
- Hyperboloidal layers and radiation diagnostics at future null infinity.
- CPU (threads) and NVIDIA GPU backends.
