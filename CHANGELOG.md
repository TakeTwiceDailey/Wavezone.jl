# Changelog

## 0.1.2 (2027-01-01)

Results change slightly for runs with moving body-fitted shells. Other runs that
kept the old minimum distances give the same results as before, up to round-off.

- Excised bodies can come closer together and closer to the cube faces. Two
  spheres need to be 5 grid cells apart, and a sphere 4 cells from a face, with
  every operator. Before, both needed 11 cells with D5-2, 15 with D7-3 and 19
  with D9-4. Grid lines too short for the chosen operator now take the widest
  narrower one that fits (D7-3, D5-2 or D3-1), at lower order. Longer lines are
  unchanged.
- The outer surface of a body-fitted shell must be 3, 4 or 5 cells from the cube
  faces with D5-2, D7-3 or D9-4.
- The artificial dissipation in the shells of moving bodies is weighted by the
  cell volume and acts on the fields the shell's energy is built from, so it can
  no longer add energy. In moving-binary runs the errors fell by 5 to 15%, at no
  measurable cost.
- The block seams of a moving body's shell, and exact boundary data on its
  surface, now use the flux form SAT: the penalty acts at the incoming
  characteristic speed of the moving grid. Before, both could add energy. In a
  short moving-binary run the errors changed by less than 0.1%.
- `solve` now stops with an error if a body-fitted shell is so close to the other
  body that it would read points inside that body. It also checks the minimum
  distance between two excised spheres for every initial condition.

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
