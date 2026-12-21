# Stationary hyperboloidal layers

Wavezone evolves the massless flat wave equation from the Cartesian source
region to future null infinity on a finite grid. The implementation has one
stationary, characteristic-preserving continuum formulation and two choices
for placing its onset in the cubed-sphere mesh.

## Coordinate construction

Let `rho` be the compact radial coordinate, `R` the layer onset, and `S` the
coordinate location of future null infinity. In the Cauchy region,

```text
rho = r,    tau = t.
```

For `R < rho <= S`, define

```text
chi   = (rho - R)/(S - R),
sigma = exp(1 - 1/chi),
Omega = 1 - sigma,
r     = rho/Omega,
t     = tau + r - rho.
```

The switch `sigma` is extended by zero for `rho <= R`. It and all of its
derivatives vanish at `R`, so `Omega=1` there and the transformed
coefficients match the Cauchy coefficients smoothly to all orders. At
`rho=S`, `Omega=0` and physical radius is infinite. The code evaluates
regular compact variables and explicit analytic scri limits there; it never
constructs `r=rho/Omega` at the endpoint.

The time transformation obeys

```text
t - r = tau - rho.
```

Consequently outgoing radial characteristics retain speed one in the
`(tau,rho)` continuum coordinates. Mapped speeds along a cubed-sphere
logical coordinate also contain the grid Jacobian. In embedded placement
Wavezone scans those pointwise mapped speeds during setup to choose a safe
timestep; that does not alter the unit outgoing continuum speed.

For reference, the regular coefficient fields used by the first-order
system are

```text
ell = Omega - rho Omega',
a   = ell/(2 ell - Omega^2),
b   = (ell - Omega^2)/(2 ell - Omega^2),
```

with state `(u,D_X,D_Y,D_Z,P)` and

```text
u_tau = -a P - b D_n.
```

They reduce exactly to the Cauchy state at `R`. At scri, the outgoing speed
is one and the incoming radial speed is zero, so no outer boundary condition
or radial SAT is imposed.

## Placement modes

Both modes use `HyperboloidalLayerSpec` and the same profile, transformed
fluxes, exact-solution interface, and scri treatment.

| Placement | Grid topology | Meaning of `R` | Meaning of `S` |
|---|---|---|---|
| `AlignedLayer()` | Cartesian cube, six Cauchy shell patches, then six compact shell patches | Shell-1/shell-2 grid interface | Outer grid boundary and scri |
| `EmbeddedLayer()` | Cartesian cube and six shell patches only | Smooth coefficient level set inside shell 1; not a grid interface | Shell-1 outer grid boundary and scri |

Aligned placement is the conservative reference configuration: the
transformation begins on an existing spherical block interface. Embedded
placement removes the second shell and permits a smaller grid, provided `R`
still encloses the Cartesian cube.

For a cube of side `l`, embedded placement requires

```text
R > sqrt(3) l/2.
```

The useful compact setup for `l=100` is therefore `R=90`, `S=120`; the cube
circumsphere has radius `50sqrt(3) = 86.6025...`. A compact aligned example
uses `R=125`, `S=150`.

## Public API

Use the explicit layer specification in new code:

```julia
layer = HyperboloidalLayerSpec(
    onset=125.0,
    scri=150.0,
    placement=AlignedLayer(),
)

result = solve(problem, Asymmetric(DP52()), RK53();
               layer=layer, n=49, nr=37, nr2=17,
               CFL=0.1, m=0.0, save=false)
```

For an onset inside shell 1:

```julia
layer = HyperboloidalLayerSpec(
    onset=90.0,
    scri=120.0,
    placement=EmbeddedLayer(),
)

result = solve(problem, Asymmetric(DP52()), RK53();
               layer=layer, n=49, nr=33,
               CFL=0.1, m=0.0, save=false)
```

Omit `WaveProblem.Rout` when passing `layer`; the layer specification owns
the relevant radii. The older `hyperboloidal_layer=true` plus
`Rout`/`Rout2` spelling remains an aligned-placement compatibility path, but
it should not be used in new examples.

The present conformally regular implementation supports `m=0`. An initial
condition used with a layer must provide its regular compact exact state,
including a separately evaluated scri limit. `OutgoingDipolePulseIC` and
massless `BinaryScalarChargeIC` provide this interface.

## Resolution and cost

The point counts are explicit:

- `n` controls the Cartesian resolution and the two angular directions on
  each shell patch.
- `nr` controls shell 1's radial direction.
- `nr2` controls the compact second shell in aligned placement and is unused
  by embedded placement.

Changing `R` or `S` does not by itself change these counts. To benefit from a
smaller domain, reduce `nr` and, for aligned placement, `nr2` while retaining
enough points to resolve the coefficient transition and the SBP boundary
closures. Embedded placement also requires the shell-1 map not to fold; the
solver checks this condition during setup.

The runnable examples are:

```sh
julia --threads=auto --project=. examples/hyperboloidal_aligned.jl
julia --threads=auto --project=. examples/hyperboloidal_embedded.jl
```

They are short smoke runs, not convergence evidence.

## Binary validation

The parameterized validator evolves the exact massless binary field with
moving Cartesian excision boundaries, DP5-2, and RK53:

```sh
julia --threads=auto --project=. scripts/validate_hyperboloidal_binary.jl
```

Its default runs one short `n=51` case in each placement and writes nothing.
Use `--help` to list every option. A modest convergence sweep can be
requested explicitly:

```sh
julia --threads=auto --project=. scripts/validate_hyperboloidal_binary.jl \
  --placement=aligned \
  --n=49,61,73 --nr=37,46,55 --nr2=17,21,25 \
  --tfinal=7.5 --cfl=0.1 \
  --output=run_output/aligned_binary_validation.tsv
```

The corresponding embedded-grid sweep is:

```sh
julia --threads=auto --project=. scripts/validate_hyperboloidal_binary.jl \
  --placement=embedded \
  --n=49,61,73 --nr=33,41,49 \
  --tfinal=7.5 --cfl=0.1 \
  --output=run_output/embedded_binary_validation.tsv
```

Only request a long production endpoint after the short sweep is healthy.
For example, replace `--tfinal=7.5` by `--tfinal=3000`; this is deliberately
not a default because its wall time is machine- and resolution-dependent.
The validator reports pairwise and fitted orders when at least two
resolutions are supplied. Add `--min-order=VALUE` only when the selected
grids are known to be in the asymptotic regime.

The same driver can render the one-view compact-domain animation. Rendering
is opt-in and accepts only one placement and one resolution per invocation:

```sh
julia --threads=auto --project=. scripts/validate_hyperboloidal_binary.jl \
  --placement=embedded --n=49 --nr=33 \
  --tfinal=200 --cfl=0.1 \
  --visualize=true \
  --framedir=run_output/embedded_binary_tau200_frames
```

By default the solver chooses a cadence of roughly one hundred frames. Pass
`--frame-every=N` to set the timestep cadence explicitly. With `ffmpeg` on
`PATH`, the completed animation is
`FRAMEDIR/wave_animation.gif`; otherwise the PNG frames remain available.
For a production animation, explicitly change `--tfinal=200` to
`--tfinal=3000` and choose the desired resolution. Fewer frames make the GIF
smaller without changing the evolution.

## Numerical interfaces

The Cartesian/shell and shell/shell couplings use characteristic SATs with
the physical covector lift obtained from the inverse Jacobian. Angular patch
SATs use the actual `p` or `q` boundary direction on both sides. In embedded
placement the onset `rho=R` is not a numerical interface and receives no
SAT; only the smooth coefficient fields change there. Scri is an outflow/
zero-speed endpoint and likewise receives no imposed boundary data.
