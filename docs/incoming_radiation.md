# Controlled incoming radiation in the Cartesian block

The incident-wave constructions use data or forcing supported strictly
inside the central Cartesian block.  The cubed-sphere shells and the
hyperboloidal layer therefore remain source free.  This separation is useful
both numerically (the shell SATs are unchanged) and physically (all radiation
measured at future null infinity has propagated out of the interaction
region).

The implementation provides two complementary constructions:

1. a compact, exactly ingoing multipolar shell in the initial data, and
2. a matched spherical-annulus source for longer, more nearly monochromatic
   incident waves.

The first is the cleanest broadband code test.  The second is the preferred
eventual frequency scanner: a low-frequency narrow-band packet cannot fit
inside a sphere of radius `l/2` without an unacceptably large spectral width.

## Exact advanced-time multipoles

Let

```math
v=t+r, \qquad r=(x^2+y^2+z^2)^{1/2},
```

and define a compact complex profile

```math
F(v)=A\,B\!\left(\frac{v-v_c}{w}\right)
     e^{-i\omega(v-v_c)+i\delta},
```

where

```math
B(z)=
\begin{cases}
\exp\!\left(1-\dfrac{1}{1-z^2}\right),& |z|<1,\\[4pt]
0,&|z|\geq 1.
\end{cases}
```

Thus `F` is smooth to all orders and has exact support
`v_c-w < v < v_c+w`.  Starting from the incoming monopole `F(v)/r`, apply
the solid-harmonic derivative

```math
(\partial_x+i\,\mathrm{sgn}(m)\partial_y)^\ell,
\qquad |m|=\ell,
```

for `ell = 1,2`.  Equivalently, the real scalar evolved by the code is

```math
\psi^{\rm in}_{\ell m}=\Re\!\left[Y_{\ell m}(\theta,\phi)
G_\ell(v,r)\right], \qquad |m|=\ell,
```

with the sectoral modes

```math
\begin{aligned}
G_0 &= \frac{F}{r},\\
G_1 &= \frac{F'}{r}-\frac{F}{r^2},\\
G_2 &= \frac{F''}{r}-\frac{3F'}{r^2}+\frac{3F}{r^3}.
\end{aligned}
```

An overall constant associated with the normalization of `Y_lm` is absorbed
in `amplitude`.  These fields solve the massless flat-space wave equation
wherever their support is away from the origin.  The sign convention
`exp(-i omega t + i m phi)` makes positive `m` carry positive `J_z` as it
propagates outward; while the packet is incoming, both its outward energy
flux and outward angular-momentum flux are negative.

At `t=0` the support is the spherical shell

```math
v_c-w < r < v_c+w.
```

Requiring

```math
0<v_c-w, \qquad v_c+w<\frac{l}{2}
```

puts the complete shell inside the largest sphere contained in the cube.  In
particular the data vanish exactly on every cube face and in every spherical
block.  The hyperboloidal initial state is consequently exactly zero.

Although the advanced branch alone has `1/r` factors, its Cauchy data are
smooth because their support is initially separated from `r=0`.  The regular
continuation through the focus is easiest to see for the monopole:

```math
\psi_{00}^{\rm reg}=\frac{F(t+r)-F(t-r)}{r}.
```

Since `F(-r)=0` at `t=0`, this has precisely the advanced-branch initial data;
the retarded term appears only after the wave reaches the origin.  Applying
the same solid-harmonic derivatives gives the regular higher-multipole
continuation.  Thus the numerical evolution should focus and re-emerge as an
outgoing wave without an artificial inner boundary condition.

The public constructor is

```julia
IncomingMultipolePulseIC(
    amplitude=1.0,
    center=38.0,
    width=8.0,
    frequency=0.4,
    phase=0.0,
    ell=1,
    m=1,
)
```

with implemented choices `(ell,m) = (0,0), (1,+-1), (2,+-2)`.  The dipole
`m=+1` packet is the primary scattering probe; changing the sign of `m` is a
particularly useful angular-momentum control, and `ell=m=2` tests the binary
symmetry and mode-coupling diagnostics.

### Flat-top tone bursts

For a frequency scan, `IncomingMultipoleToneBurstIC` replaces the
single bump by a constant-amplitude carrier with compact `C^7` ramps.  Let
`p=plateau_width`, `w=ramp_width`, and

```math
v_1=v_c-p/2-w,\quad v_2=v_c-p/2,\quad
v_3=v_c+p/2,\quad v_4=v_c+p/2+w.
```

Using the degree-15 smoothstep `s` defined below for the annular cutoff, the
envelope is

```math
A(v)=A_0\begin{cases}
0,&v\leq v_1,\\
s((v-v_1)/w),&v_1<v<v_2,\\
1,&v_2\leq v\leq v_3,\\
s((v_4-v)/w),&v_3<v<v_4,\\
0,&v\geq v_4.
\end{cases}
```

The generating function is `F(v)=A(v) exp(-i*omega*(v-v_c)+i*phase)`.
The first seven envelope derivatives vanish at every support/plateau join;
the implementation evaluates the first three profile derivatives
analytically, as required by the exact `ell<=2` advanced-time fields.  The
plateau duration controls the main frequency width independently of the
ramp duration, while the resolved smooth ramps suppress sharp-window
artifacts.

```julia
tone = IncomingMultipoleToneBurstIC(
    amplitude=1e-3,
    center=1460.0,
    plateau_width=1200.0,
    ramp_width=800.0,
    frequency=0.0275,
    phase=0.0,
    ell=1,
    m=1,
)
injector = IncomingMultipoleInjector(
    tone; inner_radius=28.0, outer_radius=46.0)
```

This example has advanced-time support `60<v<2860`, so its injection window
is `14<t<2832`.  For an `ell=m=1` packet and binary rotation rate
`Omega=0.04`, direct spectral preflight with the radiated-energy weight
`omega^4` places approximately 99.74% of its positive-frequency energy below
the threshold `omega=m*Omega`.  Recheck that fraction from the profile's
spectrum whenever changing the carrier or envelope widths.

It is intended with `ZeroInitialData()`; using a tone burst
directly as initial data additionally requires its complete support to fit
inside `r<l/2`.

## Matched annular injection

A compact initial shell has a frequency width of order `1/w`, while its
half-width is limited by the Cartesian inradius.  This is too broadband for
clean scans when the interesting frequency is much smaller than `1/l`.
Longer packets are generated instead on a spherical annulus

```math
r_{\rm in}<r<r_{\rm out}<\frac{l}{2}.
```

Let `chi(r)` equal one for `r <= r_in`, zero for `r >= r_out`, and transition
smoothly across the annulus.  The implementation uses a degree-15 `C^7`
smoothstep,

```math
\begin{aligned}
s(q)={}&6435q^8-40040q^9+108108q^{10}-163800q^{11}\\
       &+150150q^{12}-83160q^{13}+25740q^{14}-3432q^{15},\\
\chi(r)={}&1-s\!\left(\frac{r-r_{\rm in}}
                             {r_{\rm out}-r_{\rm in}}\right).
\end{aligned}
```

Instead of adding a generic local forcing, which would radiate in both radial
directions, use the wave operator applied to the cut-off incoming solution.
For the convention

```math
\partial_t^2\psi-\nabla^2\psi=Q,
```

and an exact vacuum incident field `psi_in`, this gives

```math
Q=-\left[2\chi'\,\partial_r\psi^{\rm in}
 +\left(\chi''+\frac{2\chi'}{r}\right)\psi^{\rm in}\right].
```

The source is exactly zero off the annulus.  It produces the prescribed
advanced-time wave on its inner side while its matched cutoff removes the
unwanted incident field on the outer side.  It is prescribed rather than
state dependent, so subsequently outgoing radiation can cross the annulus
without being absorbed or altered.  In the first-order variables
`Psi=-partial_t psi`, the model hook contributes `(0,0,0,0,-Q)`.
The two derivatives in `Q` leave a globally `C^5` source, so this cutoff does
not impose a lower differentiability ceiling on DP5-2 convergence.

For example,

```julia
pulse = IncomingMultipolePulseIC(
    amplitude=1e-3, center=68.0, width=20.0,
    frequency=0.4, ell=1, m=1)
injector = IncomingMultipoleInjector(
    pulse; inner_radius=28.0, outer_radius=46.0)

problem = WaveProblem(
    ZeroInitialData(); model=injector, l=100.0, tmax=100.0)
layer = HyperboloidalLayerSpec(
    onset=90.0, scri=120.0, placement=EmbeddedLayer())
result = solve(problem, Asymmetric(DP52()), RK53();
               n=33, nr=33, CFL=0.2, layer=layer,
               excise=false, save=false)
```

The temporal profile must initially miss the annulus,

```math
v_{\rm support,start}>r_{\rm out},
```

(`v_c-width` for the bump and `v_1` for the tone burst), so the zero Cauchy
state and source are compatible at `t=0`.  Unlike compact
initial data, the profile's upper support endpoint need not fit inside the
cube. Increasing a tone burst's `plateau_width` and moving `center` later
gives a long, narrow-band wave train while the *spatial source* remains
confined to the same Cartesian annulus.

The radial transition must be resolved like any other smooth coefficient.
The example above is only a qualitative starting point; quantitative
one-way injection tests should increase resolution until incident flux and
mode content converge.  The exact continuum incident-energy oracle and its
comparison with the cleared numerical control are derived in
`docs/incident_energy_normalization.md`.

The injector currently requires a hyperboloidal exterior.  A finite-radius
SAT would need boundary data for the unknown total scattered solution, which
neither the incident profile nor an unrelated analytic IC can supply.

## Scattering program and controls

Wong's binary-superradiance calculation decomposes the asymptotic field into
incoming and outgoing spherical Hankel waves and predicts frequency sidebands
related by the binary rotation frequency.  In the low-frequency treatment,
the leading massless amplification channel is the co-rotating `ell=m=1`
mode.  These facts motivate the following numerical sequence:

1. Send `m=+1` packets through vacuum and verify negative incident flux,
   regular focusing, and equality of incident and outgoing energy.
2. Repeat with `m=-1`.  Its `J_z` must reverse, and it is a control against a
   spurious sign-independent gain.
3. Use frequencies below, near, and above the anticipated rotational
   threshold; include an amplitude rescaling test to verify linear response.
4. Resolve the outgoing `(ell,m)` spectrum and sidebands at future null
   infinity, and close the energy/angular-momentum balance with the Cartesian
   absorption diagnostic.
5. Use `ell=m=2` as a second incident family and as a check on binary
   selection rules.

This setup follows the partial-wave language of
[Wong (2019)](https://arxiv.org/abs/1905.08543) and is complementary to the
ingoing Gaussian packets used in the 2+1-dimensional cavity experiments of
[Ribeiro, Zilhao, and Cardoso (2022)](https://arxiv.org/abs/2201.13407).
The matched annular source is more useful here than a compact plane beam:
a transversely windowed beam diffracts, mixes many `(ell,m)` modes, and is not
exactly one-way on a finite Cartesian domain.

## Important limitation: prescribed scalar charges are not scatterers

The flat scalar equation is linear.  Superposing this incident wave with the
existing prescribed binary scalar-charge solution does **not** make those
charges scatter or absorb it.  Moreover, `BinaryScalarChargeIC` with
`excise=true` supplies time-dependent SAT data for its own exact solution;
the unknown total scattered field does not have corresponding exact excision
data.  It must therefore not be used as the production scattering problem.

The intended next-stage problem combines `IncomingMultipoleInjector` with a
Cartesian binary response/absorption model through `CompositeWaveModel` and
runs with `excise=false`.  That model, rather than the incident-wave
construction, supplies the physical interaction.  The annulus should enclose
the complete binary interaction region with a comfortable buffer while still
satisfying `r_out < l/2`.
