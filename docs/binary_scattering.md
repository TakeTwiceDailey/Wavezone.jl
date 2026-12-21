# Orbiting-binary scattering model

The code supplies a dynamical interaction model for the open binary
scattering problem.  The prescribed scalar-charge solution remains useful as
an excision and hyperboloidal-layer test, but linear superposition with those
charges cannot scatter an incident scalar wave.  The scattering model instead
uses two compact, corotating dissipative regions inside the Cartesian block.

## Continuum model

Let the binary centers be

```math
z_{1,2}(t)=\pm R_b
 (\cos(\Omega t+\phi_0),\sin(\Omega t+\phi_0),0).
```

With a nonnegative compact coefficient

```math
\alpha(t,x)=\alpha_0\left[
 W(|x-z_1(t)|)+W(|x-z_2(t)|)\right],
```

the evolved equation is

```math
\Box\psi=\alpha K\psi,
\qquad K=\partial_t+\Omega\partial_\phi.
```

`W` is one through `core_radius`, zero from `outer_radius` outward, and a
degree-15 `C^7` transition between them.  The implementation requires

```math
r_{\rm outer}<R_b,
\qquad
|\Omega|(R_b+r_{\rm outer})<1,
\qquad
R_b+r_{\rm outer}<\frac l2.
```

These conditions keep the supports disjoint, strictly inside the helical
light cylinder, and strictly inside the largest sphere contained by the
Cartesian cube.  The cubed-sphere and hyperboloidal equations are therefore
unchanged.

The code stores `Psi=-partial_t(psi)`, so

```math
K\psi=-\Psi+\Omega(-y\psi_x+x\psi_y).
```

`OrbitingBinaryAbsorber` adds `+alpha*Kpsi` only to the fifth Cartesian
first-order equation.  This sign follows from

```math
\partial_t^2\psi-\nabla^2\psi=-\alpha K\psi.
```

## Energy, angular momentum, and helical balance

For the canonical scalar energy and the angular-momentum convention used by
the scri diagnostic, the work done on the field by the absorber is

```math
P_E^{\rm abs}=\int\alpha\,\Psi K\psi\,d^3x,
\qquad
P_J^{\rm abs}=\int\alpha(K\psi)\partial_\phi\psi\,d^3x.
```

Consequently its helical work is the negative-definite identity

```math
\boxed{
P_E^{\rm abs}-\Omega P_J^{\rm abs}
=-\int\alpha(K\psi)^2d^3x
=-\mathcal D_H\leq0.}
```

For the matched incoming-wave source, define `P_E^inj` and `P_J^inj` by the
same work-on-field convention.  The complete balance is

```math
H(T)-H(0)+H_{\mathscr I^+}(T)
+\int_0^T\mathcal D_Hdt
=\int_0^T(P_E^{\rm inj}-\Omega P_J^{\rm inj})dt,
\qquad H=E-\Omega J_z.
```

`SliceChargeDiagnosticSpec` evaluates `E(T)`, `J_z(T)`, and `H(T)` on the
complete Cauchy/hyperboloidal slice, so the balance is meaningful at finite
time. For matched initial data in vacuum and with the absorber,

```math
H^{\rm abs}(T)+H_{\mathscr I^+}^{\rm abs}(T)+\int\mathcal D_Hdt
=H^{\rm vac}(T)+H_{\mathscr I^+}^{\rm vac}(T).
```

For the annular-injector check, evolve the same zero initial data
and injector twice: an injector-only control (`ctrl`) and an
injector-plus-absorber model (`abs`).  Because source work is evaluated on
the evolved field, it need not agree between the two runs.  The matched
finite-time balance is therefore

```math
\Delta H_\Sigma^{\rm abs}-\Delta H_\Sigma^{\rm ctrl}
+H_{\mathscr I^+}^{\rm abs}-H_{\mathscr I^+}^{\rm ctrl}
+\int\mathcal D_Hdt
-\left(I_H^{\rm abs}-I_H^{\rm ctrl}\right)=0.
```

The validation script stores this difference together with both individual
balances and the analogous energy and angular-momentum identities (including
the signed absorber work).  Its time-series TSV retains every cumulative
term, so cancellation in the matched residual can be audited directly.

For a scattering observable, the differential source work must also be
reported.  The annular source is prescribed and cancels from the linear
field-difference equation, so the scri-flux difference relative to the
injector-only control is a valid fixed-incident-field (S-matrix) observable.
Energy is quadratic, however, and the source work can differ when the
returning binary response overlaps the still-active injector.  In that case
the scri-flux difference alone cannot be identified with energy transferred
from the binary: report the signed absorber work and differential source work
separately.  Causal separation, when practical, makes that attribution
especially transparent.

Production runs should therefore distinguish two dimensionless observables,
using an incident energy `E_in` obtained from the injector-only control (and
checked independently by `incoming_profile_energy`; see
`docs/incident_energy_normalization.md`):

```math
Z_{\rm field}=\frac{E_{\mathscr I^+}^{\rm abs}
 -E_{\mathscr I^+}^{\rm ctrl}}{E_{\rm in}},
\qquad
Z_{\rm object}=\frac{W_E^{\rm abs}}{E_{\rm in}},
\qquad
Z_{\rm source}=\frac{I_E^{\rm abs}-I_E^{\rm ctrl}}{E_{\rm in}}.
```

`Z_field` is the fixed-incident asymptotic amplification, whereas
`Z_object` is the signed energy transferred from the rotating absorber to
the field. At finite time their relation also contains the matched slice
charge and numerical closure residual. After clearing they agree only when
the differential source-work term is negligible at the quoted accuracy.
All outgoing modes and frequency sidebands must be included in
`E_{\mathscr I^+}`.

The corresponding cleared-grid formulas follow only after the slice charge
has become negligible. Endpoint scri flux alone is not a sufficient clearing
test.

## Discrete diagnostic

`InteractionDiagnosticSpec` evaluates the five Cartesian integrands with the
tensor-product diagonal SBP norm,

```math
h^3H_i^{(x)}H_j^{(y)}H_k^{(z)}.
```

The reduction is performed after a completed RK step and reuses an inactive
RK register as scratch.  No additional full-grid evolution array is
allocated.  `WaveResult.interaction` contains instantaneous powers and their
fourth-order time integrals; use the same cadence, rotation rate, and
normalization as `ScriDiagnosticSpec` when closing a balance.

In the layer write the physical field as `psi=omega_c*u`, define
`D_n=n^i D_i`, `D_perp=D-n*D_n`, and set `H=b/a`. The regular,
manifestly nonnegative physical energy density per compact volume is

```math
e_\Sigma=\frac12\left(\frac{Z^2}{\ell}+\frac{W^2}{a}
 +\ell|D_\perp|^2\right),
\quad Z=H\omega_c'u-\omega_c P,
\quad W=a(D_n+HP)+\frac{\omega_c\omega_c'}{\ell}u.
```

The angular density is `P*(-Y*D_X+X*D_Y)`. These expressions reduce to the
canonical Cauchy charges at the interface and remain finite at scri.
`SliceChargeDiagnosticSpec` integrates them over the cube and every active
shell with the tensor-product SBP volume norms and returns the time series in
`WaveResult.slice_charges`. On GPU this copies the active volume state to the
host, so production runs should sample slice charges sparsely.

The Cartesian quadrature assumes the full cube.  Interaction
diagnostics and this volume-absorber model therefore require `excise=false`.
Supporting excision would require cut-cell volume weights and the associated
moving inner-boundary flux; silently omitting either would give a false
balance.

The moving compact coefficient must itself be resolution-tested. In
particular, monitor the SBP integral of `alpha` over a complete orbit: an
underresolved taper can lock to particular Cartesian grid phases and behave
non-monotonically as `n` changes even though the continuum coefficient is
rigidly rotating. Its phase modulation and mean bias must lie below the
uncertainty assigned to absorber work before quoting scattering physics.

## Example

```julia
pulse = IncomingMultipolePulseIC(
    amplitude=1.0, center=80.0, width=30.0,
    frequency=0.15, ell=1, m=1)
injector = IncomingMultipoleInjector(
    pulse; inner_radius=28.0, outer_radius=46.0)
absorber = OrbitingBinaryAbsorber(
    alpha0=0.05, orbit_radius=12.0,
    core_radius=2.0, outer_radius=8.0, omega=0.04)
model = CompositeWaveModel(injector,absorber)

layer = HyperboloidalLayerSpec(
    onset=90.0, scri=120.0, placement=EmbeddedLayer())
problem = WaveProblem(
    ZeroInitialData(); model=model, l=100.0, tmax=260.0)
result = solve(problem, Asymmetric(DP52()), RK53();
    n=25, nr=17, CFL=0.8, layer=layer, excise=false,
    compute_error=false,
    scri_diagnostics=ScriDiagnosticSpec(
        lmax=6, every=1, rotation_rate=absorber.omega),
    interaction_diagnostics=InteractionDiagnosticSpec(
        every=1, rotation_rate=absorber.omega),
    slice_charge_diagnostics=SliceChargeDiagnosticSpec(
        every=1, rotation_rate=absorber.omega))
```

Run the paired balance checks with

```text
julia --threads=auto --project=. scripts/validate_binary_scattering.jl \
  --scenario=compact --n=25 --nr=17 \
  --output=run_output/binary_scattering_balance.tsv
```

Use `--scenario=injector` for the matched injector-only and
injector-plus-absorber pair.

The compact `frequency=0.15` packet is deliberately above the
`m*Omega` threshold and is an ordinary-absorption control.  A credible
superradiance measurement needs a much longer, spectrally preflighted
sub-threshold packet, matched vacuum/absorber runs, nonsuperradiant sign
controls, and grid refinement.  A nominally low carrier in a short
compact bump is not sufficient: for an `ell=1` signal the radiated-energy
spectrum weights the profile approximately by `omega^4`.

A suitable tone burst uses `frequency=0.0275`, plateau width `1200`,
and two C7 ramps of width `800`.  At `Omega=0.04`, analytic profile preflight
puts about 99.74% of its positive-frequency dipole energy below
`omega=m*Omega`.  This spectral check is a prerequisite, not a substitute
for the matched control run and refinement study.

## Timestep

For the embedded `R=90`, `S=120` grid, the timestep routine already divides
the requested CFL by a pointwise sum-of-coordinate-characteristic-speeds
bound.  Full matched runs to `tau=260` at CFL `0.3`, `0.6`, `0.8`, and `1.0`
were stable.  Between `0.3` and `0.6`, the control scri energy changed by about
`0.027%`, `Z_field` by `0.0037%`, and `Z_object` by `0.017%` on the deliberately
coarse `n=25` check.  CFL `0.8` changed those quantities relative to `0.3` by
only `0.070%`, `0.0095%`, and `0.045%`, respectively.
