# Maxwell four-potential in the hyperboloidal layer

The potential solver uses the same stationary compactification as the scalar
solver: `t-r = tau-rho`. Both `AlignedLayer()` and `EmbeddedLayer()` are
supported. The Cartesian block stays in physical Minkowski coordinates.

The twenty stored fields are `(A_mu,D_i_mu,P_mu)`. In the layer, `A_mu` is a
coordinate covector in compact Cartesian coordinates and `P_mu=sqrt(gamma)*Psi_mu`.
The conformal Lorenz condition is `C=div_g(A)-H=0`. These conventions agree
with the Cauchy variables at the interface. Inertial potential components
cannot be copied unchanged into the layer.

The full gradient and divergence fluxes, paired SBP derivatives, and patch SATs
are shared with the scalar solver. The Maxwell connection sources replace the
scalar conformal-curvature source. `FourScalarIC` deliberately retains the
scalar equations. Gauge damping uses `gamma0*T_mu*C`, where `T=partial_tau`;
the derivative-constraint damping tapers to zero at scri. Neither the evolution
sources nor field reconstruction divides by the conformal factor.

No radial SAT or incoming boundary data are applied at scri. The radial wave
speeds are `1` and `-Omega^2/(2ell-Omega^2)`, with the second reaching zero.
The existing flux energy becomes degenerate there. Regular coefficients and
outflow do not constitute a uniform stability proof for arbitrary constraint
errors; the derivation in
[`maxwell_potential_hyperboloidal/`](maxwell_potential_hyperboloidal/maxwell_potential_hyperboloidal.tex)
discusses this limitation.

## An exact pulse

```julia
using Wavezone

ic = PotentialMagneticDipolePulseIC(r0=28.0, width=18.0, shape=4.0)
layer = HyperboloidalLayerSpec(onset=90.0, scri=120.0,
                              placement=EmbeddedLayer())
result = solve(WaveProblem(ic; l=100.0, tmax=115.0),
               Asymmetric(DP52()), RK53();
               layer=layer, n=49, CFL=0.2, excise=false, save=false,
               compute_error=false,
               maxwell_diagnostics=MaxwellDiagnosticSpec(every=8))
```

The compact pulse initially occupies `10 < r < 46`, entirely inside the
Cartesian cube. It is outgoing vacuum initial data, with no volume source.
Its potential is `A_tau=0`, `A_i=(mhat cross n)_i*(f'/rho+Omega*f/rho^2)`.
The analytic reference evaluates all fields directly at scri, including the
finite radial-derivative terms. The radiation reaches scri for
`74 < tau < 110`. `compute_error=false` avoids normalizing solution error by
an exact solution that becomes identically zero after the pulse has left.

`MaxwellDiagnosticSpec` records physical Killing energy, outgoing radiation,
the conformal gauge-constraint norm, and Gauss charge on shell surfaces.
The code uses Heaviside--Lorentz units: exact scri power is
`Wavezone.dipole_scri_flux(ic,tau,120.0) = (8pi/3)*f''(tau-120)^2`.
The Gaussian-unit power is smaller by `4pi`.
The scalar `ScriDiagnosticSpec` is not applicable to this state.

## The inertial-component alternative

The layer above is the default, `CovectorPotential()`. A second formulation,
`InertialPotential()`, is selectable per initial condition so the two can be
compared on the same problems:

```julia
ic = PotentialMagneticDipolePulseIC(r0=28.0, width=18.0, shape=4.0,
                                    layer=InertialPotential())
```

There the twenty layer fields are the inertial Cartesian components, each
rescaled like the scalar, `A_mu = Omega*u_mu`, in physical Lorenz gauge: four
conformally coupled scalars with the scalar layer's `-c_Omega u` source and
gauge damping `-ell*gamma0*c_hat`, `c_hat = C/Omega`. A prescribed gauge
source must vanish in that layer. The fluxes, SATs and reduction damping are
the same; only the layer momentum source and the meaning of the stored
fields differ, so diagnostics belong to one formulation:

- `CovectorPotential()`: `MaxwellDiagnosticSpec`.
- `InertialPotential()`: `MaxwellScriDiagnosticSpec` (EM power, eta-weighted
  flux and gauge monitor from the scri news) and `LayerEnergyDiagnosticSpec`
  (Killing-energy budget, growth norm, zero-speed scri mode, constraint
  monitors; embedded placement).

The magnetic dipole and `MagneticPulseIC` have layer data for both. The
electric `PotentialDipolePulseIC` has layer data only for `InertialPotential()`;
the covector layer would need a conformal gauge source. `solve` refuses every
mismatched pairing.

## Checks and scope

The tests compare connection sources with derivatives of an independent
metric, use generic constraint-violating states, check field reconstruction,
and evolve both layer placements. CPU/GPU parity includes both placements.
A longer check follows the complete pulse through scri and writes small text
tables, without field snapshots:

```sh
julia --threads=auto --project=. scripts/validate_potential_layer.jl 33 41 49
```

It measures flux error through the entire pulse, integrated radiation error,
energy balance, residual field energy, gauge error, and Gauss charge.
Reference results at `tau=115` (DP5-2/RK53, CFL 0.2):

| n | Relative scri-flux L2 error | Relative radiated-energy error |
|---|---:|---:|
| 33 | 0.411508 | 0.166147 |
| 41 | 0.322341 | 0.0997938 |
| 49 | 0.235860 | 0.0628109 |
| 81 | 0.0828767 | 0.0126824 |

These errors decrease but remain large. Between 41 and 49, the measured
orders are 1.71 for flux and 2.54 for integrated radiation. This is a
refinement check, not evidence of asymptotic third-order convergence.

Maxwell quadrature runs on the CPU after device-to-host copies, so on a GPU
the cost of diagnostics is separate from the cost of the evolution. Choose the
`every` cadence of `MaxwellDiagnosticSpec` accordingly.
