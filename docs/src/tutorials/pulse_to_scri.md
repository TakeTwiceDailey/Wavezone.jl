# A pulse to null infinity

This tutorial sends a pulse of radiation through a hyperboloidal layer and measures the energy that
reaches future null infinity. The exact answer is known, so the measurement can be checked.

## The problem

[`OutgoingDipolePulseIC`](@ref) is a smooth, outgoing dipole pulse that starts around the centre. The
layer begins at ``\rho_0 = 90`` and reaches null infinity at ``\rho^+ = 120``:

```julia
using Wavezone

ic = OutgoingDipolePulseIC(r0=44.0, width=42.0, shape=4.0)
layer = HyperboloidalLayerSpec(onset=90.0, scri=120.0, placement=EmbeddedLayer())
prob = WaveProblem(ic; l=100.0, tmax=130.0)
```

The pulse initially lies between the radii `r0 - width = 2` and `r0 + width = 86`. A signal at
radius ``r`` arrives at null infinity at ``\tau = 120 - r``, so the pulse arrives between
``\tau = 34`` and ``\tau = 118``.

## Measuring the radiation

[`ScriDiagnosticSpec`](@ref) asks for the radiation at null infinity:

```julia
result = solve(prob, Asymmetric(DP52()), RK53(); n=61, nr=41, CFL=0.8, layer=layer,
               excise=false, save=false,
               scri_diagnostics=ScriDiagnosticSpec(lmax=2, every=2))
rad = result.radiation
rad.radiated_energy[end]
```

No outer boundary condition is given, because nothing can enter the grid at null infinity. For this
pulse, with profile ``f``, the exact energy flux is

```math
\dot E(\tau) = \frac{4\pi}{3}\,f''(\tau - S)^2 .
```

![Energy flux at null infinity over time at three resolutions, with the exact flux.](../assets/tutorial_pulse_to_scri.png)

| `n` | `nr` | Error of the flux (relative ``L_2``) | Error of the radiated energy |
|--:|--:|--:|--:|
| 41 | 28 | 3.8 % | −0.36 % |
| 61 | 41 | 0.94 % | −0.065 % |
| 81 | 54 | 0.28 % | −0.017 % |

The measured flux converges to the exact one, at an order between 3 and 4.5 from one resolution to
the next. The errors are largest at the two narrow outer peaks, which are the hardest to resolve.
The error of the total energy is much smaller, because errors of opposite sign cancel in the
integral. It is therefore not a good measure of the accuracy of a waveform.

The figure and the table are made by `docs/scripts/pulse_to_scri.jl`, in about 40 minutes on a
laptop.

## The modes

The pulse is a pure dipole, so only modes with ``\ell = 1`` should be present:

```julia
using LinearAlgebra
norm(rad.news_modes[:, scri_mode_index(1, 1)])   # part of the signal
norm(rad.news_modes[:, scri_mode_index(2, 1)])   # numerical error
```

[Diagnostics](../using/diagnostics.md) lists everything else `rad` contains.

## Things to try

- Use `placement=AlignedLayer()` with `onset=125.0`, `scri=150.0` and an `nr2`, and compare.
- Move `scri` to 105. The layer is then half as wide, and needs more points for the same accuracy.
- Replace the pulse by your own [source](../using/sources.md).
