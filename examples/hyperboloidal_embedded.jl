#!/usr/bin/env julia

# Small analytic smoke run with the layer onset represented by a smooth
# coefficient level set inside shell 1. See docs/src/methods/hyperboloidal.md.

using Wavezone

ic = OutgoingDipolePulseIC(Amp=1.0, r0=100.0, width=80.0)
problem = WaveProblem(ic; l=100.0, tmax=0.5)
layer = HyperboloidalLayerSpec(
    onset=90.0,
    scri=120.0,
    placement=EmbeddedLayer(),
)

result = solve(
    problem,
    Asymmetric(DP52()),
    RK53();
    layer=layer,
    n=25,
    nr=17,
    CFL=0.1,
    m=0.0,
    excise=false,
    save=false,
)

@assert all(isfinite, (result.final_L2_error, result.final_Linf_error,
                       result.t_final))
println("embedded layer: tau=$(result.t_final), " *
        "L2=$(result.final_L2_error), Linf=$(result.final_Linf_error)")
