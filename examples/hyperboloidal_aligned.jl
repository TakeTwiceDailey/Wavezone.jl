#!/usr/bin/env julia

# Small analytic smoke run with the layer onset aligned to the interface
# between the two cubed-sphere shells. See docs/src/methods/hyperboloidal.md.

using Wavezone

ic = OutgoingDipolePulseIC(Amp=1.0, r0=125.0, width=80.0)
problem = WaveProblem(ic; l=100.0, tmax=0.5)
layer = HyperboloidalLayerSpec(
    onset=125.0,
    scri=150.0,
    placement=AlignedLayer(),
)

result = solve(
    problem,
    Asymmetric(DP52()),
    RK53();
    layer=layer,
    n=25,
    nr=25,
    nr2=17,
    CFL=0.1,
    m=0.0,
    excise=false,
    save=false,
)

@assert all(isfinite, (result.final_L2_error, result.final_Linf_error,
                       result.t_final))
println("aligned layer: tau=$(result.t_final), " *
        "L2=$(result.final_L2_error), Linf=$(result.final_Linf_error)")
