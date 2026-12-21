#!/usr/bin/env julia

# Cheap local checks.  These runs exercise both incident-wave paths
# through the complete Cartesian/cubed-sphere/hyperboloidal integrator.  The
# coarse grid is a smoke/stability test only; the pointwise mathematical
# identities live in test/test_incoming_radiation.jl.

using Wavezone

const OP = Asymmetric(DP52())
const ALG = RK53()
const LAYER = HyperboloidalLayerSpec(
    onset=90.0,scri=120.0,placement=EmbeddedLayer())

function run_compact_shell(; n=17)
    ic = IncomingMultipolePulseIC(
        amplitude=1.0,center=38.0,width=8.0,
        frequency=0.45,phase=0.2,ell=1,m=1)
    # Go beyond the nominal focus time tau≈center so the regular Cauchy
    # continuation, rather than only the incoming branch, is exercised.
    problem = WaveProblem(ic;l=100.0,tmax=45.0)
    result = solve(problem,OP,ALG;
        n=n,nr=n,CFL=0.15,layer=LAYER,excise=false,
        compute_error=false,save=false,visualize=false)
    @assert isapprox(result.t_final,problem.tmax;rtol=0,atol=1e-11)
    println("PASS compact incoming shell: n=$n, tau=$(result.t_final)")
    return result
end

function run_annular_injector(; n=25)
    # The wider 28<r<46 annulus is better resolved on this deliberately
    # coarse grid than the narrower production candidate.  Its support is
    # nevertheless wholly inside the Cartesian inradius l/2=50.
    pulse = IncomingMultipolePulseIC(
        amplitude=1.0,center=68.0,width=20.0,
        frequency=0.35,phase=0.0,ell=1,m=1)
    injector = IncomingMultipoleInjector(
        pulse;inner_radius=28.0,outer_radius=46.0)
    @assert injection_time_window(injector) == (2.0,60.0)

    problem = WaveProblem(
        ZeroInitialData();model=injector,l=100.0,tmax=12.0)
    result = solve(problem,OP,ALG;
        n=n,nr=n,CFL=0.15,layer=LAYER,excise=false,
        compute_error=false,save=false,visualize=false)
    @assert isapprox(result.t_final,problem.tmax;rtol=0,atol=1e-11)
    println("PASS matched annular injector: n=$n, tau=$(result.t_final)")
    return result
end

run_compact_shell()
run_annular_injector()
println("Low-resolution incoming-radiation checks passed.")
