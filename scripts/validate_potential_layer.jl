# Complete outgoing Maxwell pulse, initially confined to the Cartesian cube.
# Run on a compute machine, e.g.
# julia --threads=8 --project=. scripts/validate_potential_layer.jl 33 41 49
# Backend is selected by the project's existing Preferences setting.
using Wavezone, Printf

const W = Wavezone
resolutions = isempty(ARGS) ? [33,41,49] : parse.(Int,ARGS)
outdir = get(ENV,"POTENTIAL_LAYER_OUTPUT",joinpath(@__DIR__,"..","run_output","potential_layer"))
mkpath(outdir)
ic = W.PotentialMagneticDipolePulseIC(
    r0=28.0,width=18.0,shape=4.0,direction=(1.0,-2.0,0.5))
layer = W.HyperboloidalLayerSpec(onset=90.0,scri=120.0,placement=W.EmbeddedLayer())
# The entire initial support, 10 < r < 46, is inside the cube of half-side50.
# At scri the signal is supported on 74 < tau < 110. Continue beyond it.
prob = W.WaveProblem(ic;l=100.0,tmax=115.0)
trap(t,y) = sum((t[i+1]-t[i])*(y[i+1]+y[i])/2 for i in 1:length(t)-1)

open(joinpath(outdir,"summary.tsv"),"w") do summary
    println(summary,"n\tbackend\tseconds\tflux_relative_l2\tradiated_relative_error\tmax_relative_budget_defect\tfinal_energy_fraction\tmax_gauge_l2")
    for n in resolutions
        elapsed = @elapsed result = W.solve(prob,W.Asymmetric(W.DP52()),W.RK53();
            layer=layer,n=n,CFL=0.2,excise=false,save=false,compute_error=false,
            maxwell_diagnostics=W.MaxwellDiagnosticSpec(every=8))
        M = result.maxwell
        exact = [W.dipole_scri_flux(ic,t,layer.scri) for t in M.times]
        fluxerr = sqrt(trap(M.times,(M.outer_flux.-exact).^2)/trap(M.times,exact.^2))
        # Independent fine quadrature avoids confusing diagnostic sampling
        # error with the spatial discretization in the integrated radiation.
        tq = collect(range(0.0,115.0;length=20001))
        Eexact = trap(tq,[W.dipole_scri_flux(ic,t,layer.scri) for t in tq])
        raderr = abs(M.radiated_energy[end]-Eexact)/Eexact
        budget = maximum(abs.(M.energy.+M.radiated_energy.-M.energy[1]))/M.energy[1]
        remaining = M.energy[end]/M.energy[1]
        backend = W.USE_GPU ? "GPU" : "CPU"
        @printf(summary,"%d\t%s\t%.6g\t%.8e\t%.8e\t%.8e\t%.8e\t%.8e\n",
                n,backend,elapsed,fluxerr,raderr,budget,remaining,maximum(M.gauge_constraint_l2))
        flush(summary)
        open(joinpath(outdir,"n$(n).tsv"),"w") do io
            println(io,"tau\tenergy\tradiated_energy\tscri_flux\texact_scri_flux\tgauge_l2\tmax_abs_charge")
            for i in eachindex(M.times)
                @printf(io,"%.12g\t%.10e\t%.10e\t%.10e\t%.10e\t%.10e\t%.10e\n",
                    M.times[i],M.energy[i],M.radiated_energy[i],M.outer_flux[i],exact[i],
                    M.gauge_constraint_l2[i],maximum(abs,M.charge[i,:]))
            end
        end
        @printf("n=%d: flux L2=%.4e, radiated error=%.4e, budget=%.4e, %.1fs\n",
                n,fluxerr,raderr,budget,elapsed)
        GC.gc(true)
    end
end
