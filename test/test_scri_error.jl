# ScriErrorDiagnosticSpec (src/diagnostics/scri_error.jl): the scri plane
# against the IC's exact layer state, and the radiated power of both planes
# through the same flux formula.
#
# The power of the evolved plane must reproduce the existing scri diagnostics
# exactly (same formula, same quadrature), the exact plane's power must match
# an independent analytic flux, the seeded plane must have zero error, and the
# error must become nonzero once the scheme has acted (the control that the
# diagnostic can report one).

using Test, Wavezone

const WE = Wavezone

@testset "ScriErrorDiagnosticSpec" begin
    layer = WE.HyperboloidalLayerSpec(onset=90.0,scri=120.0,placement=WE.EmbeddedLayer())
    run(ic; kw...) = WE.solve(WE.WaveProblem(ic;l=100.0,tmax=0.4),WE.Asymmetric(WE.DP52()),
                              WE.RK53();n=17,nr=17,CFL=0.05,layer=layer,excise=false,
                              save=false,scri_error_diagnostics=WE.ScriErrorDiagnosticSpec(every=1),
                              discrete_seed=false,kw...)   # the t = 0 checks need the pointwise exact seed

    @testset "4-potential, InertialPotential layer" begin
        ic = WE.PotentialMagneticDipolePulseIC(r0=100.0,width=70.0,shape=4.0,
                                               direction=(1.0,-2.0,0.5),layer=WE.InertialPotential())
        r = run(ic; maxwell_scri_diagnostics=WE.MaxwellScriDiagnosticSpec(every=1))
        e = r.scri_error
        @test e.times == r.maxwell_scri.times
        @test e.l2_error[1] < 1e-14 && e.linf_error[1] < 1e-14
        @test e.l2_error[end] > 1e-10                       # CONTROL: the scheme's error is seen
        @test e.energy_flux == r.maxwell_scri.energy_flux   # same formula, same quadrature
        Pa = [WE.dipole_scri_flux(ic,τ,120.0) for τ in e.times]
        println("scri error, magnetic dipole n=17: L2 ",e.l2_error[end],
                ", exact power on the grid / analytic - 1 = ",maximum(abs,e.energy_flux_exact./Pa .- 1))
        @test maximum(abs,e.energy_flux_exact./Pa .- 1) < 1e-2
    end

    @testset "scalar" begin
        ic = WE.OutgoingDipolePulseIC()
        r = run(ic; scri_diagnostics=WE.ScriDiagnosticSpec(lmax=1,every=1))
        e = r.scri_error
        @test e.l2_error[1] < 1e-14
        @test e.l2_error[end] > 1e-10
        @test e.energy_flux ≈ r.radiation.energy_flux rtol=1e-13
        @test e.energy_flux_exact[1] ≈ e.energy_flux[1] rtol=1e-13   # seeded exactly
    end

    @testset "refusals" begin
        msg = try
            WE.solve(WE.WaveProblem(WE.MagneticPulseIC(σ=12.0,layer=WE.InertialPotential());l=100.0,tmax=0.2),
                     WE.Asymmetric(WE.DP52()),WE.RK53();n=17,nr=17,CFL=0.05,layer=layer,excise=false,
                     save=false,compute_error=false,scri_error_diagnostics=WE.ScriErrorDiagnosticSpec())
            ""
        catch err
            sprint(showerror,err)
        end
        @test occursin("no exact layer state",msg) || occursin("no analytic reference",msg)
    end
end
