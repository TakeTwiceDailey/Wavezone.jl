# Short integration checks. The longer, pulse-through-scri convergence run
# lives in scripts/validate_potential_layer.jl and runs on a compute machine.
@testset "four-potential hyperboloidal integration" begin
    W = Wavezone
    ic = W.PotentialMagneticDipolePulseIC(
        r0=100.0,width=70.0,shape=4.0,direction=(1.0,-2.0,0.5))
    @test W.layer_system(ic) isa W.PotentialLayerSystem
    scalar = W.OutgoingDipolePulseIC(r0=100.0,width=70.0)
    @test W.layer_system(scalar) isa W.ScalarLayerSystem
    @test W.layer_system(W.FourScalarIC(scalar,scalar,scalar,scalar)) isa W.ScalarLayerSystem

    for (placement,R,S) in ((W.AlignedLayer(),125.0,150.0),
                            (W.EmbeddedLayer(),90.0,120.0))
        layer = W.HyperboloidalLayerSpec(onset=R,scri=S,placement=placement)
        result = W.solve(W.WaveProblem(ic;l=100.0,tmax=0.2),
                         W.Asymmetric(W.DP52()),W.RK53();
                         layer=layer,n=17,CFL=0.15,save=false,excise=false,
                         maxwell_diagnostics=W.MaxwellDiagnosticSpec(every=1),
                         discrete_seed=false)   # the t = 0 flux check needs the pointwise exact seed
        M = result.maxwell
        @test isfinite(result.final_L2_error)
        @test result.final_L2_error < 0.15
        @test length(M.times) >= 2
        @test all(isfinite,M.energy)
        @test all(isfinite,M.gauge_constraint_l2)
        @test all(isfinite,M.charge)
        @test all(>=(0),M.outer_flux)
        @test M.surface_radius[end] ≈ S
        @test size(M.charge,2) == (placement isa W.AlignedLayer ? 34 : 17)
        exact = W.dipole_scri_flux(ic,0.0,S)
        @test exact > 0
        # Initial data test the geometric radiation integral independently
        # of time evolution. The angular integrand is a quadratic dipole.
        @test M.outer_flux[1] ≈ exact rtol=2e-3
    end
end
