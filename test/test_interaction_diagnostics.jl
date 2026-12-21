@testset "incoming-wave work density and budget" begin
    params = Wavezone.Params(
        n=17,nr=17,l=100.0,Rout=120.0,m=0.0,tmax=0.1,
        excise=false,hyperboloidal_layer=true,embedded_layer=true)
    pulse = Wavezone.IncomingMultipolePulseIC(
        amplitude=1.0,center=68.0,width=20.0,frequency=0.35,
        ell=1,m=1)
    injector = Wavezone.IncomingMultipoleInjector(
        pulse;inner_radius=28.0,outer_radius=46.0)
    state = Wavezone.StateVector(0.1,0.2,-0.3,0.4,-0.5)
    x = Wavezone.ThreeVector(37.0,0.0,0.0)
    @test Wavezone.interaction_rate_density(
        injector,state,x,0.0,params) == Wavezone.Zero
    active_t = 20.0
    source = Wavezone.cartesian_source(injector,state,x,active_t,params).Ψ
    @test source != 0
    active = Wavezone.interaction_rate_density(injector,state,x,active_t,params)
    dphi = -x[2]*state.ψx+x[1]*state.ψy
    @test active == Wavezone.StateVector(state.Ψ*source,source*dphi,0,0,0)

    # The work of a sum of sources is the sum of their works.
    pair = Wavezone.CompositeWaveModel(injector,injector)
    @test Wavezone.interaction_rate_density(pair,state,x,active_t,params) ≈ 2*active
    @test Wavezone.supports_interaction_diagnostics(pair)
    Wavezone.model_safety_checks(
        pair,Wavezone.ZeroInitialData(),params,Wavezone.Asymmetric(Wavezone.DP52()))

    # Synthetic history fixes the derived signs and cumulative conventions.
    omega = 0.05
    spec = Wavezone.InteractionDiagnosticSpec(every=1,rotation_rate=omega)
    history = Wavezone.InteractionHistory(3)
    for (time,scale) in zip((0.0,1.0,2.0),(1.0,2.0,3.0))
        Wavezone.record_interaction_sample!(
            history,time,Wavezone.InteractionSample(3scale,-4scale))
    end
    diagnostic = Wavezone.finalize_interaction_history(history,spec)
    @test diagnostic.injected_energy_power == [3.0,6.0,9.0]
    @test diagnostic.injected_angular_momentum_power == [-4.0,-8.0,-12.0]
    @test diagnostic.injected_helical_power ≈
          diagnostic.injected_energy_power .-
          omega.*diagnostic.injected_angular_momentum_power
    @test diagnostic.injected_energy[end] ≈ 12.0
    @test diagnostic.injected_helical_energy ≈
          diagnostic.injected_energy .- omega.*diagnostic.injected_angular_momentum

    @test_throws Exception Wavezone.InteractionDiagnosticSpec(every=0)
end

@testset "interaction diagnostics through solve" begin
    # The source switches on at tau=0.2, so this short run exercises nonzero
    # injector work without pretending to be a scattering measurement.
    pulse = Wavezone.IncomingMultipolePulseIC(
        amplitude=1e-3,center=6.8,width=2.0,frequency=3.5,
        ell=1,m=1)
    injector = Wavezone.IncomingMultipoleInjector(
        pulse;inner_radius=2.8,outer_radius=4.6)
    layer = Wavezone.HyperboloidalLayerSpec(
        onset=9.0,scri=12.0,placement=Wavezone.EmbeddedLayer())
    problem = Wavezone.WaveProblem(
        Wavezone.ZeroInitialData();model=injector,l=10.0,tmax=0.5)
    result = Wavezone.solve(
        problem,Wavezone.Asymmetric(Wavezone.DP52()),Wavezone.RK53();
        n=17,nr=17,CFL=0.05,layer=layer,excise=false,save=false,
        compute_error=false,
        interaction_diagnostics=Wavezone.InteractionDiagnosticSpec(every=1,rotation_rate=0.5))

    diagnostic = result.interaction
    @test diagnostic isa Wavezone.InteractionDiagnostics
    @test diagnostic.times[1] == 0.0
    @test isapprox(diagnostic.times[end],problem.tmax;
                   rtol=0,atol=16*eps(Float64)*problem.tmax)
    @test all(isfinite,diagnostic.injected_energy_power)
    @test maximum(abs,diagnostic.injected_energy_power) > 0
    @test isnothing(result.radiation)
end
