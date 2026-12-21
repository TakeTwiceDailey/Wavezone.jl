@testset "orbiting binary absorber and interaction budget" begin
    absorber = Wavezone.OrbitingBinaryAbsorber(
        alpha0=0.125,orbit_radius=10.0,core_radius=4.0,
        outer_radius=8.0,omega=0.05,phase=0.2)

    @test isbitstype(typeof(absorber))
    @test_throws Exception Wavezone.OrbitingBinaryAbsorber(
        alpha0=0.1,orbit_radius=8.0,core_radius=2.0,
        outer_radius=8.0,omega=0.01)
    @test_throws Exception Wavezone.OrbitingBinaryAbsorber(
        alpha0=0.1,orbit_radius=10.0,core_radius=2.0,
        outer_radius=8.0,omega=0.06)

    t = 1.7
    center1,center2 = Wavezone.absorber_centers(absorber,t)
    x1 = Wavezone.ThreeVector(center1...)
    x2 = Wavezone.ThreeVector(center2...)
    @test Wavezone.absorber_coefficient(absorber,x1,t) == absorber.alpha0
    @test Wavezone.absorber_coefficient(absorber,x2,t) == absorber.alpha0
    @test Wavezone.absorber_coefficient(
        absorber,Wavezone.ThreeVector(0.0,0.0,30.0),t) == 0

    # The complete coefficient corotates and is invariant under a half turn.
    half_period = pi/abs(absorber.omega)
    c1_half,c2_half = Wavezone.absorber_centers(absorber,t+half_period)
    @test all(isapprox.(c1_half,center2;rtol=2e-14,atol=2e-14))
    @test all(isapprox.(c2_half,center1;rtol=2e-14,atol=2e-14))

    params = Wavezone.Params(
        n=17,nr=17,l=100.0,Rout=120.0,m=0.0,tmax=0.1,
        excise=false,hyperboloidal_layer=true,embedded_layer=true)
    state = Wavezone.StateVector(0.3,-0.2,0.4,0.1,-0.7)
    source = Wavezone.cartesian_source(absorber,state,x1,t,params)
    rates = Wavezone.interaction_rate_density(absorber,state,x1,t,params)
    dphi = -x1[2]*state.ψx+x1[1]*state.ψy
    Kpsi = -state.Ψ+absorber.omega*dphi
    @test source == Wavezone.StateVector(0,0,0,0,absorber.alpha0*Kpsi)
    @test rates.ψ == state.Ψ*source.Ψ
    @test rates.ψx == source.Ψ*dphi
    @test rates.ψy == absorber.alpha0*Kpsi^2
    @test isapprox(rates.ψ-absorber.omega*rates.ψx,-rates.ψy;
                   rtol=5e-15,atol=5e-15)
    @test rates.ψy >= 0

    zero_absorber = Wavezone.OrbitingBinaryAbsorber(
        alpha0=0.0,orbit_radius=10.0,core_radius=4.0,
        outer_radius=8.0,omega=0.05)
    @test Wavezone.cartesian_source(
        zero_absorber,state,x1,t,params) == Wavezone.Zero
    @test Wavezone.interaction_rate_density(
        zero_absorber,state,x1,t,params) == Wavezone.Zero

    static_absorber = Wavezone.OrbitingBinaryAbsorber(
        alpha0=0.2,orbit_radius=10.0,core_radius=4.0,
        outer_radius=8.0,omega=0.0)
    static_center = Wavezone.ThreeVector(
        Wavezone.absorber_centers(static_absorber,0.0)[1]...)
    static_rates = Wavezone.interaction_rate_density(
        static_absorber,state,static_center,0.0,params)
    @test static_rates.ψ ≈ -static_absorber.alpha0*state.Ψ^2
    @test static_rates.ψ ≈ -static_rates.ψy

    # A local harmonic state has positive energy work below omega=m*Omega
    # and ordinary absorption above it. This is a sign check, not a wave.
    function harmonic_energy_power(frequency)
        x = Wavezone.ThreeVector(10.0,0.0,0.0)
        m_mode = 1.0
        U = Wavezone.StateVector(
            0.0,0.0,-m_mode/x[1],0.0,-frequency)
        return Wavezone.interaction_rate_density(
            absorber,U,x,0.0,params).ψ
    end
    @test harmonic_energy_power(0.03) > 0
    @test harmonic_energy_power(0.07) < 0

    pulse = Wavezone.IncomingMultipolePulseIC(
        amplitude=1.0,center=68.0,width=20.0,frequency=0.35,
        ell=1,m=1)
    injector = Wavezone.IncomingMultipoleInjector(
        pulse;inner_radius=28.0,outer_radius=46.0)
    injector_state = Wavezone.StateVector(0.1,0.2,-0.3,0.4,-0.5)
    injector_x = Wavezone.ThreeVector(37.0,0.0,0.0)
    inactive = Wavezone.interaction_rate_density(
        injector,injector_state,injector_x,0.0,params)
    @test inactive == Wavezone.Zero
    active_t = 20.0
    active_source = Wavezone.cartesian_source(
        injector,injector_state,injector_x,active_t,params).Ψ
    active = Wavezone.interaction_rate_density(
        injector,injector_state,injector_x,active_t,params)
    active_dphi = -injector_x[2]*injector_state.ψx+
                   injector_x[1]*injector_state.ψy
    @test active.ψ == 0
    @test active.ψx == 0
    @test active.ψy == 0
    @test active.ψz == injector_state.Ψ*active_source
    @test active.Ψ == active_source*active_dphi

    composite = Wavezone.CompositeWaveModel(injector,absorber)
    combined = Wavezone.interaction_rate_density(
        composite,injector_state,injector_x,active_t,params)
    @test combined ≈ active + Wavezone.interaction_rate_density(
        absorber,injector_state,injector_x,active_t,params)
    @test Wavezone.supports_interaction_diagnostics(composite)
    Wavezone.model_safety_checks(
        composite,Wavezone.ZeroInitialData(),params,Wavezone.Asymmetric(Wavezone.DP52()))

    overlapping_injector = Wavezone.IncomingMultipoleInjector(
        pulse;inner_radius=17.0,outer_radius=46.0)
    @test_throws Exception Wavezone.model_safety_checks(
        Wavezone.CompositeWaveModel(overlapping_injector,absorber),
        Wavezone.ZeroInitialData(),params,Wavezone.Asymmetric(Wavezone.DP52()))
    nested_overlap = Wavezone.CompositeWaveModel(
        Wavezone.VacuumWave(),
        Wavezone.CompositeWaveModel(absorber,overlapping_injector))
    @test_throws Exception Wavezone.model_safety_checks(
        nested_overlap,Wavezone.ZeroInitialData(),params,
        Wavezone.Asymmetric(Wavezone.DP52()))

    # Synthetic history fixes all derived signs and cumulative conventions.
    spec = Wavezone.InteractionDiagnosticSpec(
        every=1,rotation_rate=absorber.omega)
    history = Wavezone.InteractionHistory(3)
    for (time,scale) in zip((0.0,1.0,2.0),(1.0,2.0,3.0))
        sample = Wavezone.InteractionSample(
            -scale,2scale,scale*(1+2absorber.omega),
            3scale,-4scale)
        Wavezone.record_interaction_sample!(history,time,sample)
    end
    diagnostic = Wavezone.finalize_interaction_history(history,spec)
    @test diagnostic.absorber_helical_power ≈
          -diagnostic.helical_dissipation_rate
    @test diagnostic.injected_helical_power ≈
          diagnostic.injected_energy_power .-
          absorber.omega.*diagnostic.injected_angular_momentum_power
    @test all(diff(diagnostic.dissipated_helical_energy) .>= 0)

    @test_throws Exception Wavezone.InteractionDiagnosticSpec(every=0)
end

@testset "interaction diagnostics through solve" begin
    # Scaled version of the production geometry. The source switches on at
    # tau=0.2, so this short run exercises nonzero injector work without
    # pretending to be a scattering/amplification measurement.
    pulse = Wavezone.IncomingMultipolePulseIC(
        amplitude=1e-3,center=6.8,width=2.0,frequency=3.5,
        ell=1,m=1)
    injector = Wavezone.IncomingMultipoleInjector(
        pulse;inner_radius=2.8,outer_radius=4.6)
    absorber = Wavezone.OrbitingBinaryAbsorber(
        alpha0=1.25,orbit_radius=1.0,core_radius=0.4,
        outer_radius=0.8,omega=0.5)
    model = Wavezone.CompositeWaveModel(injector,absorber)
    layer = Wavezone.HyperboloidalLayerSpec(
        onset=9.0,scri=12.0,placement=Wavezone.EmbeddedLayer())
    problem = Wavezone.WaveProblem(
        Wavezone.ZeroInitialData();model=model,l=10.0,tmax=0.5)
    spec = Wavezone.InteractionDiagnosticSpec(
        every=1,rotation_rate=absorber.omega)
    result = Wavezone.solve(
        problem,Wavezone.Asymmetric(Wavezone.DP52()),Wavezone.RK53();
        n=17,nr=17,CFL=0.05,layer=layer,excise=false,save=false,
        compute_error=false,interaction_diagnostics=spec)

    diagnostic = result.interaction
    @test diagnostic isa Wavezone.InteractionDiagnostics
    @test diagnostic.times[1] == 0.0
    @test isapprox(diagnostic.times[end],problem.tmax;
                   rtol=0,atol=16*eps(Float64)*problem.tmax)
    @test all(isfinite,diagnostic.absorber_energy_power)
    @test all(diagnostic.helical_dissipation_rate .>= -1e-14)
    identity_error = maximum(abs,
        diagnostic.absorber_helical_power .+
        diagnostic.helical_dissipation_rate)
    identity_scale = max(1.0,maximum(abs,diagnostic.helical_dissipation_rate))
    @test identity_error <= 2e-12*identity_scale
    @test all(diff(diagnostic.dissipated_helical_energy) .>= -1e-14)
    @test maximum(abs,diagnostic.injected_energy_power) > 0
    @test isnothing(result.radiation)
end
