# Focused mathematical tests for the two incident-wave paths.  These are
# intentionally pointwise and low cost; full evolution checks belong in the
# validation script rather than the default unit suite.

incoming_state_norm(U) = sqrt(sum(abs2,(U.ψ,U.ψx,U.ψy,U.ψz,U.Ψ)))

function angular_fluxes(ic,r,t; nmu=18,nphi=32)
    energy_flux = 0.0
    angular_momentum_flux = 0.0
    # Midpoint product quadrature is ample for the sign test and avoids
    # adding a test-only dependency.  Sectoral ell<=2 data are very smooth.
    for imu in 1:nmu
        mu = -1+(2imu-1)/nmu
        sintheta = sqrt(1-mu^2)
        for iphi in 1:nphi
            phi = 2pi*(iphi-0.5)/nphi
            x = r*sintheta*cos(phi)
            y = r*sintheta*sin(phi)
            z = r*mu
            U = Wavezone.seed_fU(
                ic,Wavezone.SVector{4,Float64}(t,x,y,z))
            psi_r = (x*U.ψx+y*U.ψy+z*U.ψz)/r
            dphi_psi = -y*U.ψx+x*U.ψy
            weight = (2/nmu)*(2pi/nphi)
            # Psi=-partial_t psi, so Psi*partial_r psi is the outward
            # canonical energy flux.  T^r_phi is the outward Jz flux.
            energy_flux += weight*U.Ψ*psi_r
            angular_momentum_flux += weight*psi_r*dphi_psi
        end
    end
    return energy_flux,angular_momentum_flux
end

function independent_cutoff_derivatives(r,rin,rout)
    r <= rin && return (1.0,0.0,0.0)
    r >= rout && return (0.0,0.0,0.0)
    delta = rout-rin
    q = (r-rin)/delta
    s = (6435q^8-40040q^9+108108q^10-163800q^11+
         150150q^12-83160q^13+25740q^14-3432q^15)
    sp = 51480q^7*(1-q)^7
    spp = 360360q^6*(1-q)^6*(1-2q)
    return 1-s,-sp/delta,-spp/delta^2
end

function independent_tone_profile(ic,v)
    half_plateau = ic.plateau_width/2
    v1 = ic.center-half_plateau-ic.ramp_width
    v2 = ic.center-half_plateau
    v3 = ic.center+half_plateau
    v4 = ic.center+half_plateau+ic.ramp_width
    envelope = if v <= v1 || v >= v4
        zero(v)
    elseif v < v2
        q = (v-v1)/ic.ramp_width
        6435q^8-40040q^9+108108q^10-163800q^11+
        150150q^12-83160q^13+25740q^14-3432q^15
    elseif v <= v3
        one(v)
    else
        q = (v4-v)/ic.ramp_width
        6435q^8-40040q^9+108108q^10-163800q^11+
        150150q^12-83160q^13+25740q^14-3432q^15
    end
    theta = ic.phase-ic.frequency*(v-ic.center)
    return ic.amplitude*envelope*complex(cos(theta),sin(theta))
end

function nested_derivative(f,x,order)
    order == 0 && return f(x)
    return Wavezone.ForwardDiff.derivative(
        y -> nested_derivative(f,y,order-1),x)
end

@testset "controlled incoming radiation" begin
    @testset "compact advanced-time multipoles" begin
        for (ell,m) in ((0,0),(1,1),(1,-1),(2,2),(2,-2))
            ic = Wavezone.IncomingMultipolePulseIC(
                amplitude=0.7,center=38.0,width=8.0,
                frequency=0.4,phase=0.23,ell=ell,m=m)

            @test !Wavezone.has_reference_solution(ic)
            @test Wavezone.supports_hyperboloidal_layer(ic)
            @test Wavezone.hyperboloidal_seed_fU(
                ic,Wavezone.SVector{4,Float64}(0,100,0,0),nothing) ==
                  Wavezone.Zero

            # Support at t=0 is exactly 30<r<46; in particular all cube
            # faces for l=100 see exact zero data.
            for r in (0.0,29.9,46.1,70.0)
                U = Wavezone.seed_fU(
                    ic,Wavezone.SVector{4,Float64}(0,r,0,0))
                @test U == Wavezone.Zero
            end
            @test incoming_state_norm(Wavezone.seed_fU(
                ic,Wavezone.SVector{4,Float64}(0,38,0,0))) > 0
            for x in (-50.0,50.0), y in (-37.0,0.0,21.0), z in (-11.0,0.0,43.0)
                @test Wavezone.seed_fU(
                    ic,Wavezone.SVector{4,Float64}(0,x,y,z)) == Wavezone.Zero
            end

            # The stored first-order fields must be derivatives of one
            # scalar, not independently approximated formulas.
            point = Wavezone.SVector{4,Float64}(0.7,31.0,9.0,-4.0)
            scalar(v) = Wavezone._incoming_pulse_scalar(
                ic,v[1],v[2],v[3],v[4])
            gradient = Wavezone.ForwardDiff.gradient(scalar,point)
            U = Wavezone.seed_fU(ic,point)
            @test Wavezone.SVector(-U.Ψ,U.ψx,U.ψy,U.ψz) ≈ gradient rtol=3e-12 atol=3e-13

            # Away from the bump edge and origin, the advanced branch is an
            # exact solution of Box psi=0.  This independently checks the
            # radial coefficients for ell=0,1,2.
            hessian = Wavezone.ForwardDiff.hessian(scalar,point)
            boxpsi = hessian[1,1]-hessian[2,2]-hessian[3,3]-hessian[4,4]
            scale = maximum(abs,hessian)
            @test abs(boxpsi) <= 2e-10*max(scale,1.0)
        end

        # A co-rotating incoming mode carries energy and Jz inward.  Reversing
        # m reverses only the angular-momentum sign.
        plus = Wavezone.IncomingMultipolePulseIC(
            center=38.0,width=8.0,frequency=0.5,ell=1,m=1)
        minus = Wavezone.IncomingMultipolePulseIC(
            center=38.0,width=8.0,frequency=0.5,ell=1,m=-1)
        Eplus,Jplus = angular_fluxes(plus,38.0,0.0)
        Eminus,Jminus = angular_fluxes(minus,38.0,0.0)
        @test Eplus < 0
        @test Eminus < 0
        @test Eminus ≈ Eplus rtol=2e-12 atol=2e-14
        @test Jplus < 0
        @test Jminus > 0
        @test Jminus ≈ -Jplus rtol=2e-12 atol=2e-14

        op = Wavezone.Asymmetric(Wavezone.DP52())
        safe = Wavezone.Params(n=17,nr=17,l=100.0,Rout=120.0,
                             tmax=0.1,excise=false)
        @test isnothing(Wavezone.initial_data_safety_checks(plus,safe,op))
        too_wide = Wavezone.IncomingMultipolePulseIC(
            center=45.0,width=8.0,frequency=0.5,ell=1,m=1)
        @test_throws Exception Wavezone.initial_data_safety_checks(
            too_wide,safe,op)
    end

    @testset "C7 flat-top tone burst" begin
        tone = Wavezone.IncomingMultipoleToneBurstIC(
            amplitude=0.7,center=80.0,plateau_width=20.0,
            ramp_width=10.0,frequency=0.25,phase=0.2,ell=1,m=1)
        @test Wavezone.incoming_profile_support(tone) == (60.0,100.0)
        @test Wavezone.supports_hyperboloidal_layer(tone)
        @test !Wavezone.has_reference_solution(tone)

        z4 = (0.0+0.0im,0.0+0.0im,0.0+0.0im,0.0+0.0im)
        for v in (40.0,60.0,100.0,120.0)
            @test Wavezone._incoming_envelope_derivatives(tone,v) == z4
        end
        @test Wavezone._incoming_c7_step_derivatives(0.0) ==
              (0.0,0.0,0.0,0.0)
        @test Wavezone._incoming_c7_step_derivatives(1.0) ==
              (1.0,0.0,0.0,0.0)

        # Check all four analytic profile derivatives independently on the
        # turn-on, plateau, and turn-off.  Real and imaginary parts are
        # differentiated separately so ForwardDiff can nest Dual numbers.
        for v in (63.7,75.0,96.3)
            analytic = Wavezone._incoming_envelope_derivatives(tone,v)
            freal(x) = real(independent_tone_profile(tone,x))
            fimag(x) = imag(independent_tone_profile(tone,x))
            for order in 0:3
                reference = complex(
                    nested_derivative(freal,v,order),
                    nested_derivative(fimag,v,order))
                @test analytic[order+1] ≈ reference rtol=2e-10 atol=2e-12
            end
        end

        # The exact plateau contains only carrier derivatives.
        at_center = Wavezone._incoming_envelope_derivatives(tone,tone.center)
        carrier = tone.amplitude*cis(tone.phase)
        lambda = -im*tone.frequency
        for order in 0:3
            @test at_center[order+1] ≈ lambda^order*carrier rtol=3e-15
        end

        # The new profile uses the unchanged exact advanced-time multipole.
        point = Wavezone.SVector{4,Float64}(41.0,31.0,9.0,-4.0)
        scalar(v) = Wavezone._incoming_pulse_scalar(
            tone,v[1],v[2],v[3],v[4])
        gradient = Wavezone.ForwardDiff.gradient(scalar,point)
        U = Wavezone.seed_fU(tone,point)
        @test Wavezone.SVector(-U.Ψ,U.ψx,U.ψy,U.ψz) ≈
              gradient rtol=4e-12 atol=4e-13
        hessian = Wavezone.ForwardDiff.hessian(scalar,point)
        boxpsi = hessian[1,1]-hessian[2,2]-hessian[3,3]-hessian[4,4]
        @test abs(boxpsi) <= 3e-10*max(1.0,maximum(abs,hessian))

        injector = Wavezone.IncomingMultipoleInjector(
            tone;inner_radius=34.0,outer_radius=44.0)
        @test isbitstype(typeof(injector))
        @test Wavezone.injection_time_window(injector) == (16.0,66.0)
        params = Wavezone.Params(
            n=17,nr=17,l=100.0,Rout=120.0,m=0.0,tmax=0.1,
            excise=false,hyperboloidal_layer=true,embedded_layer=true)
        source = Wavezone.cartesian_source(
            injector,Wavezone.Zero,Wavezone.ThreeVector(37.0,0,0),
            tone.center-37.0,params)
        @test !iszero(source.Ψ)

        op = Wavezone.Asymmetric(Wavezone.DP52())
        short = Wavezone.IncomingMultipoleToneBurstIC(
            center=30.0,plateau_width=10.0,ramp_width=5.0,
            frequency=0.2,ell=1,m=1)
        @test isnothing(Wavezone.initial_data_safety_checks(short,params,op))
        @test_throws Exception Wavezone.initial_data_safety_checks(
            tone,params,op)
        @test_throws Exception Wavezone.IncomingMultipoleToneBurstIC(
            center=10.0,plateau_width=12.0,ramp_width=5.0)
        @test_throws Exception Wavezone.IncomingMultipoleToneBurstIC(
            plateau_width=0.0)
    end

    @testset "matched Cartesian annular injector" begin
        pulse = Wavezone.IncomingMultipolePulseIC(
            amplitude=0.2,center=55.0,width=8.0,
            frequency=0.4,phase=0.0,ell=1,m=1)
        injector = Wavezone.IncomingMultipoleInjector(
            pulse;inner_radius=34.0,outer_radius=44.0)
        params = Wavezone.Params(n=17,nr=17,l=100.0,Rout=120.0,
                              m=0.0,tmax=0.1,excise=false,
                              hyperboloidal_layer=true,embedded_layer=true)
        op = Wavezone.Asymmetric(Wavezone.DP52())
        zero_ic = Wavezone.ZeroInitialData()

        @test Wavezone.seed_fU(
            zero_ic,Wavezone.SVector{4,Float64}(0,1,2,3)) == Wavezone.Zero
        @test Wavezone.hyperboloidal_seed_fU(
            zero_ic,Wavezone.SVector{4,Float64}(0,100,0,0),nothing) ==
              Wavezone.Zero
        @test isnothing(Wavezone.model_safety_checks(
            injector,zero_ic,params,op))
        @test Wavezone.injection_time_window(injector) == (3.0,29.0)

        for (r,expected) in ((33.0,(1.0,0.0,0.0)),
                             (34.0,(1.0,0.0,0.0)),
                             (44.0,(0.0,0.0,0.0)),
                             (45.0,(0.0,0.0,0.0)))
            @test Wavezone._annular_cutoff_derivatives(injector,r) == expected
        end
        # Use q=0.3 rather than the symmetric midpoint so chi'' is nonzero
        # and its coefficient and sign are both exercised below.
        implementation_cutoff = Wavezone._annular_cutoff_derivatives(
            injector,37.0)
        reference_cutoff = independent_cutoff_derivatives(37.0,34.0,44.0)
        @test all(isapprox.(implementation_cutoff,reference_cutoff;
                           rtol=3e-14,atol=3e-15))
        chi_near_outer,_,_ = Wavezone._annular_cutoff_derivatives(
            injector,43.99)
        @test 0 < chi_near_outer < 1e-15

        # The prescribed source is spatially confined to the annulus and is
        # initially off.  The first four evolution equations are never
        # directly forced.
        for (r,t) in ((20.0,35.0),(48.0,7.0),(39.0,0.0))
            source = Wavezone.cartesian_source(
                injector,Wavezone.Zero,Wavezone.ThreeVector(r,0,0),t,params)
            @test source == Wavezone.Zero
        end
        r = 37.0
        t = pulse.center-r
        x = Wavezone.ThreeVector(r,0,0)
        source = Wavezone.cartesian_source(
            injector,Wavezone.Zero,x,t,params)
        @test (source.ψ,source.ψx,source.ψy,source.ψz) == (0,0,0,0)
        @test !iszero(source.Ψ)

        # Independent differentiation verifies both signs in
        # Box(chi*psi_in)=Q and the first-order source (0,0,0,0,-Q).
        scalar4(v) = begin
            rr = sqrt(v[2]^2+v[3]^2+v[4]^2)
            chi,_,_ = independent_cutoff_derivatives(
                rr,injector.inner_radius,injector.outer_radius)
            chi*Wavezone._incoming_pulse_scalar(
                pulse,v[1],v[2],v[3],v[4])
        end
        point = Wavezone.SVector{4,Float64}(t,r,0,0)
        H = Wavezone.ForwardDiff.hessian(scalar4,point)
        box_cut_field = H[1,1]-H[2,2]-H[3,3]-H[4,4]

        psi,psi_r = Wavezone._incoming_field_radial(pulse,t,r,0.0,0.0)
        _,chip,chipp = independent_cutoff_derivatives(
            r,injector.inner_radius,injector.outer_radius)
        Q = -(2chip*psi_r+(chipp+2chip/r)*psi)
        @test box_cut_field ≈ Q rtol=2e-10 atol=2e-12
        @test source.Ψ ≈ -Q rtol=2e-12 atol=2e-13

        # A nested composite must preserve the injector exactly when its
        # other component is vacuum.
        composite = Wavezone.CompositeWaveModel(Wavezone.VacuumWave(),injector)
        @test Wavezone.cartesian_source(
            composite,Wavezone.Zero,x,t,params) == source

        massive = Wavezone.Params(n=17,nr=17,l=100.0,Rout=120.0,
                                m=0.1,tmax=0.1,excise=false,
                                hyperboloidal_layer=true,embedded_layer=true)
        excised = Wavezone.Params(n=17,nr=17,l=100.0,Rout=120.0,
                                m=0.0,tmax=0.1,excise=true,
                                hyperboloidal_layer=true,embedded_layer=true)
        @test_throws Exception Wavezone.model_safety_checks(
            injector,zero_ic,massive,op)
        @test_throws Exception Wavezone.model_safety_checks(
            injector,zero_ic,excised,op)

        finite_boundary = Wavezone.Params(
            n=17,nr=17,l=100.0,Rout=120.0,m=0.0,tmax=0.1,
            excise=false,hyperboloidal_layer=false)
        @test_throws Exception Wavezone.model_safety_checks(
            injector,zero_ic,finite_boundary,op)

        outside_cube = Wavezone.IncomingMultipoleInjector(
            pulse;inner_radius=44.0,outer_radius=51.0)
        @test_throws Exception Wavezone.model_safety_checks(
            outside_cube,zero_ic,params,op)

        initially_active_pulse = Wavezone.IncomingMultipolePulseIC(
            center=48.0,width=8.0,frequency=0.4,ell=1,m=1)
        initially_active = Wavezone.IncomingMultipoleInjector(
            initially_active_pulse;inner_radius=34.0,outer_radius=44.0)
        @test_throws Exception Wavezone.model_safety_checks(
            initially_active,zero_ic,params,op)
    end
end
