function hyper_loglog_slope(hs,errors)
    x,y = log.(hs),log.(errors)
    xm,ym = sum(x)/length(x),sum(y)/length(y)
    return sum((x.-xm).*(y.-ym))/sum((x.-xm).^2)
end

function initialized_exact_hyperboloidal_layer(n; tau=0.0)
    params = Wavezone.Params(n=n,l=100.0,Rout=150.0,Rout2=225.0,tmax=1.0,
                           CFL=0.1,outer_layers=true,hyperboloidal_layer=true,
                           excise=false)
    op = Wavezone.Asymmetric(Wavezone.DP52())
    _,_,_,_,Hs,geom = Wavezone.CPU_allocations(Wavezone.RK53(),params)
    H = Hs[1]
    ic = Wavezone.OutgoingDipolePulseIC(Amp=1e4,r0=150.0,width=80.0)

    for ri in 1:params.nr2
        rho = Wavezone.hyperboloidal_layer_radius(params,ri)
        geom.Hyper[ri] = Wavezone.hyperboloidal_coefficients(params,rho)
    end
    for ri in 1:params.nr2, block in 1:6, pi in 1:n, qi in 1:n
        inds = (block,ri,pi,qi)
        X = Wavezone.hyperboloidal_layer_face_point(params,inds)
        xtau = Wavezone.SVector{4,Float64}(tau,X...)
        H[inds...] = Wavezone.hyperboloidal_fU(ic,xtau,geom.Hyper[ri])
        point = Wavezone.hyperboloidal_layer_Jacobian(params,xtau,inds)
        geom.Λ[inds...] = point
        geom.Λi[inds...],geom.SqrtDetMetric[inds...] = Wavezone.outer_geometry(point)
    end
    return params,op,ic,Hs,geom
end

@testset "Stationary hyperboloidal layer" begin
    @testset "compactification endpoints and exact matching" begin
        p = Wavezone.Params(n=32,l=100.0,Rout=150.0,Rout2=225.0,tmax=1.0,
                          outer_layers=true,hyperboloidal_layer=true)
        CR = Wavezone.hyperboloidal_coefficients(p,p.Rout)
        CI = Wavezone.hyperboloidal_coefficients(p,p.Rout2)
        profileI = Wavezone.hyperboloidal_profile(p,p.Rout2)

        @test Tuple(CR) == (1.0,0.0,1.0,1.0,0.0,0.0)
        @test CI.omega == 0.0
        @test CI.omega_prime == -1/(p.Rout2-p.Rout)
        @test profileI[3] == 1/(p.Rout2-p.Rout)^2
        @test CI.ell ≈ p.Rout2/(p.Rout2-p.Rout)
        @test CI.a == 0.5
        @test CI.b == 0.5
        @test CI.source == 0.0
        @test CR.a+CR.b == 1.0
        @test CI.a+CI.b == 1.0                 # outgoing radial speed
        @test CI.b-CI.a == 0.0                 # incoming speed at scri
        @test all(isfinite,Tuple(CI))

        delta = p.Rout2-p.Rout
        for chi in (0.2,0.4,0.6,0.8)
            rho = p.Rout+chi*delta
            omega,omega_prime,omega_double_prime,ell,a,b,source =
                Wavezone.hyperboloidal_profile(p,rho)
            sigma = exp(1-1/chi)
            @test omega ≈ 1-sigma rtol=3e-15 atol=0.0
            @test omega_prime ≈ -sigma/(delta*chi^2) rtol=3e-15 atol=0.0
            @test omega_double_prime ≈
                  -sigma*(1-2chi)/(delta^2*chi^4) rtol=3e-15 atol=0.0
            @test 0 < omega < 1
            @test omega_prime < 0
            @test ell > 0
            @test 2ell-omega^2 > 0
            @test 0.5 < a < 1
            @test 0 < b < 0.5
            @test a+b ≈ 1 rtol=3e-15 atol=0.0
            @test isfinite(source)
        end

        # The indexed endpoints are selected exactly even when R, S, and the
        # uniform spacing are not mutually representable in binary.
        pirr = Wavezone.Params(n=19,l=97.3,Rout=143.7,Rout2=211.2,tmax=1.0,
                             outer_layers=true,hyperboloidal_layer=true)
        @test Wavezone.hyperboloidal_layer_radius(pirr,1) === pirr.Rout
        @test Wavezone.hyperboloidal_layer_radius(pirr,pirr.nr2) === pirr.Rout2
        @test Wavezone.hyperboloidal_coefficients(pirr,
                   Wavezone.hyperboloidal_layer_radius(pirr,pirr.nr2)).omega == 0.0

        # Moving the matching sphere inward below 3l/2 compresses shell 1.
        # The CFL timestep must track its corner-compressed radial spacing,
        # normalized to the established Rout=3l/2 map, as well as the
        # compact layer's uniform rho spacing.
        pclose = Wavezone.Params(n=21,l=100.0,Rout=120.0,Rout2=180.0,
                               CFL=0.1,tmax=1.0,outer_layers=true,
                               hyperboloidal_layer=true)
        @test pclose.h_shell1_cfl ≈ 12/7 rtol=2e-15
        @test pclose.h_layer == 3.0
        @test pclose.ht ≈ 6/35 rtol=2e-15

        ic = Wavezone.OutgoingDipolePulseIC(Amp=1e4,r0=150.0,width=80.0)
        @test_throws Exception Wavezone.solve(
            Wavezone.WaveProblem(ic;l=100.0,Rout=100.0,tmax=0.1),
            Wavezone.Asymmetric(Wavezone.DP52()),Wavezone.RK53();
            n=16,CFL=0.1,Rout2=150.0,hyperboloidal_layer=true,
            excise=false,save=false)
        @test Wavezone.fU(ic,Wavezone.SVector{4,Float64}(12.0,0.0,0.0,0.0)) == Wavezone.Zero
        @test Wavezone.∂tfU(ic,Wavezone.SVector{4,Float64}(12.0,0.0,0.0,0.0)) == Wavezone.Zero
        for block in 1:6, pi in (1,16,32), qi in (1,16,32)
            inds_layer = (block,1,pi,qi)
            inds_cauchy = (block,p.nr,pi,qi)
            X = Wavezone.hyperboloidal_layer_face_point(p,inds_layer)
            x = Wavezone.cube_to_sphere_face_point(p,inds_cauchy)
            @test Wavezone.SVector{3,Float64}(X) ≈ Wavezone.SVector{3,Float64}(x) rtol=2e-14 atol=2e-14
            xt = Wavezone.SVector{4,Float64}(37.0,X...)
            Uh = Wavezone.hyperboloidal_fU(ic,xt,CR)
            Up = Wavezone.fU(ic,xt)
            @test maximum(abs,Tuple(Uh-Up)) ≤ 5e-15
            dUh = Wavezone.∂tau_hyperboloidal_fU(ic,xt,CR)
            dUp = Wavezone.∂tfU(ic,xt)
            @test maximum(abs,Tuple(dUh-dUp)) ≤ 5e-15
        end

        # At the smooth matching sphere the existing two-sided Cauchy SAT is
        # exactly transparent, despite the different radial grid stretch.
        op = Wavezone.Asymmetric(Wavezone.DP52())
        i1,i2 = (1,p.nr,16,16),(1,1,16,16)
        X = Wavezone.hyperboloidal_layer_face_point(p,i2)
        xt = Wavezone.SVector{4,Float64}(37.0,X...)
        U1,U2 = Wavezone.fU(ic,xt),Wavezone.hyperboloidal_fU(ic,xt,CR)
        J1 = Wavezone.outer_Jacobian(p,xt,i1)
        J2 = Wavezone.hyperboloidal_layer_Jacobian(p,xt,i2)
        sat1 = Wavezone.SAT_interface(op,U1,U2,J1.x,J1.Xs,p)
        sat2 = Wavezone.SAT_interface(op,U2,U1,-J1.x,J2.Xs,p)
        @test maximum(abs,Tuple(sat1)) ≤ 5e-14
        @test maximum(abs,Tuple(sat2)) ≤ 5e-14

        Xscri = Wavezone.hyperboloidal_layer_face_point(p,(1,p.nr2,16,16))
        Uscri = Wavezone.hyperboloidal_fU(ic,Wavezone.SVector{4,Float64}(0.0,Xscri...),CI)
        @test all(isfinite,Tuple(Uscri))
        @test !iszero(Uscri.ψ)
    end

    @testset "independent shell radial counts" begin
        p = Wavezone.Params(n=61,nr=49,nr2=41,l=100.0,Rout=130.0,
                          Rout2=180.0,CFL=0.3,tmax=1.0,
                          outer_layers=true,hyperboloidal_layer=true,
                          excise=false)
        @test p.h == 5/3
        @test p.h_shell1_cfl == 1.25
        @test p.h_layer == 1.25
        @test p.ht == 0.375
        @test p.nt == 3

        palloc = Wavezone.Params(n=21,nr=17,nr2=11,l=100.0,Rout=130.0,
                               Rout2=180.0,CFL=0.3,tmax=1.0,
                               outer_layers=true,hyperboloidal_layer=true,
                               excise=false)
        Us,Os,_,_,Os2,geom2 = Wavezone.CPU_allocations(Wavezone.RK53(),palloc)
        @test size(Us[1]) == (palloc.n,palloc.n,palloc.n)
        @test size(Os[1]) == (6,palloc.nr,palloc.n,palloc.n)
        @test size(Os2[1]) == (6,palloc.nr2,palloc.n,palloc.n)
        @test length(geom2.Hyper) == palloc.nr2

        mid = div(p.n+1,2)
        for block in 1:6, pi in (1,mid,p.n), qi in (1,mid,p.n)
            shell_inner = Wavezone.SVector{3,Float64}(
                Wavezone.cube_to_sphere_face_point(p,(block,1,pi,qi)))
            shell_outer = Wavezone.SVector{3,Float64}(
                Wavezone.cube_to_sphere_face_point(p,(block,p.nr,pi,qi)))
            layer_inner = Wavezone.SVector{3,Float64}(
                Wavezone.hyperboloidal_layer_face_point(p,(block,1,pi,qi)))
            layer_outer = Wavezone.SVector{3,Float64}(
                Wavezone.hyperboloidal_layer_face_point(p,(block,p.nr2,pi,qi)))

            @test shell_outer ≈ layer_inner rtol=3e-15 atol=3e-14
            @test sqrt(sum(abs2,shell_outer)) ≈ p.Rout rtol=3e-15
            @test sqrt(sum(abs2,layer_outer)) ≈ p.Rout2 rtol=3e-15

            for (ri,X) in ((1,shell_inner),(div(p.nr+1,2),
                           Wavezone.SVector{3,Float64}(
                               Wavezone.cube_to_sphere_face_point(
                                   p,(block,div(p.nr+1,2),pi,qi)))),
                          (p.nr,shell_outer))
                xμ = Wavezone.SVector{4,Float64}(0.0,X...)
                J = Wavezone.outer_Jacobian(p,xμ,(block,ri,pi,qi))
                _,sqrtg = Wavezone.outer_geometry(J)
                @test isfinite(sqrtg)
                @test sqrtg > 0
            end
        end

        @test Wavezone.hyperboloidal_layer_radius(p,1) === p.Rout
        @test Wavezone.hyperboloidal_layer_radius(p,p.nr2) === p.Rout2
    end


    @testset "independent exact-state differentiation" begin
        p = Wavezone.Params(n=32,l=100.0,Rout=150.0,Rout2=225.0,tmax=1.0,
                          outer_layers=true,hyperboloidal_layer=true)
        ic = Wavezone.OutgoingDipolePulseIC(Amp=1e4,r0=150.0,width=80.0)
        X = Wavezone.SVector{3,Float64}(
            Wavezone.hyperboloidal_layer_face_point(p,(1,17,12,19)))
        tau = 37.0
        compact_state = (tt,Y) -> begin
            rho = sqrt(sum(abs2,Y))
            C = Wavezone.hyperboloidal_coefficients(p,rho)
            Wavezone.hyperboloidal_fU(
                ic,Wavezone.SVector{4,Float64}(tt,Y...),C)
        end

        U = compact_state(tau,X)
        epsilon = 1.0e-3
        fd_gradient = Wavezone.SVector{3,Float64}(ntuple(3) do i
            ei = Wavezone.SVector{3,Float64}(
                ntuple(j -> j == i ? epsilon : 0.0,3))
            (compact_state(tau,X+ei).ψ-compact_state(tau,X-ei).ψ)/(2epsilon)
        end)
        @test fd_gradient ≈ Wavezone.SVector{3,Float64}(U.ψx,U.ψy,U.ψz) rtol=2e-8 atol=2e-11

        fd_time = (compact_state(tau+epsilon,X)-compact_state(tau-epsilon,X))/(2epsilon)
        C = Wavezone.hyperboloidal_coefficients(p,sqrt(sum(abs2,X)))
        exact_time = Wavezone.∂tau_hyperboloidal_fU(
            ic,Wavezone.SVector{4,Float64}(tau,X...),C)
        @test maximum(abs,Tuple(fd_time-exact_time)) ≤ 2e-11
    end

    @testset "massless binary exact state and explicit scri limit" begin
        p = Wavezone.Params(n=32,l=100.0,Rout=150.0,Rout2=225.0,tmax=1.0,
                          outer_layers=true,hyperboloidal_layer=true)
        ic = Wavezone.BinaryScalarChargeIC(R=100/6,ω=0.55/(100/6),φ=0.23,m=0.0)
        @test Wavezone.supports_hyperboloidal_layer(ic)
        @test !Wavezone.supports_hyperboloidal_layer(
            Wavezone.BinaryScalarChargeIC(R=100/6,ω=0.55/(100/6),φ=0.23,m=0.1))

        # Omega=1 and Omega'=0 at the matching sphere, so the compact state
        # must reduce component-by-component to the physical Cauchy state.
        CR = Wavezone.hyperboloidal_coefficients(p,p.Rout)
        for inds in ((1,1,9,18),(3,1,15,23),(5,1,21,11))
            X = Wavezone.SVector{3,Float64}(
                Wavezone.hyperboloidal_layer_face_point(p,inds))
            xτ = Wavezone.SVector{4,Float64}(17.0,X...)
            Uh = Wavezone.hyperboloidal_fU(ic,xτ,CR)
            Uc = Wavezone.fU(ic,xτ)
            @test Uh ≈ Uc rtol=2e-10 atol=2e-12
        end

        # Away from the seam, independently reconstruct the physical point
        # and verify u=psi/Omega. Then finite-difference the compact scalar
        # to check D_i and the defining relation for P.
        τ = 17.0
        ρmid = 188.0
        nraw = Wavezone.SVector{3,Float64}(1.0,0.37,-0.21)
        nhat = nraw/sqrt(sum(abs2,nraw))
        Xmid = ρmid*nhat
        Cmid = Wavezone.hyperboloidal_coefficients(p,ρmid)
        U = Wavezone.hyperboloidal_fU(
            ic,Wavezone.SVector{4,Float64}(τ,Xmid...),Cmid)
        rphys = ρmid/Cmid.omega
        tphys = τ+rphys-ρmid
        physical_point = Wavezone.SVector{4,Float64}(tphys,(rphys*nhat)...)
        V = Wavezone.fU(ic,physical_point)
        Gn = nhat[1]*V.ψx+nhat[2]*V.ψy+nhat[3]*V.ψz
        rρ = Cmid.ell/Cmid.omega^2
        radial_correction = (-ρmid*Cmid.omega_prime*Gn/Cmid.omega^3
                             -V.Ψ*(rρ-1)/Cmid.omega
                             -V.ψ*Cmid.omega_prime/Cmid.omega^2)
        D_from_physical = Wavezone.SVector{3,Float64}(
            V.ψx/Cmid.omega^2+nhat[1]*radial_correction,
            V.ψy/Cmid.omega^2+nhat[2]*radial_correction,
            V.ψz/Cmid.omega^2+nhat[3]*radial_correction)
        Dn_from_physical = sum(nhat.*D_from_physical)
        expected_state = Wavezone.StateVector(
            V.ψ/Cmid.omega,D_from_physical...,
            (V.Ψ/Cmid.omega-Cmid.b*Dn_from_physical)/Cmid.a)
        @test U ≈ expected_state rtol=3e-10 atol=3e-12

        compact_scalar = (tt,Y) -> begin
            ρ = sqrt(sum(abs2,Y))
            C = Wavezone.hyperboloidal_coefficients(p,ρ)
            Wavezone.hyperboloidal_fU(
                ic,Wavezone.SVector{4,Float64}(tt,Y...),C).ψ
        end
        ε = 2e-4
        fd_gradient = Wavezone.SVector{3,Float64}(ntuple(3) do i
            ei = Wavezone.SVector{3,Float64}(ntuple(j->j == i ? ε : 0.0,3))
            (compact_scalar(τ,Xmid+ei)-compact_scalar(τ,Xmid-ei))/(2ε)
        end)
        @test fd_gradient ≈ Wavezone.SVector{3,Float64}(U.ψx,U.ψy,U.ψz) rtol=3e-7 atol=2e-11

        uτ_fd = (compact_scalar(τ+ε,Xmid)-compact_scalar(τ-ε,Xmid))/(2ε)
        Dn = sum(nhat.*Wavezone.SVector{3,Float64}(U.ψx,U.ψy,U.ψz))
        @test uτ_fd ≈ -Cmid.a*U.Ψ-Cmid.b*Dn rtol=3e-7 atol=2e-11

        # The endpoint dispatches to a separately derived Omega=0 formula.
        # Check its scalar radiation field directly, and check the complete
        # StateVector against the interior limit. The radial derivative is
        # tested one-sided because scri is the endpoint of the compact grid.
        Xscri = p.Rout2*nhat
        CI = Wavezone.hyperboloidal_coefficients(p,p.Rout2)
        Uscri = Wavezone.hyperboloidal_fU(
            ic,Wavezone.SVector{4,Float64}(τ,Xscri...),CI)
        expected_u = 0.0
        for which in (0.0,1.0)
            s = Wavezone.scri_retarded_time(ic,τ,Xscri...,which)
            vx,vy,vz = Wavezone.charge_velocity(ic,s,which)
            expected_u += ic.q/(p.Rout2*(1-(nhat[1]*vx+nhat[2]*vy+nhat[3]*vz)))
        end
        @test Uscri.ψ ≈ expected_u rtol=2e-13 atol=2e-15
        @test all(isfinite,Tuple(Uscri))

        # Assemble the complete dynamic endpoint state independently from
        # the six analytic one-charge limits.  Unlike the static-pair check
        # below, this exercises the nonzero u_Omega chain term multiplied by
        # the profile-dependent Omega'(S).
        limits = ntuple(which -> Wavezone.scri_charge_derivatives(
            ic,τ,Xscri...,Float64(which-1)),2)
        u,uτ,uX,uY,uZ,uω = ntuple(i -> limits[1][i]+limits[2][i],6)
        Dx = uX+CI.omega_prime*nhat[1]*uω
        Dy = uY+CI.omega_prime*nhat[2]*uω
        Dz = uZ+CI.omega_prime*nhat[3]*uω
        Dn_scri = nhat[1]*Dx+nhat[2]*Dy+nhat[3]*Dz
        expected_scri = Wavezone.StateVector(
            u,Dx,Dy,Dz,-(uτ+CI.b*Dn_scri)/CI.a)
        @test Uscri ≈ expected_scri rtol=3e-13 atol=3e-15

        # A static, diametrically opposite pair has an elementary full-state
        # endpoint limit. Odd multipoles, including the Omega-linear term,
        # cancel between the charges.
        static_ic = Wavezone.BinaryScalarChargeIC(q=0.7,R=100/6,ω=0.0,
                                                 φ=0.23,m=0.0)
        Ustatic = Wavezone.hyperboloidal_fU(
            static_ic,Wavezone.SVector{4,Float64}(τ,Xscri...),CI)
        static_expected = Wavezone.StateVector(
            2*static_ic.q/p.Rout2,
            -2*static_ic.q*nhat[1]/p.Rout2^2,
            -2*static_ic.q*nhat[2]/p.Rout2^2,
            -2*static_ic.q*nhat[3]/p.Rout2^2,
            2*static_ic.q/p.Rout2^2)
        @test Ustatic ≈ static_expected rtol=3e-13 atol=3e-15

        endpoint_errors = Float64[]
        for δ in (1e-1,1e-2,1e-3)
            ρ = p.Rout2-δ
            C = Wavezone.hyperboloidal_coefficients(p,ρ)
            Unear = Wavezone.hyperboloidal_fU(
                ic,Wavezone.SVector{4,Float64}(τ,(ρ*nhat)...),C)
            push!(endpoint_errors,maximum(abs,Tuple(Unear-Uscri)))
        end
        @test all(diff(endpoint_errors).<0)
        @test endpoint_errors[end] < 2e-6

        δ = 1e-3
        ρin = p.Rout2-δ
        Cin = Wavezone.hyperboloidal_coefficients(p,ρin)
        Uin = Wavezone.hyperboloidal_fU(
            ic,Wavezone.SVector{4,Float64}(τ,(ρin*nhat)...),Cin)
        radial_fd = (Uscri.ψ-Uin.ψ)/δ
        radial_exact = sum(nhat.*Wavezone.SVector{3,Float64}(
            Uscri.ψx,Uscri.ψy,Uscri.ψz))
        @test radial_fd ≈ radial_exact rtol=2e-4 atol=2e-10

        cold = Wavezone.BinaryScalarChargeIC(R=100/6,ω=0.55/(100/6),
                                            φ=0.23,m=0.0,seed=:zero)
        @test Wavezone.hyperboloidal_seed_fU(
            cold,Wavezone.SVector{4,Float64}(τ,Xscri...),CI) == Wavezone.Zero
        uniform = Wavezone.BinaryScalarChargeIC(R=100/6,ω=0.55/(100/6),
                                               φ=0.23,m=0.0,seed=:uniform)
        @test_throws Exception Wavezone.hyperboloidal_seed_safety_checks(uniform)
    end

    @testset "binary moving excision through scri integration" begin
        # This is the actual source problem, not a source-free surrogate:
        # both orbiting excision surfaces, every Cauchy/interface SAT, the
        # unchanged homogeneous layer, and the scri closure are active.
        ic = Wavezone.BinaryScalarChargeIC(m=0.0,φ=0.23,seed=:eternal)
        pbin = Wavezone.Params(n=51,l=100.0,Rout=150.0,Rout2=225.0,
                             CFL=0.1,tmax=0.30,excise=true,
                             outer_layers=true,hyperboloidal_layer=true,
                             R_orbit=ic.R,ω=ic.ω)
        z1 = Wavezone.ThreeVector(Wavezone.charge_position(ic,0.0,0.0))
        z2 = Wavezone.ThreeVector(Wavezone.charge_position(ic,0.0,1.0))
        midpoint = (z1+z2)/2
        @test Wavezone.φ_of(ic,z1,0.0,pbin) < 0
        @test Wavezone.φ_of(ic,z2,0.0,pbin) < 0
        @test Wavezone.φ_of(ic,midpoint,0.0,pbin) > 0
        @test Wavezone.φ_of(ic,Wavezone.ThreeVector(50.0,50.0,50.0),0.0,pbin) > 0
        mktempdir() do framedir
            result = Wavezone.solve(
                Wavezone.WaveProblem(ic;l=100.0,tmax=0.30),
                Wavezone.Asymmetric(Wavezone.DP52()),Wavezone.RK53();
                n=51,CFL=0.1,m=0.0,
                layer=Wavezone.HyperboloidalLayerSpec(
                    onset=150.0,scri=225.0,
                    placement=Wavezone.AlignedLayer()),
                excise=true,save=false,
                framedir=framedir)
            @test isfinite(result.final_L2_error)
            @test isfinite(result.final_Linf_error)
            # Relative norms (each divided by the analytic solution's own norm
            # over the same points and weights), so these ceilings are
            # dimensionless fractions of the solution rather than field units.
            # Measured 2.6e-4 / 5.1e-3.
            @test 0 < result.final_L2_error < 1.0e-3
            @test 0 < result.final_Linf_error < 1.0e-2
            @test result.t_final ≈ 0.30 rtol=2e-15
        end
    end

    @testset "angular characteristic SAT" begin
        p = Wavezone.Params(n=32,l=100.0,Rout=150.0,Rout2=225.0,tmax=1.0,
                          outer_layers=true,hyperboloidal_layer=true)
        op = Wavezone.Asymmetric(Wavezone.DP52())
        C = Wavezone.hyperboloidal_coefficients(p,190.0)
        Λi = Wavezone.SVector{9,Float64}(1,0,0, 0,1,0, 0,0,1)
        U1 = Wavezone.StateVector(0.7,-0.2,0.5,0.1,-0.4)
        U2 = Wavezone.StateVector(-0.1,0.3,-0.6,0.2,0.8)
        sat = Wavezone.SAT_hyperboloidal_interface(op,U1,U2,C,C,Λi,Λi,Val(:p),1,p)
        speed = sqrt(C.a*C.ell)
        rate = Wavezone.tau_sat(op)*speed/(Wavezone.H_table(op)[1]*p.h)
        Unew = U1+sat/rate
        s = (0.0,1.0,0.0)

        @test Wavezone.hyperboloidal_incoming_characteristic(Unew,C,Λi,s,p.con_damp) ≈
              Wavezone.hyperboloidal_incoming_characteristic(U2,C,Λi,s,p.con_damp) rtol=2e-14 atol=2e-14

        G = 2-1/C.a
        sqrtA = sqrt(C.ell/C.a)
        outgoing(U) = U.Ψ+(C.b/C.a)*U.ψx+sqrtA*U.ψy-p.con_damp*G*U.ψ
        @test outgoing(Unew) ≈ outgoing(U1) rtol=2e-14 atol=2e-14
        @test Unew.ψ == U1.ψ
        @test Unew.ψx == U1.ψx
        @test Unew.ψz == U1.ψz
        @test Wavezone.SAT_hyperboloidal_interface(op,U1,U1,C,C,Λi,Λi,Val(:p),1,p) == Wavezone.Zero
    end

    @testset "all-component semidiscrete residual" begin
        p,op,ic,Hs,geom = initialized_exact_hyperboloidal_layer(16)
        Wavezone.hyperboloidal_layer_rhs_update!(op,Hs,geom,p,0.0)

        error2 = 0.0
        Hf = Hs[end]
        for ri in 1:p.nr2, block in 1:6, pi in 1:p.n, qi in 1:p.n
            inds = (block,ri,pi,qi)
            X = geom.Λ[inds...].x
            exact = Wavezone.∂tau_hyperboloidal_fU(
                ic,Wavezone.SVector{4,Float64}(0.0,X.data...),geom.Hyper[ri])
            error2 += sum(abs2,Tuple(Hf[inds...]-exact))
        end
        residual = sqrt(error2/length(Hf))
        @test isfinite(residual)
        @test residual < 5e-3

        # The outermost one-sided closure is evaluated, but no radial SAT or
        # analytic boundary data is applied at scri.
        @test all(isfinite,Tuple(Hf[1,p.nr2,div(p.n+1,2),div(p.n+1,2)]))
    end

    @testset "DP52 + RK53 full-grid convergence" begin
        ns = (24,32,40)
        hs,errors = Float64[],Float64[]
        ic = Wavezone.OutgoingDipolePulseIC(Amp=1e4,r0=150.0,width=80.0)
        op = Wavezone.Asymmetric(Wavezone.DP52())
        mktempdir() do framedir
            for n in ns
                result = Wavezone.solve(
                    Wavezone.WaveProblem(ic;l=100.0,tmax=7.5),op,Wavezone.RK53();
                    n=n,CFL=0.1,
                    layer=Wavezone.HyperboloidalLayerSpec(
                        onset=150.0,scri=225.0,
                        placement=Wavezone.AlignedLayer()),
                    excise=false,
                    save=false,framedir=framedir)
                @test isfinite(result.final_L2_error)
                @test isfinite(result.final_Linf_error)
                push!(hs,100/(n-1))
                push!(errors,result.final_L2_error)
            end
        end
        @test all(diff(errors).<0)
        order = hyper_loglog_slope(hs,errors)
        last_pair_order = log(errors[end-1]/errors[end])/log(hs[end-1]/hs[end])
        println("Hyperboloidal DP52 convergence: errors=$(errors), " *
                "fitted order=$(order), last-pair order=$(last_pair_order)")
        @test order >= 2.4  # expected global order 3; these are deliberately small CI grids
        @test last_pair_order >= 2.6
    end
end
