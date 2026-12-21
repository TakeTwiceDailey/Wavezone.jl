using Test, Wavezone

# This focused file can be run before the diagnostic is wired into Wavezone.jl.
isdefined(Wavezone,:SliceChargeDiagnosticSpec) ||
    Base.include(Wavezone,joinpath(@__DIR__,"..","src","diagnostics",
                                 "slice_charges.jl"))

@testset "physical slice charges" begin
    @testset "Cauchy reduction and scri limit" begin
        U = Wavezone.StateVector(0.7,0.2,-0.3,0.4,-0.5)
        X = Wavezone.SVector{3,Float64}(2.0,3.0,4.0)
        n = X/sqrt(sum(abs2,X))
        flat = Wavezone.HyperboloidalCoefficients(1.0,0.0,1.0,1.0,0.0,0.0)
        hyper_flat = Wavezone.hyperboloidal_slice_charge_density(U,flat,X,n)
        cauchy_flat = Wavezone.cauchy_slice_charge_density(U,X,0.0)
        @test hyper_flat[1] ≈ cauchy_flat[1] rtol=4eps(Float64)
        @test hyper_flat[2] == cauchy_flat[2]

        ell = 4.0
        omega_prime = -0.25
        scri = Wavezone.HyperboloidalCoefficients(
            0.0,omega_prime,ell,0.5,0.5,0.0)
        energy,jz = Wavezone.hyperboloidal_slice_charge_density(U,scri,X,n)
        dn = sum(n.*Wavezone.SVector(U.ψx,U.ψy,U.ψz))
        dperp = Wavezone.SVector(U.ψx,U.ψy,U.ψz)-n*dn
        expected = ((omega_prime*U.ψ)^2/ell+
                    0.5*(dn+U.Ψ)^2+ell*sum(abs2,dperp))/2
        @test energy ≈ expected rtol=2e-15
        @test jz == U.Ψ*(-X[2]*U.ψx+X[1]*U.ψy)
        @test isfinite(energy) && energy >= 0
    end

    @testset "agreement with the uncompactified stress tensor" begin
        # Compare the regular formula to an independent pullback at a point
        # with Omega>0.  The test intentionally starts from arbitrary compact
        # first-order fields rather than an exact solution.
        U = Wavezone.StateVector(0.31,-0.23,0.17,0.41,-0.29)
        X = Wavezone.SVector{3,Float64}(7.0,-2.0,4.0)
        n = X/sqrt(sum(abs2,X))
        C = Wavezone.HyperboloidalCoefficients(
            0.37,-0.08,1.03,1.03/(2.06-0.37^2),
            (1.03-0.37^2)/(2.06-0.37^2),0.0)

        compact_energy,_ = Wavezone.hyperboloidal_slice_charge_density(
            U,C,X,n)
        D = Wavezone.SVector(U.ψx,U.ψy,U.ψz)
        dn = sum(n.*D)
        dperp2 = sum(abs2,D-n*dn)
        q = C.omega^2/C.ell
        H = 1-q
        utau = -C.a*U.Ψ-C.b*dn
        physical_t = C.omega*utau
        physical_r = q*C.omega_prime*U.ψ+
                     C.omega*(-H*utau+q*dn)
        physical_tangent2 = C.omega^4*dperp2
        stress_pullback = (physical_t^2+physical_r^2+
                           physical_tangent2)/2+
                          H*physical_t*physical_r
        jacobian_ratio = 1/(C.omega^2*q)
        @test compact_energy ≈ jacobian_ratio*stress_pullback rtol=4e-15
    end

    @testset "host full-domain SBP quadrature" begin
        n = 17
        params = Wavezone.Params(
            n=n,nr=n,nr2=n,l=10.0,Rout=15.0,Rout2=20.0,
            CFL=0.05,tmax=0.1,outer_layers=false,
            hyperboloidal_layer=false,embedded_layer=false,excise=false)
        _,Os,geom,_,Os2,geom2 = Wavezone.CPU_allocations(
            Wavezone.RK53(),params)
        inner = Wavezone.CPUCellArray{Wavezone.ScalarState}(undef,n,n,n)
        constant_state = Wavezone.StateVector(0.0,0.0,0.0,0.0,1.0)
        fill!(inner,constant_state)
        fill!(Os[1],constant_state)
        for block in 1:6,ri in 1:n,pi in 1:n,qi in 1:n
            inds = (block,ri,pi,qi)
            X = Wavezone.cube_to_sphere_face_point(params,inds)
            xmu = Wavezone.SVector{4,Float64}(0.0,X...)
            B = Wavezone.outer_Jacobian(params,xmu,inds)
            geom.Λ[inds...] = B
            geom.Λi[inds...],geom.SqrtDetMetric[inds...] =
                Wavezone.outer_geometry(B)
        end

        op = Wavezone.WaveOperator(Wavezone.Asymmetric(Wavezone.DP52()))
        spec = Wavezone.SliceChargeDiagnosticSpec(
            every=2,rotation_rate=0.1,normalization=2.0)
        sample = Wavezone.extract_slice_charge(
            op,inner,Os[1],geom,nothing,Os2[1],geom2,params,spec)
        exact_energy = 2.0*(0.5)*(4pi/3)*params.Rout^3
        @test sample.energy ≈ exact_energy rtol=3e-5
        @test sample.angular_momentum_z == 0.0
        @test sample.helical_charge == sample.energy
        @test sample.energy == sample.cartesian.energy+sample.shell1.energy
        @test sample.shell2 == Wavezone.SliceChargeContribution(0.0,0.0)

        history = Wavezone.SliceChargeHistory(2)
        Wavezone.record_slice_charge_sample!(history,0.0,sample)
        Wavezone.record_slice_charge_sample!(history,1.0,sample)
        result = Wavezone.finalize_slice_charge_history(history,spec)
        @test result.energy == fill(sample.energy,2)
        @test result.rotation_rate == 0.1
        @test result.normalization == 2.0
    end

    @testset "aligned and embedded layer placement" begin
        function constant_momentum_layer_sample(placement)
            n = 9
            embedded = placement isa Wavezone.EmbeddedLayer
            onset,scri = embedded ? (9.0,12.0) : (12.0,15.0)
            params = Wavezone.Params(
                n=n,nr=n,nr2=n,l=10.0,
                Rout=embedded ? scri : onset,Rout2=scri,
                Rlayer=onset,Rscri=scri,CFL=0.05,tmax=0.1,
                outer_layers=!embedded,hyperboloidal_layer=true,
                embedded_layer=embedded,excise=false)
            Us,Os,geom,_,Os2,geom2 = Wavezone.CPU_allocations(
                Wavezone.RK53(),params)
            state = Wavezone.StateVector(0.0,0.0,0.0,0.0,1.0)
            fill!(Us[1],state)
            fill!(Os[1],state)
            fill!(Os2[1],state)

            for block in 1:6,ri in 1:n,pi in 1:n,qi in 1:n
                inds = (block,ri,pi,qi)
                X = Wavezone.cube_to_sphere_face_point(params,inds)
                xmu = Wavezone.SVector{4,Float64}(0.0,X...)
                B = Wavezone.outer_Jacobian(params,xmu,inds)
                geom.Λ[inds...] = B
                geom.Λi[inds...],geom.SqrtDetMetric[inds...] =
                    Wavezone.outer_geometry(B)
                if embedded
                    rho = sqrt(sum(abs2,X))
                    rho_coeff = ri == n ? scri : rho
                    geom.Hyper[inds...] =
                        Wavezone.hyperboloidal_coefficients(params,rho_coeff)
                    geom.Normal[inds...] =
                        Wavezone.SVector{3,Float64}(X...)/rho
                end
            end
            if !embedded
                for ri in 1:n
                    rho = Wavezone.hyperboloidal_layer_radius(params,ri)
                    geom2.Hyper[ri] =
                        Wavezone.hyperboloidal_coefficients(params,rho)
                end
                for block in 1:6,ri in 1:n,pi in 1:n,qi in 1:n
                    inds = (block,ri,pi,qi)
                    X = Wavezone.hyperboloidal_layer_face_point(params,inds)
                    xmu = Wavezone.SVector{4,Float64}(0.0,X...)
                    B = Wavezone.hyperboloidal_layer_Jacobian(params,xmu,inds)
                    geom2.Λ[inds...] = B
                    geom2.Λi[inds...],geom2.SqrtDetMetric[inds...] =
                        Wavezone.outer_geometry(B)
                end
            end

            op = Wavezone.WaveOperator(Wavezone.Asymmetric(Wavezone.DP21()))
            spec = Wavezone.SliceChargeDiagnosticSpec()
            sample = Wavezone.extract_slice_charge(
                op,Us[1],Os[1],geom,nothing,Os2[1],geom2,params,spec)

            # A second state fixes the Jz sign and exercises all block
            # bookkeeping: u=X, D=(1,0,0), P=-Y gives
            # P*partial_phi(u)=Y^2 throughout the compact ball.
            for zi in 1:n,yi in 1:n,xi in 1:n
                x,y,z = Wavezone.coord((xi,yi,zi),params.h,params.l)
                Us[1][xi,yi,zi] =
                    Wavezone.StateVector(x,1.0,0.0,0.0,-y)
            end
            for inds in CartesianIndices(Os[1])
                X = geom.Λ[Tuple(inds)...].x
                Os[1][Tuple(inds)...] =
                    Wavezone.StateVector(X[1],1.0,0.0,0.0,-X[2])
            end
            if !embedded
                for inds in CartesianIndices(Os2[1])
                    X = geom2.Λ[Tuple(inds)...].x
                    Os2[1][Tuple(inds)...] =
                        Wavezone.StateVector(X[1],1.0,0.0,0.0,-X[2])
                end
            end
            angular_sample = Wavezone.extract_slice_charge(
                op,Us[1],Os[1],geom,nothing,Os2[1],geom2,params,spec)

            # For u=D=0,P=1, the manifest formula reduces to e=1/2 in
            # the Cauchy region and e=a(rho)/2 in the layer.
            nmid = 20000
            drho = (scri-onset)/nmid
            layer_integral = 0.0
            for i in 1:nmid
                rho = onset+(i-0.5)*drho
                C = Wavezone.hyperboloidal_coefficients(params,rho)
                layer_integral += C.a*rho^2*drho
            end
            expected = 2pi*(onset^3/3+layer_integral)
            expected_jz = 4pi*scri^5/15
            return sample,expected,angular_sample,expected_jz
        end

        aligned,aligned_exact,aligned_angular,aligned_jz =
            constant_momentum_layer_sample(
            Wavezone.AlignedLayer())
        embedded,embedded_exact,embedded_angular,embedded_jz =
            constant_momentum_layer_sample(
            Wavezone.EmbeddedLayer())
        @test aligned.energy ≈ aligned_exact rtol=0.04
        @test embedded.energy ≈ embedded_exact rtol=0.04
        @test aligned.angular_momentum_z == 0.0
        @test embedded.angular_momentum_z == 0.0
        @test aligned.shell2.energy > 0
        @test embedded.shell2.energy == 0
        @test embedded.shell1.energy > 0
        # This is intentionally the cheapest DP2-1/n=9 geometry test; its
        # low-order angular volume rule is already within a few percent.
        @test aligned_angular.angular_momentum_z ≈ aligned_jz rtol=0.03
        @test embedded_angular.angular_momentum_z ≈ embedded_jz rtol=0.03
        @test aligned_angular.angular_momentum_z > 0
        @test embedded_angular.angular_momentum_z > 0
        @test aligned_angular.angular_momentum_z ==
              aligned_angular.cartesian.angular_momentum_z+
              aligned_angular.shell1.angular_momentum_z+
              aligned_angular.shell2.angular_momentum_z
        @test embedded_angular.angular_momentum_z ==
              embedded_angular.cartesian.angular_momentum_z+
              embedded_angular.shell1.angular_momentum_z
    end


    @testset "solve plumbing" begin
        problem = Wavezone.WaveProblem(
            Wavezone.ZeroInitialData();l=10.0,tmax=0.01)
        result = Wavezone.solve(
            problem,Wavezone.Asymmetric(Wavezone.DP21()),Wavezone.RK53();
            n=9,nr=9,CFL=0.05,excise=false,compute_error=false,save=false,
            layer=Wavezone.HyperboloidalLayerSpec(
                onset=9.0,scri=12.0,placement=Wavezone.EmbeddedLayer()),
            slice_charge_diagnostics=Wavezone.SliceChargeDiagnosticSpec(
                every=1,rotation_rate=0.04))
        charges = result.slice_charges
        @test charges !== nothing
        @test first(charges.times) == 0.0
        @test last(charges.times) ≈ result.t_final atol=8eps(Float64)
        @test all(iszero,charges.energy)
        @test all(iszero,charges.angular_momentum_z)
        @test all(iszero,charges.helical_charge)
    end
end
