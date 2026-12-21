# Algebraic checks only; run with the potential-layer tests.
# Random off-constraint states test regular reconstruction, not a continuum
# conservation law. Existing finite-domain diagnostic tests remain unchanged.

using Random

@testset "potential-layer electromagnetic diagnostics" begin
    W = Wavezone
    rng = Xoshiro(192301)
    params = W.Params(n=17,l=20.0,Rout=30.0,Rlayer=30.0,Rscri=40.0,
                      tmax=0.0,hyperboloidal_layer=true,excise=false)
    n = (2/3,-1/3,2/3)

    @testset "Killing densities and regular charge" begin
        for rho in (20.0,30.0,34.0,39.0,40.0), _ in 1:5
            C = W.hyperboloidal_coefficients(params,rho)
            X = ntuple(i -> rho*n[i],3)
            U = W.StateVector(ntuple(_ -> W.FourVector(randn(rng,4)...),5)...)
            F = W.potential_layer_faraday(U,C,n)
            inverse = W.potential_layer_inverse_metric(C,n)
            T = W.em_mixed_stress(F,inverse)
            e,jz = W.hyperboloidal_slice_charge_density(U,C,X,n)
            @test e ≈ -C.ell*T[1,1] rtol=1e-12 atol=1e-12
            @test jz ≈ C.ell*(-X[2]*T[1,2]+X[1]*T[1,3]) rtol=1e-12 atol=1e-12
            @test isfinite(e) && isfinite(jz)
            @test e >= -1e-12
            fields = W.potential_layer_fields(U,C,n)
            for i in 1:3
                fup = sum(inverse[1,a]*inverse[i+1,b]*F[a,b] for a in 1:4,b in 1:4)
                @test fields.D[i] ≈ C.ell*fup rtol=1e-12 atol=1e-12
            end
            if rho <= params.Rlayer
                ec,jc = W.cauchy_slice_charge_density(U,X)
                @test e ≈ ec rtol=1e-12 atol=1e-12
                @test jz ≈ jc rtol=1e-12 atol=1e-12
                @test F ≈ W.faraday(U)
            elseif rho == params.Rscri
                flux = W.maxwell_scri_flux_density(U,C,n)
                @test flux >= 0
                @test flux ≈ -C.ell*sum(n[i]*T[i+1,1] for i in 1:3) rtol=1e-12 atol=1e-12
            end
        end
    end

    @testset "regular Coulomb charge reaches scri" begin
        q = -1.3
        for rho in (20.0,30.0,34.0,39.9,40.0)
            C = W.hyperboloidal_coefficients(params,rho)
            f = q*C.omega/(4π*rho)
            fp = -q*C.ell/(4π*rho^2)
            A = W.FourVector(-f,f*n[1],f*n[2],f*n[3])
            D = ntuple(i -> W.FourVector(ntuple(mu -> mu == 1 ? -fp*n[i] :
                fp*n[i]*n[mu-1]+f/rho*((i == mu-1 ? 1.0 : 0.0)-n[i]*n[mu-1]),4)...),3)
            Dn = n[1]*D[1]+n[2]*D[2]+n[3]*D[3]
            U = W.StateVector(A,D[1],D[2],D[3],-(C.b/C.a)*Dn)
            fields = W.potential_layer_fields(U,C,n)
            @test 4π*rho^2*sum(n[i]*fields.D[i] for i in 1:3) ≈ q rtol=1e-12
            @test maximum(abs,fields.B) < 1e-14
            if rho == params.Rscri
                @test W.maxwell_scri_flux_density(U,C,n) < 1e-28
            end
        end
    end

    @testset "charge-only surfaces preserve quadrature" begin
        # Small host arrays are enough to exercise both layer layouts and
        # the Cauchy branch, including off-constraint states and scri.
        op = W.Asymmetric(W.DP52())
        grid = [W.StateVector(ntuple(_ -> W.FourVector(randn(rng,4)...),5)...)
                for b in 1:6, r in 1:1, p in 1:params.n, q in 1:params.n]
        z3 = W.ThreeVector(0.0,0.0,0.0)
        for rho in (params.Rlayer,35.0,params.Rscri)
            point = W.BoundaryPoint(W.ThreeVector(rho,0.0,0.0),z3,
                                   W.ThreeVector(0.0,1.0,0.0),
                                   W.ThreeVector(0.0,0.0,1.0),z3)
            C = W.hyperboloidal_coefficients(params,rho)
            for hyperboloidal in (false,true), pointwise in (false,true)
                geometry = (Λ=fill(point,size(grid)),
                            Hyper=pointwise ? fill(C,size(grid)) : [C])
                full = W.shell_surface_integrals(op,grid,geometry,params,1;
                    hyperboloidal=hyperboloidal,pointwise_coefficients=pointwise)
                charge_only = W.shell_surface_integrals(op,grid,geometry,params,1;
                    hyperboloidal=hyperboloidal,pointwise_coefficients=pointwise,
                    compute_flux=false)
                @test all(isfinite,full)
                @test charge_only[1] == 0.0
                @test isequal(charge_only[2],full[2])
            end
        end
    end
end
