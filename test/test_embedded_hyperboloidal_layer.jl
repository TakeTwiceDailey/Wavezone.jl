using Test
using Wavezone

# Build the same one-shell geometry/state used by solve(...;
# layer=HyperboloidalLayerSpec(..., placement=EmbeddedLayer())), but retain
# the arrays so the mapped semidiscrete RHS can be inspected directly.
function initialized_exact_embedded_layer(n; tau=0.0, onset=90.0, scri=120.0)
    params = Wavezone.Params(
        n=n,nr=n,nr2=n,l=100.0,Rout=scri,Rout2=scri,
        Rlayer=onset,Rscri=scri,CFL=0.05,tmax=0.2,
        outer_layers=false,hyperboloidal_layer=true,embedded_layer=true,
        excise=false,
    )
    op = Wavezone.Asymmetric(Wavezone.DP52())
    alg = Wavezone.RK53()
    Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar = Wavezone.CPU_allocations(alg,params)
    ic = Wavezone.OutgoingDipolePulseIC(
        Amp=1.0e4,r0=105.0,width=35.0,direction=(1,2,3))

    for xi in 1:n, yi in 1:n, zi in 1:n
        x,y,z = Wavezone.coord((xi,yi,zi),params.h,params.l)
        xmu = Wavezone.SVector{4,Float64}(tau,x,y,z)
        Us[1][xi,yi,zi] = Wavezone.fU(ic,xmu)
    end

    for ri in 1:n, block in 1:6, pi in 1:n, qi in 1:n
        inds = (block,ri,pi,qi)
        x,y,z = Wavezone.cube_to_sphere_face_point(params,inds)
        rho = sqrt(x^2+y^2+z^2)
        # Mirror solve's explicit endpoint selection: the grid map is
        # spherical at ri=nr, but the analytic scri branch must not depend
        # on roundoff in norm(X).
        rho_coeff = ri == n ? params.Rscri : rho
        C = Wavezone.hyperboloidal_coefficients(params,rho_coeff)
        xmu = Wavezone.SVector{4,Float64}(tau,x,y,z)
        point = Wavezone.outer_Jacobian(params,xmu,inds)

        geom.Λ[inds...] = point
        geom.Λi[inds...],geom.SqrtDetMetric[inds...] =
            Wavezone.outer_geometry(point)
        geom.Hyper[inds...] = C
        geom.Normal[inds...] = Wavezone.SVector{3,Float64}(x/rho,y/rho,z/rho)
        Os[1][inds...] = Wavezone.hyperboloidal_fU(ic,xmu,C)
    end

    return params,op,ic,Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar
end

@testset "Embedded stationary hyperboloidal layer" begin
    @testset "public placement specification" begin
        spec = Wavezone.HyperboloidalLayerSpec(
            onset=90.0,scri=120.0,placement=Wavezone.EmbeddedLayer())
        @test spec.onset == 90.0
        @test spec.scri == 120.0
        @test spec.placement isa Wavezone.EmbeddedLayer
        @test Wavezone.HyperboloidalLayerSpec(onset=90,scri=120).placement isa
              Wavezone.AlignedLayer
        @test_throws Exception Wavezone.HyperboloidalLayerSpec(
            onset=120.0,scri=90.0,placement=Wavezone.EmbeddedLayer())
        @test_throws Exception Wavezone.HyperboloidalLayerSpec(
            onset=NaN,scri=120.0,placement=Wavezone.EmbeddedLayer())
    end

    # A ladder's nr is rounded from n, so with the nr-derived default slope
    # every rung solves on a differently stretched shell-1 map (scalar DP52
    # ladder, 2026-10-23). A fixed `shell1_slope` must give the SAME continuum
    # map for any (n, nr); the default must reproduce the legacy one.
    @testset "shell-1 radial map: fixed slope is nr-independent" begin
        mk(n,nr; kw...) = Wavezone.Params(; n=n,nr=nr,nr2=nr,l=100.0,Rout=120.0,Rout2=120.0,
            Rlayer=90.0,Rscri=120.0,CFL=0.8,tmax=1.0,outer_layers=false,
            hyperboloidal_layer=true,embedded_layer=true,excise=false,kw...)
        # The same continuum point (u,p,q) on every face, u in [0,1].
        point(P,block,u,p,q) = Wavezone.cube_to_sphere_face_point(block,P,[50.0+u*P.h*(P.nr-1),p,q])
        samples = [(b,u,p,q) for b in 1:6 for u in (0.0,0.13,0.5,0.87,1.0) for (p,q) in ((0.0,0.0),(-31.0,17.5),(44.0,-49.0))]
        maxdiff(P1,P2) = maximum(maximum(abs.(point(P1,s...) .- point(P2,s...))) for s in samples)

        # n=97 -> nr=39 and n=105 -> nr=41: the floor (n-1)÷5*2+1 gives
        # a = 39.58 and 38.46 by default.
        A, B = mk(97,39), mk(105,41)
        @test A.shell1_slope == A.h*(A.nr-1)            # default is the legacy slope
        @test maxdiff(A,B) > 0.1                         # control: the legacy maps differ
        Af, Bf = mk(97,39; shell1_slope=40.0), mk(105,41; shell1_slope=40.0)
        @test maxdiff(Af,Bf) < 1e-11
        # and the fixed map equals the exact-ratio rung's legacy map (n=101, nr=41: a=40)
        @test maxdiff(Af,mk(101,41)) < 1e-11
        # endpoints: the cube face at u=0, the sphere Rout at u=1, for any slope
        for P in (A,Af,Bf), b in 1:6
            @test isapprox(maximum(abs.(point(P,b,0.0,-31.0,17.5))),50.0; atol=1e-12)
            @test isapprox(sqrt(sum(abs2,point(P,b,1.0,-31.0,17.5))),120.0; atol=1e-10)
        end
        # the CFL-equivalent spacing reduces to the legacy expression at σ = 1
        legacy(P) = P.h*min(1.0,2*(1-P.l/(2*(P.Rout-P.l/2))),
                            2*(2*(P.Rout-P.l/2)/(P.h*(P.nr-1))-1)*(1-P.Rout/(3*(P.Rout-P.l/2))))
        @test A.h_shell1_cfl ≈ legacy(A)
        @test B.h_shell1_cfl ≈ legacy(B)
        @test Af.h_shell1_cfl != legacy(Af)              # a fixed slope does move it
    end

    p,op,ic,Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar = initialized_exact_embedded_layer(17)

    @testset "R=90, S=120 pointwise geometry and profile" begin
        @test p.hyperboloidal_layer
        @test p.embedded_layer
        @test !p.outer_layers
        @test p.Rout == p.Rscri == 120.0
        @test p.Rlayer == 90.0
        @test size(geom.Hyper) == (6,p.nr,p.n,p.n)
        @test size(geom.Normal) == (6,p.nr,p.n,p.n)

        C_R = Wavezone.hyperboloidal_coefficients(p,p.Rlayer)
        C_S = Wavezone.hyperboloidal_coefficients(p,p.Rscri)
        @test Tuple(C_R) == (1.0,0.0,1.0,1.0,0.0,0.0)
        @test C_S.omega == 0.0
        @test C_S.omega_prime == -1/(p.Rscri-p.Rlayer)
        @test C_S.ell == p.Rscri/(p.Rscri-p.Rlayer)
        @test C_S.a == C_S.b == 0.5
        @test all(isfinite,Tuple(C_S))

        # The complete cube/shell seam is inside R=90, hence exactly
        # Cauchy. The outer ring is selected as exact scri at every angle.
        for block in 1:6, pi in (1,div(p.n+1,2),p.n),
                qi in (1,div(p.n+1,2),p.n)
            @test geom.Hyper[block,1,pi,qi] == C_R
            @test geom.Hyper[block,p.nr,pi,qi] == C_S
        end

        # R is a coefficient level set, not a grid surface. Find a single
        # logical radial plane that crosses it and verify that its stored
        # coefficients genuinely vary pointwise across angle.
        crossing_ri = findfirst(1:p.nr) do ri
            radii = [sqrt(sum(abs2,geom.Λ[1,ri,pi,qi].x.data))
                     for pi in 1:p.n, qi in 1:p.n]
            minimum(radii) < p.Rlayer < maximum(radii)
        end
        @test !isnothing(crossing_ri)
        if !isnothing(crossing_ri)
            omegas = [geom.Hyper[1,crossing_ri,pi,qi].omega
                      for pi in 1:p.n, qi in 1:p.n]
            @test minimum(omegas) < maximum(omegas)
            @test maximum(omegas) == 1.0
        end

        for inds in ((1,1,1,1),(2,7,6,13),(4,p.nr,9,9),(6,p.nr,1,p.n))
            X = Wavezone.SVector{3,Float64}(geom.Λ[inds...].x.data)
            N = geom.Normal[inds...]
            @test sqrt(sum(abs2,N)) ≈ 1.0 rtol=3e-15 atol=3e-15
            @test N ≈ X/sqrt(sum(abs2,X)) rtol=3e-15 atol=3e-15
        end
    end

    @testset "exact angular SAT transparency and tangency" begin
        tau = 3.0
        face_index = 1
        ri = 10                         # inside the active layer
        i1 = 7
        connection = Wavezone.OUTER_FACE_MAP[face_index]
        pi,qi = ((i1,p.n),(p.n,i1),(i1,1),(1,i1))[connection.edge]
        inds1,inds2 = Wavezone.map_face_indices(
            connection,ri,pi,qi,p.n)

        X1 = Wavezone.SVector{3,Float64}(geom.Λ[inds1...].x.data)
        X2 = Wavezone.SVector{3,Float64}(geom.Λ[inds2...].x.data)
        C1,C2 = geom.Hyper[inds1...],geom.Hyper[inds2...]
        N1,N2 = geom.Normal[inds1...],geom.Normal[inds2...]
        K1,K2 = geom.Λi[inds1...],geom.Λi[inds2...]
        @test X1 ≈ X2 rtol=3e-15 atol=3e-14
        @test 0 < C1.omega < 1
        @test C1 ≈ C2 rtol=3e-14 atol=3e-14
        @test N1 ≈ N2 rtol=3e-15 atol=3e-15

        edge1 = connection.edge
        edge2 = Wavezone.OUTER_FACE_EDGE2[face_index]
        # Mirrors the production launcher: the integer column form, not the
        # Val form, is what the seam kernels actually receive.
        axis1,axis2 = Wavezone.outer_edge_column(edge1),Wavezone.outer_edge_column(edge2)
        side1,side2 = Wavezone.outer_edge_sign(edge1),Wavezone.outer_edge_sign(edge2)
        lambda1 = Wavezone._inverse_jacobian_column(K1,axis1)
        lambda2 = Wavezone._inverse_jacobian_column(K2,axis2)
        mag1 = sqrt(sum(abs2,lambda1))
        mag2 = sqrt(sum(abs2,lambda2))
        s1 = Wavezone.SVector{3,Float64}(side1 .* lambda1 ./ mag1)
        s2 = Wavezone.SVector{3,Float64}(side2 .* lambda2 ./ mag2)
        @test s1 ≈ -s2 rtol=3e-14 atol=3e-14
        @test abs(sum(s1.*N1)) < 5e-14
        @test abs(sum(s2.*N2)) < 5e-14

        U1 = Wavezone.hyperboloidal_fU(
            ic,Wavezone.SVector{4,Float64}(tau,X1...),C1)
        U2 = Wavezone.hyperboloidal_fU(
            ic,Wavezone.SVector{4,Float64}(tau,X2...),C2)
        sat1 = Wavezone.SAT_hyperboloidal_interface_normal(
            op,U1,U2,C1,C2,N1,N2,K1,axis1,side1,p)
        sat2 = Wavezone.SAT_hyperboloidal_interface_normal(
            op,U2,U1,C2,C1,N2,N1,K2,axis2,side2,p)
        @test maximum(abs,Tuple(sat1)) < 2e-12
        @test maximum(abs,Tuple(sat2)) < 2e-12

        # For nonmatching data the penalty changes the derivative only in
        # the physical interface-normal direction s, which is tangent to
        # the compact radial spheres.
        Ujump = U2+Wavezone.StateVector(0.1,-0.2,0.3,0.4,-0.5)
        sat_jump = Wavezone.SAT_hyperboloidal_interface_normal(
            op,U1,Ujump,C1,C2,N1,N2,K1,axis1,side1,p)
        dD = Wavezone.SVector{3,Float64}(
            sat_jump.ψx,sat_jump.ψy,sat_jump.ψz)
        @test sqrt(sum(abs2,dD-sum(dD.*s1)*s1)) < 2e-13
        @test abs(sum(dD.*N1)) < 2e-13
    end

    @testset "finite semidiscrete transformed RHS through scri" begin
        Wavezone.total_rhs_update!(
            Wavezone.WaveOperator(op),ic,Us,Os,geom,Φ,p,0.0,Os2,geom2,Os3,geom3,Ubar)

        Hf = Os[end]
        @test all(U -> all(isfinite,Tuple(U)),Hf)
        scri_rhs = [Hf[block,p.nr,pi,qi]
                     for block in 1:6, pi in 1:p.n, qi in 1:p.n]
        @test all(U -> all(isfinite,Tuple(U)),scri_rhs)
        @test maximum(U -> maximum(abs,Tuple(U)),scri_rhs) > 0

        residual2 = 0.0
        exact2 = 0.0
        for inds in CartesianIndices(Hf)
            block,ri,pi,qi = Tuple(inds)
            X = geom.Λ[block,ri,pi,qi].x
            exact = Wavezone.∂tau_hyperboloidal_fU(
                ic,Wavezone.SVector{4,Float64}(0.0,X.data...),
                geom.Hyper[block,ri,pi,qi])
            residual2 += sum(abs2,Tuple(Hf[inds]-exact))
            exact2 += sum(abs2,Tuple(exact))
        end
        relative_rms_residual = sqrt(residual2/exact2)
        println("Embedded DP52 n=17 exact-state relative RMS residual: ",
                relative_rms_residual)
        @test isfinite(relative_rms_residual)
        @test relative_rms_residual < 0.75
    end

    @testset "short production solve with exact outgoing dipole" begin
        ic = Wavezone.OutgoingDipolePulseIC(
            Amp=1.0e4,r0=105.0,width=35.0,direction=(1,2,3))
        layer = Wavezone.HyperboloidalLayerSpec(
            onset=90.0,scri=120.0,placement=Wavezone.EmbeddedLayer())
        result = Wavezone.solve(
            Wavezone.WaveProblem(ic;l=100.0,tmax=0.2),
            Wavezone.Asymmetric(Wavezone.DP52()),Wavezone.RK53();
            n=17,nr=17,CFL=0.05,layer=layer,excise=false,save=false)
        @test result isa Wavezone.WaveResult
        @test isfinite(result.final_L2_error)
        @test isfinite(result.final_Linf_error)
        @test result.final_L2_error > 0
        @test result.final_Linf_error > 0
        # Regression ceilings measured on this intentionally coarse smoke
        # grid; these are not an order/convergence claim. Both norms are now
        # relative to the analytic solution over the same points, so these are
        # fractions of the solution. Measured 1.5e-3 / 4.2e-3.
        @test result.final_L2_error < 1.0e-2
        @test result.final_Linf_error < 2.0e-2
        @test result.t_final ≈ 0.2 rtol=2e-15 atol=0.0
        println("Embedded DP52/RK53 n=17 production smoke errors: L2=",
                result.final_L2_error,", Linf=",result.final_Linf_error)
    end
end
