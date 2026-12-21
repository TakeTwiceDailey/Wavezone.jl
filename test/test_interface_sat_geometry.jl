using Test, Wavezone

@testset "Covariant interface SAT geometry" begin
    params = Wavezone.Params(n=21,nr=21,l=100.0,Rout=120.0,tmax=1.0,
                           excise=false,outer_layers=false,
                           hyperboloidal_layer=false)
    op = Wavezone.Asymmetric(Wavezone.DP52())

    @testset "nonorthogonal cube-shell corner" begin
        # At the (+x,-y,-z) cube corner of this Rout=120 blend,
        # X_s=(2/7)(1,-1,-1), while the reciprocal basis gives
        # grad(s)=(7/2,0,0).  The latter is the SBP boundary lifting vector.
        inds = (1,1,params.n,params.n)
        X = Wavezone.cube_to_sphere_face_point(params,inds)
        xmu = Wavezone.SVector{4,Float64}(0.0,X...)
        point = Wavezone.outer_Jacobian(params,xmu,inds)
        covector = Wavezone.interface_boundary_covector(
            point,Val(:radial),1)
        invjac,_ = Wavezone.outer_geometry(point)

        @test point.Xs ≈ Wavezone.ThreeVector(2/7,-2/7,-2/7) rtol=3e-14 atol=3e-14
        @test covector ≈ Wavezone.ThreeVector(7/2,0,0) rtol=3e-14 atol=3e-14
        @test covector ≈ Wavezone.ThreeVector(invjac[1],invjac[2],invjac[3]) rtol=3e-14 atol=3e-14

        covector_lift = sqrt(sum(abs2,Tuple(covector)))
        raw_Xs_lift = inv(sqrt(sum(abs2,Tuple(point.Xs))))
        @test covector_lift ≈ 3.5 rtol=3e-14
        @test raw_Xs_lift ≈ 7/(2sqrt(3)) rtol=3e-14
        @test raw_Xs_lift ≈ 2.0207259421636903 rtol=3e-14
        @test !isapprox(covector_lift,raw_Xs_lift;rtol=0.1)
    end

    @testset "cube and orthogonal-shell limits" begin
        unit_covector = Wavezone.ThreeVector(1,0,0)
        U1 = Wavezone.StateVector(0.7,-0.2,0.5,0.1,-0.4)
        U2 = Wavezone.StateVector(-0.1,0.3,-0.6,0.2,0.8)
        @test Wavezone.SAT_interface(op,U1,U2,unit_covector,params) ≈
              Wavezone.SAT_interface(op,U1,U2,(1,0,0),unit_covector,params)

        orthogonal = Wavezone.BoundaryPoint(
            Wavezone.ThreeVector(0,0,0),
            Wavezone.ThreeVector(2,0,0),
            Wavezone.ThreeVector(0,3,0),
            Wavezone.ThreeVector(0,0,4),
            Wavezone.ThreeVector(0,0,0))
        @test Wavezone.interface_boundary_covector(
            orthogonal,Val(:radial),1) == Wavezone.ThreeVector(1/2,0,0)
        @test Wavezone.interface_boundary_covector(
            orthogonal,Val(:p),-1) == Wavezone.ThreeVector(0,-1/3,0)
        @test Wavezone.interface_boundary_covector(
            orthogonal,Val(:q),1) == Wavezone.ThreeVector(0,0,1/4)
    end

    @testset "angular seam orientation" begin
        mid = div(params.n+1,2)
        point_at(inds) = begin
            X = Wavezone.cube_to_sphere_face_point(params,inds)
            xmu = Wavezone.SVector{4,Float64}(0.0,X...)
            Wavezone.outer_Jacobian(params,xmu,inds)
        end
        for (face_index,connection) in pairs(Wavezone.OUTER_FACE_MAP),
            ri in (1,mid,params.nr), i1 in (1,mid,params.n)
            pi,qi = ((i1,params.n),(params.n,i1),(i1,1),(1,i1))[
                connection.edge]
            inds1,inds2 = Wavezone.map_face_indices(
                connection,ri,pi,qi,params.n)

            covector1 = Wavezone._outer_interface_covector(
                point_at(inds1),connection.edge)
            covector2 = Wavezone._outer_interface_covector(
                point_at(inds2),Wavezone.OUTER_FACE_EDGE2[face_index])
            mag1 = sqrt(sum(abs2,Tuple(covector1)))
            mag2 = sqrt(sum(abs2,Tuple(covector2)))
            expected = Wavezone.ThreeVector(
                Wavezone.OUTER_FACE_NORMALS[face_index])
            expected_mag = sqrt(sum(abs2,Tuple(expected)))

            @test covector1/mag1 ≈ expected/expected_mag rtol=5e-13 atol=5e-13
            @test covector1/mag1 ≈ -covector2/mag2 rtol=5e-13 atol=5e-13
        end
    end

    @testset "characteristic replacement and scaling" begin
        U1 = Wavezone.StateVector(0.7,-0.2,0.5,0.1,-0.4)
        U2 = Wavezone.StateVector(-0.1,0.3,-0.6,0.2,0.8)
        covector = Wavezone.ThreeVector(3.5,0,0)
        unit_covector = Wavezone.ThreeVector(1,0,0)

        sat = Wavezone.SAT_interface(op,U1,U2,covector,params)
        sat_unit = Wavezone.SAT_interface(op,U1,U2,unit_covector,params)
        @test sat ≈ 3.5*sat_unit rtol=3e-14 atol=3e-14

        rate = Wavezone.tau_sat(op)*3.5/
               (Wavezone.H_table(op)[1]*params.h)
        Unew = U1+sat/rate
        incoming(U) = U.Ψ-U.ψx-Wavezone.DEFAULT_CON_DAMP*U.ψ
        outgoing(U) = U.Ψ+U.ψx-Wavezone.DEFAULT_CON_DAMP*U.ψ

        @test incoming(Unew) ≈ incoming(U2) rtol=3e-14 atol=3e-14
        @test outgoing(Unew) ≈ outgoing(U1) rtol=3e-14 atol=3e-14
        @test Unew.ψ ≈ U1.ψ rtol=0 atol=3e-14
        @test Unew.ψy ≈ U1.ψy rtol=0 atol=3e-14
        @test Unew.ψz ≈ U1.ψz rtol=0 atol=3e-14

        zero_sat = Wavezone.SAT_interface(op,U1,U1,covector,params)
        @test maximum(abs,Tuple(zero_sat)) <= 3e-14
    end
end
