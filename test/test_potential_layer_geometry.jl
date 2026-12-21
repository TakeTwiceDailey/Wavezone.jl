# Independent checks of the conformal four-potential coefficients.  The
# reference differentiates the metric, rather than reusing the connection
# formulas under test.  No evolution or grid allocations are required.

function _potential_layer_test_metric(x, R, S)
    r2 = sum(x[i]^2 for i in 2:4)
    if r2 <= R^2
        return [a == b ? (a == 1 ? -one(x[1]) : one(x[1])) : zero(x[1])
                for a in 1:4, b in 1:4]
    end
    rho = sqrt(r2)
    delta = S-R
    chi = (rho-R)/delta
    sigma = exp(1-inv(chi))
    omega = 1-sigma
    omega_prime = -sigma/(delta*chi^2)
    ell = omega-rho*omega_prime
    w = omega^2
    c = ell-w
    A = 2ell-w
    n = x[2:4]/rho
    # Continue the smooth expression through S for differentiation.  Taking
    # derivatives of a constant endpoint branch would erase physical terms.
    return [a == 1 ? (b == 1 ? -w : -c*n[b-1]) :
            b == 1 ? -c*n[a-1] :
            (a == b ? one(w) : zero(w))+(A-1)*n[a-1]*n[b-1]
            for a in 1:4, b in 1:4]
end

function _potential_layer_test_connection(x, R, S)
    metric = _potential_layer_test_metric(x,R,S)
    inverse = inv(metric)
    dg = reshape(Wavezone.ForwardDiff.jacobian(
        y -> vec(_potential_layer_test_metric(y,R,S)),x),4,4,4)
    connection = [sum(inverse[l,b]*(dg[b,j,i]+dg[b,i,j]-dg[i,j,b])
                      for b in 1:4)/2
                  for l in 1:4, i in 1:4, j in 1:4]
    contracted = [sum(inverse[a,b]*connection[l,a,b] for a in 1:4, b in 1:4)
                  for l in 1:4]
    return (; metric, inverse, connection, contracted)
end

@testset "independent potential-layer geometry" begin
    W = Wavezone
    params = W.Params(n=17,l=100.0,Rout=90.0,Rout2=120.0,tmax=1.0,
                      hyperboloidal_layer=true,outer_layers=true,excise=false)
    R,S = W.hyperboloidal_radii(params)
    direction = (2/7,-3/7,6/7)
    # These are independent first-order data, with nonzero A_0, A_n and P_0.
    # In particular, no magnetic-dipole identities can conceal missing terms.
    U = W.StateVector(W.FourVector(0.7,-0.4,1.1,0.2),
                      W.FourVector(0.2,-0.3,0.8,0.4),
                      W.FourVector(-0.6,0.7,0.5,-0.2),
                      W.FourVector(0.9,-0.1,-0.4,0.6),
                      W.FourVector(0.3,-0.7,0.2,0.9))
    gauge = W.PlaneWaveGauge(Amp=0.8,kx=0.013,ky=-0.021,kz=0.017,ω=0.041)
    damped = W.DampedGauge(gauge; γ0=0.4)

    @testset "metric differentiation and general-state sources" begin
        for rho in (0.5R,R,R+0.25(S-R),R+0.6(S-R),S-1e-5,S)
            x = [0.37,rho*direction[1],rho*direction[2],rho*direction[3]]
            C = W.hyperboloidal_coefficients(params,rho)
            G = W.potential_layer_geometry(C,rho,params)
            ref = _potential_layer_test_connection(x,R,S)
            dGamma = W.ForwardDiff.jacobian(
                y -> _potential_layer_test_connection(y,R,S).contracted,x)
            gi = W.potential_layer_inverse_metric(C,direction)
            @test [gi[a,b] for a in 1:4, b in 1:4] ≈ ref.inverse rtol=2e-12 atol=2e-12
            @test W.det(ref.metric) ≈ -C.ell^2 rtol=2e-12
            @test [G.G0,G.Gr*direction[1],G.Gr*direction[2],G.Gr*direction[3]] ≈
                  ref.contracted rtol=2e-11 atol=2e-12
            for i in 1:3
                @test dGamma[1,i+1] ≈ G.G0p*direction[i] rtol=2e-10 atol=2e-12
                for j in 1:3
                    projector = (i == j ? 1.0 : 0.0)-direction[i]*direction[j]
                    expected = G.Grp*direction[i]*direction[j]+G.Gr*G.rinv*projector
                    @test dGamma[j+1,i+1] ≈ expected rtol=2e-10 atol=2e-12
                end
            end

            Dn = direction[1]*U.ψx+direction[2]*U.ψy+direction[3]*U.ψz
            v = -C.a*U.Ψ-C.b*Dn
            D = [a == 1 ? v[mu] : a == 2 ? U.ψx[mu] :
                 a == 3 ? U.ψy[mu] : U.ψz[mu] for a in 1:4, mu in 1:4]
            source = [2*sum(ref.inverse[a,b]*ref.connection[l,b,mu]*D[a,l]
                          for a in 1:4, b in 1:4, l in 1:4) +
                      sum(dGamma[l,mu]*U.ψ[l] for l in 1:4) for mu in 1:4]
            optimized = W.potential_layer_connection_source(U,C,direction,G)
            @test collect(optimized) ≈ source rtol=2e-10 atol=2e-12

            xmu = W.FourVector(x...)
            H = W.gauge_value(gauge,xmu)
            constraint = sum(ref.inverse[a,b]*D[a,b] for a in 1:4, b in 1:4) -
                         sum(ref.contracted[a]*U.ψ[a] for a in 1:4)-H
            @test W.potential_layer_constraint(U,C,direction,G,H) ≈ constraint rtol=2e-12 atol=2e-12
            @test abs(constraint) > 1e-3
            Hgrad = W.ForwardDiff.gradient(y -> W.gauge_value(gauge,y),x)
            expected = C.ell*(source+Hgrad+damped.γ0*constraint*ref.metric[:,1])
            actual = W.potential_layer_source(damped,U,C,direction,rho,params,x[1])
            @test collect(actual) ≈ expected rtol=2e-10 atol=2e-12
            @test collect(W.potential_layer_source(W.LorenzGauge(),U,C,direction,rho,params,x[1])) ≈
                  C.ell*source rtol=2e-10 atol=2e-12

            # Reconstruct independently by contraction with the slice normal.
            # This check deliberately retains the gauge-violating state.
            F = D-transpose(D)
            Fcode = W.potential_layer_faraday(U,C,direction)
            @test [Fcode[a,b] for a in 1:4, b in 1:4] ≈ F rtol=2e-13 atol=2e-13
            alpha = C.ell/sqrt(G.A)
            N = [1.0,C.b*direction[1],C.b*direction[2],C.b*direction[3]]/alpha
            E = F[2:4,:]*N
            Bdens = [F[3,4],F[4,2],F[2,3]]
            gamma_inverse = inv(ref.metric[2:4,2:4])
            fields = W.potential_layer_fields(U,C,direction)
            @test collect(fields.E) ≈ E rtol=2e-12 atol=2e-12
            @test collect(fields.B) ≈ Bdens/sqrt(G.A) rtol=2e-12 atol=2e-12
            @test collect(fields.D) ≈ sqrt(G.A)*gamma_inverse*E rtol=2e-12 atol=2e-12
            @test collect(fields.Bdens) ≈ Bdens rtol=2e-12 atol=2e-12
            @test all(isfinite,actual)
            @test all(f -> all(isfinite,f),values(fields))
        end
    end

    @testset "flat matching, origin and scri limits" begin
        for rho in (0.0,0.5R,R)
            C = W.hyperboloidal_coefficients(params,rho)
            G = W.potential_layer_geometry(C,rho,params)
            xmu = W.FourVector(0.37,(rho.*direction)...)
            @test iszero(W.potential_layer_connection_source(U,C,direction,G))
            @test W.potential_layer_constraint(U,C,direction,G,0.17) ≈ W.gauge_constraint(U,0.17)
            @test W.potential_layer_source(damped,U,C,direction,rho,params,xmu[1]) ≈
                  W.add_gauge_source(damped,zero(W.PotentialState),U,xmu).Ψ
            @test W.potential_layer_faraday(U,C,direction) ≈ W.faraday(U)
        end
        C = W.hyperboloidal_coefficients(params,S)
        G = W.potential_layer_geometry(C,S,params)
        delta = S-R
        @test G.w == 0.0
        @test C.a == C.b == 0.5
        @test G.ell ≈ S/delta
        @test G.omega_second ≈ inv(delta^2)
        @test G.omega_third ≈ -inv(delta^3)
        @test G.ell_prime ≈ -S/delta^2
        @test G.ell_second ≈ R/delta^3
        @test G.G0p ≈ -2/(G.ell*S^2)
        @test G.Grp ≈ -4/S^2
        @test all(isfinite,values(G))
        undamped = W.potential_layer_source(gauge,U,C,direction,S,params,0.37)
        damp = W.potential_layer_source(damped,U,C,direction,S,params,0.37)-undamped
        xmu = W.FourVector(0.37,(S.*direction)...)
        constraint = W.potential_layer_constraint(U,C,direction,G,W.gauge_value(gauge,xmu))
        @test damp[1] == 0.0
        @test collect(damp)[2:4] ≈ -damped.γ0*G.ell^2*constraint.*collect(direction)
    end

    @testset "angular SAT acts componentwise" begin
        op = W.Asymmetric(W.DP52())
        n = (1.0,0.0,0.0)
        lambda = W.SVector{9,Float64}(1,0,0,0,1,0,0,0,1)
        donor = 0.6U
        for rho in (R,(R+S)/2,S)
            C = W.hyperboloidal_coefficients(params,rho)
            sat = W.SAT_hyperboloidal_interface_normal(
                op,U,donor,C,C,n,n,lambda,2,1,params)
            for mu in 1:4
                scalar_sat = W.SAT_hyperboloidal_interface_normal(
                    op,W.component(U,mu),W.component(donor,mu),C,C,n,n,lambda,2,1,params)
                @test W.component(sat,mu) ≈ scalar_sat
            end
            @test iszero(W.SAT_hyperboloidal_interface_normal(
                op,U,U,C,C,n,n,lambda,2,1,params))
        end
    end
end
