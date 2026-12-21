# Analytic reference checks only: no grid allocation or evolution.
@testset "exact conformal-Lorenz magnetic dipole" begin
    W = Wavezone
    ic = W.PotentialMagneticDipolePulseIC(Amp=100.0,r0=20.0,width=12.0,
                                         shape=4.0,direction=(1.0,-2.0,0.5))
    p = (Rout=35.0,Rout2=65.0)
    C(rho) = W.hyperboloidal_coefficients(p,rho)
    radius(x) = sqrt(sum(x[i]^2 for i in 2:4))
    U(x) = W.hyperboloidal_fU(ic,x,C(radius(x)))
    Ut(x) = W.∂tau_hyperboloidal_fU(ic,x,C(radius(x)))
    h = 1e-4
    step(mu) = W.FourVector(ntuple(nu -> nu == mu ? h : 0.0,4)...)
    deriv(f,x,mu) = (f(x+step(mu))-f(x-step(mu)))/(2h)
    rel(a,b) = maximum(abs,a-b)/max(maximum(abs,b),1e-300)
    n = (2/7,-3/7,6/7)
    point(rho) = W.FourVector(rho-ic.dipole.r0+3.0,(rho*v for v in n)...)

    @test W.state_type(ic) == W.PotentialState
    @test W.supports_hyperboloidal_layer(ic)
    @test W.supports_hyperboloidal_reference(ic)
    @test W.gauge_source(ic) isa W.DampedGauge{W.LorenzGauge}
    @test W.hyperboloidal_seed_fU(ic,point(45.0),C(45.0)) == U(point(45.0))
    origin = W.FourVector(0.0,0.0,0.0,0.0)
    @test W.fU(ic,origin) == zero(W.PotentialState)
    @test U(origin) == zero(W.PotentialState)
    @test Ut(origin) == zero(W.PotentialState)

    @testset "state derivatives, gauge, and smooth matching" begin
        for rho in (25.0,35.0,37.0,45.0,55.0,63.0)
            x = point(rho)
            state,rate,coeff = U(x),Ut(x),C(rho)
            @test maximum(abs,state.ψ) > 1e-4
            @test all(isfinite,(state[f][nu] for f in 1:5 for nu in 1:4))
            @test rel(state.ψx,deriv(y -> U(y).ψ,x,2)) < 5e-7
            @test rel(state.ψy,deriv(y -> U(y).ψ,x,3)) < 5e-7
            @test rel(state.ψz,deriv(y -> U(y).ψ,x,4)) < 5e-7
            fd = deriv(U,x,1)
            for f in 1:5
                @test rel(rate[f],fd[f]) < 5e-7
                @test state[f][1] == 0.0
            end
            Dn = n[1]*state.ψx+n[2]*state.ψy+n[3]*state.ψz
            @test rate.ψ ≈ -coeff.a*state.Ψ-coeff.b*Dn rtol=5e-14
            An = sum(n[j]*state.ψ[j+1] for j in 1:3)
            Pn = sum(n[j]*state.Ψ[j+1] for j in 1:3)
            Dnn = sum(n[j]*Dn[j+1] for j in 1:3)
            trD = state.ψx[2]+state.ψy[3]+state.ψz[4]
            A = 2coeff.ell-coeff.omega^2
            # Γ^λ A_λ vanishes because A_0 = A_n = 0; the other terms
            # test the gauge constraint independently of source code.
            gauge = (state.Ψ[1]+coeff.b*Pn)/coeff.ell+trD-Dnn+Dnn/A
            @test abs(An) < 1e-13*maximum(abs,state.ψ)
            @test abs(gauge) < 1e-12*maximum(abs,state.Ψ)
            if rho <= p.Rout
                @test state ≈ W.fU(ic,x) rtol=5e-14
                @test rate ≈ W.∂tfU(ic,x) rtol=5e-14
            end
        end
        # The two electromagnetic polarizations are related by duality in
        # the Cauchy region, so their physical stress tensors must agree.
        electric = W.PotentialDipolePulseIC(Amp=100.0,r0=20.0,width=12.0,
                                            shape=4.0,direction=(1.0,-2.0,0.5))
        x = point(25.0)
        Tmag = W.em_stress(W.faraday(W.fU(ic,x)))
        Telec = W.em_stress(W.faraday(W.fU(electric,x)))
        @test Tmag ≈ Telec rtol=2e-13
        @test W.dipole_flux(ic,x[1],25.0) ≈ W.dipole_flux(electric,x[1],25.0)
    end

    @testset "independent vacuum Maxwell residual in the layer" begin
        # Build sqrt(-g) F^{μν} directly, without using the implemented
        # connection source or the layer's reconstruction routines.
        function faraday_density(x)
            state,coeff = U(x),C(radius(x))
            nhat = [x[i]/radius(x) for i in 2:4]
            D = [state[f+1][nu] for f in 1:3, nu in 1:4]
            v = -coeff.a*collect(state.Ψ)-coeff.b*(transpose(D)*nhat)
            grad = vcat(transpose(v),D)
            F = grad-transpose(grad)
            w,ell = coeff.omega^2,coeff.ell
            c,A = ell-w,2ell-w
            ginv = zeros(4,4)
            ginv[1,1] = -A/ell^2
            for i in 1:3
                ginv[1,i+1] = ginv[i+1,1] = -c*nhat[i]/ell^2
                for j in 1:3
                    ginv[i+1,j+1] = (i == j ? 1.0 : 0.0)+(w/ell^2-1)*nhat[i]*nhat[j]
                end
            end
            return ell*ginv*F*ginv
        end
        for rho in (37.0,45.0,55.0,63.0)
            x = point(rho)
            pieces = [deriv(faraday_density,x,mu)[mu,nu] for mu in 1:4, nu in 1:4]
            residual = vec(sum(pieces,dims=1))
            @test maximum(abs,residual) < 5e-7*maximum(abs,pieces)
        end
    end

    @testset "explicit scri limit and radiation" begin
        S = p.Rout2
        x = point(S)
        state,rate,coeff = U(x),Ut(x),C(S)
        f0,f1,f2,f3 = W.pulse_profile_derivatives(ic.dipole,x[1]-S)
        m = (ic.dipole.px,ic.dipole.py,ic.dipole.pz)
        s = W.FourVector(0.0,m[2]*n[3]-m[3]*n[2],m[3]*n[1]-m[1]*n[3],
                         m[1]*n[2]-m[2]*n[1])
        @test coeff.omega == 0.0
        @test all(isfinite,(state[f][nu] for f in 1:5 for nu in 1:4))
        @test state.ψ ≈ (f1/S)*s rtol=5e-14
        @test state.Ψ ≈ (-f2/S+f1/S^2+coeff.ell*f0/S^3)*s rtol=5e-14
        @test rate.Ψ ≈ (-f3/S+f2/S^2+coeff.ell*f1/S^3)*s rtol=5e-14
        @test S*rate.ψ ≈ f2*s rtol=5e-14
        # Independent angular quadrature of |rho F_{τi}|² at scri.
        nodes = [-sqrt(3/5),0.0,sqrt(3/5)]
        weights = [5/9,8/9,5/9]
        power = 0.0
        for (costheta,weight) in zip(nodes,weights), j in 0:7
            phi = 2π*j/8
            sintheta = sqrt(1-costheta^2)
            nhat = (sintheta*cos(phi),sintheta*sin(phi),costheta)
            y = W.FourVector(x[1],(S*v for v in nhat)...)
            news = S*W.∂tau_hyperboloidal_fU(ic,y,coeff).ψ
            power += weight*(2π/8)*sum(news[k]^2 for k in 2:4)
        end
        @test power ≈ W.dipole_scri_flux(ic,x[1],S) rtol=2e-13
        # Approach scri from within, retaining its nonzero radial terms.
        y = W.FourVector(x[1],((S-1e-6)*v for v in n)...)
        near = U(y)
        for f in 1:5
            @test rel(near[f],state[f]) < 2e-6
        end
    end
end
