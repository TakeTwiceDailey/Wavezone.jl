# The exact outgoing electric dipole in Lorenz gauge (PotentialDipolePulseIC). It is the reference for the EM
# convergence ladders, so it is checked against finite differences of itself,
# and its closed-form flux against an independent quadrature of E × B.

@testset "exact electromagnetic dipole" begin
    W = Wavezone
    ic = W.PotentialDipolePulseIC(r0=40.0, width=25.0, direction=(1.0, -2.0, 0.5))
    δ = 1e-4
    e(μ) = W.FourVector(ntuple(ν -> ν == μ ? δ : 0.0, 4)...)
    D(f, x, μ) = (f(x + e(μ)) - f(x - e(μ)))/(2δ)
    rel(a, b) = maximum(abs, a - b)/max(maximum(abs, b), 1e-300)
    # Inside the support (retarded time within r0 ± width), off every axis.
    pts = [W.FourVector(0.0, 12.0, -20.0, 9.0), W.FourVector(5.0, -30.0, 8.0, 21.0),
           W.FourVector(11.3, 17.0, 25.0, -33.0)]

    @testset "solves the Lorenz-gauge system" begin
        for x in pts
            U = W.fU(ic, x); Ut = W.∂tfU(ic, x)
            @test maximum(abs, U.Ψ) > 1e-6                         # inside the support
            Ufd = D(y -> W.fU(ic, y), x, 1)
            for f in 1:5
                @test rel(Ut[f], Ufd[f]) < 1e-6
            end
            @test rel(U.ψx, D(y -> W.fU(ic, y).ψ, x, 2)) < 1e-6
            @test rel(U.ψy, D(y -> W.fU(ic, y).ψ, x, 3)) < 1e-6
            @test rel(U.ψz, D(y -> W.fU(ic, y).ψ, x, 4)) < 1e-6
            @test Ut.ψ ≈ -U.Ψ
            # □A_μ = 0, i.e. ∂_t Ψ_μ = -∂_i ψ_{iμ} (no source; C = 0, so the
            # default damping adds nothing).
            divψ = D(y -> W.fU(ic, y).ψx, x, 2) + D(y -> W.fU(ic, y).ψy, x, 3) +
                   D(y -> W.fU(ic, y).ψz, x, 4)
            @test rel(Ut.Ψ, -divψ) < 1e-5
            @test abs(W.gauge_constraint(U, 0.0)) < 1e-12*maximum(abs, U.Ψ)
            # A_t is the scalar dipole, component for component.
            S = W.fU(ic.dipole, x)
            @test [U[f][1] for f in 1:5] ≈ [S[f] for f in 1:5]
            # The spatial components are parallel to p̂ in every slot.
            p = (ic.dipole.px, ic.dipole.py, ic.dipole.pz)
            for f in 1:5
                v = U[f][2:4]
                @test maximum(abs, v .- (v'collect(p)) .* collect(p)) < 1e-12*maximum(abs, U.Ψ)
            end
        end
        # Control: the plain scalar dipole in every component is NOT a Lorenz
        # potential, so the constraint check above can fail.
        S = W.fU(ic.dipole, pts[1])
        Ufake = W.StateVector(ntuple(f -> W.FourVector(S[f], S[f], S[f], S[f]), 5)...)
        @test abs(W.gauge_constraint(Ufake, 0.0)) > 1e-3*abs(S.Ψ)
    end

    @testset "the flux formula against a quadrature of E × B" begin
        # Gauss-Legendre in cos θ times the trapezoid in φ: exact for the
        # degree-2 angular dependence of the Poynting flux.
        nodes = [-0.906179845938664, -0.538469310105683, 0.0, 0.538469310105683, 0.906179845938664]
        wts   = [0.236926885056189, 0.478628670499366, 0.568888888888889, 0.478628670499366, 0.236926885056189]
        for (t, R) in ((0.0, 30.0), (4.0, 55.0), (20.0, 70.0))
            P = 0.0
            for (c, wc) in zip(nodes, wts), k in 0:15
                φ = 2π*k/16; s = sqrt(1 - c^2)
                n = (s*cos(φ), s*sin(φ), c)
                U = W.fU(ic, W.FourVector(t, R*n[1], R*n[2], R*n[3]))
                T = W.em_stress(W.faraday(U))
                P += wc*(2π/16)*R^2*(-(T[2,1]*n[1] + T[3,1]*n[2] + T[4,1]*n[3]))
            end
            Pe = W.dipole_flux(ic, t, R)
            @test abs(Pe) > 1e-8
            @test P ≈ Pe rtol=1e-10
        end
        # Far zone: Larmor, |p̈|²/(6π) with p = 4π p̂ f.
        far = W.PotentialDipolePulseIC(r0=40.0, width=25.0)
        R = 1e9; t = R - 40.0 + 7.0
        f2 = W.pulse_profile_derivatives(far.dipole, t - R)[3]
        @test W.dipole_flux(far, t, R) ≈ (4π)^2*f2^2/(6π) rtol=1e-5
    end

    @testset "the diagnostics measure the exact flux" begin
        # The pulse straddles the outer sphere at t = 0, so the first sample
        # (exact data) tests the surface rule on a radiating field.
        # shape = 4: the shape = 1 bump's endpoint lobes are unresolved at
        # n = 41 (9% L2 after four steps, the scalar dipole alike).
        rad = W.PotentialDipolePulseIC(r0=110.0, width=25.0, shape=4.0, direction=(1.0, -2.0, 0.5))
        r = W.solve(W.WaveProblem(rad; l=100.0, Rout=120.0, tmax=4*0.3*100.0/40),
                    W.Asymmetric(W.DP52()), W.RK53(); n=41, CFL=0.3, save=false,
                    excise=false, maxwell_diagnostics=W.MaxwellDiagnosticSpec(every=1),
                    discrete_seed=false)   # the first sample tests the surface rule on exact data
        M = r.maxwell
        Pe = [W.dipole_flux(rad, t, 120.0) for t in M.times]
        @test abs(Pe[1]) > 1e-6
        # Measured: t = 0 (the surface rule alone) 7.9e-8, 2.4e-8, 9.4e-9 at
        # n = 41, 51, 61; along the evolution 7.1e-4, 2.8e-4, 1.3e-4.
        @test abs(M.outer_flux[1] - Pe[1]) < 1e-6*abs(Pe[1])
        @test maximum(abs, M.outer_flux .- Pe) < 2e-3*maximum(abs, Pe)
        # Control: the flux at a different radius is a different number.
        @test abs(M.outer_flux[1] - W.dipole_flux(rad, 0.0, 100.0)) > 1e-2*abs(Pe[1])
        @test r.final_L2_error < 1e-2
    end
end
