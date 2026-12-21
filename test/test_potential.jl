# The electromagnetic 4-potential system.
#
# Two kinds of check. The analytic ones verify the exact solution against
# finite differences of itself -- the evolution tests below use it as their
# reference, so an error in a hand-derived derivative would otherwise be
# invisible except as a mysterious convergence floor. The evolution ones are
# the representation gate: four decoupled scalars carried as A_μ must
# reproduce the scalar code's own evolutions to roundoff.

@testset "4-potential system" begin
    W = Wavezone

    gauge = W.PlaneWaveGauge(Amp=0.8, kx=2/250, ky=-1/250, kz=3/250, ω=5/250)
    ic = W.PotentialPlaneWaveIC(Amp=1.1, kx=3/250, ky=-2/250, kz=1/250,
                                polarization=(0.0, 1.0, 2.0, 1.0), gauge=gauge)
    pts = [W.FourVector(0.37, 11.0, -7.5, 3.2), W.FourVector(2.9, -40.0, 18.0, 25.0),
           W.FourVector(-1.3, 5.5, 33.0, -12.0)]
    δ = 1e-4
    e(μ) = W.FourVector(ntuple(ν -> ν == μ ? δ : 0.0, 4)...)
    # Central difference of a state- or scalar-valued function along axis μ.
    D(f, x, μ) = (f(x + e(μ)) - f(x - e(μ)))/(2δ)
    rel(a, b) = maximum(abs, a - b)/max(maximum(abs, b), 1e-300)

    @testset "the exact solution is exact" begin
        for x in pts
            U  = W.fU(ic, x)
            Ut = W.∂tfU(ic, x)
            Ufd = D(y -> W.fU(ic, y), x, 1)
            # ∂tfU is the time derivative of fU, slot by slot.
            for f in 1:5
                @test rel(Ut[f], Ufd[f]) < 1e-6
            end
            # Definitions of the reduction variables: ψ_i = ∂_i A, Ψ = -∂_t A.
            @test rel(U.ψx, D(y -> W.fU(ic, y).ψ, x, 2)) < 1e-6
            @test rel(U.ψy, D(y -> W.fU(ic, y).ψ, x, 3)) < 1e-6
            @test rel(U.ψz, D(y -> W.fU(ic, y).ψ, x, 4)) < 1e-6
            @test Ut.ψ ≈ -U.Ψ
            # The evolution equation ∂_t Ψ_μ = -∂_i ψ^i_μ + ∂_μ H.
            divψ = D(y -> W.fU(ic, y).ψx, x, 2) + D(y -> W.fU(ic, y).ψy, x, 3) +
                   D(y -> W.fU(ic, y).ψz, x, 4)
            # (C = 0 here, so the default damping adds nothing.)
            @test rel(Ut.Ψ, -divψ + W.add_gauge_source(W.gauge_source(ic),
                      zero(W.PotentialState), U, x).Ψ) < 1e-6
            @test rel(Ut.Ψ, -divψ + W.gauge_gradient(gauge, x)) < 1e-6
            # The gauge source's own gradient, and the gauge constraint
            # C = ∇^μA_μ - H = Ψ_t + ψ_{x,x} + ψ_{y,y} + ψ_{z,z} - H.
            Hgrad = W.FourVector(ntuple(μ -> D(y -> W.gauge_value(gauge, y), x, μ), 4)...)
            @test rel(W.gauge_gradient(gauge, x), Hgrad) < 1e-6
            C = U.Ψ[1] + U.ψx[2] + U.ψy[3] + U.ψz[4] - W.gauge_value(gauge, x)
            @test abs(C) < 1e-12*maximum(abs, U.Ψ)
        end
        # The source is actually nonzero here, or the tests above prove nothing
        # about it.
        @test maximum(abs, W.gauge_gradient(gauge, pts[1])) > 1e-4
        # Damped by default, around the given source.
        @test W.gauge_source(ic) isa W.DampedGauge
        @test W.gauge_source(ic).source === gauge
        @test W.gauge_source(ic).γ0 == W.DEFAULT_GAUGE_DAMPING
        @test W.gauge_source(W.PotentialPlaneWaveIC(gauge=gauge, γ0=0)) === gauge
        @test W.state_type(ic) === W.PotentialState
    end

    @testset "gauge-constraint damping" begin
        γ0 = 0.05
        mode = W.GaugeConstraintModeIC(Amp=0.9, kx=3/250, ky=-2/250, kz=1/250, γ0=γ0)
        g = W.gauge_source(mode)
        @test g isa W.DampedGauge{W.LorenzGauge}
        for x in pts
            U  = W.fU(mode, x)
            Ut = W.∂tfU(mode, x)
            Ufd = D(y -> W.fU(mode, y), x, 1)
            for f in 1:5
                @test rel(Ut[f], Ufd[f]) < 1e-6
            end
            @test rel(U.ψx, D(y -> W.fU(mode, y).ψ, x, 2)) < 1e-6
            @test rel(U.ψz, D(y -> W.fU(mode, y).ψ, x, 4)) < 1e-6
            @test Ut.ψ ≈ -U.Ψ
            # The DAMPED evolution equation, with the damping supplied by the
            # code's own add_gauge_source: ∂_t Ψ_μ = -∂_i ψ^i_μ + (-γ0 C, 0,0,0).
            divψ = D(y -> W.fU(mode, y).ψx, x, 2) + D(y -> W.fU(mode, y).ψy, x, 3) +
                   D(y -> W.fU(mode, y).ψz, x, 4)
            rhs = W.add_gauge_source(g, zero(W.PotentialState), U, x)
            @test rel(Ut.Ψ, -divψ + rhs.Ψ) < 1e-6
            # ... which the undamped equation does NOT satisfy, so the check
            # above is sensitive to the damping term.
            @test rel(Ut.Ψ, -divψ) > 1e-3
            # The constraint is violated (C = -∂_t A_t) and is what was damped.
            C = W.gauge_constraint(U, 0.0)
            @test C ≈ -Ut.ψ[1]
            @test abs(C) > 1e-5
            @test rhs.Ψ ≈ W.FourVector(-γ0*C, 0, 0, 0)
            @test iszero(rhs.ψ) && iszero(rhs.ψx) && iszero(rhs.ψy) && iszero(rhs.ψz)
        end
        # The damping composes with a nonzero source: H and ∂H forward.
        dg = W.DampedGauge(gauge; γ0=γ0)
        U = W.fU(ic, pts[1])
        both = W.add_gauge_source(dg, zero(W.PotentialState), U, pts[1])
        only = W.add_gauge_source(gauge, zero(W.PotentialState), U, pts[1])
        Cic = W.gauge_constraint(U, W.gauge_value(gauge, pts[1]))
        @test both.Ψ ≈ only.Ψ + W.FourVector(-γ0*Cic, 0, 0, 0)
        # The plane wave (C = 0) stays an exact solution in the damped gauge,
        # carrying the same pure-gauge part.
        dic = W.PotentialPlaneWaveIC(Amp=1.1, kx=3/250, ky=-2/250, kz=1/250,
                                     polarization=(0.0, 1.0, 2.0, 1.0), gauge=dg)
        for x in pts
            @test W.fU(dic, x) == W.fU(ic, x)
            Ut = W.∂tfU(dic, x); U = W.fU(dic, x)
            divψ = D(y -> W.fU(dic, y).ψx, x, 2) + D(y -> W.fU(dic, y).ψy, x, 3) +
                   D(y -> W.fU(dic, y).ψz, x, 4)
            @test rel(Ut.Ψ, -divψ + W.add_gauge_source(dg, zero(W.PotentialState), U, x).Ψ) < 1e-6
        end
        @test_throws Exception W.DampedGauge(W.LorenzGauge(); γ0=-0.1)
        @test_throws Exception W.DampedGauge(dg; γ0=0.1)
        # Overdamped (the default γ0 = 1 here) and critical modes are exact too.
        for m in (W.GaugeConstraintModeIC(), W.GaugeConstraintModeIC(kx=1e-4, ky=0.0, kz=0.0, γ0=1.0),
                  W.GaugeConstraintModeIC(kx=0.5/(2π), ky=0.0, kz=0.0, γ0=1.0))   # |K| = γ0/2
            @test W.gauge_source(m).γ0 == m.γ0
            for x in pts
                U = W.fU(m, x); Ut = W.∂tfU(m, x)
                for f in 1:5
                    @test rel(Ut[f], D(y -> W.fU(m, y), x, 1)[f]) < 1e-6
                end
                divψ = D(y -> W.fU(m, y).ψx, x, 2) + D(y -> W.fU(m, y).ψy, x, 3) +
                       D(y -> W.fU(m, y).ψz, x, 4)
                @test rel(Ut.Ψ, -divψ + W.add_gauge_source(W.gauge_source(m),
                          zero(W.PotentialState), U, x).Ψ) < 1e-6
            end
        end
        @test W.GaugeConstraintModeIC().γ0 == W.DEFAULT_GAUGE_DAMPING
    end

    @testset "a polarization that violates the Lorenz condition is refused" begin
        @test_throws Exception W.PotentialPlaneWaveIC(polarization=(0.0, 1.0, 1.0, 1.0))
    end

    @testset "four independent scalars reproduce the scalar evolutions" begin
        pw(A,kx,ky,kz) = W.PlaneWaveIC(; Amp=A, k0x=kx, k0y=ky, k0z=kz)
        parts = (pw(1.0, 3/250, 3/250, 3/250), pw(0.7, -2/250, 4/250, 1/250),
                 pw(1.3, 5/250, -1/250, 2/250), pw(0.4, 1/250, 2/250, -6/250))
        run(ic) = W.solve(W.WaveProblem(ic; l=100.0, Rout=150.0, tmax=3*0.3*100/31),
                          W.Asymmetric(W.DP52()), W.RK53(); n=32, CFL=0.3,
                          save=false, excise=false, return_state=true)
        em = run(W.FourScalarIC(parts...))
        @test eltype(em.state.U) === W.PotentialState
        scalars = map(run, parts)
        worst = 0.0; control = Inf
        for μ in 1:4, reg in (:U, :O)
            S = scalars[μ].state[reg]; E = em.state[reg]
            Sw = scalars[mod1(μ+1, 4)].state[reg]
            scale = maximum(abs(S[i][f]) for i in eachindex(S) for f in 1:5)
            worst = max(worst, maximum(abs(S[i][f] - E[i][f][μ])
                                       for i in eachindex(S) for f in 1:5)/scale)
            control = min(control, maximum(abs(Sw[i][f] - E[i][f][μ])
                                           for i in eachindex(S) for f in 1:5)/scale)
        end
        # Roundoff, not tolerance: the residual is muladd fusion varying with
        # inlining context.
        @test worst < 1e-12
        # The same comparison against the wrong component must fail, or it
        # could not have detected an index error.
        @test control > 1e-2
    end
end
