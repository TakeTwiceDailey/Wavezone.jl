# The electromagnetic boundary family (MaxwellBC). Physical energy outflow
# alone does not validate the full potential boundary system. These checks
# rebuild the boundary state
# D = ∂_β A_μ from the code's U^-_μ and tests the conditions in terms of the
# field strength F built from it -- gauge invariant and independent of the
# characteristic algebra under test -- each with a control that must fail.

using Random

@testset "Maxwell boundary family" begin
    W = Wavezone
    rng = Xoshiro(20261012)
    η = W.FourTensor((a,b) -> a == b ? (a == 1 ? -1.0 : 1.0) : 0.0)
    T4(M) = W.FourTensor((a,b) -> M[a,b])
    randD() = T4(randn(rng, 4, 4))
    function normal()
        v = randn(rng, 3); v ./= sqrt(sum(abs2, v))
        W.FourVector(0.0, v...)
    end
    # Rebuild D from U^+, U^⊥ (the input's) and the assigned U^-.
    function rebuild(D, s, Um)
        ℓ, k, ℓup, kup, σ = W.static_null_basis(s)
        T4([-ℓ[β]*sum(kup[γ]*D[γ,μ] for γ in 1:4) - k[β]*Um[μ] +
            sum(σ[β,γ]*D[γ,μ] for γ in 1:4) for β in 1:4, μ in 1:4])
    end
    F(D) = [D[a,b] - D[b,a] for a in 1:4, b in 1:4]          # F_{αμ} = ∂_α A_μ - ∂_μ A_α
    Um_of(D, s) = (b = W.static_null_basis(s); [sum(b[3][β]*D[β,μ] for β in 1:4) for μ in 1:4])
    Up_of(D, s) = (b = W.static_null_basis(s); [sum(b[4][β]*D[β,μ] for β in 1:4) for μ in 1:4])
    constraint(D, H) = sum(η[a,b]*D[a,b] for a in 1:4, b in 1:4) - H
    # A right-handed tangent frame, p × q = s (the orientation MaxwellBC uses).
    function frame(s)
        n3 = [s[2], s[3], s[4]]
        t = abs(n3[1]) < 0.9 ? [1.0, 0, 0] : [0, 1.0, 0]
        p = t .- (t'n3) .* n3; p ./= sqrt(sum(abs2, p))
        q = [n3[2]*p[3]-n3[3]*p[2], n3[3]*p[1]-n3[1]*p[3], n3[1]*p[2]-n3[2]*p[1]]
        [0.0; p], [0.0; q]
    end
    # W^±_a = √2 F_{aν} k^ν, √2 F_{aν} ℓ^ν: the radiative amplitudes, from F alone.
    function Wpm(D, s)
        ℓ, k, ℓup, kup, σ = W.static_null_basis(s)
        f = F(D); p, q = frame(s)
        w(v, a) = sqrt(2)*sum(a[α]*f[α,ν]*v[ν] for α in 1:4, ν in 1:4)
        [w(kup, p), w(kup, q)], [w(ℓup, p), w(ℓup, q)]
    end
    R(θ) = [cos(θ) -sin(θ); sin(θ) cos(θ)]
    dot4(a, b) = sum(a[i]*b[i] for i in 1:4)
    proj(σ, D) = [sum(σ[a,g]*D[g,m] for g in 1:4) for a in 1:4, m in 1:4]
    # Energy flux through the boundary, -s^i T_{iν} ξ^ν with ξ = ∂_t (the
    # flux OUT of the domain is s^i T_i^t; T_{μν} = F_{μα}F_ν^α - ¼ g F²).
    function outflux(D, s)
        f = F(D); fup = [sum(η[a,c]*η[b,d]*f[c,d] for c in 1:4, d in 1:4) for a in 1:4, b in 1:4]
        F2 = sum(f .* fup)
        T = [sum(f[a,c]*η[c,d]*f[b,d] for c in 1:4, d in 1:4) - η[a,b]*F2/4 for a in 1:4, b in 1:4]
        -sum(s[i]*T[i,1] for i in 2:4)
    end
    params = [(0.0, 0.0, 0.0), (1.0, π, 0.0), (1.0, 0.0, 0.0), (0.6, 0.7, 0.3),
              (0.3, -2.1, -0.8), (-0.5, 1.3, 1.0)]

    @testset "each condition holds on the rebuilt state (κ=$κ, θ=$θ, κg=$κg)" for (κ, θ, κg) in params
        bc = W.MaxwellBC(κ=κ, θ=θ, κg=κg)
        for _ in 1:20
            D = randD(); s = normal(); H = randn(rng)
            Db = rebuild(D, s, W.maxwell_incoming(bc, D, s, H))
            scale = maximum(abs, D)
            ℓ, k, ℓup, kup, σ = W.static_null_basis(s)
            # Outgoing and transverse data untouched.
            @test maximum(abs, Up_of(Db, s) - Up_of(D, s)) < 1e-13*scale
            @test maximum(abs, proj(σ, Db) - proj(σ, D)) < 1e-13*scale
            # Gauge constraint C = ∇·A - H = 0.
            @test abs(constraint(Db, H)) < 1e-13*scale
            # Gauge mode: ℓ^μ U^-_μ = -κg k^μ U^+_μ.
            @test abs(dot4(ℓup, Um_of(Db, s)) + κg*dot4(kup, Up_of(D, s))) < 1e-13*scale
            # Radiation, from F: W^- = κ R(θ) W^+.
            Wp, Wm = Wpm(Db, s)
            @test maximum(abs, Wm - κ*R(θ)*Wp) < 1e-13*scale
            # Controls: the input itself, and a rotation off by 0.3, both fail.
            Wp0, Wm0 = Wpm(D, s)
            @test maximum(abs, Wm0 - κ*R(θ)*Wp0) > 1e-3*scale
            κ != 0 && @test maximum(abs, Wm - κ*R(θ+0.3)*Wp) > 0.1*abs(κ)*sqrt(sum(abs2, Wp))
            @test abs(constraint(D, H)) > 1e-3*scale
        end
    end

    @testset "a state already obeying the family is left unchanged" begin
        for (κ, θ, κg) in params
            bc = W.MaxwellBC(κ=κ, θ=θ, κg=κg)
            D = randD(); s = normal(); H = randn(rng)
            Db = rebuild(D, s, W.maxwell_incoming(bc, D, s, H))
            again = W.maxwell_incoming(bc, Db, s, H)
            @test maximum(abs, collect(again) - Um_of(Db, s)) < 1e-13*maximum(abs, D)
            # Control: a generic state is changed.
            @test maximum(abs, collect(W.maxwell_incoming(bc, D, s, H)) - Um_of(D, s)) > 1e-3
        end
    end

    @testset "classical limits" begin
        for _ in 1:10
            D = randD(); s = normal(); H = randn(rng); p, q = frame(s)
            Etan(Db) = (f = F(Db); [sum(a[α]*f[α,1] for α in 1:4) for a in (p, q)])   # F_{aν} n^ν
            # B = ∇×A: B^k = ½ ε_{ijk} F_{ij}.
            function Btan(Db)
                f = F(Db)
                B = [f[3,4], f[4,2], f[2,3]]
                [sum(a[i+1]*B[i] for i in 1:3) for a in (p, q)]
            end
            cond = rebuild(D, s, W.maxwell_incoming(W.MaxwellBC(κ=1, θ=π), D, s, H))
            magn = rebuild(D, s, W.maxwell_incoming(W.MaxwellBC(κ=1, θ=0), D, s, H))
            @test maximum(abs, Etan(cond)) < 1e-13*maximum(abs, D)
            @test maximum(abs, Btan(magn)) < 1e-13*maximum(abs, D)
            # Controls: each is the OTHER's field, nonzero.
            @test maximum(abs, Btan(cond)) > 1e-3
            @test maximum(abs, Etan(magn)) > 1e-3
        end
    end

    @testset "physical inflow: (κ²-1)|W^+|²/4" begin
        for (κ, θ, κg) in params, _ in 1:5
            D = randD(); s = normal(); H = randn(rng)
            # The identity arXiv:2612.12985's flux law rests on, for ANY state
            # (static boundary, |ξ| = 1): inflow = (|W^-|² - |W^+|²)/4.
            Wp0, Wm0 = Wpm(D, s)
            @test -outflux(D, s) ≈ (sum(abs2, Wm0) - sum(abs2, Wp0))/4 rtol=1e-12
            Db = rebuild(D, s, W.maxwell_incoming(W.MaxwellBC(κ=κ, θ=θ, κg=κg), D, s, H))
            Wp, _ = Wpm(Db, s)
            @test -outflux(Db, s) ≈ (κ^2 - 1)*sum(abs2, Wp)/4 rtol=1e-12 atol=1e-13
        end
    end

    @testset "physical outflow does not imply a component-energy estimate" begin
        # Static flat-boundary counterexample in arXiv:2612.12985. The
        # incoming potential depends on tangential derivatives even when
        # kappa=kappa_g=0. Keep this distinction separate from the physical
        # Maxwell-flux checks above. Code units omit the Gaussian 1/(4pi).
        D = T4([0.0 0.0 0.5 0.0;
                0.0 0.0 0.5 0.0;
                1.0 0.0 0.0 0.0;
                0.0 0.0 0.0 0.0])
        s = W.FourVector(0.0,1.0,0.0,0.0)
        bc = W.MaxwellBC(κ=0.0,κg=0.0)
        Db = rebuild(D,s,W.maxwell_incoming(bc,D,s,0.0))
        @test maximum(abs,Db-D) < 1e-14
        @test abs(constraint(Db,0.0)) < 1e-14
        ell,k,ellup,kup,sigma = W.static_null_basis(s)
        Up,Um = Up_of(Db,s),Um_of(Db,s)
        @test maximum(abs,Up) < 1e-14
        @test Um[3] ≈ inv(sqrt(2.0))
        @test abs(dot4(ellup,Um)) < 1e-14
        Wp,Wm = Wpm(Db,s)
        @test maximum(abs,Wm) < 1e-14
        @test outflux(Db,s) ≈ 0.25
        @test (sum(abs2,Up)-sum(abs2,Um))/2 ≈ -0.25
    end

    @testset "a pure-gauge state stays pure gauge for every member" begin
        for (κ, θ, κg) in params, _ in 1:5
            M = randn(rng, 4, 4); D = T4(M + M')          # ∂_β∂_μ χ: symmetric, F = 0
            s = normal(); H = constraint(D, 0.0)           # and C = 0
            Db = rebuild(D, s, W.maxwell_incoming(W.MaxwellBC(κ=κ, θ=θ, κg=κg), D, s, H))
            @test maximum(abs, F(Db)) < 1e-13*maximum(abs, D)
            # The gauge slot DID change (κg is imposed), so the zero above is
            # not just the input passing through.
            κg != 0 && @test maximum(abs, Db - D) > 1e-3
        end
        # Control: putting the gauge condition in the constraint slot (a swap
        # the F-test must see) breaks F = 0.
        M = randn(rng, 4, 4); D = T4(M + M'); s = normal(); H = constraint(D, 0.0)
        ℓ, k, ℓup, kup, σ = W.static_null_basis(s)
        Um = collect(W.maxwell_incoming(W.MaxwellBC(κg=0.5), D, s, H))
        ℓUm = dot4(ℓup, Um); kUm = dot4(kup, Um)
        swapped = Um .+ (collect(-k)*(kUm - ℓUm) .+ collect(-ℓ)*(ℓUm - kUm))  # exchange the two slots
        @test maximum(abs, F(rebuild(D, s, W.FourVector(swapped...)))) > 1e-3
    end

    @testset "parameters outside the supported reflection range are refused" begin
        @test_throws Exception W.MaxwellBC(κ=1.2)
        @test_throws Exception W.MaxwellBC(κg=-1.5)
    end
end
