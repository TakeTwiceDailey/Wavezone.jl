# Electromagnetic diagnostics (MaxwellDiagnosticSpec). The densities are checked against
# E and B computed independently of the stress tensor, and the surface rule
# against an exact charge it must recover -- with a sign and a magnitude it
# could get wrong.

using Random

@testset "Maxwell diagnostics" begin
    W = Wavezone
    rng = Xoshiro(31337)

    @testset "densities are (E²+B²)/2 and (x × (E×B))_z" begin
        for _ in 1:20
            U = W.StateVector(ntuple(_ -> W.FourVector(randn(rng, 4)...), 5)...)
            x = (randn(rng), randn(rng), randn(rng))
            # E = -∇φ - ∂_t A with φ = -A_t and ∂_t A = -Ψ;  B = ∇ × A.
            dA(i) = (U.ψx, U.ψy, U.ψz)[i]          # ∂_i A_μ
            E = [-(-dA(i)[1]) + U.Ψ[i+1] for i in 1:3]
            B = [dA(2)[4]-dA(3)[3], dA(3)[2]-dA(1)[4], dA(1)[3]-dA(2)[2]]
            S = [E[2]*B[3]-E[3]*B[2], E[3]*B[1]-E[1]*B[3], E[1]*B[2]-E[2]*B[1]]
            e, jz = W.cauchy_slice_charge_density(U, x, 0.0)
            @test e ≈ (sum(abs2, E) + sum(abs2, B))/2
            @test jz ≈ x[1]*S[2] - x[2]*S[1]
            T = W.em_stress(W.faraday(U))
            @test [-T[i+1,1] for i in 1:3] ≈ S                 # Poynting
            # Control: the energy is not E² alone.
            @test !(e ≈ sum(abs2, E)/2)
        end
    end

    run(ic; n=41, steps=6, kw...) = W.solve(
        W.WaveProblem(ic; l=100.0, Rout=150.0, tmax=steps*0.3*100.0/(n-1)),
        W.Asymmetric(W.DP52()), W.RK53(); n=n, CFL=0.3, save=false,
        maxwell_diagnostics=W.MaxwellDiagnosticSpec(every=2),
        discrete_seed=false, kw...)   # "t = 0 is the exact field": the surface rule is tested on pointwise data

    # Thresholds below are MEASURED magnitudes (n=41 and 51) with margin, not
    # guesses.
    @testset "an exact charge is recovered on every shell surface" begin
        for q in (1.0, -0.5)
            r = run(W.CoulombIC(q=q); excise=true)
            M = r.maxwell
            @test M !== nothing && length(M.times) >= 3
            # t = 0 is the exact field, so this is the surface rule alone:
            # ∮E·dS = q on EVERY radial surface of shell 1 (measured 8e-8,
            # 2.4e-8 at n=51 -- converging at ~5).
            @test maximum(abs, M.charge[1,:] .- q) < 1e-6*abs(q)
            # Control: the sign and the magnitude are both seen.
            @test maximum(abs, M.charge[1,:] .+ q) > abs(q)
            # Later samples carry the evolution's truncation error next to an
            # excised 1/r² field (charge 6e-4, energy 1.1%; 3e-4 and 0.4%
            # at n=51).
            @test maximum(abs, M.charge .- q) < 3e-3*abs(q)
            @test maximum(abs, M.energy .- M.energy[1]) < 3e-2*M.energy[1]
            # Static and magnetic-field-free: no Poynting flux.
            @test maximum(abs, M.outer_flux) < 1e-12*abs(q)
            @test M.gauge_constraint_l2[1] < 1e-12
            @test issorted(M.surface_radius) && M.surface_radius[end] ≈ 150.0
        end
    end

    @testset "a vacuum pulse carries no charge; energy is accounted for" begin
        r = run(W.MagneticPulseIC(σ=12.0); n=41, steps=20, excise=false)
        M = r.maxwell
        E0 = M.energy[1]
        @test E0 > 0
        # The pulse starts well inside: nothing has reached the boundary.
        @test maximum(abs, M.radiated_energy) < 1e-10*E0
        # Upwind dissipation of the pulse (measured 0.47%; 0.13% at n=51).
        @test abs(M.energy[end] - E0) < 1e-2*E0
        @test M.energy[end] < E0                       # dissipative, never growing
        # Gauss: no charge through any surface (measured 1.5e-6 sqrt(E0)).
        @test maximum(abs, M.charge) < 1e-5*sqrt(E0)
        # Constraint-satisfying data stay so to truncation (measured 4.9e-4).
        @test M.gauge_constraint_l2[1] < 1e-12*sqrt(E0)
        @test maximum(M.gauge_constraint_l2) < 2e-3*sqrt(E0)
    end

    @testset "refusals" begin
        @test_throws Exception run(W.PlaneWaveIC(); excise=false)          # scalar state
        @test_throws Exception W.MagneticPulseIC(outer_bc=W.MaxwellBC(data=true))
    end
end
