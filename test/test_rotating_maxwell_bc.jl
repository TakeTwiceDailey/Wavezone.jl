# RotatingMaxwellBC (src/core/maxwell_boundary.jl): the electromagnetic BC
# family on a moving worldtube, in the basis of the helical Killing vector
# K = ∂_t + Ω∂_φ. The gates identify the condition, not just its sign:
#
# - it reduces to the validated static family (`maxwell_incoming`) at Ω = 0;
# - after the lab-frame solve, the gradient satisfies the K-frame condition;
# - on a corotating sphere the helical Poynting flux is arXiv:2612.12985's
#   (|K|/16π)(κ²-1)|W⁺|², to roundoff -- with the control that the static-frame
#   condition on the same moving sphere violates it.

using Test, Wavezone, LinearAlgebra, Random

const WR = Wavezone

@testset "RotatingMaxwellBC" begin
    Random.seed!(7)
    V(a...) = WR.FourVector(a...)
    randD() = WR.FourTensor((β,μ) -> randn())
    unit(v) = v ./ norm(v)
    ic0 = WR.ZeroPotentialIC(γ0=0.0)
    η = Diagonal([-1.0,1,1,1])

    @testset "static limit" begin
        s3 = unit(randn(3)); s = V(0.0, s3...)
        Bs = WR.static_null_basis(s); Bm = WR.worldtube_null_basis(s, V(1.0,0,0,0))
        @test all(maximum(abs, Bs[i] - Bm[i]) == 0 for i in 1:5)
        err = 0.0; ctrl = 0.0
        for _ in 1:5
            vt = randn(3); vt -= dot(vt,s3)*s3; v = V(0.0, vt...); θ = 2π*rand()
            err  = max(err,  maximum(abs, WR._rotate_tangent(v,s,θ) - WR._rotate_tangent_moving(v,V(1.0,0,0,0),s,θ)))
            ctrl = max(ctrl, maximum(abs, WR._rotate_tangent(v,s,θ) - WR._rotate_tangent_moving(v,V(1.0,0,0,0),s,-θ)))
        end
        @test err < 1e-14
        @test ctrl > 1e-2                       # CONTROL: the opposite orientation
        for (κ,θ,κg) in ((0.0,π,0.0),(0.6,0.7,0.3),(1.0,π,0.0))
            D = randD()
            a = WR.maxwell_incoming(WR.MaxwellBC(κ=κ,θ=θ,κg=κg), D, s, 0.0)
            b = WR.rotating_maxwell_incoming(WR.RotatingMaxwellBC(κ=κ,θ=θ,κg=κg,Ω=0.0), ic0, D, s,
                                             (0.0,0.0,0.0), (3.0,1.0,2.0), 0.0, (3.0,1.0,2.0))[1]
            @test maximum(abs, a - b) < 1e-13
        end
    end

    @testset "corotating sphere: imposed, and the helical flux law" begin
        Ω = 0.022; zA = (21.0, 0.0, 0.0); R = 8.8
        vb = (-Ω*zA[2], Ω*zA[1], 0.0)
        function helical_flux(D, x, s3)
            F = [D[a,b] - D[b,a] for a in 1:4, b in 1:4]
            F2 = sum(F .* (η*F*η))
            T = (F*η*F' .- 0.25*η*F2) ./ (4π)          # T_{μν}
            sv = dot(s3, vb); N = sqrt(1 - sv^2)
            rdn = [-sv, s3...]/N
            return (η*rdn)' * T * [1.0, -Ω*x[2], Ω*x[1], 0.0]
        end
        # Impose `bc` on random gradients; return the K-frame residual and the
        # flux-law mismatch relative to the largest predicted flux.
        function run_bc(bcΩ, κ)
            res = 0.0; mism = 0.0; scale = 0.0
            for _ in 1:6
                dir = unit(randn(3)); x = zA .+ R .* dir; s3 = -dir; s = V(0.0, s3...)
                bc = WR.RotatingMaxwellBC(κ=κ, θ=π, κg=0.0, Ω=bcΩ)
                D = randD()
                xrel = x .- zA
                UmBC, ℓL, kL, ℓLup, _, _ = WR.rotating_maxwell_incoming(bc, ic0, D, s, vb, x, 0.0, xrel)
                δ = UmBC - (WR.@einsum ℓLup[β]*D[β,μ])
                Dn = D + WR.FourTensor((β,μ) -> -kL[β]*δ[μ])
                sv = dot(s3,vb); N = sqrt(1-sv^2); rup = V(sv/N, (s3./N)...)
                # the body frame: center velocity plus spin bcΩ about the center
                Bbc = WR.worldtube_null_basis(rup, V(1.0, vb[1] - bcΩ*xrel[2], vb[2] + bcΩ*xrel[1], 0.0))
                res = max(res, maximum(abs, WR._rotating_residual(bc, Dn, Bbc, 0.0)))
                _,_,_,kup,σ,_,_ = WR.worldtube_null_basis(rup, V(1.0, -Ω*x[2], Ω*x[1], 0.0))
                Up = WR.@einsum kup[β]*Dn[β,μ]; U0 = WR.@einsum σ[α,β]*Dn[β,μ]
                Y = (WR.@einsum U0[α,ν]*kup[ν]) - (WR.@einsum σ[α,μ]*Up[μ])
                Yup = WR._lower(Y)
                # |K|/16π |W⁺|²: the flux's natural size, nonzero even when κ = 1 makes it vanish.
                W2 = sqrt(1 - Ω^2*(x[1]^2+x[2]^2))/(16π)*2*(WR.@einsum Y[a]*Yup[a])
                pred = (κ^2-1)*W2
                mism = max(mism, abs(helical_flux(Dn, x, s3) - pred))
                scale = max(scale, abs(W2))
            end
            return res, mism/scale
        end
        for κ in (0.0, 0.5, 1.0)
            res, rel = run_bc(Ω, κ)
            _, ctrl = run_bc(0.0, κ)          # CONTROL: the nonspinning frame obeys no helical flux law
            @test res < 1e-13
            @test rel < 1e-12
            @test ctrl > 1e-2
        end
    end
end
