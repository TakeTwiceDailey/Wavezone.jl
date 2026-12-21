# The co-moving interface penalty (SAT_interface_flux_form): the flux form's
# characteristic coupling at a face of a block moving with shift β = v_b.
#
#   1. At rest it is the static penalty SAT_interface applies.
#   2. Moving: the penalized state keeps side 1's outgoing w^+ and transverse
#      ψ_T, and takes w^- from side 2 -- it acts on the incoming field only.
#   3. CONTROL: the lab-frame penalty (the static one, applied on a moving face)
#      also acts through w^- alone, but sets it to a different value -- the
#      tangential-shift terms of side 2 are missing -- so check 2 can fail.

using Wavezone
const WI = Wavezone

@testset "co-moving interface penalty (flux form)" begin
    unitv(v) = v ./ sqrt(sum(abs2, v))
    rnd() = WI.StateVector(randn(), randn(), randn(), randn(), randn())
    γ2 = WI.DEFAULT_CON_DAMP
    function fields(U, s, β)
        ψ = [U.ψx, U.ψy, U.ψz]; Ψ̃ = U.Ψ - γ2*U.ψ
        ψs = sum(s .* ψ); ψT = ψ .- ψs .* s; βs = sum(s .* β); βT = sum(β .* ψT)
        (wp = ψs + Ψ̃ - βT/(1 - βs), wm = ψs - Ψ̃ + βT/(1 + βs), ψT = ψT)
    end
    # The state the penalty relaxes toward, at unit rate: U1 + SAT/ε.
    target(U1, sat, ε) = WI.StateVector(U1.ψ, U1.ψx + sat[2]/ε, U1.ψy + sat[3]/ε,
                                        U1.ψz + sat[4]/ε, U1.Ψ + sat[5]/ε)
    ε = 1.7
    worst_ctrl = 0.0
    for trial in 1:20
        s = unitv(randn(3)); v = 0.6 .* unitv(randn(3))
        U1, U2 = rnd(), rnd()
        S = WI.ThreeVector(s...)

        # 1. at rest: the static branch of SAT_interface (covector = s, magnitude 1)
        z = WI.ThreeVector(0.0, 0.0, 0.0)
        a = WI.SAT_interface_flux_form(U1, U2, S, z, γ2, ε)
        params = WI.Params(n=11, l=1.0, tmax=1.0)
        sc = ε/(WI.tau_sat(WI.DP52())/(params.h*WI.H_table(WI.DP52())[1]))
        b = WI.SAT_interface(WI.DP52(), U1, U2, S, params, z, γ2) .* sc
        @test maximum(abs.(a .- b)) < 1e-12

        # 2. moving: only w^- changes, and it becomes side 2's
        V = WI.ThreeVector(v...)
        sat = WI.SAT_interface_flux_form(U1, U2, S, V, γ2, ε)
        f1 = fields(U1, s, v); fT = fields(target(U1, sat, ε), s, v); f2 = fields(U2, s, v)
        @test abs(fT.wp - f1.wp) < 1e-12
        @test maximum(abs.(fT.ψT .- f1.ψT)) < 1e-12
        @test abs(fT.wm - f2.wm) < 1e-12

        # 3. control: the static (lab) penalty on the same moving face
        satL = WI.SAT_interface_flux_form(U1, U2, S, z, γ2, ε)
        fL = fields(target(U1, satL, ε), s, v)
        worst_ctrl = max(worst_ctrl, abs(fL.wm - f2.wm))
    end
    @test worst_ctrl > 1e-2
end
