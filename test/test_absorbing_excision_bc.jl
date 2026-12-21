# Absorbing (impedance) excision boundary condition, AbsorbingExcisionBC.
#
# The condition of arXiv:2612.12985's Sec. "Absorbing bodies" (Eqs.
# absorbing-scalar, impedance-scalar): in the body's own frame,
#
#     U^-_ξ = -κ U^+_ξ ,   κ = (1-Z)/(1+Z),
#
# with U^±_ξ the null derivatives of the basis built from the body worldtube's
# normal r^μ and the material velocity ξ^μ = (1, v_b + Ω_s ẑ×x_rel). The code
# imposes it by solving for the LAB incoming field (the one the SAT penalizes).
#
# Tested on the boundary algebra rather than through an evolution: the condition
# is pointwise, so checking it pointwise is sharper and covers (Z, Ω_s, v_b,
# geometry) exhaustively. Checked here:
#
#   1. The rebuilt state satisfies the body-frame condition, on MOVING, spinning
#      and nonspinning surfaces, and leaves the lab outgoing and transverse
#      fields (the interior's own data) untouched. The body basis is rebuilt
#      here independently of `body_frame_basis`.
#   2. CONTROL: on a moving body that state does NOT satisfy the old lab-frame
#      impedance s·∇ψ + Z Kψ = 0, so check 1 can tell the conditions apart.
#   3. Static limit: Z = 1, v_b = 0, Ω_s = 0 is exactly U^- = 0 (Sommerfeld).
#   4. Superradiance on a spinning sphere at the origin: the energy flux into
#      the body changes sign at ω = mΩ_s, the helical flux never does.

using Wavezone: AbsorbingExcisionBC, excision_incoming, StateVector, PlaneWaveIC

const SQ2 = sqrt(2.0)
const ETA = (-1.0, 1.0, 1.0, 1.0)

unit(v) = v ./ sqrt(sum(abs2, v))
mdot(a, b) = sum(ETA[i]*a[i]*b[i] for i in 1:4)            # a·b with η

"""Lab null frame and transverse projector for outward normal `sv`, as SAT_line builds it."""
function nullframe(sv)
    s   = [0.0, sv...]
    n_  = [-1.0, 0.0, 0.0, 0.0]
    nup = [ 1.0, 0.0, 0.0, 0.0]
    ℓ   = (n_ .+ s)./SQ2
    k   = (n_ .- s)./SQ2
    ℓup = (nup .+ s)./SQ2
    kup = (nup .- s)./SQ2
    σ = [ (μ==ν ? 1.0 : 0.0) + k[μ]*ℓup[ν] + ℓ[μ]*kup[ν] for μ in 1:4, ν in 1:4 ]
    return (s=s, ℓ=ℓ, k=k, ℓup=ℓup, kup=kup, σ=σ)
end

"""Body-frame null pair (index up), Eqs. WT-normal to WT-basis, written out independently."""
function body_pair(sv, vb, Ωs, xrel)
    vn = sum(sv .* vb); N = sqrt(1 - vn^2)
    r  = [vn, sv...] ./ N
    ξ  = [1.0, vb[1] - Ωs*xrel[2], vb[2] + Ωs*xrel[1], vb[3]]
    ξr = mdot(r, ξ)
    hξ = ξ .- ξr .* r
    u  = hξ ./ sqrt(-mdot(hξ, hξ))
    ξu = -mdot(u, ξ); ξm = sqrt(-mdot(ξ, ξ))
    λp, λm = ξu - ξr, ξu + ξr
    ℓ = sqrt(λm/ξm) .* (u .+ r) ./ SQ2
    k = sqrt(λp/ξm) .* (u .- r) ./ SQ2
    return ℓ, k, ξr
end

function split(fr, ∂ψ)
    Up = sum(fr.kup .* ∂ψ)
    Um = sum(fr.ℓup .* ∂ψ)
    U0 = [ sum(fr.σ[μ,:] .* ∂ψ) for μ in 1:4 ]
    return Up, Um, U0
end

reconstruct(fr, U0, Um, Up) = U0 .- fr.k .* Um .- fr.ℓ .* Up

@testset "Absorbing excision BC in the body frame" begin

    ic = PlaneWaveIC()
    R  = 8.8

    @testset "body-frame condition holds; lab outgoing/transverse untouched" begin
        worst_ctrl = 0.0
        for (c, vb) in (([21.0, 0.0, 0.0], [0.0, 0.5, 0.0]),          # orbit, v = 0.5
                        ([-15.0, 14.7, 0.0], [-0.35, -0.357, 0.0]),
                        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))            # static body
            Ω_orb = sqrt(sum(abs2, vb))/max(sqrt(sum(abs2, c)), 1e-300)
            for dir in (unit([1.0, 0.0, 0.0]), unit([0.6, -0.8, 0.0]), unit([0.3, 0.5, -0.81]),
                        unit([-0.2, 0.9, 0.3]))
                sv   = -dir                     # out of the domain = into the body
                xrel = R .* dir                 # surface point relative to the center
                pt   = c .+ xrel
                fr   = nullframe(sv)
                for Z in (0.5, 1.0, 2.0, 3.7), Ωs in (0.0, Ω_orb, -0.03)
                    ∂ψ_in = [0.37, -0.22, 0.61, 0.13]
                    Up, _, U0 = split(fr, ∂ψ_in)
                    Ub = StateVector(0.44, ∂ψ_in[2], ∂ψ_in[3], ∂ψ_in[4], -∂ψ_in[1])
                    Um, _ = excision_incoming(AbsorbingExcisionBC(Z=Z, Ω=Ωs), ic, fr.ℓup,
                                              [0.0, pt...], Ub, Up, U0, fr.s, Wavezone.Zero,
                                              Tuple(vb), Tuple(xrel))
                    ∂ψ_bc = reconstruct(fr, U0, Um, Up)

                    ℓξ, kξ, ξr = body_pair(sv, vb, Ωs, xrel)
                    @test abs(ξr) < 1e-12                       # ξ is tangent to the worldtube
                    κ = (1 - Z)/(1 + Z)
                    @test abs(sum(ℓξ .* ∂ψ_bc) + κ*sum(kξ .* ∂ψ_bc)) < 1e-12

                    Up2, Um2, U02 = split(fr, ∂ψ_bc)
                    @test Up2 ≈ Up atol=1e-12
                    @test Um2 ≈ Um atol=1e-12
                    @test U02 ≈ U0 atol=1e-12

                    # CONTROL: the old lab-frame impedance s·∇ψ + Z Kψ, K about the origin.
                    if sum(abs2, vb) > 0 && Ωs == Ω_orb
                        s∇ψ = sum(sv .* ∂ψ_bc[2:4])
                        Kψ  = ∂ψ_bc[1] + Ω_orb*(-pt[2]*∂ψ_bc[2] + pt[1]*∂ψ_bc[3])
                        worst_ctrl = max(worst_ctrl, abs(s∇ψ + Z*Kψ)/max(abs(s∇ψ), abs(Kψ)))
                    end
                end
            end
        end
        @test worst_ctrl > 1e-2
    end

    @testset "Z=1 on a static body is exactly U^- = 0 (Sommerfeld outflow)" begin
        fr = nullframe(unit([0.3, -0.7, 0.2]))
        ∂ψ_in = [0.9, 0.2, -0.4, 0.75]
        Up, _, U0 = split(fr, ∂ψ_in)
        Ub = StateVector(0.1, ∂ψ_in[2], ∂ψ_in[3], ∂ψ_in[4], -∂ψ_in[1])
        Um, _ = excision_incoming(AbsorbingExcisionBC(Z=1.0, Ω=0.0), ic, fr.ℓup,
                                  [0.0, 2.0, 3.0, 1.0], Ub, Up, U0, fr.s, Wavezone.Zero,
                                  (0.0, 0.0, 0.0), (2.0, 3.0, 1.0))
        @test abs(Um) < 1e-14
    end

    @testset "spinning sphere: energy flux changes sign at ω = mΩ_s; helical flux does not" begin
        # A sphere centered on the axis, spinning at Ω_s: ξ = K = ∂_t + Ω_s ∂_φ,
        # r = s, |K| = √(1 - Ω_s²ρ²). The absorbing condition (Z = 1) is
        # K ψ/|K| + s·∇ψ = 0. For a real mode ψ = a cos(mφ - ωt),
        # ∂_φψ = -(m/ω)∂_tψ at every instant, so the fluxes into the body are
        #     F_E = -∂_tψ s·∇ψ = a²ω(ω - mΩ_s)/|K|,  F_H = -Kψ s·∇ψ = a²(ω - mΩ_s)²/|K|.
        r, a = 6.0, 1.3
        m, Ω = 2, 0.08
        θ, ϕ = 1.1, 0.7
        pt = r .* [sin(θ)cos(ϕ), sin(θ)sin(ϕ), cos(θ)]
        x, y = pt[1], pt[2]; ρ2 = x^2 + y^2
        Kmag = sqrt(1 - Ω^2*ρ2)
        sv = -pt ./ r                          # into the body (the sphere's interior)
        fr = nullframe(sv)
        flux = Float64[]; hflux = Float64[]
        ωs = [0.02, 0.08, 0.14, 0.16, 0.18, 0.24, 0.40]     # mΩ = 0.16
        for ω in ωs
            ∂tψ = a*ω; ∂φψ = -a*m
            s∇ψ = -(∂tψ + Ω*∂φψ)/Kmag
            ∇ψ  = s∇ψ .* sv .+ (∂φψ/ρ2) .* [-y, x, 0.0]
            ∂ψ  = [∂tψ, ∇ψ...]
            Up, Um_true, U0 = split(fr, ∂ψ)
            Ub = StateVector(a, ∇ψ..., -∂tψ)
            Um, _ = excision_incoming(AbsorbingExcisionBC(Z=1.0, Ω=Ω), ic, fr.ℓup,
                                      [0.0, pt...], Ub, Up, U0, fr.s, Wavezone.Zero,
                                      (0.0, 0.0, 0.0), Tuple(pt))
            @test Um ≈ Um_true atol=1e-12
            ∂ψb = reconstruct(fr, U0, Um, Up)
            s∇ψb = sum(sv .* ∂ψb[2:4])
            Kψ   = ∂ψb[1] + Ω*(-y*∂ψb[2] + x*∂ψb[3])
            push!(flux,  -∂ψb[1]*s∇ψb)
            push!(hflux, -Kψ*s∇ψb)
        end
        for (i, ω) in enumerate(ωs)
            @test flux[i]  ≈ a^2*ω*(ω - m*Ω)/Kmag rtol=1e-10 atol=1e-14
            @test hflux[i] ≈ a^2*(ω - m*Ω)^2/Kmag rtol=1e-10 atol=1e-14
            ω < m*Ω && @test flux[i] < 0        # the body gives energy to the field
            ω > m*Ω && @test flux[i] > 0        # the body absorbs energy
            @test hflux[i] >= -1e-14             # helical charge is always absorbed
        end
        @test any(<(0), flux) && any(>(0), flux)
    end
end
