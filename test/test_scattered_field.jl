# The scattered-field formulation (src/ic/scattering_incident.jl,
# src/ic/binary_scattering.jl; arXiv:2612.12985 Sec. "Incident waves").
#
# The evolved field is ψ_s = ψ - ψ_inc, with ψ_inc an analytic, everywhere
# regular free solution entering only as boundary data on the bodies.
# Checked here, each with a control that shows the check can fail:
#
#   1. The profile's 4th and 5th derivatives (new) against differences of the
#      lower ones, and agreement with the existing first four.
#   2. The incident waves: they solve the wave equation, their returned
#      gradients and Ψ are those of their own field, the closed-form and
#      quadrature branches agree, the EM dipoles are Lorenz and dual to each
#      other, and the scalar dipole's incoming half is the advanced dipole.
#   3. The boundary algebra: after the scalar and EM solves, the TOTAL field
#      ∂(ψ_s + ψ_inc) satisfies the absorbing condition. CONTROLS: without
#      the incident, and with the manufactured-solution sign (`data = true`),
#      it does not.
#   4. The scattering IC's traits, and the initial-data check that the
#      incident is not yet on the bodies.
#   5. A full run: the total field evolved from initial data
#      (`formulation = :total`) equals the incident plus the scattered field.

using Test, Wavezone, LinearAlgebra, Random
using Wavezone: SVector          # StaticArrays is not a test dependency
const WS = Wavezone

flatstate(U) = collect(Float64, Iterators.flatten((U.ψ, U.ψx, U.ψy, U.ψz, U.Ψ)))

@testset "Scattered-field formulation" begin
    Random.seed!(11)
    pulse = WS.IncomingMultipolePulseIC(center=300.0, width=120.0, frequency=0.03)
    tone  = WS.IncomingMultipoleToneBurstIC(center=400.0, plateau_width=100.0, ramp_width=150.0, frequency=0.03)
    poly  = WS.PolynomialPulseIC(center=300.0, halfwidth=120.0, order=10, frequency=0.03)
    polyp = WS.PolynomialPulseIC(center=300.0, halfwidth=120.0, order=10, frequency=0.03, envelope=:Fprime)

    @testset "profile derivatives through fifth order" begin
        for prof in (pulse, tone, poly, polyp)
            lo, hi = WS.incoming_profile_support(prof)
            worst = 0.0; agree = 0.0
            for v in range(lo + 0.05*(hi-lo), hi - 0.05*(hi-lo), length=41)
                d = 1e-3
                fp = WS._envelope_derivatives5(prof, v+d); fm = WS._envelope_derivatives5(prof, v-d)
                f  = WS._envelope_derivatives5(prof, v)
                old = WS._incoming_envelope_derivatives(prof, v)
                scale = maximum(abs, f)
                agree = max(agree, maximum(abs, f[1:4] .- old)/scale)
                for k in 1:5
                    # f' from differences of f is limited by f's own roundoff: for an
                    # envelope on f', f ≈ C ≫ f' near the trailing edge.
                    sc = k == 1 ? maximum(abs, f) : maximum(abs, f[2:6])
                    worst = max(worst, abs((fp[k]-fm[k])/(2d) - f[k+1])/(sc + 1e-300))
                end
            end
            @test agree < 1e-13
            @test worst < 1e-6
        end
        # CONTROL: the derivative check fails for a deliberately shifted derivative.
        f = WS._envelope_derivatives5(pulse, 300.0); fp = WS._envelope_derivatives5(pulse, 300.001)
        @test abs((fp[4]-f[4])/1e-3 - f[4]) > 1e-3*maximum(abs, f[2:6])
    end

    incs = (WS.RegularScalarDipole(pulse),
            WS.RegularHertzDipole(pulse; parity=:electric),
            WS.RegularHertzDipole(pulse; parity=:magnetic),
            WS.RegularScalarDipole(tone),
            WS.RegularScalarDipole(poly),
            WS.RegularHertzDipole(poly; parity=:magnetic),
            WS.RegularScalarDipole(polyp),
            WS.RegularHertzDipole(polyp; parity=:electric))
    # Points straddle the switch radius (15 for this pulse), the center, and
    # the far field; times put both halves of the pulse in play.
    pts = ((250.0, (3.0, -4.0, 5.0)), (260.0, (0.3, 0.2, -0.1)), (300.0, (20.0, 10.0, 3.0)),
           (320.0, (-40.0, 25.0, 12.0)), (330.0, (0.0, 0.0, 0.0)), (300.0, (14.9, 0.5, 0.3)),
           (300.0, (15.1, 0.5, 0.3)), (420.0, (0.0, 30.0, -8.0)))

    @testset "incident waves are regular free solutions" begin
        for inc in incs
            fld(t, x) = flatstate(WS.incident_fU(inc, SVector(t, x...)))[1:(inc isa WS.RegularHertzDipole ? 4 : 1)]
            wnum = 0.0; wden = 0.0; gres = 0.0
            for (t, X) in pts
                U = WS.incident_fU(inc, SVector(t, X...))
                @test all(isfinite, flatstate(U))
                sc = maximum(abs, flatstate(U))
                h = 1e-3
                dx = (fld(t, X .+ (h,0,0)) - fld(t, X .- (h,0,0)))/(2h)
                dy = (fld(t, X .+ (0,h,0)) - fld(t, X .- (0,h,0)))/(2h)
                dz = (fld(t, X .+ (0,0,h)) - fld(t, X .- (0,0,h)))/(2h)
                dt = (fld(t+h, X) - fld(t-h, X))/(2h)
                gres = max(gres, maximum(abs, vcat(dx - collect(U.ψx), dy - collect(U.ψy),
                                                   dz - collect(U.ψz), dt + collect(U.Ψ)))/sc)
                # □ψ = 0 component by component, against the size of the second derivatives.
                hh = 0.05
                d2(g) = (-g(2hh) + 16g(hh) - 30g(0.0) + 16g(-hh) - g(-2hh))/(12hh^2)
                ftt = d2(s -> fld(t+s, X))
                lap = d2(s -> fld(t, X .+ (s,0,0))) + d2(s -> fld(t, X .+ (0,s,0))) + d2(s -> fld(t, X .+ (0,0,s)))
                wnum = max(wnum, maximum(abs, ftt - lap))
                wden = max(wden, maximum(abs, ftt) + maximum(abs, lap))
            end
            @test gres < 1e-8
            @test wnum < 1e-7*wden
        end
        # CONTROL: a field that is not a solution fails the same residual.
        notsol(t, x) = [sin(0.05*t)*x[1]^2]
        hh = 0.05; t, X = 250.0, (3.0, -4.0, 5.0)
        d2(g) = (-g(2hh) + 16g(hh) - 30g(0.0) + 16g(-hh) - g(-2hh))/(12hh^2)
        ftt = d2(s -> notsol(t+s, X)); lap = d2(s -> notsol(t, X .+ (s,0,0)))
        @test maximum(abs, ftt - lap)/(maximum(abs, ftt) + maximum(abs, lap)) > 1e-2
    end

    @testset "closed form and quadrature agree" begin
        for inc in incs[[1, 4, 5, 7]]
            prof = inc.profile
            for r in (inc.r_switch, 1.5*inc.r_switch), t in (250.0, 300.0, 380.0)
                a = WS._regular_radial(prof, inc.nodes, inc.weights, 0.0, t, r)
                b = WS._regular_radial(prof, inc.nodes, inc.weights, Inf, t, r)
                @test maximum(abs.(a .- b) ./ (abs.(b) .+ 1e-30*maximum(abs, b))) < 1e-9
            end
        end
    end

    @testset "EM dipoles: Lorenz and dual" begin
        E, M = incs[2], incs[3]
        for (t, X) in pts
            for inc in (E, M)
                U = WS.incident_fU(inc, SVector(t, X...))
                @test abs(U.Ψ[1] + U.ψx[2] + U.ψy[3] + U.ψz[4]) < 1e-12*maximum(abs, flatstate(U))
            end
            F(U) = (G = [(β == 1 ? -U.Ψ[μ] : β == 2 ? U.ψx[μ] : β == 3 ? U.ψy[μ] : U.ψz[μ]) for β in 1:4, μ in 1:4]; G - G')
            FE = F(WS.incident_fU(E, SVector(t, X...))); FM = F(WS.incident_fU(M, SVector(t, X...)))
            el(F) = [F[1,2], F[1,3], F[1,4]]; ma(F) = [F[3,4], F[4,2], F[2,3]]
            sc = maximum(abs, FE) + 1e-300
            @test maximum(abs, el(FE) + ma(FM)) < 1e-12*sc
            @test maximum(abs, ma(FE) - el(FM)) < 1e-12*sc
        end
    end

    @testset "scalar incoming half is the advanced dipole" begin
        # At t = 150 and r ≈ 70.7, v lies in the support and u = t - r does not.
        Ui = WS.incident_fU(incs[1], SVector(150.0, 30.0, 40.0, 50.0))
        Ua = WS.seed_fU(pulse, SVector(150.0, 30.0, 40.0, 50.0))
        @test maximum(abs, flatstate(Ui) - flatstate(Ua)) < 1e-12*maximum(abs, flatstate(Ua))
        # CONTROL: once the outgoing half arrives (u in the support) they differ.
        Ui = WS.incident_fU(incs[1], SVector(330.0, 30.0, 40.0, 50.0))
        Ua = WS.seed_fU(pulse, SVector(330.0, 30.0, 40.0, 50.0))
        @test maximum(abs, flatstate(Ui) - flatstate(Ua)) > 1e-3*maximum(abs, flatstate(Ui))
    end

    @testset "radiation on scri is the large-r limit" begin
        # r ψ and r a_μ at fixed u = t - r approach the closed-form scri fields;
        # their t-derivatives approach the news. Errors fall like 1/r.
        n = (0.48, -0.6, 0.64)
        for u in (250.0, 300.0, 340.0)
            errs = Float64[]
            for r in (2e3, 2e4)
                X = r .* n; t = u + r
                U = WS.incident_fU(incs[1], SVector(t, X...))
                F, N, gx, gy, gz = WS.incident_scri_radiation(incs[1], n..., u)
                push!(errs, max(abs(r*U.ψ - F), abs(-r*U.Ψ - N))/max(abs(F), abs(N)))
                for inc in incs[2:3]
                    Ue = WS.incident_fU(inc, SVector(t, X...))
                    Ne = WS.incident_scri_news(inc, n..., u)
                    sc = maximum(abs, Ne)
                    errs[end] = max(errs[end], maximum(abs, ntuple(μ -> -r*Ue.Ψ[μ] - Ne[μ], 4))/sc)
                end
            end
            @test errs[2] < 5e-3                       # ~ 1/(k r) for this pulse
            @test errs[2] < 0.2*errs[1]                  # falls with r, so it is a limit
        end
        # The angular gradient used by the rotation generators: F = Re[c·n] with g = Re[c].
        F0, _, gx, gy, gz = WS.incident_scri_radiation(incs[1], 0.6, 0.0, 0.8, 300.0)
        δ = 1e-6
        F1 = WS.incident_scri_radiation(incs[1], 0.6, δ, 0.8, 300.0)[1]
        @test abs((F1 - F0)/δ - gy) < 1e-6*abs(gy)
    end

    # ---------------------------------------------------------------------
    # Boundary algebra on a moving body.
    unit(v) = v ./ norm(v)
    SQ2 = sqrt(2.0)
    η = (-1.0, 1.0, 1.0, 1.0)
    mdot(a, b) = sum(η[i]*a[i]*b[i] for i in 1:4)
    function labframe(sv)
        s = [0.0, sv...]; n_ = [-1.0, 0, 0, 0]; nup = [1.0, 0, 0, 0]
        ℓ = (n_ .+ s)./SQ2; k = (n_ .- s)./SQ2; ℓup = (nup .+ s)./SQ2; kup = (nup .- s)./SQ2
        σ = [(μ == ν ? 1.0 : 0.0) + k[μ]*ℓup[ν] + ℓ[μ]*kup[ν] for μ in 1:4, ν in 1:4]
        return (s=s, ℓ=ℓ, k=k, ℓup=ℓup, kup=kup, σ=σ)
    end
    function body_pair(sv, vb, Ωs, xrel)          # independent of body_frame_basis
        vn = sum(sv .* vb); N = sqrt(1 - vn^2)
        r = [vn, sv...] ./ N
        ξ = [1.0, vb[1] - Ωs*xrel[2], vb[2] + Ωs*xrel[1], vb[3]]
        hξ = ξ .- mdot(r, ξ) .* r
        u = hξ ./ sqrt(-mdot(hξ, hξ))
        ξu = -mdot(u, ξ); ξm = sqrt(-mdot(ξ, ξ)); ξr = mdot(r, ξ)
        ℓ = sqrt((ξu + ξr)/ξm) .* (u .+ r) ./ SQ2
        k = sqrt((ξu - ξr)/ξm) .* (u .- r) ./ SQ2
        return ℓ, k
    end

    @testset "scalar absorber: the TOTAL field satisfies the condition" begin
        inc = incs[1]
        c = [21.0, 0.0, 0.0]; vb = [0.0, 0.5, 0.0]; R = 8.8; t = 290.0
        worst = 0.0; ctrl = 0.0
        for dir in (unit([1.0, 0, 0]), unit([0.6, -0.8, 0]), unit([0.3, 0.5, -0.81]), unit([-0.9, 0.2, 0.3])),
            Z in (0.5, 1.0, 2.0), Ωs in (0.0, 0.5/21)
            sv = -dir; xrel = R .* dir; pt = c .+ xrel
            fr = labframe(sv)
            xμ = [t, pt...]
            Ui = WS.incident_fU(inc, SVector(xμ...))
            ∂ψi = [-Ui.Ψ, Ui.ψx, Ui.ψy, Ui.ψz]
            ∂ψs = maximum(abs, ∂ψi) .* randn(4)       # scattered data of the incident's size
            Up = sum(fr.kup .* ∂ψs); U0 = [sum(fr.σ[μ,:] .* ∂ψs) for μ in 1:4]
            Ub = WS.StateVector(0.1, ∂ψs[2], ∂ψs[3], ∂ψs[4], -∂ψs[1])
            ℓξ, kξ = body_pair(sv, vb, Ωs, xrel)
            κ = (1 - Z)/(1 + Z)
            cond(∂ψ) = sum(ℓξ .* ∂ψ) + κ*sum(kξ .* ∂ψ)
            for (bc, isctrl) in ((WS.AbsorbingExcisionBC(Z=Z, Ω=Ωs, incident=inc), false),
                                 (WS.AbsorbingExcisionBC(Z=Z, Ω=Ωs), true))
                Um, _ = WS.excision_incoming(bc, pulse, fr.ℓup, xμ, Ub, Up, U0, fr.s, WS.Zero, Tuple(vb), Tuple(xrel))
                ∂ψbc = U0 .- fr.k .* Um .- fr.ℓ .* Up
                r = abs(cond(∂ψbc .+ ∂ψi))/maximum(abs, ∂ψi)
                isctrl ? (ctrl = max(ctrl, r)) : (worst = max(worst, r))
            end
        end
        @test worst < 1e-12
        @test ctrl > 1e-3                         # CONTROL: the homogeneous condition
    end

    # An IC whose exact solution IS the incident, to drive `data = true`.
    struct IncidentAsExact{I} <: WS.AbstractInitialCondition
        inc::I
    end
    WS.fU(ic::IncidentAsExact, xμ) = WS.incident_fU(ic.inc, xμ)
    WS.gauge_source(::IncidentAsExact) = WS.LorenzGauge()
    WS.state_type(::IncidentAsExact) = WS.PotentialState

    @testset "EM absorber: the TOTAL field satisfies the condition" begin
        V(a...) = WS.FourVector(a...)
        zA = (21.0, 0.0, 0.0); vb = (0.0, 0.5, 0.0); R = 8.8; t = 290.0
        for inc in incs[2:3]
            worst = 0.0; ctrl0 = 0.0; ctrlD = 0.0
            ic_exact = IncidentAsExact(inc)
            ic0 = WS.ZeroPotentialIC(γ0=0.0)
            for _ in 1:6, (κ, θ) in ((0.0, π), (1.0, π), (0.4, 0.9)), Ωs in (0.0, 0.5/21)
                dir = unit(randn(3)); x = zA .+ R .* dir; s3 = -dir; s = V(0.0, s3...)
                xrel = x .- zA
                Di = WS.potential_gradient(WS.incident_fU(inc, SVector(t, x...)))
                Ds = maximum(abs, Di)*WS.FourTensor((β, μ) -> randn())   # of the incident's size
                sv = dot(s3, vb); N = sqrt(1 - sv^2); rup = V(sv/N, (s3 ./ N)...)
                B = WS.worldtube_null_basis(rup, V(1.0, vb[1] - Ωs*xrel[2], vb[2] + Ωs*xrel[1], 0.0))
                function imposed(bc, ic)
                    Um, ℓL, kL, ℓLup, _, _ = WS.rotating_maxwell_incoming(bc, ic, Ds, s, vb, x, t, xrel)
                    δ = Um - (WS.@einsum ℓLup[β]*Ds[β,μ])
                    return Ds + WS.FourTensor((β, μ) -> -kL[β]*δ[μ])
                end
                sc = maximum(abs, Ds) + maximum(abs, Di)
                bc = WS.RotatingMaxwellBC(κ=κ, θ=θ, κg=0.0, Ω=Ωs, incident=inc)
                worst = max(worst, maximum(abs, WS._rotating_residual(bc, imposed(bc, ic0) + Di, B, 0.0))/sc)
                bc0 = WS.RotatingMaxwellBC(κ=κ, θ=θ, κg=0.0, Ω=Ωs)
                ctrl0 = max(ctrl0, maximum(abs, WS._rotating_residual(bc0, imposed(bc0, ic0) + Di, B, 0.0))/sc)
                bcD = WS.RotatingMaxwellBC(κ=κ, θ=θ, κg=0.0, Ω=Ωs, data=true)
                ctrlD = max(ctrlD, maximum(abs, WS._rotating_residual(bcD, imposed(bcD, ic_exact) + Di, B, 0.0))/sc)
            end
            @test worst < 1e-12
            @test ctrl0 > 1e-3                     # CONTROL: no incident data
            @test ctrlD > 1e-3                     # CONTROL: the manufactured-solution sign
        end
        @test_throws Exception WS.RotatingMaxwellBC(κ=0.0, data=true, incident=incs[2])
    end

    @testset "BinaryScatteringIC" begin
        icS = WS.BinaryScatteringIC(incs[1])
        icE = WS.BinaryScatteringIC(incs[2]; γ0=0.1)
        @test WS.state_type(icS) === WS.ScalarState
        @test WS.state_type(icE) === WS.PotentialState
        @test WS.inner_shell_bc(icS) isa WS.AbsorbingExcisionBC
        @test WS.inner_shell_bc(icS).incident === incs[1]
        @test WS.inner_shell_bc(icE) isa WS.RotatingMaxwellBC{false}
        @test !WS.excision_consults_data(icS, true)
        @test !WS.excision_consults_data(icE, true)
        @test WS.excision_bc(icS) isa WS.InterfaceExcisionBC
        @test WS.interior_fill(icS) isa WS.ShellInterior
        @test isbitstype(typeof(WS.inner_shell_bc(icS)))
        @test isbitstype(typeof(WS.inner_shell_bc(icE)))
        @test iszero(WS.inner_shell_bc(WS.BinaryScatteringIC(incs[1]; Z=0.0)).Z)
        # The incident must not be on the bodies at t = 0. With this pulse the
        # advanced support reaches the orbit (r ≤ 21 + 8.8) only after t ≈ 150.
        params = (R3_in=8.8,)
        lo, hi = WS.incoming_profile_support(pulse)
        @test WS.incident_on_bodies(icS, params, 0.0) == 0.0
        @test WS.incident_on_bodies(icS, params, 0.5*(lo+hi) - 21.0) > 0
        # CONTROL: a profile already on the bodies at t = 0.
        near = WS.BinaryScatteringIC(WS.RegularScalarDipole(WS.IncomingMultipolePulseIC(center=25.0, width=10.0, frequency=0.03)))
        @test WS.incident_on_bodies(near, params, 0.0) > 0
        @test WS.evolves_total_field(WS.BinaryScatteringIC(incs[1]; formulation=:total))
        @test !WS.evolves_total_field(icS)
        @test_throws Exception WS.BinaryScatteringIC(incs[1]; formulation=:incident)
    end

    @testset "total and scattered formulations solve the same problem" begin
        # A pulse that fits in the cube outside the bodies at t = 0 and reaches
        # them during the run, evolved both ways. Only the total-field run
        # carries the pulse on the grid, so the pulse must be resolved: the cube
        # is wide enough for one that spans 28 grid cells.
        L = 150.0; n = 91; h = L/(n-1); Rb = 21.0; Ωb = 0.5/21
        op = WS.Asymmetric(WS.DP52()); bw = WS.boundary_width(op)
        R3i = 8.8; R3o = R3i + (WS.cube_read_depth(op) + 4.1)*h
        nr3 = max(2bw + 1, ceil(Int, (R3o - R3i)/h) + 1); na3 = max(2bw + 1, 2 + round(Int, 10/h))
        lo, hi = Rb + R3i + 1.0, 0.97*L/2
        inc = WS.RegularScalarDipole(WS.PolynomialPulseIC(center=(lo+hi)/2, halfwidth=(hi-lo)/2, order=6, frequency=0.0, m=1))
        layer = WS.HyperboloidalLayerSpec(onset=1.2L, scri=1.5L, placement=WS.EmbeddedLayer())
        run(form) = WS.solve(WS.WaveProblem(WS.BinaryScatteringIC(inc; R=Rb, ω=Ωb, formulation=form); l=L, tmax=30.0),
            op, WS.RK53(); n=n, nr=46, CFL=1.6, layer=layer, save=false, compute_error=false,
            inner_shell=true, R3_in=R3i, R3_out=R3o, nr3=nr3, na3=na3, max_cfl_penalty=99.0, return_state=true)
        rt, rs = run(:total), run(:scattered)
        t = rt.t_final
        @test t == rs.t_final
        c = (Rb*cos(Ωb*t), Rb*sin(Ωb*t))
        diff2 = 0.0; scat2 = 0.0; tot2 = 0.0
        for i in 1:n, j in 1:n, k in 1:n
            x, y, z = WS.coord((i,j,k), h, L)
            min(hypot(x-c[1], y-c[2], z), hypot(x+c[1], y+c[2], z)) < R3o + 2h && continue
            total = rt.state.U[i,j,k].ψ; scattered = rs.state.U[i,j,k].ψ
            diff2 += (total - scattered - WS.incident_fU(inc, SVector(t, x, y, z)).ψ)^2
            scat2 += scattered^2; tot2 += total^2
        end
        println("total vs incident + scattered: ", sqrt(diff2/tot2), ", scattered part ", sqrt(scat2/tot2))
        @test sqrt(diff2/tot2) < 0.01      # measured 0.003
        # CONTROL: the bodies did scatter, by far more than the two runs differ.
        @test scat2 > 100*diff2
    end
end

@testset "PolynomialPulseIC" begin
    k = 10; σ = 50.0; v0 = 200.0
    p = WS.PolynomialPulseIC(center=v0, halfwidth=σ, order=k)
    # The envelope is A(1-z²)^k and its derivatives match the expanded polynomial.
    for zt in (-0.97, -0.5, 0.0, 0.31, 0.88, 0.999)
        v = v0 + σ*zt; z = (v - v0)/σ          # the z the code sees, rounding included
        f = WS._envelope_derivatives5(p, v)
        @test real(f[1]) ≈ ((1 - z)*(1 + z))^k rtol=1e-13
        # d/dz (1-z²)^k = -2kz(1-z²)^(k-1)
        @test real(f[2])*σ ≈ -2k*z*((1 - z)*(1 + z))^(k-1) rtol=1e-12 atol=1e-300
    end
    # C^(k-1) at the edge: the derivatives through order 5 vanish at |z| → 1.
    f = WS._envelope_derivatives5(p, v0 + σ*(1 - 1e-6))
    @test maximum(abs, f) < 1e-30
    # The energy normalization integrates the exact |f''|² on the support (closed form for frequency 0:
    # ½∫|f''|² dv with f'' computed from the expanded polynomial by quadrature at high order).
    E = WS.incoming_profile_energy(p)
    E2 = WS.incoming_profile_energy(p; quadrature_order=256)
    @test abs(E - E2) < 1e-12*E
    @test_throws Exception WS.PolynomialPulseIC(center=v0, halfwidth=σ, order=4)
end

@testset "PolynomialPulseIC with the envelope on f'" begin
    σ = 50.0; v0 = 200.0; ω0 = 0.05
    P  = WS.PolynomialPulseIC(center=v0, halfwidth=σ, order=10, frequency=ω0)
    Pp = WS.PolynomialPulseIC(center=v0, halfwidth=σ, order=10, frequency=ω0, envelope=:Fprime)
    @test WS.envelope_on_derivative(Pp) && !WS.envelope_on_derivative(P)
    for v in (160.0, 200.0, 231.7)
        a = WS._envelope_derivatives5(P, v); b = WS._envelope_derivatives5(Pp, v)
        @test maximum(abs, b[2:6] .- a[1:5]) < 1e-14*maximum(abs, a)      # f' = P, shifted up
    end
    # f is the running integral of P: against a fine trapezoid sum.
    for v in (160.0, 200.0, 240.0)
        vs = range(v0 - σ, v, length=200001)
        ref = sum(WS._envelope_derivatives5(P, x)[1] for x in vs)*step(vs) -
              (WS._envelope_derivatives5(P, first(vs))[1] + WS._envelope_derivatives5(P, last(vs))[1])*step(vs)/2
        @test abs(WS._envelope_derivatives5(Pp, v)[1] - ref) < 1e-9*abs(ref)
    end
    C = complex(Pp.total_re, Pp.total_im)
    @test WS._envelope_derivatives5(Pp, v0 + 2σ)[1] == C                 # constant after the pulse
    @test WS._envelope_derivatives5(Pp, v0 - 2σ)[1] == 0                 # zero before it
    @test abs(WS._envelope_derivatives5(Pp, v0 + σ*(1 - 1e-9))[1] - C) < 1e-12*abs(C)   # continuous at the end
    # The incident energy is ½∫|f''|² = ½∫|P'|², finite and positive.
    @test WS.incoming_profile_energy(Pp) > 0
    # Not compact: refused as initial data.
    @test_throws Exception WS.initial_data_safety_checks(Pp, (l=1000.0,), nothing)
end
