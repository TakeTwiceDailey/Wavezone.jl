# BinaryChargeDipoleIC (src/ic/binary_charge_dipole.jl): the exact retarded
# 4-potential of two orbiting charges with aligned magnetic dipoles.
#
# The formula is checked against things it was not built from: the static
# Coulomb + dipole field, and a Lorentz-boosted rest-frame charge + dipole for
# a body in (nearly) uniform motion. That second check is the one that sees
# the moving dipole's electric moment `p = γ v × m`; its control drops that
# term. Then the field equations themselves at points of the real binary,
# each against a control that breaks them.

using Test, Wavezone, LinearAlgebra

const WB = Wavezone
const SVB = WB.SVector

@testset "BinaryChargeDipoleIC" begin

    q, μ = 0.7, 2.3

    @testset "static limit: Coulomb + magnetic dipole" begin
        ic = WB.BinaryChargeDipoleIC(q=q, μ=μ, R=16.0, ω=1e-13)
        ex(r) = (n = norm(r); [-q/(4π*n), -μ*r[2]/(4π*n^3), μ*r[1]/(4π*n^3), 0.0])
        err = 0.0
        for p in ((20.1,-3.3,4.4), (10.0,2.0,-1.5), (16.0,0.5,0.2))
            A = WB.binary_charge_dipole_potential(ic, SVB(0.0, p...))
            err = max(err, maximum(abs, A .- ex(collect(p) .- [16.0,0,0]) .- ex(collect(p) .+ [16.0,0,0])))
        end
        @test err < 1e-11
    end

    @testset "uniform motion: the boosted rest-frame field" begin
        # Body 1 at (R,0,0) moving +y at v; R huge, so its acceleration v²/R
        # is negligible over the retarded times sampled.
        v = 0.5; R = 1e6; γ = 1/sqrt(1-v^2)
        ic = WB.BinaryChargeDipoleIC(q=q, μ=μ, R=R, ω=v/R)
        function boosted(x, y, z)
            xr, yr, zr = x-R, γ*y, z               # rest-frame offset at t = 0
            n = sqrt(xr^2+yr^2+zr^2)
            A0p, Axp, Ayp = q/(4π*n), -μ*yr/(4π*n^3), μ*xr/(4π*n^3)
            return [-γ*(A0p + v*Ayp), Axp, γ*(Ayp + v*A0p), 0.0]
        end
        body1(X) = WB._body_potential(ic, SVB(X...), 0.0)
        # CONTROL: the same field without the moving dipole's electric part.
        function no_p(X)
            J = WB.ForwardDiff.jacobian(Y -> WB._retarded_moments(ic.orbit, Y, 0.0), SVB(X...))
            return body1(X) - SVB(-μ*(J[2,3]-J[3,2]), 0, 0, 0)
        end
        pts = ((R+3.0,1.0,0.5), (R-2.0,-4.0,1.0), (R+1.0,2.5,-3.0), (R-4.0,0.0,2.0))
        err  = maximum(maximum(abs, body1((0.0,p...)) .- boosted(p...)) for p in pts)
        ctrl = maximum(maximum(abs, no_p((0.0,p...)) .- boosted(p...)) for p in pts)
        scale = maximum(maximum(abs, boosted(p...)) for p in pts)
        println("boosted dipole: error $err, no-electric-moment control $ctrl, scale $scale")
        @test err < 1e-5*scale
        @test ctrl > 1e3*err
    end

    @testset "Lorenz gauge and the wave equation at points of the binary" begin
        ic = WB.BinaryChargeDipoleIC(q=q, μ=μ)
        pts = [SVB(1.3,25.0,-7.0,3.0), SVB(4.0,-5.0,20.0,-6.0), SVB(0.0,30.0,10.0,1.0), SVB(9.0,-12.0,-12.0,8.0)]
        δ = 1e-4
        lap(X, slotf) = sum(1:3) do k
            e = SVB(ntuple(j -> j == k+1 ? δ : 0.0, 4))
            (collect(slotf(WB.fU(ic, X+e), k)) .- collect(slotf(WB.fU(ic, X-e), k)))./(2δ)
        end
        grad(U, k) = (U.ψx, U.ψy, U.ψz)[k]
        C = 0.0; box = 0.0; boxctrl = 0.0; slots = 0.0; scale = 0.0
        for X in pts
            U = WB.fU(ic, X); Ut = WB.∂tfU(ic, X)
            C = max(C, abs(U.Ψ[1] + U.ψx[2] + U.ψy[3] + U.ψz[4]))     # ∂^μA_μ = -∂_tA_t + ∂_iA_i
            L = lap(X, grad)
            box = max(box, maximum(abs, collect(Ut.Ψ) .+ L))         # -∂_t²A + ∇²A
            # CONTROL: the rate at a later time, so ∂_t² no longer matches ∇².
            Ul = WB.∂tfU(ic, X + SVB(0.5,0,0,0))
            boxctrl = max(boxctrl, maximum(abs, collect(Ul.Ψ) .+ L))
            slots = max(slots, maximum(abs, collect(Ut.ψ) .+ collect(U.Ψ)))  # ∂tfU.ψ = ∂_tA = -fU.Ψ
            scale = max(scale, maximum(abs, collect(L)))
        end
        println("binary EM field: |C| $C, |□A| $box (control $boxctrl, scale $scale)")
        @test C < 1e-15
        @test box < 1e-6*scale
        @test boxctrl > 1e3*box
        @test slots < 1e-14
        # The dipole really contributes: μ = 0 changes the field.
        U0 = WB.fU(WB.BinaryChargeDipoleIC(q=q, μ=0.0), pts[1])
        @test maximum(abs, collect(U0.ψx) .- collect(WB.fU(ic, pts[1]).ψx)) > 1e-3*maximum(abs, collect(U0.ψx))
    end

    @testset "InertialPotential layer state, scri included" begin
        icL = WB.BinaryChargeDipoleIC(q=q, μ=μ, R=21.0, ω=0.022)
        FD = WB.ForwardDiff; S = 120.0
        Ωf(ρ) = 1 - (ρ/S)^2           # any smooth compactification serves the chain rule
        coeff(ρ) = WB.HyperboloidalCoefficients(Ωf(ρ), FD.derivative(Ωf, ρ), 0.0, 1.0, 0.0, 0.0)
        # The physical field composed with X = ρn, r = ρ/Ω, t = τ + r - ρ, u = A/Ω.
        # (Names inside the closure are its own: capturing and assigning the
        # testset's would box them.)
        function uphys(w)
            ρw = sqrt(w[2]^2+w[3]^2+w[4]^2); Ωw = Ωf(ρw)
            return WB.binary_charge_dipole_potential(icL, SVB(w[1] + ρw/Ωw - ρw, w[2]/Ωw, w[3]/Ωw, w[4]/Ωw))/Ωw
        end
        v = SVB(300.0, 40.0, -30.0, 25.0); ρ = norm(v[2:4])
        u = uphys(v); J = FD.jacobian(uphys, v)
        U = WB.hyperboloidal_fU(icL, v, coeff(ρ))          # a = 1, b = 0: P = -∂_τ u
        sc = maximum(abs, J[:,2:4])
        @test maximum(abs, collect(U.ψ) - u) < 1e-10*maximum(abs, u)
        @test maximum(abs, collect(U.ψx) - J[:,2]) < 1e-10*sc
        @test maximum(abs, collect(U.ψz) - J[:,4]) < 1e-10*sc
        @test maximum(abs, collect(U.Ψ) + J[:,1]) < 1e-10*maximum(abs, J[:,1])
        # CONTROL: dropping Ω' (the ∂_Ω u term of D) must be visible.
        c0 = coeff(ρ); Ubad = WB.hyperboloidal_fU(icL, v, WB.HyperboloidalCoefficients(c0.omega, 0.0, 0.0, 1.0, 0.0, 0.0))
        @test maximum(abs, collect(Ubad.ψx) - J[:,2]) > 1e-3*sc

        # At scri, and inside, the charge part's A_t is -q/4π times the scalar
        # binary's layer state, whose Ω = 0 branch was derived independently.
        icq = WB.BinaryChargeDipoleIC(q=q, μ=0.0, R=21.0, ω=0.022)
        scal = WB.BinaryScalarChargeIC(q=1.0, R=21.0, ω=0.022, m=0.0)
        k = -q/(4π); X = SVB(310.0, 70.0, -40.0, 55.0)
        for ω in (0.0, 0.3)
            c = WB.HyperboloidalCoefficients(ω, -2/S, 2.0, 0.5, 0.5, 0.0)
            E = WB.hyperboloidal_fU(icq, X, c); Sv = WB.hyperboloidal_fU(scal, X, c)
            dd = maximum(abs, (E.ψ[1]-k*Sv.ψ, E.ψx[1]-k*Sv.ψx, E.ψy[1]-k*Sv.ψy, E.ψz[1]-k*Sv.ψz, E.Ψ[1]-k*Sv.Ψ))
            @test dd < 1e-12*abs(k*Sv.ψ)
        end
        # The full field (dipole included) approaches its Ω = 0 value linearly.
        U0 = WB.hyperboloidal_fU(icL, X, WB.HyperboloidalCoefficients(0.0, -2/S, 2.0, 0.5, 0.5, 0.0))
        d(ε) = maximum(abs, collect(WB.hyperboloidal_fU(icL, X, WB.HyperboloidalCoefficients(ε, -2/S, 2.0, 0.5, 0.5, 0.0)).Ψ) - collect(U0.Ψ))
        @test 5 < d(1e-3)/d(1e-4) < 20

        # Scri power against the physical Poynting flux through a finite sphere:
        # for a helically stationary source the two are equal at every radius.
        P = WB.binary_charge_dipole_scri_flux(icL, 400.0, S; nθ=24, nφ=48)
        xg, wg = WB.FastGaussQuadrature.gausslegendre(24)
        Rf = 2e3; t = 400.0 + Rf; Pp = 0.0
        for i in 1:24, j in 1:48
            ct = xg[i]; st = sqrt(1-ct^2); φ = 2π*(j-1)/48; n = SVB(st*cos(φ), st*sin(φ), ct)
            Uf = WB.fU(icL, SVB(t, (Rf*n)...)); ∂t = -Uf.Ψ; ∂ = (Uf.ψx, Uf.ψy, Uf.ψz)
            E = SVB(∂[1][1] - ∂t[2], ∂[2][1] - ∂t[3], ∂[3][1] - ∂t[4])
            B = SVB(∂[2][4] - ∂[3][3], ∂[3][2] - ∂[1][4], ∂[1][3] - ∂[2][2])
            Pp += wg[i]*(2π/48)*Rf^2*dot(n, cross(E, B))
        end
        @test abs(Pp - P) < 1e-8*P          # 1.2e-9 at this quadrature, 5e-12 at nθ = 48
        # CONTROL: the charge-only binary radiates measurably less.
        @test WB.binary_charge_dipole_scri_flux(icq, 400.0, S; nθ=24, nφ=48) < 0.9*P
    end

    @testset "solve() with the overset shells" begin
        n = 81; h = 100/(n-1); R3i = 4.0; R3o = R3i + 8.1h
        ic = WB.BinaryChargeDipoleIC(q=1.0, μ=2.0, two_spheres=true, shell_interface=true,
                                     shell_interior=true, γ0=0.0)
        r = WB.solve(WB.WaveProblem(ic; l=100.0, tmax=1.0, Rout=150.0), WB.Asymmetric(WB.DP52()), WB.RK53();
                     n=n, CFL=0.3, excise=true, outer_layers=false, save=false,
                     inner_shell=true, R3_in=R3i, R3_out=R3o, nr3=10, na3=9, max_cfl_penalty=99.0,
                     shell_glue=:overlap)
        @test isfinite(r.cartesian_L2_error) && 0 < r.cartesian_L2_error < 1e-2
        @test isfinite(r.shell3_L2_error) && 0 < r.shell3_L2_error < 1e-1
    end
end
