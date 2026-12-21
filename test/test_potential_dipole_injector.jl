# IncomingPotentialDipoleInjector (src/models/incoming_potential_dipole.jl):
# the incoming Hertz dipoles and their conserved injection current.
#
# Each property is checked against something it was not built from: the
# analytic derivatives against finite differences of the potential, the
# Lorenz condition and the wave equation, electric/magnetic duality, and the
# conservation of the source. The conservation control drops the gauge term
# ∂_ν g; it must fail for ELECTRIC parity. (For magnetic parity n·a⃗ = 0, so
# g = 0 and the per-component commutator is already conserved -- that control
# cannot fail there, and is not used.) The incident energy (4π/3)∫|f''|² is
# checked against the field energy of the incoming wave on the initial slice.

using Test, Wavezone

const WI = Wavezone

@testset "IncomingPotentialDipoleInjector" begin
    pulse = WI.IncomingMultipolePulseIC(amplitude=1.0, center=68.0, width=20.0, frequency=0.35, ell=1, m=1)
    mk(par) = WI.IncomingPotentialDipoleInjector(pulse; parity=par, inner_radius=28.0, outer_radius=46.0)
    mE, mM = mk(:electric), mk(:magnetic)
    pts = [(20.0,31.0,7.0,-4.0), (24.0,-12.0,30.0,9.0), (18.5,20.0,-20.0,15.0), (22.0,5.0,3.0,-38.0)]
    δ = 1e-5
    e(k) = ntuple(j -> j == k ? δ : 0.0, 4)
    pot(m,X) = WI.incoming_dipole_potential(m, X...)

    @testset "the incoming field ($par)" for (par,m) in ((:electric,mE),(:magnetic,mM))
        dmax = 0.0; scale = 0.0; lor = 0.0; box = 0.0
        for X in pts
            _, da, _, _ = pot(m,X)
            for μ in 1:4
                fd = (pot(m, X .+ e(μ))[1] .- pot(m, X .- e(μ))[1]) ./ (2δ)
                dmax = max(dmax, maximum(abs, fd .- da[μ])); scale = max(scale, maximum(abs, da[μ]))
            end
            lor = max(lor, abs(-da[1][1] + da[2][2] + da[3][3] + da[4][4]))
            b = ntuple(ν -> -(pot(m,X .+ e(1))[2][1][ν] - pot(m,X .- e(1))[2][1][ν])/(2δ) +
                            sum((pot(m,X .+ e(l))[2][l][ν] - pot(m,X .- e(l))[2][l][ν])/(2δ) for l in 2:4), 4)
            box = max(box, maximum(abs, b))
        end
        @test dmax < 1e-8*scale
        @test lor < 1e-15*scale
        @test box < 1e-8*scale
    end

    @testset "duality" begin
        EB(m,X) = (d = pot(m,X)[2];
                   (ntuple(i -> d[i+1][1] - d[1][i+1], 3), (d[3][4]-d[4][3], d[4][2]-d[2][4], d[2][3]-d[3][2])))
        dual = 0.0; ctrl = 0.0; sc = 0.0
        for X in pts
            EE, BE = EB(mE,X); EMf, BM = EB(mM,X)
            dual = max(dual, maximum(abs, EE .- BM), maximum(abs, BE .+ EMf))
            ctrl = max(ctrl, maximum(abs, EE .- EMf))        # CONTROL: the labels swapped
            sc = max(sc, maximum(abs, EE))
        end
        @test dual < 1e-14*sc
        @test ctrl > 0.1*sc
    end

    @testset "the source is conserved" begin
        J(m,X) = WI.injector_current(m, X...)
        function no_gauge(m,X)
            a, da, n, r = pot(m,X); _, c1, c2 = WI._annular_cutoff_derivatives(m, r)
            dr(ν) = n[1]*da[2][ν] + n[2]*da[3][ν] + n[3]*da[4][ν]
            return ntuple(ν -> -(2*c1*dr(ν) + (c2 + 2c1/r)*a[ν]), 4)
        end
        div(f,m,X) = -(f(m,X .+ e(1))[1] - f(m,X .- e(1))[1])/(2δ) +
                     sum((f(m,X .+ e(l))[l] - f(m,X .- e(l))[l])/(2δ) for l in 2:4)
        for m in (mE, mM)
            scale = maximum(maximum(abs, ntuple(l -> (J(m,X .+ e(l))[l] - J(m,X .- e(l))[l])/(2δ), 4)) for X in pts)
            @test maximum(abs(div(J,m,X)) for X in pts) < 1e-6*scale
        end
        sE = maximum(maximum(abs, ntuple(l -> (J(mE,X .+ e(l))[l] - J(mE,X .- e(l))[l])/(2δ), 4)) for X in pts)
        @test maximum(abs(div(no_gauge,mE,X)) for X in pts) > 0.1*sE     # CONTROL: electric needs ∂g
        # outside the annulus and before the window: no source
        @test all(iszero, J(mE,(20.0,10.0,0.0,0.0)))
        @test all(iszero, J(mE,(-5.0,35.0,0.0,0.0)))
    end

    @testset "incident energy" begin
        p2 = WI.IncomingMultipolePulseIC(amplitude=1.0, center=70.0, width=22.0, frequency=0.15, ell=1, m=1)
        m = WI.IncomingPotentialDipoleInjector(p2; parity=:electric, inner_radius=28.0, outer_radius=46.0)
        vs = range(48, 92, length=40001)
        Ein = (4π/3)*sum(abs2(WI._incoming_envelope_derivatives(p2, v)[3]) for v in vs)*step(vs)
        nodes, wts = WI.FastGaussQuadrature.gausslegendre(160); tn, tw = WI.FastGaussQuadrature.gausslegendre(32)
        E = 0.0; nφ = 64
        for (a,wa) in zip(nodes,wts), (b,wb) in zip(tn,tw), k in 1:nφ
            r = 70 + 22a; θ = π*(b+1)/2; φ = 2π*(k-1)/nφ
            _, d, _, _ = WI.incoming_dipole_potential(m, 0.0, r*sin(θ)*cos(φ), r*sin(θ)*sin(φ), r*cos(θ))
            Ef = ntuple(i -> d[i+1][1] - d[1][i+1], 3); Bf = (d[3][4]-d[4][3], d[4][2]-d[2][4], d[2][3]-d[3][2])
            E += 0.5*(sum(abs2,Ef) + sum(abs2,Bf))*r^2*sin(θ)*22wa*(π/2)wb*(2π/nφ)
        end
        @test isapprox(E, Ein; rtol=1e-6)
    end
end
