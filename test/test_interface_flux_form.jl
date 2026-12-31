# The flux form SAT of a co-moving block (SAT_interface_flux_form): the flux form's
# characteristic coupling at a face of a block moving with shift β = v_b.
#
#   1. At rest it is the static penalty SAT_interface applies.
#   2. Moving: the penalized state keeps side 1's outgoing w^+ and transverse
#      ψ_T, and takes w^- from side 2 -- it acts on the incoming field only.
#   3. CONTROL: the lab-frame penalty (the static one, applied on a moving face)
#      also acts through w^- alone, but sets it to a different value -- the
#      tangential-shift terms of side 2 are missing -- so check 2 can fail.
#   4. The rate is the incoming speed 1 + s·v, and with it a seam between two
#      blocks moving together cannot add energy, for any pair of states.
#      CONTROL: at rate 1 it can.
#   5. Exact data on a moving body surface is that same flux form SAT.
#   6. The moving shell's bulk RHS without dissipation changes the energy only
#      through its faces, to round-off, so check 4 covers the whole shell.
#   7. The moving shell's dissipation can only remove energy, whatever the state.
#      CONTROL: the static shells' dissipation can add some on the same grid.

using LinearAlgebra: Symmetric, cholesky, eigvals
using Wavezone
const WI = Wavezone

@testset "flux form SAT" begin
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
        f1 = fields(U1, s, v); fT = fields(target(U1, sat, ε*(1 + sum(s .* v))), s, v); f2 = fields(U2, s, v)
        @test abs(fT.wp - f1.wp) < 1e-12
        @test maximum(abs.(fT.ψT .- f1.ψT)) < 1e-12
        @test abs(fT.wm - f2.wm) < 1e-12

        # 3. control: the static (lab) penalty on the same moving face
        satL = WI.SAT_interface_flux_form(U1, U2, S, z, γ2, ε)
        fL = fields(target(U1, satL, ε), s, v)
        worst_ctrl = max(worst_ctrl, abs(fL.wm - f2.wm))
    end
    @test worst_ctrl > 1e-2

    # The energy ½Ψ² + ½|ψ⃗|² - Ψ v·ψ⃗ has the shifted state W as its gradient, and
    # its flux out of a face with unit normal s is WΨ (s·Wψ⃗).
    comps(U) = [U.ψx, U.ψy, U.ψz, U.Ψ]
    grad_energy(U, v) = comps(WI.shell_shift_state(U, v))
    face_rate(U, s, v) = (w = grad_energy(U, v); -w[4]*sum(s .* w[1:3]))
    function largest_eigenvalue(q, N)            # of the quadratic form q
        e(i) = Float64.(1:N .== i)
        d = [q(e(i)) for i in 1:N]
        return maximum(eigvals(Symmetric([i == j ? d[i] : (q(e(i)+e(j)) - d[i] - d[j])/2
                                          for i in 1:N, j in 1:N])))
    end

    @testset "a moving seam cannot add energy" begin
        for speed in (0.0, 0.1, 0.3, 0.6)
            worst, worst_rate1 = -Inf, -Inf
            for trial in 1:50
                s = unitv(randn(3)); v = WI.ThreeVector((speed .* unitv(randn(3)))...)
                sv = sum(s .* v)
                function pair(x; matched)
                    a = WI.StateVector(0.0, x[1:4]...); b = WI.StateVector(0.0, x[5:8]...)
                    total = 0.0
                    for (U1, U2, n) in ((a, b, s), (b, a, -s))
                        ε1 = matched ? 1.0 : 1/(1 + sum(n .* v))
                        sat = WI.SAT_interface_flux_form(U1, U2, WI.ThreeVector(n...), v, 0.0, ε1)
                        total += face_rate(U1, n, v) + sum(grad_energy(U1, v) .* comps(sat))
                    end
                    return total
                end
                worst = max(worst, largest_eigenvalue(x -> pair(x; matched=true), 8))
                worst_rate1 = max(worst_rate1, largest_eigenvalue(x -> pair(x; matched=false), 8))
            end
            @test worst < 1e-13
            speed > 0 && @test worst_rate1 > speed^2/10
        end
    end

    # Exact data at the body surface is an interface whose other side is the exact
    # state, so the same penalty and the same bound hold there.
    @testset "exact data on a moving body surface" begin
        op = WI.DP52()
        params = WI.Params(n=61, l=60.0, tmax=1.0, con_damp=0.0, r_exc=5.0, R_orbit=10.0, ω=0.0)
        ic = WI.PlaneWaveIC(k0x=0.02, k0y=0.013, k0z=-0.017)
        silent = WI.PlaneWaveIC(Amp=0.0)
        ε = WI.tau_sat(op)/(params.h*WI.H_table(op)[1])
        for speed in (0.0, 0.3, 0.6), trial in 1:20
            s = unitv(randn(3)); v = WI.ThreeVector((speed .* unitv(randn(3)))...)
            cov = WI.ThreeVector(s...)
            x = WI.ThreeVector(([10.0, 0.0, 0.0] .- 5 .* s)...)
            U = rnd()
            exact = WI.fU(ic, WI.FourVector(0.0, x[1], x[2], x[3]))
            sat = WI.SAT_inner(op, ic, U, cov, params, x, 0.0, v)
            @test maximum(abs.(sat .- WI.SAT_interface_flux_form(U, exact, cov, v, 0.0, ε))) < 1e-10
            power(y) = (A = WI.StateVector(0.0, y...);
                        face_rate(A, s, v) + sum(grad_energy(A, v) .* comps(
                            WI.SAT_inner(op, silent, A, cov, params, x, 0.0, v)))/ε)
            @test largest_eigenvalue(power, 4) < 1e-12
        end
    end

    @testset "moving-shell energy balance" begin
        N = 9
        op = WI.Asymmetric(WI.DP52())
        params = WI.Params(n=61, l=60.0, tmax=1.0, con_damp=0.0, inner_shell=true, excise=false,
                           nr3=N, na3=N, R3_in=6.0, R3_out=14.0)
        center = WI.ThreeVector(0.0, 0.0, 0.0); v = WI.ThreeVector(0.4, -0.25, 0.15)
        idx = CartesianIndices((6, N, N, N))
        Λ = map(idx) do I
            x = WI.inner_shell_face_point(params, Tuple(I), center)
            WI.outer_Jacobian3(params, WI.SVector{4,Float64}(0.0, x...), Tuple(I), center)
        end
        geom = WI.outer_geometry.(Λ); Λi = first.(geom); J = last.(geom)
        O = [rnd() for _ in idx]; W = [WI.shell_shift_state(U, v) for U in O]
        weight = [WI.H_table(op)[WI.stencil_id(i, N, WI.boundary_width(op))] for i in 1:N]
        dE, faces, scale = 0.0, 0.0, 0.0
        for I in idx
            inds = Tuple(I)
            windows = WI.slice_outer_array(op, W, W[I], params, N, N, inds)
            rate = WI.∂tO_shift(op, WI.gauge_source(WI.PlaneWaveIC()), Λ,
                windows..., O[I], W[I],
                Λi, Λi[I], J, J[I], params, N, N, 0.0, inds)
            rate -= WI.diss_select(params) .* last(WI.BDivDissipation(
                op, windows..., Λi, Λi[I], J, J[I], params, N, N, inds))
            w = weight[I[2]]*weight[I[3]]*weight[I[4]]
            r = params.h^3*w*J[I]*sum(grad_energy(O[I], v) .* comps(rate))
            dE += r; scale += abs(r)
            for a in 1:3
                side = I[a+1] == N ? 1 : I[a+1] == 1 ? -1 : 0
                side == 0 && continue
                faces += params.h^2*w/weight[I[a+1]]*J[I]*face_rate(O[I], side .* Tuple(Λi[I])[3a-2:3a], v)
            end
        end
        @test abs(faces) > 1e-6*scale                     # premise: the faces carry something
        @test abs(dE - faces) < 1e-12*scale
    end

    # The energy rate of the dissipation alone is a quadratic form in the state, one
    # patch at a time (it does not couple patches): its largest eigenvalue, in
    # variables where the energy is ½|y|².
    @testset "moving-shell dissipation only removes energy" begin
        N = 6
        op = WI.Asymmetric(WI.DP31())
        params = WI.Params(n=61, l=60.0, tmax=1.0, con_damp=0.0, inner_shell=true, excise=false,
                           nr3=N, na3=N, R3_in=6.0, R3_out=11.0)
        center = WI.ThreeVector(0.0, 0.0, 0.0); v = WI.ThreeVector(0.4, -0.25, 0.15)
        idx = CartesianIndices((1:1, 1:N, 1:N, 1:N))
        geom = map(idx) do I
            x = WI.inner_shell_face_point(params, Tuple(I), center)
            WI.outer_geometry(WI.outer_Jacobian3(params, WI.SVector{4,Float64}(0.0, x...), Tuple(I), center))
        end
        Λi = first.(geom); J = last.(geom)
        H = [WI.H_table(op)[WI.stencil_id(i, N, WI.boundary_width(op))] for i in 1:N]
        weight = [params.h^3*H[I[2]]*H[I[3]]*H[I[4]]*J[I] for I in idx]
        E = [1.0 0 0 -v[1]; 0 1 0 -v[2]; 0 0 1 -v[3]; -v[1] -v[2] -v[3] 1]     # W = E U
        L = cholesky(Symmetric(E)).U; Linv = inv(L)
        weighted(U, I) = (W = map(u -> WI.shell_shift_state(u, v), U);
            last(WI.BDivDissipation(op, WI.slice_outer_array(op, W, W[I], params, N, N, Tuple(I))...,
                                    Λi, Λi[I], J, J[I], params, N, N, Tuple(I))))
        center_only(U, I) = WI.BDissipation(op, WI.slice_outer_array(op, U, U[I], params, N, N, Tuple(I))...,
                                            WI.ThreeTensor(Tuple(Λi[I])), params, N, N, Tuple(I))
        function growth(dissipation)
            A = zeros(4length(idx), 4length(idx))
            U = fill(WI.Zero, size(idx))
            for (q, K) in enumerate(idx), c in 1:4
                U[K] = WI.StateVector(0.0, (Linv[:, c] ./ sqrt(weight[K]))...)
                for (p, I) in enumerate(idx)
                    # one axis at a time: other pairs of points do not couple
                    count(a -> I[a] != K[a], 2:4) <= 1 || continue
                    A[4p-3:4p, 4q-4+c] = sqrt(weight[I]) .* (L*comps(dissipation(U, I)))
                end
                U[K] = WI.Zero
            end
            return maximum(eigvals(Symmetric((A + A')/2)))
        end
        @test growth(weighted) < 1e-12
        @test growth(center_only) > 1e-2
    end
end
