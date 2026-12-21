# Moving excision boundary -- convergence-order test.
#
# History: an earlier version of this test only checked stability (finite,
# bounded error), because a real bug (excise_state_reset!, since
# removed) made the moving-boundary error
# look like a genuine, unfixable ~1-1.5 order deficit. The error norm excludes
# the excised interior, which is not part of the physical numerical domain;
# this convergence test therefore checks the active-domain moving-boundary
# discretization rather than the auxiliary values stored inside the hole.
#
# With the real bug fixed, a moving excision boundary (orbiting or
# translating) converges at essentially the same order as the static case --
# this test asserts that directly, the same way test_convergence.jl asserts
# static order. Kept deliberately cheap (small n, short tmax), matching
# test_convergence.jl's own philosophy -- this suite runs on CPU by default
# (Pkg.test()), where the n=144/tmax=5 range this was originally validated
# against takes minutes per
# run instead of seconds.

@testset "Moving excision boundary (convergence order)" begin

    l = 100.0
    Rout = 3l/2  # pinned explicitly rather than left at Params' own default
                 # (types.jl) -- see test_convergence.jl's own Rout comment.
    op, alg, CFL = Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53(), 0.3
    expected_order = 3.0
    R_orbit_test = 5.0

    # Fixed RK-step count, not a fixed tmax -- see test_convergence.jl's own
    # N_STEPS comment for why: `nt`'s internal RoundUp makes the actual final
    # time reached vary across a resolution sweep when tmax is held fixed,
    # confounding the convergence-order measurement independent of anything
    # else going on.
    N_STEPS = 5

    # Safe resolution floor, computed dynamically (not hardcoded) since
    # r_exc is still under active tuning in src/types.jl -- mirrors solve()'s
    # own @smart_assert clearance bound (src/solve.jl), with a 20% buffer.
    r_exc_now = Wavezone.Params(n=8, l=l, tmax=1.0).r_exc
    bw = 4  # DP52's boundary_width
    budget = l/2 - (R_orbit_test + r_exc_now)
    h_max = budget / ((2*bw+3)*1.2)
    n_floor = ceil(Int, 1 + l/h_max)
    ns = [n for n in (40,52,64,80) if n >= n_floor]

    function order_for(R_orbit)
        hs = Float64[]
        errors = Float64[]
        for n in ns
            h_n = l/(n-1)
            tmax_n = N_STEPS*CFL*h_n
            prob = Wavezone.WaveProblem(Wavezone.PlaneWaveIC(); l=l, tmax=tmax_n, Rout=Rout)
            result = Wavezone.solve(prob, op, alg; n=n, CFL=CFL, save=false, excise=true, R_orbit=R_orbit)
            @test isfinite(result.final_L2_error)
            @test isfinite(result.final_Linf_error)
            push!(hs, h_n)
            push!(errors, result.final_L2_error)
        end
        x = log.(hs); y = log.(errors)
        xm, ym = sum(x)/length(x), sum(y)/length(y)
        return sum((x .- xm).*(y .- ym)) / sum((x .- xm).^2)
    end

    @testset "orbiting (R_orbit=$R_orbit_test)" begin
        order = order_for(R_orbit_test)
        @test order >= expected_order - 0.75  # floor only -- better than expected_order is fine, see test_convergence.jl
    end

    @testset "translating (v_b=0.301, Gabbard thesis Sec 5.5's value)" begin
        # excision_center/excision_velocity overridden via a Ref -- a plain
        # closure over a non-const global fails GPU kernel compilation
        # ("unsupported use of an undefined name").
        V_B = Ref(0.301)
        Wavezone.excision_center(t,params) = Wavezone.ThreeVector(V_B[]*t, 0.0, 0.0)
        Wavezone.excision_velocity(t,params) = Wavezone.ThreeVector(V_B[], 0.0, 0.0)

        order = order_for(0.0)
        @test order >= expected_order - 0.75  # floor only -- better than expected_order is fine, see test_convergence.jl

        # Put the stock orbiting definitions back. Redefining a Wavezone method
        # from a test file changes it for the rest of the process, not just
        # this testset, so leaving the translating version installed hands
        # every later test a translating boundary while it believes it asked
        # for an orbiting one. Not hypothetical: it silently corrupted the CPU
        # reference in the GPU parity test's excision case -- the GPU half
        # runs in its own process and was unaffected -- so it surfaced as a
        # CPU/GPU mismatch rather than as a wrong answer here.
        Wavezone.excision_center(t,params) = Wavezone.ThreeVector(
            params.R_orbit*cos(params.ω*t), params.R_orbit*sin(params.ω*t), 0.0)
        Wavezone.excision_velocity(t,params) = Wavezone.ThreeVector(
            -params.R_orbit*params.ω*sin(params.ω*t),
             params.R_orbit*params.ω*cos(params.ω*t), 0.0)
    end

end
