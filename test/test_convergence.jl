# Full-PDE convergence capstone -- narrow scope by design (a handful of
# representative operator/algorithm combinations), since the operator-level
# (test_operators.jl) and RK-level (test_rk_algorithms.jl) unit tests already
# give strong, cheap, per-component confidence. This test's job is to catch a
# gross regression (wrong sign, wrong order entirely), not to pin down the
# precise asymptotic rate -- hence the generous tolerance and small
# resolutions/tmax.
#
# expected_order = min(spatial global order, RK order). Spatial global order
# for an SBP scheme with boundary-closure order p_bnd is p_bnd+1 (standard
# SBP-SAT theory -- one order above the boundary truncation, from the energy
# estimate); p_bnd is read off each operator's own name (DP_k-p_bnd) per
# test_operators.jl's OPERATORS table. CFL values are each combo's known-
# stable value (DP52 combos need CFL<=0.3; DP73/DP84 combos are stable at
# CFL=0.8, the project default).

const CONVERGENCE_COMBOS = [
    # (operator, algorithm, CFL, expected_order)
    (Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53(), 0.3, 3.0),   # spatial p_bnd=2 -> order 3; RK order 3
    (Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK94(), 0.3, 3.0),   # spatial order 3; RK order 4 -> min = 3
    (Wavezone.Asymmetric(Wavezone.DP73()), Wavezone.RK184(), 0.8, 4.0),  # spatial p_bnd=3 -> order 4; RK order 4
    (Wavezone.Asymmetric(Wavezone.DP84()), Wavezone.RK205(), 0.8, 5.0),  # spatial p_bnd=4 -> order 5; RK order 5
]

function loglog_slope(hs, errors)
    x = log.(hs)
    y = log.(errors)
    xm, ym = sum(x)/length(x), sum(y)/length(y)
    return sum((x .- xm).*(y .- ym)) / sum((x .- xm).^2)
end

@testset "Full-PDE convergence capstone" begin

    # A closely-spaced 3-point resolution set gives badly inflated slope
    # estimates for the higher-order operators: the per-pair convergence rate
    # genuinely oscillates non-monotonically at nearby coarse resolutions
    # (plausibly a resonance between the plane wave's fixed wavelength and
    # specific grid densities), so 2-3 adjacent points can land on an
    # unrepresentative local slope. A 5-point spread averages this out via
    # least-squares and lands close to the theoretical order. n=32 is also
    # the practical resolution floor: smaller grids can silently produce NaN
    # results on the GPU backend once boundary_width gets large (DP84/DP94
    # use boundary_width=8), since a ParallelStencil/CUDA kernel-launch
    # sizing limit gets exceeded at very small n.
    ns = [32, 40, 52, 64, 80]
    l = 100.0
    Rout = 3l/2  # pinned explicitly rather than left at Params' own default
                 # (types.jl) -- this test was originally validated at 3l/2
                 # and should stay decoupled from that default changing.

    # N_STEPS (a fixed RK-step count), not a fixed tmax: `nt` is internally
    # `round(Int, tmax/ht, RoundUp)`, and since `ht=CFL*h` shrinks with
    # resolution while a flat `tmax` doesn't, the actual final time reached
    # used to vary by ~25% across this n-sweep (non-monotonically) purely
    # from that rounding -- comparing L2 error at different physical times
    # confounds any convergence-order measurement, independent of whatever
    # else is going on. Deriving tmax as N_STEPS*ht per resolution instead
    # makes `tmax/ht` land on an exact integer (up to float roundoff, which
    # RoundUp safely absorbs), so every resolution takes exactly N_STEPS
    # steps and reaches an (almost) identical physical time.
    N_STEPS = 5

    for (op, alg, CFL, expected_order) in CONVERGENCE_COMBOS

        opname = Wavezone.operator_name(op)
        algname = Wavezone.rk_name(alg)

        @testset "$opname + $algname" begin
            hs = Float64[]
            errors = Float64[]
            for n in ns
                h_n = l/(n-1)
                tmax_n = N_STEPS*CFL*h_n
                prob = Wavezone.WaveProblem(Wavezone.PlaneWaveIC(); l=l, tmax=tmax_n, Rout=Rout)
                result = Wavezone.solve(prob, op, alg; n=n, CFL=CFL, save=false, excise=false)
                @test isfinite(result.final_L2_error)
                push!(hs, h_n)
                push!(errors, result.final_L2_error)
            end
            order = loglog_slope(hs, errors)
            # Floor only, no ceiling: a measured order above expected_order is
            # better convergence, not a regression -- don't fail on it.
            @test order >= expected_order - 0.75
        end

    end

end
