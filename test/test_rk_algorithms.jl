# RK algorithm order-of-accuracy tests -- drives the real production stage
# kernels (Wavezone.time_step_with_rhs!, src/rk/abstract.jl) against a
# manufactured, genuinely nonlinear scalar ODE, fully decoupled from the wave
# PDE's spatial discretization. All 9 algorithms.

const RK_ALGORITHMS = [
    Wavezone.RK32(), Wavezone.RK53(), Wavezone.RK94(), Wavezone.RK105(), Wavezone.RK173(),
    Wavezone.RK184(), Wavezone.RK205(), Wavezone.RK33(), Wavezone.RK54(),
]

# Manufactured nonlinear ODE y' = -y^2 + g(t), chosen so y(t) = cos(t) solves
# it exactly (nonlinear in y, unlike a bare linear test equation, so this
# actually exercises the full set of RK order conditions, not just the
# linear-stability ones).
manufactured_g(t) = -sin(t) + cos(t)^2
manufactured_rhs(t, U::Wavezone.StateVector) =
    Wavezone.StateVector((-(c^2) + manufactured_g(t) for c in (U.ψ,U.ψx,U.ψy,U.ψz,U.Ψ))...)

exact_solution(t) = (c = cos(t); Wavezone.StateVector(c,c,c,c,c))

# The RK stage kernels (rk3s_init!/apply_stage!/rk2s_init!/rk2s_stage!) are
# real @parallel_indices kernels -- when the active backend is GPU
# (Wavezone.USE_GPU), they're compiled as actual CUDA kernels and reject plain
# CPU-resident memory outright, so the register arrays here must match
# whichever backend the module was actually initialized with, not be
# hardcoded to CPU. Setting/reading values on a CuCellArray directly isn't
# safe either, since CUDA disallows scalar indexing on device arrays by
# default -- so this mirrors the CPU-staging pattern solve()/registers.jl
# already use for GPU<->CPU transfer: build a plain CPUCellArray,
# populate/read it with ordinary indexing, and copy! its raw .data across
# to/from the real (possibly GPU) register.
cellarray_type() = Wavezone.USE_GPU ? Wavezone.CuCellArray : Wavezone.CPUCellArray

function run_rk_manufactured(alg, ht, tmax)
    rc = Wavezone.register_count(alg)
    CellArrayT = cellarray_type()
    Ss = ntuple(_ -> CellArrayT{Wavezone.ScalarState}(undef,2,2,2), rc)

    staging = Wavezone.CPUCellArray{Wavezone.ScalarState}(undef,2,2,2)
    for idx in eachindex(staging)
        staging[idx] = Wavezone.One   # cos(0) = 1 everywhere
    end
    copy!(Ss[1].data, staging.data)

    # ht/t must be genuine Data.Number, not Float64: a plain Float64 t_stage
    # promotes past whatever precision the GPU kernel's CellArray elements
    # actually are, which CUDA.jl's compiler rejects outright (dynamic
    # dispatch inside a device kernel), rather than merely losing precision.
    ht = Wavezone.Data.Number(ht)
    nt = round(Int, tmax/ht)
    t = zero(Wavezone.Data.Number)
    for _ in 1:nt
        Wavezone.time_step_with_rhs!(alg, Ss, ht, t, manufactured_rhs)
        t += ht
    end

    copy!(staging.data, Ss[1].data)
    computed = staging[1,1,1]
    exact = exact_solution(t)
    diffs = (computed.ψ-exact.ψ, computed.ψx-exact.ψx, computed.ψy-exact.ψy,
             computed.ψz-exact.ψz, computed.Ψ-exact.Ψ)
    return maximum(abs.(diffs))
end

# Least-squares log-log slope across the step-size refinements (more robust
# to any single noisy pair than a single-ratio estimate).
function observed_order(hts, errors)
    x = log.(hts)
    y = log.(errors)
    xm, ym = sum(x)/length(x), sum(y)/length(y)
    return sum((x .- xm).*(y .- ym)) / sum((x .- xm).^2)
end

@testset "RK algorithm order-of-accuracy tests" begin

    # For the order-5 schemes (RK105/RK205), global error ~ht^5 gets small
    # enough below ht~0.01 (~1e-9) that per-step roundoff accumulation starts
    # competing with truncation error and flattens the observed log-log
    # slope. Staying at 0.2-0.025 keeps every scheme comfortably above that
    # noise floor while still resolving 4 refinements.
    hts = [0.2, 0.1, 0.05, 0.025]
    tmax = 1.0

    for alg in RK_ALGORITHMS

        name = Wavezone.rk_name(alg)
        expected_order = Wavezone.rk_order(alg)

        @testset "$name" begin
            errors = [run_rk_manufactured(alg, ht, tmax) for ht in hts]
            @test all(isfinite, errors)
            order = observed_order(hts, errors)
            # A 4-point numerical slope estimate has some step-size-choice
            # sensitivity per scheme, so the tolerance is a bit looser than
            # the ~0.2 most schemes land within.
            @test order ≈ expected_order atol=0.4
        end

    end

end
