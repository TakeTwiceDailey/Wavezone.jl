# GPU profiling helper for Wavezone, built on CUDA.jl's own built-in profiler
# (CUDA.@profile), which uses CUPTI directly -- no external nsys/ncu install
# needed. Run with the GPU backend selected (LocalPreferences.toml or
# WaveConfig.toml don't need editing for this).
#
# Usage:
#   julia --project=. scripts/profile_gpu.jl
#
# Edit the parameters below to profile a different operator/algorithm/
# resolution/mass combination. What this reports:
#   - one @parallel_indices kernel per row (inner_rhs_update!, outer_rhs_
#     update!, face syncs, boundary update, ...)
#   - Total time and Calls, plus a mean±std (min..max) time distribution
#   - device-side (actual GPU busy time) vs host-side (CUDA API call
#     overhead, e.g. cuStreamSynchronize/cuLaunchKernel) breakdown
#
# For hardware-level detail beyond kernel timing -- occupancy, achieved
# memory bandwidth, register/local-memory usage, warp stall reasons -- the
# next step up is NVIDIA Nsight Compute (`ncu`)/Nsight Systems (`nsys`),
# which CUDA.jl can also drive via `CUDA.@profile external=true`, but these
# require the Nsight tools installed separately; see the reference link at the bottom.

using Wavezone, CUDA

@assert Wavezone.USE_GPU "Switch LocalPreferences.toml to backend=\"GPU\" and restart Julia before profiling."

# --- parameters: edit these to profile a different case ---------------------
const N          = 76              # inner-cube grid resolution
const CFL        = 0.8
const MASS       = 0.0
const OPERATOR   = Wavezone.Asymmetric(Wavezone.DP84())
const ALGORITHM  = Wavezone.RK205()
const NREP       = 10               # number of total_rhs_update! calls to profile
const EXCISE     = true             # matches solve()'s own default -- see the
                                     # Φ-initialization note below for why this
                                     # matters a lot, not just cosmetically.

@eval Wavezone begin

function _profile_total_rhs_update(op, alg, n, CFL, m, nrep, excise)
    params = Params(n=n, l=100.0, CFL=CFL, m=m, tmax=1.0, excise=excise)
    wop = op isa WaveOperator ? op : WaveOperator(op)
    ic = PlaneWaveIC()

    Us, Os, Λgeom, Φ, U_CPU, O_CPU, Λgeom_CPU, Φ_CPU,
        Os2, Λgeom2, O2_CPU, Λgeom2_CPU,
        Os3, Λgeom3, O3_CPU, Λgeom3_CPU, Ubar, Ubar_CPU = GPU_allocations(alg, params)
    t_stage = 0.0

    # Φ (the excision level-set field) drives inner_rhs_update!'s
    # fast/slow/excised branch selection. It used to need manual
    # initialization here (GPU_allocations' raw `undef` memory otherwise
    # made branch choice read garbage, understating inner_rhs_update!'s real
    # cost by ~25x at n=76) -- total_rhs_update! now refreshes Φ itself at
    # the start of every call, so that's no longer this
    # script's concern; `excise` only needs to reach Params.
    CUDA.synchronize()

    # Warm up / compile first, so the profiled trace isn't dominated by
    # one-time kernel compilation.
    total_rhs_update!(wop, ic, Us, Os, Λgeom, Φ, params, t_stage, Os2, Λgeom2, Os3, Λgeom3, Ubar)
    CUDA.synchronize()

    println("Profiling total_rhs_update! -- ", operator_name(wop.inner), " + ", rk_name(alg),
            ", n=", n, ", CFL=", CFL, ", m=", m, ", excise=", excise, ", ", nrep, " calls")
    println()

    result = CUDA.@profile begin
        for _ in 1:nrep
            total_rhs_update!(wop, ic, Us, Os, Λgeom, Φ, params, t_stage, Os2, Λgeom2, Os3, Λgeom3, Ubar)
        end
    end
    show(stdout, MIME"text/plain"(), result)
    println()
end

end # @eval Wavezone

Wavezone._profile_total_rhs_update(OPERATOR, ALGORITHM, N, CFL, MASS, NREP, EXCISE)

println()
println("For deeper hardware-level profiling (occupancy, memory throughput,")
println("register/local-memory usage): https://cuda.juliagpu.org/stable/development/profiling/")
