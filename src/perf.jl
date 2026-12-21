# Memory/throughput estimate helpers, printed by solve() as a diagnostic.

"""
    memory_estimate(alg::AbstractRKAlgorithm, params; S=ScalarState) -> GB (Float64)

Estimated total device-memory footprint for a run: RK registers plus the
precomputed outer-shell geometry (`Λi`/`sqrtdetmetric`, resident for the
whole run but not part of the RK register count itself).
"""
function memory_estimate(alg::AbstractRKAlgorithm, params; S::Type{<:StateVector}=ScalarState)
    @unpack n, nr, nr2, outer_layers, hyperboloidal_layer,
            embedded_layer = params
    # Shell 2 (params.outer_layers) has its own radial extent; registers.jl
    # sizes it down to one radial point (negligible, not
    # zero) when the flag is off, so this stays exactly right in both states
    # without a separate branch.
    nr2_alloc = outer_layers ? nr2 : 1
    geom_bytes = sizeof(SVector{9,Data.Number}) + sizeof(Data.Number)
    shell1_profile_bytes = embedded_layer ?
        6*nr*n^2*(sizeof(HyperboloidalCoefficients)+sizeof(SVector{3,Data.Number})) :
        sizeof(HyperboloidalCoefficients)+sizeof(SVector{3,Data.Number})
    shell2_profile_bytes = hyperboloidal_layer && !embedded_layer ?
        nr2*sizeof(HyperboloidalCoefficients) : sizeof(HyperboloidalCoefficients)
    return round((sizeof(S)*register_count(alg)*(n^3+6*nr*n^2+6*nr2_alloc*n^2)
                  +sizeof(BoundaryPoint)*(6*nr*n^2+6*nr2_alloc*n^2)
                  +geom_bytes*(6*nr*n^2+6*nr2_alloc*n^2)
                  +shell1_profile_bytes+shell2_profile_bytes)/10^9,sigdigits=2)
end

# Per-axis-resolved stencil footprint of one array read via Grad/Div/BGrad/
# BDiv: one shared center point plus (stencil_width-1) neighbors per axis,
# each axis resolved independently through axis_op -- exactly mirroring how
# slice_inner_array/slice_outer_array themselves resolve per-axis operators
# (src/operators/abstract.jl). This is correct whether `op` is a plain
# operator (all three axes resolve to the same stencil_width, reducing to the
# familiar 3*W-2) or a DirectionalOperator/OuterDirectionalOperator with a
# genuinely different width per axis -- and since axis_op always resolves down
# to a concrete leaf operator, this never hits the MethodError that calling
# stencil_width directly on a composite operator would.
@inline function inner_stencil_footprint(op)
    Wx = stencil_width(axis_op(op, Val(:x)))
    Wy = stencil_width(axis_op(op, Val(:y)))
    Wz = stencil_width(axis_op(op, Val(:z)))
    return Wx + Wy + Wz - 2
end

@inline function outer_stencil_footprint(op)
    Wr = stencil_width(axis_op(op, Val(:radial)))
    Wp = stencil_width(axis_op(op, Val(:p)))
    Wq = stencil_width(axis_op(op, Val(:q)))
    return Wr + Wp + Wq - 2
end

# wtime: elapsed wall time [s] over (nt-10) steps -- the first 10 steps are
# excluded from timing to let compilation/warmup settle.
#
# Bulk-only model (deliberately ignores the O(n^2)/O(nr*n) traffic from
# outer_boundary_update!/inner_face_sync!/outer_face_sync!/SAT_in's boundary
# band -- negligible next to the O(n^3) terms below at any resolution worth
# profiling):
#   - register traffic: reads_and_writes(alg) StateVector touches per point
#     per full step, identical for the inner cube and outer shell since
#     apply_stage! runs the same stage-kernel selection on both (rk/abstract.jl).
#   - inner cube: op.inner's own stencil footprint (resolved per axis, so
#     correct for a DirectionalOperator too) plus one scalar level-set read
#     per point/stage only when excision is enabled.
#   - outer shell: op.outer's stencil footprint over the state and precomputed
#     mapped geometry (`Lambda_i`, volume factor). Hyperboloidal regions also
#     account for their coefficient fields; embedded placement additionally
#     reads the pointwise compact-radial normal.

"""
    effective_throughput(alg::AbstractRKAlgorithm, op::WaveOperator, params, wtime, nt; S=ScalarState) -> GB/s

Effective memory throughput (bytes moved, per the bulk-only model above,
divided by measured wall time) for a run of `nt` timesteps taking `wtime`
seconds. Used by `solve()` as a GPU-performance diagnostic.
"""
function effective_throughput(alg::AbstractRKAlgorithm, op::WaveOperator, params, wtime, nt; S::Type{<:StateVector}=ScalarState)
    @unpack n, nr, nr2, outer_layers, hyperboloidal_layer,
            embedded_layer, excise = params

    shell1_points = 6*n^2*nr
    shell2_points = outer_layers ? 6*n^2*nr2 : 0
    outer_points = shell1_points+shell2_points
    register_bytes = sizeof(S)*reads_and_writes(alg)*(n^3 + outer_points)
    inner_bytes = (sizeof(S)*inner_stencil_footprint(op.inner)+
                   (excise ? sizeof(Data.Number) : 0))*rhs_evals(alg)*n^3
    mapped_geometry_bytes = sizeof(SVector{9,Data.Number})+sizeof(Data.Number)
    shell1_point_bytes = sizeof(S)+mapped_geometry_bytes+
        (embedded_layer ? sizeof(HyperboloidalCoefficients)+
                          sizeof(SVector{3,Data.Number}) : 0)
    shell2_point_bytes = sizeof(S)+mapped_geometry_bytes+
        (hyperboloidal_layer && !embedded_layer ?
         sizeof(HyperboloidalCoefficients) : 0)
    outer_bytes = outer_stencil_footprint(op.outer)*rhs_evals(alg)*
        (shell1_point_bytes*shell1_points+shell2_point_bytes*shell2_points)

    A_eff = (register_bytes + inner_bytes + outer_bytes)/1e9
    wtime_it = wtime/(nt-10)
    return A_eff/wtime_it
end
