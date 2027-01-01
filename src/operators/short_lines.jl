# The rows of the cut grid lines, and short lines between two excised bodies or a body and a cube face.
#
# An embedded line needs 2b points for its two closures of width b: 16 for D9-4, 12 for D7-3, 8 for D5-2 and 4 for
# D3-1. A line between two bodies, or between a body and a cube face, can have fewer than its operator needs. It then takes the widest narrower operator
# that fits (`line_operators`), so 4 points are enough whatever the operator. The whole line takes the same operator,
# so each line is still one SBP operator with its own norm.
#
# The operators of a hierarchy share one set of tables (`line_offsets`, `line_Qm`, ...): their rows stacked, the
# grid's own operator first, each padded to its stencil width. An entry without weight reads the point itself, so a
# line's rows read nothing beyond its ends (D3-1's closure rows list 5 points, and a line can end at a face after 4). A kernel picks a row (`cut_line`) and never an operator, so the stencil sums are the same for every line,
# and a line long enough for the grid's operator uses exactly that operator's rows.

module ShortLineTables
end

# The narrower operators a short line can take, widest first.
const SHORT_LINE_KERNELS = (DP73(), DP52(), DP31())

"""
    line_operators(op) -> Tuple

The operator `op` and the narrower ones its short cut lines step down to, widest first.
"""
function line_operators end

"""The fewest points a cut grid line may have: what its narrowest operator needs."""
min_line_points(op) =
    maximum(ax -> 2*boundary_width(last(line_operators(axis_op(op, ax)))), (Val(:x), Val(:y), Val(:z)))

_pad(p::SVector{M}, ::Val{P}) where {M,P} = SVector{P,Data.Number}(ntuple(i -> i <= M ? p[i] : zero(Data.Number), P))

"""The matrices `rows(k)` of the kernels `ks`, stacked, each padded with `z` to `W` columns."""
function _stack_rows(rows, ks, W, z)
    M = reduce(vcat, map(ks) do k
        A = rows(k)
        [j <= size(A, 2) ? A[i,j] : z for i in 1:size(A, 1), j in 1:W]
    end)
    return SMatrix{size(M, 1),W}(Tuple(M))
end

"""As `_stack_rows`, for entries that are polynomials in α, padded to a common degree."""
function _stack_poly(table, ks, W)
    P = maximum(k -> length(eltype(table(k))), ks)
    return _stack_rows(k -> map(p -> _pad(p, Val(P)), Array(table(k))), ks, W, zero(SVector{P,Data.Number}))
end

function _stack_norm(ks)
    P = maximum(k -> length(eltype(Halpha_table(k))), ks)
    v = reduce(vcat, map(k -> [_pad(p, Val(P)) for p in Halpha_table(k)], ks))
    return SVector{length(v)}(v)
end

# Per row, how many cells its point lies above the closure's end node below, and below the one above; -1 where the
# row carries no boundary on that side.
function _stack_depth(ks)
    v = reduce(vcat, map(ks) do k
        b = boundary_width(k)
        [SVector(s in sat_zero_range_l(k) ? -1 : s - 1, s in sat_zero_range_r(k) ? -1 : 2b + 1 - s) for s in 1:2b+1]
    end)
    return SVector{length(v)}(v)
end

# The stencil offsets of `k`, with 0 for the entries that no table gives a weight.
function _weighted_offsets(k)
    used(j, i) = any(t -> !iszero(t(k)[i,j]), (Qmalpha_table, Qpalpha_table, S_table, e_coeffs_table))
    off = offsets_table(k)
    return [used(j + 1, i) ? off[i,j] : 0 for i in axes(off, 1), j in axes(off, 2)]
end

_centered_table(k) = (Qpalpha_table(k) .+ Qmalpha_table(k))./2

for K in (DP21, DP31, DP42, DP52, DP63, DP73, DP84, DP94,
          DP42Dispersive, DP52Dispersive, DP63Dispersive, DP73Dispersive)
    k  = K()
    ks = [k; [j for j in SHORT_LINE_KERNELS if boundary_width(j) < boundary_width(k)]]
    # The kernels use the grid operator's penalty and dissipation strengths on every line.
    @assert all(j -> tau_sat(j) == tau_sat(k) && eps_diss(j) == eps_diss(k), ks)
    W  = stencil_width(k)
    both = (:Asymmetric, :Centered)
    for (fs, name, tab) in (((:line_offsets => both,), :offsets, _stack_rows(_weighted_offsets, ks, W - 1, 0)),
                            ((:line_S => both,),       :S,  _stack_rows(S_table, ks, W, zero(Data.Number))),
                            ((:line_e => both,),       :e,  _stack_poly(e_coeffs_table, ks, W)),
                            ((:line_H => both,),       :H,  _stack_norm(ks)),
                            ((:line_depth => both,),   :depth, _stack_depth(ks)),
                            ((:line_Qm => (:Asymmetric,),), :Qm, _stack_poly(Qmalpha_table, ks, W)),
                            ((:line_Qp => (:Asymmetric,),), :Qp, _stack_poly(Qpalpha_table, ks, W)),
                            ((:line_Qm => (:Centered,), :line_Qp => (:Centered,)), :Qc,
                             _stack_poly(_centered_table, ks, W)))
        table = Symbol(name, :_, nameof(K))
        Core.eval(ShortLineTables, :(const $table = $tab))
        for (f, schemes) in fs, T in schemes                    # a GlobalRef, as `@table`
            @eval @inline $f(::$T{$K}) = $(GlobalRef(ShortLineTables, table))
        end
    end
    for T in (Asymmetric, Centered)
        @eval @inline line_operators(::$T{$K}) = $(Tuple(T(j) for j in ks))
    end
end

"""
    cut_grad1d(op, f, Uslice, row, h)
    cut_div1d(op, v, Uslice, row, h)
    cut_dissipation1d(op, Uslice, row)

`grad1d`, `div1d` and `dissipation1d` on a cut grid line, from its `CutRow`.
"""
Base.@propagate_inbounds @inline function cut_grad1d(op, f, Uslice, row::CutRow, h)
    coeffs = map(c -> evalpoly(row.α, c), line_Qm(op)[row.sid,:])
    sum(coeffs .* f.(Uslice))/evalpoly(row.α, line_H(op)[row.sid])/h
end

Base.@propagate_inbounds @inline function cut_div1d(op, v, Uslice, row::CutRow, h)
    coeffs = map(c -> evalpoly(row.α, c), line_Qp(op)[row.sid,:])
    sum(coeffs .* v.(Uslice))/evalpoly(row.α, line_H(op)[row.sid])/h
end

Base.@propagate_inbounds @inline cut_dissipation1d(op, Uslice, row::CutRow) =
    sum(line_S(op)[row.sid,:] .* Uslice)/evalpoly(row.α, line_H(op)[row.sid])
