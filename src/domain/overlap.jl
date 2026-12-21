# Overset (overlapping-grid) coupling of the cube and the body-fitted inner
# shell: `solve(...; shell_glue=:overlap)`, `params.shell_overlap`.
#
# The shared-surface glue (src/domain/mortar.jl) puts the cube's cut surface ON
# the shell's outer surface, r_exc = R3_out, and couples the two through the
# Kozdon–Wilcox spherical-harmonic mortar. Here the cube's sphere sits INSIDE
# the shell, r_exc = R3_out - shell_gap*h, and each side reads the other's
# volume where it needs a boundary value:
#
#   * the cube's crossings (on r_exc) take the shell's state, interpolated in
#     the shell's (s,p,q) coordinates at the crossing (`overlap_donor_fill!`);
#   * the shell's outer ring (on R3_out) takes the cube's state, interpolated on
#     the Cartesian grid at the ring node (`shell_overlap_update!`);
#   * the cube's band below r_exc is filled from the shell exactly as under the
#     mortar (`ShellInterior`).
#
# Both transfers are local tensor-product Lagrange interpolation on the device:
# no host work and no per-step rebuild for a moving body, because the crossings
# are re-found from the level set every stage. What is given up is the mortar's
# adjointness; no energy estimate is claimed for either coupling.

# Transfer degree: `overlap_degree(op)` (the boundary order b, preference
# override `overlap_degree`); window placement: `window_lo_expr` and
# `RING_WINDOW` (all in src/operators/abstract.jl).

"""
    cube_interp(U, params, x, y, z, [side,] ::Val{deg}) -> state

Tensor-product Lagrange interpolation of the cube array `U` (n,n,n) at the
Cartesian point `(x,y,z)`. Same structure as `inner_shell_interp` (nested
accumulation, two-argument `+` folds, a fixed `(deg+1)^3` read window clamped
into the grid), for the same GPU reasons.

Without `side` (or `side === nothing`) the window is centered (`window_lo_expr`).
With a 3-vector `side`, the window is ONE-SIDED per axis: it starts at the node
at or below the point and extends toward +index where `side[a] ≥ 0`, and ends at
the node at or above it and extends toward -index otherwise (`RING_WINDOW`'s
outward rule). The point stays inside the window either way, so this is still
interpolation. Only the window's offset varies with `side`, never its shape
(the src/backend.jl rule).
"""
@inline cube_interp(U, params, x, y, z, v::Val) = cube_interp(U, params, x, y, z, nothing, v)
Base.@propagate_inbounds @generated function cube_interp(U, params, x, y, z, side, ::Val{deg}) where deg
    np = deg + 1
    onesided = !(side <: Nothing)

    function wexpr(m, usym)
        num = Expr[]
        den = 1.0
        for j in 1:np
            j == m && continue
            push!(num, :($usym - $(Float64(j-1))))
            den *= (m - j)
        end
        :(*($(num...)) * $(1/den))
    end

    wx = [Symbol(:wx_, m) for m in 1:np]
    wy = [Symbol(:wy_, m) for m in 1:np]
    wz = [Symbol(:wz_, m) for m in 1:np]
    lfold(v) = length(v) == 1 ? v[1] : :($(lfold(v[1:end-1])) + $(v[end]))

    body = Any[]
    push!(body, :((n, h, l) = (params.n, params.h, params.l)))
    # Fractional grid indices, inverting `coord`: x = (i-1)h - l/2.
    for (k, c, f, b, u, wv) in ((1, :x, :fx, :bx, :ux, wx), (2, :y, :fy, :by, :uy, wy), (3, :z, :fz, :bz, :uz, wz))
        push!(body, :($f = ($c + l/2)/h + 1))
        lo = onesided ?
            :(side[$k] >= 0 ? unsafe_trunc(Int, floor($f)) : unsafe_trunc(Int, ceil($f)) - $deg) :
            window_lo_expr(f, deg)
        push!(body, :($b = clamp($lo, 1, n - $deg)))
        push!(body, :($u = $f - $b))
        for m in 1:np
            push!(body, :($(wv[m]) = $(wexpr(m, u))))
        end
    end
    for a in 1:np
        for b in 1:np
            zs = [:($(wz[c]) * U[bx + $(a-1), by + $(b-1), bz + $(c-1)]) for c in 1:np]
            push!(body, :(_vz = $(lfold(zs))))
            push!(body, b == 1 ? :(_vy = $(wy[b]) * _vz) : :(_vy = _vy + $(wy[b]) * _vz))
        end
        push!(body, a == 1 ? :(_vx = $(wx[a]) * _vy) : :(_vx = _vx + $(wx[a]) * _vy))
    end
    push!(body, :(_vx))
    Expr(:block, body...)
end

# The cube point on axis line `(i1,i2)` at index `i` along axis `A`, in the
# donor arrays' (i1,i2) convention: x-lines are (yi,zi), y-lines (xi,zi),
# z-lines (xi,yi) -- the same as `SAT_in`'s `donor_pair` reads.
@inline _line_inds(::Val{1}, i, i1, i2) = (i, i1, i2)
@inline _line_inds(::Val{2}, i, i1, i2) = (i1, i, i2)
@inline _line_inds(::Val{3}, i, i1, i2) = (i1, i2, i)

# The donor slot of a crossing at `p`. Slots 1/2 are the LOWER/UPPER crossing
# of body 1 and 3/4 of body 2 (`mortar_donor_slot`), with the body resolved by
# the same nearest-centre partition `donor_pair` uses.
@inline overlap_slot(::OneSphere, p, c, lower::Bool) = lower ? 1 : 2
@inline function overlap_slot(::TwoSpheres, p, c, lower::Bool)
    b1 = _body1_weight(p, c) == one(Data.Number)
    return lower ? (b1 ? 1 : 3) : (b1 ? 2 : 4)
end

"""
    overlap_donor_fill!(op, D, Φ, O34, centers, params, t, geom, ::Val{A})

Overset transfer shell → cube: every crossing of the cube's level set on the
axis-`A` grid lines gets the shell's state interpolated AT the crossing, written
to the donor slot `InterfaceExcisionBC` reads (`D[slot,i1,i2]`, the array the
mortar writes in the shared-surface coupling).

One thread per grid line, scanning it in order, so each slot is written once
and deterministically. A crossing is a change of `Φ > 0` (the kernels'
"outside") between neighbours. Its position comes from `ray_intersection`
started at the outside neighbour, so it is the very crossing `SAT_line`
penalises: `nr + αr` going up, `nl - αl` going down, in index units.
"""
@parallel_indices (i1,i2) function overlap_donor_fill!(op, D, Φ, O34, centers, params, t, geom, ::Val{A}) where A
    @unpack n, h, l = params
    c = excision_center(t, params)
    t1 = (i1 - 1)*h - l/2
    t2 = (i2 - 1)*h - l/2
    for i in 1:n-1
        ia = _line_inds(Val(A), i, i1, i2)
        ib = _line_inds(Val(A), i + 1, i1, i2)
        oa = Φ[ia...] > 0
        ob = Φ[ib...] > 0
        if oa != ob
            if oa       # outside at i, inside at i+1: the lower crossing, reached going up
                α, nb = ray_intersection(op, Φ, ia, 2, A, params)
                s = (nb - 1)*h - l/2 + α*h
            else        # inside at i, outside at i+1: the upper crossing, reached going down
                α, nb = ray_intersection(op, Φ, ib, 1, A, params)
                s = (nb - 1)*h - l/2 - α*h
            end
            p = A == 1 ? (s, t1, t2) : A == 2 ? (t1, s, t2) : (t1, t2, s)
            O, cs = fill_shell(params, p[1], p[2], p[3], O34, centers)
            D[overlap_slot(geom, p, c, oa), i1, i2] =
                inner_shell_interp(O, params, p[1], p[2], p[3], cs, Val(overlap_degree(op)))
        end
    end
    return
end

"""
    launch_overlap_donor_fill!(op, Ubar, Φ, O34, centers, params, t, geom)

All three axis families of the shell → cube transfer, once per stage, before
any RHS kernel reads a donor. `op` is the cube's operator (the one
`ray_intersection` and `SAT_line` use).
"""
@inline function launch_overlap_donor_fill!(op, Ubar, Φ, O34, centers, params, t, geom)
    @unpack n = params
    Dx, Dy, Dz = Ubar.U
    @parallel (1:n,1:n) overlap_donor_fill!(op, Dx, Φ, O34, centers, params, t, geom, Val(1))
    @parallel (1:n,1:n) overlap_donor_fill!(op, Dy, Φ, O34, centers, params, t, geom, Val(2))
    @parallel (1:n,1:n) overlap_donor_fill!(op, Dz, Φ, O34, centers, params, t, geom, Val(3))
    return
end

"""
    shell_overlap_update!(op, Os, Λ, U, params, block, vb, xoff)

Overset transfer cube → shell: shell 3's OUTER radial SAT at `ri = nr3`, against
the cube's state `U` interpolated at the ring node's current position (its
`t = 0` position plus the body's displacement `xoff`). The counterpart of
`shell_interface_update!`, with the donor interpolated rather than projected
and no per-node `tau` rescaling (that corrects the mortar's moment-fitted
quadrature, which this coupling does not use).
"""
@parallel_indices (pi,qi) function shell_overlap_update!(op, Os, Λ, U, params, block, vb, xoff)
    @unpack nr3 = params
    inds = (block, nr3, pi, qi)
    pt = Λ[inds...]
    cov = interface_boundary_covector(pt, Val(:radial), 1)
    # RING_OUTWARD is a compile-time Bool, so only one branch survives.
    side = RING_OUTWARD ? cov : nothing
    Uc = cube_interp(U, params, pt.x[1] + xoff[1], pt.x[2] + xoff[2], pt.x[3] + xoff[3],
                     side, Val(overlap_degree(op)))
    γ2 = params.con_damp*damp_scale_shell(params.damp_peak, params, pt.x)
    Os[end][inds...] += SAT_interface(axis_op(op, Val(:radial)), Os[1][inds...], Uc, cov, params, vb, γ2)
    return
end

"""
    overlap_safety_checks(params, op)

Geometry the overset coupling needs:

  * the cube's sphere lies inside the shell, `R3_in < r_exc < R3_out`;
  * the cube's reads inside r_exc, up to `cube_read_depth(op)*h` deep within a
    step, stay inside the shell's data, `r_exc - R3_in ≥ cube_read_depth(op)*h`;
  * the ring's cube windows read only ACTIVE cube points (outward window,
    `RING_WINDOW`): every node lies at `≥ R3_out - √3 h` from the center, so
    `R3_out - √3 h > r_exc`. Under the centered control window (half-width
    `(deg+1)/2*h`, `√3` times that diagonally) the former, weaker rule applies:
    at most two cells into the shell-filled band, `R3_out - √3(deg+1)h/2 ≥ r_exc - 2h`.
"""
function overlap_safety_checks(params, op)
    @unpack R3_in, R3_out, r_exc, h = params
    @smart_assert R3_in < r_exc < R3_out "overset coupling needs the cube's sphere inside the shell: R3_in=$R3_in < r_exc=$r_exc < R3_out=$R3_out"
    reach = cube_read_depth(op)*h
    @smart_assert r_exc - R3_in >= reach "the cube's reads reach $(reach) inside r_exc=$(r_exc), below the shell's R3_in=$(R3_in): lower R3_in, raise R3_out, or reduce shell_gap"
    if RING_WINDOW == "outward"
        @smart_assert R3_out - sqrt(3)*h > r_exc "the ring's outward cube windows reach to R3_out - √3h = $(R3_out - sqrt(3)*h), not outside the cube's sphere r_exc=$(r_exc), so they would read inactive (shell-filled) points: increase shell_gap above √3"
    else
        w = (overlap_degree(op) + 1)/2*h
        @smart_assert R3_out - sqrt(3)*w >= r_exc - 2h "the ring's cube interpolation stencils (diagonal half-width $(sqrt(3)*w)) reach more than two cells below the cube's sphere r_exc=$(r_exc): increase shell_gap"
    end
    return nothing
end
