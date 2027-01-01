# Dispatchable spatial-operator hierarchy.
#
# Each finite-difference scheme is a concrete singleton subtype of
# AbstractSpatialOperator, selected by ordinary Julia dispatch. Every
# operators/dp*.jl file wraps its coefficient tables and private helpers in
# their own module (so identically-named internals across schemes don't
# collide when multiple schemes are loaded at once) and exposes its public
# interface via methods on its singleton type, defined right after the module
# in the same file.
#
# Required interface for a concrete (non-composite) operator kernel `k`
# (a SpatialOperatorKernel, e.g. DP52 -- see below):
#   operator_name(k)          -> String
#   stencil_width(k)          -> Int
#   boundary_width(k)         -> Int
#   boundary_order(k)         -> Int  (derived: boundary_width/2)
#   alpha_range(k)            -> (αmin, αmax)
#   tau_sat(k)                -> Float64
#   eps_diss(k)                -> Float64
#   offsets_table(k)          -> the operator's `offsets` SMatrix
#   H_table(k) / Halpha_table(k) -> plain / alpha-polynomial SBP norm weights
#   B_table(k)                -> the operator's `Bα` SMatrix (alpha-polynomial
#                                  boundary operator; Qtp+Qtm^T = B is the SBP
#                                  identity generalized to an embedded/cut
#                                  boundary at fractional position alpha)
#   S_table(k), Qmalpha_table(k), Qpalpha_table(k) -> the dissipation rows and
#                                  the alpha-polynomial rows of H D- and H D+,
#                                  which short_lines.jl stacks for the cut lines
#   dissipation1d(k, Uslice, h, n, i)              -> Float64   (+ embedded overload)
#   zero_interpolation(k, ϕ, inds, dir)            -> Float64   (order-dependent, NOT shared across operators)
# plus, on the wrapped Asymmetric{K}/Centered{K} (never on the bare kernel --
# see below):
#   grad1d(op, f, Uslice, h, n, i)                 -> Float64   (+ embedded overload: grad1d(op, f, Uslice, intl, intr, h, i))
#   div1d(op, v, Uslice, h, n, i)                  -> Float64   (+ embedded overload)
# The embedded overloads define the scheme on one cut line, with intl = (αl, nl) and
# intr = (αr, nr). The tests use them; the kernels read the same rows from short_lines.jl.
#
# grad1d/div1d are deliberately distinct: for Asymmetric{K}, Grad uses the
# "minus" (backward-biased) stencil while Div uses the "plus" (forward-biased)
# stencil -- this upwind/downwind pairing is what makes the asymmetric
# SBP-SAT discretization energy-stable. They are not the same computation,
# even though both operate on a single pre-sliced 1D window.

"""
    @table Impl.name

A reference to the operator module's constant `Impl.name` that lowers to a
`GlobalRef`, exactly as the module's own code reads it, rather than to a
`getglobal(Impl, :name)` call.

This is a GPU requirement, not style. The tables above Julia's
inline-constant size (~256 bytes: `offsets`, `e_coeffs`, `Hα`, `Bα`) cannot be
folded at inference, so the qualified `Impl.name` form reaches codegen as a
`getglobal` call. Julia <= 1.12.6 still emitted that as a constant; 1.12.7 and
1.13 emit a run-time binding lookup, which no GPU kernel can contain:
`InvalidIRError: unsupported use of an undefined name (use of
'Wavezone.DP52Impl.offsets')`. A `GlobalRef` to a `const` is unaffected -- the
operator modules' own stencil code (`Dm_coeffs[...]`) compiled throughout.
"""
macro table(ex)
    (ex isa Expr && ex.head === :. && ex.args[2] isa QuoteNode) ||
        error("@table expects `Module.name`, got $ex")
    return GlobalRef(Core.eval(__module__, ex.args[1]), ex.args[2].value)
end

"""
    AbstractSpatialOperator

Supertype of the spatial operators that [`solve`](@ref) accepts. Create one by wrapping a
kernel, as in `Asymmetric(DP52())`.
"""
abstract type AbstractSpatialOperator end

"""
    CenteredOperator

Supertype of the operators that use one centered stencil for both gradients and
divergences; see [`Centered`](@ref).
"""
abstract type CenteredOperator   <: AbstractSpatialOperator end

"""
    AsymmetricOperator

Supertype of the upwind operators, which use a backward-biased stencil for gradients and a
forward-biased one for divergences; see [`Asymmetric`](@ref).
"""
abstract type AsymmetricOperator <: AbstractSpatialOperator end

"""
    SpatialOperatorKernel

Supertype of the finite-difference schemes `DP21` to `DP94`, which hold the coefficients.
Wrap a kernel in [`Asymmetric`](@ref) or [`Centered`](@ref) to use it.

# Adding a kernel

A new kernel `k` needs these methods:

- `operator_name(k)`, `stencil_width(k)`, `boundary_width(k)`
- `alpha_range(k)`: range of boundary offsets, as `(αmin, αmax)`
- `tau_sat(k)`, `eps_diss(k)`: penalty and dissipation strength
- `offsets_table(k)`, `H_table(k)`, `Halpha_table(k)`, `B_table(k)`: stencil offsets, norm
  weights on a plain and on an embedded boundary, and boundary operator
- `e_coeffs_table(k)`, `S_table(k)`, `Qmalpha_table(k)`, `Qpalpha_table(k)`,
  `sat_zero_range_l(k)`, `sat_zero_range_r(k)`: the rows of a cut line, for its boundary state,
  dissipation and derivatives
- `dissipation1d(k, ...)`, `zero_interpolation(k, ...)`

It also needs `grad1d` and `div1d` for the wrapped operator, `Asymmetric{K}` or
`Centered{K}`, and a place in the list of kernels in `src/operators/short_lines.jl`. The files
`src/operators/dp*.jl` are examples.
"""
abstract type SpatialOperatorKernel end

# Asymmetric{K}/Centered{K} are zero-field parametric singletons (like
# Val{T}), so the @generated _slice_axis/_slice_outer_axis functions'
# `op.instance` trick still works once axis_op resolves down to one. Every
# interface function except grad1d/div1d is identical between the two
# schemes (same SBP boundary-closure tables, since those are purely
# geometric, independent of upwind direction), so those forward generically
# to the wrapped K() kernel here. grad1d/div1d cannot be generic -- each
# operators/dp*.jl file defines its own, calling into that file's private
# Dmx/Dpx-family (asymmetric) or Dc_xx-family (centered) functions.

"""
    Asymmetric(kernel)

The upwind scheme for a [`SpatialOperatorKernel`](@ref) such as `DP52()`. This is the
scheme to use.

It takes gradients with a backward-biased stencil and divergences with the matching
forward-biased one, and adds the dissipation that belongs to the pair.
"""
struct Asymmetric{K<:SpatialOperatorKernel} <: AsymmetricOperator end
Asymmetric(::K) where {K<:SpatialOperatorKernel} = Asymmetric{K}()

"""
    Centered(kernel)

The scheme that uses one centered stencil for both gradients and divergences.

It is meant for comparisons. The test suite and the published results use
[`Asymmetric`](@ref), which represents short waves better.
"""
struct Centered{K<:SpatialOperatorKernel} <: CenteredOperator end
Centered(::K) where {K<:SpatialOperatorKernel} = Centered{K}()

operator_name(::Asymmetric{K})    where K = operator_name(K())
stencil_width(::Asymmetric{K})    where K = stencil_width(K())
boundary_width(::Asymmetric{K})   where K = boundary_width(K())
alpha_range(::Asymmetric{K})      where K = alpha_range(K())
tau_sat(::Asymmetric{K})          where K = tau_sat(K())
eps_diss(::Asymmetric{K})         where K = eps_diss(K())
offsets_table(::Asymmetric{K})    where K = offsets_table(K())
e_coeffs_table(::Asymmetric{K})   where K = e_coeffs_table(K())
H_table(::Asymmetric{K})          where K = H_table(K())
Halpha_table(::Asymmetric{K})     where K = Halpha_table(K())
B_table(::Asymmetric{K})          where K = B_table(K())
sat_zero_range_l(::Asymmetric{K}) where K = sat_zero_range_l(K())
sat_zero_range_r(::Asymmetric{K}) where K = sat_zero_range_r(K())

Base.@propagate_inbounds @inline dissipation1d(::Asymmetric{K}, Uslice, n, i) where K = dissipation1d(K(), Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::Asymmetric{K}, Uslice, intl, intr, i) where K = dissipation1d(K(), Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::Asymmetric{K}, ϕ, inds, dir) where K = zero_interpolation(K(), ϕ, inds, dir)

"""
    boundary_order(op) -> Int

The operator's BOUNDARY CLOSURE order `p`.

**Derived, never tuned.** `p = boundary_width / 2` holds for every kernel in the
family, and agrees with the `DP_<interior>-<boundary>` naming independently:

    DP21 DP31 | DP42 DP52 (+disp) | DP63 DP73 (+disp) | DP84 DP94
    bw  2   2 |  4   4            |  6   6            |  8   8
    p   1   1 |  2   2            |  3   3            |  4   4

Two independent sources agreeing is why this is a derivation rather than a table
to maintain: a kernel whose width and name disagreed would be caught by
`test_operators.jl` rather than silently mis-sizing the interface.
"""
boundary_order(op::AbstractSpatialOperator) = boundary_width(op) ÷ 2
boundary_order(k::SpatialOperatorKernel)    = boundary_width(k)  ÷ 2

"""
    fill_degree(op) -> Int

Lagrange degree for the shell -> cube volume fill (transfer iii).

**The surface transfer feeds a PENALTY, the volume fill feeds a STENCIL.** `region_alpha_min(op)` is documented as the read floor -- the
deepest cell an active point's closure can see -- so filled cells are read, and
a fill error `eps` enters a derivative as `eps/h`. Matching the closure's own
`O(h^p)` truncation then wants interpolation order `p + 1`, i.e. degree `p`.

⚠ **PROVISIONAL, and in tension with experience.** The extrapolation-era finding
was that any order ABOVE the closure order was unstable (the extrapolant was
hard-capped there, with degree 2 diverging at sum|c| = 7.00, 3.80 and 3.29
alike). That mechanism may not transfer -- extrapolation amplifies, interpolation
from the shell's own grid does not -- but it is a real prior. A perturbation
probe confirmed the band is read with ~1/h response, but `1/h` does NOT separate
a derivative from the SAT penalty (whose `eps = tau*e/(H_alpha*h)` carries the
same power), so the mechanism is not settled by it. The deciding experiment is a
degree sweep judged on CONVERGENCE ORDER plus a long fixed-resolution stability
run.

Replaces `SHELL_FILL_DEGREE = 7`, whose own docstring called it "calibrated
rather than derived". That 7 was set by an error-CONSTANT measurement at one
geometry; under this scheme nothing exceeds the closure's accuracy.
"""
fill_degree(op) = boundary_order(op)

"""
    overlap_degree(op) -> Int

Lagrange degree of the two overset SURFACE transfers (`overlap_donor_fill!`,
`shell_overlap_update!`): the boundary order `b`, like `fill_degree`.

Both feed SAT targets, where an error `δ` enters the solution at `O(δ)` with no
`1/h` loss, so degree `b` (error `h^(b+1)`) matches the `b+1` the coupled scheme
converges at. The former fixed degree 5 exceeded that by
3/2/1 orders for DP52/DP73/DP94 and, through its wider window, forced a larger
shell gap. Measured in the 2D testbed (2026-11-18, six
rungs each): degree b against 5 changed no order and no
long-run stability for any of the three operators.
"""
overlap_degree(op) = boundary_order(op)

"""
    window_lo_expr(f, deg)

Where an interpolation window of `deg+1` nodes starts, as an expression in the
fractional 1-based node index `f`. It is used by the `@generated` interpolants:
the fill, its directional derivative, and both overset transfers.

Odd degrees (an even node count) are centered, `floor(f) - (deg-1)/2`, so the
point lies in the middle cell. An even degree cannot be centered on a cell; its
window is centered on the nearest node, `round(f) - deg/2`, so the point is at
most half a cell from the window's center.
"""
window_lo_expr(f, deg) = iseven(deg) ?
    :(unsafe_trunc(Int, floor($f + 0.5)) - $(deg ÷ 2)) :
    :(unsafe_trunc(Int, floor($f)) - $((deg - 1) ÷ 2))

operator_name(::Centered{K})    where K = operator_name(K()) * "_centered"
stencil_width(::Centered{K})    where K = stencil_width(K())
boundary_width(::Centered{K})   where K = boundary_width(K())
alpha_range(::Centered{K})      where K = alpha_range(K())
tau_sat(::Centered{K})          where K = tau_sat(K())
eps_diss(::Centered{K})         where K = eps_diss(K())
offsets_table(::Centered{K})    where K = offsets_table(K())
e_coeffs_table(::Centered{K})   where K = e_coeffs_table(K())
H_table(::Centered{K})          where K = H_table(K())
Halpha_table(::Centered{K})     where K = Halpha_table(K())
B_table(::Centered{K})          where K = B_table(K())
sat_zero_range_l(::Centered{K}) where K = sat_zero_range_l(K())
sat_zero_range_r(::Centered{K}) where K = sat_zero_range_r(K())

Base.@propagate_inbounds @inline dissipation1d(::Centered{K}, Uslice, n, i) where K = dissipation1d(K(), Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::Centered{K}, Uslice, intl, intr, i) where K = dissipation1d(K(), Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::Centered{K}, ϕ, inds, dir) where K = zero_interpolation(K(), ϕ, inds, dir)

operator_type_name(::CenteredOperator)   = "centered"
operator_type_name(::AsymmetricOperator) = "asymmetric"

# Conservative stencil width for the coarse fast/slow level-set region branch
# (the `if φ > boundary_width + 1 ...` check in the RHS update): when a
# composite operator mixes different boundary_width values per axis, this
# must be the max across the relevant axes so that no axis's stencil reaches
# into the excised region. Composite operator types override this in
# operators/directional.jl; a plain operator simply answers its own
# boundary_width for every axis.
@inline max_boundary_width(op::AbstractSpatialOperator) = boundary_width(op)

# Conservative (most permissive) αmin for the same coarse region branch, so a
# point isn't prematurely zeroed out if any axis's operator would still want
# to extrapolate it. A plain operator just answers its own alpha_range.
@inline region_alpha_min(op::AbstractSpatialOperator) = alpha_range(op)[1]

"""
    cube_read_depth(op)

How far inside the cube's cut surface, in cells, the cube needs filled data
within one step: the shell that fills the excised band must reach at least this
deep (`overlap_safety_checks`, `inner_shell_safety_checks`).

Derived, not calibrated:
  * a closure reads only its endpoint inside the surface, which lies within
    `|alpha_min|` cells along its grid line, so within `|alpha_min|` radially;
    every other point a closure reads is outside;
  * a cell deeper than that can still be revealed during the step, and it must
    then carry a full stage history (state reset at the step start, rate filled
    at every stage). The surface moves at most one cell per step, which
    `solve()` asserts (`R_orbit*ω*ht/h <= 1`).

So `|alpha_min| + 1`. This replaces `max_boundary_width(op)`, the closure
WIDTH. That is not a depth (closures read outward), and it forced the collar to
`(bw + shell_gap)h`, twice what DP94 needs. The earlier order loss from a
half-cell fill cut (`excised_state`, src/core/rhs.jl) is the second term: cells
between `|alpha_min|` and `|alpha_min| + 1` are revealed within a step.
"""
@inline cube_read_depth(op) = abs(region_alpha_min(op)) + 1

# --- axis/region resolution -------------------------------------------------
#
# axis_op(op, axis) resolves which concrete operator handles a given axis.
# The fallback below makes any plain (non-composite) operator answer the same
# for every axis -- i.e. "isotropic": the same scheme used everywhere, which
# is today's behavior and remains the default.
@inline axis_op(op::AbstractSpatialOperator, ::Val) = op

# --- generic 3-axis composition (core code, NOT part of the per-operator interface) ---
#
# Defined once, generically, over whichever operator(s) axis_op resolves to
# per direction -- this is what makes per-axis/per-region operator mixing
# (WaveOperator/DirectionalOperator) possible without every concrete
# operator needing to know about composition.

"""
    CutRow(sid, α, αl, αr, cutl, cutr)

A cut point's place on one of its three grid lines, from `cut_line`: its row `sid` of the
line's stacked tables (`src/operators/short_lines.jl`), the offset `α` that row takes, and the
offsets of the crossings below (`αl`) and above (`αr`). `cutl` and `cutr` say whether the line
ends at an excised surface on that side, as opposed to a cube face, where the offset is 0 and the
penalty belongs to `inner_face_sync!`.
"""
struct CutRow{T}
    sid::Int
    α::T
    αl::T
    αr::T
    cutl::Bool
    cutr::Bool
end
const CutRows = NTuple{3,CutRow{Data.Number}}

"""
    Grad(op, f, Ux, Uy, Uz, params, xi, yi, zi)

Gradient of scalar field `f`, one 1D stencil per axis (`grad1d`, via
`axis_op`), evaluated at grid index `(xi, yi, zi)`.
"""
Base.@propagate_inbounds @inline function Grad(op, f, Ux, Uy, Uz, params, xi, yi, zi)
    @unpack h, n = params
    (grad1d(axis_op(op, Val(:x)), f, Ux, h, n, xi),
     grad1d(axis_op(op, Val(:y)), f, Uy, h, n, yi),
     grad1d(axis_op(op, Val(:z)), f, Uz, h, n, zi))
end

Base.@propagate_inbounds @inline function Grad(op, f, Ux, Uy, Uz, params, rows::CutRows)
    @unpack h = params
    (cut_grad1d(axis_op(op, Val(:x)), f, Ux, rows[1], h),
     cut_grad1d(axis_op(op, Val(:y)), f, Uy, rows[2], h),
     cut_grad1d(axis_op(op, Val(:z)), f, Uz, rows[3], h))
end

"""
    Div(op, vx, vy, vz, Ux, Uy, Uz, params, xi, yi, zi)

Divergence of vector field `(vx, vy, vz)`, one 1D stencil per axis
(`div1d`, via `axis_op`), evaluated at grid index `(xi, yi, zi)`.
"""
Base.@propagate_inbounds @inline function Div(op, vx, vy, vz, Ux, Uy, Uz, params, xi, yi, zi)
    @unpack h, n = params
    div1d(axis_op(op, Val(:x)), vx, Ux, h, n, xi) +
    div1d(axis_op(op, Val(:y)), vy, Uy, h, n, yi) +
    div1d(axis_op(op, Val(:z)), vz, Uz, h, n, zi)
end

Base.@propagate_inbounds @inline function Div(op, vx, vy, vz, Ux, Uy, Uz, params, rows::CutRows)
    @unpack h = params
    cut_div1d(axis_op(op, Val(:x)), vx, Ux, rows[1], h) +
    cut_div1d(axis_op(op, Val(:y)), vy, Uy, rows[2], h) +
    cut_div1d(axis_op(op, Val(:z)), vz, Uz, rows[3], h)
end

"""
    Dissipation(op, Ux, Uy, Uz, params, xi, yi, zi)

Artificial dissipation term, summed over axes with each axis's own
`eps_diss` coefficient (resolved per axis via `axis_op`, so a composite
operator can use a different dissipation strength per direction).
"""
Base.@propagate_inbounds @inline function Dissipation(op, Ux, Uy, Uz, params, xi, yi, zi)
    @unpack h, n = params
    opx, opy, opz = axis_op(op, Val(:x)), axis_op(op, Val(:y)), axis_op(op, Val(:z))
    # eps_diss is applied per axis (not once for the whole op) so a mixed
    # composite operator can have a different dissipation coefficient per
    # direction, matching how the stencil formula itself is already resolved
    # per axis via axis_op.
    (eps_diss(opx)*dissipation1d(opx, Ux, n, xi) +
     eps_diss(opy)*dissipation1d(opy, Uy, n, yi) +
     eps_diss(opz)*dissipation1d(opz, Uz, n, zi)) / h
end

Base.@propagate_inbounds @inline function Dissipation(op, Ux, Uy, Uz, params, rows::CutRows)
    @unpack h = params
    opx, opy, opz = axis_op(op, Val(:x)), axis_op(op, Val(:y)), axis_op(op, Val(:z))
    (eps_diss(opx)*cut_dissipation1d(opx, Ux, rows[1]) +
     eps_diss(opy)*cut_dissipation1d(opy, Uy, rows[2]) +
     eps_diss(opz)*cut_dissipation1d(opz, Uz, rows[3])) / h
end

"""
    SAT_in(op, ic, Ux, Uy, Uz, params, rows, inds, t, Ubar)

Sum of the three per-direction `SAT_line` embedded/excision-boundary
penalty terms (`SAT_line` itself is defined in `core/boundary.jl`; only
resolved when `SAT_in` is called, so include order doesn't matter).
"""
Base.@propagate_inbounds @inline function SAT_in(op, ic, Ux, Uy, Uz, params, rows, inds, t, Ubar)
    xi, yi, zi = inds
    rx, ry, rz = rows
    opx, opy, opz = axis_op(op, Val(:x)), axis_op(op, Val(:y)), axis_op(op, Val(:z))
    # Donor states for this point's two crossings on each axis line. Index 1
    # is the LOWER-coordinate crossing and index 2 the upper: for a convex
    # surface a band point on the low side reaches the surface going UP (the
    # `αr` branch, hitting the lower crossing) and one on the high side going
    # DOWN (`αl`, the upper crossing) -- which is the same convention as
    # "αl always names the larger-coordinate crossing". The invalid side is
    # already zeroed (`line_depth`), so both are read unconditionally
    # and no branch is needed.
    Dx, Dy, Dz = Ubar
    geom = excision_geometry(ic)
    dx = donor_pair(geom, Dx, yi, zi, opx, params, rx.αl, rx.αr, rx.sid, inds, (1,0,0), t)
    dy = donor_pair(geom, Dy, xi, zi, opy, params, ry.αl, ry.αr, ry.sid, inds, (0,1,0), t)
    dz = donor_pair(geom, Dz, xi, yi, opz, params, rz.αl, rz.αr, rz.sid, inds, (0,0,1), t)
    sum((
        SAT_line(opx, ic, Ux, params, rx, inds, (1,0,0), t,
                 dx[1], dx[2]),                               # X
        SAT_line(opy, ic, Uy, params, ry, inds, (0,1,0), t,
                 dy[1], dy[2]),                               # Y
        SAT_line(opz, ic, Uz, params, rz, inds, (0,0,1), t,
                 dz[1], dz[2])                                # Z
    ))
end

"""
    donor_pair(geom, D, i1, i2, opa, params, αl, αr, sid, inds, cart, t)

This band point's two donor states, `(Udl, Udr)`, for one axis family.

**One sphere** reads slots 2 and 1 unconditionally, with the invalid side
already zeroed (`line_depth`).

**Two spheres need the body**, because a line can meet both; `overlap_slot`
gives body 1 slots 1:2 and body 2 slots 3:4. The body is resolved from each
CROSSING's own position rather than the band point's, reconstructed here by
exactly the expression `SAT_line` uses for the same crossing -- one formula, so
the two cannot disagree about which sphere a donor belongs to.

**All four slots are read and the body enters as a COEFFICIENT** (src/backend.jl
rule 6: do not vary the per-point array-read shape, vary only the coefficients
applied to a fixed read). Indexing by a data-dependent body would be a smaller
read but a varying one. The extra traffic is two `StateVector`s per axis over
the `O(n^2)` band, against `O(n^3)` work.

The weight cannot become `NaN` even where a side has no crossing and `α` is
`Inf` or `NaN`: it is the result of a COMPARISON, so it is 0 or 1 whatever the
positions are, and the penalty it scales is zeroed by the closure range anyway.
"""
Base.@propagate_inbounds @inline donor_pair(::OneSphere, D, i1, i2, opa, params,
                                            αl, αr, sid, inds, cart, t) =
    (D[2,i1,i2], D[1,i1,i2])

Base.@propagate_inbounds @inline donor_pair(::HarmonicMeanLobes, D, i1, i2, opa, params,
                                            αl, αr, sid, inds, cart, t) =
    (D[2,i1,i2], D[1,i1,i2])

Base.@propagate_inbounds @inline function donor_pair(::TwoSpheres, D, i1, i2, opa, params,
                                                     αl, αr, sid, inds, cart, t)
    @unpack h, l = params
    x, y, z = coord(inds, h, l)
    depth = line_depth(opa)[sid]
    xl = (x,y,z) .- (cart .* ((αl + depth[1])*h))
    xr = (x,y,z) .+ (cart .* ((αr + depth[2])*h))
    c  = excision_center(t, params)
    wl = _body1_weight(xl, c)
    wr = _body1_weight(xr, c)
    (wl*D[2,i1,i2] + (1-wl)*D[4,i1,i2],
     wr*D[1,i1,i2] + (1-wr)*D[3,i1,i2])
end

# 1 when the point belongs to body 1, 0 when it belongs to body 2. Same
# partition as `nearest_body`, written as a weight so it can
# multiply a fixed read.
@inline function _body1_weight(p, c)
    r1 = (p[1]-c[1])^2 + (p[2]-c[2])^2 + (p[3]-c[3])^2
    r2 = (p[1]+c[1])^2 + (p[2]+c[2])^2 + (p[3]+c[3])^2
    return r1 <= r2 ? one(Data.Number) : zero(Data.Number)
end

# Outer-shell (cubed-sphere) analogues, over (radial, p, q) instead of (x, y, z).

"""
    BGrad(op, f, Ur, Up, Uq, params, radial_extent, inds)

Gradient of scalar field `f` in the outer cubed-sphere shell's (radial, p,
q) computational coordinates. Analogue of `Grad` for the inner cube.
"""
Base.@propagate_inbounds @inline function BGrad(op, f, Ur, Up, Uq, params, radial_extent, angular_extent, inds)
    @unpack h = params
    block, ri, pi, qi = inds
    (grad1d(axis_op(op, Val(:radial)), f, Ur, h, radial_extent, ri),
     grad1d(axis_op(op, Val(:p)), f, Up, h, angular_extent, pi),
     grad1d(axis_op(op, Val(:q)), f, Uq, h, angular_extent, qi))
end

"""
    BDiv(op, vs, vp, vq, Ur, Up, Uq, Λi, Λixyz, SqrtDetMetric,
         SqrtDetMetricxyz, params, radial_extent, inds)

Divergence of the outer-shell flux `(vs, vp, vq)` in curvilinear
(radial, p, q) computational coordinates, dividing through by the metric
determinant `SqrtDetMetricxyz`. Analogue of `Div` for the outer shell.
"""
Base.@propagate_inbounds @inline function BDiv(op, vs, vp, vq, Ur, Up, Uq, Λi, Λixyz, SqrtDetMetric, SqrtDetMetricxyz, params, radial_extent, angular_extent, inds)
    @unpack h = params
    block, ri, pi, qi = inds

    Λir = _slice_outer_axis(axis_op(op, Val(:radial)), Λi, Λixyz, radial_extent, ri, inds, Val(2))
    Sr  = _slice_outer_axis(axis_op(op, Val(:radial)), SqrtDetMetric, SqrtDetMetricxyz, radial_extent, ri, inds, Val(2))
    Ds  = div1d(axis_op(op, Val(:radial)), vs, Ur, Λir, Sr, h, radial_extent, ri)

    Λip = _slice_outer_axis(axis_op(op, Val(:p)), Λi, Λixyz, angular_extent, pi, inds, Val(3))
    Sp  = _slice_outer_axis(axis_op(op, Val(:p)), SqrtDetMetric, SqrtDetMetricxyz, angular_extent, pi, inds, Val(3))
    Dp  = div1d(axis_op(op, Val(:p)), vp, Up, Λip, Sp, h, angular_extent, pi)

    Λiq = _slice_outer_axis(axis_op(op, Val(:q)), Λi, Λixyz, angular_extent, qi, inds, Val(4))
    Sq  = _slice_outer_axis(axis_op(op, Val(:q)), SqrtDetMetric, SqrtDetMetricxyz, angular_extent, qi, inds, Val(4))
    Dq  = div1d(axis_op(op, Val(:q)), vq, Uq, Λiq, Sq, h, angular_extent, qi)

    (Ds + Dp + Dq) / SqrtDetMetricxyz
end

# Builds a radial coefficient stencil from the one-dimensional stationary
# profile array. Like the state/geometry slicers below, this is generated so
# GPU compilation sees a literal fixed-size tuple rather than a closure.
Base.@propagate_inbounds @generated function _slice_hyperboloidal_coefficients(op,C,Cxyz,extent,i)
    opi = op.instance
    b = boundary_width(opi)
    N = stencil_width(opi)-1
    elems = ntuple(k -> :(C[i+off[sid,$k]]),N)
    quote
        off = offsets_table(op)
        sid = stencil_id(i,extent,$b)
        (Cxyz,$(elems...))
    end
end

Base.@propagate_inbounds @inline _constant_tuple(x,::NTuple{N,T}) where {N,T} = ntuple(_->x,Val(N))

"""
    HyperboloidalDerivatives(...)

Apply the existing SBP `D-`/`D+` pair to the variable-coefficient layer
system. Scalar tuples of `v` and mapped flux density are formed first, so no
operator-specific multi-array overload is needed and the derivative acts on
the complete coefficient-times-field product.
"""
Base.@propagate_inbounds @inline function HyperboloidalDerivatives(op,Or,Op,Oq,
        C,Cxyz,Λi,Λixyz,SqrtDetMetric,SqrtDetMetricxyz,params,radial_extent,
        angular_extent,inds)

    @unpack h = params
    block,ri,pi,qi = inds

    # Finish each directional reduction before gathering the next geometry
    # stencil. This shortens live GPU temporaries without changing the SBP
    # rows, product fluxes, or order of the three divergence contributions.
    Cr = _slice_hyperboloidal_coefficients(axis_op(op,Val(:radial)),C,Cxyz,radial_extent,ri)
    Λir = _slice_outer_axis(axis_op(op,Val(:radial)),Λi,Λixyz,radial_extent,ri,inds,Val(2))
    Sr = _slice_outer_axis(axis_op(op,Val(:radial)),SqrtDetMetric,SqrtDetMetricxyz,radial_extent,ri,inds,Val(2))
    vr = map(hyperboloidal_v,Or,Cr,Λir)
    Dsv = grad1d(axis_op(op,Val(:radial)),identity,vr,h,radial_extent,ri)
    Fr = map(hyperboloidal_vs,Or,Cr,Λir,Sr)
    DsF = div1d(axis_op(op,Val(:radial)),identity,Fr,h,radial_extent,ri)

    Cp = _constant_tuple(Cxyz,Op)
    Λip = _slice_outer_axis(axis_op(op,Val(:p)),Λi,Λixyz,angular_extent,pi,inds,Val(3))
    Sp = _slice_outer_axis(axis_op(op,Val(:p)),SqrtDetMetric,SqrtDetMetricxyz,angular_extent,pi,inds,Val(3))
    vp_ = map(hyperboloidal_v,Op,Cp,Λip)
    Dpv = grad1d(axis_op(op,Val(:p)),identity,vp_,h,angular_extent,pi)
    Fp = map(hyperboloidal_vp,Op,Cp,Λip,Sp)
    DpF = div1d(axis_op(op,Val(:p)),identity,Fp,h,angular_extent,pi)

    Cq = _constant_tuple(Cxyz,Oq)
    Λiq = _slice_outer_axis(axis_op(op,Val(:q)),Λi,Λixyz,angular_extent,qi,inds,Val(4))
    Sq = _slice_outer_axis(axis_op(op,Val(:q)),SqrtDetMetric,SqrtDetMetricxyz,angular_extent,qi,inds,Val(4))
    vq_ = map(hyperboloidal_v,Oq,Cq,Λiq)
    Dqv = grad1d(axis_op(op,Val(:q)),identity,vq_,h,angular_extent,qi)
    Fq = map(hyperboloidal_vq,Oq,Cq,Λiq,Sq)
    DqF = div1d(axis_op(op,Val(:q)),identity,Fq,h,angular_extent,qi)
    divF = (DsF+DpF+DqF)/SqrtDetMetricxyz

    return (Dsv,Dpv,Dqv),divF
end

"""
    PointwiseHyperboloidalDerivatives(...)

Mapped derivative pair for an embedded layer. Unlike the optimized aligned
provider above, both the coefficients and physical radial normal vary along
all three logical directions and are therefore sliced pointwise. The
continuum flux functions are shared with the aligned provider.
"""
Base.@propagate_inbounds @inline function PointwiseHyperboloidalDerivatives(
        op,Or,Op,Oq,C,Cxyz,N,Nxyz,Λi,Λixyz,SqrtDetMetric,
        SqrtDetMetricxyz,params,radial_extent,angular_extent,inds)

    @unpack h = params
    _,ri,pi,qi = inds
    opr,opp,opq = axis_op(op,Val(:radial)),axis_op(op,Val(:p)),axis_op(op,Val(:q))

    # Keep the variable-coefficient SBP products intact, but reduce one
    # direction at a time to avoid retaining three geometry stencils.
    Cr = _slice_outer_axis(opr,C,Cxyz,radial_extent,ri,inds,Val(2))
    Nr = _slice_outer_axis(opr,N,Nxyz,radial_extent,ri,inds,Val(2))
    Λir = _slice_outer_axis(opr,Λi,Λixyz,radial_extent,ri,inds,Val(2))
    Sr = _slice_outer_axis(opr,SqrtDetMetric,SqrtDetMetricxyz,radial_extent,ri,inds,Val(2))
    vr = map(hyperboloidal_v_normal,Or,Cr,Nr)
    Dsv = grad1d(opr,identity,vr,h,radial_extent,ri)
    Fr = map(hyperboloidal_vs_normal,Or,Cr,Nr,Λir,Sr)
    DsF = div1d(opr,identity,Fr,h,radial_extent,ri)

    Cp = _slice_outer_axis(opp,C,Cxyz,angular_extent,pi,inds,Val(3))
    Np = _slice_outer_axis(opp,N,Nxyz,angular_extent,pi,inds,Val(3))
    Λip = _slice_outer_axis(opp,Λi,Λixyz,angular_extent,pi,inds,Val(3))
    Sp = _slice_outer_axis(opp,SqrtDetMetric,SqrtDetMetricxyz,angular_extent,pi,inds,Val(3))
    vp_ = map(hyperboloidal_v_normal,Op,Cp,Np)
    Dpv = grad1d(opp,identity,vp_,h,angular_extent,pi)
    Fp = map(hyperboloidal_vp_normal,Op,Cp,Np,Λip,Sp)
    DpF = div1d(opp,identity,Fp,h,angular_extent,pi)

    Cq = _slice_outer_axis(opq,C,Cxyz,angular_extent,qi,inds,Val(4))
    Nq = _slice_outer_axis(opq,N,Nxyz,angular_extent,qi,inds,Val(4))
    Λiq = _slice_outer_axis(opq,Λi,Λixyz,angular_extent,qi,inds,Val(4))
    Sq = _slice_outer_axis(opq,SqrtDetMetric,SqrtDetMetricxyz,angular_extent,qi,inds,Val(4))
    vq_ = map(hyperboloidal_v_normal,Oq,Cq,Nq)
    Dqv = grad1d(opq,identity,vq_,h,angular_extent,qi)
    Fq = map(hyperboloidal_vq_normal,Oq,Cq,Nq,Λiq,Sq)
    DqF = div1d(opq,identity,Fq,h,angular_extent,qi)
    divF = (DsF+DpF+DqF)/SqrtDetMetricxyz

    return (Dsv,Dpv,Dqv),divF
end

# Artificial dissipation, outer-shell analogue of Dissipation above, derived
# (not guessed) from Mattsson's flux-split result (Mattsson,
# "Diagonal-norm upwind SBP operators", J. Comput. Phys. 335 (2017), Eq. 20) applied to this PDE's first-order
# reduction directly in curvilinear/computational coordinates.
#
# Dropping ψ,m² (lower order, no spatial-derivative role), state v=(ψx,ψy,
# ψz,Ψ) obeys ∂tv + Σₐ Bᵃ∂ₐv = 0 (a=radial,p,q) where, writing n^a_i :=
# Λi_center[i,a] (= ∂ξᵃ/∂xⁱ, exactly the Λi this codebase already carries):
#
#   Bᵃ = [ 0        n^a  ]     (4x4, ψ-block / Ψ; the ψx,ψy,ψz ↔ Ψ coupling
#         [ (n^a)ᵀ    0  ]      coefficient is Λi[i,a], the same one BGrad/
#                               BDiv already use)
#
# Bᵃ's eigenvalues are ±|n^a| (|n^a|=√(Σᵢ(n^a_i)²)=√(g^aa), the diagonal
# contravariant metric) and 0,0 (the ψ-directions ⊥ n^a). Since (Bᵃ)² =
# [[n^a(n^a)ᵀ,0],[0,|n^a|²]] is already block-diagonal (no ψ↔Ψ block), so is
# its square root |Bᵃ| = R|Λ|Rᵀ -- i.e. even though Bᵃ itself is *pure*
# ψ↔Ψ coupling, |Bᵃ| is *pure* self-coupling:
#
#   |Bᵃ| = [ n^a(n^a)ᵀ/|n^a|      0    ]
#          [        0           |n^a|  ]
#
# So R=I-type self-damping isn't a simplifying heuristic here, it's exactly
# what falls out of the algebra: |Bᵃ| is purely self-coupling, with no ψ↔Ψ
# term (see CHANGELOG.md for the bug this derivation fixed). Per Eq. 20's
# (R⊗H^{-1}S) tensor structure, H^{-1}S acts entrywise per field first
# (dₐ(f):=plain per-axis dissipation1d of field f, no Λi), then |Bᵃ|
# (evaluated at the center point, same locally-frozen-coefficient spirit as
# Λi_center elsewhere) recombines in field-space:
#
#   Ψ's dissipation:  Σₐ |n^a|·dₐ(Ψ)
#   ψᵢ's dissipation: Σₐ (n^a_i/|n^a|)·(n^a·dₐ(ψ))     (ψ damped only along
#                                                         the direction n^a
#                                                         physically aligned
#                                                         with axis a)
#
# ψ itself still gets no term (∂tψ=-Ψ has no spatial-derivative/flux role).

"""
    BDissipation(op, Or, Op, Oq, Λi_center, params, radial_extent, angular_extent, inds)

Artificial dissipation in the outer cubed-sphere shell. Unlike the inner
cube's `Dissipation`, the (ψx,ψy,ψz,Ψ) fields must be recombined through the
local Jacobian `Λi_center` first (see the derivation above) -- summing each
axis's plain per-axis dissipation independently, as `Dissipation` does,
would introduce spurious ψ↔Ψ coupling.
"""
Base.@propagate_inbounds @inline function BDissipation(op, Or, Op, Oq, Λi_center, params, radial_extent, angular_extent, inds)
    @unpack h = params
    block, ri, pi, qi = inds
    opr, opp, opq = axis_op(op, Val(:radial)), axis_op(op, Val(:p)), axis_op(op, Val(:q))

    dr = eps_diss(opr) * dissipation1d(opr, Or, radial_extent, ri)
    dp = eps_diss(opp) * dissipation1d(opp, Op, angular_extent, pi)
    dq = eps_diss(opq) * dissipation1d(opq, Oq, angular_extent, qi)

    nrx,nry,nrz = Λi_center[1,1], Λi_center[2,1], Λi_center[3,1]
    npx,npy,npz = Λi_center[1,2], Λi_center[2,2], Λi_center[3,2]
    nqx,nqy,nqz = Λi_center[1,3], Λi_center[2,3], Λi_center[3,3]

    magr = sqrt(nrx^2 + nry^2 + nrz^2)
    magp = sqrt(npx^2 + npy^2 + npz^2)
    magq = sqrt(nqx^2 + nqy^2 + nqz^2)

    projr = nrx*dr.ψx + nry*dr.ψy + nrz*dr.ψz
    projp = npx*dp.ψx + npy*dp.ψy + npz*dp.ψz
    projq = nqx*dq.ψx + nqy*dq.ψy + nqz*dq.ψz

    ψx_diss = nrx*(projr/magr) + npx*(projp/magp) + nqx*(projq/magq)
    ψy_diss = nry*(projr/magr) + npy*(projp/magp) + nqy*(projq/magq)
    ψz_diss = nrz*(projr/magr) + npz*(projp/magp) + nqz*(projq/magq)

    Ψ_diss = magr*dr.Ψ + magp*dp.Ψ + magq*dq.Ψ

    StateVector(zero(dr.ψ), ψx_diss, ψy_diss, ψz_diss, Ψ_diss) / h
end

"""
    BDivDissipation(op, Ur, Up, Uq, Λi, Λixyz, SqrtDetMetric, SqrtDetMetricxyz,
                    params, radial_extent, angular_extent, inds) -> (div, dissipation)

`BDiv` and the volume-weighted dissipation, for a co-moving shell (`∂tO_shift`).

Per axis, with `n = grad ξ^a` and `J` the volume factor, the dissipation is
`(1/J) √c D √c`, with `D` the operator's own dissipation: `c = J/|n|` on `n·ψ⃗` and
`c = J|n|` on `Ψ`. `√c` stands on both sides of `D`, and `U` is the gradient of the
shell's energy (the shifted state `W`), so this term cannot add energy on any map.
`BDissipation`, used by the static shells, applies its weights at the center point
only and is not bounded that way where the map varies.

With the flux `F = J n·ψ⃗` and `q = √(J|n|)` the weighted fields are `F/q` and `q Ψ`,
so one pass over the metric windows gives both results.
"""
Base.@propagate_inbounds @inline function BDivDissipation(op, Ur, Up, Uq, Λi, Λixyz,
        SqrtDetMetric, SqrtDetMetricxyz, params, radial_extent, angular_extent, inds)
    @unpack h = params
    block, ri, pi, qi = inds
    opr, opp, opq = axis_op(op, Val(:radial)), axis_op(op, Val(:p)), axis_op(op, Val(:q))
    Λr = _slice_outer_axis(opr, Λi, Λixyz, radial_extent, ri, inds, Val(2))
    Sr = _slice_outer_axis(opr, SqrtDetMetric, SqrtDetMetricxyz, radial_extent, ri, inds, Val(2))
    Dr, dr = _axis_div_dissipation(opr, vs, Ur, Λr, Sr, Val(1), h, radial_extent, ri)
    Λp = _slice_outer_axis(opp, Λi, Λixyz, angular_extent, pi, inds, Val(3))
    Sp = _slice_outer_axis(opp, SqrtDetMetric, SqrtDetMetricxyz, angular_extent, pi, inds, Val(3))
    Dp, dp = _axis_div_dissipation(opp, vp, Up, Λp, Sp, Val(2), h, angular_extent, pi)
    Λq = _slice_outer_axis(opq, Λi, Λixyz, angular_extent, qi, inds, Val(4))
    Sq = _slice_outer_axis(opq, SqrtDetMetric, SqrtDetMetricxyz, angular_extent, qi, inds, Val(4))
    Dq, dq = _axis_div_dissipation(opq, vq, Uq, Λq, Sq, Val(3), h, angular_extent, qi)
    return (Dr + Dp + Dq)/SqrtDetMetricxyz, (dr + dp + dq)/(h*SqrtDetMetricxyz)
end
@inline _axis_weight(Λi, S, ::Val{a}) where a = sqrt(S*sqrt(Λi[3a-2]^2 + Λi[3a-1]^2 + Λi[3a]^2))
Base.@propagate_inbounds @inline function _axis_div_dissipation(opa, flux::F, U, Λi, S, ax::Val{a}, h, extent, i) where {F,a}
    f = map(flux, U, Λi, S)
    q = map((l,s)->_axis_weight(l,s,ax), Λi, S)
    dψ = eps_diss(opa)*dissipation1d(opa, map(/, f, q), extent, i)*(S[1]/q[1])
    dΨ = eps_diss(opa)*dissipation1d(opa, map((w,u)->w*u.Ψ, q, U), extent, i)*q[1]
    l = Λi[1]
    return div1d(opa, identity, f, h, extent, i),
           StateVector(zero(dΨ), l[3a-2]*dψ, l[3a-1]*dψ, l[3a]*dψ, dΨ)
end

# --- generic per-axis stencil-window slicing --------------------------------
#
# Builds the (stencil_width(op)-wide, center-first) per-axis stencil window
# using each axis's own operator's offsets table -- generalizes to axes that
# may have different stencil widths under a composite operator.
#
# @generated rather than a runtime ntuple(closure, Val(N)) over a runtime
# axis::Int: that form doesn't reliably compile down to the same GPU code as
# a literal tuple written by hand, and previously caused both a ~2x
# aggregate slowdown and (in an isolated microbenchmark of just the old
# approach) an outright GPU codegen failure -- see CHANGELOG.md. Each
# @generated function here instead emits exactly the hand-unrolled tuple
# literal a human would write for that specific (operator, axis) combination
# -- the compiler never sees a loop, closure, or runtime branch. `op.instance`
# recovers the (zero-field, singleton) operator value from its type, which is
# all @generated has access to; safe here because axis_op has already
# resolved `op` down to one concrete leaf operator by the time these are
# called.

"""
    _slice_axis(op, U, Uxyz, extent, i, inds, ::Val{axis})

`@generated`: builds the `stencil_width(op)`-wide, center-first stencil
window into `U` along `axis`, centered at grid index `i`. See the comment
above for why this must be `@generated` rather than a runtime loop.
"""
Base.@propagate_inbounds @generated function _slice_axis(op, U, Uxyz, extent, i, inds, ::Val{axis}) where axis
    opi = op.instance
    b = boundary_width(opi)
    N = stencil_width(opi) - 1
    elems = ntuple(k -> axis == 1 ? :(U[xi+off[sid,$k],yi,zi]) :
                         axis == 2 ? :(U[xi,yi+off[sid,$k],zi]) :
                                     :(U[xi,yi,zi+off[sid,$k]]), N)
    quote
        off = offsets_table(op)
        sid = stencil_id(i, extent, $b)
        (xi, yi, zi) = inds
        (Uxyz, $(elems...))
    end
end

"""
    _slice_line(op, U, Uxyz, sid, inds, ::Val{axis})

The window of a cut line's row `sid` (`cut_line`), as `_slice_axis`. The entries a
narrower operator does not use have offset 0 and weight 0.
"""
Base.@propagate_inbounds @generated function _slice_line(op, U, Uxyz, sid, inds, ::Val{axis}) where axis
    N = stencil_width(op.instance) - 1
    elems = ntuple(k -> axis == 1 ? :(U[xi+off[sid,$k],yi,zi]) :
                         axis == 2 ? :(U[xi,yi+off[sid,$k],zi]) :
                                     :(U[xi,yi,zi+off[sid,$k]]), N)
    quote
        off = line_offsets(op)
        (xi, yi, zi) = inds
        (Uxyz, $(elems...))
    end
end

"""
    _slice_outer_axis(op, O, Oxyz, extent, i, inds, ::Val{axis})

`@generated` outer-shell analogue of `_slice_axis`, indexing `O` over
`(block, ri, pi, qi)` instead of `(xi, yi, zi)`.
"""
Base.@propagate_inbounds @generated function _slice_outer_axis(op, O, Oxyz, extent, i, inds, ::Val{axis}) where axis
    opi = op.instance
    b = boundary_width(opi)
    N = stencil_width(opi) - 1
    elems = ntuple(k -> axis == 2 ? :(O[block,ri+off[sid,$k],pi,qi]) :
                         axis == 3 ? :(O[block,ri,pi+off[sid,$k],qi]) :
                                     :(O[block,ri,pi,qi+off[sid,$k]]), N)
    quote
        off = offsets_table(op)
        sid = stencil_id(i, extent, $b)
        (block, ri, pi, qi) = inds
        (Oxyz, $(elems...))
    end
end

Base.@propagate_inbounds @inline function slice_inner_array(op, U, Uxyz, params, inds)
    @unpack n = params
    xi, yi, zi = inds
    Ux = _slice_axis(axis_op(op, Val(:x)), U, Uxyz, n, xi, inds, Val(1))
    Uy = _slice_axis(axis_op(op, Val(:y)), U, Uxyz, n, yi, inds, Val(2))
    Uz = _slice_axis(axis_op(op, Val(:z)), U, Uxyz, n, zi, inds, Val(3))
    return Ux, Uy, Uz
end

Base.@propagate_inbounds @inline function slice_inner_array(op, U, Uxyz, params, rows::CutRows, inds)
    Ux = _slice_line(axis_op(op, Val(:x)), U, Uxyz, rows[1].sid, inds, Val(1))
    Uy = _slice_line(axis_op(op, Val(:y)), U, Uxyz, rows[2].sid, inds, Val(2))
    Uz = _slice_line(axis_op(op, Val(:z)), U, Uxyz, rows[3].sid, inds, Val(3))
    return Ux, Uy, Uz
end

Base.@propagate_inbounds @inline function slice_outer_array(op, O, Oxyz, params, radial_extent, angular_extent, inds)
    (block, ri, pi, qi) = inds
    Or = _slice_outer_axis(axis_op(op, Val(:radial)), O, Oxyz, radial_extent, ri, inds, Val(2))
    Op = _slice_outer_axis(axis_op(op, Val(:p)), O, Oxyz, angular_extent, pi, inds, Val(3))
    Oq = _slice_outer_axis(axis_op(op, Val(:q)), O, Oxyz, angular_extent, qi, inds, Val(4))
    # Λi/SqrtDetMetric are no longer sliced here -- only BDiv (operators/
    # abstract.jl) ever reads them, so it slices its own per-axis window
    # directly from the raw Λi/SqrtDetMetric arrays right before each div1d
    # call (see its own comment), instead of this caller pre-gathering all
    # three axes' worth up front and carrying them live across the two BGrad
    # calls (and BDissipation, which needs Or/Op/Oq themselves but not Λi/
    # SqrtDetMetric at all) in ∂tO that don't use them.
    return Or, Op, Oq
end
