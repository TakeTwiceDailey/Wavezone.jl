# Shell 3: a body-fitted equiangular cubed-sphere ANNULUS wrapping an excised
# body. Its inner radial surface carries the physical (absorbing) boundary; its
# outer radial surface couples to the Cartesian grid's embedded excision surface
# through a non-conforming SBP-SAT interface.
#
# Optional: `params.inner_shell` defaults to false and every call site is behind it.
#
# ---------------------------------------------------------------------------
# WHY EQUIANGULAR, AND WHY NOT THE SHELL-1/SHELL-2 MAP
# ---------------------------------------------------------------------------
# `cube_to_sphere_face_point`/`..._point2` are equidistant gnomonic: the logical
# coordinate is the tangent-plane offset, so the angular resolution varies by
# 2.10x between face centre and face corner. Shell 3 uses the EQUIANGULAR map
# (logical coordinate IS the angle, `pt = tan(pi/4 * p_hat)`), which is a
# strictly better trade here and is measured below.
#
# Shell 3 also needs no cube-face blend: both of its radial ends are spheres, so
# `F = sqrt(1+pt^2+qt^2)` is the constant sphere normalization throughout -- the
# same simplification `cube_to_sphere_face_point2` already makes, for the same
# reason.
#
# ---------------------------------------------------------------------------
# THE FEASIBILITY CONDITION -- MEASURE `max_sum`, NEVER AN ARC LENGTH
# ---------------------------------------------------------------------------
# The shell must not silently cut the global timestep. The temptation is to
# require "the shell's minimum grid spacing is at least `h`". DO NOT: that is a
# geometric proxy for the wrong quantity, and it is wrong in both directions
# (pessimistic for the equiangular map, optimistic for the gnomonic one). The
# corner coordinate lines of a cubed sphere meet at 120 degrees, so gradient
# norms and grid spacings are not reciprocals of each other.
#
# `solve.jl` sets `target_dt = CFL*h/max_sum` where `max_sum` is the maximum over
# the grid of `sum_a |grad xi^a|`, the row norms of `Li = L*inv(L'L)` -- see
# `embedded_coordinate_speed_bound`. For an identity map (the Cartesian cube)
# that is EXACTLY 3. So the condition is simply
#
#     the shell is free  <=>  max_sum(shell) <= 3
#
# and `inner_shell_max_sum` below computes precisely that, by the same reduction,
# so the shell and the cube are judged by one functional that cannot drift.
#
# Measured thresholds (thickness `2*bw*h`, counts at the operator minimum
# `2*bw+1`, DP52 `bw=4`): equiangular is free from `R_out/h >= 14.24`, gnomonic
# only from `17.80`.

# The excision-geometry markers (OneSphere/TwoSpheres/HarmonicMeanLobes) and
# their `inner_shell_count`/`excision_geometry` live in src/types.jl: they are
# dispatched on inside `SAT_in` (src/operators/abstract.jl), which is included
# well before this file.

# Per-face direction literals, indexed rather than branched on, so the six
# blocks do not produce divergent control flow across GPU threads. Identical
# tiling to `cube_to_sphere_face_point2` -- shell 3 must agree with the rest of
# the codebase about which block is which.
@inline function _inner_shell_dirs(pt, qt)
    one_ = one(pt)
    return ((one_,-pt,-qt),(qt,one_,pt),(qt,-pt,one_),
            (-qt,-pt,-one_),(qt,-one_,-pt),(-one_,-pt,qt))
end

"""
    inner_shell_face_point(block, params, xa, center) -> (x,y,z)

Shell-3 map: logical `xa = (s,p,q)` to physical `(x,y,z)`, for face `block`
of the equiangular annulus `R3_in <= r <= R3_out` centred on `center`.

Follows the codebase convention that the logical grid spacing is always `h`
with all stretching absorbed into the Jacobian: the radial logical extent is
`L3 = h*(nr3-1)` and each angular one is `La3 = h*(na3-1)`, so `s` runs over
`[0, L3]` and `p`,`q` over `[-La3/2, La3/2]`. That is what keeps
`SAT_interface`'s epsilon and `BDissipation`'s trailing `/h` correct without
a per-shell `h`.
"""
@inline function inner_shell_face_point(block, params, xa, center)

    @unpack nr3, na3, R3_in, R3_out, h = params

    s,p,q = xa[1],xa[2],xa[3]

    L3  = h*(nr3-1)
    La3 = h*(na3-1)

    # Equiangular: the normalized logical coordinate maps linearly onto the
    # face's half-angle, and the gnomonic tangent is taken of THAT. The
    # equidistant maps elsewhere in this file's sibling omit the `tan`.
    pt = tan((pi/4)*(p/(La3/2)))
    qt = tan((pi/4)*(q/(La3/2)))

    r = R3_in + (R3_out - R3_in)*(s/L3)

    x,y,z = _inner_shell_dirs(pt,qt)[block]

    # Constant sphere normalization: both radial ends are spheres, so there is
    # no cube-to-sphere blend to carry (cf. cube_to_sphere_face_point2).
    F = sqrt(1+pt^2+qt^2)

    # SVector, not a tuple and not `[x,y,z]`: ForwardDiff.jacobian requires an
    # array return (cube_to_sphere_face_point2 uses a heap-allocated Vector for
    # this), and an SVector satisfies it without allocating -- which also keeps
    # the map safe to call from a kernel if it ever becomes reachable from one.
    return SVector(center[1],center[2],center[3]) .+ SVector(x,y,z).*(r/F)

end

"""Discrete-grid-index form of `inner_shell_face_point`."""
@inline function inner_shell_face_point(params, inds, center)

    @unpack nr3, na3, R3_in, R3_out, h = params

    block,ri,pi_,qi = inds

    La3 = h*(na3-1)

    s =        h*(ri-1)
    p = -La3/2 + h*(pi_-1)
    q = -La3/2 + h*(qi-1)

    return inner_shell_face_point(block, params, (s,p,q), center)

end

"""
    outer_Jacobian3(params, xmu, inds, center)

Local Jacobian columns `(Xs,Xp,Xq) = d(x,y,z)/d(s,p,q)` of shell 3's map at
grid point `inds`, via `ForwardDiff.jacobian` over `inner_shell_face_point`.
Mirrors `outer_Jacobian2`.

`center` enters the map as a pure translation, so it does not appear in the
Jacobian at all -- it is taken here only so this stays a drop-in analog of the
shell-1/2 forms and so the two-shell (v2) case needs no second signature.
"""
@inline function outer_Jacobian3(params, xmu, inds, center)

    @unpack nr3, na3, h = params

    block,ri,pi_,qi = inds

    La3 = h*(na3-1)

    s =        h*(ri-1)
    p = -La3/2 + h*(pi_-1)
    q = -La3/2 + h*(qi-1)

    xa = @Vec [s,p,q]

    Xa = ForwardDiff.jacobian(xa->inner_shell_face_point(block,params,xa,center),xa)

    t,x,y,z = xmu.data

    return BoundaryPoint(ThreeVector(x,y,z),
                         ThreeVector(Xa[:,1]), ThreeVector(Xa[:,2]), ThreeVector(Xa[:,3]),
                         ThreeVector(0,0,0))

end

"""
    inner_shell_interp_dir(O, params, x, y, z, center, wu, ::Val{deg})

The DIRECTIONAL DERIVATIVE `wu^a ∂_a I[O]` of the same tensor-product Lagrange
interpolant `inner_shell_interp` evaluates, with `wu` given in LOGICAL INDEX
units (so the caller folds in both `1/h` and the inverse Jacobian).

## Why this exists

A body-fitted shell is rigidly attached to a MOVING body, so the fill is a
time-dependent operator: `U_fill(t,x) = I[O(t)](ξ)` with `ξ = x - c(t)`. Its
total time derivative at FIXED `x` is therefore

    ∂t U_fill|_x  =  I[Ȫ](ξ)  -  v·∇_x I[O](ξ)

and the second term is pure chain rule on the moving map. Without it the band
receives `∂t U|_ξ` -- the CO-MOVING rate -- where the Cartesian scheme needs
`∂t U|_x`, an `O(|v| |∇U|)` error that does not refine. Measured before this
existed: the binary ladder floored at order 0.90 against `:iface`'s 2.91, with
the defect flat in `h` (order 0.34).

⚠ The correction belongs on the STATE interpolant, not the rate's. It is the
derivative of what the state fill actually writes, which is what makes the two
fills a consistent pair -- and that consistency is measured, not assumed:
pairing an exact state with the co-moving rate was WORSE than production
(4.28e-4 against 3.25e-4 at n=81), because the mismatch beats either error.

## Why it is a transform and not a re-derivation

Applying the chain rule to whatever `O` holds converts it faithfully, SATs,
dissipation and all -- the transform is a property of the MAP, not of the
physics. Re-deriving a Cartesian rate from an unshifted RHS on the shell grid
would instead hand the band a rate the shell never evolved with, and would
force a choice about whether to include the interface SAT.

## Cost

One pass over the SAME `(deg+1)^3` nodes `inner_shell_interp` reads, with three
weight products instead of one. The node reads dominate, so this is far cheaper
than three separate gradient evaluations, and it never forms the gradient
vector it would then have to contract.
"""
Base.@propagate_inbounds @generated function inner_shell_interp_dir(O, params, x, y, z,
                                                                   center, wu, ::Val{deg}) where deg
    np = deg + 1
    deg == 0 && return :(zero(eltype(O)))

    # Lagrange weight on the equispaced nodes `0:deg`, and its derivative.
    function wexpr(m, usym)
        num = Expr[]; den = 1.0
        for j in 1:np
            j == m && continue
            push!(num, :($usym - $(Float64(j-1))))
            den *= (m - j)
        end
        :(*($(num...)) * $(1/den))
    end
    # d/du of the product rule: one term per omitted factor.
    function dwexpr(m, usym)
        den = 1.0
        for j in 1:np; j == m && continue; den *= (m - j); end
        terms = Any[]
        for k in 1:np
            k == m && continue
            num = Expr[]
            for j in 1:np
                (j == m || j == k) && continue
                push!(num, :($usym - $(Float64(j-1))))
            end
            push!(terms, isempty(num) ? :(1.0) : :(*($(num...))))
        end
        lf(v) = length(v) == 1 ? v[1] : :($(lf(v[1:end-1])) + $(v[end]))
        :($(lf(terms)) * $(1/den))
    end

    ws  = [Symbol(:ws_, m) for m in 1:np];  dws = [Symbol(:dws_, m) for m in 1:np]
    wp  = [Symbol(:wp_, m) for m in 1:np];  dwp = [Symbol(:dwp_, m) for m in 1:np]
    wq  = [Symbol(:wq_, m) for m in 1:np];  dwq = [Symbol(:dwq_, m) for m in 1:np]
    lfold(v) = length(v) == 1 ? v[1] : :($(lfold(v[1:end-1])) + $(v[end]))

    body = Any[]
    push!(body, :((nr3, na3, h) = (params.nr3, params.na3, params.h)))
    push!(body, :((block, sl, pl, ql) = inner_shell_logical(params, x, y, z, center)))
    push!(body, :(La3 = h*(na3-1)))
    push!(body, :(fs = sl/h + 1))
    push!(body, :(fp = (pl + La3/2)/h + 1))
    push!(body, :(fq = (ql + La3/2)/h + 1))
    # ⚠ The clamp MUST match inner_shell_interp's exactly. A different window
    # would differentiate a different polynomial from the one the state fill
    # evaluates, and the pair would stop being consistent -- which is the whole
    # point of doing it this way.
    for (f, b, u, wv, dwv, ext) in ((:fs, :bs, :us, ws, dws, :nr3),
                                    (:fp, :bp, :up, wp, dwp, :na3),
                                    (:fq, :bq, :uq, wq, dwq, :na3))
        push!(body, :($b = clamp($(window_lo_expr(f, deg)), 1, $ext - $deg)))
        push!(body, :($u = $f - $b))
        for m in 1:np
            push!(body, :($(wv[m])  = $(wexpr(m, u))))
            push!(body, :($(dwv[m]) = $(dwexpr(m, u))))
        end
    end

    # Three accumulators: derivative in s, in p, in q. All share the node reads.
    for a in 1:np
        for b in 1:np
            qs  = [:($(wq[c])  * O[block, bs + $(a-1), bp + $(b-1), bq + $(c-1)]) for c in 1:np]
            dqs = [:($(dwq[c]) * O[block, bs + $(a-1), bp + $(b-1), bq + $(c-1)]) for c in 1:np]
            push!(body, :(_vq  = $(lfold(qs))))
            push!(body, :(_dvq = $(lfold(dqs))))
            push!(body, b == 1 ? :(_vp  = $(wp[b])  * _vq)  : :(_vp  = _vp  + $(wp[b])  * _vq))
            push!(body, b == 1 ? :(_dvp = $(dwp[b]) * _vq)  : :(_dvp = _dvp + $(dwp[b]) * _vq))
            push!(body, b == 1 ? :(_vpq = $(wp[b])  * _dvq) : :(_vpq = _vpq + $(wp[b])  * _dvq))
        end
        push!(body, a == 1 ? :(_ds = $(dws[a]) * _vp)  : :(_ds = _ds + $(dws[a]) * _vp))
        push!(body, a == 1 ? :(_dp = $(ws[a])  * _dvp) : :(_dp = _dp + $(ws[a])  * _dvp))
        push!(body, a == 1 ? :(_dq = $(ws[a])  * _vpq) : :(_dq = _dq + $(ws[a])  * _vpq))
    end
    push!(body, :(wu[1]*_ds + wu[2]*_dp + wu[3]*_dq))
    Expr(:block, body...)
end

"""
    inner_shell_logical(params, x, y, z, center) -> (block, s, p, q)

Closed-form inverse of `inner_shell_face_point`. Nothing else in the repo
inverts a cube-to-sphere map; this is needed to locate a Cartesian point
inside the shell (transfer (iii), the volume fill).

Invertible in closed form precisely because the equiangular map's `F` is a
function of the angles alone -- unlike `cube_to_sphere_face_point`, whose
blend puts `r` inside `F`. Face selection is by largest-|component|, written
as an indexed lookup rather than a branch.
"""
@inline function inner_shell_logical(params, x, y, z, center)

    @unpack nr3, na3, R3_in, R3_out, h = params

    dx = x - center[1]
    dy = y - center[2]
    dz = z - center[3]

    r = sqrt(dx^2 + dy^2 + dz^2)

    ax, ay, az = abs(dx), abs(dy), abs(dz)

    # Which face owns this direction: the axis of largest |component|, and its
    # sign. Written as arithmetic on the comparisons so there is no branch.
    block = ax >= ay ?
                (ax >= az ? (dx > 0 ? 1 : 6) : (dz > 0 ? 3 : 4)) :
                (ay >= az ? (dy > 0 ? 2 : 5) : (dz > 0 ? 3 : 4))

    # Invert the direction tuple of `_inner_shell_dirs`: on each face one
    # component is +-1 and the other two are +-pt, +-qt.
    pt, qt = _inner_shell_untangle(block, dx, dy, dz)

    La3 = h*(na3-1)
    L3  = h*(nr3-1)

    p = (La3/2)*atan(pt)/(pi/4)
    q = (La3/2)*atan(qt)/(pi/4)
    s = L3*(r - R3_in)/(R3_out - R3_in)

    return (block, s, p, q)

end

# Companion to `_inner_shell_dirs`: recover `(pt,qt)` from a direction vector
# known to lie on face `block`. Each entry divides by the component the forward
# map set to +-1 -- the largest in magnitude by construction, so the division is
# always the numerically safe one.
#
# Derived entry by entry from `_inner_shell_dirs`, and verified by the
# round-trip test rather than by inspection: four of the six were transposed in
# the first draft of this table and looked entirely reasonable. Each comment
# gives the forward tuple it inverts.
@inline function _inner_shell_untangle(block, dx, dy, dz)
    return ((-dy/dx, -dz/dx),      # ( 1, -pt, -qt)
            ( dz/dy,  dx/dy),      # ( qt,  1,  pt)
            (-dy/dz,  dx/dz),      # ( qt, -pt,  1)
            ( dy/dz,  dx/dz),      # (-qt, -pt, -1)
            ( dz/dy, -dx/dy),      # ( qt, -1, -pt)
            ( dy/dx, -dz/dx))[block]   # (-1, -pt,  qt)
end

# ---------------------------------------------------------------------------
# Feasibility / sizing
# ---------------------------------------------------------------------------

"""
    inner_shell_max_sum(op_shell, R_in, R_out, nr3, na3, h) -> Float64

`max` over the shell of `sum_a |grad xi^a|` -- the SAME reduction
`embedded_coordinate_speed_bound` applies to shell 1, and the quantity
`solve.jl` divides into `CFL*h` to get the timestep. The Cartesian cube's
value is exactly 3.

Host-only and analytic (it builds the Jacobian from the map rather than from
an allocated geometry array), so it can be called during sizing, before
anything is allocated. `flat_coordinate_speed_bound` is its runtime twin and
must agree with it; a disagreement means the shell was built differently from
how it was sized.
"""
function inner_shell_max_sum(R_in, R_out, nr3, na3, h)

    L3  = h*(nr3-1)
    La3 = h*(na3-1)

    worst = 0.0

    # Face 1 alone: the six blocks are the same map composed with a signed
    # permutation of (x,y,z), which cannot change a singular value.
    for ri in 1:nr3, pi_ in 1:na3, qi in 1:na3
        s =        h*(ri-1)
        p = -La3/2 + h*(pi_-1)
        q = -La3/2 + h*(qi-1)

        Lam = ForwardDiff.jacobian(
            xa -> begin
                pt = tan((pi/4)*(xa[2]/(La3/2)))
                qt = tan((pi/4)*(xa[3]/(La3/2)))
                r  = R_in + (R_out - R_in)*(xa[1]/L3)
                F  = sqrt(1+pt^2+qt^2)
                SVector(one(pt),-pt,-qt).*(r/F)
            end, SVector(s,p,q))

        Lami = Lam * inv(Lam'*Lam)
        worst = max(worst, sum(norm(Lami[:,a]) for a in 1:3))
    end

    return worst

end

"""Cartesian cube's own value of the same functional -- an identity map."""
const CUBE_MAX_SUM = 3.0

"""
    inner_shell_min_angular_spacing(R_in, na3) -> Float64

Finest realised angular spacing anywhere on the shell: the nearest-neighbour
distance on the INNER ring (smallest radius) at the face corner (where the
equiangular map is tightest). Measured from the map, not from a `kappa`
formula -- see this file's header on why no analytic spacing proxy is trusted.
"""
function inner_shell_min_angular_spacing(R_in, na3)

    # Unit-sphere face points at radius R_in; the radial factor is a pure
    # scaling so one ring is enough.
    @inline function ring(i, j)
        pt = tan((pi/4)*((2*(i-1)/(na3-1)) - 1))
        qt = tan((pi/4)*((2*(j-1)/(na3-1)) - 1))
        F  = sqrt(1+pt^2+qt^2)
        return SVector(one(pt),-pt,-qt).*(R_in/F)
    end

    worst = Inf
    for i in 1:na3, j in 1:na3
        i < na3 && (worst = min(worst, norm(ring(i+1,j) - ring(i,j))))
        j < na3 && (worst = min(worst, norm(ring(i,j+1) - ring(i,j))))
    end
    return worst

end

"""
    inner_shell_geometry(op_shell, R_in, R_out_max, h; nmax=61)
        -> (R_out, nr3, na3, max_sum, cfl_penalty)

Single source of truth for the shell's geometry.

**The shell is a COLLAR of fixed point count whose thickness shrinks with the
grid.** `nr3 = 2*bw+1` -- the operator minimum -- at every resolution, with

    R_out = min(R_in + 2*bw*h, R_out_max)

so the radial spacing is exactly `h` wherever there is room for it, and finer
only where `R_out_max` squeezes the collar. Adding radial points as the grid
refines would be the wrong move: the shell only ever needs enough points for
the operator to close, and everything beyond that buys nothing while costing
timestep.

**`R_in` is fixed across a convergence ladder; `R_out` is not, and must not be
confused with it.** `R_in` is the absorber -- the physical edge of the domain,
so moving it changes the problem. `R_out` is an internal SEAM between the
shell and the cube, both discretizing the same physics, so it is free to move
with resolution. That distinction exists only because the shell exists; before
it, the excision radius was the physical edge.

`R_out_max` is a fixed physical ceiling, NOT a per-resolution clearance
formula. This matters and was got wrong once: a cap written as
`R_orbit - 5.5h` RELAXES under refinement (its margin is counted in cells), so
the collar got squeezed at coarse resolution and then expanded into the new
room, making `R_out` rise before it fell. A ceiling is a bound to respect, not
a target to occupy -- `R_out` should never increase under refinement.

⚠ **Do not restore either previous objective.**
  * "largest counts with `max_sum <= 3`" -- treated "incur no timestep
    penalty" as the goal with resolution as the leftover, and used `<= 3` as a
    HARD constraint, which is a cliff: the balanced `(11,11)` measured
    `max_sum = 3.003`, over by one part in a thousand, and was rejected for a
    lopsided `(9,12)`. Result: `nr3 = 9` at every rung with the shell's
    physical spacing FROZEN while `h` fell 1.67x, which floors the ladder.
  * "fixed thickness, grow `nr3` to keep `dr ~ h`" -- refines correctly but
    adds points the shell does not need (`nr3` 9->11, `dr/h = 0.909`).

The timestep cost is an OUTPUT, not a constraint: `cfl_penalty` is reported
and `solve()` checks it against `params.max_cfl_penalty`. On the sized binary
geometry it is 1.34 at the coarsest rung and 1.00 from n=128 up.

`max_cfl_penalty` must stay >= ~1.4: at n=96 the collar wants to be `2*bw*h`
= 16.8 wide but `R_out_max` allows 11.4, so the shell is *forced* finer than
the cube there. That is the operator's minimum width being a large fraction of
the room between absorber and orbit at coarse resolution -- not a tuning knob.
"""
function inner_shell_geometry(op_shell, R_in, R_out_max, h; nmax=61)

    bw = max_boundary_width(op_shell)
    lo = 2*bw + 1

    @smart_assert R_out_max > R_in > 0 "inner shell needs 0 < R_in < R_out_max"

    # The collar wants exactly `2*bw` intervals at spacing `h`; the ceiling may
    # squeeze it thinner, never wider.
    R_out = min(R_in + 2*bw*h, R_out_max)

    # `nr3` is then the operator minimum by construction: thickness <= 2*bw*h
    # gives dr = thickness/(2*bw) <= h. The loop is kept so the invariant is
    # enforced rather than asserted in a comment.
    nr3 = lo
    while nr3 < nmax && (R_out-R_in)/(nr3-1) > h
        nr3 += 1
    end

    na3 = lo
    while na3 < nmax && inner_shell_min_angular_spacing(R_in, na3) > h
        na3 += 1
    end

    ms = inner_shell_max_sum(R_in, R_out, nr3, na3, h)

    return (R_out=R_out, nr3=nr3, na3=na3, max_sum=ms,
            cfl_penalty=max(1.0, ms/CUBE_MAX_SUM))

end

"""
    flat_coordinate_speed_bound(geom, nr3, na3) -> max_sum

Runtime twin of `inner_shell_max_sum`: the same `max` over the shell of
`sum_a |grad xi^a|`, but read off the BUILT geometry (`geom.Li`) rather than
recomputed from the map. `c = 1` and the shell is never hyperboloidal, so the
per-axis speed is just the gradient norm and none of
`embedded_coordinate_speed_bound`'s `HyperboloidalCoefficients` algebra
applies -- but the reduction, and the column convention for reading the flat
`SVector{9}`, are deliberately identical to it.

The two must agree with `inner_shell_geometry`'s design-time value. A
disagreement means the shell was BUILT differently from how it was SIZED,
which no convergence test would catch and this comparison does.
"""
function flat_coordinate_speed_bound(geom, nr3, na3)

    max_sum = zero(Data.Number)

    for block in 1:6, ri in 1:nr3, pi_ in 1:na3, qi in 1:na3
        K = geom.Λi[block,ri,pi_,qi]
        local_sum = zero(Data.Number)
        # (1,4,7) indexes the three COLUMNS of the flattened 3x3 -- the same
        # convention embedded_coordinate_speed_bound uses, and the columns of
        # Li really are the grad(xi^a): Li' * L = I by construction.
        for first_index in (1,4,7)
            local_sum += sqrt(K[first_index]^2+K[first_index+1]^2+K[first_index+2]^2)
        end
        max_sum = max(max_sum,local_sum)
    end

    return max_sum

end

"""
    inner_shell_safety_checks(ic, params, op)

Setup-time geometry checks for shell 3. A no-op unless `params.inner_shell`.

What is asserted here is only what CANNOT be paid for. The spacing condition
deliberately is NOT among them: a shell that binds the timestep is a bounded,
reported trade , checked against
`params.max_cfl_penalty` later in `solve()` once the geometry is built.
"""
function inner_shell_safety_checks(ic, params, op)

    @unpack inner_shell, nr3, na3, R3_in, R3_out, l, h, R_orbit = params

    # The interface condition on the CARTESIAN cut surface has no data source
    # without the shell: `Ubar` would stay identically zero and the surface
    # would impose a vanishing incoming characteristic -- a well-behaved,
    # silent, wrong answer. Checked before the early return, so it fires for
    # the combination that omits the shell rather than the one that has it.
    @smart_assert !(excision_bc(ic) isa InterfaceExcisionBC) || inner_shell "excision_bc is InterfaceExcisionBC but inner_shell=false: the interface has no donor without shell 3"
    @smart_assert !(interior_fill(ic) isa ShellInterior) || inner_shell "interior_fill is ShellInterior but inner_shell=false: there is no shell to interpolate from"

    inner_shell || return nothing

    bw = max_boundary_width(op)

    # The shell's OUTER surface is coupled to the CARTESIAN CUT SURFACE, which
    # only exists under excision. Without it the mortar has no A side at all --
    # `mortar_cut_points` would return an empty list and the interface would
    # silently impose nothing.
    # (`params.excise` rather than a bare unpacked name: SmartAsserts cannot
    # expand a lone Symbol as its expression.)
    @smart_assert params.excise "inner_shell=true requires excise=true: the interface's other side IS the Cartesian cut surface"

    # The operator must fit at all -- this one is structural, not a trade.
    @smart_assert nr3 >= 2*bw "nr3=$nr3 is too small for the shell-3 radial SBP closure (needs >= $(2*bw))"
    # 2*bw is the true minimum: the two closures then meet with no interior row,
    # and the SBP identity still holds exactly (it fails at 2*bw-1).
    @smart_assert na3 >= 2*bw "na3=$na3 is too small for the shell-3 angular SBP closure (needs >= $(2*bw))"

    @smart_assert R3_out > R3_in > 0 "shell 3 needs 0 < R3_in < R3_out, got R3_in=$R3_in R3_out=$R3_out"

    # Overset coupling (src/domain/overlap.jl): the cube's sphere sits inside
    # the shell, and its crossings read the shell only through the interface
    # donors, so the cut surface must be the interface condition.
    if params.shell_overlap
        @smart_assert excision_bc(ic) isa InterfaceExcisionBC "shell_glue=:overlap delivers the shell's state to the cube's crossings as interface donors; the IC's excision_bc must be InterfaceExcisionBC, got $(typeof(excision_bc(ic)))"
        overlap_safety_checks(params, op)
    end

    # The CARTESIAN cut surface must clear the cube seam by the stencil-reach
    # margin of excision_safety_checks: along a grid line, the cut's embedded
    # closure and the face's SBP closure (bw points each) need interior between.
    margin = (2*bw+3)*h
    if params.shell_overlap
        # Overlap (2026-11-11): the cut is the cube's sphere r_exc = R3_out −
        # shell_gap·h, INSIDE the shell, not R3_out -- the R3_out form below is
        # the mortar's, where the two coincide, and it over-constrained the
        # overlap by shell_gap cells (it refused DP94 at collar 10/3, n = 131).
        # The binary IC asserts the same r_exc margin (excision_safety_checks);
        # it is repeated here so every IC gets it.
        @unpack r_exc = params
        @smart_assert l/2 - (R_orbit + r_exc) >= margin "the cube's cut sphere r_exc=$r_exc leaves $(l/2-(R_orbit+r_exc)) to the cube seam, below the stencil margin $margin"
        # What reaches past R3_out is the ring's cube interpolation
        # (`shell_overlap_update!`): a (deg+1)^3 window that extends deg cells
        # outward from the ring node (outward window, RING_WINDOW), or
        # (deg+1)/2 cells either way (centered control), √3 that diagonally.
        # It must lie inside the cube, so the window is never clamped against
        # the face. One more cell of slack.
        deg = overlap_degree(op)
        reach = (sqrt(3)*(RING_WINDOW == "outward" ? deg : (deg+1)/2) + 1)*h
        @smart_assert l/2 - (R_orbit + R3_out) >= reach "the shell's outer ring R3_out=$R3_out leaves $(l/2-(R_orbit+R3_out)) to the cube face, below its interpolation reach $reach"
    else
        # Mortar: the cut surface IS R3_out.
        @smart_assert l/2 - (R_orbit + R3_out) >= margin "shell 3's interface radius R3_out=$R3_out leaves $(l/2-(R_orbit+R3_out)) to the cube seam, below the stencil margin $margin"
    end

    # Transfer (iii) fills everything the SHELL covers, down to `R3_in`, and
    # returns Zero inside it -- so it can no longer extrapolate past the inner
    # surface by construction, and the old `fill_floor`-based form of this
    # assert no longer describes anything. What matters instead is whether the
    # shell is thick enough to cover what the CUBE READS.
    #
    # ⚠ THAT DEPTH IS MEASURED, NOT DERIVED, and the distinction is live.
    # Zeroing below half a cell cost the entire convergence order on the moving
    # binary (order 0.662 with exact state AND rate; 2.906 once filled), so the
    # reads clearly go deeper than half a cell -- but nothing yet measures HOW
    # deep. The validated binary runs at `(R3_out-R3_in)/h = 4.00` at its
    # coarsest rung and converges at 2.944.
    #
    # The condition is `cube_read_depth(op)*h` = `(|alpha_min| + 1)h`: the
    # closure endpoints lie within `|alpha_min|` cells inside the cut surface,
    # and a cell up to one more cell deep can be revealed within the step (see
    # its docstring). The shell must cover that much or those reads fall below
    # `R3_in` and take Zero. DERIVED from the operator, never calibrated to a
    # ladder -- the same rule as `fill_degree`/`glue_degree`. (It was
    # `max_boundary_width(op)*h`, the closure width, which is not a depth.)
    #
    # It BINDS at the coarsest rung, not the finest: the thickness is fixed in
    # physical units while the reach is counted in cells, so it is `h` that
    # grows. A geometry that fails here is a geometry to fix (lower `R3_in`),
    # not a bound to relax.
    if interior_fill(ic) isa ShellInterior
        reach = cube_read_depth(op)*h
        @smart_assert R3_out - R3_in >= reach "shell 3 is $(R3_out-R3_in) thick but the cube's reads reach $(reach) inside R3_out, so those reads fall below R3_in and take Zero. Lower R3_in to <= $(R3_out-reach), or refine."
    end

    # The two-sphere geometry needs a shell per body, so the count Params
    # carries must match what the geometry implies. Derived in solve() rather
    # than passed, but asserted here because everything downstream -- the
    # allocators' sizing, the shell loop, the donor slot layout -- reads the
    # Params field and not the geometry.
    @smart_assert params.n_shells == inner_shell_count(excision_geometry(ic)) "n_shells=$(params.n_shells) but excision_geometry(ic)=$(excision_geometry(ic)) implies $(inner_shell_count(excision_geometry(ic)))"
    @smart_assert params.n_crossings >= 2*params.n_shells "n_crossings=$(params.n_crossings) cannot hold $(params.n_shells) bodies' crossings: a line meets each sphere twice, and mortar_donor_slot gives body b slots $(2)b-1:2b"

    # A spherical annulus cannot wrap a harmonic-mean lobe: at the production
    # R_out/R_orbit the lobes are strongly distorted and nowhere near
    # well-separated. `TwoSpheres` is what the shell configuration uses; the
    # harmonic mean stays the default when there is no shell.
    @smart_assert !(excision_geometry(ic) isa HarmonicMeanLobes) "excision_geometry is HarmonicMeanLobes, which a spherical shell cannot wrap -- use TwoSpheres with inner_shell=true"

    # A shell rigidly wrapping a MOVING body carries the grid velocity as a
    # SHIFT inside the divergence flux (`shell_shift_state`, src/core/rhs.jl),
    # and the COUPLED case is now reachable too: `mortar_rebuild` re-derives the
    # cut set, the A-side moment fit and the index map once per step, on the
    # same cadence `Φ_update!` refreshes the level set, so the transfer never
    # reads a crossing the surface has left. See solve()'s time loop.
    #
    # What the rebuild does NOT do is re-derive `L`. The glue space is sized
    # once; see `mortar_rebuild`'s docstring for why re-deriving it mid-run
    # would step the transfer's rank.

    return nothing

end

# ---------------------------------------------------------------------------
# TRANSFER (iii) -- the shell's volume solution at a Cartesian point
# ---------------------------------------------------------------------------
#
# The third of the three transfers, and the only one that does NOT
# enter the energy estimate: it fills the Cartesian band inside `R3_out`, which
# is an injection rather than a penalty. That is why it may be a local tensor
# interpolation while the two surface transfers need a mortar -- and why the
# mortar finding must NOT be generalized to it. E42 measured the precedent
# directly: degree-3 local interpolation of interior data from a NON-ALIGNED
# auxiliary grid reproduced the exact-interior ladder to 3-4% at every
# resolution (rate 3.35 against 3.37), which is the closest thing in this
# project to a working precedent for a fill.
#
# ⚠ **THE STENCIL DELIBERATELY STAYS INSIDE ONE BLOCK.** An earlier design
# called for a ring halo so the window could cross a cubed-sphere seam. It is
# not needed and is arguably worse. `inner_shell_logical` selects the block by
# largest |component|, so the returned `p, q` always lie in `[-La3/2, La3/2]`
# and the clamped window still BRACKETS the point -- Lagrange interpolation on
# any `deg+1` distinct nodes is exact to degree `deg` whether or not the point
# sits in the middle, so clamping costs an error constant, not an order. A
# window crossing a seam would instead interpolate across data that agrees only
# to the seam SAT's accuracy.

"""
    inner_shell_interp(O, params, x, y, z, center, ::Val{deg}) -> StateVector

Tensor-product Lagrange interpolation of shell 3's volume field `O` at the
Cartesian point `(x,y,z)`, in the shell's own `(s,p,q)` logical coordinates.

The structure is set by two GPU constraints:

  * **Nested accumulation**, summing over `q` innermost then `p` then `s`, so
    only a few values are live. A flat `(deg+1)^3` sum keeps 64 terms live at
    degree 3, and a kernel's local-memory footprint is charged to EVERY thread
    in the launch -- not only the excised cells that take the branch -- which
    exhausted device memory at n=144.
  * **Two-argument `+` folding.** Julia's variadic `+` goes through `afoldl`
    and splats dynamically past ~32 arguments, which does not compile for GPU
    at all.

The read footprint is a fixed `(deg+1)^3` window whatever the point, which is
the src/backend.jl rule: vary the coefficients, never the shape of the read.
"""
Base.@propagate_inbounds @generated function inner_shell_interp(O, params, x, y, z,
                                                                center, ::Val{deg}) where deg
    np = deg + 1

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

    ws = [Symbol(:ws_, m) for m in 1:np]
    wp = [Symbol(:wp_, m) for m in 1:np]
    wq = [Symbol(:wq_, m) for m in 1:np]

    lfold(v) = length(v) == 1 ? v[1] : :($(lfold(v[1:end-1])) + $(v[end]))

    body = Any[]
    push!(body, :((nr3, na3, h) = (params.nr3, params.na3, params.h)))
    push!(body, :((block, sl, pl, ql) = inner_shell_logical(params, x, y, z, center)))
    push!(body, :(La3 = h*(na3-1)))
    # Fractional grid indices, inverting inner_shell_face_point's index form.
    push!(body, :(fs = sl/h + 1))
    push!(body, :(fp = (pl + La3/2)/h + 1))
    push!(body, :(fq = (ql + La3/2)/h + 1))
    for (f, b, u, wv, ext) in ((:fs, :bs, :us, ws, :nr3),
                               (:fp, :bp, :up, wp, :na3),
                               (:fq, :bq, :uq, wq, :na3))
        # Clamp so the window lies inside the block; the point still lies
        # within it, so this stays interpolation.
        push!(body, :($b = clamp($(window_lo_expr(f, deg)), 1, $ext - $deg)))
        push!(body, :($u = $f - $b))
        for m in 1:np
            push!(body, :($(wv[m]) = $(wexpr(m, u))))
        end
    end

    for a in 1:np
        for b in 1:np
            qs = [:($(wq[c]) * O[block, bs + $(a-1), bp + $(b-1), bq + $(c-1)]) for c in 1:np]
            push!(body, :(_vq = $(lfold(qs))))
            push!(body, b == 1 ? :(_vp = $(wp[b]) * _vq) :
                                 :(_vp = _vp + $(wp[b]) * _vq))
        end
        push!(body, a == 1 ? :(_vs = $(ws[a]) * _vp) :
                             :(_vs = _vs + $(ws[a]) * _vp))
    end
    push!(body, :(_vs))
    Expr(:block, body...)
end

