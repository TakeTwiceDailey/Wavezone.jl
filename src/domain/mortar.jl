# The non-conforming surface transfer between the Cartesian cut surface and
# shell 3's outer ring -- the algebra, host-side and setup-time.
#
# ---------------------------------------------------------------------------
# WHAT THIS IS, AND WHOSE IT IS
# ---------------------------------------------------------------------------
# A GLUE-GRID transfer in the sense of Kozdon & Wilcox (SIAM J. Sci. Comput.
# 38, A923-A952, 2016; arXiv:1410.5746), Definition 2.2: two H-compatible
# projections through an intermediate space with one shared mass matrix,
# `P_g2f' H = M P_f2g`. Their Section 6 explicitly permits any finite-
# dimensional subspace of L^2(Gamma) as the glue space; ours is band-limited
# real spherical harmonics of degree <= L. The A-side weights are corrected by
# MOMENT FITTING (Mueller, Kummer & Oberlack, IJNME 96:512-528, 2013),
# introduced for precisely this configuration -- an implicit level-set surface
# cut against a Cartesian grid.
#
# Neither is our invention.
#
# ---------------------------------------------------------------------------
# THE CONSTRUCTION
# ---------------------------------------------------------------------------
# With `A` the harmonic matrix on the cut points, `B` the one on the shell
# ring, `W_A`/`W_B` the diagonal surface weights and `Mn = B' W_B B`:
#
#     P_{A->B} = B Mn^-1 A' W_A          P_{B->A} = A Mn^-1 B' W_B
#
# `W_A P_{B->A} = (W_B P_{A->B})'` holds EXACTLY because `Mn` is symmetric, so
# adjointness is free and does not constrain `W_A` at all. Two consequences,
# both load-bearing:
#
#   * `W_A` is fixed by CONSISTENCY alone, which is what forces the `|n_a|`
#     factor: the three dimension-split projected-area rules sum to `6 pi R^2`
#     against the shell's `4 pi R^2`, and `w^a * |n_a|` reconciles them via
#     `sum_a n_a^2 = 1`. Because adjointness does not compete for this freedom,
#     moment-fitting `W_A` cannot cost stability.
#   * ONE Gram matrix, used in both directions. Projecting the reverse
#     direction in A's own Gram -- the more symmetric-looking choice -- breaks
#     the identity outright. Prototyping measured that case as an explicit control
#     so a near-zero defect could not be mistaken for a test that cannot fail.
#
# ---------------------------------------------------------------------------
# WHY THIS IS CHEAP, AND WHY THERE IS NO CLEVER KERNEL
# ---------------------------------------------------------------------------
# v1 asserts `R_orbit == 0`, so the cut set is STATIC: everything in this file
# runs once, at setup. Per stage only two dense products per direction remain,
# both factoring through the `(L+1)^2`-dimensional harmonic core. Measured at
# the production collar geometry (n=96, L=8): nA ~ 2010 crossings, nB = 486
# ring nodes, core dimension 81, ~417k FMA per stage against the cube's ~177M.
# About 0.2% of a stage. An earlier design called for a banded nodal gather
# with a ring halo and `@generated` folding; none of it is needed, because the
# mortar is global and reads the ring through these matrices instead.
#
# (A MOVING surface -- v2 -- would rebuild all of this per step, which is the
# genuinely new infrastructure.)

"""Real orthonormal spherical harmonic, the `m<0` branch taking the imaginary part."""
@inline function real_ylm(l, m, nx, ny, nz)
    if m == 0
        return real(scalar_spherical_harmonic(l, 0, nx, ny, nz))
    elseif m > 0
        return sqrt(2)*real(scalar_spherical_harmonic(l, m, nx, ny, nz))
    else
        return sqrt(2)*imag(scalar_spherical_harmonic(l, -m, nx, ny, nz))
    end
end

"""
    mortar_ylm(pts, L, center) -> Matrix

Glue-space basis matrix: rows are points, columns are `(l,m)` with `l <= L`.

⚠ Evaluated at the point's TRUE DIRECTION `x/|x|`, never at `x/R`. The two
differ for cut points, which `zero_interpolation` places only to `O(h^k)` off
the sphere, and the difference is not benign: a real `Y_lm` is a homogeneous
polynomial of degree `l`, so a radius error is amplified by up to `L`. Using
`x/R` put a floor near `L*delta` on every prototype measurement and made it look
like a property of the method rather than of the evaluation point.

⚠ **`center` is REQUIRED, and defaulting it to the origin was a real bug.**
`mortar_unit_normal` has always taken the centre while this function normalized
by `|p|`, so the two disagreed for any body not at the origin. v1 puts its one
body at the origin, so nothing visible broke -- but the binary (v2) has two
off-centre bodies, and the failure is SILENT AND UNSTABLE rather than loud:
measured on a sphere offset by 0.14R, identical at R/h = 13, 19 and 27 (so it
is the ring alone, not resolution),

    centred:   ||Mn - R^2 I||/R^2 = 1.3e-14    w_B/w_B0 in [0.631, 1.61]
    offset:                         3.7e-11                 [0.137, 4.42]

and `tau_p ~ 0.137` sits BELOW the measured `tau_min` of 0.3-0.4. The scheme
would not have been merely less accurate; it would have been unstable, with
nothing in the transfer's own diagnostics out of range.
"""
mortar_ylm(pts, L::Int, center) =
    mortar_ylm!(Array{Float64}(undef, length(pts), (L+1)^2), pts, L, center)

"""
In-place `mortar_ylm`, writing into `M` (`np x (L+1)^2`).

Exists so the hot path can REUSE one buffer. At the finest binary rung this
matrix is 45.8 MB and the `:stage` cadence builds it ten times per step -- half
a gigabyte of garbage per step, whose collection does not show up in any
per-call timing but does show up in the wall clock.

⚠ `M` may be a VIEW into a larger capacity buffer, so this writes only
`1:length(pts)` rows and never assumes column-contiguity.
"""
function mortar_ylm!(M, pts, L::Int, center)
    idx  = [(l,m) for l in 0:L for m in -l:l]
    ncol = length(idx)
    np   = length(pts)
    @smart_assert size(M) == (np, ncol) "ylm buffer is $(size(M)), need ($np, $ncol)"

    # ⚠ WHAT THIS REWRITE IS FOR. The obvious implementation calls
    # `real_ylm(l,m,...)` once per (point, l, m), and each of those calls does
    # TWO `loggamma`, an `exp`, a `sqrt`, an `atan` and a `cis` -- 311k times at
    # nA=1078, L=16. Measured 558 ms, against 3.4 ms for the `n^3` cut scan and
    # 6.4 ms for the index sweep. With a moving body rebuilding two mortars
    # every step that WAS the run: 93% of wall clock, and the reason the GPU sat
    # at 0% between short kernel bursts.
    #
    # Neither transcendental depends on what the loop varies. The normalisation
    # is a function of (l,m) alone, so it is tabulated ONCE for all points; the
    # azimuth is a function of the point alone, so `atan` is called once per
    # point and `cos/sin(m*phi)` follow by angle recurrence. The associated
    # Legendre values then come from a single upward recurrence in `l` at fixed
    # `m`, which is what `scalar_spherical_harmonic` was restarting from scratch
    # on every call. Nothing transcendental is left in the inner loop.
    #
    # Agrees with `real_ylm` to roundoff, NOT bit for bit -- the operations are
    # the same ones in a different order and association. That is checked in
    # test_mortar.jl against the reference implementation, which stays as the
    # readable definition.

    # Column of (l,m) in `idx`: l runs outermost, m from -l to l.
    @inline col(l,m) = l*l + (m + l) + 1

    # Normalisation per (l,m), including the sqrt(2) that makes the harmonics
    # REAL for m != 0.
    nrm = Vector{Float64}(undef, ncol)
    for (k,(l,m)) in enumerate(idx)
        ma = abs(m)
        logratio = loggamma(Float64(l-ma+1)) - loggamma(Float64(l+ma+1))
        nrm[k] = sqrt((2l+1)/(4pi)*exp(logratio)) * (m == 0 ? 1.0 : sqrt(2.0))
    end

    # Concrete coordinates. `pts` is a `Vector{NamedTuple}`, whose element type
    # is ABSTRACT, so `p.x` returns `Any` and anything reading it in an inner
    # loop goes out through dynamic dispatch.
    nxv = Vector{Float64}(undef, np); nyv = similar(nxv); nzv = similar(nxv)
    for i in eachindex(pts)
        p = pts[i]
        dx, dy, dz = p.x-center[1], p.y-center[2], p.z-center[3]
        rp = sqrt(dx^2 + dy^2 + dz^2)
        nxv[i], nyv[i], nzv[i] = dx/rp, dy/rp, dz/rp
    end

    # Each row is written by exactly one iteration from inputs it alone reads:
    # no reduction, no shared accumulator, no order dependence.
    Threads.@threads for i in 1:np
        x    = clamp(nzv[i], -1.0, 1.0)
        phi  = atan(nyv[i], nxv[i])
        cphi, sphi = cos(phi), sin(phi)
        cm, sm = 1.0, 0.0                     # cos(m*phi), sin(m*phi), m = 0
        root = sqrt(max(0.0, (1.0-x)*(1.0+x)))
        pmm, factor = 1.0, 1.0
        for ma in 0:L
            if ma > 0
                pmm *= -factor*root           # P_ma^ma, Condon-Shortley phase
                factor += 2.0
                cm, sm = cm*cphi - sm*sphi, sm*cphi + cm*sphi
            end
            # l = ma
            M[i,col(ma,ma)] = nrm[col(ma,ma)]*pmm*(ma == 0 ? 1.0 : cm)
            ma > 0 && (M[i,col(ma,-ma)] = nrm[col(ma,-ma)]*pmm*sm)
            ma == L && break
            # l = ma+1, then upward in l at fixed m
            pprev = pmm
            pcurr = x*(2ma+1)*pmm
            M[i,col(ma+1,ma)] = nrm[col(ma+1,ma)]*pcurr*(ma == 0 ? 1.0 : cm)
            ma > 0 && (M[i,col(ma+1,-ma)] = nrm[col(ma+1,-ma)]*pcurr*sm)
            for ll in (ma+2):L
                pnext = ((2ll-1)*x*pcurr - (ll+ma-1)*pprev)/(ll-ma)
                M[i,col(ll,ma)] = nrm[col(ll,ma)]*pnext*(ma == 0 ? 1.0 : cm)
                ma > 0 && (M[i,col(ll,-ma)] = nrm[col(ll,-ma)]*pnext*sm)
                pprev, pcurr = pcurr, pnext
            end
        end
    end
    return M
end

"""Outward unit normal of the (spherical) cut surface at a crossing."""
@inline function mortar_unit_normal(p, center)
    dx, dy, dz = p.x-center[1], p.y-center[2], p.z-center[3]
    r = sqrt(dx^2+dy^2+dz^2)
    return (dx/r, dy/r, dz/r)
end

"""
Pooled A-side weights `w^a * |n_a|`.

Each Cartesian family samples the sphere with density `|n_a|/h^2` and so
starves at its OWN rim -- but the three rims are three different great circles,
and every crossing carries the full gradient. Pooling all three families under
this weight turns three projected-area rules into one surface rule
(`sum_a n_a^2 = 1`). Splitting the TRANSFER per family instead was a 50x-worse
error: family-splitting describes how the Cartesian BOUNDARY TERM decomposes,
not which crossings may inform the transfer.

Implemented as a product, never a division -- the `|n_a| -> 0` singularity at
the silhouette is removable only in this form.
"""
mortar_pooled_weights(cuts, center) =
    [c.w * abs(mortar_unit_normal(c, center)[c.axis]) for c in cuts]

"""
    mortar_moment_fit(pts, center, w0, m, Q) -> (w, residual, extrema)

Correct a surface rule's weights so it reproduces the target moment vector `m`
over every spherical harmonic up to degree `Q` (Mueller/Kummer/Oberlack moment
fitting).

⚠ **`m` is an argument, not a constant, and that is load-bearing.** It used to
be hardwired to the analytic sphere moments. Both rules must be fitted to the
SAME `m` -- that is K&W's accuracy condition and what makes both transfer
directions exact -- but WHICH `m` is free, and it allocates the penalty
rescaling between the two sides. See `mortar_best_theta`.

`Q = 2*L`, NOT `L+1`. Transferring a degree-`l` field through a degree-`L`
glue space requires exactness for the PRODUCTS, degree `L+l`. `Q = L+1` covers
`l=1` only -- which is exactly what the `n_a` consistency test measures, so it
flatters that gate and almost nothing else.

Needs `nA >> (Q+1)^2` or the correction stops being a perturbation and the
weights head for zero and then negative, which would destroy positive-
definiteness of `H` and with it the energy argument. With `nA ~ 6 pi (R/h)^2`
that is `R/h >> (2L+1)/sqrt(6 pi)`. Measured at the production collar geometry
(L=8, Q=16): no negative weight at any ladder rung, min/max 0.05-0.19, residual
to machine precision. The caller must still GATE on the returned extrema rather
than assume it.
"""
# ⚠ PARAMETERISED ON `M`, and a concrete `Matrix{Float64}` here is a silent
# 45.8 MB copy. `mortar_fit_prep` may hand this a VIEW into a reusable buffer;
# a concrete field type would `convert` it back to a dense matrix on
# construction, which is exactly the allocation the buffer exists to avoid --
# measured, the buffered path cost MORE than the unbuffered one until this was
# parameterised.
struct MomentFitPrep{M<:AbstractMatrix{Float64}}
    Pq::M                        # sqrt(w0)-SCALED basis; see mortar_fit_prep
    # FACTORISED, not the bare Gram. `G = Pq~' Pq~` with positive weights is
    # symmetric POSITIVE DEFINITE by construction, so Cholesky is correct --
    # but `Symmetric \\ vec` dispatches to BUNCH-KAUFMAN, the indefinite
    # factorisation: pivoting plus a defensive copy of the whole d x d matrix.
    # Profiling the real step loop put `sytrf!` at 2648 samples, ~9% of
    # `time_step!` and the largest single item inside the moment fit.
    # Factorising here also puts it where the prep/apply split intends -- it
    # does not depend on the target moments.
    F::Cholesky{Float64,Matrix{Float64}}
    w0::Vector{Float64}
    sw::Vector{Float64}          # sqrt.(w0), kept so no step ever divides by it
end

"""
Everything in a moment fit that does NOT depend on the target moments.

⚠ **THIS IS THE MOST EXPENSIVE STEP IN THE WHOLE SCHEME, so it is written for
that rather than for readability.** At the finest binary rung (nA=4364, L=18,
so `d = (2L+1)^2 = 1369`) forming the Gram is ~70% of a mortar rebuild, and the
`:stage` cadence pays TEN rebuilds per step.

The obvious spelling, `Symmetric(Pq' * (w0 .* Pq))`, does two avoidable things:
it materialises a second nA x d temporary (48 MB here, on top of `Pq`'s own
48 MB), and it issues a FULL gemm where the result is symmetric and a rank-k
update would do half the flops. Measured at the production shape:

    as written, gemm + temporary   30.6 ms    535 GFLOP/s
    sqrt-weight folded in + syrk    9.0 ms    914 GFLOP/s

Folding `sqrt(w0)` into `Pq` IN PLACE gives `G = Pq~' Pq~` exactly, which is
`syrk`. The scaled basis is then what is stored, and `mortar_fit_apply` works
with it directly -- **never by dividing `sw` back out.** `w0` is the pooled
weight `w^a |n_a|`, which goes to ZERO at each family's silhouette, so a
division would be `0/0` on real data. Each quantity below is re-expressed
instead; the identities are given at the line that uses them.

(For the record, a GPU port of this step was measured and is a REGRESSION on
this hardware: FP64 gemm on an RTX 3090 is 38.7 ms against the CPU's 9.0 ms,
because consumer FP64 runs at 1/64 of FP32. It would win on a 1:2 FP64 card.)
"""
function mortar_fit_prep(pts, center, w0, Q::Int; buf=nothing)
    np, nc = length(pts), (Q+1)^2
    # Reuse the caller's buffer when it is big enough; `nA` drifts by a few
    # percent as the surface moves, so the buffer is sized with headroom and
    # only the leading `np` rows are used.
    Pq = (buf !== nothing && size(buf,1) >= np && size(buf,2) == nc) ?
         mortar_ylm!(view(buf, 1:np, :), pts, Q, center) :
         mortar_ylm(pts, Q, center)
    sw = sqrt.(w0)
    # Threaded: this touches the whole nA x d matrix (38 MB at the finest rung)
    # and is memory-bound. Columns are independent, and the loop is
    # column-outer because `Pq` is column-major, so each thread walks
    # contiguous memory.
    Threads.@threads for j in axes(Pq,2)
        @inbounds @simd for i in axes(Pq,1)
            Pq[i,j] *= sw[i]
        end
    end
    # syrk writes only the upper triangle; Symmetric(_, :U) matches what
    # `Pq' * (w0 .* Pq)` produced before.
    G = Symmetric(BLAS.syrk('U','T',1.0,Pq), :U)
    F = try
        cholesky(G)
    catch e
        # A non-positive-definite Gram means the basis is rank deficient on this
        # cut set, so the fit is degenerate and any weights it returned would be
        # meaningless. Fail loudly rather than silently accept a factorisation
        # that tolerates indefiniteness.
        error("the moment fit's Gram is not positive definite at degree Q=$Q " *
              "with $(length(w0)) points: the basis is rank deficient on this " *
              "cut set. Lower the glue degree or refine. ($(sprint(showerror,e)))")
    end
    return MomentFitPrep(Pq, F, collect(w0), sw)
end

"""
The target-dependent half: one solve against a prepared rule.

Every expression here is the unscaled one rewritten for the scaled `Pq~`:

    Pq~' sw          == Pq' w0            (Pq~ = diag(sw) Pq, sw.*sw == w0)
    sw .* (Pq~ y)    == w0 .* (Pq y)
    Pq~'(sw .+ z)    == Pq' w             with w = w0 + sw.*z
"""
function mortar_fit_apply(p::MomentFitPrep, m::AbstractVector)
    r0 = m .- p.Pq'*p.sw
    z  = p.Pq * (p.F \ r0)
    w  = p.w0 .+ p.sw .* z
    return w, norm(m .- p.Pq'*(p.sw .+ z))/abs(m[1]), extrema(w ./ p.w0)
end

mortar_moment_fit(pts, center, w0, m::AbstractVector, Q::Int; buf=nothing) =
    mortar_fit_apply(mortar_fit_prep(pts, center, w0, Q; buf=buf), m)

"""
Moments of a sphere of radius `R`: `sqrt(4pi) R^2` on `l=0`, zero above.

⚠ **This is the only place the surface's SHAPE is assumed**, and it is the
piece with no generalisation -- a distorted worldtube has no closed form here.
`mortar_ring_moments` is the shape-free alternative; see
`mortar_best_theta` for what choosing between them costs.
"""
function mortar_analytic_moments(R, Q::Int)
    m = zeros((Q+1)^2)
    m[1] = sqrt(4pi)*R^2
    return m
end

"""Moments of the SHELL RING's own (unfitted) quadrature, degree <= Q."""
mortar_ring_moments(ring, center, wB0, Q::Int) =
    mortar_ylm(ring, Q, center)' * wB0

"""
    mortar_best_theta(prepA, prepB, mX, mB) -> theta

K&W's accuracy condition (2.5) is `MA == Mn`, and fitting BOTH rules to ONE
common moment vector satisfies it for ANY such vector -- because `Y_j Y_k`
expands exactly in degree <= 2L, so each side's Gram is the SAME linear
function of that side's degree-<=2L moments. Matching the moments therefore
matches the Grams, at the same `(2L+1)^2` constraints.

⇒ **the target is pure freedom.** Measured, it moves nothing about accuracy
(`||MA - Mn||` stays ~1e-15 along the whole line, and a real plane-wave
transfer moves 1.3% from end to end); what it allocates is the PENALTY
RESCALING between the two sides, `tau_A` and `tau_B`.

Parametrised as `m(theta) = (1-theta) mX + theta mB` between the analytic
sphere moments and the ring rule's own:

    theta = 0   the A rule carries a gentle correction, the ring a violent one
                -- today's behaviour, and what the v1 ladder was validated at
    theta = 1   `w_B` is untouched, `tau_B == 1` exactly, and the A rule
                absorbs everything instead

Both weights are AFFINE in the target, hence affine in `theta`, so the whole
family comes from two solves per side and `:auto` maximises
`min(tau_A, tau_B)` on a dense grid at no meaningful cost.

Measured at three geometries (scratchpad `theta.jl`/`thetaacc.jl`):

| case | theta=0 (today) | best theta | worst tau there |
|---|---|---|---|
| DP52 R/h=13 na3=9  | 0.631 | 0.32 | **0.748** |
| DP52 R/h=19 na3=17 | 0.768 | 0.23 | **0.822** |
| DP84 R/h=10.3 na3=17 L=13 | **-0.092, FAILS** | 0.59 | **0.554** |

⚠ The DP84 row is the point: `theta = 0` is not merely suboptimal there, it
returns a NEGATIVE ring weight and the mortar cannot be built at all. That is
the failure that used to block DP84/DP94, and it is a property of
the TARGET, not of the operator.

⚠ **An interior `theta` deliberately makes the A rule inexact against the true
surface moments.** That is a real cost and it is bounded by measurement rather
than argued away: a plane-wave transfer degrades 2.290e-5 -> 2.320e-5 across
the ENTIRE range, i.e. ~1%, against a 15-20% gain in the tau margin. Do not
infer from this that the A rule's accuracy is unimportant -- infer only that
over this one-parameter family it is flat.
"""
function mortar_best_theta(prepA::MomentFitPrep, prepB::MomentFitPrep,
                           mX::AbstractVector, mB::AbstractVector;
                           grid = 0.0:0.005:1.0)
    # Affine in the target, so the endpoints generate the family. `wB1` is
    # `prepB.w0` EXACTLY -- fitting a rule to its own moments has zero residual.
    wA0f, = mortar_fit_apply(prepA, mX)
    wA1f, = mortar_fit_apply(prepA, mB)
    wB0f, = mortar_fit_apply(prepB, mX)
    best, bestth = -Inf, 0.0
    for th in grid
        rA = minimum(((1-th).*wA0f .+ th.*wA1f) ./ prepA.w0)
        rB = minimum(((1-th).*wB0f .+ th.*prepB.w0) ./ prepB.w0)
        v  = min(rA, rB)
        v > best && (best = v; bestth = th)
    end
    return bestth
end

"""
    mortar_degree(nB; safety=0.8) -> L

Glue-space degree for a ring of `nB` nodes: as high as the ring can support,
with margin.

**`L` should be as large as the sampling allows, not as small as the physics
needs.** The glue space is a rank-`(L+1)^2` projection and content above `L` is
ANNIHILATED, not approximated (measured: relative error exactly 1.0 for `l > L`),
so every degree discarded is physics deleted. Within the feasible range larger
`L` is essentially free -- with both quadratures moment-fitted, `Mn = R^2 I` so
`cond(Mn) = 1.0` EXACTLY and both transfer directions stay at ~1e-15.

**The ceiling is the FIT's feasibility, not conditioning.** Making the ring rule
exact at degree `2L` needs roughly `(2L+1)^2` independent conditions from `nB`
points, giving

    L_max ~ (sqrt(nB) - 1)/2 ~ 1.22 * na3

-- HALF the naive sampling limit `sqrt(nB)-1`, because the fit constrains
PRODUCTS of degree `2L`. The A side is looser (`nA > nB` here), so the ring
binds. Measured, and it is a cliff rather than a slope:

    na3=9  (nB=486,  L_max~10.5):  L<=8  perfect;  L=10 gramdev 1.7e-10;
                                   L=12  min w_B = -79 (!);  L>=16 Cholesky fails
    na3=17 (nB=1734, L_max~20.3):  L<=16 perfect;  L=20 gramdev 3.2e-7;
                                   L=24  weights negative on BOTH sides

`MORTAR_SAFETY` keeps clear of that cliff: it gives L=8 at na3=9 and L=16 at
na3=17, both measured clean. See its docstring -- it is calibrated against the
ceiling formula and the two must change together.

⚠ The residual cost is the SHELL-WEIGHT perturbation, which scales with
`L/L_max`, NOT with `L` (0.594 at L=6/na3=9 but 0.768 at L=16/na3=17). It feeds
the per-node penalty rescaling, so pushing `safety` up trades preserved angular
content against the `tau` stability margin: at L=8/na3=9, `min w_B/w_B0 = 0.63`
leaves `tau_p ~ 0.63` against `tau_min ~ 0.4`, a 1.6x margin.
"""
mortar_degree(nB::Int; safety::Float64 = MORTAR_SAFETY) =
    max(1, floor(Int, safety*(sqrt(nB) - 1)/2))

"""
Fraction of the fit's feasibility ceiling the chosen glue degree may occupy.

⚠ **This constant is CALIBRATED AGAINST THE CEILING IT IS USED WITH, and
changing one without the other is a silent regression.** It was 0.8 while the
ceiling used the raw node count `6na3^2`; correcting that to the distinct count
(see `mortar_ring_distinct`) lowers the ceiling by ~12% in `L`, and leaving
0.8 in place dropped the chosen degree from 8 to 7 at `na3 = 9`. Measured, that
costs **35x**: the donor error on a plane wave goes 1.3e-4 -> 4.6e-3, flat in
`h` at both, because the missing degree is ANNIHILATED rather than
approximated.

0.875 reproduces the measured-clean degree at both resolutions where the cliff
was actually located -- L=8 at na3=9 (degrades at 10) and L=16 at na3=17
(degrades at 20) -- with the distinct-count ceiling. Two calibration points, so
it is a fit, not a derivation; `test_mortar.jl` pins both.

The sensitivity is sharply ONE-SIDED, which is why the margin sits where it
does: one degree too low costs 35x, four degrees too high costs nothing
measurable (L = 8, 12, 16 at na3 >= 9 all give ~1.2-1.4e-4). Within the
feasible range, err high.
"""
const MORTAR_SAFETY = 0.875

"""
Smallest per-node penalty the moment fit may leave behind.

⚠ **The positivity assert is NOT this check, and the gap between them is a
SILENT failure.** `all(>(0), w)` only keeps `H` positive definite; it says
nothing about whether the penalty still exceeds the threshold the SAT needs.
DP84 at L=12 has `min w_B/w_B0 = 0.225`: it passes positivity, builds, runs,
looks stable, and is under-penalized at those nodes with nothing out of range
in the transfer's own diagnostics. Same family as the `mortar_ylm` centre bug.

Measured on the real scheme (`tau_sweep.jl`, n=48, orbiting excision, 400
steps), `tau_sat` overridden on DP52:

    tau   1.0      0.9      0.7      0.55     0.4      0.3
    L2    2.03e-3  1.98e-3  2.94e-3  5.03e-3  9.12e-3  4.0e+05

so `tau_min` is in (0.3, 0.4) -- smoothly degrading accuracy above it and no
knee before the blow-up. 0.35 sits inside that bracket.

⚠ **THE HARD FLOOR IS 0.3 AND NOT 0.35, and that is a correction: 0.35 was
set from a sweep too coarse to see what it was sweeping.** A 24-phase sweep of
the orbit reported the production ladder's worst margin as 0.497 -- but a
direct measurement at phase 0.3 had already given 0.403, which that grid
straddled (0.262, 0.327) and missed. Re-run at 200 phases, the true worst is
**0.380** (n=101, phase 0.3063), with 8 of 200 phases on that rung under 0.4
and none under 0.35. So the margin has dips narrower than a coarse sweep
resolves, and ANY sweep is a sample: an evolution visits a body position per
stage, i.e. thousands of phases per rung, so it will probe between our samples.

A floor at 0.35 therefore sat 8% under the worst SAMPLED value of a quantity
with sub-sample structure -- close enough that a long ladder could abort on a
transient dip in a band where the scheme is DEGRADED BUT STABLE. The sweep
above measures 0.4 as stable (L2 9.12e-3) and 0.3 as the blow-up, so:

  * 0.3  -- hard assert. Below this it is measured to diverge, not to degrade.
  * 0.4  -- warning (`MORTAR_TAU_WARN`). Between the two the run is valid and
            losing accuracy, which is a thing to SEE rather than to abort on.

Both numbers still catch the defect this constant exists for: DP84 at L=12
measures 0.225, with every weight positive.
"""
const MORTAR_TAU_FLOOR = 0.3

"""
Margin below which the penalty is reported as thin but the run continues.

See `MORTAR_TAU_FLOOR`: 0.4 is the lowest value `tau_sweep.jl` measured as
stable, so between 0.4 and 0.3 the scheme is losing accuracy rather than
failing. The production binary ladder spends ~4% of the orbit under this at
n=101, which is a standing finding about that configuration and not a bug in
the mortar.
"""
const MORTAR_TAU_WARN = 0.4

"""
The same fraction for the CUT-POINT side, which needs a bigger margin.

The two sides do not share a constant, and assuming they did was wrong: the
ring is quasi-uniform, while the cut points are thinned toward each family's
silhouette by the `|n_a|` pooling, so their effective sampling is worse than
`sqrt(nA)` suggests. Measured, as a bracket rather than a calibration -- the
A-side weights are

    fine   at nA/(2L+1)^2 = 2.43   (R/h = 10.4, L = 14: min w_A/w_A0 = 0.75)
    NEGATIVE at            1.49    (R/h = 10.4, L = 18: min w_A/w_A0 = -0.29)

so the cliff is between, and 0.6 corresponds to a required ratio of 2.8. It
also correctly rejects the one A-side failure the prototype harness recorded
(R/h = 9 at L = 16, ratio 1.40).

Production is unaffected: at the collar the RING binds (386 distinct points
against ~2000 crossings), and this constant only takes over when the shell is
fine relative to the cut surface -- which is exactly where taking the ring's
bound alone picked an infeasible degree and tripped the positivity assert.
"""
const MORTAR_SAFETY_A = 0.6

"""
    mortar_ring_distinct(na3) -> Int

Number of DISTINCT positions on the shell's outer ring, `6na3^2 - 12na3 + 8`.

⚠ **The ring's `6na3^2` nodes are not `6na3^2` points.** Cubed-sphere patches
share their edges, so every seam node is listed twice and every cube-vertex
node three times -- 100 duplicates of 486 at `na3 = 9`, verified against the
built geometry at na3 = 9, 11, 13, 17, 21. That is correct for the SHELL, where
the copies are genuinely separate degrees of freedom coupled by the angular
seam SATs, but it is wrong for anything that counts SAMPLES: duplicate rows of
`B` add no information to a fit.

Derivation: 12 edges contribute `na3-2` interior-of-edge nodes counted twice,
and 8 corners are counted three times, so
`6na3^2 - 12(na3-2) - 16 = 6na3^2 - 12na3 + 8`.
"""
mortar_ring_distinct(na3::Int) = 6*na3^2 - 12*na3 + 8

"""
Glue-space degree implied by a shell's angular resolution.

Uses the DISTINCT ring count, not the node count -- and the difference is not
cosmetic, because it is what makes the ceiling agree with the measured cliff:

| `na3` | measured | `L_max` from `6na3^2` | `L_max` from distinct |
|---|---|---|---|
| 9  | clean to 8, degrades at 10 | 10.5 (says 10 is fine) | **9.3** |
| 17 | clean to 16, degrades at 20 | 20.3 (says 20 is fine) | **19.1** |

In both measured cases the node-count formula declares the failing degree
feasible and the distinct-count formula does not.
"""
mortar_degree_for(na3::Int; safety::Float64 = MORTAR_SAFETY) =
    mortar_degree(mortar_ring_distinct(na3); safety=safety)

"""
Precomputed mortar operators. Built once (v1's cut set is static) and then
only multiplied against.

`CA`/`CB` fold the Gram solve in, so each transfer direction is two dense
products:

    A->B :  G = Bm * (CA * F)        B->A :  F = Am * (CB * G)

with `F` (nA x 5) and `G` (nB x 5) carrying the five state components as
COLUMNS, so both are GEMMs rather than GEMVs.
"""
struct MortarOperators
    Am::Matrix{Float64}          # nA x d, harmonic basis at the crossings
    Bm::Matrix{Float64}          # nB x d, harmonic basis on the shell ring
    CA::Matrix{Float64}          # d x nA = Mn^-1 Am' W_A
    CB::Matrix{Float64}          # d x nB = Mn^-1 Bm' W_B
    wA::Vector{Float64}          # pooled (optionally moment-fitted) A weights
    wB::Vector{Float64}          # shell ring surface weights
    tau_ratio::Vector{Float64}   # A-side w_fit/w_nat per crossing; 1 when unfitted
    tau_ratio_B::Vector{Float64} # B-side ditto, per ring node
    moment_residual::Float64
    weight_extrema::Tuple{Float64,Float64}
    gram_deviation::Float64      # ||Mn - R^2 I||/R^2; sphere-only diagnostic
    # K&W's accuracy condition (2.5) residual, ||MA - Mn||/||Mn||. THIS is the
    # quantity that decides whether both transfer directions are exact, and
    # unlike `gram_deviation` it assumes nothing about the surface's shape.
    accuracy_residual::Float64
    moment_target::Vector{Float64}  # the shared target; constant under motion
    moment_theta::Float64           # where on the analytic->ring line it sits
end

Base.show(io::IO, M::MortarOperators) = print(io,
    "MortarOperators(nA=$(size(M.Am,1)), nB=$(size(M.Bm,1)), dim=$(size(M.Am,2)), ",
    "moment_resid=$(M.moment_residual), acc_resid=$(M.accuracy_residual), ",
    "theta=$(M.moment_theta), ",
    "tauA=$(extrema(M.tau_ratio)), tauB=$(extrema(M.tau_ratio_B)))")

"""
    build_mortar(cuts, ring, center, R, L; Q=2L, moment_fit=true, theta=:auto)

Assemble the glue-grid transfer. `cuts` and `ring` are point lists carrying at
least `(x,y,z,w)`, plus `axis` on the cut side.

`theta` picks the shared moment target both rules are fitted to, which is free
(it cannot affect accuracy) and decides only how the penalty rescaling is split
between the two sides -- `:auto` maximises the worse of the two margins,
`0.0` reproduces the hardwired analytic target BIT FOR BIT. See
`mortar_best_theta`.

The `tau_ratio` field is not a diagnostic: moment fitting moves `W_A` off the
pairing the Cartesian SAT's boundary term uses, and the reconciliation is a
PER-CROSSING penalty rescaling `tau_p = tau * r_p` with `r_p = w_fit/w_nat`.
That is derived (the `H_alpha*h` cancellation is exact for every operator and
every alpha) but it must use the MEASURED ratio -- at the production geometry
the worst case is 0.876, not the 0.94 seen on an idealized ladder.
"""
function build_mortar(cuts, ring, center, R, L::Int;
                      Q::Int = 2L, moment_fit::Bool = true,
                      ring_moment_fit::Bool = moment_fit,
                      theta = :auto)

    Am = mortar_ylm(cuts, L, center)
    Bm = mortar_ylm(ring, L, center)

    wA0 = mortar_pooled_weights(cuts, center)
    wB0 = [p.w for p in ring]

    # The shared moment target. Blending needs BOTH rules fitted, so a one-sided
    # configuration (the unfitted controls) pins theta at 0, which reproduces
    # the analytic target exactly -- i.e. the behaviour the v1 ladder validated.
    prepA = moment_fit      ? mortar_fit_prep(cuts, center, wA0, Q) : nothing
    prepB = ring_moment_fit ? mortar_fit_prep(ring, center, wB0, Q) : nothing
    mX    = mortar_analytic_moments(R, Q)
    # `mortar_ring_moments` is a degree-Q `mortar_ylm` over the ring, so it is
    # computed at most once and never when theta is pinned at 0 -- which is
    # also the branch that has to stay bit-identical to the old behaviour.
    mB    = (prepA === nothing || prepB === nothing ||
             (theta !== :auto && Float64(theta) == 0.0)) ? nothing :
            mortar_ring_moments(ring, center, wB0, Q)
    th    = mB === nothing ? 0.0 :
            (theta === :auto ? mortar_best_theta(prepA, prepB, mX, mB) :
                               Float64(theta))
    mstar = th == 0.0 ? mX : (1-th).*mX .+ th.*mB
    # ⚠ `l=0` IS PINNED TO THE EXACT AREA, and blending it would be a real
    # regression rather than a tuning choice. The target is free COMPONENTWISE
    # -- K&W only asks that both rules share it -- so there is no reason to
    # spend the one moment with a direct physical meaning. Left blended, the
    # fitted cut rule stops integrating the sphere's area (measured: 1e-5
    # relative at theta=0.315, against exact before), which is the total flux
    # the energy accounting is built on. Pinning costs no margin: the ring's
    # l=0 error is ~3e-5 while its Gram deviation is 65%, so the margin is set
    # by the high degrees and this component contributes nothing to it.
    th == 0.0 || (mstar[1] = mX[1])

    if moment_fit
        wA, resid, wext = mortar_fit_apply(prepA, mstar)
    else
        wA, resid, wext = wA0, NaN, extrema(ones(length(wA0)))
    end

    # Fit the RING rule as well, and both directions become exact. See the
    # BOTH-SIDED FIT note below for why this is the fix and not a refinement.
    wB = ring_moment_fit ? mortar_fit_apply(prepB, mstar)[1] : wB0

    # The single shared Gram matrix. Symmetric() is not cosmetic: prototyping
    # measured the adjointness defect at 2.5e-16 without it and exactly 0.0
    # with it, because the identity holds iff Mn is symmetric and the
    # floating-point product is only symmetric to roundoff.
    Mn = Symmetric(Bm' * (wB .* Bm))
    F  = cholesky(Mn)

    CA = F \ (Am' * Diagonal(wA))
    CB = F \ (Bm' * Diagonal(wB))

    dev = norm(Matrix(Mn) - R^2*I(size(Mn,1)))/R^2
    # K&W (2.5). Assembled once at setup: it is `nA*d^2`, far too costly to
    # redo per stage. `mortar_rebuild` carries it over and leans on the fit's
    # own `moment_residual` instead, which is the per-rebuild guard that the A
    # rule still hits the SAME target -- and hitting it is what keeps MA = Mn.
    acc = norm(Matrix(Symmetric(Am' * (wA .* Am))) - Matrix(Mn))/norm(Matrix(Mn))

    return MortarOperators(Am, Bm, CA, CB, wA, wB,
                           wA ./ wA0, wB ./ wB0, resid, wext, dev,
                           acc, mstar, th)
end

# ---------------------------------------------------------------------------
# THE BOTH-SIDED FIT -- why the ring weights are corrected too
# ---------------------------------------------------------------------------
# The two directions are NOT symmetric, and `M` chooses which is exact:
#
#   M = B' W_B B  ->  B->A exact; A->B carries K&W's accuracy condition
#                     `MA = Mn`, whose residual is the RING rule's quadrature
#                     error on degree-2L products.
#   M = R^2 I     ->  the reverse. The error is CONSERVED, only relocated.
#
# Measured with the A side fitted and the ring NOT (n=96, na3=9): A->B floors at
# 2.99e-5 / 1.64e-3 / 3.75e-3 / 9.57e-3 for L = 2/4/6/8, INDEPENDENT of the
# Cartesian R/h -- identical to three figures at n=96 and n=128, which share a
# ring. That floor sits above the scheme's own target error, so relocating it
# would not have been good enough.
#
# Fitting the RING rule as well removes it outright, because for orthonormal
# real Y_lm on a sphere the exact Gram IS `R^2 I`: making the ring rule exact at
# degree 2L drives `Mn -> R^2 I`, which is the analytic-Gram choice reached
# legitimately rather than imposed. Measured at n=96:
#
#   L            2         4         6         8
#   ||Mn-R^2I||  1.1e-15   4.4e-15   8.6e-15   1.3e-14
#   A->B         8.9e-16   2.4e-15   1.6e-15   7.5e-16
#   B->A         6.9e-16   2.3e-16   1.4e-15   7.3e-16
#   min w_B/w_B0 0.996     0.973     0.594     0.631      (all positive)
#
# Both directions exact at every L, so `na3` stops controlling transfer accuracy
# and `L` becomes a free choice again -- set it by the solution's angular
# content, as intended.
#
# ⚠ THE COST, and it is symmetric to the A side's. `w_B` is the shell's surface
# quadrature, so moving it off the pairing `SAT_interface`'s `eps` uses needs
# the same per-node penalty rescaling that the fitted `W_A` needs on the
# Cartesian side -- `tau_ratio_B` carries it. Adjointness itself is untouched
# (K&W need only ONE shared symmetric `M`, and any diagonal weights), so this
# cannot cost stability; it is a consistency correction, not a stability one.
# At L=4 the shell-side perturbation is 2.7%, the same order as the A side's
# [0.973, 1.045]. At L>=6 it reaches ~40%, which is why L should be set by the
# physics and not raised for margin.

"""A->B: cut-point values `F` (nA x k) to shell-ring values (nB x k)."""
mortar_to_shell(M::MortarOperators, F) = M.Bm * (M.CA * F)

"""B->A: shell-ring values `G` (nB x k) to cut-point values (nA x k)."""
mortar_to_cuts(M::MortarOperators, G) = M.Am * (M.CB * G)

"""
    mortar_adjoint_defect(M) -> Float64

Dimensionless adjointness defect `|| W_A^-1/2 D W_B^-1/2 ||_2` with
`D = W_A P_{B->A} - (W_B P_{A->B})'`. Zero by algebra; measured because the
algebra rests on `Mn` being symmetric in floating point.

Reported dimensionlessly on purpose: the raw norm scales like `h^2` and would
show a fake second-order convergence. The inverse square root is safe despite
`|n_a| -> 0` at the silhouette, since `D` carries a factor of `W_A` on the left
that cancels it exactly.

Assembles the full transfer, so it is a TEST-ONLY path -- production never forms
these matrices.
"""
function mortar_adjoint_defect(M::MortarOperators)
    PBA = M.Am * M.CB                    # nA x nB
    PAB = M.Bm * M.CA                    # nB x nA
    D = Diagonal(M.wA)*PBA - (Diagonal(M.wB)*PAB)'
    sa = Diagonal(1 ./ sqrt.(M.wA))
    sb = Diagonal(1 ./ sqrt.(M.wB))
    return opnorm(sa * D * sb)
end

"""
    mortar_ring_points(op_ring, params, Λ3, center) -> Vector{NamedTuple}

Shell 3's OUTER ring (`ri = nr3`) with its surface quadrature weights
`h^2 H_p H_q |X_p x X_q|` -- the same formula `build_scri_quadrature` uses
(src/diagnostics/scri.jl), and calibrated against `SAT_interface`'s own `eps`:
the surface/volume weight ratio is identically `|grad s|/(h H_1)`.

Takes the BUILT Jacobian rather than finite-differencing the map, so the
tangents are the AD ones the scheme itself uses.
"""
function mortar_ring_points(op_ring, params, Λ3, center)
    @unpack nr3, na3, h = params
    pts = NamedTuple[]
    for block in 1:6, pii in 1:na3, qii in 1:na3
        Λ = Λ3[block, nr3, pii, qii]
        Xp, Xq = Λ.Xp, Λ.Xq
        cx = Xp[2]*Xq[3] - Xp[3]*Xq[2]
        cy = Xp[3]*Xq[1] - Xp[1]*Xq[3]
        cz = Xp[1]*Xq[2] - Xp[2]*Xq[1]
        J  = sqrt(cx^2 + cy^2 + cz^2)
        w  = h^2 * H_table(op_ring)[stencil_id(pii, na3, boundary_width(op_ring))] *
                   H_table(op_ring)[stencil_id(qii, na3, boundary_width(op_ring))] * J
        push!(pts, (block=block, pii=pii, qii=qii,
                    x=Λ.x[1], y=Λ.x[2], z=Λ.x[3], w=w))
    end
    return pts
end

# Which excised body a crossing belongs to. Dispatched on the GEOMETRY, not
# computed unconditionally: for a single ORBITING sphere `nearest_body` would
# compare against a phantom second centre at `-c(t)` and label the far side of
# the real sphere as body 2, silently. One sphere is always body 1.
# Takes the CENTRE that was passed in rather than re-deriving it from `t`: the
# caller already resolved the body-1 centre for the time it is building at, and
# re-deriving it here would be a second source of truth for the same quantity.
_cut_body(::OneSphere, x, y, z, center) = 1
_cut_body(::HarmonicMeanLobes, x, y, z, center) = 1
function _cut_body(::TwoSpheres, x, y, z, center)
    r1 = (x-center[1])^2 + (y-center[2])^2 + (z-center[3])^2
    r2 = (x+center[1])^2 + (y+center[2])^2 + (z+center[3])^2
    return r1 <= r2 ? 1 : 2
end

# The crossing record's CONCRETE type. `NamedTuple[]` is `Vector{NamedTuple}`
# -- an ABSTRACT element type, so every crossing is heap-boxed and every
# `push!` dispatches dynamically, on the hottest loop in the rebuild. Naming
# the type keeps the `c.axis` / `c.body` field interface every caller already
# uses while making the vector a flat, concrete buffer.
#
# Measured share of the rebuild before this: `cut`+`map` are 72% of the host
# cost and `find_boundary` is only ~21% of THAT, so the containers, not the
# arithmetic, are what the sweeps spend their time on.
const Crossing = NamedTuple{(:axis,:sgn,:xi,:yi,:zi,:body,:x,:y,:z,:w),
                            Tuple{Int,Int,Int,Int,Int,Int,
                                  Data.Number,Data.Number,Data.Number,Data.Number}}

# One `find_boundary` result per band point. `mortar_cut_points` and
# `mortar_index_map` each call it on EVERY band point, and each runs once PER
# BODY -- so the same crossing search was performed FOUR times per stage on
# identical inputs. Measured after the container fix it is 34-44% of
# `cut`+`map`, which is itself 72% of the rebuild's host cost.
#
# `Φ` is fixed for the stage (the caller refreshes it before rebuilding), so
# there is exactly one correct answer per band point and caching it is a pure
# memoization -- same values, computed once.
const FBEntry = NTuple{6,Tuple{Data.Number,Int}}

"""
    mortar_find_boundary_cache(op, params, Φ, band) -> Vector{Vector{FBEntry}}

`find_boundary` evaluated once per band point, grouped by `zi` exactly as
`band` is, so a sweep can read entry `k` while visiting band point `k`.
"""
function mortar_find_boundary_cache(op, params, Φ, band)
    @unpack n = params
    out = [Vector{FBEntry}(undef, length(band[zi])) for zi in 1:n]
    Threads.@threads for zi in 1:n
        b = band[zi]; o = out[zi]
        for k in eachindex(b)
            xi = Int(b[k][1]); yi = Int(b[k][2])
            o[k] = find_boundary(op, Φ, Φ[xi,yi,zi], (xi,yi,zi), params)
        end
    end
    return out
end

"""
    mortar_band(params, Φ, mbw) -> Vector{Vector{Tuple{Int32,Int32}}}

The band `0 < Φ <= mbw+1`, grouped by `zi` and in `(yi,xi)` order within each
slab -- i.e. exactly the order the two `n^3` sweeps used to visit it.

**Why this exists.** `mortar_cut_points` and `mortar_index_map` each opened with
a full `n^3` loop whose first statement discarded almost every point: the band
is a SURFACE, ~26k points against 4.2M at n=161, a 160x ratio. Hoisting the
membership test out lets both sweeps iterate the band directly.

Grouping by `zi` rather than returning one flat list is deliberate: it keeps
`mortar_cut_points`' per-slab threading and its serial first-wins merge exactly
as they were, so the result stays BIT-IDENTICAL rather than merely equivalent.
"""
function mortar_band(params, Φ, mbw)
    @unpack n = params
    slabs = [Tuple{Int32,Int32}[] for _ in 1:n]
    Threads.@threads for zi in 1:n
        buf = slabs[zi]
        for yi in 1:n, xi in 1:n
            phi = Φ[xi,yi,zi]
            (phi > 0 && phi <= mbw + 1) && push!(buf, (Int32(xi),Int32(yi)))
        end
    end
    return slabs
end

"""
    mortar_cut_points(op, params, Φ, center) -> Vector{NamedTuple}

Every crossing of the excision surface with a Cartesian grid line, with the
transverse quadrature weight `h^2 H_alpha(b) H_alpha(c)` of its own line.

Uses the scheme's own `find_boundary`/`stencil_id`, and reconstructs each
crossing position EXACTLY as `SAT_line` does, so the surface measured here is
the surface the scheme sees and `zero_interpolation`'s `O(h^k)` location error
stays inside the construction rather than being idealized away.

⚠ **WEIGHT CHOICE — the plain per-index norms are correct here, and the
obvious argument for the alpha-dependent ones is WRONG.** It is tempting to
reason, as the prototype harness's own docstring did, that near the silhouette a
transverse line is itself cut, so its weight should be reduced by that line's
own `alpha` — the partial-cell taper the volume quadrature applies
(`_cartesian_slice_contribution`, src/diagnostics/slice_charges.jl). That
reasoning does not transfer to a SURFACE rule, because the pooling factor
`|n_a|` ALREADY supplies the silhouette suppression. Applying both counts it
twice.

Measured, pooled mass error against `4 pi R^2`:

    R/h        8        11       16       22       30
    plain   -8.6e-3  -2.5e-3  -1.5e-3  -1.2e-3  -7.0e-4     converging
    alpha   -0.072   -0.046   -0.055   -0.064   -0.047      PLATEAUS

The alpha branch carries a ~5% bias that does not converge away, so it cannot
be the consistency-correct weight. `alpha_weights=true` is retained only to
reproduce the harness's runs, and must not be used in production.

(The harness's default happened to be `false`, so every prototype number was
measured on the correct branch despite the docstring arguing for the other.
Porting it to the DOCUMENTED behaviour rather than the measured one would have
put a 5% non-convergent error into production.)

⚠ THREE GUARDS, each of which was a real overcounting bug in the prototype:
  1. **Deduplicate on the crossing's POSITION, not on "is this my index".**
     `ray_intersection` returns `inds1[cart]` or `inds2[cart]` depending on
     whether `alpha < alpha_min`, so the reported bound is sometimes the cell
     on the far side. Every band point on a line reconstructs the same
     position, so that is the reliable key.
  2. **`alpha == 0` with the bound pinned to 1 or n means "no crossing, ran to
     the domain edge"**, not a crossing at the node. Without this guard every
     uncut ray manufactures one -- a 12x overcount.
  3. **Only where that side's penalty is ACTIVE.** `stencil_id` saturates at
     the interior row deep inside a segment, where `x - (alpha+sid-1)h` stops
     being line-invariant; `SAT_line` never notices because `elq`/`erq` zero
     those rows. Same `sat_zero_range_l/r` gate here, or each crossing is
     reconstructed at ~2.3 different positions.
"""
function mortar_cut_points(op, params, Φ, center, geom=OneSphere();
                          alpha_weights::Bool=false, band=nothing, fbcache=nothing)
    @unpack n, h, l = params
    opx = axis_op(op, Val(:x)); opy = axis_op(op, Val(:y)); opz = axis_op(op, Val(:z))
    bx = boundary_width(opx); by = boundary_width(opy); bz = boundary_width(opz)
    mbw = max_boundary_width(op)

    # THREADED OVER `zi`, WITH THE DEDUPLICATION LEFT SERIAL -- and that split
    # is what keeps the result bit-identical rather than merely equivalent.
    #
    # The per-point work (`find_boundary` and the crossing reconstruction) is
    # read-only in `Φ` and independent between points, so it threads directly.
    # The `seen` set is NOT independent: for the z family the key is
    # `(3, xi, yi, c/h)` with no `zi` in it, so the same crossing is reached
    # from band points in DIFFERENT z slabs and the dedup genuinely spans them.
    # A per-thread `seen` would keep one copy per slab.
    #
    # So each slab collects its candidates in its own order, and one serial
    # pass then applies `seen` over the slabs in `zi` order. The serial loop
    # keeps the FIRST occurrence in `(zi, yi, xi)` order, which is exactly what
    # the original single loop kept -- so `pts` comes out in the same order with
    # the same members, and every prototype number and every row of `Am` is
    # unchanged. The merge is a Set insert per candidate, microseconds against
    # the `n^3` sweep.
    slabs = [Crossing[] for _ in 1:n]
    bnd = band === nothing ? mortar_band(params, Φ, mbw) : band
    fbc = fbcache

    Threads.@threads for zi in 1:n
      buf = slabs[zi]
      # ⚠ Widened back to Int. The band stores Int32 to halve its footprint,
        # but the crossing records below carry `xi`/`yi` as FIELDS, and leaving
        # them Int32 silently changes the stored NamedTuple's type -- same
        # values, different layout. The bit-identical gate caught exactly that.
      fbz = fbc === nothing ? nothing : fbc[zi]
      for (k, (xi32, yi32)) in enumerate(bnd[zi])
        xi = Int(xi32); yi = Int(yi32)
        inds = (xi, yi, zi)
        phi = Φ[inds...]

        int_data = fbz === nothing ?
                   find_boundary(op, Φ, phi, inds, params) : fbz[k]
        (arx,nrx),(ary,nry),(arz,nrz),(alz,nlz),(aly,nly),(alx,nlx) = int_data
        sx, ax = stencil_id(xi, nlx, nrx, bx, alx, arx)
        sy, ay = stencil_id(yi, nly, nry, by, aly, ary)
        sz, az = stencil_id(zi, nlz, nrz, bz, alz, arz)
        # The plain per-index norms (`alpha_weights=false`) are the
        # production setting and the measured-correct one; `true` is retained
        # only to reproduce the harness's alternative branch, which carries a
        # ~5% non-convergent mass bias. See the WEIGHT CHOICE note in this
        # function's docstring.
        wx = alpha_weights ? evalpoly(ax, Halpha_table(opx)[sx]) :
                             H_table(opx)[stencil_id(xi, n, bx)]
        wy = alpha_weights ? evalpoly(ay, Halpha_table(opy)[sy]) :
                             H_table(opy)[stencil_id(yi, n, by)]
        wz = alpha_weights ? evalpoly(az, Halpha_table(opz)[sz]) :
                             H_table(opz)[stencil_id(zi, n, bz)]
        x, y, z = coord(inds, h, l)

        for (axis, aL, nbL, aR, nbR, sid, opa, wB1, wB2) in
                ((1, alx, nlx, arx, nrx, sx, opx, wy, wz),
                 (2, aly, nly, ary, nry, sy, opy, wx, wz),
                 (3, alz, nlz, arz, nrz, sz, opz, wx, wy))
            bwa = boundary_width(opa)
            base = (x, y, z)[axis]
            for (al, nb, sgn) in ((aL, nbL, -1), (aR, nbR, +1))
                isfinite(al) || continue
                (al == 0 && (nb == 1 || nb == n)) && continue      # guard 2
                if sgn < 0                                          # guard 3
                    sid in sat_zero_range_l(opa) && continue
                else
                    sid in sat_zero_range_r(opa) && continue
                end
                c = sgn < 0 ? base - (al + sid - 1)*h :
                              base + (al + 2*bwa + 1 - sid)*h
                abs(c) <= l/2 || continue
                xx, yy, zz = axis == 1 ? (c, y, z) :
                             axis == 2 ? (x, c, z) : (x, y, c)
                # The body is taken from the CROSSING's own position, not the
                # band point's. A band point in the gap between the two spheres
                # can, in principle, reach one body going left and the other
                # going right; the clearance condition makes that unlikely but
                # does not forbid it, and a wrong body here would hand the
                # crossing another sphere's donor with nothing out of range.
                body = _cut_body(geom, xx, yy, zz, center)
                push!(buf, (axis=axis, sgn=sgn, xi=xi, yi=yi, zi=zi, body=body,
                            x=xx, y=yy, z=zz, w=h^2*wB1*wB2))
            end
        end
      end
    end

    # The serial merge: same order, same first-wins rule, same `seen` key.
    pts = Crossing[]
    # ⚠ THE BUCKET IS AN INTEGER, AND ITS NEIGHBOURS ARE CHECKED. The key was
    # `round(coord/h, digits=6)` compared by float equality, which is a knife
    # edge: two reconstructions of ONE crossing can differ by an ulp and still
    # straddle a rounding tie. Measured at n=126, body 1, z-line (58,84) --
    # `coord/h = 16.3411035` exactly, where a 4.4e-15 difference rounds to
    # 16.341103 and 16.341104. Both copies survived, the line reported FOUR
    # crossings of a convex sphere, and `mortar_index_map`'s donor slot stopped
    # being injective 2 hours into an evolution.
    #
    # An integer bucket plus its two neighbours removes the float comparison
    # entirely. The margin is enormous: a genuine second crossing of the same
    # line is O(2R/h) away, which is ~2.6e7 buckets here, so widening the match
    # by one bucket cannot merge two real crossings.
    seen = Set{NTuple{4,Int}}()
    for zi in 1:n, c in slabs[zi]
        ti = c.axis == 1 ? c.yi : c.xi
        tj = c.axis == 3 ? c.yi : c.zi
        b  = round(Int, (c.x,c.y,c.z)[c.axis]/h * 1_000_000)         # guard 1
        ((c.axis,ti,tj,b)   in seen ||
         (c.axis,ti,tj,b-1) in seen ||
         (c.axis,ti,tj,b+1) in seen) && continue
        push!(seen, (c.axis,ti,tj,b))
        push!(pts, c)
    end
    return _prune_overfull_lines(pts, params, center, geom)
end

# How close two reconstructions of a crossing must be to count as the same
# point, and how far off the sphere a crossing may sit, both in units of `h`.
#
# MEASURED, not chosen: over 141,512 cut points at h = 1.25/1.00/0.80 the
# surface residual |r-R|/h has median 2.3e-4/1.5e-4/1.0e-4 and MAXIMUM
# 5.7e-4/3.6e-4/2.4e-4 -- no tail whatever, max only 2.4x median, and |r-R|
# itself converging at order 2.97, which matches `zero_interpolation`'s
# independently measured ~3.1. So 1e-2 sits 17x above the worst genuine
# residual at the coarsest rung and cannot touch a real crossing.
const CUT_MERGE_TOL   = 1//100
const CUT_SURFACE_TOL = 1//100

"""
    _prune_overfull_lines(pts, params, center, geom) -> pts

A convex sphere cuts a grid line at most TWICE. This drops anything beyond
that, and shouts about it.

⚠ **WHY THIS EXISTS.** `mortar_index_map` assumes one crossing per donor slot,
and a third entry on one (axis, body, transverse) line makes the slot map
non-injective -- which killed an n=126 binary run at t~376 after 2h of
evolution. The first diagnosis was that the `sgn` LABELLING was degenerate;
labelling by crossing ordinal instead (see `mortar_donor_slots`) was verified
bit-identical on a healthy run and then reported the real condition: three
crossings, which no labelling can fix because the cut list itself is wrong.

The event is far too rare to find by scanning -- the degeneracy window in `t`
is ~1e-4 wide while an evolution samples a body position every STAGE, ~50,000
of them -- so the repair is applied in place and REPORTED rather than hunted.

Two failure modes are possible and they need opposite repairs, so both are
handled and the diagnostic prints enough to say which occurred:

  (a) a spurious reconstruction OFF the sphere -- dropped by surface residual;
  (b) a near-duplicate of a genuine crossing that the position dedup missed,
      its key differing by more than `digits=6` -- merged by proximity.

Dedup rounds `coord/h` to 1e-6 while the measured reconstruction spread is
~1e-4, so (b) is entirely possible and a residual rule ALONE would silently
keep two copies of one crossing and discard a real one.

Identity when no line is over-full, which is the common case by an enormous
margin: the returned vector is the same object with the same order.
"""
function _prune_overfull_lines(pts, params, center, geom)
    @unpack n, h, n_crossings = params
    nbody = max(1, n_crossings ÷ 2)

    # ⚠ COUNT FIRST, ON A DENSE TABLE, AND BAIL OUT. This runs on EVERY mortar
    # rebuild -- ten per step at the `:stage` cadence -- over ~11.5k crossings
    # per body. A `Dict` here would be ~1e9 hash operations across an n=126
    # run, which is exactly why `mortar_index_map` dropped its own Dict. The
    # key is a number already in hand, so counting costs one Int8 array per
    # axis (95 KB at n=126) and the common case returns `pts` untouched without
    # allocating anything else.
    kidx(c) = (c.body + nbody*((c.axis == 1 ? c.yi : c.xi) - 1)
                      + nbody*n*((c.axis == 3 ? c.yi : c.zi) - 1))
    cnt = ntuple(_ -> zeros(Int8, nbody*n*n), 3)
    worst = Int8(0)
    for c in pts
        k = kidx(c)
        v = (cnt[c.axis][k] += Int8(1))
        v > worst && (worst = v)
    end
    worst <= 2 && return pts

    # Rare path only: now it is worth grouping properly.
    groups = Dict{NTuple{4,Int},Vector{Int}}()
    for (r, c) in enumerate(pts)
        ti = c.axis == 1 ? c.yi : c.xi
        tj = c.axis == 3 ? c.yi : c.zi
        push!(get!(() -> Int[], groups, (c.axis, c.body, ti, tj)), r)
    end
    over = [(k, v) for (k, v) in groups if length(v) > 2]
    isempty(over) && return pts

    cen(b) = center === nothing ? (0.0,0.0,0.0) :
             (b == 1 ? (center[1],center[2],center[3]) :
                       (-center[1],-center[2],-center[3]))
    resid(c) = let cb = cen(c.body)
        abs(sqrt((c.x-cb[1])^2 + (c.y-cb[2])^2 + (c.z-cb[3])^2) - params.r_exc)/h
    end

    drop = Set{Int}()
    for (k, v) in over
        axis, body, ti, tj = k
        @warn """OVER-FULL CUT LINE: axis=$axis body=$body transverse=$((ti,tj)) \
                 has $(length(v)) crossings; a convex sphere admits 2."""
        for r in v
            c = pts[r]
            @info @sprintf("  cut row=%d sgn=%+d band=(%d,%d,%d) coord=%+.12f |r-R|/h=%.4e",
                           r, c.sgn, c.xi, c.yi, c.zi, (c.x,c.y,c.z)[axis], resid(c))
        end
        # (b) merge by proximity first -- keep the smaller residual of a pair.
        keep = Int[]
        for r in v
            cr = (pts[r].x, pts[r].y, pts[r].z)[axis]
            j = findfirst(q -> abs((pts[q].x,pts[q].y,pts[q].z)[axis] - cr) <=
                               CUT_MERGE_TOL*h, keep)
            if j === nothing
                push!(keep, r)
            else
                @info @sprintf("  MERGED rows %d and %d: |dx|/h=%.3e <= %.3e",
                               r, keep[j],
                               abs((pts[keep[j]].x,pts[keep[j]].y,pts[keep[j]].z)[axis]-cr)/h,
                               Float64(CUT_MERGE_TOL))
                resid(pts[r]) < resid(pts[keep[j]]) && (keep[j] = r)
            end
        end
        # (a) then by surface residual, keeping the two that lie ON the sphere.
        if length(keep) > 2
            sort!(keep; by = r -> resid(pts[r]))
            for r in keep[3:end]
                @info @sprintf("  DROPPED row %d: |r-R|/h=%.4e (tol %.3e)",
                               r, resid(pts[r]), Float64(CUT_SURFACE_TOL))
            end
            keep = keep[1:2]
        end
        for r in v
            r in keep || push!(drop, r)
        end
    end
    isempty(drop) && return pts
    @warn "pruned $(length(drop)) crossing(s) from $(length(over)) over-full line(s)"
    return [c for (r, c) in enumerate(pts) if !(r in drop)]
end

# ---------------------------------------------------------------------------
# PACK / UNPACK -- the index map between the donor arrays and the mortar rows
# ---------------------------------------------------------------------------
#
# The mortar wants the cut values as a dense `nA`-vector (one row of `Am` per
# crossing); the scheme stores them as three `(n_crossings, n, n)` arrays, one
# per axis family, indexed by (crossing, transverse, transverse). This is the
# permutation between the two, built once at setup and then used in both
# directions:
#
#   pack   D -> F   gather:  F[row, :] = D_a[lin]      (feeds A->B)
#   unpack F -> D   scatter: D_a[lin]  = F[row, :]     (receives B->A)
#
# Both are injective by construction, so the scatter needs no atomics --
# which is the only reason the reverse direction is expressible at all in a
# codebase that has none (verified: `grep -r atomic src/` is empty).

"""
    mortar_donor_slot(c, n_crossings) -> (ci, ti, tj)

Where crossing `c` lives in its axis family's `(n_crossings, n, n)` donor
array.

**The two transverse indices are exactly `SAT_in`'s** (`src/operators/
abstract.jl`), which reads `Dx[.., yi, zi]`, `Dy[.., xi, zi]`, `Dz[.., xi,
yi]` -- the axis's own index is the one dropped, and for `z` the survivors are
`(xi, yi)` in that order, NOT `(yi, xi)`. Getting either wrong transposes the
donor field on one family only, which is a 1-in-3 error that a symmetric test
problem cannot see.

**The crossing index follows `SAT_line`'s branch geometry.** `sgn = -1` is the
`alpha_l` branch, which reconstructs its crossing at `base - (alpha_l + sid -
1)h`, i.e. BELOW the band point -- so it is reached by a point sitting on the
HIGH side of the body, and the crossing it finds is the UPPER of the line's
two. Hence `sgn < 0 -> ci = 2`, matching `SAT_in`'s `Dx[2, ..]` being passed
as `Udl`. The mapping is a labelling convention on both sides and agreeing
with it is the whole content of this function.

**With TWO excised spheres a line can meet BOTH**, giving four distinct
crossings that `sgn` alone labels with two values -- so the slot is no longer
injective and `mortar_index_map`'s duplicate check fires. The body index
supplies the missing bit: body 1 takes `ci in 1:2`, body 2 takes `ci in 3:4`,
which is why `n_crossings` is a `Params` field and never the literal 2. A line
along the orbital axis passes through both spheres, so this is not a corner
case -- it is on the x-axis at t=0 by construction.
"""
@inline function mortar_donor_slot(c)
    ci = (c.sgn < 0 ? 2 : 1) + 2*(c.body - 1)
    ti = c.axis == 1 ? c.yi : c.xi
    tj = c.axis == 3 ? c.yi : c.zi
    return ci, ti, tj
end

"""
    mortar_donor_slots(cuts, params) -> Vector{NTuple{3,Int32}}

Every cut's `(ci, ti, tj)` donor slot, with `ci` taken from the crossing's
ORDINAL ALONG ITS LINE instead of from `sgn`.

⚠ **`sgn` IS NOT A PROPERTY OF THE CROSSING.** It records which `find_boundary`
branch a BAND POINT took to reach it. On a line nearly tangent to a sphere the
`alpha_min` shift can report both of that sphere's crossings from band points on
the same side, so both carry the same `sgn`, both survive the position-keyed
dedup, and both then claim one slot. `mortar_index_map` asserts and the run
dies -- loudly, which is the one good thing about it, but it kills an otherwise
healthy evolution at an unpredictable orbital phase. Measured: a 60-phase sweep
of a full orbit at five resolutions found ZERO collisions, yet an evolution
samples a body position per STAGE and the n=126 superradiance run hit one at
t~1100 (slot (3,1,58,84)).

The ordinal is intrinsic: order a body's crossings on a line by their
coordinate, lower first. **In the non-degenerate case this is EXACTLY the old
labelling** -- `sgn = +1` is the `aR` branch, reached from a band point below
the body, which finds that body's LOWER crossing and was already mapped to
`ci = 1`. `test_mortar.jl` pins that agreement rather than leaving it asserted
here, so the fix is verified to be a no-op wherever the old rule was valid.

Dense tables keyed by `(body, ti, tj)`, matching `mortar_index_map`'s reason for
dropping its `Dict`: the key is a number the caller already has.
"""
function mortar_donor_slots(cuts, params)
    @unpack n, n_crossings = params
    out    = Vector{NTuple{3,Int32}}(undef, length(cuts))
    nbody  = max(1, n_crossings ÷ 2)
    ktot   = nbody*n*n
    frow = ntuple(_ -> zeros(Int32,   ktot), 3)
    fcrd = ntuple(_ -> zeros(Float64, ktot), 3)
    fcnt = ntuple(_ -> zeros(Int8,    ktot), 3)
    for (row, c) in enumerate(cuts)
        _, ti, tj = mortar_donor_slot(c)
        @smart_assert 1 <= ti <= n && 1 <= tj <= n "transverse index out of range"
        @smart_assert 1 <= c.body <= nbody "body $(c.body) exceeds n_crossings/2 = $nbody"
        a   = c.axis
        crd = (c.x, c.y, c.z)[a]
        k   = c.body + nbody*(ti-1) + nbody*n*(tj-1)
        cnt = (fcnt[a][k] += Int8(1))
        # A sphere is convex, so one body cuts a line at most twice. A third
        # means the cut list itself is wrong (a failed dedup), not a labelling
        # problem, and no ordinal can repair it.
        @smart_assert cnt <= 2 """
            body $(c.body) has $(cnt) crossings on axis $a at transverse \
            $((ti,tj)) -- a convex surface admits at most two, so the cut list \
            is wrong rather than the labelling."""
        base = Int32(2*(c.body - 1))
        if cnt == 1
            frow[a][k] = Int32(row); fcrd[a][k] = crd
            out[row] = (base + Int32(1), Int32(ti), Int32(tj))
        else
            other = frow[a][k]
            lower = crd < fcrd[a][k]
            out[row]   = (base + Int32(lower ? 1 : 2), Int32(ti), Int32(tj))
            out[other] = (base + Int32(lower ? 2 : 1), Int32(ti), Int32(tj))
        end
    end
    return out
end

"""
Permutation between the mortar's dense row space and the three donor arrays,
together with the grid ANCHOR from which each crossing's boundary state is
reconstructed.

`rows[a][k]` is the row of `Am`/`F` holding slot `lin[a][k]` of axis family
`a`'s `(n_crossings, n, n)` array. Kept per family rather than sorting the cut
list, so the rows of `Am` stay in the order `mortar_cut_points` produced them
and every prototype number remains reproducible bit for bit. Per family is also
the right shape for the gather: the slice direction is a `Val` at each launch,
so three launches keep a uniform read footprint where one branching launch
would not.

`anchor[a][k] = (xi, yi, zi, sid, alpha)` is the single band point that
reconstructs crossing `rows[a][k]`, chosen once at setup.
"""
struct MortarIndexMap
    rows::NTuple{3,Vector{Int32}}
    lin ::NTuple{3,Vector{Int32}}
    anchor::NTuple{3,Vector{Tuple{Int32,Int32,Int32,Int32,Float64}}}
    ncr::Int
    n::Int
end

Base.show(io::IO, m::MortarIndexMap) = print(io,
    "MortarIndexMap(", sum(length, m.rows), " crossings: ",
    join(length.(m.rows), "/"), " on x/y/z, into ",
    m.ncr, "x", m.n, "x", m.n, " per family)")

# ---------------------------------------------------------------------------
# WHY THE ANCHOR IS PRECOMPUTED RATHER THAN CHOSEN BY A RULE IN THE KERNEL
# ---------------------------------------------------------------------------
# Several band rows reconstruct the same crossing (measured: 2.99 on average
# for DP52), and `SAT_line` evaluates the reconstruction independently in each
# -- fine for a penalty, fatal for a gather, because parallel writes of the
# same slot differ in the last bits and the winner is not reproducible. The
# bit-identical state-hash gate would go red for a reason having nothing to do
# with the physics. So exactly ONE row must write, and it must be named at
# setup.
#
# ⚠ THE OBVIOUS RULE -- "the row closest to the crossing", `sid == 1` on the
# left and `sid == 2*bw+1` on the right -- IS WRONG, and measurably so. When a
# crossing falls within `alpha_min` of a grid node, `find_boundary` reports the
# bound as the node on the FAR side and shifts `alpha` by one cell, so the
# closest row lies inside the excised region and never enters the band at all.
# That is not a rare coincidence: measured at R/h=13, DP52, offset centre,
#
#     l-branch rows present:  {2,3} on 816 slots,   {1,2,3} on 782
#     r-branch rows present:  {6,7,8} on 805,       {6,7,8,9} on 793
#
# -- i.e. the nearest row is absent about HALF the time, which is exactly what
# a uniformly distributed `alpha` against `alpha_min = 1/2` predicts. A kernel
# using that rule would silently leave half the donors at zero.
#
# ⚠ AND `sat_zero_range` IS NOT THE SAME SET AS "this row reconstructs".
# Measured across all eight operators, the rows whose `e` coefficients form a
# partition of unity are exactly `active_l` on the left and exactly `active_r`
# on the right -- EXCEPT for DP42/DP52, whose `sat_zero_range_r = 1:5` leaves
# `sid = 6` nominally active although its row sums to zero. It is harmless in
# `SAT_line` (the penalty amplitude is `e[sid,1] = 0`, so the term vanishes on
# its own) but it is NOT harmless as an anchor: that row reconstructs `Ub = 0`
# exactly, and a gather anchored there would hand the mortar a zero. Hence the
# partition-of-unity test below rather than a range check.
#
# Precomputing sidesteps both. The choice among reconstructing rows is free --
# they agree to roundoff, which is M0's row-independence property -- so the
# sweep simply takes the first it meets and the constructor verifies it lands
# on the crossing the cut list recorded.

"""Does closure row `sid` at offset `alpha` actually reconstruct a boundary
value? True iff its `e` coefficients are a partition of unity -- M0's verified
identity, and the only property the reconstruction relies on."""
@inline mortar_reconstructs(opa, sid, alpha) =
    abs(sum(evalpoly(alpha, c) for c in e_coeffs_table(opa)[sid,:]) - 1) < 1e-10

"""
    mortar_index_map(op, params, Phi, cuts) -> MortarIndexMap

Build the pack/unpack permutation and the gather anchors for `cuts` (in
`mortar_cut_points` order).

⚠ **The injectivity assert is not a formality -- it is what caught the
two-sphere labelling.** `mortar_cut_points` deduplicates on the crossing's
POSITION, while a donor slot is keyed by `(axis, sgn, transverse, transverse)`.
For one convex body those agree: a line meets the surface twice and the two
crossings carry opposite `sgn`. For the two-sphere geometry a line can meet
FOUR times, and `sgn` still supplies only two labels -- so two distinct
crossings would land in the same slot and one would silently overwrite the
other. There is no error anywhere else in the chain to catch that: the transfer
stays the right shape, the energy stays bounded, and the answer is just wrong
on the lines that see both bodies. `mortar_donor_slot` therefore adds the BODY
(`ci in 1:2` for body 1, `3:4` for body 2), and the anchor sweep below must
resolve the body the SAME way -- from the reconstructed crossing's own
position, not from the band point's.

That second half is easy to miss and the assert caught it: with the anchors
still labelling every crossing body 1, a sphere-2 crossing at `x = -45.29` was
matched to a sphere-1 crossing at `x = +34.71` on the same line, and the
position check fired rather than the run proceeding with a rotated donor.
"""
function mortar_index_map(op, params, Φ, cuts, geom=OneSphere(), center=nothing, body::Int=1;
                          band=nothing, fbcache=nothing)
    @unpack n, h, l, n_crossings = params
    rows = ntuple(_ -> Int32[], 3)
    lin  = ntuple(_ -> Int32[], 3)
    # ⚠ DENSE ARRAYS, NOT Dicts, and the key is one the code already computes.
    # The slot `(axis,ci,ti,tj)` maps injectively onto
    #     idx = ci + n_crossings*(ti-1) + n_crossings*n*(tj-1)   in 1:ncr*n^2
    # per axis -- which is EXACTLY the linear donor index pushed into `lin`
    # three lines down. So a `Dict{NTuple{4,Int},Int}` was hashing a tuple to
    # recover a number already in hand. At n=121, ncr=4 each table is
    # 4*121^2 = 58,564 Int32 (234 KB), against a Dict lookup per crossing and
    # per anchor candidate on the hottest loop in the rebuild.
    #
    # `slot_of_row` existed only for the injectivity assert, so it folds into
    # the same table: a non-zero entry IS the collision.
    slotn = n_crossings*n*n
    slot_of_row = ntuple(_ -> zeros(Int32, slotn), 3)
    # Slots by CROSSING ORDINAL, not by `sgn` -- see `mortar_donor_slots`. The
    # assert below is kept: with an intrinsic label a collision can no longer
    # be a labelling artifact, so if it ever fires it means something real.
    slots = mortar_donor_slots(cuts, params)
    for (row, c) in enumerate(cuts)
        ci, ti, tj = slots[row]
        @smart_assert 1 <= ci <= n_crossings "crossing index $ci exceeds n_crossings=$n_crossings"
        idx = ci + n_crossings*(ti-1) + n_crossings*n*(tj-1)
        @smart_assert slot_of_row[c.axis][idx] == 0 """
            two crossings share donor slot $((c.axis,ci,ti,tj)) AFTER ordinal \
            labelling -- so this is not the sgn degeneracy. Two distinct \
            crossings of one body share a line and a coordinate order, which \
            means the cut list or the body partition is wrong."""
        slot_of_row[c.axis][idx] = Int32(row)
        push!(rows[c.axis], row)
        push!(lin[c.axis], idx)
    end

    # Anchors: one reconstructing band row per crossing, in the order `rows`
    # already fixed. `taken` maps a slot to its index within its family.
    taken = ntuple(_ -> zeros(Int32, slotn), 3)
    for a in 1:3, (k, row) in enumerate(rows[a])
        ci, ti, tj = slots[row]
        taken[a][ci + n_crossings*(ti-1) + n_crossings*n*(tj-1)] = Int32(k)
    end
    A = ntuple(a -> fill((Int32(0),Int32(0),Int32(0),Int32(0),NaN), length(rows[a])), 3)

    opx = axis_op(op, Val(:x)); opy = axis_op(op, Val(:y)); opz = axis_op(op, Val(:z))
    mbw = max_boundary_width(op)
    # Same band list the cut sweep used, in the same (zi,yi,xi) order, so the
    # "first reconstructing row wins" rule picks the same row it always did.
    bnd = band === nothing ? mortar_band(params, Φ, mbw) : band
    for zi in 1:n, (k,(xi32,yi32)) in enumerate(bnd[zi])
        xi = Int(xi32); yi = Int(yi32)
        φ = Φ[xi,yi,zi]
        inds = (xi,yi,zi)
        (arx,nrx),(ary,nry),(arz,nrz),(alz,nlz),(aly,nly),(alx,nlx) =
            fbcache === nothing ? find_boundary(op,Φ,φ,inds,params) : fbcache[zi][k]
        x,y,z = coord(inds,h,l)
        for (axis,al,ar,nl,nr,opa,base,i,ti,tj) in
                ((1,alx,arx,nlx,nrx,opx,x,xi,yi,zi),
                 (2,aly,ary,nly,nry,opy,y,yi,xi,zi),
                 (3,alz,arz,nlz,nrz,opz,z,zi,xi,yi))
            bwa = boundary_width(opa)
            sid = stencil_id(i, nl, nr, bwa)
            for (ci0, α, zr, pos) in
                    ((2, al, sat_zero_range_l(opa), base - (al + sid - 1)*h),
                     (1, ar, sat_zero_range_r(opa), base + (ar + 2*bwa + 1 - sid)*h))
                isfinite(α) || continue
                # The body of THIS crossing, by the same rule `mortar_cut_points`
                # used, evaluated at the same reconstructed position. Anything
                # else and the anchor and the cut point disagree about which
                # sphere the slot belongs to.
                pt = axis == 1 ? (pos,y,z) : axis == 2 ? (x,pos,z) : (x,y,pos)
                cb = _cut_body(geom, pt[1], pt[2], pt[3], center)
                # Anchors for the OTHER body belong to the other mortar; its
                # slots are absent from `taken` and would be skipped anyway,
                # but skipping here keeps the position assert from comparing
                # crossings that were never meant to match.
                cb == body || continue
                ci = ci0 + 2*(cb - 1)
                # BOTH clauses are needed and neither implies the other.
                # `sat_zero_range` says whether THIS SIDE's penalty is live;
                # the partition-of-unity test says whether the row
                # reconstructs at all. The e-coefficient rows are shared
                # between the two sides, so a row that reconstructs for the
                # right (sid=7, DP52) still passes the second test when asked
                # about the left -- and would then place its "crossing" a
                # whole closure away, on a line that has no crossing at all.
                # The position assert below caught exactly that on its first
                # run; without the range clause it fires at once.
                sid in zr && continue
                mortar_reconstructs(opa, sid, α) || continue
                k = Int(taken[axis][ci + n_crossings*(ti-1) + n_crossings*n*(tj-1)])
                k == 0 && continue
                isnan(A[axis][k][5]) || continue     # first reconstructing row wins
                cut = cuts[rows[axis][k]]
                @smart_assert abs((cut.x,cut.y,cut.z)[axis] - pos) < 1e-10*h """
                    anchor at $(inds) reconstructs its crossing at $pos but the \
                    cut list records $((cut.x,cut.y,cut.z)[axis]) -- the band row \
                    and the cut point disagree about WHICH crossing this slot is."""
                A[axis][k] = (Int32(xi),Int32(yi),Int32(zi),Int32(sid),α)
            end
        end
    end

    for a in 1:3, k in eachindex(A[a])
        @smart_assert !isnan(A[a][k][5]) """
            crossing $(cuts[rows[a][k]]) has no reconstructing band row, so \
            nothing can gather its boundary state. See the anchor note in \
            src/domain/mortar.jl."""
    end
    return MortarIndexMap(rows, lin, A, n_crossings, n)
end

"""
    mortar_pack!(F, D, map)

Gather the donor arrays' cut values into the mortar's dense row space.
`F` is `nA x nfield`; `D` is the three-tuple of `(ncr, n, n)` arrays.
"""
function mortar_pack!(F, D, m::MortarIndexMap)
    for a in 1:3, k in eachindex(m.rows[a])
        F[m.rows[a][k]] = D[a][m.lin[a][k]]
    end
    return F
end

"""
    mortar_unpack!(D, F, map)

Scatter the mortar's dense row space back into the donor arrays. Slots with
no crossing are left untouched, so the caller must zero `D` once at setup --
`SAT_in` reads every slot unconditionally and a stale value there would be
applied with `sat_zero_range`'s zero coefficient, i.e. silently ignored, but
only for as long as that stays true.
"""
function mortar_unpack!(D, F, m::MortarIndexMap)
    for a in 1:3, k in eachindex(m.rows[a])
        D[a][m.lin[a][k]] = F[m.rows[a][k]]
    end
    return D
end

"""
    mortar_gather_arrays(m) -> (i=, j=, k=, sid=, alpha=, row=)

Struct-of-arrays form of the anchors, in exactly the shape
`launch_crossing_gather!` destructures. Host arrays; a GPU run uploads them once
at setup, since v1's cut set never moves.

NAMED rather than positional on purpose: the launcher reads `g.sid`, `g.alpha`
and so on, and a positional tuple that merely happened to be in the right order
would let the two drift apart silently. They did, once -- the launcher was
changed to fields while this still returned a plain tuple, and only the full
suite caught it.
"""
mortar_gather_arrays(m::MortarIndexMap) =
    (i     = ntuple(a -> [t[1] for t in m.anchor[a]], 3),
     j     = ntuple(a -> [t[2] for t in m.anchor[a]], 3),
     k     = ntuple(a -> [t[3] for t in m.anchor[a]], 3),
     sid   = ntuple(a -> [t[4] for t in m.anchor[a]], 3),
     alpha = ntuple(a -> [t[5] for t in m.anchor[a]], 3),
     row   = ntuple(a -> copy(m.rows[a]), 3))

# ---------------------------------------------------------------------------
# THE PER-STAGE TRANSFER -- four GEMMs, no custom kernel
# ---------------------------------------------------------------------------
#
# `CellArray`'s `B=0` layout is `(ncell, 5, 1)`: the five state components are
# already CONTIGUOUS COLUMNS. So the dense matrix the GEMM wants is a reshape
# of the buffer the gather kernel writes -- no repacking, no copy, and the
# same expression works for `Array` and `CuArray`. That is the whole reason
# the mortar needs no kernel of its own.

"""The `ncell x 5` matrix view of a 1-D `CellArray{StateVector}` buffer."""
@inline mortar_matrix(F) = reshape(F.data, size(F.data,1), size(F.data,2))

"""
Backend-resident transfer operators, with the Gram solve already folded into
`CA`/`CB` so each direction is two GEMMs through the `(L+1)^2`-dimensional
harmonic core.
"""
struct MortarTransfer{M<:AbstractMatrix}
    Am::M
    Bm::M
    CA::M
    CB::M
    tmp::M      # (L+1)^2 x 5 scratch, the harmonic core
end

MortarTransfer(M::MortarOperators, S::Type{<:StateVector}=ScalarState) =
    MortarTransfer(to_device(M.Am), to_device(M.Bm),
                   to_device(M.CA), to_device(M.CB),
                   to_device(mortar_scratch(S, size(M.CA,1))))

# Harmonic-core scratch: `(L+1)^2 x 5` for the scalar; for the 4-potential the
# five `4 x (L+1)^2` component blocks side by side (see `potential_columns`).
mortar_scratch(::Type{ScalarState}, nL) = zeros(nL, 5)
mortar_scratch(::Type{PotentialState}, nL) = zeros(4, 5*nL)

"""A->B: cut-point values `F` (nA x 5) to shell-ring values `G` (nB x 5)."""
function mortar_to_shell!(G, T::MortarTransfer, F)
    mul!(T.tmp, T.CA, mortar_matrix(F))
    mul!(mortar_matrix(G), T.Bm, T.tmp)
    return G
end

"""B->A: shell-ring values `G` (nB x 5) to cut-point values `F` (nA x 5)."""
function mortar_to_cuts!(F, T::MortarTransfer, G)
    mul!(T.tmp, T.CB, mortar_matrix(G))
    mul!(mortar_matrix(F), T.Am, T.tmp)
    return F
end

"""
    potential_columns(F) -> (4, ncell, 5) array view

A 4-potential buffer as plain numbers. `CellArray`'s `B=0` layout stores the
five state components as contiguous columns of `FourVector`s, so in memory
each component is a contiguous `4 x ncell` block with `μ` fastest. The
transfer acts on the cell index, so per component it is
`G_c = F_c CAᵀ Bmᵀ`, the transpose of the scalar product, with all four `μ`
carried by one GEMM and no repacking.
"""
@inline potential_columns(F) =
    reshape(reinterpret(Data.Number, vec(F.data)), 4, size(F.data,1), 5)

@inline _core_block(T::MortarTransfer, c) =
    view(T.tmp, :, (c-1)*size(T.CA,1)+1:c*size(T.CA,1))

function mortar_to_shell!(G::AbstractArray{PotentialState}, T::MortarTransfer, F)
    Fv = potential_columns(F); Gv = potential_columns(G)
    for c in 1:5
        mul!(_core_block(T,c), view(Fv,:,:,c), transpose(T.CA))
        mul!(view(Gv,:,:,c), _core_block(T,c), transpose(T.Bm))
    end
    return G
end

function mortar_to_cuts!(F::AbstractArray{PotentialState}, T::MortarTransfer, G)
    Fv = potential_columns(F); Gv = potential_columns(G)
    for c in 1:5
        mul!(_core_block(T,c), view(Gv,:,:,c), transpose(T.CB))
        mul!(view(Fv,:,:,c), _core_block(T,c), transpose(T.Am))
    end
    return F
end

"""
    mortar_ring_row(block, pii, qii, na3)

Row of `Bm`/`G` for shell-ring node `(block, pii, qii)`.

`mortar_ring_points` iterates `for block in 1:6, pii in 1:na3, qii in 1:na3`,
and in Julia the LAST index of such a loop varies fastest -- so `qii` is the
unit stride. The shell-side kernel computes this arithmetically instead of
carrying a map; `test_mortar.jl` checks it against the list `mortar_ring_points`
actually produces, because an off-by-one here rotates the donor field around
the sphere without changing its norm.
"""
@inline mortar_ring_row(block, pii, qii, na3) =
    qii + na3*(pii - 1) + na3^2*(block - 1)

"""
    mortar_setup(op, op_shell, params, Phi, Lambda3, center) -> NamedTuple

Everything the interface needs, built once. Host-only, and deliberately
NOT part of `CPU_allocations`/`GPU_allocations`: `nA` and `nB` are known only
after the cut set is enumerated, which needs a realized level set (filled at
`solve.jl:392`) and shell 3's built Jacobian (filled just below it) -- both
AFTER the allocators run. The result joins the host-only `shells.s3` bundle, so
no kernel signature changes, which is what that bundle was collapsed for.

Buffers: `F` carries the A side (both this side's own boundary values on the
way out and the donor on the way back), `Gs` the shell's own ring values and
`Gd` the donor transferred to it.
"""
function mortar_setup(op, op_shell, params, Φ, Λ3, center,
                     geom=OneSphere(), body::Int=1; L_override::Int=0,
                     theta=:auto, S::Type{<:StateVector}=ScalarState)
    @unpack na3, R3_out = params
    # ONLY THIS BODY'S CROSSINGS. With two spheres the cut list covers both,
    # and a mortar handed the other body's crossings would be asked to
    # represent points nowhere near its own sphere -- seen from the wrong
    # centre they subtend a narrow cone, the degree-`Q` fit on them is wildly
    # ill-conditioned, and the weights come back at +-1e8.
    #
    # ⚠ THE LABELLING CENTRE IS BODY 1'S, ALWAYS, AND IT IS NOT `center`.
    # `_cut_body` calls "body 1" whatever lies nearer the centre it is handed,
    # so handing it body 2's centre INVERTS the labels and the filter then
    # keeps precisely the wrong crossings. Body 2 sits at `-c1` by
    # construction, so body 1's centre is recoverable from either.
    c1   = body == 1 ? center : -center
    cuts = filter(c -> c.body == body, mortar_cut_points(op, params, Φ, c1, geom))
    ring = mortar_ring_points(op_shell, params, Λ3, center)
    # The degree is limited by whichever side has fewer INDEPENDENT samples,
    # with its OWN safety factor -- see MORTAR_SAFETY_A for why one constant
    # does not serve both. Which side binds depends on the configuration: the
    # ring binds at the production collar (386 distinct points at na3=9 against
    # ~2000 crossings), but a shell oversampled relative to the cut surface
    # flips it, and taking the ring's bound alone then picks a degree whose
    # A-side fit returns negative weights (measured at na3=21, R_out/h=10.4).
    # `L_override > 0` bypasses the rule entirely. It exists because the rule
    # is OPERATOR-BLIND: the ring weight is H_p[sid]*H_q[sid]*|X_p x X_q| with
    # `sid = stencil_id(pi, na3, boundary_width(op))`, so a high-`bw` operator's
    # ring is nearly all closure points (at na3=17, DP84 has 16 closure and 1
    # interior against DP52's 8 and 9) and its moment fit goes negative about
    # six degrees sooner than the point count predicts. Measured 2026-09-29;
    # DP84 at this geometry fails at L=13, which is exactly what the rule picks.
    # Until `mortar_degree` counts INTERIOR ring points (na3 - 2*bw) rather than
    # all of them, a probe needs a way to cap the degree by hand.
    L    = L_override > 0 ? L_override :
           min(mortar_degree(mortar_ring_distinct(na3)),
               mortar_degree(length(cuts); safety=MORTAR_SAFETY_A))
    ops  = build_mortar(cuts, ring, center, R3_out, L; theta=theta)
    map  = mortar_index_map(op, params, Φ, cuts, geom, c1, body)

    nA, nB = length(cuts), length(ring)
    @smart_assert nB == 6*na3^2 "ring has $nB nodes, expected $(6*na3^2)"
    @smart_assert all(>(0), ops.wA) && all(>(0), ops.wB) """
        the moment fit returned a non-positive weight (A: $(extrema(ops.wA)), \
        B: $(extrema(ops.wB))) -- H is no longer positive definite. Lower L or \
        raise the resolution; see mortar_degree's docstring."""
    margin = tau_sat(op)*min(minimum(ops.tau_ratio), minimum(ops.tau_ratio_B))
    @smart_assert margin >= MORTAR_TAU_FLOOR """
        the moment fit leaves a per-node penalty of $margin, under the
        $MORTAR_TAU_FLOOR floor (tauA $(extrema(ops.tau_ratio)), tauB \
        $(extrema(ops.tau_ratio_B)), theta $(ops.moment_theta)). POSITIVITY
        PASSED -- this is the separate under-penalization failure; see
        MORTAR_TAU_FLOOR. Lower L, or let `theta` re-allocate between the two
        sides if the RING is the binding one."""

    # Same shape, moved to the backend field by field.
    gather = Base.map(f -> ntuple(a -> to_device(f[a]), 3), mortar_gather_arrays(map))
    return (map=map, ops=ops, L=L, nA=nA, nB=nB,
            gather=gather, T=MortarTransfer(ops, S),
            # Linear donor-array indices, for the reverse scatter. The gather
            # goes through anchors (a grid point and a closure row); the
            # scatter is a plain permutation, so it needs only these.
            lin = ntuple(a -> to_device(map.lin[a]), 3),
            F  = _mortar_buffer(nA, S),
            Gs = _mortar_buffer(nB, S),
            Gd = _mortar_buffer(nB, S),
            # Host scratch for the moment fit's basis matrix, sized with
            # headroom so the drifting cut count does not force a realloc.
            fitbuf = Array{Float64}(undef, ceil(Int, 1.2*nA), (2L+1)^2),
            tau_B = to_device(collect(ops.tau_ratio_B)))
end

_mortar_buffer(m, S=ScalarState) = (B = (USE_GPU ? CuCellArray : CPUCellArray){S}(undef, m);
                                     fill!(B.data, zero(eltype(B.data))); B)

"""
    mortar_rebuild(prev, op, params, Φ, center) -> NamedTuple

The mortar at a NEW body position, reusing everything the motion leaves
invariant. Same shape as `mortar_setup`'s return, so the caller swaps one
bundle for another and nothing downstream changes.

**Only the A side moves, and that is a statement about the geometry rather than
an optimisation.** The shell is rigidly attached to the body, so under the
translation `c(0) -> c(t)` every ring node moves by exactly `c(t) - c(0)` and

    p_ring(t) - c(t)  ==  p_ring(0) - c(0)

identically. The ring's harmonics `Bm`, its surface weights (built from
Jacobian COLUMNS, which translation does not touch), their moment fit, the
shared Gram `Mn`, `CB` and `tau_ratio_B` are therefore all the setup values,
not approximations to them. `test_mortar.jl`'s "rebuilding at the setup
position is the setup mortar" asserts that equality rather than trusting this
paragraph. It is also why the ring's stored positions
need no offset here: offsetting them and re-centring on `c(t)` would reproduce
the setup numbers exactly.

The CUT set is what genuinely changes -- the level set has moved, so the grid
lines meet the surface somewhere else, in different numbers.

`L` is taken from `prev`, never re-derived. `mortar_degree` reads the cut
count, which drifts by a few percent as the surface moves across the grid, so
re-deriving it would occasionally step the glue space's RANK mid-run -- a
discontinuous change in what the transfer can represent, i.e. a jump in the
solution, from a rule that was only ever meant to size the space once.
"""
function mortar_rebuild(prev, op, params, Φ, center, geom=OneSphere(), body::Int=1;
                        band=nothing, fbcache=nothing)

    @unpack na3, R3_out = params

    L    = prev.L
    o    = prev.ops
    # Body 1's centre labels; see mortar_setup for why it is not `center`.
    c1   = body == 1 ? center : -center
    # ONE band list for both sweeps. Built here rather than inside each so the
    # `n^3` membership scan happens once per rebuild instead of twice; the
    # caller may pass it in to share it across the two BODIES as well, which
    # takes it to once per stage.
    bnd  = band === nothing ?
           mortar_band(params, Φ, max_boundary_width(op)) : band
    # One crossing search for this stage, reused by both sweeps and (via the
    # caller passing it in) by both bodies.
    fbc  = fbcache === nothing ?
           mortar_find_boundary_cache(op, params, Φ, bnd) : fbcache
    cuts = filter(c -> c.body == body,
                  mortar_cut_points(op, params, Φ, c1, geom; band=bnd, fbcache=fbc))

    Am  = mortar_ylm(cuts, L, center)
    wA0 = mortar_pooled_weights(cuts, center)
    # The SAME target the setup mortar used. It is a ring quantity and the
    # ring is rigid under the motion, so it is a constant, not a re-derivation
    # -- re-choosing theta per stage would step the penalty weights mid-run.
    # ⚠ The scratch is SHARED and is overwritten on every rebuild, so the
    # `MomentFitPrep` it backs is valid only inside this call. Nothing escapes
    # it -- `wA` is a fresh vector -- but do not stash the prep.
    fitbuf = (prev.fitbuf !== nothing && size(prev.fitbuf,1) >= length(cuts)) ?
             prev.fitbuf :
             Array{Float64}(undef, ceil(Int, 1.2*length(cuts)), (2L+1)^2)
    wA, resid, wext = mortar_moment_fit(cuts, center, wA0, o.moment_target, 2L;
                                        buf=fitbuf)

    # Rebuilt rather than cached: it is a `d x d` Cholesky with `d = (L+1)^2`
    # (81 at the production collar), microseconds against the cut sweep, and
    # carrying a factorization object through the bundle would buy nothing.
    Mn = Symmetric(o.Bm' * (o.wB .* o.Bm))
    F  = cholesky(Mn)
    CA = F \ (Am' * Diagonal(wA))

    ops = MortarOperators(Am, o.Bm, CA, o.CB, wA, o.wB,
                          wA ./ wA0, o.tau_ratio_B,
                          resid, wext, o.gram_deviation,
                          o.accuracy_residual, o.moment_target, o.moment_theta)
    map = mortar_index_map(op, params, Φ, cuts, geom, c1, body; band=bnd, fbcache=fbc)

    nA, nB = length(cuts), length(o.wB)
    @smart_assert all(>(0), ops.wA) """
        the moment fit returned a non-positive weight (A: $(extrema(ops.wA))) at
        body centre $(Tuple(center)) -- H is no longer positive definite. The
        setup geometry passed, so this is the SURFACE HAVING MOVED into a worse
        cut configuration, not a sizing error: lower L or refine."""
    # Only the A side is refitted here, so it is the only one that can have
    # drifted -- and it DOES drift with orbital phase: measured 0.669 -> 0.403
    # between two phases of the same rung, which is why this is checked every
    # rebuild and not only at setup.
    tau_now = tau_sat(op)*minimum(ops.tau_ratio)
    @smart_assert tau_now >= MORTAR_TAU_FLOOR """
        the A-side penalty fell to $tau_now at body centre $(Tuple(center)),
        under the $MORTAR_TAU_FLOOR floor, while the weights stayed positive.
        The surface has moved into a cut configuration the setup geometry did
        not sample; see MORTAR_TAU_FLOOR."""
    # `maxlog` because this fires from the per-stage rebuild: the point is a
    # flag that the run entered the degraded band, not a log of every stage.
    tau_now < MORTAR_TAU_WARN && @warn(
        "mortar A-side penalty is thin: $tau_now < $MORTAR_TAU_WARN (hard floor "*
        "$MORTAR_TAU_FLOOR). Valid but losing accuracy at those crossings; the "*
        "binary ladder does this on ~4% of the orbit at n=101.", maxlog=1)

    gather = Base.map(f -> ntuple(a -> to_device(f[a]), 3), mortar_gather_arrays(map))

    # Bm/CB are re-used on the device; only the A-side operands are re-uploaded.
    T = MortarTransfer(to_device(ops.Am), prev.T.Bm,
                       to_device(ops.CA), prev.T.CB, prev.T.tmp)

    return (map=map, ops=ops, L=L, nA=nA, nB=nB,
            gather=gather, T=T,
            lin = ntuple(a -> to_device(map.lin[a]), 3),
            # nA changes with the cut set, so the A-side buffer is re-made;
            # the ring-sized pair is fixed and is carried over.
            F  = _mortar_buffer(nA, eltype(prev.F)),
            Gs = prev.Gs,
            Gd = prev.Gd,
            # Carried forward so the fit's 45.8 MB basis matrix is allocated
            # once per RUN rather than once per stage.
            fitbuf = fitbuf,
            tau_B = prev.tau_B)
end

"""
    upload_mortar_tau!(mortars, Ubar, Ubar_CPU)

Copy the A-side per-crossing penalty rescalings of ALL the mortars into the
donor arrays' `tau` field, staging through the host on GPU. `Ubar_CPU` is
ignored on CPU and may be `nothing` there.

**Takes every mortar at once, and that is not a convenience.** The table is 1
wherever there is no crossing, so it has to be reset before any mortar writes
to it -- otherwise a rebuild leaves the PREVIOUS step's ratios standing where
the surface has moved away, a stale penalty strength at points the scheme still
reads with nothing out of range to notice. But resetting per mortar would then
clobber the other body's slots, which share these arrays. Reset once, write
each mortar's own slots, upload once.

Writes through `map.lin`/`map.rows` rather than a precomputed full-size table,
so the two bodies' writes are provably disjoint: `mortar_donor_slot` gives body
1 slots 1:2 and body 2 slots 3:4.
"""
function upload_mortar_tau!(mortars::Tuple, Ubar, Ubar_CPU)
    for a in 1:3
        tgt = USE_GPU ? Ubar_CPU.tau[a] : Ubar.tau[a]
        for i in eachindex(tgt); tgt[i] = one(Data.Number); end
        for m in mortars
            m === nothing && continue
            lin, rows, ratio = m.map.lin[a], m.map.rows[a], m.ops.tau_ratio
            for k in eachindex(lin); tgt[lin[k]] = ratio[rows[k]]; end
        end
        USE_GPU && copy!(Ubar.tau[a].data, Ubar_CPU.tau[a].data)
    end
    return nothing
end

upload_mortar_tau!(m, Ubar, Ubar_CPU) = upload_mortar_tau!((m,), Ubar, Ubar_CPU)

