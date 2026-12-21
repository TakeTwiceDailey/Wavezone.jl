# The non-conforming surface transfer (src/domain/mortar.jl):
# setup-time algebra. Host-only; nothing here is wired into the RHS yet.
#
# These reproduce, inside the package, what the original prototype
# measured. The point is not that the numbers are small but
# that each one CAN come out wrong: every check below has either a control that
# fails, or a measured alternative that fails.

using Test, Wavezone, Random

const W = Wavezone

const SVector = W.StaticArrays.SVector
const norm    = W.LinearAlgebra.norm
const opnorm  = W.LinearAlgebra.opnorm
const Diagonal = W.LinearAlgebra.Diagonal
const Symmetric = W.LinearAlgebra.Symmetric
const cholesky  = W.LinearAlgebra.cholesky

"""Cut points and shell ring for a sphere of radius R resolved at R/h = roh."""
function mortar_fixture(roh; L=8, ctr=(0.0,0.0,0.0), na3=9, opn=W.DP52())
    op = W.Asymmetric(opn)
    R  = 1.0
    h  = R/roh
    # Box sized from the same clearance production asserts, else
    # ray_intersection walks off the array.
    clearance = (2*W.max_boundary_width(op) + 4)*h + maximum(abs, ctr)
    n = round(Int, (2R + 2*clearance)/h) + 1
    l = h*(n-1)
    nr3 = 2*W.max_boundary_width(op)+1
    params = W.Params(n=n, l=l, tmax=1.0, excise=true, r_exc=R, R_orbit=0.0,
                      CFL=0.3, inner_shell=true,
                      R3_in=0.474*R, R3_out=R, nr3=nr3, na3=na3)
    Φ = Array{Float64}(undef,n,n,n)
    for zi in 1:n, yi in 1:n, xi in 1:n
        x,y,z = W.coord((xi,yi,zi), h, l)
        Φ[xi,yi,zi] = (sqrt((x-ctr[1])^2+(y-ctr[2])^2+(z-ctr[3])^2) - R)/h
    end
    center = ctr
    cuts = W.mortar_cut_points(op, params, Φ, center)

    # Ring from the AD Jacobian, exactly as solve() builds it.
    Λ3 = Array{W.BoundaryPoint}(undef, 6, nr3, na3, na3)
    for b in 1:6, ri in 1:nr3, i in 1:na3, j in 1:na3
        inds=(b,ri,i,j)
        x,y,z = W.inner_shell_face_point(params,inds,center)
        Λ3[b,ri,i,j] = W.outer_Jacobian3(params, W.Tensorial.Vec(0.0,x,y,z), inds, center)
    end
    ring = W.mortar_ring_points(op, params, Λ3, center)
    return (op=op, params=params, Φ=Φ, cuts=cuts, ring=ring, Λ3=Λ3,
            center=center, R=R, L=L)
end

@testset "non-conforming mortar" begin

    @testset "cut dedup survives an ulp straddling a rounding tie" begin
        # The old key was `round(coord/h, digits=6)` compared as a Float64.
        # Values sitting on a 6-digit tie round to DIFFERENT buckets under a
        # change of a couple of ulps, so two reconstructions of ONE crossing
        # both survived the dedup and the line reported four crossings of a
        # convex sphere -- which broke the donor slot map two hours into an
        # n=126 evolution (observed at body 1, z-line (58,84), two pairs
        # 4.4e-15 apart).
        #
        # A concrete pair exhibiting the split, found by search rather than
        # assumed: the measured pair happens to round the same way in Julia,
        # and a test built on it would have passed while demonstrating nothing.
        y  = 16.0000015
        y2 = prevfloat(y, 2)
        @test round(y, digits=6) != round(y2, digits=6)        # old key SPLITS
        b, b2 = round(Int, y*1_000_000), round(Int, y2*1_000_000)
        @test abs(b - b2) <= 1                                  # new key does not
        # ... and one bucket of slack cannot merge two GENUINE crossings, which
        # on a line through a convex body are O(2R/h) apart.
        @test round(Int, (y + 2*14.0/(100.0/125))*1_000_000) - b > 1_000_000
    end

    @testset "a line still yields at most two crossings per convex body" begin
        for roh in (8.0, 13.0, 19.0), ctr in ((0.0,0.0,0.0), (0.21,-0.13,0.07))
            f = mortar_fixture(roh; ctr=ctr)
            counts = Dict{NTuple{4,Int},Int}()
            for c in f.cuts
                ti = c.axis == 1 ? c.yi : c.xi
                tj = c.axis == 3 ? c.yi : c.zi
                k  = (c.axis, c.body, ti, tj)
                counts[k] = get(counts, k, 0) + 1
            end
            @test maximum(values(counts)) <= 2
        end
    end

    @testset "donor slots: ordinal labelling agrees with sgn where sgn is valid" begin
        # `mortar_donor_slots` replaced the `sgn`-derived slot index with the
        # crossing's ordinal along its line, because `sgn` is the band point's
        # find_boundary BRANCH and not a property of the crossing. The claim
        # that makes the change safe is that the two agree wherever the old
        # rule was injective -- `sgn = +1` is the `aR` branch, reached from
        # below, so it finds the body's LOWER crossing, which is ordinal 1.
        # Pin that rather than assert it in the code.
        for roh in (8.0, 13.0, 19.0), ctr in ((0.0,0.0,0.0), (0.21,-0.13,0.07))
            f = mortar_fixture(roh; ctr=ctr)
            slots = W.mortar_donor_slots(f.cuts, f.params)
            @test length(slots) == length(f.cuts)
            agree = 0
            for (row, c) in enumerate(f.cuts)
                @test slots[row][2] == W.mortar_donor_slot(c)[2]   # ti
                @test slots[row][3] == W.mortar_donor_slot(c)[3]   # tj
                slots[row][1] == W.mortar_donor_slot(c)[1] && (agree += 1)
            end
            # Non-degenerate fixture: they must agree on EVERY crossing.
            @test agree == length(f.cuts)
        end
    end

    @testset "donor slots stay injective, and CAN detect a non-injective input" begin
        f = mortar_fixture(13.0; ctr=(0.17,0.09,-0.11))
        slots = W.mortar_donor_slots(f.cuts, f.params)
        n = f.params.n; ncr = f.params.n_crossings
        key(row, c) = (c.axis, slots[row][1], slots[row][2], slots[row][3])
        ks = Set(key(r, c) for (r, c) in enumerate(f.cuts))
        @test length(ks) == length(f.cuts)          # a bijection onto slots
        @test all(1 <= s[1] <= ncr for s in slots)

        # The control: feed it a cut list that IS degenerate -- the same body,
        # line and coordinate twice -- and require it to refuse. Without this
        # the injectivity check above could pass on an input that cannot fail.
        bad = [f.cuts[1], f.cuts[1], f.cuts[1]]
        @test_throws Exception W.mortar_donor_slots(bad, f.params)
    end

    @testset "the sgn rule is the one that fails on a same-branch pair" begin
        # Construct the degeneracy directly: two crossings of one body on one
        # line, reported from the SAME branch (equal `sgn`) at different
        # coordinates. This is what killed the n=126 run.
        f = mortar_fixture(13.0)
        c = f.cuts[findfirst(c -> c.axis == 1, f.cuts)]
        lo = merge(c, (sgn =  1, x = c.x - 0.3))
        hi = merge(c, (sgn =  1, x = c.x + 0.3))
        # Old rule: both get ci = 1 -- a collision.
        @test W.mortar_donor_slot(lo)[1] == W.mortar_donor_slot(hi)[1]
        # Ordinal rule: distinct, and ordered by position.
        s2 = W.mortar_donor_slots([lo, hi], f.params)
        @test s2[1][1] != s2[2][1]
        @test s2[1][1] < s2[2][1]        # lower coordinate -> lower slot
        # ... and the order of presentation does not matter.
        s3 = W.mortar_donor_slots([hi, lo], f.params)
        @test s3[1][1] == s2[2][1] && s3[2][1] == s2[1][1]
    end

    f = mortar_fixture(8.0)

    @testset "both quadratures integrate the sphere" begin
        wA = W.mortar_pooled_weights(f.cuts, f.center)
        @test length(f.cuts) > 1000
        @test length(f.ring) == 6*f.params.na3^2
        # The pooled A rule and the shell's own rule must agree on the area --
        # this is what the |n_a| factor exists to achieve (6piR^2 -> 4piR^2).
        @test abs(sum(wA)/(4pi*f.R^2) - 1) < 0.02
        @test abs(sum(p.w for p in f.ring)/(4pi*f.R^2) - 1) < 0.01
    end

    @testset "adjointness is exact -- with a control that fails" begin
        M = W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L; moment_fit=true)
        @test W.mortar_adjoint_defect(M) < 1e-12

        # CONTROL. The identity holds because BOTH directions use the SAME
        # Gram matrix. Projecting the reverse direction in A's own Gram is the
        # more symmetric-looking choice and destroys it. Without this, a
        # near-zero defect above could just mean the measurement cannot fail.
        #
        # ⚠ The control must be built on an UNFITTED mortar. Once both sides
        # are moment-fitted, `MA` and `Mn` BOTH converge to `R^2 I`, so "use A's
        # own Gram" stops being a different operator and the control stops
        # failing. That is not a weakness of the fit -- it is precisely K&W's
        # accuracy condition (2.5) `MA = Mn` being satisfied, which is WHY the
        # both-sided fit makes each direction exact. But it does mean this
        # particular control only has teeth before the fit.
        Mc = W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L;
                            moment_fit=false, ring_moment_fit=false)
        @test W.mortar_adjoint_defect(Mc) < 1e-12     # still adjoint, unfitted
        M = Mc
        Am, Bm = M.Am, M.Bm
        MA = Symmetric(Am' * (M.wA .* Am))
        CB_split = cholesky(MA) \ (Bm' * Diagonal(M.wB))
        PBA = Am * CB_split
        PAB = Bm * M.CA
        D = Diagonal(M.wA)*PBA - (Diagonal(M.wB)*PAB)'
        split_defect = opnorm(Diagonal(1 ./ sqrt.(M.wA)) * D *
                              Diagonal(1 ./ sqrt.(M.wB)))
        @test split_defect > 1e-6
    end

    @testset "adjointness does not depend on the A weights" begin
        # K&W: any diagonal W_A works so long as the SAME one appears both
        # ways. This is what makes moment-fitting W_A free of stability cost,
        # so it is worth asserting rather than trusting.
        Mf = W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L; moment_fit=true)
        Mu = W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L; moment_fit=false)
        @test W.mortar_adjoint_defect(Mf) < 1e-12
        @test W.mortar_adjoint_defect(Mu) < 1e-12
        @test Mf.wA != Mu.wA        # the weights really did change
    end

    @testset "moment fit: exact moments, positive weights" begin
        M = W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L; moment_fit=true)
        @test M.moment_residual < 1e-12
        @test M.weight_extrema[1] > 0        # POSITIVITY GATE -- negative
        @test M.weight_extrema[2] > 0        # weights break H's definiteness
        # A gentle correction, not a violent one; also the per-crossing tau
        # rescaling factor, which must stay well above tau_min ~ 0.4.
        lo, hi = extrema(M.tau_ratio)
        @test 0.5 < lo && hi < 2.0
        # ...and unfitted really is inexact, so the above is not vacuous.
        Mu = W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L; moment_fit=false)
        @test all(≈(1.0), Mu.tau_ratio)
    end

    @testset "the alpha-weight branch is measurably worse" begin
        # Guards a refuted-but-plausible alternative: the harness's own
        # docstring argues for alpha-dependent transverse norms. Measured, that
        # branch carries a ~5% mass error that does not converge, because
        # |n_a| already supplies the silhouette taper and the two double-count.
        cA = W.mortar_cut_points(f.op, f.params, f.Φ, f.center; alpha_weights=false)
        cB = W.mortar_cut_points(f.op, f.params, f.Φ, f.center; alpha_weights=true)
        @test length(cA) == length(cB)        # same points, different weights
        eA = abs(sum(W.mortar_pooled_weights(cA,f.center))/(4pi*f.R^2) - 1)
        eB = abs(sum(W.mortar_pooled_weights(cB,f.center))/(4pi*f.R^2) - 1)
        @test eA < eB/3
    end

    @testset "both-sided moment fit makes BOTH directions exact" begin
        # ⚠ THE TWO DIRECTIONS ARE NOT SYMMETRIC, and which one is exact is a
        # CHOICE. K&W require only that both sides share one symmetric M; that
        # freedom decides where the error lands. With M = B' W_B B (the shell's
        # own discrete Gram, what build_mortar uses):
        #
        #   B->A is EXACT -- B' W_B (B e) = M e identically, so the fit
        #        recovers `e` and A e is the exact field at the crossings.
        #   A->B is NOT  -- it needs K&W's accuracy condition MA = Mn, and Mn
        #        carries the ring rule's quadrature error on degree-2L products.
        #
        # (M = R^2 I instead makes A->B exact and B->A carry it.)
        M = W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L; moment_fit=true)
        dirA = [c.z/sqrt(c.x^2+c.y^2+c.z^2) for c in f.cuts]
        dirB = [p.z/sqrt(p.x^2+p.y^2+p.z^2) for p in f.ring]

        # One-sided fit (ring NOT corrected): B->A exact, A->B is not.
        M1 = W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L;
                            moment_fit=true, ring_moment_fit=false)
        @test norm(vec(W.mortar_to_cuts(M1, reshape(dirB,:,1))) - dirA)/norm(dirA) < 1e-10
        ab1 = norm(vec(W.mortar_to_shell(M1, reshape(dirA,:,1))) - dirB)/norm(dirB)
        @test ab1 > 1e-6                     # genuinely inexact
        @test M1.gram_deviation > 1e-3       # ...because Mn is not R^2 I

        # BOTH-SIDED fit: both directions exact. This is the fix, not a
        # refinement -- the one-sided floor sits ABOVE the scheme's own target
        # error, so relocating it via M = R^2 I would not have sufficed.
        #
        # ⚠ THE GATE IS `accuracy_residual`, NOT `gram_deviation`, and the
        # difference is not cosmetic. What makes both directions exact is
        # K&W (2.5), `MA == Mn` -- NOT `Mn == R^2 I`. Those coincide only when
        # the shared moment target is the analytic sphere's, which is one point
        # on a free one-parameter family (see `mortar_best_theta`). Under the
        # `:auto` target `Mn` is deliberately NOT `R^2 I` and the transfer is
        # exact anyway, so gating on `gram_deviation` would reject a correct
        # mortar -- and it is sphere-only besides.
        @test M.accuracy_residual < 1e-10
        @test norm(vec(W.mortar_to_cuts(M, reshape(dirB,:,1))) - dirA)/norm(dirA) < 1e-10
        @test norm(vec(W.mortar_to_shell(M, reshape(dirA,:,1))) - dirB)/norm(dirB) < 1e-10

        # The shell weights stay positive -- they are the shell's surface
        # quadrature, so a sign change there is as fatal as on the A side.
        @test all(>(0), M.wB)
        @test all(>(0), M.tau_ratio_B)
    end

    @testset "the moment target is free, and :auto spends it on the tau margin" begin
        # K&W (2.5) asks only that BOTH rules be fitted to ONE target. Which
        # target is unconstrained, so it buys nothing in accuracy and
        # everything in the penalty rescaling -- both halves asserted here.
        Ms = [W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L; theta=t)
              for t in (0.0, 0.5, 1.0)]

        # (a) ACCURACY IS FLAT along the family. If this ever fails, the
        #     "target is free" claim is wrong and :auto must be reverted.
        for M in Ms
            @test M.accuracy_residual < 1e-10
            @test M.moment_residual   < 1e-10
            @test W.mortar_adjoint_defect(M) < 1e-12
        end

        # (b) ...while the ALLOCATION moves monotonically from one side to the
        #     other, which is what makes theta worth having at all.
        @test minimum(Ms[1].tau_ratio) > minimum(Ms[3].tau_ratio)    # A degrades
        @test minimum(Ms[1].tau_ratio_B) < minimum(Ms[3].tau_ratio_B)  # B improves
        # At theta=1 the target is the ring's own moments in every component
        # BUT `l=0`, which is pinned to the analytic area. So the ring keeps
        # its SBP norm up to exactly one correction: the area. Asserted against
        # the ring's OWN area error rather than a tolerance, so it fails if the
        # pin ever starts blending more than that one component.
        area_err = abs(sum(p.w for p in f.ring)/(4pi*f.R^2) - 1)
        @test area_err > 1e-9                       # not vacuous
        @test maximum(abs.(Ms[3].tau_ratio_B .- 1)) < 10*area_err
        @test maximum(abs.(Ms[3].tau_ratio_B .- 1)) < 1e-3

        # (c) theta=0 reproduces the hardwired analytic target, so the
        #     configuration the v1 ladder was validated at stays available.
        #
        # ⚠ WAS `.===` (bit for bit) AND HAD TO BE RELAXED, which is worth
        # recording rather than quietly editing. `mortar_fit_prep` now folds
        # sqrt(w) into the basis and forms the Gram with `syrk` instead of
        # `Pq' * (w .* Pq)` -- mathematically identical, a different floating
        # point computation, measured agreement 1.9e-16 on the weights and
        # 1.7e-16 on the Gram.
        #
        # A bit-identity assertion pins the IMPLEMENTATION, not the property.
        # The property here is "theta=0 targets the analytic moments", and 1e-13
        # still has teeth for it: a genuine change of target moves the weights
        # by O(1e-2) (theta=1 moves tau by tens of percent), so this cannot pass
        # on a wrong target.
        Aq = W.mortar_ylm(f.cuts, 2*f.L, f.center)
        m0 = zeros(size(Aq,2)); m0[1] = sqrt(4pi)*f.R^2
        w0 = W.mortar_pooled_weights(f.cuts, f.center)
        G  = Symmetric(Aq' * (w0 .* Aq))
        wref = w0 .+ w0 .* (Aq * (G \ (m0 .- Aq'*w0)))
        @test maximum(abs.(Ms[1].wA .- wref) ./ abs.(wref)) < 1e-13
        # ...and the check is not vacuous: a different target fails it loudly.
        @test maximum(abs.(Ms[3].wA .- wref) ./ abs.(wref)) > 1e-3

        # (d) :auto beats the endpoint it defaults away from. Without this the
        #     change is motion without improvement.
        Ma = W.build_mortar(f.cuts, f.ring, f.center, f.R, f.L)
        margin(M) = min(minimum(M.tau_ratio), minimum(M.tau_ratio_B))
        @test margin(Ma) > margin(Ms[1]) * 1.05
        @test 0 < Ma.moment_theta < 1
        @test margin(Ma) > 0.4                 # tau_min is 0.3-0.4
    end

    @testset "DP84 is blocked by the TARGET, not by the operator" begin
        # The DP84/DP94 failure was long-standing: at na3=17 the ring is
        # almost entirely closure points (bw=8 leaves ONE interior point per
        # direction), so correcting it onto the analytic moments drives a
        # weight negative and the mortar cannot be built. A blended target
        # asks less of the ring and it builds.
        g = mortar_fixture(10.3; L=13, ctr=(0.137,-0.21,0.0523),
                           na3=17, opn=W.DP84())

        # The CONTROL: the old target still fails, so the test below is not
        # passing for some unrelated reason.
        M0 = W.build_mortar(g.cuts, g.ring, g.center, g.R, g.L; theta=0.0)
        @test minimum(M0.tau_ratio_B) < 0            # negative: unbuildable

        Ma = W.build_mortar(g.cuts, g.ring, g.center, g.R, g.L)
        @test all(>(0), Ma.wA)
        @test all(>(0), Ma.wB)
        @test min(minimum(Ma.tau_ratio), minimum(Ma.tau_ratio_B)) > 0.4
        @test Ma.accuracy_residual < 1e-10
        @test W.mortar_adjoint_defect(Ma) < 1e-12
    end

end

@testset "glue degree follows the ring resolution" begin
    # L must track na3: content above L is deleted, and within the fit's
    # feasible range larger L is free (cond(Mn)=1 exactly, transfer ~1e-15).
    # The ceiling is the FIT's feasibility, ~(sqrt(nB)-1)/2 ~ 1.22*na3, which
    # is HALF the naive sampling limit because the fit constrains degree-2L
    # products. Measured cliff: na3=9 breaks between L=10 and 12; na3=17
    # between L=20 and 24.
    # These two are the MEASURED-CLEAN degrees, not conveniences: na3=9 is
    # clean to L=8 and degrades at 10; na3=17 is clean to 16 and degrades at
    # 20. The safety factor is calibrated so the formula reproduces them, and
    # changing either the ceiling or the factor alone breaks it -- doing
    # exactly that once cost 35x on the donor error (see MORTAR_SAFETY).
    @test W.mortar_degree_for(9)  == 8
    @test W.mortar_degree_for(17) == 16
    @test W.mortar_degree_for(11) == 10

    # ⚠ The degree is set by the DISTINCT ring positions, not the node count.
    # Cubed-sphere patches share edges, so 486 nodes are only 386 points at
    # na3=9 -- duplicate rows of `B` add no information to the fit. Verified
    # against the built geometry at na3 = 9, 11, 13, 17, 21.
    @test W.mortar_ring_distinct(9)  == 386
    @test W.mortar_ring_distinct(17) == 1538
    @test all(na3 -> W.mortar_ring_distinct(na3) < 6*na3^2, 9:2:25)
    # And the corrected ceiling calls the MEASURED cliff correctly where the
    # node count does not: na3=9 degrades at L=10 (distinct says L_max=9.3,
    # nodes said 10.5) and na3=17 at L=20 (19.1 against 20.3).
    @test (sqrt(W.mortar_ring_distinct(9))  - 1)/2 < 10
    @test (sqrt(W.mortar_ring_distinct(17)) - 1)/2 < 20
    @test (sqrt(6*9^2)  - 1)/2 > 10          # the old formula got both wrong
    @test (sqrt(6*17^2) - 1)/2 > 20

    # Monotone in na3, and always strictly under the measured cliff.
    prev = 0
    for na3 in 9:2:25
        L = W.mortar_degree_for(na3)
        @test L >= prev
        @test (2L+1)^2 < W.mortar_ring_distinct(na3)   # the fit stays feasible
        prev = L
    end

    # The safety factor does what it says, and stays under the ceiling.
    @test W.mortar_degree_for(9; safety=1.0) > W.mortar_degree_for(9; safety=0.8)
    @test all(na3 -> W.mortar_degree_for(na3) <
                     (sqrt(W.mortar_ring_distinct(na3)) - 1)/2, 9:2:25)

    # And the chosen degree really is clean at the resolution it is chosen for.
    # Gated on K&W (2.5), not on `Mn == R^2 I`: the latter holds only at the
    # analytic target, which is one point of a free family. See the exactness
    # testset above.
    g = mortar_fixture(13.0)
    M = W.build_mortar(g.cuts, g.ring, g.center, g.R,
                       W.mortar_degree_for(g.params.na3))
    @test M.accuracy_residual < 1e-10
    @test all(>(0), M.wA)
    @test all(>(0), M.wB)
end

# ---------------------------------------------------------------------------
# The pack/unpack index map
# ---------------------------------------------------------------------------
#
# ⚠ THE SPHERE MUST BE OFF-CENTRE HERE, and this is not a stylistic choice.
# On a centred sphere the configuration is symmetric under x<->y, so
# transposing the z family's transverse index pair maps the slot set onto
# ITSELF: the coverage check below passes, the positions agree to 9e-16, and
# the control does not fail. Measured, at R/h=8 centred:
#
#     correct map              MISSING = 0     max |dpos|/h = 8.9e-16
#     CONTROL, z transposed    MISSING = 0     max |dpos|/h = 8.9e-16   (!)
#
# With the centre offset by a non-grid-aligned amount the same control misses
# 1002 of 9565 slots and misplaces the rest by ~9.6h. This is the same artifact
# that made a prototype `|n_a|` measurement return machine precision for
# every field until its centre was offset -- a symmetric fixture cannot see an
# error that the symmetry undoes.

"""Decode the map back into `(axis, crossing, i, j)` slots, so the test
exercises the linear ENCODING and not only `mortar_donor_slot`."""
function decoded_slots(m)
    d = Dict{NTuple{4,Int},Int}()
    for a in 1:3, k in eachindex(m.rows[a])
        q = Int(m.lin[a][k]) - 1
        ci = q % m.ncr + 1; q ÷= m.ncr
        ti = q % m.n + 1;   tj = q ÷ m.n + 1
        d[(a,ci,ti,tj)] = Int(m.rows[a][k])
    end
    return d
end

"""Every crossing `SAT_line` will actually penalize, reconstructed FROM THE
BAND POINT rather than from `mortar_cut_points`.

This is the coverage direction, and it is the only one that matters: a slot
the scheme reads but the map never writes gets a zero donor, which is a
perfectly well-behaved wrong answer -- bounded, stable, and silent."""
function active_crossings(op, params, Φ)
    n, h, l = params.n, params.h, params.l
    opx = W.axis_op(op, Val(:x)); opy = W.axis_op(op, Val(:y)); opz = W.axis_op(op, Val(:z))
    mbw = W.max_boundary_width(op)
    out = Tuple{Int,Int,Int,Int,Float64}[]
    for zi in 1:n, yi in 1:n, xi in 1:n
        φ = Φ[xi,yi,zi]
        (φ > 0 && φ <= mbw + 1) || continue
        inds = (xi,yi,zi)
        (arx,nrx),(ary,nry),(arz,nrz),(alz,nlz),(aly,nly),(alx,nlx) =
            W.find_boundary(op,Φ,φ,inds,params)
        # SAT_in's own sid calls -- the 4-argument form, which must agree with
        # mortar_cut_points' 6-argument one.
        sidx = W.stencil_id(xi, nlx, nrx, W.boundary_width(opx))
        sidy = W.stencil_id(yi, nly, nry, W.boundary_width(opy))
        sidz = W.stencil_id(zi, nlz, nrz, W.boundary_width(opz))
        x,y,z = W.coord(inds,h,l)
        for (axis,al,ar,sid,opa,base,ti,tj) in
                ((1,alx,arx,sidx,opx,x,yi,zi),
                 (2,aly,ary,sidy,opy,y,xi,zi),
                 (3,alz,arz,sidz,opz,z,xi,yi))
            bwa = W.boundary_width(opa)
            sid in W.sat_zero_range_l(opa) ||
                push!(out, (axis, 2, ti, tj, base - (al + sid - 1)*h))
            sid in W.sat_zero_range_r(opa) ||
                push!(out, (axis, 1, ti, tj, base + (ar + 2*bwa + 1 - sid)*h))
        end
    end
    return out
end

@testset "donor index map" begin

    f = mortar_fixture(13.0; ctr=(0.1372,-0.2113,0.0831))
    m = W.mortar_index_map(f.op, f.params, f.Φ, f.cuts)
    d = decoded_slots(m)

    @testset "the map is a bijection onto the cut list" begin
        @test sum(length, m.rows) == length(f.cuts)
        @test length(d) == length(f.cuts)              # no two cuts share a slot
        @test sort(vcat(collect.(m.rows)...)) == 1:length(f.cuts)
        # The offset really did break the symmetry -- otherwise the controls
        # below are vacuous.
        @test length(unique(length.(m.rows))) == 3
    end

    @testset "every penalized crossing is covered, at the right position" begin
        act = active_crossings(f.op, f.params, f.Φ)
        @test length(act) > 5000
        nmiss = 0; dpos = 0.0; nchk = 0
        for (axis,ci,ti,tj,c) in act
            abs(c) <= f.params.l/2 || continue
            r = get(d, (axis,ci,ti,tj), 0)
            r == 0 && (nmiss += 1; continue)
            dpos = max(dpos, abs((f.cuts[r].x, f.cuts[r].y, f.cuts[r].z)[axis] - c))
            nchk += 1
        end
        @test nmiss == 0
        @test nchk > 5000
        # Bit-identical, not merely close: both sides evaluate the same
        # reconstruction, so anything above roundoff means they disagree about
        # WHICH crossing this is.
        @test dpos < 1e-13*f.params.h

        # CONTROL 1 -- transpose the z family's transverse pair. `SAT_in` reads
        # `Dz[.., xi, yi]`, in that order.
        dT = Dict{NTuple{4,Int},Int}()
        for ((a,ci,ti,tj),r) in d; dT[a==3 ? (a,ci,tj,ti) : (a,ci,ti,tj)] = r; end
        missT = count(t -> abs(t[5]) <= f.params.l/2 &&
                           get(dT,(t[1],t[2],t[3],t[4]),0) == 0, act)
        @test missT > 500

        # CONTROL 2 -- swap the crossing index. This one does NOT lose slots
        # (the surface is convex, so both exist); it silently hands each side
        # the crossing on the far side of the body, ~2R away.
        dS = Dict((a,3-ci,ti,tj) => r for ((a,ci,ti,tj),r) in d)
        worst = 0.0
        for (axis,ci,ti,tj,c) in act
            abs(c) <= f.params.l/2 || continue
            r = get(dS,(axis,ci,ti,tj),0); r == 0 && continue
            worst = max(worst, abs((f.cuts[r].x,f.cuts[r].y,f.cuts[r].z)[axis] - c))
        end
        @test worst > f.R                      # ~2R in practice
    end

    @testset "pack and unpack invert each other" begin
        ncr, n = f.params.n_crossings, f.params.n
        D  = ntuple(_ -> [W.StateVector(0,0,0,0,0) for _ in 1:ncr, _ in 1:n, _ in 1:n], 3)
        # Distinguishable data at every mapped slot, zero elsewhere.
        for a in 1:3, k in eachindex(m.rows[a])
            v = Float64(m.rows[a][k])
            D[a][m.lin[a][k]] = W.StateVector(v, 2v, 3v, 4v, 5v)
        end
        F = [W.StateVector(0,0,0,0,0) for _ in 1:length(f.cuts)]
        W.mortar_pack!(F, D, m)
        @test all(row -> F[row].ψ == Float64(row), 1:length(f.cuts))
        @test all(row -> F[row].ψz == 4*Float64(row), 1:length(f.cuts))

        # Round trip through a scrambled intermediate: unpack must land every
        # value back in the slot pack took it from.
        D2 = ntuple(_ -> [W.StateVector(0,0,0,0,0) for _ in 1:ncr, _ in 1:n, _ in 1:n], 3)
        W.mortar_unpack!(D2, F, m)
        @test all(a -> D2[a] == D[a], 1:3)
    end

    @testset "a duplicated slot is rejected, not absorbed" begin
        # The v2 tripwire: `sgn` supplies two labels, but a line meeting two
        # bodies has four crossings. Forge the collision and the map must
        # refuse to build it.
        bad = vcat(f.cuts, [merge(f.cuts[1], (x = f.cuts[1].x + 4*f.params.h,))])
        @test_throws Exception W.mortar_index_map(f.op, f.params, f.Φ, bad)
    end

end

"""Boundary state reconstructed from band point `inds` along `axis`, exactly as
`SAT_line` does it internally."""
function reconstructed_Ub(op, U, Φ, params, inds, axis, ci)
    h, l = params.h, params.l
    opa = W.axis_op(op, (Val(:x),Val(:y),Val(:z))[axis])
    φ = Φ[inds...]
    int_data = W.find_boundary(op,Φ,φ,inds,params)
    Us = W.slice_inner_array(op,U,U[inds...],params,int_data,inds)[axis]
    (arx,nrx),(ary,nry),(arz,nrz),(alz,nlz),(aly,nly),(alx,nlx) = int_data
    al, ar, nl, nr = ((alx,arx,nlx,nrx),(aly,ary,nly,nry),(alz,arz,nlz,nrz))[axis]
    sid = W.stencil_id(inds[axis], nl, nr, W.boundary_width(opa))
    α = ci == 2 ? al : ar
    return sid, sum(Us .* map(c -> evalpoly(α, c), W.e_coeffs_table(opa)[sid,:]))
end

@testset "the anchor row is a free choice, and the guards say which rows are" begin
    # Picking ONE row to gather from is only legitimate because every
    # reconstructing row returns the same boundary value -- M0's
    # row-independence. If that ever stopped holding, the gather would quietly
    # depend on which row the setup sweep happened to meet first.
    f = mortar_fixture(13.0; ctr=(0.1372,-0.2113,0.0831))
    m = W.mortar_index_map(f.op, f.params, f.Φ, f.cuts)
    n, h, l = f.params.n, f.params.h, f.params.l
    U = [W.StateVector(sin(1.3x+0.7y-0.4z), cos(0.9x), sin(0.5y+z),
                       cos(1.1z-x), sin(0.3x*y))
         for (x,y,z) in (W.coord((xi,yi,zi),h,l) for xi in 1:n, yi in 1:n, zi in 1:n)]

    mbw = W.max_boundary_width(f.op)
    peers = Dict{NTuple{4,Int},Vector{Float64}}()   # reconstructing rows
    inert = Dict{NTuple{4,Int},Vector{Float64}}()   # active but NOT reconstructing
    for zi in 1:n, yi in 1:n, xi in 1:n
        φ = f.Φ[xi,yi,zi]; (φ > 0 && φ <= mbw+1) || continue
        inds = (xi,yi,zi)
        for axis in 1:3, ci in (1,2)
            opa = W.axis_op(f.op, (Val(:x),Val(:y),Val(:z))[axis])
            zr = ci == 2 ? W.sat_zero_range_l(opa) : W.sat_zero_range_r(opa)
            sid, Ub = reconstructed_Ub(f.op, U, f.Φ, f.params, inds, axis, ci)
            sid in zr && continue
            ti = axis == 1 ? yi : xi
            tj = axis == 3 ? yi : zi
            α = 0.317   # the partition-of-unity test is alpha-independent here
            d = W.mortar_reconstructs(opa, sid, α) ? peers : inert
            push!(get!(d, (axis,ci,ti,tj), Float64[]), Ub.ψ)
        end
    end

    @testset "all reconstructing rows of a slot agree" begin
        spread = 0.0; scale = 0.0; nmulti = 0
        for (_, v) in peers
            length(v) > 1 && (nmulti += 1)
            spread = max(spread, maximum(v) - minimum(v))
            scale  = max(scale, maximum(abs, v))
        end
        @test nmulti > 1000                       # the check is not vacuous
        @test scale > 0.5
        @test spread < 1e-13*scale
    end

    @testset "the inert rows would have returned zero" begin
        # DP42/DP52's `sat_zero_range_r = 1:5` leaves sid=6 nominally active
        # although its row sums to zero. Harmless in SAT_line, fatal as an
        # anchor -- this is what the partition-of-unity clause excludes.
        @test !isempty(inert)
        @test all(v -> all(iszero, v), values(inert))
        # And the slots they belong to have a real, nonzero value elsewhere.
        @test all(k -> haskey(peers, k) && maximum(abs, peers[k]) > 0,
                  collect(keys(inert)))
    end

    @testset "each anchor reproduces its slot's value" begin
        worst = 0.0
        for a in 1:3, k in eachindex(m.anchor[a])
            xi, yi, zi, sid, α = m.anchor[a][k]
            c = f.cuts[m.rows[a][k]]
            ci, ti, tj = W.mortar_donor_slot(c)
            sid2, Ub = reconstructed_Ub(f.op, U, f.Φ, f.params,
                                        (Int(xi),Int(yi),Int(zi)), a, ci)
            @test sid2 == Int(sid)
            worst = max(worst, minimum(abs(Ub.ψ - p) for p in peers[(a,ci,ti,tj)]))
        end
        @test worst < 1e-13
    end
end

@testset "the crossing gather reproduces SAT_line's own reconstruction" begin
    # The gather and the penalty must agree about what the boundary state IS:
    # the mortar transfers boundary states, so a gather that reconstructed
    # something else would leave the interface consistent with neither side.
    # They share `boundary_state`, and this checks that sharing survives the
    # different route into it (`_slice_axis_sid` from a fixed setup-time `sid`
    # against `_slice_axis` from the runtime segment bounds).
    f = mortar_fixture(13.0; ctr=(0.1372,-0.2113,0.0831))
    m = W.mortar_index_map(f.op, f.params, f.Φ, f.cuts)
    n, h, l = f.params.n, f.params.h, f.params.l
    U = [W.StateVector(sin(1.3x+0.7y-0.4z), cos(0.9x), sin(0.5y+z),
                       cos(1.1z-x), sin(0.3x*y))
         for (x,y,z) in (W.coord((xi,yi,zi),h,l) for xi in 1:n, yi in 1:n, zi in 1:n)]

    F = [W.StateVector(0,0,0,0,0) for _ in 1:length(f.cuts)]
    W.launch_crossing_gather!(f.op, U, F, W.mortar_gather_arrays(m))

    worst = 0.0; scale = 0.0
    for a in 1:3, k in eachindex(m.rows[a])
        row = Int(m.rows[a][k])
        xi, yi, zi, _, _ = m.anchor[a][k]
        ci, _, _ = W.mortar_donor_slot(f.cuts[row])
        _, Ub = reconstructed_Ub(f.op, U, f.Φ, f.params,
                                 (Int(xi),Int(yi),Int(zi)), a, ci)
        worst = max(worst, abs(F[row].ψ - Ub.ψ), abs(F[row].Ψ - Ub.Ψ),
                           abs(F[row].ψx - Ub.ψx))
        scale = max(scale, abs(Ub.ψ))
    end
    @test scale > 0.5
    @test worst == 0.0                     # same expression, so BIT-identical
    # Nothing was left unwritten.
    @test all(row -> F[row] != W.StateVector(0,0,0,0,0), 1:length(f.cuts))
end

@testset "the mortar is translation-invariant" begin
    # ⚠ REGRESSION. `mortar_ylm` normalized by |p| while `mortar_unit_normal`
    # used the centre, so every harmonic was evaluated at the wrong angles for
    # a body away from the origin. v1's body IS at the origin, so nothing
    # visible broke -- but v2 has two off-centre bodies, and the failure was
    # silent AND unstable: min w_B/w_B0 fell from 0.631 to 0.137, i.e. below
    # the measured tau_min of 0.3-0.4, with no transfer diagnostic out of range.
    #
    # The ring is intrinsic (same na3, same radius, just translated), so its
    # fitted weights and the Gram deviation must be IDENTICAL, not merely
    # similar. That is the sharp form of the check, and it is what fails by 5x
    # if the centre goes missing again.
    # ⚠ AT A PINNED `theta`, and that is not a weakening of the check -- it is
    # what keeps it sharp. Under `:auto` the shared moment target is chosen
    # from BOTH rules, and the cut set is genuinely different between these two
    # fixtures, so the ring's fitted weights legitimately differ and the
    # identity below would be testing the theta search rather than the ring.
    # Pinning theta restores the invariant in its exact form: with the target
    # fixed, the ring side depends on nothing but the ring, so "identical"
    # (not "similar") is again the right standard, which is what catches a
    # missing centre.
    a = mortar_fixture(13.0)
    b = mortar_fixture(13.0; ctr=(0.1372,-0.2113,0.0831))
    Ma = W.build_mortar(a.cuts, a.ring, a.center, a.R, 8; theta=0.0)
    Mb = W.build_mortar(b.cuts, b.ring, b.center, b.R, 8; theta=0.0)
    @test Ma.gram_deviation < 1e-12
    @test isapprox(Ma.gram_deviation, Mb.gram_deviation; rtol=0.05)
    @test isapprox(minimum(Ma.tau_ratio_B), minimum(Mb.tau_ratio_B); rtol=1e-9)
    @test isapprox(maximum(Ma.tau_ratio_B), maximum(Mb.tau_ratio_B); rtol=1e-9)
    # The same identity must ALSO hold at the shipped setting, just in the
    # weaker form the theta search allows -- otherwise this testset would stop
    # covering the configuration that actually runs.
    Aa = W.build_mortar(a.cuts, a.ring, a.center, a.R, 8)
    Ab = W.build_mortar(b.cuts, b.ring, b.center, b.R, 8)
    @test isapprox(minimum(Aa.tau_ratio_B), minimum(Ab.tau_ratio_B); rtol=0.1)
    # And the offset fixture must clear the stability floor with margin.
    @test minimum(Mb.tau_ratio_B) > 0.5           # tau_min is 0.3-0.4
    @test minimum(Ab.tau_ratio_B) > 2*W.MORTAR_TAU_FLOOR
    @test minimum(Ab.tau_ratio)   > 2*W.MORTAR_TAU_FLOOR
end

@testset "the per-stage transfer" begin
    f  = mortar_fixture(13.0; ctr=(0.1372,-0.2113,0.0831))
    ms = W.mortar_setup(f.op, f.op, f.params, f.Φ, f.Λ3, f.center)
    n, h, l, na3 = f.params.n, f.params.h, f.params.l, f.params.na3

    @testset "ring rows are addressed arithmetically" begin
        # The shell-side kernel computes its own row instead of carrying a map,
        # so the arithmetic must match the order `mortar_ring_points` built.
        # An off-by-one here ROTATES the donor field around the sphere without
        # changing its norm, which no energy check would notice.
        @test all(r -> W.mortar_ring_row(f.ring[r].block, f.ring[r].pii,
                                         f.ring[r].qii, na3) == r,
                  eachindex(f.ring))
        swapped = count(r -> W.mortar_ring_row(f.ring[r].block, f.ring[r].qii,
                                               f.ring[r].pii, na3) != r,
                        eachindex(f.ring))
        @test swapped > 100                       # the control fails
        @test ms.nB == length(f.ring)
    end

    state(fun) = [W.StateVector(fun(x,y,z)...) for (x,y,z) in
                  (W.coord((xi,yi,zi),h,l) for xi in 1:n, yi in 1:n, zi in 1:n)]
    function transfer(fun)
        U = state(fun)
        W.launch_crossing_gather!(f.op, U, ms.F, ms.gather)
        ref = W.mortar_to_shell(ms.ops, W.mortar_matrix(ms.F))
        W.mortar_to_shell!(ms.Gd, ms.T, ms.F)
        return ref, copy(W.mortar_matrix(ms.Gd))
    end

    @testset "the in-place GEMMs are the reference expression" begin
        ref, got = transfer((x,y,z)->(sin(1.3x+0.7y-0.4z),cos(0.9x),
                                      sin(0.5y+z),cos(1.1z-x),sin(0.3x*y)))
        @test got == ref                          # same operations, so exact
    end

    @testset "a constant state arrives constant" begin
        # Both quadratures are moment-fitted, so l=0 is in the glue space
        # exactly and the SBP reconstruction of a constant is exact.
        _, got = transfer((x,y,z)->(2.5,-1.25,0.75,3.0,-0.5))
        @test maximum(abs, got .- [2.5 -1.25 0.75 3.0 -0.5]) < 1e-9
    end

    @testset "a linear field arrives at the crossing-location error" begin
        # psi = x - c_x restricted to the sphere is R*Y_1, inside the glue
        # space, so the transfer itself is exact. What is left is that Gamma_A
        # and Gamma_B are two DIFFERENT discrete surfaces: `zero_interpolation`
        # places each crossing to O(h^k), so the sampled function is
        # R(1+delta)*Y_1 and delta is not band-limited. Measured (offset centre,
        # na3=9): 1.64e-5, 4.94e-6, 1.70e-6 at R/h = 13, 19, 27 -- about third
        # order, and FLAT in na3 (1.96e-5 at na3=13, 2.22e-5 at 17), which is
        # what identifies it as the surface-location term rather than the
        # transfer. Three rungs is below this project's five-rung rule, so the
        # order is reported, not claimed.
        _, got = transfer((x,y,z)->(x-f.center[1],0,0,0,0))
        want = [p.x - f.center[1] for p in f.ring]
        @test maximum(abs, got[:,1] .- want) < 1e-4
        @test maximum(abs, want) > 0.9            # not vacuous
    end
end

@testset "mortar_rebuild -- the moving cut set" begin
    # `mortar_rebuild` re-derives the A side at a new body position and REUSES
    # the ring side, on the argument that a rigidly attached shell translates
    # with the body so `p_ring - centre` never changes. Both halves of that are
    # checked here: that reusing is exact when nothing moved, and that the
    # rebuild actually tracks the surface when something did.
    f  = mortar_fixture(13.0; ctr=(0.1372,-0.2113,0.0831))
    ms = W.mortar_setup(f.op, f.op, f.params, f.Φ, f.Λ3, f.center)

    @testset "rebuilding at the setup position is the setup mortar" begin
        # The reuse claim in one line: hand the rebuild the SAME level set and
        # the SAME centre and it must reproduce `mortar_setup` bit for bit, not
        # approximately. A wrong centre, a stale ring or a re-derived `L` all
        # break this and nothing else in the suite would notice.
        rb = W.mortar_rebuild(ms, f.op, f.params, f.Φ, f.center)
        @test rb.L  == ms.L
        @test rb.nA == ms.nA
        @test rb.nB == ms.nB
        @test rb.ops.Am == ms.ops.Am
        @test rb.ops.wA == ms.ops.wA
        @test rb.ops.CA == ms.ops.CA
        @test rb.ops.tau_ratio == ms.ops.tau_ratio
        # The reused half must be the SAME OBJECT, not an equal copy -- that is
        # what makes "the ring side does not move" a structural fact rather
        # than a coincidence that could drift.
        @test rb.ops.Bm === ms.ops.Bm
        @test rb.ops.CB === ms.ops.CB
        @test rb.ops.wB === ms.ops.wB
        @test rb.tau_B  === ms.tau_B
        for a in 1:3
            @test rb.map.lin[a]  == ms.map.lin[a]
            @test rb.map.rows[a] == ms.map.rows[a]
        end
    end

    @testset "a moved surface gives a different, still-valid mortar" begin
        # Displace the body by a non-grid-aligned amount of order a cell and
        # rebuild against the level set that displacement implies. The cut set
        # must genuinely change -- otherwise the test cannot fail -- and the
        # moment fit must still return positive weights, which is the property
        # `mortar_rebuild` asserts and the only one that can go wrong silently.
        h = f.params.h
        d = (0.63h, -0.41h, 0.28h)
        c2 = f.center .+ d
        n, l = f.params.n, f.params.l
        Φ2 = similar(f.Φ)
        for zi in 1:n, yi in 1:n, xi in 1:n
            x,y,z = W.coord((xi,yi,zi), h, l)
            Φ2[xi,yi,zi] = (sqrt((x-c2[1])^2+(y-c2[2])^2+(z-c2[3])^2) - f.R)/h
        end
        rb = W.mortar_rebuild(ms, f.op, f.params, Φ2, c2)
        @test rb.ops.Am != ms.ops.Am          # not vacuous: the surface moved
        @test all(>(0), rb.ops.wA)
        # Tied to the floor rather than to a literal: `:auto` deliberately
        # shares the weight correction between the two sides, so the A-side
        # ratio sits lower than it did when the ring absorbed all of it. What
        # must hold is clearance over the stability floor, not a fixed number.
        @test minimum(rb.ops.tau_ratio) > 2*W.MORTAR_TAU_FLOOR
        # The moment fit is what makes the A rule exact on the glue space, and
        # it is re-solved from scratch at the new position: the total weight
        # must still be the sphere's area.
        # EXACT, and it stays exact under a blended target only because the
        # `l=0` component of that target is pinned to the analytic area; see
        # `build_mortar`. If this starts failing, that pin has been lost.
        @test isapprox(sum(rb.ops.wA), 4pi*f.R^2; rtol=1e-10)
        # And the transfer still reproduces an l=1 field -- the check that the
        # NEW Am and the REUSED Bm/CB are referred to ONE sphere. Both sides
        # carry positions relative to their OWN centre (the cut points to the
        # moved one, the ring to the setup one, which is where it still sits in
        # storage), so the field to transfer is that relative coordinate. A
        # rebuild that kept the old centre for the cut points, or that failed to
        # pair the two, comes out wrong here and nowhere else in the suite.
        cuts2 = W.mortar_cut_points(f.op, f.params, Φ2, c2)
        @test length(cuts2) == rb.nA
        F    = reshape([c.x - c2[1] for c in cuts2], :, 1)
        got  = W.mortar_to_shell(rb.ops, F)
        want = [p.x - f.center[1] for p in f.ring]
        @test maximum(abs, vec(got) .- want) < 1e-4
        @test maximum(abs, want) > 0.9            # not vacuous
        # The control: pairing the moved cut points with the UNmoved centre is
        # the mistake this is here to catch, and it must fail loudly.
        Fbad = reshape([c.x - f.center[1] for c in cuts2], :, 1)
        @test maximum(abs, vec(W.mortar_to_shell(rb.ops, Fbad)) .- want) > 1e-2
    end
end

@testset "mortar_ylm matches the reference harmonic" begin
    # `mortar_ylm` is a hand-rolled recurrence, written because the obvious
    # implementation -- `real_ylm` per (point, l, m) -- does two `loggamma`, an
    # `exp`, an `atan` and a `cis` PER CALL, and measured 558 ms at nA=1078,
    # L=16 against 3.4 ms for the n^3 cut scan beside it. With a moving body
    # rebuilding two mortars every step that was 93% of the run.
    #
    # The reference stays as the readable definition and this is what keeps the
    # fast path honest. Agreement is to ROUNDOFF, not bit for bit: the same
    # operations in a different order and association.
    ctr = (0.317,-0.211,0.093)
    Random.seed!(7)
    # Off-centre and off-axis on purpose. A centred, axis-aligned point set
    # makes whole families of (l,m) vanish identically, so it cannot fail on an
    # index error -- the same blindness that hid the `mortar_ylm` centre bug.
    dirs = [(v = 2 .* rand(3) .- 1; v ./ sqrt(sum(abs2,v))) for _ in 1:200]
    pts = [(x=ctr[1]+d[1], y=ctr[2]+d[2], z=ctr[3]+d[3]) for d in dirs]
    # The poles (where the sin(theta) factor vanishes) and the atan branch cut.
    push!(pts, (x=ctr[1], y=ctr[2], z=ctr[3]+1.0))
    push!(pts, (x=ctr[1], y=ctr[2], z=ctr[3]-1.0))
    push!(pts, (x=ctr[1]-1.0, y=ctr[2], z=ctr[3]))

    for L in (1,4,8,16)
        M = W.mortar_ylm(pts, L, ctr)
        idx = [(l,m) for l in 0:L for m in -l:l]
        @test size(M) == (length(pts), length(idx))
        worst = 0.0; scale = 0.0
        for (i,p) in enumerate(pts)
            dx,dy,dz = p.x-ctr[1], p.y-ctr[2], p.z-ctr[3]
            rp = sqrt(dx^2+dy^2+dz^2)
            nx,ny,nz = dx/rp, dy/rp, dz/rp
            for (k,(l,m)) in enumerate(idx)
                ref = W.real_ylm(l, m, nx, ny, nz)
                worst = max(worst, abs(M[i,k]-ref)); scale = max(scale, abs(ref))
            end
        end
        @test worst < 1e-13
        @test scale > 0.2          # not vacuous: the reference is not all zeros
    end

    # Orthonormality on a fixed point set cannot be tested cheaply here, but the
    # COLUMN ORDER can: (l,m) must land in column l^2+(m+l)+1, and an off-by-one
    # there rotates the glue space without changing any norm.
    L = 6
    M = W.mortar_ylm(pts, L, ctr)
    for l in 0:L, m in -l:l
        k = l*l + (m + l) + 1
        p = pts[1]
        dx,dy,dz = p.x-ctr[1], p.y-ctr[2], p.z-ctr[3]
        rp = sqrt(dx^2+dy^2+dz^2)
        @test isapprox(M[1,k], W.real_ylm(l, m, dx/rp, dy/rp, dz/rp); atol=1e-13)
    end
end

@testset "a stale mortar transfers at FIRST order -- the cadence is not free" begin
    # WHY THIS IS A TEST AND NOT A COMMENT. The binary shell ladder measured
    # order 0.85 against an exact column's 3.03 because the mortar was rebuilt
    # once per STEP while `Φ_update!` moves the level set every STAGE. A mortar
    # built for the body at `t_m` hands the shell the field sampled on the
    # body's position at `t_m`, so the donor is wrong by `(t_i-t_m)*v*grad(psi)`
    # -- O(ht) = O(h), which caps the coupled scheme at first order however good
    # the transfer algebra is.
    #
    # The cheap-looking fix is to refresh only the gather's stored `alpha` so
    # the field is SAMPLED in the right place. That is measured here too, and it
    # does not work: the harmonics and the fitted weights are evaluated against
    # the same displaced surface, so the geometry has to move as a whole.
    ψs(x,y,z) = sin(0.7x + 0.5y - 0.3z + 0.2)
    ctr  = (0.1372,-0.2113,0.0831)    # offset: a centred body cannot fail this
    dir  = (0.6,0.7,0.39) ./ sqrt(0.6^2+0.7^2+0.39^2)
    step = 0.026                      # cells per step at the binary's |v|=0.55

    function transfer_errors(roh)
        f0 = mortar_fixture(roh; ctr=ctr)
        h  = f0.params.h
        c1 = ctr .+ (step*h) .* dir
        # The same body one step later. `mortar_fixture` sizes its grid from
        # `ctr`, so the displaced build is re-derived rather than re-indexed.
        f1 = mortar_fixture(roh; ctr=c1)
        m0 = W.mortar_setup(f0.op, f0.op, f0.params, f0.Φ, f0.Λ3, ctr)
        m1 = W.mortar_setup(f1.op, f1.op, f1.params, f1.Φ, f1.Λ3, c1)
        δ  = c1 .- ctr
        # The ring translates rigidly with the body -- that is why the B side is
        # reused at all -- so the target is the field at the MOVED ring.
        ref  = [ψs(p.x+δ[1], p.y+δ[2], p.z+δ[3]) for p in f0.ring]
        nrm  = sqrt(sum(abs2, ref))
        rel(g) = sqrt(sum(abs2, g .- ref))/nrm
        fresh = rel(m1.ops.Bm * (m1.ops.CA * [ψs(p.x,p.y,p.z) for p in f1.cuts]))
        stale = rel(m0.ops.Bm * (m0.ops.CA * [ψs(p.x,p.y,p.z) for p in f0.cuts]))
        # Stale operators, LIVE samples: the `alpha` refresh, modelled exactly --
        # each crossing moved along its own grid line to the new sphere.
        live = map(f0.cuts) do p
            q = (p.x,p.y,p.z); a = p.axis
            t = ntuple(i -> q[i]-c1[i], 3)
            rest = f0.R^2 - sum(t[i]^2 for i in 1:3 if i != a)
            rest <= 0 && return ψs(q...)
            s = sqrt(rest)*sign(t[a])
            ψs(ntuple(i -> i == a ? c1[i]+s : q[i], 3)...)
        end
        (fresh=fresh, stale=stale, live=rel(m0.ops.Bm * (m0.ops.CA * live)))
    end

    lo, hi = transfer_errors(8.0), transfer_errors(16.0)
    ord(a,b) = log(a/b)/log(2.0)          # R/h doubles, so h halves

    # A CURRENT mortar is high order -- without this the test could "pass" on a
    # transfer that is simply bad everywhere.
    @test ord(lo.fresh, hi.fresh) > 2.5
    @test hi.fresh < 1e-4

    # One step of staleness is first order, and costs two orders of magnitude.
    @test 0.7 < ord(lo.stale, hi.stale) < 1.4
    @test hi.stale > 50*hi.fresh

    # Refreshing the sampling positions alone neither restores the order nor
    # removes much of the error. If this ever starts passing as a fix, the
    # geometry is being rebuilt somewhere it was not before -- check why.
    @test 0.7 < ord(lo.live, hi.live) < 1.4
    @test hi.live > 0.5*hi.stale
end
