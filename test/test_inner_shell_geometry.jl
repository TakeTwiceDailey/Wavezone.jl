# Shell 3 (body-fitted inner shell) geometry.
#
# Nothing here evolves anything: `params.inner_shell` is false everywhere else
# in the suite and shell 3 is never launched. This file checks the three things
# the rest of the design rests on:
#
#   1. the map's inverse really is its inverse (round-trip to 1e-14),
#   2. the AD Jacobian matches finite differences,
#   3. `inner_shell_max_sum` reproduces the SAME functional solve.jl divides
#      into CFL*h -- including the reference value 3 for an identity map.
#
# (1) is not a formality. The forward map's six per-face direction tuples invert
# to six DIFFERENT (pt,qt) expressions, and four of the six were transposed in
# the first draft of `_inner_shell_untangle`. Every one of them looked
# reasonable; only the round-trip found them.

using Test, Wavezone, Random

const W = Wavezone

# `test/Project.toml` lists ONLY Random and Test, and Pkg.test() narrows
# JULIA_LOAD_PATH to that project -- so a test file may not `using`
# StaticArrays / LinearAlgebra / Tensorial even though Wavezone depends on all
# three. Reach them through the module instead.
#
# This file was the only one in the suite to get that wrong, and it is an easy
# mistake to repeat because the file PASSES standalone (`julia --project=.
# -e 'include(...)'` runs in the full project environment, where the imports
# resolve fine) and fails only under Pkg.test().
# Qualified through the OWNING module, not through Wavezone directly: several of
# these names are exported by more than one of Wavezone's dependencies (`Vec` by
# Tensorial, GeometryBasics, Makie and CairoMakie), which makes the bare
# `Wavezone.Vec` an ambiguous binding rather than a missing one.
const SVector = W.StaticArrays.SVector
const SMatrix = W.StaticArrays.SMatrix
const Vec     = W.Tensorial.Vec
const norm    = W.LinearAlgebra.norm
const I       = W.LinearAlgebra.I

"""A trivial IC: the shell is uncoupled here, so nothing reads it."""
ic_free() = W.PlaneWaveIC()

"""Params carrying a shell-3 geometry; nothing else in it is exercised."""
function shell3_params(; n=96, l=200.0, R3_in=10.305, R3_out=21.75, nr3=9, na3=9)
    # R3_in must be given explicitly: it is the physical domain boundary and
    # has no usable default (Params defaults it to 0 so a caller who forgets
    # fails loudly rather than silently moving the boundary).
    return W.Params(n=n, l=l, tmax=1.0, excise=false, inner_shell=true,
                    R3_in=R3_in, R3_out=R3_out, nr3=nr3, na3=na3)
end

@testset "inner shell geometry" begin

    params = shell3_params()
    h = params.h

    @testset "map round-trip" begin
        # Every grid point of every face, both at the origin and at an
        # off-centre, non-grid-aligned centre -- the centre must be a pure
        # translation, and an origin-only test cannot see a centre that is
        # taken but never applied (which the first draft did).
        for center in ((0.0,0.0,0.0), (33.333,-12.7,5.1))
            worst_pos = 0.0
            worst_block = 0
            for block in 1:6, ri in 1:params.nr3, pi_ in 1:params.na3, qi in 1:params.na3
                inds = (block,ri,pi_,qi)
                x,y,z = W.inner_shell_face_point(params, inds, center)

                b2,s2,p2,q2 = W.inner_shell_logical(params, x, y, z, center)

                # The logical coordinates the forward map used:
                La3 = h*(params.na3-1)
                s =        h*(ri-1)
                p = -La3/2 + h*(pi_-1)
                q = -La3/2 + h*(qi-1)

                # Face ownership is ambiguous exactly on a face edge/corner,
                # where two blocks give the same physical point. Compare the
                # recovered POINT, not the recovered block, and only require
                # the block to agree away from the boundary.
                x2,y2,z2 = W.inner_shell_face_point(b2, params, (s2,p2,q2), center)
                err = max(abs(x2-x), abs(y2-y), abs(z2-z))
                if err > worst_pos
                    worst_pos = err; worst_block = block
                end

                # Interior points are unambiguous: the block must match too.
                interior = 1 < pi_ < params.na3 && 1 < qi < params.na3
                if interior
                    @test b2 == block
                    @test isapprox(s2, s; atol=1e-12*max(1,abs(s)))
                    @test isapprox(p2, p; atol=1e-12*max(1,abs(p)))
                    @test isapprox(q2, q; atol=1e-12*max(1,abs(q)))
                end
            end
            # Scale-relative: the shell sits at radius ~20 from `center`.
            @test worst_pos < 1e-12
        end
    end

    @testset "radial extent is exactly [R3_in, R3_out]" begin
        center = (1.5,-2.5,0.75)
        c = SVector(center...)
        for block in 1:6, pi_ in 1:params.na3, qi in 1:params.na3
            rin  = norm(SVector(W.inner_shell_face_point(params,(block,1,pi_,qi),center)...) - c)
            rout = norm(SVector(W.inner_shell_face_point(params,(block,params.nr3,pi_,qi),center)...) - c)
            @test isapprox(rin,  params.R3_in;  rtol=1e-13)
            @test isapprox(rout, params.R3_out; rtol=1e-13)
        end
    end

    @testset "faces tile the sphere without gaps" begin
        # Each face spans exactly a quarter-turn in each angular direction, so
        # the corner of any face must coincide with a corner of its neighbours.
        # Collect every face-corner direction and check they reduce to the 8
        # cube-corner directions, each hit 3 times.
        center = (0.0,0.0,0.0)
        corners = Vector{SVector{3,Float64}}()
        for block in 1:6, pi_ in (1,params.na3), qi in (1,params.na3)
            v = SVector(W.inner_shell_face_point(params,(block,1,pi_,qi),center)...)
            push!(corners, v/norm(v))
        end
        @test length(corners) == 24
        uniq = SVector{3,Float64}[]
        for v in corners
            any(u -> norm(u-v) < 1e-12, uniq) || push!(uniq, v)
        end
        @test length(uniq) == 8
        # Each cube-corner direction is (+-1,+-1,+-1)/sqrt(3).
        for v in uniq
            @test all(x -> isapprox(abs(x), 1/sqrt(3); atol=1e-12), v)
        end
    end

    @testset "AD Jacobian matches finite differences" begin
        center = (0.0,0.0,0.0)
        La3 = h*(params.na3-1)
        δ = 1e-6
        for block in 1:6, ri in (1,4,params.nr3), pi_ in (2,5), qi in (2,5)
            s =        h*(ri-1)
            p = -La3/2 + h*(pi_-1)
            q = -La3/2 + h*(qi-1)
            xμ = Vec(0.0, W.inner_shell_face_point(params,(block,ri,pi_,qi),center)...)
            Λ = W.outer_Jacobian3(params, xμ, (block,ri,pi_,qi), center)
            cols = (Λ.Xs, Λ.Xp, Λ.Xq)
            for (a, e) in enumerate(((δ,0,0),(0,δ,0),(0,0,δ)))
                fwd = W.inner_shell_face_point(block, params, (s+e[1],p+e[2],q+e[3]), center)
                bwd = W.inner_shell_face_point(block, params, (s-e[1],p-e[2],q-e[3]), center)
                fd  = (SVector(fwd...) - SVector(bwd...)) / (2δ)
                @test isapprox(SVector(cols[a].data...), fd; rtol=1e-6, atol=1e-8)
            end
        end
    end

    @testset "max_sum: the cube's reference value is exactly 3" begin
        # An identity map must give 3 under the same reduction -- this is the
        # anchor that lets the shell and the cube be compared at all. Build it
        # directly rather than trusting the constant.
        Λ = SMatrix{3,3,Float64}(I)
        Λi = Λ * inv(Λ'*Λ)
        @test sum(norm(Λi[:,a]) for a in 1:3) ≈ W.CUBE_MAX_SUM
    end

    @testset "max_sum reproduces the measured feasibility threshold" begin
        # Equiangular, bw=4 (DP52) minimum counts, thickness 2*bw*h: the shell
        # becomes free at R_out/h = 14.24 (scratchpad measurement, recorded in
        # the geometry design). Bracket it rather than pinning the digits.
        hh = 1.0
        free(Rout) = W.inner_shell_max_sum(Rout-8.0, Rout, 9, 9, hh) <= W.CUBE_MAX_SUM
        @test !free(13.5)
        @test  free(15.0)

        # Monotone in R_out: a bigger shell at fixed point counts is coarser.
        ms = [W.inner_shell_max_sum(R-8.0, R, 9, 9, hh) for R in (10.0,12.0,14.0,18.0,24.0)]
        @test issorted(ms; rev=true)
    end

    @testset "inner_shell_geometry: a collar that tracks h" begin
        # The sized geometry: R_in FIXED (the absorber is the physical domain
        # boundary), R_out derived per resolution as min(R_in+2*bw*h, ceiling).
        #
        # REGRESSION GUARDS for three real bugs, all of which passed every
        # cheap check (it runs, suite green, hashes match):
        #  (1) "largest counts with max_sum <= 3" froze nr3 at 9 while the
        #      shell's PHYSICAL spacing stayed constant and h fell 1.67x --
        #      a constant shell error floors the convergence ladder.
        #  (2) a fixed thickness made nr3 grow 9->11, buying nothing.
        #  (3) a per-resolution clearance cap (R_orbit-5.5h) RELAXES under
        #      refinement, so R_out rose before it fell.
        l = 200.0
        R_in = 10.305
        ceiling = 0.1087*l
        ns = (96, 112, 128, 144, 160)
        gs = [W.inner_shell_geometry(W.Asymmetric(W.DP52()), R_in, ceiling, l/(n-1))
              for n in ns]

        # (1)+(2): the collar keeps the operator-minimum radial count, always.
        @test all(g -> g.nr3 == 9, gs)

        # (3): the seam never moves outward under refinement.
        Router = [g.R_out for g in gs]
        @test issorted(Router; rev=true)
        @test all(r -> r <= ceiling + 1e-12, Router)

        # The property the ladder actually needs: radial spacing as a multiple
        # of h reaches 1 and never exceeds it (never coarser than the cube).
        ratios = [(g.R_out-R_in)/(g.nr3-1)/(l/(n-1)) for (n,g) in zip(ns,gs)]
        @test all(r -> 0.5 <= r <= 1.0 + 1e-12, ratios)
        # Tolerance-aware: once the collar is unsqueezed the ratio is 1 at
        # every rung, and `R_out - R_in` does not reproduce `2*bw*h` bit-for-bit,
        # so a bare issorted trips on a 1e-16 wobble between two exact-1.0 rungs.
        @test all(i -> ratios[i+1] >= ratios[i] - 1e-12, 1:length(ratios)-1)
        @test isapprox(ratios[end], 1.0; rtol=1e-6)

        # Angular resolution must still grow, or the shell caps the order.
        @test issorted([g.na3 for g in gs])
        @test gs[end].na3 > gs[1].na3

        # Timestep cost is an output, bounded by the default budget.
        pens = [g.cfl_penalty for g in gs]
        @test issorted(pens; rev=true)
        @test pens[1] < W.Params(n=32,l=100.0,tmax=1.0).max_cfl_penalty
        @test pens[1] > 1.2         # n=96 IS forced: the ceiling squeezes the collar
        @test all(p -> p < 1.01, pens[3:end])
        for g in gs
            @test g.cfl_penalty ≈ max(1.0, g.max_sum/W.CUBE_MAX_SUM)
        end
    end

    @testset "inner_shell_count" begin
        @test W.inner_shell_count(W.OneSphere()) == 1
        @test W.inner_shell_count(W.TwoSpheres()) == 2
        @test W.inner_shell_count(W.HarmonicMeanLobes()) == 0
    end

end

# ---------------------------------------------------------------------------
# The shell evolves in isolation.
#
# Bulk RHS plus the twelve angular patch seams; no radial boundary conditions
# yet, so the shell's solution is meaningless. What IS testable is the property
# the seams are supposed to have: a two-sided SBP-SAT across an interface must
# not create energy.
#
# This is also the first exercise anywhere of the extent threading at
# `na3 != n`. The three extents are deliberately all different below
# (n=32, nr3=21, na3=9) so that confusing any two of them shows up -- they were
# threaded through ~45 separate edit points and a swap would otherwise be
# invisible.
@testset "inner shell evolves: seam energy" begin

    alg = W.RK53()
    op  = W.Asymmetric(W.DP52())
    bw  = W.max_boundary_width(op)

    params = W.Params(n=32, l=100.0, tmax=1.0, excise=false, outer_layers=false,
                      inner_shell=true, R3_in=10.0, R3_out=20.0, nr3=21, na3=9)
    @test params.nr3 != params.n && params.na3 != params.n
    @test params.nr3 != params.na3

    Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar = W.CPU_allocations(alg,params)

    # CPU_allocations hands back `undef`; zero every register so nothing from
    # the uncoupled blocks can contaminate the measurement with NaNs.
    for R in (Us...,Os...,Os2...,Os3...), i in eachindex(R)
        R[i] = W.StateVector(0,0,0,0,0)
    end
    for i in eachindex(Φ); Φ[i] = 0.0; end

    # Build shell 3's geometry exactly as solve() does.
    center = (0.0,0.0,0.0)
    for block in 1:6, ri in 1:params.nr3, pi_ in 1:params.na3, qi in 1:params.na3
        inds = (block,ri,pi_,qi)
        x,y,z = W.inner_shell_face_point(params,inds,center)
        Λxyz = W.outer_Jacobian3(params,Vec(0.0,x,y,z),inds,center)
        geom3.Λ[block,ri,pi_,qi] = Λxyz
        geom3.Λi[block,ri,pi_,qi], geom3.SqrtDetMetric[block,ri,pi_,qi] =
            W.outer_geometry(Λxyz)
    end

    # An arbitrary state, zeroed in a band at BOTH radial ends. The radial
    # surfaces carry no SAT yet, so their boundary terms would otherwise
    # pollute dE/dt; vanishing data there removes them and leaves the seams as
    # the only surviving boundary contribution. The energy estimate is an
    # algebraic property of the operators and holds for ANY state, so an
    # arbitrary one is a stronger test than a physical solution.
    rng = Random.MersenneTwister(20260928)
    O3 = Os3[1]
    for block in 1:6, ri in 1:params.nr3, pi_ in 1:params.na3, qi in 1:params.na3
        if ri <= bw+1 || ri >= params.nr3-bw
            O3[block,ri,pi_,qi] = W.StateVector(0,0,0,0,0)
        else
            O3[block,ri,pi_,qi] = W.StateVector(randn(rng),randn(rng),randn(rng),
                                                randn(rng),randn(rng))
        end
    end

    W.total_rhs_update!(W.WaveOperator(op),ic_free(),Us,Os,geom,Φ,params,0.0,
                        Os2,geom2,Os3,geom3,Ubar)

    O3f = Os3[end]
    @test all(U -> all(isfinite,Tuple(U)), O3f)

    # E = sum over the shell of SqrtDetMetric*(Psi^2 + |grad psi|^2) -- the
    # physical energy of the first-order system. The potential `psi` itself is
    # NOT an energy variable and is excluded; including it would make the test
    # meaningless, since nothing bounds it.
    dEdt = 0.0
    Enorm = 0.0
    for block in 1:6, ri in 1:params.nr3, pi_ in 1:params.na3, qi in 1:params.na3
        J = geom3.SqrtDetMetric[block,ri,pi_,qi]
        U = O3[block,ri,pi_,qi]; F = O3f[block,ri,pi_,qi]
        dEdt  += 2*J*(U.Ψ*F.Ψ + U.ψx*F.ψx + U.ψy*F.ψy + U.ψz*F.ψz)
        Enorm +=   J*(U.Ψ^2  + U.ψx^2  + U.ψy^2  + U.ψz^2)
    end
    @test Enorm > 0                      # the state really is nontrivial
    @test isfinite(dEdt)

    # Non-increasing, scaled by the energy so the threshold is dimensionless.
    #
    # ⚠ WHAT THIS DOES AND DOES NOT ESTABLISH. It measures the WHOLE shell
    # RHS -- bulk SBP derivative, artificial dissipation, and the twelve seam
    # SATs together -- so a seam that injects energy is only caught if it
    # injects more than the dissipation removes. It does NOT isolate the
    # seams. Doing that needs `eps_diss = 0`, which dispatches on the operator
    # TYPE, so it would take a test-local operator kernel or a global method
    # override that leaks into the rest of the suite; neither is worth it for
    # the strength gained.
    #
    # The measurement is nonetheless non-vacuous, which is the failure mode to
    # guard against here: max|shell RHS| = 11.8 and dEdt/Enorm = -1.19 on this
    # seed, so the block genuinely ran and the rate is far from a zero that
    # would pass by accident. A regression that made the seams inject, or that
    # silently skipped the shell block, moves this number visibly.
    @test dEdt/Enorm <= 1e-10
    @test dEdt/Enorm < -0.1              # genuinely dissipating, not ~0
    @test maximum(U -> maximum(abs,Tuple(U)), O3f) > 1.0   # the block ran
end

# ---------------------------------------------------------------------------
# The inner radial physical boundary (SAT_inner).
#
# The obvious test is a reflection test mirroring test_absorbing_excision_bc.jl.
# The characteristic tests below are used instead because they are sharper and
# they catch the specific error a reflection test was meant to catch:
#
#   ⚠ AN ENERGY TEST CANNOT SEE THE COVECTOR SIGN. Measured both ways, the
#   boundary's dE/dt is <= 0 for 400/400 random states with side=-1 AND with
#   side=+1 -- because driving *a* characteristic to zero is dissipative
#   whichever one you call incoming. A test that only checks dE/dt <= 0 here
#   passes with the boundary condition imposed on entirely the wrong field.
#
# The transparency check below separates them by 15 orders of magnitude
# (2.9e-15 against 5.7), because it tests WHICH field is constrained rather
# than only that the result is dissipative.
@testset "inner shell: absorbing radial boundary" begin

    op     = W.Asymmetric(W.DP52())
    rad_op = W.axis_op(op, Val(:radial))
    params = W.Params(n=32, l=100.0, tmax=1.0, excise=false, outer_layers=false,
                      inner_shell=true, R3_in=10.0, R3_out=20.0, nr3=21, na3=9)
    center = (0.0,0.0,0.0)

    """Boundary point `inds` plus its inward-oriented radial covector."""
    function bpoint(inds; side=-1)
        x,y,z = W.inner_shell_face_point(params,inds,center)
        Λ = W.outer_Jacobian3(params,Vec(0.0,x,y,z),inds,center)
        return Λ, W.interface_boundary_covector(Λ,Val(:radial),side)
    end

    @testset "perfect absorber is transparent to outgoing waves" begin
        # Z=1, Omega=0 drives the incoming characteristic to zero, so a state
        # that carries none must be left untouched. Um = (-Psi + s.grad psi)/√2,
        # hence Psi = s.grad psi is purely outgoing. psi=0 removes the
        # constraint-damping terms, which are not part of this statement.
        ic = W.PlaneWaveIC(absorbing_boundary=true, absorber_Z=1.0, absorber_Ω=0.0)
        rng = Random.MersenneTwister(99)
        worst = 0.0
        for _ in 1:200
            inds = (rand(rng,1:6), 1, rand(rng,1:params.na3), rand(rng,1:params.na3))
            Λ, cov = bpoint(inds)
            g = sqrt(sum(abs2,Tuple(cov)))
            sx,sy,sz = cov[1]/g, cov[2]/g, cov[3]/g
            ψx,ψy,ψz = randn(rng),randn(rng),randn(rng)
            U = W.StateVector(0.0,ψx,ψy,ψz, sx*ψx+sy*ψy+sz*ψz)
            S = W.SAT_inner(rad_op,ic,U,cov,params,Λ.x,0.0)
            worst = max(worst, maximum(abs,Tuple(S))/max(1.0,maximum(abs,Tuple(U))))
        end
        @test worst < 1e-12
    end

    # ── THE SHIFTED BOUNDARY: WHICH FAMILIES GET A BC, AND ON WHAT DATA ───
    # A co-moving shell's grid velocity is a SHIFT, so c± = ±α − s·β and
    # c⊥ = −s·β. c⊥ changes sign over the surface, so the transverse family is
    # incoming on roughly half of it and production left it free. These tests
    # pin the three properties the fix rests on; the ladder measures whether it
    # helps, which a unit test cannot say.


    @testset "an incoming wave IS penalized" begin
        # The converse, so the transparency test above cannot pass by the SAT
        # being identically zero for every state.
        ic = W.PlaneWaveIC(absorbing_boundary=true, absorber_Z=1.0, absorber_Ω=0.0)
        rng = Random.MersenneTwister(1234)
        biggest = 0.0
        for _ in 1:200
            inds = (rand(rng,1:6), 1, rand(rng,1:params.na3), rand(rng,1:params.na3))
            Λ, cov = bpoint(inds)
            g = sqrt(sum(abs2,Tuple(cov)))
            sx,sy,sz = cov[1]/g, cov[2]/g, cov[3]/g
            ψx,ψy,ψz = randn(rng),randn(rng),randn(rng)
            # Sign flipped relative to the outgoing state: purely incoming.
            U = W.StateVector(0.0,ψx,ψy,ψz, -(sx*ψx+sy*ψy+sz*ψz))
            S = W.SAT_inner(rad_op,ic,U,cov,params,Λ.x,0.0)
            biggest = max(biggest, maximum(abs,Tuple(S)))
        end
        @test biggest > 1.0
    end

    @testset "dissipative for arbitrary states" begin
        # Necessary but NOT sufficient -- see this testset's header. Kept
        # because a sign-correct boundary that still injects energy is a
        # different bug, which this and only this would catch.
        ic = W.PlaneWaveIC(absorbing_boundary=true, absorber_Z=1.0, absorber_Ω=0.0)
        rng = Random.MersenneTwister(2024)
        worst = -Inf
        for _ in 1:400
            inds = (rand(rng,1:6), 1, rand(rng,1:params.na3), rand(rng,1:params.na3))
            Λ, cov = bpoint(inds)
            U = W.StateVector(randn(rng),randn(rng),randn(rng),randn(rng),randn(rng))
            S = W.SAT_inner(rad_op,ic,U,cov,params,Λ.x,0.0)
            worst = max(worst, 2*(U.Ψ*S.Ψ + U.ψx*S.ψx + U.ψy*S.ψy + U.ψz*S.ψz))
        end
        @test worst <= 0
    end

    @testset "exact BC vanishes on exact data" begin
        # With ExactExcisionBC the incoming field is read from fU at the
        # boundary point, so seeding the exact solution must give SAT = 0.
        # This independently checks the POSITION plumbing: if `xi` were not the
        # true physical location of (block,1,pi,qi), fU would be sampled
        # somewhere else and the residual would not vanish.
        ic = W.PlaneWaveIC()
        @test W.excision_bc(ic) isa W.ExactExcisionBC
        worst = 0.0
        for block in 1:6, pi_ in 1:params.na3, qi in 1:params.na3
            inds = (block,1,pi_,qi)
            Λ, cov = bpoint(inds)
            xμ = Vec(0.0, Λ.x[1], Λ.x[2], Λ.x[3])
            U = W.fU(ic, xμ)
            S = W.SAT_inner(rad_op,ic,U,cov,params,Λ.x,0.0)
            worst = max(worst, maximum(abs,Tuple(S)))
        end
        @test worst < 1e-9
    end
end

# Transfer (iii): the shell's volume solution interpolated to a Cartesian point.
#
# Unlike the two SURFACE transfers, this one does not enter the energy estimate
# -- it is an injected fill, not a penalty -- so a local tensor interpolation is
# the right tool and the mortar finding must not be generalized to it. What has
# to hold is plain accuracy at the design order.
@testset "shell volume interpolation (transfer iii)" begin

    center = (0.0, 0.0, 0.0)
    R_in, R_out = 10.0, 20.0

    "Fill a shell grid with a smooth analytic field and interpolate it back."
    function interp_error(nr3, na3, deg; npts = 4000)
        params = W.Params(n=32, l=100.0, tmax=1.0, excise=false, inner_shell=true,
                          R3_in=R_in, R3_out=R_out, nr3=nr3, na3=na3)
        # Deliberately NOT a polynomial in (x,y,z): a polynomial of degree <=
        # deg would be reproduced exactly and the test could not measure order.
        f(x,y,z) = W.StateVector(sin(0.11x + 0.07y - 0.05z), cos(0.09x),
                                 sin(0.06y + 0.04z), cos(0.05z - 0.03x),
                                 sin(0.02x*y/10))
        O = Array{W.ScalarState}(undef, 6, nr3, na3, na3)
        for b in 1:6, ri in 1:nr3, i in 1:na3, j in 1:na3
            x,y,z = W.inner_shell_face_point(params,(b,ri,i,j),center)
            O[b,ri,i,j] = f(x,y,z)
        end
        rng = Random.MersenneTwister(20260929)
        worst = 0.0
        for _ in 1:npts
            # Uniform-ish in the shell, and deliberately including points very
            # close to both radial ends and to the block seams, where the
            # window is clamped one-sided.
            u = 2*rand(rng) - 1; φ = 2pi*rand(rng)
            st = sqrt(max(0.0, 1 - u^2))
            r  = R_in + (R_out - R_in)*rand(rng)
            x,y,z = r*st*cos(φ), r*st*sin(φ), r*u
            got  = W.inner_shell_interp(O, params, x, y, z, center, Val(deg))
            want = f(x,y,z)
            worst = max(worst, maximum(abs.(Tuple(got) .- Tuple(want))))
        end
        return worst
    end

    @testset "converges at the design order" begin
        ladder = [(9,9), (13,13), (17,17), (25,25), (33,33)]
        e3 = [interp_error(nr3, na3, 3) for (nr3,na3) in ladder]
        # Five resolutions, per this project's own rule -- a shorter ladder
        # lies in the flattering direction.
        @test length(e3) >= 5
        @test all(>(0), e3)
        ords = [log(e3[k]/e3[k+1])/log((ladder[k+1][1]-1)/(ladder[k][1]-1))
                for k in 1:length(e3)-1]
        @test all(o -> o > 3.2, ords)          # design order is deg+1 = 4
        @test e3[end] < e3[1]/100

        # CONTROL: degree 1 must be visibly worse and converge at ~2, so the
        # measurement above is not just reporting "small".
        e1 = [interp_error(nr3, na3, 1) for (nr3,na3) in ladder]
        o1 = [log(e1[k]/e1[k+1])/log((ladder[k+1][1]-1)/(ladder[k][1]-1))
              for k in 1:length(e1)-1]
        @test all(o -> 1.5 < o < 2.6, o1)
        @test e1[end] > 20*e3[end]
    end

    @testset "the stencil stays inside its block and stays interpolatory" begin
        # Points pushed hard against a block seam and both radial ends are the
        # case the clamped window has to handle; the map guarantees they still
        # lie inside the window, so the error must not blow up there.
        params = W.Params(n=32, l=100.0, tmax=1.0, excise=false, inner_shell=true,
                          R3_in=R_in, R3_out=R_out, nr3=13, na3=13)
        f(x,y,z) = W.StateVector(sin(0.11x+0.07y-0.05z),0,0,0,0)
        O = Array{W.ScalarState}(undef, 6, 13, 13, 13)
        for b in 1:6, ri in 1:13, i in 1:13, j in 1:13
            x,y,z = W.inner_shell_face_point(params,(b,ri,i,j),center)
            O[b,ri,i,j] = f(x,y,z)
        end
        worst = 0.0
        for b in 1:6, (ri,i,j) in ((1,1,1),(13,13,13),(1,13,1),(13,1,13),(7,1,7),(7,13,7))
            x,y,z = W.inner_shell_face_point(params,(b,ri,i,j),center)
            # Nudge off the node so this is interpolation, not a node hit.
            got = W.inner_shell_interp(O, params, 0.999x, 0.999y, 0.999z, center, Val(3))
            worst = max(worst, abs(got.ψ - f(0.999x,0.999y,0.999z).ψ))
        end
        @test worst < 1e-4

        # And a node hit reproduces that node exactly -- the Lagrange weights
        # are a partition of unity, so this catches an index-base error that a
        # smooth-error test would average away.
        x,y,z = W.inner_shell_face_point(params,(3,5,6,8),center)
        @test abs(W.inner_shell_interp(O,params,x,y,z,center,Val(3)).ψ - f(x,y,z).ψ) < 1e-12
    end
end
