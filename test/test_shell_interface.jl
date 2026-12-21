# The non-conforming SBP-SAT interface between the Cartesian cut
# surface and shell 3's outer ring, exercised END TO END through the real
# per-stage path (`total_rhs_update!`) with the real registers.
#
# `test_mortar.jl` covers the algebra and each piece in isolation. What this
# file adds is the WIRING -- that solve()'s arrays reach the right kernels in
# the right order -- and it needs a different kind of check to do that.
#
# ⚠ WHY "IT RAN AND STAYED FINITE" IS NOT A TEST HERE. Seeded with exact data
# on both sides, a coupled run and an uncoupled one differ in the 4th digit of
# the final L2 error and agree to every digit in Linf, because everything is
# near the exact solution. A wiring error -- a rotated donor, a transposed
# index pair, a stale buffer -- passes that check comfortably.
#
# What discriminates: the shell has NO other source of correct information.
# Its inner surface is an absorber and its outer surface is this interface, so
# if the interface delivers the wrong data the shell is wrong by O(1). The
# measurement below is therefore the donor itself, against the analytic field
# at the ring nodes, with a deliberately rotated donor as the control.

using Test, Random, Wavezone

const W = Wavezone

"""A coupled cube+shell configuration, seeded with exact plane-wave data on
both sides, built the way `solve()` builds it."""
function coupled_fixture(; n=49, l=100.0, R_in=12.0)
    alg = W.RK53(); op = W.Asymmetric(W.DP52()); wop = W.WaveOperator(op)
    h = l/(n-1)
    g  = W.inner_shell_geometry(op, R_in, l/2 - 11*h, h)
    ic = W.PlaneWaveIC(shell_interface=true)
    # `nr` is deliberately at the operator minimum rather than its `n` default:
    # shell 1 plays no part in this measurement, but it must be REAL, and a
    # full-size one would triple the test's cost for nothing. See the warning
    # below the geometry fill.
    params = W.Params(n=n, l=l, tmax=1.0, CFL=0.3, excise=true, r_exc=g.R_out,
                      R_orbit=0.0, outer_layers=false, inner_shell=true, nr=9,
                      R3_in=R_in, R3_out=g.R_out, nr3=g.nr3, na3=g.na3)
    Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar,Ws3 = W.CPU_allocations(alg,params)
    for R in (Us...,Os...,Os2...,Os3...), i in eachindex(R)
        R[i] = W.StateVector(0,0,0,0,0)
    end
    center = (0.0,0.0,0.0)

    # The level set, written exactly as `Φ_update!` writes it -- the cut set
    # the mortar enumerates must be the cut set the RHS sees.
    for zi in 1:n, yi in 1:n, xi in 1:n
        xs = W.ThreeVector(W.coord((xi,yi,zi),h,l))
        φ  = W.φ_of(ic,xs,0.0,params)
        gg = W.normalized_level_set(ic) ?
             max(W.level_set_grad_mag(ic,xs,0.0,params), 1/8) : 1.0
        Φ[xi,yi,zi] = φ/(gg*h)
    end

    for block in 1:6, ri in 1:params.nr3, pi_ in 1:params.na3, qi in 1:params.na3
        inds = (block,ri,pi_,qi)
        x,y,z = W.inner_shell_face_point(params,inds,center)
        Λxyz  = W.outer_Jacobian3(params,W.Tensorial.Vec(0.0,x,y,z),inds,center)
        geom3.Λ[inds...] = Λxyz
        geom3.Λi[inds...], geom3.SqrtDetMetric[inds...] = W.outer_geometry(Λxyz)
        Os3[1][inds...] = W.fU(ic, W.Tensorial.Vec(0.0,x,y,z))
    end
    for zi in 1:n, yi in 1:n, xi in 1:n
        Us[1][xi,yi,zi] = W.fU(ic, W.Tensorial.Vec(0.0, W.coord((xi,yi,zi),h,l)...))
    end

    # ⚠ SHELL 1'S GEOMETRY MUST BE BUILT, even though this file is about shell
    # 3. `total_rhs_update!` runs `inner_face_sync!`, which reads `Λgeom.Λ` to
    # couple the cube to shell 1 -- and `CPU_allocations` hands back `undef`.
    # Leaving it unfilled made the finiteness assertions below rest on
    # UNINITIALIZED MEMORY: they passed, but only because fresh pages happened
    # to read as zero. The same omission in a longer-running harness produced
    # NaN after 80 steps. Fresh-vs-recycled allocator pages is exactly the
    # nondeterminism the state-hash gate had to be taught about.
    for block in 1:6, ri in 1:params.nr, pi_ in 1:n, qi in 1:n
        inds = (block,ri,pi_,qi)
        x,y,z = W.cube_to_sphere_face_point(params,inds)
        Λxyz  = W.outer_Jacobian(params,W.Tensorial.Vec(0.0,x,y,z),inds)
        geom.Λ[inds...] = Λxyz
        geom.Λi[inds...], geom.SqrtDetMetric[inds...] = W.outer_geometry(Λxyz)
        Os[1][inds...] = W.seed_fU(ic, W.Tensorial.Vec(0.0,x,y,z))
    end

    m = W.mortar_setup(wop.inner, wop.outer, params, Φ, geom3.Λ, center)
    # As solve() does: the A-side per-crossing penalty rescaling.
    W.upload_mortar_tau!((m,), Ubar, nothing)
    shells = (s1=(O=Os,  g=geom),
              s2=(O=Os2, g=geom2),
              s3=(O=Os3, g=geom3, donor=Ubar, mortar=m, W=Ws3),
              s4=(O=Os3, g=geom3, donor=Ubar, mortar=m, W=Ws3))
    return (; op, wop, ic, params, Us, Φ, Os, Os3, geom, geom3, shells, m, center, h, g)
end

@testset "shell interface: end to end" begin

    f = coupled_fixture()

    @testset "the configuration is the one intended" begin
        @test f.params.inner_shell && f.params.excise
        @test W.excision_bc(f.ic) isa W.InterfaceExcisionBC
        # The SHELL's own inner surface must NOT inherit the interface
        # condition -- it has no donor. For PlaneWaveIC it takes the IC's own
        # excision condition (transparent here), NOT the generic absorber
        # fallback: an absorber at R3_in would eat the plane wave and make
        # `final_L2_error` a scattered amplitude rather than an error.
        @test !(W.inner_shell_bc(f.ic) isa W.InterfaceExcisionBC)
        @test W.inner_shell_bc(f.ic) isa W.ExactExcisionBC
        @test W.inner_shell_bc(W.PlaneWaveIC(shell_interface=true,
                                             absorbing_boundary=true)) isa W.AbsorbingExcisionBC
        @test f.m.nA > 2000 && f.m.nB == 6*f.params.na3^2
        @test f.g.cfl_penalty < f.params.max_cfl_penalty
    end

    W.total_rhs_update!(f.wop, W.VacuumWave(), f.ic, f.Us, f.shells,
                        f.Φ, f.params, 0.0)

    ring = W.mortar_ring_points(f.op, f.params, f.geom3.Λ, f.center)
    Gd   = W.mortar_matrix(f.m.Gd)
    exact(p) = W.fU(f.ic, W.Tensorial.Vec(0.0,p.x,p.y,p.z)).ψ

    @testset "the donor reaches the ring, at the right node" begin
        err = maximum(abs(Gd[r,1] - exact(p)) for (r,p) in enumerate(ring))
        scale = maximum(abs(exact(p)) for p in ring)
        @test scale > 0.9                       # the field is not small
        @test err < 1e-3

        # CONTROL. Transposing the ring's index pair permutes the donor around
        # the sphere without changing its norm -- no energy argument and no
        # finiteness check would notice, and it is precisely the error
        # `mortar_ring_row` exists to avoid. Measured ~2.0 against ~4e-4.
        na3 = f.params.na3
        rot = maximum(abs(Gd[W.mortar_ring_row(p.block,p.qii,p.pii,na3),1] - exact(p))
                      for p in ring)
        @test rot > 100*err
    end

    @testset "the shell's RHS is finite everywhere" begin
        @test all(U -> all(isfinite, Tuple(U)), f.Os3[end])
        @test all(U -> all(isfinite, Tuple(U)), f.Us[end])
        # Non-vacuous: something actually happened.
        @test maximum(maximum(abs, Tuple(U)) for U in f.Os3[end]) > 1e-6
    end

    @testset "the donor array is written where SAT_line reads" begin
        # Every mapped slot must now hold a transferred state; a slot left at
        # zero is a crossing whose penalty silently relaxes toward nothing.
        Ubar = f.shells.s3.donor
        nz = 0; tot = 0
        for a in 1:3, k in eachindex(f.m.map.rows[a])
            tot += 1
            Ubar.U[a][f.m.map.lin[a][k]] == W.StateVector(0,0,0,0,0) || (nz += 1)
        end
        @test tot == f.m.nA
        @test nz == tot
    end

    @testset "the A-side tau rescaling is in place and confined to crossings" begin
        # The moment fit moves `W_A` off the pairing SAT_line's boundary term
        # lives in; `tau_ratio` is `w_fit/w_nat` and restores it. Unlike the
        # shell side it cannot be hoisted out of the call -- the two crossings
        # of a line carry different ratios -- so it rides in the donor arrays'
        # own shape.
        tau = f.shells.s3.donor.tau
        mapped = Set{Tuple{Int,Int}}()
        perturbed = 0
        for a in 1:3, k in eachindex(f.m.map.rows[a])
            i = Int(f.m.map.lin[a][k])
            push!(mapped, (a,i))
            tau[a][i] == 1.0 || (perturbed += 1)
        end
        # The fit is a real correction, not a no-op...
        @test perturbed > 0.9*f.m.nA
        # ...and stays well clear of the stability floor (tau_min ~ 0.3-0.4).
        # Expressed against MORTAR_TAU_FLOOR: under `:auto` the correction is
        # shared between the two sides, so the A-side ratio is lower than when
        # the ring absorbed all of it, and a literal 0.8 would be pinning an
        # artifact of the old target rather than a stability requirement.
        @test minimum(f.m.ops.tau_ratio) > 2*W.MORTAR_TAU_FLOOR
        @test maximum(f.m.ops.tau_ratio) < 1.5
        # ...and every slot with no crossing is untouched, so a run without a
        # fitted mortar is bit-identically unaffected.
        untouched = 0
        for a in 1:3, i in eachindex(tau[a])
            (a,i) in mapped && continue
            tau[a][i] == 1.0 && (untouched += 1)
        end
        @test untouched == 3*length(tau[1]) - f.m.nA
    end
end

@testset "shell interface: the configurations that must be refused" begin
    op = W.Asymmetric(W.DP52())
    base = (; n=49, l=100.0, tmax=1.0, CFL=0.3, R_orbit=0.0,
              R3_in=12.0, R3_out=27.0, nr3=9, na3=9)

    # The interface's other side IS the Cartesian cut surface.
    @test_throws Exception W.inner_shell_safety_checks(
        W.PlaneWaveIC(), W.Params(; base..., excise=false, inner_shell=true), op)

    # And the interface BC without a shell has no donor at all: Ubar stays
    # zero and the surface imposes a vanishing incoming characteristic, which
    # is stable, bounded, and wrong.
    @test_throws Exception W.inner_shell_safety_checks(
        W.PlaneWaveIC(shell_interface=true),
        W.Params(; base..., excise=true, inner_shell=false), op)

    # The pairing that IS allowed still passes.
    @test W.inner_shell_safety_checks(
        W.PlaneWaveIC(shell_interface=true),
        W.Params(; base..., excise=true, inner_shell=true), op) === nothing
end

@testset "transfer (iii): the shell feeds the excised interior" begin
    # ShellInterior is the point of the whole design -- with ExactInterior the
    # cube never needs the shell, so a ladder measured there tests the SAT and
    # not the method. These check the fill is WIRED and CONFINED, and that the
    # deep interior (which lies outside the shell entirely) is excluded.

    @testset "the configurations that must be refused" begin
        op = W.Asymmetric(W.DP52())
        base = (; n=49, l=100.0, tmax=1.0, CFL=0.3, R_orbit=0.0,
                  R3_in=12.0, R3_out=27.0, nr3=9, na3=9)
        # No shell, nothing to interpolate from.
        @test_throws Exception W.inner_shell_safety_checks(
            W.PlaneWaveIC(shell_interior=true),
            W.Params(; base..., excise=true, inner_shell=false), op)
        # A shell thinner than the fill band would make transfer (iii)
        # EXTRAPOLATE past R3_in -- the one thing the interpolation must not do.
        thin = W.Params(; base..., excise=true, inner_shell=true,
                        R3_in=26.5, R3_out=27.0)
        @test_throws Exception W.inner_shell_safety_checks(
            W.PlaneWaveIC(shell_interior=true), thin, op)
        # The same geometry is fine when the interior is NOT taken from the
        # shell -- so the assert is about transfer (iii), not about geometry.
        @test W.inner_shell_safety_checks(W.PlaneWaveIC(), thin, op) === nothing
    end

    @testset "the fill is the shell's data, and only in the band" begin
        f = coupled_fixture()
        ic3 = W.PlaneWaveIC(shell_interface=true, shell_interior=true)
        @test W.interior_fill(ic3) isa W.ShellInterior
        n, h, l = f.params.n, f.params.h, f.params.l
        op = f.op
        floor_ = W.fill_floor(op)

        # Interpolating the shell (seeded exact) at a band point must reproduce
        # the exact field to the interpolation's own accuracy -- this is the
        # quantity `excised_state(::ShellInterior, ...)` returns.
        # ⚠ THE CUT IS GEOMETRIC NOW, not `fill_floor`. The fill covers
        # everything the SHELL covers, down to `R3_in`, and returns Zero only
        # inside that -- where the interpolation window would clamp and
        # extrapolate past its own nodes.
        #
        # The old half-cell `fill_floor` split was INHERITED from
        # `ExtrapolatedInterior` and cost the entire convergence order on the
        # moving binary: with exact state AND rate and the deep region zeroed,
        # order 0.662; with it filled, 2.906 and bit-identical to
        # `ExactInterior` on all five rungs.
        worst = 0.0; nband = 0; ndeep = 0; nrecovered = 0
        for zi in 1:n, yi in 1:n, xi in 1:n
            φ = f.Φ[xi,yi,zi]
            φ <= 0 || continue
            x,y,z = W.coord((xi,yi,zi),h,l)
            # `O34`/`centers` are 2-TUPLES since the two-sphere geometry: with
            # one body both entries are shell 3 and `fill_shell` returns the
            # first without comparing distances.
            got = W.excised_state(W.ShellInterior(), op, ic3, f.Us[1], f.Φ, φ,
                                  f.params, (xi,yi,zi), 0.0,
                                  (f.Os3[1], f.Os3[1]), (f.center, f.center))
            r = sqrt((x-f.center[1])^2 + (y-f.center[2])^2 + (z-f.center[3])^2)
            if r < f.params.R3_in
                # No shell data here, so the fill must return exactly Zero
                # rather than an extrapolated guess.
                @test got == W.StateVector(0,0,0,0,0)
                ndeep += 1
            else
                want = W.fU(ic3, W.Tensorial.Vec(0.0,x,y,z))
                worst = max(worst, abs(got.ψ - want.ψ))
                nband += 1
                # Points the OLD floor would have zeroed and that are now
                # filled. Counted separately because the branch tallies below
                # would still pass if someone reinstated the half-cell floor --
                # this is the clause that would not.
                φ < floor_ && got != W.StateVector(0,0,0,0,0) && (nrecovered += 1)
            end
        end
        @test nband > 100 && ndeep > 100        # both branches are exercised
        @test nrecovered > 100                  # and the deep region IS filled

        # ⚠ THIS MAX-NORM BAND ERROR IS NOT THE SOLUTION ERROR, and asserting a
        # tight bound on it was a category error this file previously made. The
        # band lies at `φ <= 0`, which `final_L2_error` EXPLICITLY EXCLUDES, so
        # the fill reaches the measured solution only through its influence on
        # the evolution near the surface. The old bound (1e-3) was calibrated to
        # degree 7's constant at this one geometry and would reject the derived
        # degree outright -- degree 2 measures 1.57e-2 here while matching the
        # exact-fill ladder to 0.02% in cube L2 and to three decimals in ORDER.
        #
        # The ORDER is what matters and it is measured where order can be
        # measured -- a five-rung ladder, not a single fixture. This bound only catches a fill that is
        # grossly wrong.
        @test worst < 3e-2

        # What DOES have teeth at one resolution: the interpolant must converge
        # in DEGREE. A fill that ignored the shell, or read it at the wrong
        # place, would not improve monotonically as the stencil widens.
        byd = map((1,2,3,5,7)) do deg
            w = 0.0
            for zi in 1:n, yi in 1:n, xi in 1:n
                φ = f.Φ[xi,yi,zi]
                (φ <= 0 && φ >= floor_) || continue
                x,y,z = W.coord((xi,yi,zi),h,l)
                g = W.inner_shell_interp(f.Os3[1],f.params,x,y,z,f.center,Val(deg))
                w = max(w, abs(g.ψ - W.fU(ic3, W.Tensorial.Vec(0.0,x,y,z)).ψ))
            end
            w
        end
        @test issorted(byd; rev=true)        # strictly improving with degree
        @test byd[1] > 20*byd[end]           # and by a wide margin, not noise
        # The production degree is DERIVED, not chosen from this table: higher
        # degrees have smaller constants here and still buy nothing in the
        # solution's order, which is exactly why the constant is the wrong
        # thing to tune against.
        @test W.fill_degree(f.op) == W.boundary_order(f.op)
    end
end

@testset "solve() runs the shell path end to end" begin
    # ⚠ THIS EXISTS BECAUSE NOTHING ELSE COVERS IT. Every other shell test
    # builds `Params` directly and calls the pieces; none goes through
    # `solve()`. So the whole of solve()'s shell block -- the geometry setup
    # loop, the mortar construction, the GPU staging selection, the CFL bound,
    # the error launch -- had NO test at all, and a CPU-only `UndefVarError`
    # (host-staging names hoisted out of their `if USE_GPU` branch) got through
    # a green 37906-assertion suite untouched.
    #
    # Deliberately tiny: two steps is enough to exercise construction, one
    # stage of every launch, and the final error reduction. It is the PATH this
    # covers, not the accuracy.
    op = W.Asymmetric(W.DP52())
    L  = 100.0
    n  = 61
    h  = L/(n-1)
    g  = W.inner_shell_geometry(op, 10.305, 0.1087*L, h)

    # R3_in must leave the shell thicker than the cube's closure reach, or the
    # band cells deepest in take Zero instead of shell data --
    # `inner_shell_safety_checks` asserts it. DERIVED here, not a constant: the
    # reach is `max_boundary_width(op)*h`, so at these deliberately coarse test
    # resolutions it is physically large and R3_in has to sit well in.
    rin_for(rout) = rout - W.max_boundary_width(op)*h - 0.1

    @testset "one sphere" begin
        r = W.solve(W.WaveProblem(W.PlaneWaveIC(shell_interface=true, shell_interior=true);
                                  l=L, tmax=2.0, Rout=150.0), op, W.RK53();
                    n=n, CFL=0.3, excise=true, r_exc=g.R_out, R_orbit=0.0,
                    outer_layers=false, save=false,
                    inner_shell=true, R3_in=rin_for(g.R_out), R3_out=g.R_out,
                    nr3=g.nr3, na3=max(g.na3,11), max_cfl_penalty=99.0, shell_glue=:mortar)
        @test isfinite(r.final_L2_error) && r.final_L2_error > 0
        @test isfinite(r.shell3_L2_error) && r.shell3_L2_error > 0
        # Not vacuous: an unevolved shell would sit at its seeded exact data and
        # report an error of exactly zero, which is the shape of the bug where
        # `Os4` was never integrated.
        @test r.final_L2_error < 1e-1
    end

    @testset "two spheres, two shells" begin
        # The two-body path: a second shell, a second mortar, 4 donor slots per
        # line, and the body-selected fill. `n_shells`/`n_crossings` are derived
        # from the IC, so this also checks that derivation reaches Params.
        r = W.solve(W.WaveProblem(W.PlaneWaveIC(two_spheres=true, shell_interface=true,
                                                shell_interior=true);
                                  l=L, tmax=2.0, Rout=150.0), op, W.RK53();
                    n=n, CFL=0.3, excise=true, r_exc=9.5, R_orbit=16.667,
                    ω=0.0, outer_layers=false, save=false,
                    inner_shell=true, R3_in=rin_for(9.5), R3_out=9.5,
                    nr3=9, na3=11, max_cfl_penalty=99.0, shell_glue=:mortar)
        @test isfinite(r.final_L2_error) && r.final_L2_error > 0
        @test isfinite(r.shell3_L2_error) && r.shell3_L2_error > 0
        @test r.final_L2_error < 1e-1
    end

    @testset "shell_exact_outer: the isolated-shell regression harness" begin
        # `shell_exact_outer` imposes the IC's own exact condition at shell 3's
        # OUTER surface instead of the mortar, making the shell well-posed ON
        # ITS OWN. Production never sets it; it is retained so a regression in
        # the shell's bulk, shift term or inner absorber can be separated from
        # one in the TRANSFER.
        #
        # ⚠ IT EXISTS ONLY IF SOMETHING RUNS IT. Nothing did until this test:
        # the same shape as `scripts/profile_gpu.jl`, which sat calling
        # `total_rhs_update!` with 8 arguments when only 10- and 11-arg methods
        # existed, because no test invoked it. This asserts the plumbing, not
        # the accuracy -- the order-3.23 result it was built for needs a ladder.
        r = W.solve(W.WaveProblem(W.PlaneWaveIC(shell_interface=false);
                                  l=L, tmax=2.0, Rout=150.0), op, W.RK53();
                    n=n, CFL=0.3, excise=true, r_exc=g.R_out, R_orbit=0.0,
                    outer_layers=false, save=false,
                    inner_shell=true, shell_exact_outer=true,
                    R3_in=rin_for(g.R_out), R3_out=g.R_out,
                    nr3=g.nr3, na3=max(g.na3,11), max_cfl_penalty=99.0)
        @test isfinite(r.final_L2_error) && r.final_L2_error > 0
        @test isfinite(r.shell3_L2_error) && r.shell3_L2_error > 0
        # Non-vacuous: a shell that was never integrated would sit at its seeded
        # exact data and report exactly zero, which is the shape the `Os4` bug
        # had. And the run must stay bounded, or "it completed" means nothing.
        @test r.shell3_L2_error < 1e-1
    end
end
