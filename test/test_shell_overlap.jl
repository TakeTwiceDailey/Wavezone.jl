# The overset (overlapping-grid) cube/shell coupling, `shell_glue=:overlap`
# (src/domain/overlap.jl). The cube's sphere sits
# `shell_gap` cells inside the shell; each side interpolates the other's volume.
#
# As in test_shell_interface.jl, "it ran and stayed finite" cannot validate the
# wiring: with exact data on both sides every path is near the exact solution.
# So each transfer is measured against the analytic field at the place it is
# delivered, each with a control that moves the data to the wrong place, and
# the ring's coupling is shown to respond to the cube and to nothing else.

using Test, Wavezone

const WO = Wavezone

"""A cube+shell configuration coupled by overlapping grids, seeded with exact
plane-wave data on both sides, built the way `solve()` builds it."""
function overlap_fixture(; n=61, l=100.0, R_in=8.0, gap=4)
    alg = WO.RK53(); op = WO.Asymmetric(WO.DP52()); wop = WO.WaveOperator(op)
    h = l/(n-1)
    R_out = R_in + 8h + 0.1          # gap*h above r_exc, plus the closures' reach below it
    r = R_out - gap*h
    ic = WO.PlaneWaveIC(shell_interface=true, shell_interior=true)
    params = WO.Params(n=n, l=l, tmax=1.0, CFL=0.3, excise=true, r_exc=r,
                       R_orbit=0.0, outer_layers=false, inner_shell=true, nr=9,
                       R3_in=R_in, R3_out=R_out, nr3=11, na3=13, shell_overlap=true)
    Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar,Ws3 = WO.CPU_allocations(alg,params)
    for R in (Us...,Os...,Os2...,Os3...), i in eachindex(R)
        R[i] = WO.StateVector(0,0,0,0,0)
    end
    center = (0.0,0.0,0.0)
    for zi in 1:n, yi in 1:n, xi in 1:n
        xs = WO.ThreeVector(WO.coord((xi,yi,zi),h,l))
        φ  = WO.φ_of(ic,xs,0.0,params)
        gg = WO.normalized_level_set(ic) ? max(WO.level_set_grad_mag(ic,xs,0.0,params), 1/8) : 1.0
        Φ[xi,yi,zi] = φ/(gg*h)
    end
    for block in 1:6, ri in 1:params.nr3, pi_ in 1:params.na3, qi in 1:params.na3
        inds = (block,ri,pi_,qi)
        x,y,z = WO.inner_shell_face_point(params,inds,center)
        Λxyz  = WO.outer_Jacobian3(params,WO.Tensorial.Vec(0.0,x,y,z),inds,center)
        geom3.Λ[inds...] = Λxyz
        geom3.Λi[inds...], geom3.SqrtDetMetric[inds...] = WO.outer_geometry(Λxyz)
        Os3[1][inds...] = WO.fU(ic, WO.Tensorial.Vec(0.0,x,y,z))
    end
    for zi in 1:n, yi in 1:n, xi in 1:n
        Us[1][xi,yi,zi] = WO.fU(ic, WO.Tensorial.Vec(0.0, WO.coord((xi,yi,zi),h,l)...))
    end
    for block in 1:6, ri in 1:params.nr, pi_ in 1:n, qi in 1:n
        inds = (block,ri,pi_,qi)
        x,y,z = WO.cube_to_sphere_face_point(params,inds)
        Λxyz  = WO.outer_Jacobian(params,WO.Tensorial.Vec(0.0,x,y,z),inds)
        geom.Λ[inds...] = Λxyz
        geom.Λi[inds...], geom.SqrtDetMetric[inds...] = WO.outer_geometry(Λxyz)
        Os[1][inds...] = WO.seed_fU(ic, WO.Tensorial.Vec(0.0,x,y,z))
    end
    shells = (s1=(O=Os,  g=geom), s2=(O=Os2, g=geom2),
              s3=(O=Os3, g=geom3, donor=Ubar, mortar=nothing, W=Ws3),
              s4=(O=Os3, g=geom3, donor=Ubar, mortar=nothing, W=Ws3))
    return (; op, wop, ic, params, Us, Φ, Os, Os3, geom3, shells, Ubar, h, l, r, R_in, R_out)
end

@testset "overset cube/shell coupling" begin

    f = overlap_fixture()
    exact(x,y,z) = WO.fU(f.ic, WO.Tensorial.Vec(0.0,x,y,z))

    @testset "geometry" begin
        @test f.R_in < f.r < f.R_out
        @test WO.overlap_safety_checks(f.params, f.op) === nothing
    end

    @testset "collar depth is the cube's read depth, not the closure width" begin
        # |alpha_min| + 1 cells (endpoint offset, plus one cell of surface motion per step).
        for (op, amin) in ((WO.DP52(), 1//2), (WO.DP73(), 3//5), (WO.DP94(), 2//3))
            @test WO.cube_read_depth(WO.Asymmetric(op)) ≈ amin + 1
            @test WO.cube_read_depth(WO.Asymmetric(op)) < WO.max_boundary_width(WO.Asymmetric(op))   # what the change buys
        end
        # The assert sits exactly at the derived depth: a collar of 1.55h below the cube's
        # sphere passes, 1.45h is refused (DP52, depth 1.5). The first was refused before the
        # change (bw = 4), so this is the configuration the change makes possible.
        op = WO.Asymmetric(WO.DP52()); n = 61; l = 100.0; h = l/(n-1); R_in = 8.0
        mk(d) = WO.Params(n=n, l=l, tmax=1.0, CFL=0.3, excise=true, r_exc=R_in + d*h,
                          R_orbit=0.0, outer_layers=false, inner_shell=true, nr=9,
                          R3_in=R_in, R3_out=R_in + (d + 4)*h, nr3=11, na3=13, shell_overlap=true)
        @test WO.overlap_safety_checks(mk(1.55), op) === nothing
        @test_throws Exception WO.overlap_safety_checks(mk(1.45), op)
    end

    @testset "cube interpolation" begin
        # Exact on the degree-5 tensor polynomials, to roundoff.
        n, h, l = f.params.n, f.h, f.l
        P(x,y,z) = 1 + x - 2y^3/1e3 + (x*y*z)/1e3 + z^5/1e8 + (x^2*y^3)/1e5
        U = WO.CPUCellArray{Float64}(undef,n,n,n)
        for zi in 1:n, yi in 1:n, xi in 1:n
            U[xi,yi,zi] = P(WO.coord((xi,yi,zi),h,l)...)
        end
        pts = [(13.3,-7.1,2.9),(-20.2,15.5,-0.4),(0.37,0.0,-31.0)]
        @test maximum(abs(WO.cube_interp(U,f.params,p...,Val(5)) - P(p...)) for p in pts) < 1e-10
        # The plane-wave state at the ring nodes, through the production call (outward
        # window, overlap_degree = b = 2 for DP52): it converges at the interpolation
        # order deg+1 between n = 61 and 121 (measured 2.75 for deg 2, 2026-11-18;
        # 2.9e-4 -> 4.6e-5 relative). A fixed tolerance would only fit one degree.
        deg = WO.overlap_degree(f.op)
        function ringerr(g)
            ex(x,y,z) = WO.fU(g.ic, WO.Tensorial.Vec(0.0,x,y,z))
            err = 0.0; scale = 0.0
            for block in 1:6, pi_ in 1:g.params.na3, qi in 1:g.params.na3
                x = g.geom3.Λ[block,g.params.nr3,pi_,qi].x
                Ui = WO.cube_interp(g.Us[1],g.params,x[1],x[2],x[3],
                                    WO.RING_WINDOW == "outward" ? x : nothing, Val(deg))
                Ue = ex(x...)
                err = max(err, maximum(abs, Tuple(Ui) .- Tuple(Ue))); scale = max(scale, abs(Ue.ψ))
            end
            err, scale
        end
        e1, scale = ringerr(f); e2, _ = ringerr(overlap_fixture(n=121))
        @test scale > 0.5
        @test e1 < 1e-3*scale
        @test log2(e1/e2) > deg + 1 - 0.5
    end

    @testset "outward ring window reads only active cube points" begin
        # One-sided windows are still exact on the degree-deg tensor polynomials,
        # on either side of the point.
        n, h, l = f.params.n, f.h, f.l
        P(x,y,z) = 1 + x - 2y^3/1e3 + (x*y*z)/1e3 + z^5/1e8 + (x^2*y^3)/1e5
        Up = WO.CPUCellArray{Float64}(undef,n,n,n)
        for zi in 1:n, yi in 1:n, xi in 1:n
            Up[xi,yi,zi] = P(WO.coord((xi,yi,zi),h,l)...)
        end
        for p in ((13.3,-7.1,2.9),(-20.2,15.5,-0.4)), side in ((1.,1.,1.),(-1.,1.,-1.),(-1.,-1.,-1.))
            @test abs(WO.cube_interp(Up,f.params,p...,side,Val(5)) - P(p...)) < 1e-10
        end
        # Poison every inactive cube point (Φ ≤ 0: the cut and the band the shell
        # fills). The ring's outward-window values must not move at all. The control
        # is the centered degree-5 window at this 4h gap, which reaches √3·3h ≈ 5.2h
        # toward the body and so MUST see the poison: the test can fail.
        Upois = copy(f.Us[1])
        for i in eachindex(Upois)
            f.Φ[i] <= 0 && (Upois[i] = WO.StateVector(1e6,1e6,1e6,1e6,1e6))
        end
        dout = 0.0; dctl = 0.0
        for block in 1:6, pi_ in 1:f.params.na3, qi in 1:f.params.na3
            pt = f.geom3.Λ[block,f.params.nr3,pi_,qi]; x = pt.x
            cov = WO.interface_boundary_covector(pt, Val(:radial), 1)    # the side shell_overlap_update! passes
            for deg in (2, 3, 4, 5)
                a = WO.cube_interp(f.Us[1],f.params,x[1],x[2],x[3],cov,Val(deg))
                b = WO.cube_interp(Upois,f.params,x[1],x[2],x[3],cov,Val(deg))
                dout = max(dout, maximum(abs, Tuple(a) .- Tuple(b)))
            end
            a = WO.cube_interp(f.Us[1],f.params,x[1],x[2],x[3],Val(5))
            b = WO.cube_interp(Upois,f.params,x[1],x[2],x[3],Val(5))
            dctl = max(dctl, maximum(abs, Tuple(a) .- Tuple(b)))
        end
        @test dout == 0
        @test dctl > 1        # the centered control reads the poisoned band
        # The geometry rule that guarantees it: R3_out - √3h > r_exc. Gap 1.8h passes, 1.7h is refused.
        op = WO.Asymmetric(WO.DP52()); n2 = 61; l2 = 100.0; h2 = l2/(n2-1); R_in = 8.0
        mkg(g) = WO.Params(n=n2, l=l2, tmax=1.0, CFL=0.3, excise=true, r_exc=R_in + 2*h2,
                           R_orbit=0.0, outer_layers=false, inner_shell=true, nr=9,
                           R3_in=R_in, R3_out=R_in + (2 + g)*h2, nr3=11, na3=13, shell_overlap=true)
        if WO.RING_WINDOW == "outward"
            @test WO.overlap_safety_checks(mkg(1.8), op) === nothing
            @test_throws Exception WO.overlap_safety_checks(mkg(1.7), op)
        end
    end

    @testset "even-degree windows center on the nearest node" begin
        # Exactness is unchanged (any deg+1 distinct nodes); what changes is where the
        # window sits. A degree-2 window is centered on the nearest node, so the point
        # is never more than half a cell from its middle node.
        e = WO.window_lo_expr(:f, 2)
        g = eval(:(f -> $e))
        if WO.EVEN_WINDOW == "nearest"
            @test Base.invokelatest(g, 10.7) == 10     # round(10.7) - 1 = 10: nodes 10,11,12, center 11
            @test Base.invokelatest(g, 10.3) == 9      # round(10.3) - 1 =  9: nodes  9,10,11, center 10
        end
        @test Base.invokelatest(eval(:(f -> $(WO.window_lo_expr(:f, 3)))), 10.3) == 9   # odd: floor - 1
    end

    @testset "shell -> cube: the donor at every crossing" begin
        WO.launch_overlap_donor_fill!(f.op, f.Ubar, f.Φ, (f.Os3[1],f.Os3[1]),
                                      ((0.0,0.0,0.0),(0.0,0.0,0.0)), f.params, 0.0, WO.OneSphere())
        # Each x-line's crossings, located analytically (independently of the
        # code's root finder): slot 1 is the lower, slot 2 the upper.
        n, h, l, r = f.params.n, f.h, f.l, f.r
        Dx = f.Ubar.U[1]
        err = 0.0; swapped = 0.0; scale = 0.0; lines = 0
        for zi in 1:n, yi in 1:n
            y = (yi-1)*h - l/2; z = (zi-1)*h - l/2
            d2 = r^2 - y^2 - z^2
            d2 > (2h)^2 || continue                  # chords of at least 4h: well-separated crossings
            lines += 1
            s = sqrt(d2)
            lo, hi = exact(-s,y,z), exact(s,y,z)
            err = max(err, abs(Dx[1,yi,zi].ψ - lo.ψ), abs(Dx[2,yi,zi].ψ - hi.ψ))
            swapped = max(swapped, abs(Dx[1,yi,zi].ψ - hi.ψ))
            scale = max(scale, abs(lo.ψ))
        end
        println("overlap donors: $lines x-lines, max error $err, swapped-slot control $swapped")
        @test lines > 50
        @test scale > 0.5
        @test err < 2e-3*scale                       # root finding + shell interpolation
        @test swapped > 50*err                       # CONTROL: the other crossing
    end

    @testset "cube -> shell: the ring responds to the cube, and only the ring" begin
        rate(Us1) = begin
            copy!(f.Us[1].data, Us1.data)
            for i in eachindex(f.Os3[end]); f.Os3[end][i] = WO.StateVector(0,0,0,0,0); end
            WO.total_rhs_update!(f.wop, WO.VacuumWave(), f.ic, f.Us, f.shells, f.Φ, f.params, 0.0)
            copy(f.Os3[end])
        end
        U0 = copy(f.Us[1])
        R0 = rate(U0)
        @test all(U -> all(isfinite, Tuple(U)), R0)
        # Perturb the cube's Ψ by a constant: only the ring's penalty sees it.
        Up = copy(U0)
        for i in eachindex(Up); Up[i] = Up[i] + WO.StateVector(0,0,0,0,1e-3); end
        R1 = rate(Up)
        nr3 = f.params.nr3
        dring = maximum(abs(R1[b,nr3,p,q].ψ - R0[b,nr3,p,q].ψ) + abs(R1[b,nr3,p,q].Ψ - R0[b,nr3,p,q].Ψ)
                        for b in 1:6, p in 1:f.params.na3, q in 1:f.params.na3)
        dinner = maximum(maximum(abs, Tuple(R1[b,ri,p,q]) .- Tuple(R0[b,ri,p,q]))
                         for b in 1:6, ri in 1:nr3-1, p in 1:f.params.na3, q in 1:f.params.na3)
        @test dring > 1e-5
        @test dinner == 0
        copy!(f.Us[1].data, U0.data)
    end

    op = WO.Asymmetric(WO.DP52()); L = 100.0; n = 61; h = L/(n-1)
    R3o = 18.0; R3i = R3o - 8h - 0.1
    run(glue; kw...) = WO.solve(WO.WaveProblem(WO.PlaneWaveIC(shell_interface=true, shell_interior=true);
                                              l=L, tmax=2.0, Rout=150.0), op, WO.RK53();
                                n=n, CFL=0.3, excise=true, R_orbit=0.0, outer_layers=false, save=false,
                                inner_shell=true, R3_in=R3i, R3_out=R3o, nr3=11, na3=11,
                                max_cfl_penalty=99.0, shell_glue=glue, kw...)
    refusal(f) = try f(); "" catch err sprint(showerror,err) end

    @testset "solve() runs the overset coupling" begin
        ro = run(:overlap)
        rm = run(:mortar; r_exc=R3o)
        println("overset vs mortar (same shell), cube L2: ", ro.final_L2_error, " vs ", rm.final_L2_error)
        @test isfinite(ro.final_L2_error) && 0 < ro.final_L2_error < 1e-3
        @test isfinite(ro.shell3_L2_error) && 0 < ro.shell3_L2_error < 1e-2
        @test ro.final_L2_error < 2*rm.final_L2_error
    end

    @testset "the overset coupling is the default glue" begin
        @test run(nothing).final_L2_error == run(:overlap).final_L2_error
    end

    @testset "refusals" begin
        @test occursin("do not pass r_exc", refusal(() -> run(:overlap; r_exc=12.0)))
        @test occursin("must be :mortar or :overlap", refusal(() -> run(:chimera)))
        @test occursin("increase shell_gap", refusal(() -> run(:overlap; shell_gap=1)))
        # gap 7 leaves 1.06h of shell below the cube's sphere, under cube_read_depth = 1.5h.
        # (Gap 6 leaves 2.06h: refused under the old closure-width rule, bw = 4, accepted now.)
        @test occursin("below the shell's R3_in", refusal(() -> run(:overlap; shell_gap=7)))
        @test isfinite(run(:overlap; shell_gap=6).final_L2_error)
        @test occursin("needs inner_shell=true",
                       refusal(() -> WO.solve(WO.WaveProblem(WO.PlaneWaveIC(); l=L, tmax=1.0), op, WO.RK53();
                                             n=n, excise=false, save=false, shell_glue=:overlap)))
    end
end
