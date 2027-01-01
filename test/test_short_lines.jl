# Grid lines between two excised bodies, or a body and a cube face, that are
# too short for the grid's operator (src/operators/short_lines.jl, `cut_line`).
#
# The rows a cut point gets are compared with the embedded 1D scheme
# (`grad1d`, `div1d`, `dissipation1d` with the two crossings) of the operator
# that should have been picked, for every line length. Then whole binary runs
# whose bodies are close together are compared with the exact solution.

using Test, Wavezone, Random

const WS = Wavezone

const SHORT_LINE_HIERARCHY = (
    WS.DP21() => (2,),          WS.DP31() => (2,),
    WS.DP42() => (4, 2),        WS.DP52() => (4, 2),        WS.DP42Dispersive() => (4, 2), WS.DP52Dispersive() => (4, 2),
    WS.DP63() => (6, 4, 2),     WS.DP73() => (6, 4, 2),     WS.DP63Dispersive() => (6, 4, 2), WS.DP73Dispersive() => (6, 4, 2),
    WS.DP84() => (8, 6, 4, 2),  WS.DP94() => (8, 6, 4, 2))

@testset "short lines step down through the operators" begin
    n = 40; h = 0.1; i0 = 12
    params = WS.Params(n=n, l=h*(n-1), tmax=1.0)
    window(off, sid, v, i) = (v[i], (v[i+off[sid,j]] for j in axes(off, 2))...)
    @testset "$(WS.operator_name(T(k)))" for (k, bws) in SHORT_LINE_HIERARCHY, T in (WS.Asymmetric, WS.Centered)
        op = T(k); ops = WS.line_operators(op)
        @test map(WS.boundary_width, ops) == bws
        @test ops[1] === op
        @test WS.min_line_points(op) == 4
        bad = 0; worst = 0.0; worst_state = 0.0; worst_place = 0.0; lengths = Set{Int}()
        for m in 4:2bws[1]+3, (cl, cr) in ((0.13, 0.88), (0.5, 0.02), (0.97, 0.61)), a in 1:3
            # Nodes i0:i1 are evolved. The surfaces are cl and cr cells beyond them.
            i1 = i0 + m - 1; xl, xr = i0 - cl, i1 + cr
            f(i) = min(i - xl, xr - i)
            Φ = reshape([f(i) for i in 1:n], ntuple(d -> d == a ? n : 1, 3))
            at(i) = ntuple(d -> d == a ? i : 1, 3)
            o = ops[findfirst(b -> 2b <= m, bws)]
            push!(lengths, WS.boundary_width(o))
            αl, nl = WS.ray_intersection(o, Φ, at(i0), 1, a, params)
            αr, nr = WS.ray_intersection(o, Φ, at(i1), 2, a, params)
            u = randn(MersenneTwister(m), n)
            off, own = WS.line_offsets(op), WS.offsets_table(o)
            q = WS.boundary_order(o); poly = [((i - 20)/10)^q for i in 1:n]
            for i in i0:i1
                WS.line_points(Φ, at(i), Val(a), n, 2bws[1]) == min(m, 2bws[1]) || (bad += 1)
                row = WS.cut_line(op, Φ, at(i), Val(a), params)
                w = window(off, row.sid, u, i)
                sid, α = WS.stencil_id(i, nl, nr, WS.boundary_width(o), αl, αr)
                v = window(own, sid, u, i); l, r = (αl, nl), (αr, nr)
                worst = max(worst,
                    abs(WS.cut_grad1d(op, identity, w, row, h) - WS.grad1d(o, identity, v, l, r, h, i)),
                    abs(WS.cut_div1d(op, identity, w, row, h) - WS.div1d(o, identity, v, l, r, h, i)),
                    abs(WS.cut_dissipation1d(op, w, row) - WS.dissipation1d(o, v, l, r, i)),
                    abs(evalpoly(row.α, WS.line_H(op)[row.sid]) - evalpoly(α, WS.Halpha_table(o)[sid])))
                # The boundary state of every row that carries a penalty: exact
                # to the closure's degree, at the surface.
                for (αs, d, s, x) in ((row.αl, WS.line_depth(op)[row.sid][1], -1, xl),
                                      (row.αr, WS.line_depth(op)[row.sid][2],  1, xr))
                    # A row without weight gets no penalty; the end nodes' rows must have one.
                    if d < 0 || iszero(WS.boundary_weight(op, αs, row.sid))
                        d == 0 && (bad += 1)
                        continue
                    end
                    worst_place = max(worst_place, abs(i + s*(αs + d) - x))
                    worst_state = max(worst_state,
                        abs(WS.boundary_state(op, window(off, row.sid, poly, i), αs, row.sid) - ((x - 20)/10)^q))
                end
            end
            # The shells hand the cube their state at these same crossings.
            WS.line_crossing(op, Φ, at(i0), 1, Val(a), params) == (αl, nl) || (bad += 1)
            WS.line_crossing(op, Φ, at(i1), 2, Val(a), params) == (αr, nr) || (bad += 1)
        end
        @test lengths == Set(bws)          # every operator of the hierarchy was used
        @test bad == 0
        @test worst < 1e-10
        @test worst_state < 1e-10
        @test worst_place < 1e-10
    end
end

@testset "short lines to a cube face" begin
    n = 40; h = 0.1
    params = WS.Params(n=n, l=h*(n-1), tmax=1.0, excise=true)
    window(off, sid, v, i) = (v[i], (v[i+off[sid,j]] for j in axes(off, 2))...)
    @testset "$(WS.operator_name(WS.Asymmetric(k)))" for (k, bws) in SHORT_LINE_HIERARCHY
        op = WS.Asymmetric(k); ops = WS.line_operators(op)
        bad = 0; worst = 0.0
        for m in 4:2bws[1]+3, c in (0.02, 0.5, 0.97), a in 1:3, upper in (true, false)
            # m evolved nodes between the surface, c cells beyond the last of them, and the upper or lower face
            i0, i1 = upper ? (n - m + 1, n) : (1, m)
            f(i) = upper ? i - (i0 - c) : (i1 + c) - i
            Φ = reshape([f(i) for i in 1:n], ntuple(d -> d == a ? n : 1, 3))
            at(i) = ntuple(d -> d == a ? i : 1, 3)
            o = ops[findfirst(b -> 2b <= m, bws)]
            α, nb = WS.ray_intersection(o, Φ, at(upper ? i0 : i1), upper ? 1 : 2, a, params)
            l, r = upper ? ((α, nb), (0.0, n)) : ((0.0, 1), (α, nb))
            # The reference window can list a point past the grid, without weight.
            u = [randn(MersenneTwister(m), n); 0.0]; pushfirst!(u, 0.0)
            off, own = WS.line_offsets(op), WS.offsets_table(o)
            for i in i0:i1
                WS.near_cut(op, f(i), ntuple(d -> d == a ? i : 20, 3), n) || m >= 2bws[1] || (bad += 1)
                row = WS.cut_line(op, Φ, at(i), Val(a), params)
                # No row reads past the face, or more than one point into the body.
                all(j -> max(1, i0 - 1) <= i + off[row.sid,j] <= min(n, i1 + 1), axes(off, 2)) || (bad += 1)
                (row.cutl && upper) || (row.cutr && !upper) || WS.line_depth(op)[row.sid][upper ? 1 : 2] < 0 || (bad += 1)
                (upper ? row.cutr : row.cutl) && (bad += 1)            # no cut penalty at the face
                w = window(off, row.sid, u, i + 1)
                v = window(own, first(WS.stencil_id(i, l[2], r[2], WS.boundary_width(o), l[1], r[1])), u, i + 1)
                worst = max(worst,
                    abs(WS.cut_grad1d(op, identity, w, row, h) - WS.grad1d(o, identity, v, l, r, h, i)),
                    abs(WS.cut_div1d(op, identity, w, row, h) - WS.div1d(o, identity, v, l, r, h, i)),
                    abs(WS.cut_dissipation1d(op, w, row) - WS.dissipation1d(o, v, l, r, i)))
            end
            # The face's penalty takes the end weight of the operator the line takes.
            ratio = WS.face_norm_ratio(op, Φ, at(upper ? n : 1), Val(a), params)
            ratio ≈ WS.H_table(op)[1]/WS.H_table(o)[1] || (bad += 1)
        end
        @test bad == 0
        @test worst < 1e-10
    end
end

@testset "a sphere close to a cube face" begin
    # The exact plane wave past a sphere 4.2 cells from the face x = l/2.
    l = 100.0; n = 61; h = l/(n-1); r = 12.0
    run(op, cells) = WS.solve(WS.WaveProblem(WS.PlaneWaveIC(); l=l, tmax=6.0, Rout=150.0), op, WS.RK53();
                              n=n, CFL=0.3, save=false, excise=true, r_exc=r, R_orbit=l/2 - r - cells*h, ω=0.0)
    @testset "$(WS.operator_name(op))" for op in (WS.Asymmetric(WS.DP52()), WS.Asymmetric(WS.DP73()))
        near, far = run(op, 4.2), run(op, 19.0)
        println("sphere near a face, ", WS.operator_name(op), ": L2 ", near.final_L2_error, " Linf ", near.final_Linf_error,
                "; far: L2 ", far.final_L2_error, " Linf ", far.final_Linf_error)
        @test near.final_L2_error < 2*far.final_L2_error
        @test_throws "too coarse for this excised sphere" run(op, 3.9)
    end
end

# The widest operators that the lines between the bodies take, as closure
# widths, from the level set at t = 0.
function line_widths(ic, op, params)
    n, h, l = params.n, params.h, params.l
    Φ = [WS.φ_of(ic, WS.ThreeVector(WS.coord((i,j,k),h,l)), 0.0, params)/h for i in 1:n, j in 1:n, k in 1:n]
    widths = Set{Int}()
    for I in CartesianIndices(Φ)
        0 < Φ[I] <= WS.max_boundary_width(op) + 1 || continue
        for a in 1:3
            ops = WS.line_operators(op)
            push!(widths, WS.boundary_width(ops[WS._line_level(ops, Φ, Tuple(I), Val(a), n)]))
        end
    end
    return widths
end

@testset "a binary with short lines between the bodies" begin
    l = 100.0; n = 61; h = l/(n-1); R = 14.0
    run(op, gap; kw...) = WS.solve(WS.WaveProblem(WS.BinaryScalarChargeIC(R=R, ω=0.5/R, m=0.0); l=l, tmax=6.0, Rout=150.0),
                                   op, WS.RK53(); n=n, CFL=0.3, m=0.0, save=false, excise=true, r_exc=R - gap*h/2, kw...)
    refusal(f) = try f(); "" catch err sprint(showerror, err) end

    @testset "$(WS.operator_name(op)): 5.2 cells apart" for (op, widths) in ((WS.Asymmetric(WS.DP52()), Set((4, 2))),
                                                                          (WS.Asymmetric(WS.DP73()), Set((6, 4, 2))))
        r = run(op, 5.2)
        ic = WS.BinaryScalarChargeIC(R=R, ω=0.5/R, m=0.0)
        @test line_widths(ic, op, WS.Params(n=n, l=l, tmax=1.0, r_exc=R - 2.6h, R_orbit=R)) == widths
        println("short lines, ", WS.operator_name(op), ": L2 ", r.final_L2_error, " Linf ", r.final_Linf_error)
        @test isfinite(r.final_L2_error)
        @test occursin("the grid lines between them need", refusal(() -> run(op, 4.9)))
    end
end

# Two bodies in shells: the ring of one shell reads the cube up to sqrt(3)*b
# cells further out (b the boundary order), which must be outside the other
# body's hole. Spheres without shells need 5 cells whatever the initial data.
@testset "how close two bodies may come" begin
    n = 81; l = 100.0; h = l/(n-1)
    refusal(f) = try f(); "" catch err sprint(showerror, err) end
    @testset "$(WS.operator_name(op))" for op in (WS.Asymmetric(WS.DP52()), WS.Asymmetric(WS.DP73()))
        b, bw = WS.boundary_order(op), WS.boundary_width(op)
        R3_in = 5.0; R3_out = R3_in + 6h; r_exc = R3_out - 4h
        ic = WS.PlaneWaveIC(shell_interface=true, shell_interior=true, two_spheres=true)
        check(room) = WS.inner_shell_safety_checks(ic,
            WS.Params(n=n, l=l, tmax=1.0, excise=true, r_exc=r_exc, R_orbit=(R3_out + r_exc + room*h)/2,
                      inner_shell=true, R3_in=R3_in, R3_out=R3_out, nr3=2bw+1, na3=2bw+1, n_shells=2, n_crossings=4), op)
        @test check(sqrt(3)*b + 0.01) === nothing
        @test occursin("the other body's cut sphere", refusal(() -> check(sqrt(3)*b - 0.01)))

        bare = WS.PlaneWaveIC(two_spheres=true)
        gap(cells) = WS.excision_safety_checks(bare,
            WS.Params(n=n, l=l, tmax=1.0, excise=true, r_exc=8.0, R_orbit=8.0 + cells*h/2), op)
        @test gap(5.01) === nothing
        @test occursin("the grid lines between them need", refusal(() -> gap(4.99)))
    end
end
