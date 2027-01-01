# Grid nodes exactly on the excision surface. With r_exc = 10h the sphere
# passes through 30 nodes: (±10,0,0) and (±6,±8,0), with permutations. Their
# coordinates round differently, so without snap_to_surface the sign of the
# round-off decides which of these mirror nodes is evolved. The default grid
# has such nodes too: r_exc = l/14 is 10h when n = 141.

const ON_SURFACE_OPERATORS = (DP21(), DP31(), DP42(), DP52(), DP63(), DP73(), DP84(), DP94(),
                              DP42Dispersive(), DP52Dispersive(), DP63Dispersive(), DP73Dispersive())

function on_surface_level_set(l, n)
    h = l/(n-1)
    params = Wavezone.Params(n=n, l=l, tmax=1.0, r_exc=10h, R_orbit=0.0)
    ic = PlaneWaveIC()
    raw = [Wavezone.φ_of(ic, Wavezone.ThreeVector(Wavezone.coord((i,j,k),h,l)), 0.0, params)
           for i in 1:n, j in 1:n, k in 1:n]
    Φ = [Wavezone.snap_to_surface(raw[i,j,k], Wavezone.ThreeVector(Wavezone.coord((i,j,k),h,l)), params)/h
         for i in 1:n, j in 1:n, k in 1:n]
    return params, raw, Φ
end

# From every outside neighbour of an on-surface node: the crossing the search
# finds toward that node, and the cut derivative of x^q there.
function on_surface_crossings(op, Φ, nodes, params)
    n = params.n
    c = (n+1)/2
    q = Wavezone.boundary_order(op)
    αmin = Wavezone.alpha_range(op)[1]
    off = Wavezone.offsets_table(op)
    count, wrong, worst = 0, 0, 0.0
    for node in nodes, a in 1:3, s in (-1,1)
        inds = Tuple(node) .+ s .* ntuple(==(a), 3)
        φ = Φ[inds...]
        φ > 0 || continue
        count += 1
        right = Wavezone.line_crossing(op, Φ, inds, 2, Val(a), params)
        left  = Wavezone.line_crossing(op, Φ, inds, 1, Val(a), params)
        i = inds[a]
        expected = αmin < 0 ? (0.0, node[a]) : (1.0, i)
        found = s > 0 ? left : right
        (found[2] == expected[2] && isapprox(found[1], expected[1]; atol=1e-10)) || (wrong += 1)

        f(j) = ((j-c)/10)^q
        sid = first(Wavezone.stencil_id(i, left[2], right[2], Wavezone.boundary_width(op), left[1], right[1]))
        window = (f(i), ntuple(m -> f(i + off[sid,m]), Wavezone.stencil_width(op)-1)...)
        d = Wavezone.grad1d(op, identity, window, left, right, 1.0, i)
        worst = max(worst, abs(d - q*((i-c)/10)^(q-1)/10))
    end
    return count, wrong, worst
end

@testset "grid nodes on the excision surface" begin
    n = 101
    @testset "l = $l" for l in (100.0, 7.3)
        params, raw, Φ = on_surface_level_set(l, n)
        nodes = findall(φ -> abs(φ) < 1e-9*params.h, raw)
        @test length(nodes) == 30
        # l = 7.3 is a spacing where round-off gives the nodes different signs.
        l == 7.3 && @test length(unique(sign.(raw[nodes]))) > 1
        @test all(iszero, Φ[nodes])
        # Nothing else moves.
        @test all(I -> iszero(Φ[I]) || Φ[I] == raw[I]/params.h, eachindex(Φ))

        @testset "$(Wavezone.operator_name(k))" for k in ON_SURFACE_OPERATORS
            count, wrong, worst = on_surface_crossings(Asymmetric(k), Φ, nodes, params)
            @test count > 0
            @test wrong == 0
            @test worst < 1e-10
        end
    end
end
