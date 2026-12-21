# Spatial operator unit tests -- SBP summation-by-parts identity,
# polynomial-exactness / order-of-accuracy, and dissipation sign, for all
# 12 operators. Built entirely on the embedded-boundary (int_data) interface
# -- grad1d/div1d/dissipation1d's (alpha,n) overload, which evaluates the
# boundary coefficients' alpha-polynomials (Qtpα/Hα/etc.) -- swept across
# each operator's full alpha_range, rather than testing the plain (no-alpha)
# path separately: alpha=0 with (nl,nr)=(1,N) reduces exactly to the plain,
# uncut-grid case, so a single alpha-swept interface covers both a boundary
# sitting exactly on a grid point and one sitting anywhere between grid
# points (the physically-realistic excision-boundary case), with no
# duplicated code path. Everything operates on plain 1D Vector{Float64} grid
# functions and calls the operators' real production interface directly --
# the same functions src/operators/abstract.jl's slice_inner_array/Grad/
# Dissipation call internally -- rather than reimplementing the stencil
# logic.

using Random

# Builds the (stencil_width(op)-wide, center-first) window at index i for a
# grid with left/right domain bounds (nl,nr).
function window1d(op, U::Vector{Float64}, i::Int, nl::Int, nr::Int)
    b = Wavezone.boundary_width(op)
    off = Wavezone.offsets_table(op)
    sid = Wavezone.stencil_id(i, nl, nr, b)
    return (U[i], ntuple(k -> U[i + off[sid,k]], Wavezone.stencil_width(op)-1)...)
end

apply_grad(op, U::Vector{Float64}, h, nl, nr, αl, αr) =
    [Wavezone.grad1d(op, identity, window1d(op,U,i,nl,nr), (αl,nl), (αr,nr), h, i) for i in nl:nr]

apply_div(op, U::Vector{Float64}, h, nl, nr, αl, αr) =
    [Wavezone.div1d(op, identity, window1d(op,U,i,nl,nr), (αl,nl), (αr,nr), h, i) for i in nl:nr]

apply_diss(op, U::Vector{Float64}, nl, nr, αl, αr) =
    [Wavezone.dissipation1d(op, window1d(op,U,i,nl,nr), (αl,nl), (αr,nr), i) for i in nl:nr]

# H-norm weight at index i for a given (nl,nr,αl,αr) cut configuration.
# Halpha_table gives the boundary rows as polynomials in alpha (interior rows
# are alpha-independent, degree 0). The explicit *h is needed because
# grad1d/div1d already divide by h internally, but H_table/Halpha_table are
# dimensionless reference-grid weights.
function Hweights(op, nl, nr, h, αl, αr)
    b = Wavezone.boundary_width(op)
    Hα = Wavezone.Halpha_table(op)
    map(nl:nr) do i
        sid, α = Wavezone.stencil_id(i, nl, nr, b, αl, αr)
        h * evalpoly(α, Hα[sid])
    end
end
inner_H(a, b, Hw) = sum(Hw .* a .* b)

# The actual boundary term of the SBP identity: Qtp + Qtm^T = B (Qtp/Qtm are
# the "tilde" H*grad1d / H*div1d operators built as Qp/Qm + Bα/2 in each
# operator's source, e.g. src/operators/dp52.jl) -- B_table(op) shares the
# same row/offset structure as offsets_table/Qtpα (each row is a
# stencil_width-wide set of alpha-polynomials, applied to the same window),
# so (B*v)_i is computed exactly like a grad1d/div1d row, just against the B
# table instead. B (like Qtp/Qtm/H before any physical h-scaling) is defined
# on the dimensionless reference grid, and that h-independence carries
# through the full identity: apply_grad/apply_div already divide by h and
# Hweights multiplies by h, so the two exactly cancel in the LHS -- meaning
# u^T (B v) needs no h-scaling either for the identity to balance.
function apply_B(op, U::Vector{Float64}, nl, nr, αl, αr)
    b = Wavezone.boundary_width(op)
    Bt = Wavezone.B_table(op)
    map(nl:nr) do i
        sid, α = Wavezone.stencil_id(i, nl, nr, b, αl, αr)
        coeffs = evalpoly.(α, Bt[sid,:])
        sum(coeffs .* window1d(op, U, i, nl, nr))
    end
end

# (operator instance, interior order, boundary order) -- read off each
# operator's own name (operator_name(op) == "DP_<interior>-<boundary>[_disp]"),
# written explicitly here rather than string-parsed at runtime.
const OPERATORS = [
    (Wavezone.Asymmetric(Wavezone.DP21()), 2, 1),
    (Wavezone.Asymmetric(Wavezone.DP31()), 3, 1),
    (Wavezone.Asymmetric(Wavezone.DP42()), 4, 2),
    (Wavezone.Asymmetric(Wavezone.DP52()), 5, 2),
    (Wavezone.Asymmetric(Wavezone.DP63()), 6, 3),
    (Wavezone.Asymmetric(Wavezone.DP73()), 7, 3),
    (Wavezone.Asymmetric(Wavezone.DP84()), 8, 4),
    (Wavezone.Asymmetric(Wavezone.DP94()), 9, 4),
    (Wavezone.Asymmetric(Wavezone.DP42Dispersive()), 4, 2),
    (Wavezone.Asymmetric(Wavezone.DP52Dispersive()), 5, 2),
    (Wavezone.Asymmetric(Wavezone.DP63Dispersive()), 6, 3),
    (Wavezone.Asymmetric(Wavezone.DP73Dispersive()), 7, 3),
]

@testset "Spatial operator unit tests" begin

    for (op, p_int, p_bnd) in OPERATORS

        opname = Wavezone.operator_name(op)
        b = Wavezone.boundary_width(op)
        nl, nr = 1, 4*b + 6   # generous margin: several true-interior points beyond both boundary closures
        h = 0.37              # arbitrary, non-unit grid spacing (order checks shouldn't depend on h)

        alphamin, alphamax = Wavezone.alpha_range(op)
        # alpha=0 (a cut exactly on a grid point) explicitly included alongside
        # a spread across the operator's full range, rather than tested alone.
        alphas = sort(unique(vcat(0.0, range(alphamin, alphamax, length=4))))

        @testset "$opname" begin

            @testset "SBP summation-by-parts identity" begin
                # Cross identity between the "minus" (grad1d) and "plus"
                # (div1d) upwind-biased stencils -- this codebase's asymmetric
                # operators are only individually consistent as a pair, not
                # each self-adjoint alone (see src/operators/abstract.jl's
                # header comment on grad1d/div1d being deliberately distinct).
                # Both ends are cut at the same alpha (symmetric sweep). The
                # boundary term is u^T B(alpha) v, not a fixed corner-value
                # difference -- B is the operator's own embedded boundary
                # operator (B_table(op), same alpha-polynomial/offset
                # structure as Qtpα), since Qtp + Qtm^T = B holds by
                # construction (Qtpα = Qpα + Bα/2, Qtmα = Qmα + Bα/2).
                rng = MersenneTwister(1234)
                u = randn(rng, nr)
                v = randn(rng, nr)

                for α in alphas
                    Hw = Hweights(op, nl, nr, h, α, α)

                    lhs = inner_H(u, apply_div(op, v, h, nl, nr, α, α), Hw) +
                          inner_H(apply_grad(op, u, h, nl, nr, α, α), v, Hw)
                    rhs = sum(u .* apply_B(op, v, nl, nr, α, α))

                    @test lhs ≈ rhs atol=1e-8 rtol=1e-6
                end
            end

            @testset "Polynomial exactness / order of accuracy" begin
                interior = (b+nl):(nr-b)
                boundary = vcat(nl:(nl+b-1), (nr-b+1):nr)

                for α in alphas, q in 0:p_int

                    x = [(i-1)*h for i in nl:nr]
                    U = x .^ q
                    exact = q == 0 ? zeros(nr) : q .* x .^ (q-1)
                    computed = apply_grad(op, U, h, nl, nr, α, α)

                    # Interior rows must be exact up to the operator's full
                    # interior order, independent of alpha (interior stencils
                    # never reference alpha at all).
                    @test computed[interior] ≈ exact[interior] atol=1e-6 rtol=1e-6

                    # Boundary-proximal rows -- now genuinely a boundary that
                    # may sit anywhere between grid points, not just on one --
                    # are only guaranteed exact up to the (lower)
                    # boundary-closure order; this is the expected SBP
                    # interior/boundary accuracy tradeoff, not a bug, so only
                    # assert it for q <= p_bnd.
                    if q <= p_bnd
                        @test computed[boundary] ≈ exact[boundary] atol=1e-6 rtol=1e-6
                    end
                end
            end

            @testset "Dissipation is energy-decaying" begin
                rng = MersenneTwister(5678)
                for α in alphas
                    Hw = Hweights(op, nl, nr, h, α, α)
                    for _ in 1:5
                        u = randn(rng, nr)
                        @test inner_H(u, apply_diss(op, u, nl, nr, α, α), Hw) <= 1e-8
                    end
                end
            end

        end
    end

end

# ---------------------------------------------------------------------------
# The interface degrees are DERIVED from the boundary closure order.
#
# This is the gate for the patch-local glue.
# Nothing here is calibrated: `p` comes from the operator, every other degree
# follows, and the one empirical fact needed -- that the shell's own SBP norm
# integrates its glue products exactly -- is CHECKED rather than assumed.
# ---------------------------------------------------------------------------
@testset "interface degrees follow the boundary closure order" begin

    kernels = (Wavezone.DP21(), Wavezone.DP31(), Wavezone.DP42(), Wavezone.DP52(), Wavezone.DP63(), Wavezone.DP73(),
               Wavezone.DP84(), Wavezone.DP94(), Wavezone.DP42Dispersive(), Wavezone.DP52Dispersive(),
               Wavezone.DP63Dispersive(), Wavezone.DP73Dispersive())

    @testset "boundary_order agrees with the operator's own NAME" begin
        # Two independent sources: `boundary_width/2` and the `DP_<int>-<bnd>`
        # name. They are not derived from each other, so agreement is evidence
        # rather than tautology -- and a kernel where they disagreed would be a
        # real defect that silently mis-sized the whole interface.
        for k in kernels
            op = Wavezone.Asymmetric(k)
            name = Wavezone.operator_name(op)                    # e.g. "DP_5-2"
            from_name = parse(Int, split(split(name,'_')[2], '-')[2])
            @test Wavezone.boundary_order(op) == from_name
            @test Wavezone.boundary_order(op) == Wavezone.boundary_width(op) ÷ 2
            @test Wavezone.glue_degree(op) == Wavezone.boundary_order(op) - 1
            @test Wavezone.fill_degree(op) == Wavezone.boundary_order(op)
        end
    end

    @testset "the ring's SBP norm integrates its glue products EXACTLY" begin
        # THE GATE. K&W's accuracy condition is about Gram entries, which are
        # PRODUCTS of basis functions -- degree 2d. With the metric absorbed
        # into the basis the ring's rule sees plain polynomials, so the question
        # is whether a diagonal SBP norm reaches degree 2d = 2p-2. Hicken &
        # Zingg give 2p-1, i.e. one to spare, for every p.
        #
        # If this fails, the matched glue is NOT supported by the tables and the
        # ring would have to be moment-fitted after all -- which is the entire
        # cost the patch scheme exists to avoid. It is therefore a design gate,
        # not a regression check.
        for k in kernels
            op = Wavezone.Asymmetric(k)
            p, d = Wavezone.boundary_order(op), Wavezone.glue_degree(op)
            b, H = Wavezone.boundary_width(op), Wavezone.H_table(op)
            for na3 in (2b+1, 2b+5, 31)
                x = [float(i-1) for i in 1:na3]
                w = [H[Wavezone.stencil_id(i, na3, b)] for i in 1:na3]
                L = float(na3-1)
                # exact through 2p-1 ...
                for m in 0:(2p-1)
                    @test isapprox(sum(w .* x.^m), L^(m+1)/(m+1); rtol=1e-11)
                end
                # ... and the glue only ever asks for 2d = 2p-2, one less.
                @test 2d <= 2p-1
            end
        end
    end

    @testset "the degree ladder is not vacuous" begin
        # A rule exact at EVERY degree would make the gate above meaningless.
        # DP52's norm must fail at 2p = 4, one past its guarantee.
        op = Wavezone.Asymmetric(Wavezone.DP52()); b = Wavezone.boundary_width(op); H = Wavezone.H_table(op)
        na3 = 21
        x = [float(i-1) for i in 1:na3]
        w = [H[Wavezone.stencil_id(i, na3, b)] for i in 1:na3]
        L = float(na3-1); m = 2*Wavezone.boundary_order(op)
        @test !isapprox(sum(w .* x.^m), L^(m+1)/(m+1); rtol=1e-11)
    end
end
