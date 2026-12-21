# Excision-boundary extrapolation and manufactured-solution error computation.
# `ic` is threaded through wherever the exact analytic solution is needed.
#
# extrapolate! is disabled everywhere it would be called (see solve.jl) --
# not ready for regular use. Kept here, correct, in case it's re-enabled later.

Base.@propagate_inbounds @inline function _extrapolate_dir_contribution(op, ic, ax, (αl,nl)::Tuple, (αr,nr)::Tuple, cart::Int, slice, params, inds, t)
    Ufnew = zero(eltype(slice))
    total_dirs = 0
    opc = axis_op(op, ax)

    if isfinite(αl) && nl == inds[cart]
        Ufext = sum(slice .* elext_table(opc))
        Ufnew += BC_replace(ic,Ufext,params,inds,((-1,0,0),(0,-1,0),(-1,0,0))[cart],t)
        total_dirs += 1
    end

    if isfinite(αr) && nr == inds[cart]
        Ufext = sum(slice .* erext_table(opc))
        Ufnew += BC_replace(ic,Ufext,params,inds,((1,0,0),(0,1,0),(1,0,0))[cart],t)
        total_dirs += 1
    end

    return Ufnew, total_dirs
end

"""
    extrapolate!(op, ic, Us, Φ, params, t, Ubar)

Extrapolates the derivative field near an embedded/excision boundary from
neighboring interior data, rather than feeding it via SAT. Disabled
everywhere it would be called (see `solve.jl`); kept correct in case it's
re-enabled.
"""
@parallel_indices (xi,yi,zi) function extrapolate!(op,ic,Us,Φ,params,t,Ubar)

    @unpack h, l, n = params

    U  = Us[1]
    Uf = Us[end]

    inds = (xi,yi,zi)

    φ = Φ[xi,yi,zi]

    x,y,z = coord(inds,h,l)
    xs = ThreeVector(x,y,z)

    if 0 < φ <= max_boundary_width(op) + 1

        int_data = find_boundary(op,Φ,φ,inds,params)

        Uxyz = U[xi,yi,zi]

        Ux,Uy,Uz = slice_inner_array(op,U,Uxyz,params,int_data,inds)

        ∂tU = Uf[xi,yi,zi]

        ∂tU += diss_select(params).*Dissipation(op,Ux,Uy,Uz,params,int_data,xi,yi,zi)

        ∂tU += SAT_in(op,ic,Ux,Uy,Uz,params,int_data,inds,t,Ubar)

        Uf[xi,yi,zi] = ∂tU

    elseif region_alpha_min(op) <= φ <= 0

        Ufxyz = Uf[xi,yi,zi]

        int_data = find_boundary(op,Φ,φ,inds,params)

        Ufx,Ufy,Ufz = slice_inner_array(op,Uf,Ufxyz,params,int_data,inds)

        intxr,intyr,intzr,intzl,intyl,intxl =  int_data

        # Manually unrolled over x/y/z (rather than a loop indexing/iterating
        # a (Val(:x),Val(:y),Val(:z)) tuple) because each Val{...} is a
        # distinct type: a runtime-indexed lookup or a `for ... in` iterate
        # over such a heterogeneous tuple both fail GPU kernel compilation.
        # Calling _extrapolate_dir_contribution 3 times with a literal Val
        # each time gives the compiler 3 separate, fully-monomorphic
        # specializations.
        Ufnew1, td1 = _extrapolate_dir_contribution(op, ic, Val(:x), intxl, intxr, 1, Ufx, params, inds, t)
        Ufnew2, td2 = _extrapolate_dir_contribution(op, ic, Val(:y), intyl, intyr, 2, Ufy, params, inds, t)
        Ufnew3, td3 = _extrapolate_dir_contribution(op, ic, Val(:z), intzl, intzr, 3, Ufz, params, inds, t)

        Ufnew = Ufnew1 + Ufnew2 + Ufnew3
        total_dirs = td1 + td2 + td3

        if total_dirs == 0
            ∂tU = zero(eltype(Uf))
        else
            ∂tU = Ufnew/total_dirs
        end

        Uf[xi,yi,zi] = ∂tU

    end

    return

end


# Per-point error accumulator, shared by every `calculate_*_error!` kernel.
#
# Slots 1,2 carry the error (weighted square, pointwise absolute); slots 3,4
# carry the *same two norms of the exact solution itself*, over exactly the
# same point set and with exactly the same quadrature weights. The reduction
# in `solve.jl` then divides, giving relative norms.
#
# Normalizing is not cosmetic here. The absolute L2 says nothing without the
# solution's own scale alongside it, and these runs span scales: a
# Lienard-Wiechert field of amplitude ~2e-2 and a plane wave of ~1 produced
# absolute errors that looked comparable while differing by two orders of
# magnitude in relative terms, which is what let an O(1)-wrong state near the
# excision surface read as a merely slow-converging one. Carrying the
# denominator through the same weights and the same excision mask is what
# makes it honest -- in particular the excised cells contribute zero to *both*
# sums, so the ratio never sees a denominator the numerator did not.
Base.@propagate_inbounds @inline function _error_entry(unum, uexact, weight)
    δ = unum - uexact
    return StateVector(δ^2*weight, abs(δ), uexact^2*weight, abs(uexact), 0)
end

# A 4-potential accumulates every component separately, in the register's own
# state type; `over_components`/`max_components` fold the index only after the
# grid reduction, so the reported norm is over all four components of `A_μ`.
# Written out per component: Tensorial's `map` returns a heap `Vector`, which
# no GPU kernel can contain (src/backend.jl).
Base.@propagate_inbounds @inline function _error_entry(unum::FourVector, uexact::FourVector, weight)
    δ = unum - uexact
    sq(v) = FourVector(v[1]^2*weight, v[2]^2*weight, v[3]^2*weight, v[4]^2*weight)
    ab(v) = FourVector(abs(v[1]), abs(v[2]), abs(v[3]), abs(v[4]))
    return StateVector(sq(δ), ab(δ), sq(uexact), ab(uexact), zero(FourVector))
end

# Slot 5 of the accumulator (unused by the error norms) carries the discrete
# energy density 1/2 (Ψ² + ψxψx + ψyψy + ψzψz) of the NUMERICAL scalar state,
# with the same quadrature weight, so the reduction yields the discrete energy
# E_h of the evolved solution alongside the errors (operators-paper revision,
# 2026-12-10). ψi are Cartesian components in every Cauchy block (inner cube
# and cubed-sphere shells alike), so the density needs no metric. The
# 4-potential gets zero here: its energy is gauge-dependent and not wanted.
Base.@propagate_inbounds @inline _energy_density(u::StateVector{<:Number}) =
    (u.Ψ^2 + u.ψx^2 + u.ψy^2 + u.ψz^2)/2
Base.@propagate_inbounds @inline _energy_density(u::StateVector{FourVector}) = zero(FourVector)

Base.@propagate_inbounds @inline function _error_entry(unum, uexact, weight, edens)
    e = _error_entry(unum, uexact, weight)
    return StateVector(e.ψ, e.ψx, e.ψy, e.ψz, edens*weight)
end

"""Sum of a reduced error slot over its field components (identity for a scalar)."""
over_components(x::Number) = x
over_components(x::FourVector) = sum(x)

"""Maximum of an error slot over its field components (identity for a scalar)."""
max_components(x::Number) = x
max_components(x::FourVector) = maximum(x)

"""
    relative_norm(err, exact) -> Float64

Divide an error norm by the matching norm of the exact solution.

`exact` is exactly zero only when the analytic solution vanishes at every
grid point of the norm, in which case the relative error is undefined and the
absolute error is returned unchanged. No tolerance is used: a small non-zero
denominator is a genuinely small solution, and the large relative error that
produces is the honest answer, not something to be clipped.
"""
relative_norm(err, exact) = exact > 0 ? err/exact : err

"""
    calculate_inner_error!(op, ic, Us, Φ, params, t)

Pointwise squared error (and abs error) of the inner cube's numerical
solution against the analytic solution `fU(ic, xμ)`, weighted by the SBP
quadrature weight, written into `Us[2]` for later reduction into
`WaveResult`'s `L2`/`L∞` norms. The matching norms of the exact solution go
into slots 3/4 so the reduction can report *relative* error; see
`_error_entry`. Points inside the excised region are not part of the physical
numerical domain and contribute zero to every one of those sums.
"""
@parallel_indices (xi,yi,zi) function calculate_inner_error!(op,ic,Us,Φ,params,t)

    @unpack h, l, n = params

    U = Us[1]
    S2 = Us[2]

    inds = (xi,yi,zi)

    x,y,z = coord(inds,h,l)

    xμ = @Vec [t,x,y,z]

    φ = Φ[xi,yi,zi]

    opx, opy, opz = axis_op(op, Val(:x)), axis_op(op, Val(:y)), axis_op(op, Val(:z))

    if φ > max_boundary_width(op) + 1  # fast branch

        sidx = stencil_id(xi, n, boundary_width(opx))
        sidy = stencil_id(yi, n, boundary_width(opy))
        sidz = stencil_id(zi, n, boundary_width(opz))

        weight = h^3*H_table(opx)[sidx]*H_table(opy)[sidy]*H_table(opz)[sidz]

        S2[inds...] = _error_entry(U[inds...].ψ, fU(ic,xμ).ψ, weight, _energy_density(U[inds...]))

    elseif φ > 0  # slow branch

        int_data = find_boundary(op,Φ,φ,inds,params)

        (αrx,nrx),(αry,nry),(αrz,nrz),(αlz,nlz),(αly,nly),(αlx,nlx) = int_data

        sidx, αx = stencil_id(xi, nlx, nrx, boundary_width(opx), αlx, αrx)
        sidy, αy = stencil_id(yi, nly, nry, boundary_width(opy), αly, αry)
        sidz, αz = stencil_id(zi, nlz, nrz, boundary_width(opz), αlz, αrz)

        Hx = evalpoly(αx,Halpha_table(opx)[sidx])
        Hy = evalpoly(αy,Halpha_table(opy)[sidy])
        Hz = evalpoly(αz,Halpha_table(opz)[sidz])

        S2[inds...] = _error_entry(U[inds...].ψ, fU(ic,xμ).ψ, h^3*Hx*Hy*Hz, _energy_density(U[inds...]))

    else  # excised interior (φ≤0): outside the physical numerical domain
        S2[inds...] = zero(eltype(S2))

    end

    return
end

"""
    calculate_inner_error_no_excision!(op, ic, Us, params, t)

Inner-cube analytic error for a domain without excision. Keeping this path
independent of `Phi` avoids both a level-set launch and a sentinel-dependent
fast/slow branch in ordinary scattering evolutions.
"""
@parallel_indices (xi,yi,zi) function calculate_inner_error_no_excision!(op,ic,Us,params,t)

    @unpack h,l,n = params
    U = Us[1]
    S2 = Us[2]
    inds = (xi,yi,zi)
    x,y,z = coord(inds,h,l)
    xmu = @Vec [t,x,y,z]

    opx = axis_op(op,Val(:x))
    opy = axis_op(op,Val(:y))
    opz = axis_op(op,Val(:z))
    sidx = stencil_id(xi,n,boundary_width(opx))
    sidy = stencil_id(yi,n,boundary_width(opy))
    sidz = stencil_id(zi,n,boundary_width(opz))

    weight = h^3*H_table(opx)[sidx]*H_table(opy)[sidy]*H_table(opz)[sidz]
    S2[inds...] = _error_entry(U[inds...].ψ, fU(ic,xmu).ψ, weight, _energy_density(U[inds...]))
    return
end

"""
    calculate_outer_error!(op, ic, Os, Λ, params, t, radial_extent, angular_extent)

Pointwise squared error (and abs error) of the outer cubed-sphere shell's
numerical solution against the analytic solution, weighted by the SBP
quadrature weight and the local Jacobian determinant `J`, written into
`Os[2]`. Counterpart of `calculate_inner_error!` for the curvilinear shell.
"""
@parallel_indices (linear_index) function calculate_outer_error!(op,ic,Os,Λ,params,t,
                                                                 radial_extent,angular_extent,
                                                                 xoff)

    @unpack h = params

    O = Os[1]
    S2 = Os[2]

    inds = Tuple(CartesianIndices(O)[linear_index])

    (block,ri,pi,qi) = inds

    Λxyz = Λ[inds...]

    J = det(Jacobian(Λxyz))

    # ⚠ Λ stores the SETUP position. For a co-moving shell the point has since
    # translated by `xoff = c(t)-c(0)`, and comparing against `fU` at the stale
    # position measures the body's DISPLACEMENT rather than the solution error:
    # an O(|v|t) term, linear in speed and flat under refinement, which looks
    # exactly like a non-convergent scheme. Zero for every static configuration.
    x,y,z = (Λxyz.x + xoff).data

    xμ = @Vec [t,x,y,z]

    opr, opp, opq = axis_op(op, Val(:radial)), axis_op(op, Val(:p)), axis_op(op, Val(:q))

    sidx = stencil_id(ri, radial_extent, boundary_width(opr))
    sidy = stencil_id(pi, angular_extent, boundary_width(opp))
    sidz = stencil_id(qi, angular_extent, boundary_width(opq))

    weight = h^3*H_table(opr)[sidx]*H_table(opp)[sidy]*H_table(opq)[sidz]*J

    S2[inds...] = _error_entry(O[inds...].ψ, fU(ic,xμ).ψ, weight, _energy_density(O[inds...]))

    return
end

"""
    calculate_hyperboloidal_error!(op, ic, Hs, Lambda, C, params, tau)

Compact-volume L2 and pointwise Linf error of the regular field `u` in the
hyperboloidal layer, including the scri grid plane. The exact comparison is
evaluated directly in compact coordinates.
"""
@parallel_indices (linear_index) function calculate_hyperboloidal_error!(op,ic,Hs,Λ,C,params,tau)

    @unpack h,n,nr2 = params
    H = Hs[1]
    S2 = Hs[2]
    inds = Tuple(CartesianIndices(H)[linear_index])
    block,ri,pi,qi = inds
    Λxyz = Λ[inds...]
    J = det(Jacobian(Λxyz))
    X,Y,Z = Λxyz.x.data
    xτ = @Vec [tau,X,Y,Z]
    exact = hyperboloidal_fU(ic,xτ,C[ri])

    opr,opp,opq = axis_op(op,Val(:radial)),axis_op(op,Val(:p)),axis_op(op,Val(:q))
    sidx = stencil_id(ri,nr2,boundary_width(opr))
    pidx = stencil_id(pi,n,boundary_width(opp))
    qidx = stencil_id(qi,n,boundary_width(opq))
    weight = h^3*H_table(opr)[sidx]*H_table(opp)[pidx]*H_table(opq)[qidx]*J
    S2[inds...] = _error_entry(H[inds...].ψ, exact.ψ, weight)
    return
end

"""
    calculate_embedded_hyperboloidal_error!(op, ic, Hs, Lambda,
                                             sqrt_det_metric, C, params, tau)

Compact-volume scalar error for an embedded layer occupying shell 1. The
coefficient field is pointwise, and `Lambda.x` is already the regular compact
position `X`; consequently the exact solution is evaluated without ever
forming the divergent physical radius at scri.
"""
@parallel_indices (linear_index) function calculate_embedded_hyperboloidal_error!(
        op,ic,Hs,Λ,SqrtDetMetric,C,params,tau)

    @unpack h,n,nr = params
    H = Hs[1]
    S2 = Hs[2]
    inds = Tuple(CartesianIndices(H)[linear_index])
    _,ri,pi,qi = inds
    X,Y,Z = Λ[inds...].x.data
    xτ = @Vec [tau,X,Y,Z]
    exact = hyperboloidal_fU(ic,xτ,C[inds...])

    opr,opp,opq = axis_op(op,Val(:radial)),axis_op(op,Val(:p)),axis_op(op,Val(:q))
    ridx = stencil_id(ri,nr,boundary_width(opr))
    pidx = stencil_id(pi,n,boundary_width(opp))
    qidx = stencil_id(qi,n,boundary_width(opq))
    weight = h^3*H_table(opr)[ridx]*H_table(opp)[pidx]*
             H_table(opq)[qidx]*SqrtDetMetric[inds...]
    S2[inds...] = _error_entry(H[inds...].ψ, exact.ψ, weight)
    return
end
