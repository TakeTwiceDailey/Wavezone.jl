# Discretely consistent initial data (`solve(...; discrete_seed=true)`, the
# default).
#
# The pointwise seed sets ψ_i = ∂_iψ analytically, so the derivative
# constraint the RHS damps, C_i = D_iψ - ψ_i (`∂tU_fast`/`∂tU_slow`,
# `shell_gradient_rate`, `layer_gradient_rate`), starts at the operator's
# truncation error -- only the closure order at faces, block seams and cut
# points. This replaces ψ_i (D_i in a layer) by EXACTLY that discrete
# gradient, so C_i = 0 at t = 0 for any data:
#
#   cube          the full-row gradient away from the excision, the embedded
#                 closures (`find_boundary`) at cut points -- the RHS's two
#                 branches; excised points (φ ≤ 0) unchanged
#   shells        Σ_a ∂ξ^a/∂x^i D_a ψ (Λi), every shell and layer, with the
#                 extents the RHS uses
#
# A 4-potential then has its gauge constraint set by one slot of the time
# derivative: Ψ_t in a flat block (`gauge_constraint`, ∂C/∂Ψ_t = 1), P_t in the
# InertialPotential layer (`layer_gauge_constraint`, ∂ĉ/∂P_t = a). The target is
# ZERO: the gauge constraint is gauge data (∂_tA_t enters
# neither E nor B), and a nonzero C would source a spurious charge
# (div E = -∂_tC) for the whole run. An IC whose exact solution itself carries
# a violation opts out with `seed_gauge_target(ic) = :keep`, which keeps the
# pointwise value instead (`GaugeConstraintModeIC`, the damping test). The
# CovectorPotential layer's constraint has no algebraic form here, so its P is
# left as seeded. Four independent scalars (`FourScalarIC`) have no gauge
# constraint and are never repaired.
#
# Host-side, after the pointwise seed and before the copy to the device. Done
# in place: neighbours read only `.ψ`, which is rewritten with its own value.

# Λi·(D_s,D_p,D_q), as `shell_gradient_rate` forms it; per component for a
# 4-potential.
Base.@propagate_inbounds @inline function _seed_cartesian_gradient(Λi_center,Ds::Number,Dp::Number,Dq::Number)
    Da = @Vec [Ds,Dp,Dq]
    Di = @einsum Λi_center[i,b]*Da[b]
    return Di.data
end
Base.@propagate_inbounds @inline _seed_cartesian_gradient(Λi_center,Ds::FourVector,Dp::FourVector,Dq::FourVector) =
    pack_potential(ntuple(μ->_seed_cartesian_gradient(Λi_center,Ds[μ],Dp[μ],Dq[μ]),Val(4))...)

@inline _with_gradient(U,g) = StateVector(U.ψ,g[1],g[2],g[3],U.Ψ)

"""
    seed_gauge_target(ic) -> :zero | :keep

What `discrete_seed` sets a 4-potential's gauge constraint to: zero (the
default), or `:keep` for an IC whose exact solution carries a violation.
"""
seed_gauge_target(::AbstractInitialCondition) = :zero
seed_gauge_target(::GaugeConstraintModeIC) = :keep
# A magnetic pulse seeded with a deliberate gauge violation (the layer damping test).
seed_gauge_target(ic::MagneticPulseIC) = iszero(ic.violation) ? :zero : :keep

# Gauge repair, `Val(:none)` (a scalar, four scalars, the covector layer),
# `Val(:zero)` or `Val(:keep)`. `H` is the gauge source at the point.
@inline _repair_flat_gauge(::Val{:none},Unew,Uold,H) = Unew
@inline _repair_flat_gauge(::Val{:zero},Unew,Uold,H) = _shift_time_slot(Unew,gauge_constraint(Unew,H))
@inline _repair_flat_gauge(::Val{:keep},Unew,Uold,H) =
    _shift_time_slot(Unew,gauge_constraint(Unew,H) - gauge_constraint(Uold,H))
# The layer requires H = 0 (`gauge_vanishes_in_layer`).
@inline _repair_layer_gauge(::Val{:none},Unew,Uold,C,n) = Unew
@inline _repair_layer_gauge(::Val{:zero},Unew,Uold,C,n) =
    _shift_time_slot(Unew,layer_gauge_constraint(Unew,C,n)/C.a)
@inline _repair_layer_gauge(::Val{:keep},Unew,Uold,C,n) =
    _shift_time_slot(Unew,(layer_gauge_constraint(Unew,C,n) - layer_gauge_constraint(Uold,C,n))/C.a)
@inline function _shift_time_slot(U,Δ)
    z = zero(Data.Number)
    return StateVector(U.ψ,U.ψx,U.ψy,U.ψz,U.Ψ - FourVector(Δ,z,z,z))
end
# H at a flat-block point; only a 4-potential repair reads it.
@inline _seed_gauge_value(::Val{:none},gauge,xμ) = zero(Data.Number)
@inline _seed_gauge_value(::Val,gauge,xμ) = gauge_value(gauge,xμ)

"""
    discrete_seed_cube!(U, Φ, op, params, repair::Val, gauge, t)

Discrete-gradient seed at every evolved cube point (`Φ` the excision level
set, or `nothing` without excision), with the RHS's fast/slow branch split.
"""
function discrete_seed_cube!(U,Φ,op,params,repair::Val,gauge,t)
    @unpack n, h, l = params
    bw1 = max_boundary_width(op) + 1
    Threads.@threads for zi in 1:n
        for yi in 1:n, xi in 1:n
            inds = (xi,yi,zi)
            φ = Φ === nothing ? Data.Number(Inf) : Φ[inds...]
            φ <= 0 && continue
            Uc = U[inds...]
            g = if φ > bw1
                Ux,Uy,Uz = slice_inner_array(op,U,Uc,params,inds)
                Grad(op,fψ,Ux,Uy,Uz,params,inds...)
            else
                int_data = find_boundary(op,Φ,φ,inds,params)
                Ux,Uy,Uz = slice_inner_array(op,U,Uc,params,int_data,inds)
                Grad(op,fψ,Ux,Uy,Uz,params,int_data,xi,yi,zi)
            end
            x,y,z = coord(inds,h,l)
            H = _seed_gauge_value(repair,gauge,FourVector(t,x,y,z))
            U[inds...] = _repair_flat_gauge(repair,_with_gradient(Uc,g),Uc,H)
        end
    end
    return U
end

"""
    discrete_seed_shell!(O, Λ, Λi, op, params, radial_extent, angular_extent, repair::Val, gauge, t)

Discrete-gradient seed at every node of a flat (Cauchy) cubed-sphere shell:
shell 1 without an embedded layer, a finite-radius shell 2, the body shells.
"""
function discrete_seed_shell!(O,Λ,Λi,op,params,radial_extent,angular_extent,repair::Val,gauge,t)
    Threads.@threads for ri in 1:radial_extent
        for block in 1:6, pi in 1:angular_extent, qi in 1:angular_extent
            inds = (block,ri,pi,qi)
            Oc = O[inds...]
            Or,Op,Oq = slice_outer_array(op,O,Oc,params,radial_extent,angular_extent,inds)
            Ds,Dp,Dq = BGrad(op,fψ,Or,Op,Oq,params,radial_extent,angular_extent,inds)
            g = _seed_cartesian_gradient(ThreeTensor(Tuple(Λi[inds...])),Ds,Dp,Dq)
            x = Λ[inds...].x
            H = _seed_gauge_value(repair,gauge,FourVector(t,x[1],x[2],x[3]))
            O[inds...] = _repair_flat_gauge(repair,_with_gradient(Oc,g),Oc,H)
        end
    end
    return O
end

"""
    discrete_seed_layer!(O, Λi, coefficients, normal, op, params, radial_extent, angular_extent, repair::Val)

Discrete-gradient seed at every node of a hyperboloidal layer, `D_i` set to
`Λi·D_a u` as `layer_gradient_rate` measures it. `coefficients(inds)` and
`normal(inds)` return the node's layer coefficients and compact radial normal
(per point for the embedded layer, per radius for shell 2).
"""
function discrete_seed_layer!(O,Λi,coefficients,normal,op,params,radial_extent,angular_extent,repair::Val)
    Threads.@threads for ri in 1:radial_extent
        for block in 1:6, pi in 1:angular_extent, qi in 1:angular_extent
            inds = (block,ri,pi,qi)
            Oc = O[inds...]
            Or,Op,Oq = slice_outer_array(op,O,Oc,params,radial_extent,angular_extent,inds)
            Ds,Dp,Dq = BGrad(op,fψ,Or,Op,Oq,params,radial_extent,angular_extent,inds)
            g = _seed_cartesian_gradient(ThreeTensor(Tuple(Λi[inds...])),Ds,Dp,Dq)
            O[inds...] = _repair_layer_gauge(repair,_with_gradient(Oc,g),Oc,coefficients(inds),normal(inds))
        end
    end
    return O
end
