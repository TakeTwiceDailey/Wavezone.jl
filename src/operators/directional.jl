# Composite spatial operators: choosing a different scheme per axis/region.
#
# Motivating case: the outer (cubed-sphere) shell using a dispersion-preserving
# operator in the radial direction while the transverse (p, q) directions use
# a different family, e.g.
#
#   WaveOperator(Asymmetric(DP84()), OuterDirectionalOperator(radial=Asymmetric(DP63Dispersive()), transverse=Asymmetric(DP63())))
#
# A bare (non-composite) operator continues to mean "the same scheme
# everywhere" -- WaveOperator(op) wraps it as both the inner-cube and
# outer-shell choice, matching today's uniform behavior.

"""
    DirectionalOperator(; x, y, z)

Different operators along the three axes of the cube.
"""
struct DirectionalOperator{OX<:AbstractSpatialOperator,OY<:AbstractSpatialOperator,OZ<:AbstractSpatialOperator} <: AbstractSpatialOperator
    x::OX
    y::OY
    z::OZ
end
DirectionalOperator(; x, y, z) = DirectionalOperator(x, y, z)

@inline axis_op(op::DirectionalOperator, ::Val{:x}) = op.x
@inline axis_op(op::DirectionalOperator, ::Val{:y}) = op.y
@inline axis_op(op::DirectionalOperator, ::Val{:z}) = op.z
@inline max_boundary_width(op::DirectionalOperator) = max(boundary_width(op.x), boundary_width(op.y), boundary_width(op.z))
@inline region_alpha_min(op::DirectionalOperator) = min(alpha_range(op.x)[1], alpha_range(op.y)[1], alpha_range(op.z)[1])

"""
    OuterDirectionalOperator(; radial, transverse)
    OuterDirectionalOperator(; radial, p, q)

Different operators along the radial and the angular directions of the outer patches. `p`
and `q` set the two angular directions separately.
"""
struct OuterDirectionalOperator{OR<:AbstractSpatialOperator,OP<:AbstractSpatialOperator,OQ<:AbstractSpatialOperator} <: AbstractSpatialOperator
    radial::OR
    p::OP
    q::OQ
end
# p and q (the two angular directions on each cubed-sphere face) usually share
# one "transverse" choice by symmetry; pass p and q separately only if they
# genuinely need to differ. (Julia keyword-only constructors can't be
# overloaded on keyword name alone -- a later same-arity method definition
# would silently replace an earlier one -- so this is one method with `p`/`q`
# defaulting from `transverse`.)
function OuterDirectionalOperator(; radial, transverse=nothing, p=transverse, q=transverse)
    (p === nothing || q === nothing) && throw(ArgumentError("OuterDirectionalOperator requires either `transverse`, or both `p` and `q`"))
    OuterDirectionalOperator(radial, p, q)
end

@inline axis_op(op::OuterDirectionalOperator, ::Val{:radial}) = op.radial
@inline axis_op(op::OuterDirectionalOperator, ::Val{:p})      = op.p
@inline axis_op(op::OuterDirectionalOperator, ::Val{:q})      = op.q
@inline max_boundary_width(op::OuterDirectionalOperator) = max(boundary_width(op.radial), boundary_width(op.p), boundary_width(op.q))

"""
    WaveOperator(op)
    WaveOperator(inner, outer)

The operators for the whole grid: `inner` for the cube and `outer` for the outer patches.
With one argument, both use the same operator.

`inner` can be a [`DirectionalOperator`](@ref) and `outer` an
[`OuterDirectionalOperator`](@ref).
"""
struct WaveOperator{IN<:AbstractSpatialOperator,OUT<:AbstractSpatialOperator}
    inner::IN
    outer::OUT
end
WaveOperator(op::AbstractSpatialOperator) = WaveOperator(op, op)
