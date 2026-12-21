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

Composite spatial operator for the inner cube using a different
`AbstractSpatialOperator` per Cartesian axis. See `OuterDirectionalOperator`
for the outer cubed-sphere shell's (radial, p, q) counterpart.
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
    OuterDirectionalOperator(; radial, transverse=nothing, p=transverse, q=transverse)

Composite spatial operator for the outer cubed-sphere shell using a
different `AbstractSpatialOperator` in the radial direction than in the two
transverse (angular) directions `p`/`q` on each cubed-sphere face. Pass `p`
and `q` separately only if they genuinely need to differ from one another;
otherwise `transverse` sets both.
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
    WaveOperator(op::AbstractSpatialOperator)
    WaveOperator(inner::AbstractSpatialOperator, outer::AbstractSpatialOperator)

Pairs the spatial operator used on the inner-cube domain with the one used
on the outer cubed-sphere shell. `WaveOperator(op)` uses the same operator
for both, matching the uniform (non-composite) default behavior.
"""
struct WaveOperator{IN<:AbstractSpatialOperator,OUT<:AbstractSpatialOperator}
    inner::IN
    outer::OUT
end
WaveOperator(op::AbstractSpatialOperator) = WaveOperator(op, op)
