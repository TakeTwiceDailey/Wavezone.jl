# Per-component evaluation of scalar formulas on the 4-potential state.
#
# The 4-potential system is the scalar system with a free index `μ` (see
# `StateVector`). Most kernels are written against `StateVector` and need no
# change at all. The exceptions are formulas that pack state components into
# a Tensorial vector (`@Vec [ψx,ψy,ψz]`) or contract them with a 4-basis,
# which Tensorial cannot do with `FourVector` entries. Those are evaluated
# here ONE COMPONENT AT A TIME: the scalar method is called on the `μ`th
# projection and the four results are repacked.
#
# This is not an approximation. It performs, per component, exactly the
# floating-point operations of the scalar method, which is what lets the
# four-independent-scalars gate (FourScalarIC) demand agreement to roundoff.
#
# Applies to: the curvilinear gradient-rate algebra in the shell RHS, and the
# SAT boundary terms. For the latter, per-component evaluation imposes the
# scalar condition on every component -- with exact data (`ExactExcisionBC`,
# `outer_bc_fU = fU`) that is a valid 4-potential boundary condition, since it
# sets every incoming `U^-_μ` from the exact solution. The electromagnetic
# boundary families (gauge, constraint, radiative reflection) contract over
# `μ` and are separate methods; they do not go through this file.

"""The `μ`th scalar projection of a 4-potential state."""
@inline component(U::PotentialState,μ::Integer) =
    ScalarState(U.ψ[μ],U.ψx[μ],U.ψy[μ],U.ψz[μ],U.Ψ[μ])
@inline component(S::StaticVector{N,<:PotentialState},μ::Integer) where {N} =
    map(U->component(U,μ),S)

"""Pack four scalar states into one 4-potential state, component `μ` from the `μ`th."""
@inline pack_potential(a::ScalarState,b::ScalarState,c::ScalarState,d::ScalarState) =
    StateVector(FourVector(a.ψ, b.ψ, c.ψ, d.ψ),
                FourVector(a.ψx,b.ψx,c.ψx,d.ψx),
                FourVector(a.ψy,b.ψy,c.ψy,d.ψy),
                FourVector(a.ψz,b.ψz,c.ψz,d.ψz),
                FourVector(a.Ψ, b.Ψ, c.Ψ, d.Ψ))

"""Pack four scalar 3-tuples into one 3-tuple of `FourVector`s."""
@inline pack_potential(a::NTuple{3},b::NTuple{3},c::NTuple{3},d::NTuple{3}) =
    (FourVector(a[1],b[1],c[1],d[1]),
     FourVector(a[2],b[2],c[2],d[2]),
     FourVector(a[3],b[3],c[3],d[3]))

"""
    ComponentIC(ic, μ)

View of a 4-potential initial condition as the scalar problem carried by its
`μ`th component: analytic data are the `μ`th projection of `ic`'s, every
geometry and boundary-type trait is `ic`'s own. Used to evaluate the scalar
boundary terms per component.
"""
struct ComponentIC{IC<:AbstractInitialCondition} <: AbstractInitialCondition
    ic::IC
    μ::Int
end

@inline fU(c::ComponentIC,x) = component(fU(c.ic,x),c.μ)
@inline ∂tfU(c::ComponentIC,x) = component(∂tfU(c.ic,x),c.μ)
@inline seed_fU(c::ComponentIC,x) = component(seed_fU(c.ic,x),c.μ)
@inline outer_bc_fU(c::ComponentIC,x) = component(outer_bc_fU(c.ic,x),c.μ)
@inline φ_of(c::ComponentIC,xs,t,params) = φ_of(c.ic,xs,t,params)
@inline level_set(c::ComponentIC,x,y,z,t,params) = level_set(c.ic,x,y,z,t,params)
@inline crossing_velocity(c::ComponentIC,xcross,t,params,cart) =
    crossing_velocity(c.ic,xcross,t,params,cart)
@inline excision_geometry(c::ComponentIC) = excision_geometry(c.ic)
@inline interior_fill(c::ComponentIC) = interior_fill(c.ic)
@inline excision_bc(c::ComponentIC) = excision_bc(c.ic)
@inline inner_shell_bc(c::ComponentIC) = inner_shell_bc(c.ic)

# ---------------------------------------------------------------------------
# Per-component SAT boundary terms (the scalar condition on every component).
# ---------------------------------------------------------------------------

# SAT_out: see src/core/maxwell_boundary.jl, which dispatches on `outer_bc`
# and lands here per component for `ExactOuterBC`.

@inline component(S::Tuple,μ::Integer) = map(U->component(U,μ),S)

# The 5-argument call form forwards here through `SAT_interface`'s own default
# `vb`, so one method covers both.
@inline SAT_interface(op,U1::PotentialState,U2::PotentialState,boundary_covector,
                      params::Params,vb,γ2=params.con_damp) =
    pack_potential(ntuple(μ->SAT_interface(op,component(U1,μ),component(U2,μ),
                                           boundary_covector,params,vb,γ2),Val(4))...)

@inline SAT_inner(op,ic,U::PotentialState,boundary_covector,params,xi,t,vb) =
    SAT_inner(op,inner_shell_bc(ic),ic,U,boundary_covector,params,xi,t,vb)

# Every scalar excision condition: per component. RotatingMaxwellBC, which
# contracts over μ, has its own method (src/core/maxwell_boundary.jl).
@inline SAT_inner(op,::AbstractExcisionBC,ic,U::PotentialState,boundary_covector,params,xi,t,vb) =
    pack_potential(ntuple(μ->SAT_inner(op,ComponentIC(ic,μ),component(U,μ),
                                       boundary_covector,params,xi,t,vb),Val(4))...)

@inline SAT_line(op,ic,Uslice,params,αs,sid,inds,cart,t,
                 Udl::PotentialState,Udr::PotentialState,rl,rr) =
    pack_potential(ntuple(μ->SAT_line(op,ComponentIC(ic,μ),component(Uslice,μ),
                                      params,αs,sid,inds,cart,t,
                                      component(Udl,μ),component(Udr,μ),rl,rr),Val(4))...)

@inline BC_replace(ic,Uf::PotentialState,params,inds,cart,t) =
    pack_potential(ntuple(μ->BC_replace(ComponentIC(ic,μ),component(Uf,μ),
                                        params,inds,cart,t),Val(4))...)
@inline hyperboloidal_fU(c::ComponentIC,x_tau,coeff) =
    component(hyperboloidal_fU(c.ic,x_tau,coeff),c.μ)
