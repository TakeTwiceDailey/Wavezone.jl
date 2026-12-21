"""
    AbstractWaveModel

Supertype of the terms that can be added to the wave equation inside the cube. A subtype
needs a method of [`Wavezone.cartesian_source`](@ref).
"""
abstract type AbstractWaveModel end

"""
    VacuumWave()

The equation without sources. This is the default model.
"""
struct VacuumWave <: AbstractWaveModel end

"""
    CompositeWaveModel(first, second)

The sum of two models, for example an incoming wave and a scatterer. Nest it to add more.
"""
struct CompositeWaveModel{A<:AbstractWaveModel,B<:AbstractWaveModel} <:
       AbstractWaveModel
    first::A
    second::B
end

# A reference is a property of the complete PDE problem, not initial data
# alone: an analytic vacuum solution generally stops being exact as soon as a
# non-vacuum model is attached. Concrete models may opt back in when they have
# a matching analytic solution.
has_reference_solution(::AbstractWaveModel,initial_data) = false
has_reference_solution(::VacuumWave,initial_data) =
    has_reference_solution(initial_data)
has_reference_solution(model::AbstractWaveModel,initial_data,mass) =
    has_reference_solution(model,initial_data)

"""
    cartesian_source(model, U, x, t, params) -> StateVector

The term that `model` adds to the right-hand side of the first-order system at the point `x`
of the cube. Define a method for every new [`AbstractWaveModel`](@ref).

A source ``Q`` in ``\\partial_t^2\\psi - \\nabla^2\\psi + m^2\\psi = Q`` is returned as
`StateVector(0, 0, 0, 0, -Q)`, because the code evolves ``\\Psi = -\\partial_t\\psi``. The
current state is available as `U.ψ`, `U.ψx`, `U.ψy`, `U.ψz` and `U.Ψ`.

The source must vanish before it reaches the surface of the cube. With an excised region that
uses exact data, those data must solve the equation with the source included.
"""
@inline cartesian_source(::VacuumWave,U,x,t,params) = Zero
@inline cartesian_source(model::CompositeWaveModel,U,x,t,params) =
    cartesian_source(model.first,U,x,t,params) +
    cartesian_source(model.second,U,x,t,params)

# Preserve the exact arithmetic path of existing source-free problems: do
# not form an otherwise harmless `rhs + Zero` in every Cartesian grid cell.
@inline add_cartesian_source(::VacuumWave,rhs,U,x,t,params) = rhs
@inline add_cartesian_source(model::AbstractWaveModel,rhs,U,x,t,params) =
    rhs + cartesian_source(model,U,x,t,params)

"""
    supports_potential_state(model) -> Bool

Whether `model`'s `cartesian_source` is written for the 4-potential state
(`PotentialState`). Scalar models are not; a model opts in by overriding this.
"""
supports_potential_state(::AbstractWaveModel) = false
supports_potential_state(::VacuumWave) = true
supports_potential_state(model::CompositeWaveModel) =
    supports_potential_state(model.first) && supports_potential_state(model.second)

"""Host-side geometry/parameter checks for a concrete wave model."""
model_safety_checks(::AbstractWaveModel,initial_data,params,op) = nothing
composite_model_safety_checks(::Any) = nothing
function model_safety_checks(model::CompositeWaveModel,initial_data,params,op)
    model_safety_checks(model.first,initial_data,params,op)
    model_safety_checks(model.second,initial_data,params,op)
    composite_model_safety_checks(model)
    return nothing
end
