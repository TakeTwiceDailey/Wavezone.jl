"""Supertype for pointwise modifications of the Cartesian wave equation."""
abstract type AbstractWaveModel end

"""The source-free flat wave/Klein--Gordon model used by existing problems."""
struct VacuumWave <: AbstractWaveModel end

"""
    CompositeWaveModel(first, second)

Add two independent Cartesian lower-order models.  The type is deliberately
binary (rather than storing a dynamically sized collection) so nested
composites remain immutable, concretely typed, and safe to pass to CPU/GPU
kernels.  This is useful, for example, when a prescribed incident-wave
injector is combined with a compact scattering/absorption model.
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

Pointwise lower-order source added to the Cartesian-block RHS. Models used
with Wavezone must provide this method. Sources in this interface are required
to vanish before the Cartesian/cubed-sphere interface; the shell and
layer equations therefore remain homogeneous Klein--Gordon (massless in a
hyperboloidal layer).
With `excise=true`, the IC's injected `fU`/`partial_t fU` must also satisfy
the modeled equation near the excision surface; the scattering fast path is
normally used with `excise=false`.

The return value is a first-order `StateVector` RHS. With the stored momentum
`Psi=-partial_t psi`, a second-order source
`partial_t^2 psi-Laplacian(psi)+m^2 psi=Q` contributes
`StateVector(0,0,0,0,-Q)`.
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
