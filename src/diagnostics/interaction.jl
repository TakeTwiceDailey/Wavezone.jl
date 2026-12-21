"""
    InteractionDiagnosticSpec(; every=1, rotation_rate=0, normalization=1)

Record the work that the source model does on the field in the cube. Pass it to
[`solve`](@ref) as `interaction_diagnostics`; the result is an
[`InteractionDiagnostics`](@ref).

It supports [`IncomingMultipoleInjector`](@ref), [`OrbitingBinaryAbsorber`](@ref) and
their combinations, and needs `excise=false`.

- `every`: time steps between samples. The start and the end are always sampled.
- `rotation_rate`: the angular velocity ``\\Omega`` in the helical combination
  ``P_E - \\Omega P_J`` of energy and angular momentum.
- `normalization`: a factor for all powers and work. Use the same value in every diagnostic
  of an energy budget.
"""
struct InteractionDiagnosticSpec
    every::Int
    rotation_rate::Float64
    normalization::Float64
end

function InteractionDiagnosticSpec(; every::Integer=1,
                                     rotation_rate::Real=0.0,
                                     normalization::Real=1.0)
    @smart_assert every > 0 "the interaction diagnostic cadence must be positive"
    @smart_assert isfinite(rotation_rate) "rotation_rate must be finite"
    @smart_assert isfinite(normalization) && normalization > 0 "normalization must be finite and positive"
    return InteractionDiagnosticSpec(
        Int(every),Float64(rotation_rate),Float64(normalization))
end

"""
    InteractionSample

One sample of the work done in the cube, with the fields `absorber_energy_power`,
`absorber_angular_momentum_power`, `helical_dissipation_rate`, `injected_energy_power` and
`injected_angular_momentum_power`. The time series is [`InteractionDiagnostics`](@ref).
"""
struct InteractionSample
    absorber_energy_power::Float64
    absorber_angular_momentum_power::Float64
    helical_dissipation_rate::Float64
    injected_energy_power::Float64
    injected_angular_momentum_power::Float64
end

"""
    InteractionDiagnostics

Work done on the field in the cube, from [`InteractionDiagnosticSpec`](@ref). Positive values
add energy or angular momentum to the field.

Time series, one entry per sample:

- `times`
- `absorber_energy_power`, `absorber_angular_momentum_power`, `absorber_helical_power`:
  power of the absorbing bodies. The helical combination is ``P_E - \\Omega P_J``.
- `helical_dissipation_rate`: the integral of [`helical_dissipation_density`](@ref), never
  negative and equal to `-absorber_helical_power` when `rotation_rate` is the angular
  velocity of the bodies.
- `injected_energy_power`, `injected_angular_momentum_power`, `injected_helical_power`: power
  of the incoming-wave source.
- `absorber_energy_work`, `absorber_angular_momentum_work`, `absorber_helical_work`,
  `dissipated_helical_energy`, `injected_energy`, `injected_angular_momentum`,
  `injected_helical_energy`: the time integrals of the above.

Constants: `rotation_rate` and `normalization`. Angular momentum is the ``z`` component.
"""
struct InteractionDiagnostics
    times::Vector{Float64}
    absorber_energy_power::Vector{Float64}
    absorber_angular_momentum_power::Vector{Float64}
    absorber_helical_power::Vector{Float64}
    helical_dissipation_rate::Vector{Float64}
    injected_energy_power::Vector{Float64}
    injected_angular_momentum_power::Vector{Float64}
    injected_helical_power::Vector{Float64}
    absorber_energy_work::Vector{Float64}
    absorber_angular_momentum_work::Vector{Float64}
    absorber_helical_work::Vector{Float64}
    dissipated_helical_energy::Vector{Float64}
    injected_energy::Vector{Float64}
    injected_angular_momentum::Vector{Float64}
    injected_helical_energy::Vector{Float64}
    rotation_rate::Float64
    normalization::Float64
end

mutable struct InteractionHistory
    count::Int
    times::Vector{Float64}
    absorber_energy_power::Vector{Float64}
    absorber_angular_momentum_power::Vector{Float64}
    helical_dissipation_rate::Vector{Float64}
    injected_energy_power::Vector{Float64}
    injected_angular_momentum_power::Vector{Float64}
end

function InteractionHistory(nsamples::Integer)
    return InteractionHistory(
        0,zeros(nsamples),zeros(nsamples),zeros(nsamples),zeros(nsamples),
        zeros(nsamples),zeros(nsamples))
end

# The five components of StateVector are used here only as a compact,
# device-safe tuple of pointwise rates:
#   psi  -> absorber energy power
#   psix -> absorber angular-momentum power
#   psiy -> positive helical dissipation
#   psiz -> injector energy power
#   Psi  -> injector angular-momentum power
# This lets a completed timestep reuse the inactive second RK register. The
# next timestep's RK initialization overwrites that register before reading
# it, and analytic-error diagnostics (which use the same scratch) run only
# after this result has been reduced.

supports_interaction_diagnostics(::AbstractWaveModel) = false
supports_interaction_diagnostics(::VacuumWave) = true
supports_interaction_diagnostics(::OrbitingBinaryAbsorber) = true
supports_interaction_diagnostics(::IncomingMultipoleInjector) = true
supports_interaction_diagnostics(model::CompositeWaveModel) =
    supports_interaction_diagnostics(model.first) &&
    supports_interaction_diagnostics(model.second)

@inline interaction_rate_density(::VacuumWave,U,x,t,params) = Zero

Base.@propagate_inbounds @inline function interaction_rate_density(
        model::OrbitingBinaryAbsorber,U,x,t,params)
    alpha = absorber_coefficient(model,x,t)
    iszero(alpha) && return Zero
    dphi = -x[2]*U.ψx+x[1]*U.ψy
    Kpsi = -U.Ψ+model.omega*dphi
    source = alpha*Kpsi
    z = zero(source)
    return StateVector(U.Ψ*source,source*dphi,alpha*Kpsi^2,z,z)
end

Base.@propagate_inbounds @inline function interaction_rate_density(
        model::IncomingMultipoleInjector,U,x,t,params)
    source = cartesian_source(model,U,x,t,params).Ψ
    iszero(source) && return Zero
    dphi = -x[2]*U.ψx+x[1]*U.ψy
    z = zero(source)
    return StateVector(z,z,z,U.Ψ*source,source*dphi)
end

Base.@propagate_inbounds @inline function interaction_rate_density(
        model::CompositeWaveModel,U,x,t,params)
    return interaction_rate_density(model.first,U,x,t,params) +
           interaction_rate_density(model.second,U,x,t,params)
end

# Host-side validation: every absorber contributing to a composite model must
# use the same helical generator as the requested diagnostic. Injector-only
# vacuum controls deliberately accept any finite rotation rate.
validate_interaction_rotation(::AbstractWaveModel,rotation_rate) = nothing
function validate_interaction_rotation(model::OrbitingBinaryAbsorber,
                                       rotation_rate)
    scale = max(1.0,abs(Float64(model.omega)),abs(Float64(rotation_rate)))
    @smart_assert abs(Float64(model.omega)-Float64(rotation_rate)) <=
        16*eps(Float64)*scale "interaction rotation_rate must equal the binary absorber omega"
    return nothing
end
function validate_interaction_rotation(model::CompositeWaveModel,
                                       rotation_rate)
    validate_interaction_rotation(model.first,rotation_rate)
    validate_interaction_rotation(model.second,rotation_rate)
    return nothing
end

@parallel_indices (xi,yi,zi) function calculate_interaction_integrand!(
        op,model,Us,params,t,normalization)
    @unpack h,l,n = params
    U = Us[1]
    scratch = Us[2]
    inds = (xi,yi,zi)
    x,y,z = coord(inds,h,l)
    position = ThreeVector(x,y,z)

    opx = axis_op(op,Val(:x))
    opy = axis_op(op,Val(:y))
    opz = axis_op(op,Val(:z))
    sx = stencil_id(xi,n,boundary_width(opx))
    sy = stencil_id(yi,n,boundary_width(opy))
    sz = stencil_id(zi,n,boundary_width(opz))
    weight = normalization*h^3*H_table(opx)[sx]*H_table(opy)[sy]*H_table(opz)[sz]
    rates = interaction_rate_density(model,U[inds...],position,t,params)
    scratch[inds...] = StateVector(
        weight*rates.ψ,weight*rates.ψx,weight*rates.ψy,
        weight*rates.ψz,weight*rates.Ψ)
    return
end

function _interaction_sample_from_sum(total::StateVector)
    return InteractionSample(
        Float64(total.ψ),Float64(total.ψx),Float64(total.ψy),
        Float64(total.ψz),Float64(total.Ψ))
end

"""
    extract_current_interaction!(op, model, Us, params, time,
                                 normalization, host_scratch)

Evaluate and reduce the five Cartesian interaction integrands. On GPU,
`host_scratch` is the already allocated Cartesian host state used elsewhere
by `solve`; on CPU it is `nothing` and the inactive RK register is reduced
directly.
"""
function extract_current_interaction!(op,model,Us,params,time,
                                      normalization,host_scratch)
    n = params.n
    @parallel (1:n,1:n,1:n) calculate_interaction_integrand!(
        op,model,Us,params,time,Data.Number(normalization))
    @static if USE_GPU
        copy!(host_scratch.data,Us[2].data)
        return _interaction_sample_from_sum(sum(host_scratch))
    else
        return _interaction_sample_from_sum(sum(Us[2]))
    end
end

function record_interaction_sample!(history::InteractionHistory,time::Real,
                                    sample::InteractionSample)
    i = history.count+1
    @smart_assert i <= length(history.times) "too many interaction diagnostic samples"
    history.count = i
    history.times[i] = Float64(time)
    history.absorber_energy_power[i] = sample.absorber_energy_power
    history.absorber_angular_momentum_power[i] =
        sample.absorber_angular_momentum_power
    history.helical_dissipation_rate[i] = sample.helical_dissipation_rate
    history.injected_energy_power[i] = sample.injected_energy_power
    history.injected_angular_momentum_power[i] =
        sample.injected_angular_momentum_power
    return i
end

function finalize_interaction_history(history::InteractionHistory,
                                      spec::InteractionDiagnosticSpec)
    n = history.count
    times = copy(history.times[1:n])
    pEa = copy(history.absorber_energy_power[1:n])
    pJa = copy(history.absorber_angular_momentum_power[1:n])
    dissipation = copy(history.helical_dissipation_rate[1:n])
    pEi = copy(history.injected_energy_power[1:n])
    pJi = copy(history.injected_angular_momentum_power[1:n])
    omega = spec.rotation_rate
    pHa = pEa.-omega.*pJa
    pHi = pEi.-omega.*pJi
    return InteractionDiagnostics(
        times,pEa,pJa,pHa,dissipation,pEi,pJi,pHi,
        _cumulative_interpolatory_integral(times,pEa),
        _cumulative_interpolatory_integral(times,pJa),
        _cumulative_interpolatory_integral(times,pHa),
        _cumulative_interpolatory_integral(times,dissipation),
        _cumulative_interpolatory_integral(times,pEi),
        _cumulative_interpolatory_integral(times,pJi),
        _cumulative_interpolatory_integral(times,pHi),
        omega,spec.normalization)
end

function create_interaction_datasets(file,nsamples::Integer,
                                     spec::InteractionDiagnosticSpec)
    group = create_group(file,"interaction")
    datasets = (
        times=create_dataset(group,"times",datatype(Float64),dataspace((nsamples,))),
        absorber_energy_power=create_dataset(group,"absorber_energy_power",datatype(Float64),dataspace((nsamples,))),
        absorber_angular_momentum_power=create_dataset(group,"absorber_angular_momentum_power",datatype(Float64),dataspace((nsamples,))),
        absorber_helical_power=create_dataset(group,"absorber_helical_power",datatype(Float64),dataspace((nsamples,))),
        helical_dissipation_rate=create_dataset(group,"helical_dissipation_rate",datatype(Float64),dataspace((nsamples,))),
        injected_energy_power=create_dataset(group,"injected_energy_power",datatype(Float64),dataspace((nsamples,))),
        injected_angular_momentum_power=create_dataset(group,"injected_angular_momentum_power",datatype(Float64),dataspace((nsamples,))),
        injected_helical_power=create_dataset(group,"injected_helical_power",datatype(Float64),dataspace((nsamples,))),
        absorber_energy_work=create_dataset(group,"absorber_energy_work",datatype(Float64),dataspace((nsamples,))),
        absorber_angular_momentum_work=create_dataset(group,"absorber_angular_momentum_work",datatype(Float64),dataspace((nsamples,))),
        absorber_helical_work=create_dataset(group,"absorber_helical_work",datatype(Float64),dataspace((nsamples,))),
        dissipated_helical_energy=create_dataset(group,"dissipated_helical_energy",datatype(Float64),dataspace((nsamples,))),
        injected_energy=create_dataset(group,"injected_energy",datatype(Float64),dataspace((nsamples,))),
        injected_angular_momentum=create_dataset(group,"injected_angular_momentum",datatype(Float64),dataspace((nsamples,))),
        injected_helical_energy=create_dataset(group,"injected_helical_energy",datatype(Float64),dataspace((nsamples,))),
        samples_written=create_dataset(group,"samples_written",datatype(Int64),dataspace((1,))),
        integrals_finalized=create_dataset(group,"integrals_finalized",datatype(Int64),dataspace((1,))),
    )
    datasets.samples_written[1] = Int64(0)
    datasets.integrals_finalized[1] = Int64(0)
    attrs = HDF5.attributes(group)
    attrs["rotation_rate"] = spec.rotation_rate
    attrs["normalization"] = spec.normalization
    attrs["energy_power_convention"] = "work on field; absorber helical power is non-positive"
    attrs["angular_momentum_axis"] = "z"
    return (group=group,datasets=datasets)
end

function write_interaction_sample!(output,index::Integer,time::Real,
                                   sample::InteractionSample,
                                   spec::InteractionDiagnosticSpec)
    d = output.datasets
    d.times[index] = Float64(time)
    d.absorber_energy_power[index] = sample.absorber_energy_power
    d.absorber_angular_momentum_power[index] =
        sample.absorber_angular_momentum_power
    d.absorber_helical_power[index] = sample.absorber_energy_power-
        spec.rotation_rate*sample.absorber_angular_momentum_power
    d.helical_dissipation_rate[index] = sample.helical_dissipation_rate
    d.injected_energy_power[index] = sample.injected_energy_power
    d.injected_angular_momentum_power[index] =
        sample.injected_angular_momentum_power
    d.injected_helical_power[index] = sample.injected_energy_power-
        spec.rotation_rate*sample.injected_angular_momentum_power
    d.samples_written[1] = Int64(index)
    HDF5.flush(output.group)
    return nothing
end

function write_interaction_integrals!(output,
                                      diagnostics::InteractionDiagnostics)
    d = output.datasets
    d.absorber_energy_work[:] = diagnostics.absorber_energy_work
    d.absorber_angular_momentum_work[:] =
        diagnostics.absorber_angular_momentum_work
    d.absorber_helical_work[:] = diagnostics.absorber_helical_work
    d.dissipated_helical_energy[:] = diagnostics.dissipated_helical_energy
    d.injected_energy[:] = diagnostics.injected_energy
    d.injected_angular_momentum[:] = diagnostics.injected_angular_momentum
    d.injected_helical_energy[:] = diagnostics.injected_helical_energy
    d.integrals_finalized[1] = Int64(1)
    HDF5.flush(output.group)
    return nothing
end
