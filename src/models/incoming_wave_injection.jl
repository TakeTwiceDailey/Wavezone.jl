"""
    IncomingMultipoleInjector(profile; inner_radius, outer_radius)

A source on the spherical shell `inner_radius < r < outer_radius` that creates the incoming
wave `profile`: an [`IncomingMultipolePulseIC`](@ref),
[`IncomingMultipoleToneBurstIC`](@ref) or [`PolynomialPulseIC`](@ref).

The incoming wave appears inside the shell and nothing appears outside. Waves that come back
pass through unchanged. With ``\\chi(r)`` falling smoothly from 1 to 0 across the shell, the
source is

```math
Q = (\\partial_t^2-\\nabla^2)(\\chi\\,\\psi_{\\rm in})
  = -2\\chi'\\,\\partial_r\\psi_{\\rm in}
    - \\left(\\chi''+\\frac{2\\chi'}{r}\\right)\\psi_{\\rm in}.
```

It needs a hyperboloidal layer and a massless field. `outer_radius` must be smaller than
`l/2`, and the wave must reach it only after ``t = 0``; see
[`injection_time_window`](@ref).
"""
struct IncomingMultipoleInjector{P<:AbstractIncomingMultipoleIC} <: AbstractWaveModel
    pulse::P
    inner_radius::Data.Number
    outer_radius::Data.Number
end

function IncomingMultipoleInjector(pulse::AbstractIncomingMultipoleIC;
                                     inner_radius,
                                     outer_radius)
    @smart_assert isfinite(inner_radius) && isfinite(outer_radius) "injection radii must be finite"
    @smart_assert inner_radius > 0 "inner_radius must be positive"
    @smart_assert outer_radius > inner_radius "outer_radius must exceed inner_radius"
    return IncomingMultipoleInjector(
        pulse,Data.Number(inner_radius),Data.Number(outer_radius))
end

"""
    injection_time_window(model) -> (start, stop)

The time interval in which an injector is active. `start` must be positive for a run that
begins with zero initial data.
"""
@inline injection_time_window(model::IncomingMultipoleInjector) =
    let (support_start,support_stop) = incoming_profile_support(model.pulse)
        (support_start-model.outer_radius,
         support_stop-model.inner_radius)
    end

# chi=1-s(q), q=(r-rin)/(rout-rin), with the unique degree-15 step whose
# first seven derivatives vanish at both endpoints.  Its factored first and
# second derivatives are shorter and more accurate near the endpoints than
# differentiating the expanded polynomial.
Base.@propagate_inbounds @inline function _annular_cutoff_derivatives(
        model::IncomingMultipoleInjector,r)
    z = zero(r)
    r <= model.inner_radius && return (one(r),z,z)
    r >= model.outer_radius && return (z,z,z)

    delta = model.outer_radius-model.inner_radius
    q = (r-model.inner_radius)/delta
    # Evaluate chi from the nearer endpoint.  The identity
    # 1-step(q)=step(1-q) avoids catastrophic cancellation near q=1.
    qnear = q <= Data.Number(0.5) ? q : one(q)-q
    q2 = qnear*qnear
    q4 = q2*q2
    q8 = q4*q4
    step_near = (Data.Number(6435)*q8
                 -Data.Number(40040)*q8*qnear
                 +Data.Number(108108)*q8*q2
                 -Data.Number(163800)*q8*q2*qnear
                 +Data.Number(150150)*q8*q4
                 -Data.Number(83160)*q8*q4*qnear
                 +Data.Number(25740)*q8*q4*q2
                 -Data.Number(3432)*q8*q4*q2*qnear)
    chi = q <= Data.Number(0.5) ? one(q)-step_near : step_near
    omq = one(q)-q
    chip = -Data.Number(51480)*q^7*omq^7/delta
    chipp = -Data.Number(360360)*q^6*omq^6*(one(q)-2*q)/delta^2
    return chi,chip,chipp
end

Base.@propagate_inbounds @inline function cartesian_source(
        model::IncomingMultipoleInjector,U,x,t,params)
    start,stop = injection_time_window(model)
    (t <= start || t >= stop) && return Zero

    xc,yc,zc = x[1],x[2],x[3]
    r2 = xc^2+yc^2+zc^2
    (r2 <= model.inner_radius^2 || r2 >= model.outer_radius^2) &&
        return Zero
    r = sqrt(r2)
    _,chip,chipp = _annular_cutoff_derivatives(model,r)
    iszero(chip) && iszero(chipp) && return Zero

    psi,psi_r = _incoming_field_radial(model.pulse,t,xc,yc,zc)
    iszero(psi) && iszero(psi_r) && return Zero
    Q = -(2*chip*psi_r+(chipp+2*chip/r)*psi)
    # Psi=-partial_t psi, so a wave-equation source Q enters Psi_t as -Q.
    return StateVector(zero(Q),zero(Q),zero(Q),zero(Q),-Q)
end

function model_safety_checks(model::IncomingMultipoleInjector,
                             initial_data,params,op)
    @smart_assert iszero(params.m) "the incoming partial-wave injector solves the massless wave equation"
    # ⚠ THE OBJECTION IS TO PRESCRIBED DATA, NOT TO EXCISION, and this used to
    # say `!params.excise`. The reason given was right -- an `fU` built from the
    # incident profile knows nothing about the scattered field, so feeding it to
    # the excision surface imposes the wrong characteristic -- but it rules out
    # the two conditions that consult no analytic data at all. An
    # `AbsorbingExcisionBC` reads only the OUTGOING characteristic and the
    # surface's own impedance law; an `InterfaceExcisionBC` reads the shell's
    # numerical solution across the overset interface. Both are exactly what a scattering
    # problem with no closed form needs. Stated as the property now, so a
    # configuration that acquires it is not refused for its name.
    @smart_assert !params.excise || !(excision_bc(initial_data) isa ExactExcisionBC) "incoming-wave injection cannot be combined with an EXACT excision boundary: prescribed data cannot include the unknown scattered field. Use an absorbing surface or the shell interface (absorbing_boundary / shell_interface), or excise=false"
    @smart_assert !params.excise || !(interior_fill(initial_data) isa ExactInterior) "incoming-wave injection cannot be combined with the exact interior fill, for the same reason: use shell_interior=true"
    @smart_assert !params.excise || !(inner_shell_bc(initial_data) isa ExactExcisionBC) "incoming-wave injection cannot be combined with an EXACT inner-shell boundary: that surface would be handed prescribed data that excludes the scattered field"
    @smart_assert params.hyperboloidal_layer "incoming-wave injection currently requires a hyperboloidal exterior; no finite-radius analytic SAT data exist for the unknown scattered field"
    @smart_assert model.outer_radius < params.l/2 "the injection annulus must lie strictly inside the cube's inscribed sphere"
    start,_ = injection_time_window(model)
    @smart_assert start > 0 "the target profile must vanish initially on the annulus: support_start > outer_radius"
    return nothing
end
