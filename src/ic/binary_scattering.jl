# Scattering of an analytic incident wave by the orbiting absorbing binary, in
# the scattered-field formulation (arXiv:2612.12985 Sec. "Incident waves").
#
# The evolved field is the scattered part ψ_s = ψ - ψ_inc. It starts from
# zero, satisfies the source-free equations, and is driven only through the
# absorbing condition on the bodies, which holds for the total field and so
# carries the incident wave as data. The incident wave is never discretized.

"""
    BinaryScatteringIC(incident; R=21, ω=0.5/21, φ=0, spin=0,
                       Z=1, κ=nothing, θ=π, κg=0, γ0=0, layer=InertialPotential())

A scattering problem for the binary of the convergence tests: two excised
bodies on a circle of radius `R` at phases `ω t + φ` and `ω t + φ + π`, each
wrapped by a body-fitted shell whose inner surface is an absorbing condition
for the TOTAL field `ψ_s + ψ_inc`. The evolved field is the scattered part
`ψ_s`, with zero initial data.

`incident` selects the field:
- `RegularScalarDipole` evolves the scalar wave. The bodies carry
  `AbsorbingExcisionBC(Z, Ω = spin, incident)`: `Z = 1` absorbs totally,
  `Z = 0` is the reflecting (Dirichlet) control.
- `RegularHertzDipole` evolves the 4-potential in Lorenz gauge (damped at
  `γ0`). The bodies carry `RotatingMaxwellBC(κ, θ, κg, Ω = spin, incident)`:
  `κ = 0` absorbs totally, `κ = 1, θ = π` is the conducting control. `κ`
  defaults to `(1-Z)/(1+Z)`.

`spin` is the bodies' rotation about their own centers: `0` for the
translating production bodies, `ω` for the corotating comparison.

`formulation = :total` is the reference for the scattered-field formulation,
for an incident pulse short enough to fit in the Cartesian block at `t = 0`:
the evolved field is then the TOTAL field, seeded with the incident wave, and
the bodies carry the homogeneous condition. The two formulations solve the
same problem, so `ψ_total = ψ_inc + ψ_s` up to discretization error.
"""
struct BinaryScatteringIC{I<:AbstractIncidentWave,O<:BinaryScalarChargeIC,B<:AbstractExcisionBC,
                          G,F,TOTAL} <: AbstractInitialCondition
    incident::I
    orbit::O
    inner_bc::B
    gauge::G
    layer::F
end

function BinaryScatteringIC(incident::AbstractIncidentWave; R=21.0, ω=0.5/21, φ=0.0, spin=0.0,
                            Z=1.0, κ=nothing, θ=π, κg=0.0, γ0=0.0,
                            layer::AbstractPotentialLayerForm=InertialPotential(),
                            formulation::Symbol=:scattered)
    @smart_assert formulation in (:scattered,:total) "formulation must be :scattered or :total, got :$formulation"
    total = formulation === :total
    data = total ? NoIncident() : incident
    orbit = BinaryScalarChargeIC(; q=0.0, R=R, ω=ω, φ=φ, m=0.0, seed=:zero,
                                 two_spheres=true, shell_interface=true, shell_interior=true)
    if state_type(incident) === PotentialState
        κv = κ === nothing ? (1-Z)/(1+Z) : κ
        bc = RotatingMaxwellBC(κ=κv, θ=θ, κg=κg, Ω=spin, incident=data)
        gauge = with_damping(LorenzGauge(), γ0)
        return BinaryScatteringIC{typeof(incident),typeof(orbit),typeof(bc),typeof(gauge),typeof(layer),total}(
            incident, orbit, bc, gauge, layer)
    end
    @smart_assert κ === nothing "κ sets the electromagnetic condition; the scalar absorber takes Z"
    bc = AbsorbingExcisionBC(Z=Z, Ω=spin, incident=data)
    return BinaryScatteringIC{typeof(incident),typeof(orbit),typeof(bc),Nothing,Nothing,total}(
        incident, orbit, bc, nothing, nothing)
end

"""Whether the evolved field is the total field (`formulation = :total`)."""
evolves_total_field(::BinaryScatteringIC{I,O,B,G,F,TOTAL}) where {I,O,B,G,F,TOTAL} = TOTAL
scattered_incident(ic::BinaryScatteringIC) = evolves_total_field(ic) ? NoIncident() : ic.incident

state_type(ic::BinaryScatteringIC) = state_type(ic.incident)
gauge_source(ic::BinaryScatteringIC{<:RegularHertzDipole}) = ic.gauge
potential_layer_form(ic::BinaryScatteringIC{<:RegularHertzDipole}) = ic.layer
supports_hyperboloidal_layer(::BinaryScatteringIC) = true
# Scattered: ψ_s = 0. Total: the incident wave itself, which the safety check
# confines to the Cartesian block, so the layer starts empty either way.
@inline seed_fU(ic::BinaryScatteringIC,x) =
    evolves_total_field(ic) ? incident_fU(ic.incident,x) : zero(state_type(ic))
@inline hyperboloidal_seed_fU(ic::BinaryScatteringIC,x_tau,coeff) = zero(state_type(ic))

"""
    incident_fU(ic::BinaryScatteringIC, xμ)

The incident wave's state at `xμ`, which the diagnostics add to the evolved
scattered field to form the total field.
"""
@inline incident_fU(ic::BinaryScatteringIC,xμ) = incident_fU(ic.incident,xμ)

@inline φ_of(ic::BinaryScatteringIC,xs,t,params) = φ_of(ic.orbit,xs,t,params)
@inline level_set(ic::BinaryScatteringIC,x,y,z,t,params) = level_set(ic.orbit,x,y,z,t,params)
@inline crossing_velocity(ic::BinaryScatteringIC,xcross,t,params,cart) =
    crossing_velocity(ic.orbit,xcross,t,params,cart)
@inline excision_geometry(ic::BinaryScatteringIC) = excision_geometry(ic.orbit)
@inline normalized_level_set(ic::BinaryScatteringIC) = normalized_level_set(ic.orbit)
# Constants, as for `BinaryAbsorberPotentialIC`: no branch may reach `fU`,
# which this IC does not have.
@inline interior_fill(::BinaryScatteringIC) = ShellInterior()
@inline excision_bc(::BinaryScatteringIC) = InterfaceExcisionBC()
@inline inner_shell_bc(ic::BinaryScatteringIC) = ic.inner_bc
orbit_params(ic::BinaryScatteringIC,R_orbit) = orbit_params(ic.orbit,R_orbit)
excision_safety_checks(ic::BinaryScatteringIC,params,op) = excision_safety_checks(ic.orbit,params,op)

"""
    incident_on_bodies(ic, params, t; npoints=24) -> Float64

The largest magnitude of the incident state on the two bodies' absorbing
surfaces at time `t`, sampled on a latitude-longitude grid. The scattered
field starts from zero, which is consistent only if this is negligible at the
initial time.
"""
function incident_on_bodies(ic::BinaryScatteringIC,params,t; npoints::Integer=24)
    mag(U::ScalarState) = maximum(abs, (U.ψ,U.ψx,U.ψy,U.ψz,U.Ψ))
    mag(U::PotentialState) = maximum(c -> maximum(abs,c), (U.ψ,U.ψx,U.ψy,U.ψz,U.Ψ))
    ω, R, φ = ic.orbit.ω, ic.orbit.R, ic.orbit.φ
    Rin = params.R3_in
    worst = 0.0
    for body in 0:1
        ph = ω*t + φ + body*π
        c = (R*cos(ph), R*sin(ph), 0.0)
        for i in 1:npoints, j in 1:2npoints
            θ = π*(i-0.5)/npoints; λ = π*(j-0.5)/npoints
            x = (c[1]+Rin*sin(θ)*cos(λ), c[2]+Rin*sin(θ)*sin(λ), c[3]+Rin*cos(θ))
            U = incident_fU(ic,SVector(Data.Number(t),x[1],x[2],x[3]))
            worst = max(worst, Float64(mag(U)))
        end
    end
    return worst
end

# Relative to the incident's peak on the bodies over its passage.
const INCIDENT_INITIAL_TOL = 1e-10

function initial_data_safety_checks(ic::BinaryScatteringIC,params,op)
    @smart_assert params.excise && params.inner_shell "the scattering binary needs excise=true and inner_shell=true"
    @smart_assert iszero(params.m) "the incident waves solve the massless equations"
    # The bodies' material velocity must be timelike over the whole shell.
    vmax = abs(ic.orbit.ω*ic.orbit.R) + abs(Float64(ic.inner_bc.Ω))*params.R3_out
    @smart_assert vmax < 1 "the bodies' material velocity reaches $vmax >= 1 on the shell"
    # ψ_s = 0 initially is consistent only if the incident has not reached the
    # bodies. Compare with its size there once it has: at the time the
    # advanced profile's center reaches the orbit radius.
    lo,hi = incoming_profile_support(ic.incident.profile)
    t_peak = 0.5*(lo+hi) - ic.orbit.R
    at0 = incident_on_bodies(ic,params,0.0)
    peak = incident_on_bodies(ic,params,t_peak)
    @smart_assert peak > 0 "the incident wave vanishes on the bodies at its own passage (t=$(t_peak)); check the profile"
    @smart_assert at0 <= INCIDENT_INITIAL_TOL*peak "the incident wave is already on the bodies at t=0 ($(at0) against $(peak) at its passage): the scattered field cannot start from zero; move the profile's support outward"
    if evolves_total_field(ic)
        # The total field is seeded with the incident, which must then lie in
        # the Cartesian block: its advanced support at t = 0 is lo < r < hi,
        # and its outgoing half has not started (u = -r < lo).
        @smart_assert lo > 0 "the total-field reference needs the profile's support to exclude the origin at t=0"
        prof = ic.incident.profile
        @smart_assert !(prof isa PolynomialPulseIC && prof.integrated) "the total-field reference seeds the incident as initial data, which an envelope=:Fprime profile (not compact) cannot be"
        @smart_assert hi < params.l/2 "the total-field reference needs the incident pulse inside the cube's inscribed sphere at t=0 (support ends at r=$(hi), half-width $(params.l/2))"
    end
    return nothing
end
