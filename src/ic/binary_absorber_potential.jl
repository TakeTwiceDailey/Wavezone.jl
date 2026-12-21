# The absorbing binary for electromagnetic scattering:
# zero 4-potential data, two excised
# spheres on a circular orbit wrapped by body-fitted shells, and the rotating
# Maxwell family on each shell's inner surface. Radiation is supplied by a
# source model (IncomingPotentialDipoleInjector).

"""
    BinaryAbsorberPotentialIC(; R=21, ω=0.022, φ=0, κ=0, θ=π, κg=0,
                                γ0=0, layer=InertialPotential())

Zero initial 4-potential, with two bodies at phases `ω t + φ` and
`ω t + φ + π` on a circle of radius `R`. Each body is excised, wrapped by an
overset shell (`two_spheres`, `shell_interface`, `shell_interior`), and its
inner surface carries `RotatingMaxwellBC(κ, θ, κg, Ω = ω)`.

- `κ = 0`: a totally absorbing surface in the corotating frame (`Z = 1`).
- `κ = 1, θ = π`: a corotating perfect conductor, the reflecting control.
- `ω = 0`: static bodies (the static control); the condition is then the
  static family.

The bodies corotate with synchronous spin, which is what makes `K` the
surface's rest frame and the helical identity exact. The kinematics, level set
and excision traits are a charge-free `BinaryScalarChargeIC`'s.

The default `layer` is `InertialPotential()`, the formulation with a scri
energy-flux diagnostic. The default `γ0 = 0` leaves the gauge undamped;
damping (`γ0 > 0`) also runs in the moving shells (`∂tO_shift`).
"""
struct BinaryAbsorberPotentialIC{O<:BinaryScalarChargeIC,B<:RotatingMaxwellBC,G<:AbstractGaugeSource,
                                 F<:AbstractPotentialLayerForm} <: AbstractInitialCondition
    orbit::O
    inner_bc::B
    gauge::G
    layer::F
end

function BinaryAbsorberPotentialIC(; R=21.0, ω=0.022, φ=0.0, κ=0.0, θ=π, κg=0.0,
                                   γ0=0.0, layer::AbstractPotentialLayerForm=InertialPotential())
    orbit = BinaryScalarChargeIC(; q=0.0, R=R, ω=ω, φ=φ, m=0.0, seed=:zero,
                                 two_spheres=true, shell_interface=true, shell_interior=true)
    return BinaryAbsorberPotentialIC(orbit, RotatingMaxwellBC(κ=κ, θ=θ, κg=κg, Ω=ω),
                                     with_damping(LorenzGauge(), γ0), layer)
end

state_type(::BinaryAbsorberPotentialIC) = PotentialState
gauge_source(ic::BinaryAbsorberPotentialIC) = ic.gauge
potential_layer_form(ic::BinaryAbsorberPotentialIC) = ic.layer
supports_hyperboloidal_layer(::BinaryAbsorberPotentialIC) = true
@inline seed_fU(::BinaryAbsorberPotentialIC,x) = zero(PotentialState)
@inline hyperboloidal_seed_fU(::BinaryAbsorberPotentialIC,x_tau,coeff) = zero(PotentialState)

@inline φ_of(ic::BinaryAbsorberPotentialIC,xs,t,params) = φ_of(ic.orbit,xs,t,params)
@inline level_set(ic::BinaryAbsorberPotentialIC,x,y,z,t,params) = level_set(ic.orbit,x,y,z,t,params)
@inline crossing_velocity(ic::BinaryAbsorberPotentialIC,xcross,t,params,cart) =
    crossing_velocity(ic.orbit,xcross,t,params,cart)
@inline excision_geometry(ic::BinaryAbsorberPotentialIC) = excision_geometry(ic.orbit)
@inline normalized_level_set(ic::BinaryAbsorberPotentialIC) = normalized_level_set(ic.orbit)
# Constants, not the orbit's: `BinaryScalarChargeIC` picks these from runtime
# fields, so a kernel compiles every branch, including the exact-data ones that
# call `fU` -- which this IC does not have (no solution exists once a wave is
# injected). On the CPU the branch is never taken; the GPU compiler refuses it.
@inline interior_fill(::BinaryAbsorberPotentialIC) = ShellInterior()
@inline excision_bc(::BinaryAbsorberPotentialIC) = InterfaceExcisionBC()
@inline inner_shell_bc(ic::BinaryAbsorberPotentialIC) = ic.inner_bc
orbit_params(ic::BinaryAbsorberPotentialIC,R_orbit) = orbit_params(ic.orbit,R_orbit)
excision_safety_checks(ic::BinaryAbsorberPotentialIC,params,op) = excision_safety_checks(ic.orbit,params,op)

function initial_data_safety_checks(ic::BinaryAbsorberPotentialIC,params,op)
    @smart_assert params.excise && params.inner_shell "the absorbing binary needs excise=true and inner_shell=true"
    # K must be timelike over the whole shell, not only the absorbing surface:
    # the shell grid moves with the body and the basis is built at its points.
    ρmax = ic.orbit.R + params.R3_out
    @smart_assert abs(ic.orbit.ω)*ρmax < 1 "the helical Killing vector is spacelike on the shell: |Ω|(R + R3_out) = $(abs(ic.orbit.ω)*ρmax) ≥ 1"
    return nothing
end
