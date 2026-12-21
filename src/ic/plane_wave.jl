# 2π computed once as a genuine Data.Number value: multiplying the
# Irrational π by a concrete Data.Number rounds directly to that precision
# in one step, unlike writing `2π` inline, which evaluates `2*π` as Float64
# first and only demotes to Data.Number afterward -- a double rounding once
# Data.Number is narrower than Float64.
const TWO_PI = 2*one(Data.Number)*π

"""
    PlaneWaveIC(; Amp=1, k0x=3/250, k0y=3/250, k0z=3/250, m=default_mass())

A plane wave, an exact solution of the Klein-Gordon equation:

```math
\\psi = A\\cos\\left[2\\pi(\\omega_0 t - k_i x^i)\\right], \\qquad
\\omega_0^2 = k_i k^i + \\left(\\frac{m}{2\\pi}\\right)^2 .
```

The components `k0x`, `k0y`, `k0z` of ``k_i`` are inverse wavelengths, without a factor
``2\\pi``. A mass `m` must equal the one given to [`solve`](@ref); by default both are read
from `WaveConfig.toml`.

Further keywords, such as `absorbing_boundary`, `two_spheres` and `shell_interface`, exist
for testing boundary conditions and body-fitted shells. With `absorbing_boundary=true` the
evolved field is no longer the plane wave, and the reported error measures the scattered
field instead.
"""
struct PlaneWaveIC <: AbstractInitialCondition
    Amp::Data.Number
    k0x::Data.Number
    k0y::Data.Number
    k0z::Data.Number
    m::Data.Number
    # Validation switch: fill the excised interior by extrapolation from the
    # exterior instead of from this IC's own exact `fU`. Qualifying that fill
    # on a problem whose interior *is* known analytically is the whole point
    # -- a sharp absorbing surface has no `fU` to check against. Defaults to
    # false, so ordinary runs are untouched.
    # Validation switch: make the excision surface perfectly absorbing
    # (OutflowExcisionBC) rather than transparent. With this on the evolution
    # is no longer the plane wave -- `fU` stays the initial and incident data,
    # but `final_L2_error` measured against it is no longer an error, it is
    # the scattered amplitude, so any convergence figure taken with this on is
    # meaningless. Defaults to false.
    absorbing_boundary::Bool
    # Impedance Z and rotation rate Ω of that absorbing surface (see
    # AbsorbingExcisionBC). Z=1, Ω=0 is plain Sommerfeld outflow; Ω≠0 makes
    # the absorption law corotating, which is what allows superradiance.
    # Ignored unless absorbing_boundary is set.
    absorber_Z::Data.Number
    absorber_Ω::Data.Number
    # Validation switch, the same idea as BinaryScalarChargeIC's field of the
    # same name: relax the outer radial boundary toward `Zero` (no incoming
    # characteristic, i.e. non-reflecting) instead of toward the exact plane
    # wave. The absorbing-surface energy test needs this -- a plane wave fed
    # in from outside injects energy forever, and there is no monotonicity
    # left to check. Defaults to true, the exact condition.
    exact_outer_bc::Bool
    # Make the EXCISION surface a two-sided SBP-SAT interface to the
    # body-fitted inner shell (InterfaceExcisionBC) instead of a boundary
    # condition. Requires `inner_shell=true`, which is where the donor data
    # comes from; with the shell off the donor is identically zero and the
    # surface would silently impose a vanishing incoming characteristic.
    #
    # ⚠ This selects the condition on the CARTESIAN cut surface only. Shell 3's
    # own inner surface at R3_in is a physical absorber and must NOT inherit it
    # -- `inner_shell_bc` (src/ic/abstract.jl) is what keeps them apart, and
    # the whole reason it exists.
    shell_interface::Bool
    # Fill the excised interior from shell 3's own
    # volume solution instead of from this IC's analytic continuation. This is
    # the setting the whole inner-shell design exists to enable -- with
    # `ExactInterior` the cube never needs the shell, so a convergence ladder
    # measured there tests the SAT alone and not the method.
    shell_interior::Bool
    # v2: excise TWO spheres, one per orbiting body, instead of one. Selects
    # `two_sphere_level_set` and, with `inner_shell=true`, a body-fitted shell
    # per body. The plane wave is the right IC to build this on: its exact
    # solution is trivial and body-independent, so any error the two-shell
    # machinery introduces is unambiguously the machinery. The real binary
    # (BinaryScalarChargeIC) confounds it with the charge physics.
    two_spheres::Bool
end
has_reference_solution(::PlaneWaveIC) = true
has_reference_solution(::VacuumWave,ic::PlaneWaveIC,mass) = ic.m == mass
supports_excision_boundary(::PlaneWaveIC) = true
supports_finite_outer_boundary(ic::PlaneWaveIC,mass) = ic.m == mass
supports_excision_boundary(ic::PlaneWaveIC,mass) = ic.m == mass
PlaneWaveIC(; Amp=one(Data.Number), k0x=Data.Number(3//250), k0y=Data.Number(3//250), k0z=Data.Number(3//250), m=default_mass(), absorbing_boundary=false, absorber_Z=one(Data.Number), absorber_Ω=zero(Data.Number), exact_outer_bc=true, shell_interface=false, shell_interior=false, two_spheres=false) =
    PlaneWaveIC(Amp,k0x,k0y,k0z,m,Bool(absorbing_boundary),
                Data.Number(absorber_Z),Data.Number(absorber_Ω),Bool(exact_outer_bc),
                Bool(shell_interface),Bool(shell_interior),Bool(two_spheres))

# The level set and everything keyed to it. A Bool FIELD rather than a type
# parameter: `level_set` is evaluated per grid point inside `Φ_update!`, so a
# type-level choice would be a second kernel specialization for no gain, while
# a field is a uniform data branch (`ic` is the same object for every thread).
#
# ⚠ BOTH methods are needed. `Φ_update!` calls `φ_of(ic,...)`, whose generic
# method forwards to the IC-FREE `φ_of(xs,t,params)` and so never reaches
# `level_set(ic,...)` at all. Defining only `level_set` leaves the level set
# silently unchanged -- caught here by a two-sphere run whose error matched the
# one-sphere run to seven digits, which is the only reason it was visible.
@inline φ_of(ic::PlaneWaveIC,xs,t,params) =
    params.excise ? level_set(ic,xs[1],xs[2],xs[3],t,params) : Data.Number(100.)

@inline level_set(ic::PlaneWaveIC,x,y,z,t,params) =
    ic.two_spheres ? two_sphere_level_set(x,y,z,t,params) :
                     sphere_level_set(x,y,z,t,params)

# The excision surface moves with whichever body a crossing belongs to, and
# `nearest_body` is the one partition every per-body quantity must agree on.
@inline crossing_velocity(ic::PlaneWaveIC,xcross,t,params,cart) =
    ic.two_spheres ?
        crossing_velocity(xcross,t,params,cart,
                          nearest_body(xcross[1],xcross[2],xcross[3],t,params)) :
        crossing_velocity(xcross,t,params,cart)

@inline excision_geometry(ic::PlaneWaveIC) =
    ic.two_spheres ? TwoSpheres() : OneSphere()

@inline interior_fill(ic::PlaneWaveIC) =
    ic.shell_interior        ? ShellInterior() :
    ExactInterior()

# Two-way Union at most, by construction: Z and Ω ride as values on one type
# rather than each spawning its own. See AbsorbingExcisionBC's docstring.
@inline excision_bc(ic::PlaneWaveIC) =
    ic.shell_interface   ? InterfaceExcisionBC() :
    ic.absorbing_boundary ? AbsorbingExcisionBC(Z=ic.absorber_Z,Ω=ic.absorber_Ω) :
                            ExactExcisionBC()

# Shell 3's inner surface takes THIS IC's own excision condition, not the
# generic absorber fallback. `shell_interface` describes the CUT surface; the
# body at R3_in is still whatever this IC says it is -- transparent by default,
# absorbing when `absorbing_boundary` is set. Without this the plane wave would
# be eaten at R3_in and `final_L2_error` would stop being an error, which is
# exactly what a convergence ladder needs it to be.
@inline inner_shell_bc(ic::PlaneWaveIC) =
    ic.absorbing_boundary ? AbsorbingExcisionBC(Z=ic.absorber_Z,Ω=ic.absorber_Ω) :
                            ExactExcisionBC()

@inline outer_bc_fU(ic::PlaneWaveIC, xμ) = ic.exact_outer_bc ? fU(ic, xμ) : Zero

@inline ω0(ic::PlaneWaveIC) = sqrt(ic.k0x^2+ic.k0y^2+ic.k0z^2+(ic.m/TWO_PI)^2)

@inline ψ_init(ic::PlaneWaveIC,x)   = ic.Amp*cos(TWO_PI*(-ω0(ic)*x[1]+ic.k0x*x[2]+ic.k0y*x[3]+ic.k0z*x[4]))

@inline ∂tψ_init(ic::PlaneWaveIC,x) = TWO_PI*ω0(ic)*ic.Amp*sin(TWO_PI*(-ω0(ic)*x[1]+ic.k0x*x[2]+ic.k0y*x[3]+ic.k0z*x[4]))
@inline ∂xψ_init(ic::PlaneWaveIC,x) = -TWO_PI*ic.k0x*ic.Amp*sin(TWO_PI*(-ω0(ic)*x[1]+ic.k0x*x[2]+ic.k0y*x[3]+ic.k0z*x[4]))
@inline ∂yψ_init(ic::PlaneWaveIC,x) = -TWO_PI*ic.k0y*ic.Amp*sin(TWO_PI*(-ω0(ic)*x[1]+ic.k0x*x[2]+ic.k0y*x[3]+ic.k0z*x[4]))
@inline ∂zψ_init(ic::PlaneWaveIC,x) = -TWO_PI*ic.k0z*ic.Amp*sin(TWO_PI*(-ω0(ic)*x[1]+ic.k0x*x[2]+ic.k0y*x[3]+ic.k0z*x[4]))

@inline ∂ttψ_init(ic::PlaneWaveIC,x) = -(TWO_PI*ω0(ic))^2*ic.Amp*cos(TWO_PI*(-ω0(ic)*x[1]+ic.k0x*x[2]+ic.k0y*x[3]+ic.k0z*x[4]))
@inline ∂txψ_init(ic::PlaneWaveIC,x) = TWO_PI^2*ω0(ic)*ic.k0x*ic.Amp*cos(TWO_PI*(-ω0(ic)*x[1]+ic.k0x*x[2]+ic.k0y*x[3]+ic.k0z*x[4]))
@inline ∂tyψ_init(ic::PlaneWaveIC,x) = TWO_PI^2*ω0(ic)*ic.k0y*ic.Amp*cos(TWO_PI*(-ω0(ic)*x[1]+ic.k0x*x[2]+ic.k0y*x[3]+ic.k0z*x[4]))
@inline ∂tzψ_init(ic::PlaneWaveIC,x) = TWO_PI^2*ω0(ic)*ic.k0z*ic.Amp*cos(TWO_PI*(-ω0(ic)*x[1]+ic.k0x*x[2]+ic.k0y*x[3]+ic.k0z*x[4]))

@inline function fU(ic::PlaneWaveIC,x)
    return StateVector(ψ_init(ic,x),∂xψ_init(ic,x),∂yψ_init(ic,x),∂zψ_init(ic,x),-∂tψ_init(ic,x))
end

@inline function ∂tfU(ic::PlaneWaveIC,x)
    return StateVector(∂tψ_init(ic,x),∂txψ_init(ic,x),∂tyψ_init(ic,x),∂tzψ_init(ic,x),-∂ttψ_init(ic,x))
end
