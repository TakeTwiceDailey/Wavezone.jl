"""
    incoming_profile_energy(profile; quadrature_order=128)

Canonical energy carried inward by the exact advanced-time multipole
`profile`.  For the rotating sectoral modes used by the scattering setup,
`m != 0`, angular integration and integration by parts reduce the flux
through any source-free sphere to

```math
E_{\\rm in}=\\frac12\\int_{v_-}^{v_+}
             |f^{(\\ell+1)}(v)|^2\\,dv.
```

Here `f` is the complex generating profile and `(v_-,v_+)` is its compact
support.  The factor `1/2` converts the normalized complex spherical
harmonic to the real evolved field.  For the supported axisymmetric
monopole, whose spherical harmonic is real, the corresponding expression is
`integral(real(f'(v))^2, v)`.

The result is independent of the injection-annulus radii and of the
worldtube radius.  It is therefore an evolution-independent normalization
for comparing an injector-only run's cleared energy at future null infinity.
`quadrature_order` is the Gauss--Legendre order on each smooth piece of the
profile; increasing it gives a direct quadrature-convergence check.
"""
function incoming_profile_energy(
        profile::AbstractIncomingMultipoleIC;
        quadrature_order::Integer=128)
    quadrature_order > 0 ||
        throw(ArgumentError("quadrature_order must be positive"))

    nodes,weights = gausslegendre(Int(quadrature_order))
    breakpoints = _incoming_energy_breakpoints(profile)
    derivative_index = Int(profile.ell)+2 # tuple index of f^(ell+1)
    rotating_mode = !iszero(profile.m)

    energy = 0.0
    for interval in 1:(length(breakpoints)-1)
        left = Float64(breakpoints[interval])
        right = Float64(breakpoints[interval+1])
        midpoint = (left+right)/2
        half_width = (right-left)/2
        subtotal = 0.0
        @inbounds for i in eachindex(nodes)
            v = midpoint+half_width*nodes[i]
            derivative = _incoming_envelope_derivatives(profile,v)[derivative_index]
            density = rotating_mode ? abs2(derivative)/2 : real(derivative)^2
            subtotal += weights[i]*Float64(density)
        end
        energy += half_width*subtotal
    end
    return energy
end

# Splitting at every analytic join avoids asking one quadrature panel to
# resolve a piecewise-polynomial tone envelope.  The smooth compact bump is
# split at its center, where its shortest variation scale changes side.
@inline function _incoming_energy_breakpoints(
        profile::IncomingMultipolePulseIC)
    support_start,support_stop = incoming_profile_support(profile)
    return (support_start,profile.center,support_stop)
end

@inline function _incoming_energy_breakpoints(
        profile::IncomingMultipoleToneBurstIC)
    support_start,support_stop = incoming_profile_support(profile)
    half_plateau = profile.plateau_width/2
    return (support_start,profile.center-half_plateau,
            profile.center+half_plateau,support_stop)
end
