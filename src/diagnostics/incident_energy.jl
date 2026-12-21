"""
    incoming_profile_energy(profile; quadrature_order=128)

The exact energy of an incoming multipole wave, for normalizing scattering experiments. For
``m\\neq0`` it is

```math
E_{\\rm in} = \\frac12\\int |f^{(\\ell+1)}(v)|^2\\,dv,
```

and for the monopole ``\\int(\\mathrm{Re}\\,f')^2\\,dv``. `quadrature_order` is the order of the
Gauss-Legendre rule on each smooth piece of the profile.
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
