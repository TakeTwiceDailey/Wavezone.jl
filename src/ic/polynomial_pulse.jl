# A compact polynomial incoming profile (the spherical-symmetry paper's pulse, raised
# in order): with z = (v - center)/halfwidth,
#
#     f(v) = amplitude (1 - z²)^k exp(-i frequency (v - center) + i phase),  |z| < 1,
#
# and zero outside. The envelope is C^(k-1): its k-th derivative jumps at |z| = 1.
# The incident fields sit up to three derivatives above f (the EM gradients reach
# G''') and the near-center quadrature uses f⁽⁵⁾, so the default k = 10 leaves the
# fields several orders smoother than the fifth-order D9-4 pair needs.

# With `envelope = :Fprime` the polynomial is the RADIATION field instead: F' is the
# pulse above and F = ∫F' rises to the constant C = ∫F' dv after it. For the dipole,
# whose radiation field is F'(u) (not F as for the monopole), this removes the
# zero-mean constraint that compact F imposes, and the incident spectrum's weight
# drops from ω⁴ to ω² (arXiv:2612.12985 Eq. polynomial-pulse). The constant leaves a static
# near-zone dipole -C Y/r² between the incoming and outgoing halves, which never
# reaches radii r < (pulse length)/2.

const POLY_PULSE_QUADRATURE = 24

"""
    PolynomialPulseIC(; amplitude=1, center, halfwidth, order=10,
                        frequency=0, phase=0, ell=1, m=1, envelope=:F)

A compact incoming multipole profile `f(v) = A (1 - z²)^k e^{-iω₀(v-v₀)+iφ}`,
`z = (v - v₀)/σ`, supported on `|v - v₀| < σ` (`center = v₀`,
`halfwidth = σ`, `order = k`, `frequency = ω₀`). Its envelope is `C^(k-1)`
with exact derivatives of every order, and its Fourier transform is the
closed form `∝ j_k(ωσ)/(ωσ)^k` shifted by the carrier, so the band content can
be designed analytically.

Like the other `AbstractIncomingMultipoleIC` profiles it serves as initial data
(advanced dipole, when the support fits in the cube) and as the profile of the
scattered-field incident waves (`RegularScalarDipole`, `RegularHertzDipole`).
A real profile (`frequency = 0`) gives a standing, non-rotating pattern: equal
`m = ±1` content.

`envelope = :Fprime` places the polynomial on `f'` instead, the dipole's radiation
field: `f(v) = ∫_{v₀-σ}^{v} P`, with `P` the pulse above, rising to the constant
`C = ∫P` after the support. `f` is then evaluated by Gauss-Legendre quadrature of
`P`. Such a profile is not compact, so it serves only as the profile of the
scattered-field incident waves, not as initial data.
"""
struct PolynomialPulseIC <: AbstractIncomingMultipoleIC
    amplitude::Data.Number
    center::Data.Number
    halfwidth::Data.Number
    frequency::Data.Number
    phase::Data.Number
    order::Int8
    ell::Int8
    m::Int8
    # envelope = :Fprime: f' is the polynomial pulse; C = ∫f' and the rule for f.
    integrated::Bool
    total_re::Data.Number
    total_im::Data.Number
    nodes::NTuple{POLY_PULSE_QUADRATURE,Float64}
    weights::NTuple{POLY_PULSE_QUADRATURE,Float64}
end

function PolynomialPulseIC(; amplitude=one(Data.Number), center, halfwidth,
                             order::Integer=10, frequency=zero(Data.Number), phase=zero(Data.Number),
                             ell::Integer=1, m::Integer=1, envelope::Symbol=:F)
    values = (amplitude,center,halfwidth,frequency,phase)
    @smart_assert all(isfinite,values) "polynomial-pulse parameters must be finite"
    @smart_assert halfwidth > 0 "halfwidth must be positive"
    @smart_assert center > halfwidth "center must exceed halfwidth so the support excludes the origin"
    @smart_assert frequency >= 0 "frequency must be nonnegative"
    # f⁽⁵⁾ is evaluated pointwise (src/ic/scattering_incident.jl), so it must be continuous.
    @smart_assert 6 <= order <= 40 "order must lie in 6..40 (f⁽⁵⁾ must be continuous); got $order"
    @smart_assert ((ell == 0 && m == 0) ||
                   (ell in (1,2) && abs(m) == ell)) "supported sectoral modes are (ell,m)=(0,0),(1,+/-1),(2,+/-2)"
    @smart_assert envelope in (:F,:Fprime) "envelope must be :F or :Fprime, got :$envelope"
    x,w = gausslegendre(POLY_PULSE_QUADRATURE)
    base = PolynomialPulseIC(Data.Number(amplitude),Data.Number(center),Data.Number(halfwidth),
                             Data.Number(frequency),Data.Number(phase),Int8(order),Int8(ell),Int8(m),
                             false,zero(Data.Number),zero(Data.Number),Tuple(x),Tuple(w))
    envelope === :F && return base
    # C = ∫P over the support, at high order (host, once).
    xh,wh = gausslegendre(128)
    C = sum(wh[j]*_poly_pulse_value(base,base.center+base.halfwidth*xh[j]) for j in eachindex(xh))*base.halfwidth
    return PolynomialPulseIC(base.amplitude,base.center,base.halfwidth,base.frequency,base.phase,
                             base.order,base.ell,base.m,true,Data.Number(real(C)),Data.Number(imag(C)),
                             Tuple(x),Tuple(w))
end

"""Whether the polynomial is on f' (`envelope = :Fprime`)."""
envelope_on_derivative(ic::PolynomialPulseIC) = ic.integrated

# The polynomial pulse P(v) itself (complex, zero outside the support).
Base.@propagate_inbounds @inline function _poly_pulse_value(ic::PolynomialPulseIC,v)
    z = (v-ic.center)/ic.halfwidth
    zr = zero(z)
    abs(z) >= one(z) && return complex(zr,zr)
    θ = ic.phase-ic.frequency*(v-ic.center)
    return ic.amplitude*((one(z)-z)*(one(z)+z))^Int(ic.order)*complex(cos(θ),sin(θ))
end

@inline incoming_profile_support(ic::PolynomialPulseIC) = (ic.center-ic.halfwidth,ic.center+ic.halfwidth)
@inline _incoming_energy_breakpoints(ic::PolynomialPulseIC) =
    (ic.center-ic.halfwidth,ic.center,ic.center+ic.halfwidth)
# The envelope's standard deviation is σ/√(2k+3).
@inline _profile_scale(ic::PolynomialPulseIC) = ic.halfwidth/sqrt(Data.Number(2*ic.order+3))

# n-th z-derivative of (1-z)^k (1+z)^k by Leibniz' rule on the two factors. Every
# term is a product of non-negative powers, so there is no cancellation near the
# edges of the support, where (1-z²)^k itself is small.
@inline function _falling(k::Integer,j::Integer)
    p = one(Data.Number)
    for i in 0:j-1
        p *= Data.Number(k-i)
    end
    return p
end
Base.@propagate_inbounds @inline function _poly_bump_derivative(k::Integer,z,n::Integer)
    a = one(z)-z; b = one(z)+z
    s = zero(z)
    binom = one(Data.Number)
    for i in 0:n
        j = n-i
        if i <= k && j <= k
            da = (isodd(i) ? -one(z) : one(z))*_falling(k,i)*a^(k-i)
            db = _falling(k,j)*b^(k-j)
            s += binom*da*db
        end
        binom = binom*Data.Number(n-i)/Data.Number(i+1)
    end
    return s
end

Base.@propagate_inbounds @inline function _envelope_derivatives5(ic::PolynomialPulseIC,v)
    ic.integrated || return _poly_pulse_derivatives5(ic,v)
    # f' = P: shift P's derivatives up one, and integrate P for f itself.
    P0,P1,P2,P3,P4,_ = _poly_pulse_derivatives5(ic,v)
    lo = ic.center-ic.halfwidth
    zr = zero(v)
    f0 = if v <= lo
        complex(zr,zr)
    elseif v >= ic.center+ic.halfwidth
        complex(ic.total_re,ic.total_im)
    else
        half = (v-lo)/2
        acc = complex(zr,zr)
        for j in eachindex(ic.nodes)
            acc += ic.weights[j]*_poly_pulse_value(ic,lo+half*(1+ic.nodes[j]))
        end
        half*acc
    end
    return f0,P0,P1,P2,P3,P4
end

Base.@propagate_inbounds @inline function _poly_pulse_derivatives5(ic::PolynomialPulseIC,v)
    z = (v-ic.center)/ic.halfwidth
    zr = zero(z)
    cz = complex(zr,zr)
    abs(z) >= one(z) && return (cz,cz,cz,cz,cz,cz)
    k = Int(ic.order)
    iw = one(z)/ic.halfwidth
    A = ic.amplitude
    b0 = A*_poly_bump_derivative(k,z,0)
    b1 = A*_poly_bump_derivative(k,z,1)*iw
    b2 = A*_poly_bump_derivative(k,z,2)*iw^2
    b3 = A*_poly_bump_derivative(k,z,3)*iw^3
    b4 = A*_poly_bump_derivative(k,z,4)*iw^4
    b5 = A*_poly_bump_derivative(k,z,5)*iw^5
    θ = ic.phase-ic.frequency*(v-ic.center)
    return _carrier_combine(complex(cos(θ),sin(θ)),complex(zr,-ic.frequency),b0,b1,b2,b3,b4,b5)
end

Base.@propagate_inbounds @inline function _incoming_envelope_derivatives(ic::PolynomialPulseIC,v)
    f0,f1,f2,f3,_,_ = _envelope_derivatives5(ic,v)
    return f0,f1,f2,f3
end

function initial_data_safety_checks(ic::PolynomialPulseIC,params,op)
    @smart_assert !ic.integrated "a PolynomialPulseIC with envelope=:Fprime is not compact (f rises to a constant after the pulse), so it cannot be posed as initial data; use it as the profile of a scattered-field incident wave"
    support_start,support_stop = incoming_profile_support(ic)
    @smart_assert support_start > 0 "incoming profile support must exclude the origin on the initial slice"
    @smart_assert support_stop < params.l/2 "incoming profile must lie strictly inside the cube's inscribed sphere on the initial slice"
    return nothing
end
