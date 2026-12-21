"""
    ZeroInitialData()

Identically zero Cauchy and hyperboloidal initial data.  This is the natural
seed for a problem in which incident radiation is created later by a compact
Cartesian source model.
"""
struct ZeroInitialData <: AbstractInitialCondition end

supports_hyperboloidal_layer(::ZeroInitialData) = true
@inline seed_fU(::ZeroInitialData,x) = Zero
@inline hyperboloidal_seed_fU(::ZeroInitialData,x_tau,coeff) = Zero

"""Common dispatch point for exact advanced-time multipole profiles."""
abstract type AbstractIncomingMultipoleIC <: AbstractInitialCondition end

"""
    IncomingMultipolePulseIC(; amplitude=1, center=38, width=8,
                               frequency=0.4, phase=0, ell=1, m=1)

Compact, exactly ingoing initial data for one sectoral scalar multipole.
The complex generating profile is

    f(v) = amplitude * bump((v-center)/width)
           * exp(-i*frequency*(v-center) + i*phase),  v=t+r,

and the real evolved field is obtained from
`(partial_x + i*sign(m)*partial_y)^ell [f(v)/r]`, normalized to the
standard `Y_ell,m` convention.  Supported modes are `(ell,m)=(0,0)`,
`(1,+/-1)`, and `(2,+/-2)`.  The compact shell is required to lie strictly
inside the cube's inscribed sphere, so every outer block starts at exactly
zero.

This type deliberately provides initial data only.  The advanced-time
formula is singular if analytically continued through its focus, whereas
the regular numerical Cauchy evolution focuses and re-emerges smoothly.
"""
struct IncomingMultipolePulseIC <: AbstractIncomingMultipoleIC
    amplitude::Data.Number
    center::Data.Number
    width::Data.Number
    frequency::Data.Number
    phase::Data.Number
    ell::Int8
    m::Int8
end

function IncomingMultipolePulseIC(; amplitude=one(Data.Number),
                                     center=Data.Number(38),
                                     width=Data.Number(8),
                                     frequency=Data.Number(0.4),
                                     phase=zero(Data.Number),
                                     ell::Integer=1,
                                     m::Integer=1)
    values = (amplitude,center,width,frequency,phase)
    @smart_assert all(isfinite,values) "incoming-pulse parameters must be finite"
    @smart_assert width > 0 "width must be positive"
    @smart_assert center > width "center must exceed width so the initial shell excludes the origin"
    @smart_assert frequency >= 0 "frequency must be nonnegative"
    @smart_assert ((ell == 0 && m == 0) ||
                   (ell in (1,2) && abs(m) == ell)) "supported sectoral modes are (ell,m)=(0,0),(1,+/-1),(2,+/-2)"
    return IncomingMultipolePulseIC(
        Data.Number(amplitude),Data.Number(center),Data.Number(width),
        Data.Number(frequency),Data.Number(phase),Int8(ell),Int8(m))
end

"""
    IncomingMultipoleToneBurstIC(; amplitude=1, center=1460,
                                   plateau_width=1200, ramp_width=800,
                                   frequency=0.0275, phase=0,
                                   ell=1, m=1)

Compact flat-top advanced-time multipole profile for narrow-band scattering
experiments.  With `v=t+r`, `p=plateau_width`, and `w=ramp_width`, define

    v1 = center-p/2-w,  v2 = center-p/2,
    v3 = center+p/2,    v4 = center+p/2+w.

The real envelope is zero outside `[v1,v4]`, one on `[v2,v3]`, and uses the
degree-15 `C7` smoothstep

    S(q)=6435q^8-40040q^9+108108q^10-163800q^11
         +150150q^12-83160q^13+25740q^14-3432q^15

as `S((v-v1)/w)` on turn-on and `S((v4-v)/w)` on turn-off.  The complex
generating profile is

    f(v) = amplitude * envelope(v)
           * exp(-i*frequency*(v-center)+i*phase).

All derivatives through order seven match at the four joins; the first three
are evaluated analytically for the exact incoming multipole and annular
injector machinery.  Supported modes are `(ell,m)=(0,0)`, `(1,+/-1)`, and
`(2,+/-2)`.

The long defaults are intended for `ZeroInitialData()` plus an
[`IncomingMultipoleInjector`](@ref), not as data confined inside the default
Cartesian cube.  Shorter profiles may also be used directly as initial data
when their complete support fits inside the cube's inscribed sphere.
"""
struct IncomingMultipoleToneBurstIC <: AbstractIncomingMultipoleIC
    amplitude::Data.Number
    center::Data.Number
    plateau_width::Data.Number
    ramp_width::Data.Number
    frequency::Data.Number
    phase::Data.Number
    ell::Int8
    m::Int8
end

function IncomingMultipoleToneBurstIC(;
        amplitude=one(Data.Number),center=Data.Number(1460),
        plateau_width=Data.Number(1200),ramp_width=Data.Number(800),
        frequency=Data.Number(0.0275),phase=zero(Data.Number),
        ell::Integer=1,m::Integer=1)
    values = (amplitude,center,plateau_width,ramp_width,frequency,phase)
    @smart_assert all(isfinite,values) "tone-burst parameters must be finite"
    @smart_assert plateau_width > 0 "plateau_width must be positive"
    @smart_assert ramp_width > 0 "ramp_width must be positive"
    @smart_assert center > plateau_width/2+ramp_width "tone-burst support must exclude the origin"
    @smart_assert frequency >= 0 "frequency must be nonnegative"
    @smart_assert ((ell == 0 && m == 0) ||
                   (ell in (1,2) && abs(m) == ell)) "supported sectoral modes are (ell,m)=(0,0),(1,+/-1),(2,+/-2)"
    return IncomingMultipoleToneBurstIC(
        Data.Number(amplitude),Data.Number(center),
        Data.Number(plateau_width),Data.Number(ramp_width),
        Data.Number(frequency),Data.Number(phase),Int8(ell),Int8(m))
end

Base.@propagate_inbounds @inline function incoming_profile_support(
        ic::IncomingMultipoleToneBurstIC)
    half_plateau = ic.plateau_width/2
    half_support = half_plateau+ic.ramp_width
    return ic.center-half_support,ic.center+half_support
end

"""Closed advanced-time support interval of an incoming profile."""
@inline incoming_profile_support(ic::IncomingMultipolePulseIC) =
    (ic.center-ic.width,ic.center+ic.width)

supports_hyperboloidal_layer(::AbstractIncomingMultipoleIC) = true

function initial_data_safety_checks(ic::AbstractIncomingMultipoleIC,params,op)
    support_start,support_stop = incoming_profile_support(ic)
    @smart_assert support_start > 0 "incoming profile support must exclude the origin on the initial slice"
    @smart_assert support_stop < params.l/2 "incoming profile must lie strictly inside the cube's inscribed sphere on the initial slice"
    return nothing
end

# C-infinity bump and its first three advanced-time derivatives, including
# the complex carrier.  All four values vanish identically outside support.
Base.@propagate_inbounds @inline function _incoming_envelope_derivatives(
        ic::IncomingMultipolePulseIC,v)
    z = (v-ic.center)/ic.width
    z0 = zero(z)
    complex_zero = complex(z0,z0)
    abs(z) >= one(z) && return (
        complex_zero,complex_zero,complex_zero,complex_zero)

    d = one(z)-z^2
    bump = ic.amplitude*exp(one(z)-one(z)/d)
    E1 = -2*z/d^2
    E2 = -2/d^2-8*z^2/d^3
    E3 = -24*z/d^3-48*z^3/d^4
    invw = one(z)/ic.width

    b1 = bump*E1*invw
    b2 = bump*(E1^2+E2)*invw^2
    b3 = bump*(E1^3+3*E1*E2+E3)*invw^3

    theta = ic.phase-ic.frequency*(v-ic.center)
    carrier = complex(cos(theta),sin(theta))
    lambda = complex(zero(z),-ic.frequency)
    f0 = carrier*bump
    f1 = carrier*(b1+lambda*bump)
    f2 = carrier*(b2+2*lambda*b1+lambda^2*bump)
    f3 = carrier*(b3+3*lambda*b2+3*lambda^2*b1+lambda^3*bump)
    return (f0,f1,f2,f3)
end

# Degree-15 C7 step and its first three derivatives with respect to q.  The
# value uses S(q)=1-S(1-q) on the upper half to avoid cancellation near one;
# the factored derivative forms are already accurate at both ends.
Base.@propagate_inbounds @inline function _incoming_c7_step_derivatives(q)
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
    step = q <= Data.Number(0.5) ? step_near : one(q)-step_near
    omq = one(q)-q
    step1 = Data.Number(51480)*q^7*omq^7
    step2 = Data.Number(360360)*q^6*omq^6*(one(q)-2*q)
    step3 = Data.Number(720720)*q^5*omq^5*
            (Data.Number(3)-Data.Number(13)*q+Data.Number(13)*q^2)
    return step,step1,step2,step3
end

Base.@propagate_inbounds @inline function _incoming_envelope_derivatives(
        ic::IncomingMultipoleToneBurstIC,v)
    support_start,support_stop = incoming_profile_support(ic)
    half_plateau = ic.plateau_width/2
    plateau_start = ic.center-half_plateau
    plateau_stop = ic.center+half_plateau
    z = zero(v)
    complex_zero = complex(z,z)
    (v <= support_start || v >= support_stop) && return (
        complex_zero,complex_zero,complex_zero,complex_zero)

    b0,b1,b2,b3 = if v < plateau_start
        q = (v-support_start)/ic.ramp_width
        s,s1,s2,s3 = _incoming_c7_step_derivatives(q)
        invw = inv(ic.ramp_width)
        (ic.amplitude*s,ic.amplitude*s1*invw,
         ic.amplitude*s2*invw^2,ic.amplitude*s3*invw^3)
    elseif v <= plateau_stop
        (ic.amplitude,z,z,z)
    else
        q = (support_stop-v)/ic.ramp_width
        s,s1,s2,s3 = _incoming_c7_step_derivatives(q)
        invw = inv(ic.ramp_width)
        (ic.amplitude*s,-ic.amplitude*s1*invw,
         ic.amplitude*s2*invw^2,-ic.amplitude*s3*invw^3)
    end

    theta = ic.phase-ic.frequency*(v-ic.center)
    carrier = complex(cos(theta),sin(theta))
    lambda = complex(z,-ic.frequency)
    f0 = carrier*b0
    f1 = carrier*(b1+lambda*b0)
    f2 = carrier*(b2+2*lambda*b1+lambda^2*b0)
    f3 = carrier*(b3+3*lambda*b2+3*lambda^2*b1+lambda^3*b0)
    return f0,f1,f2,f3
end

# Standard complex sectoral spherical harmonics and their Cartesian
# derivatives.  Using the complex rotating harmonic, then taking one real
# field, preserves a definite positive-frequency m sector: it is not the
# equal positive-frequency +/-m mixture produced by cos(m*phi) data.
Base.@propagate_inbounds @inline function _sectoral_harmonic_derivatives(
        ell::Int8,m::Int8,x,y,z,r)
    zr = zero(r)
    zc = complex(zr,zr)
    if ell == 0
        H = complex(inv(sqrt(Data.Number(4)*Data.Number(pi))),zr)
        return H,zc,zc,zc
    end

    nx,ny,nz = x/r,y/r,z/r
    sigma = m > 0 ? one(r) : -one(r)
    mu = complex(nx,sigma*ny)
    px,py,pz = complex(one(r),zr),complex(zr,sigma),zc
    norm = if ell == 1
        -Data.Number(sign(m))*sqrt(Data.Number(3)/(Data.Number(8)*Data.Number(pi)))
    else
        sqrt(Data.Number(15)/(Data.Number(32)*Data.Number(pi)))
    end
    H = norm*mu^ell
    prefactor = norm*ell*mu^(ell-1)/r
    Hx = prefactor*(px-mu*nx)
    Hy = prefactor*(py-mu*ny)
    Hz = prefactor*(pz-mu*nz)
    return H,Hx,Hy,Hz
end

# Radial factor G, its fixed-t radial derivative, and its time derivative.
# These are generated by the null Cartesian derivative operator applied
# ell times to f(t+r)/r.
Base.@propagate_inbounds @inline function _incoming_radial_factors(
        ic::AbstractIncomingMultipoleIC,t,r)
    f0,f1,f2,f3 = _incoming_envelope_derivatives(ic,t+r)
    if ic.ell == 0
        G = f0/r
        Gr = f1/r-f0/r^2
        Gt = f1/r
    elseif ic.ell == 1
        G = f1/r-f0/r^2
        Gr = f2/r-2*f1/r^2+2*f0/r^3
        Gt = f2/r-f1/r^2
    else
        G = f2/r-3*f1/r^2+3*f0/r^3
        Gr = f3/r-4*f2/r^2+9*f1/r^3-9*f0/r^4
        Gt = f3/r-3*f2/r^2+3*f1/r^3
    end
    return G,Gr,Gt
end

"""Internal scalar field used by analytic consistency tests and injectors."""
Base.@propagate_inbounds @inline function _incoming_pulse_scalar(
        ic::AbstractIncomingMultipoleIC,t,x,y,z)
    r = sqrt(x^2+y^2+z^2)
    iszero(r) && return zero(r)
    H,_,_,_ = _sectoral_harmonic_derivatives(ic.ell,ic.m,x,y,z,r)
    G,_,_ = _incoming_radial_factors(ic,t,r)
    return real(H*G)
end

"""Internal `(psi, partial_r psi)` pair at fixed angle and fixed time."""
Base.@propagate_inbounds @inline function _incoming_field_radial(
        ic::AbstractIncomingMultipoleIC,t,x,y,z)
    r = sqrt(x^2+y^2+z^2)
    iszero(r) && return (zero(r),zero(r))
    H,_,_,_ = _sectoral_harmonic_derivatives(ic.ell,ic.m,x,y,z,r)
    G,Gr,_ = _incoming_radial_factors(ic,t,r)
    return real(H*G),real(H*Gr)
end

Base.@propagate_inbounds @inline function seed_fU(
        ic::AbstractIncomingMultipoleIC,xmu)
    t,x,y,z = xmu[1],xmu[2],xmu[3],xmu[4]
    r = sqrt(x^2+y^2+z^2)
    iszero(r) && return Zero
    H,Hx,Hy,Hz = _sectoral_harmonic_derivatives(ic.ell,ic.m,x,y,z,r)
    G,Gr,Gt = _incoming_radial_factors(ic,t,r)
    # Avoid carrying tiny roundoff into empty blocks: the compact envelope
    # and all of its derivatives are exactly zero there.
    iszero(G) && iszero(Gr) && iszero(Gt) && return Zero

    nx,ny,nz = x/r,y/r,z/r
    psi = real(H*G)
    Dx = real(Hx*G+H*Gr*nx)
    Dy = real(Hy*G+H*Gr*ny)
    Dz = real(Hz*G+H*Gr*nz)
    Psi = -real(H*Gt)
    return StateVector(psi,Dx,Dy,Dz,Psi)
end

# The support check above guarantees that all data exterior to the Cartesian
# block, including the complete hyperboloidal layer, are identically zero.
@inline hyperboloidal_seed_fU(
    ::AbstractIncomingMultipoleIC,x_tau,coeff) = Zero
