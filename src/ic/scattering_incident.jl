# Analytic incident waves for the scattered-field formulation
# (arXiv:2612.12985 Sec. "Incident waves", Eqs. regular-dipole, regular-hertz).
#
# The total field is ψ = ψ_inc + ψ_s. Only ψ_s is evolved; ψ_inc is an exact,
# everywhere-regular free solution that is evaluated wherever it is needed:
# as SAT data on the bodies (on the device) and in the diagnostics (on the
# host). It is never discretized, so the pulse need not fit in the domain.
#
# Both fields are built from one radial function, the regular Hertz-type
# solution of the spherical wave equation
#
#     h(t,r) = (G(v) - G(u))/r = ∫_{-1}^{1} G'(t + r s) ds ,   v = t+r, u = t-r,
#
# with G the profile's complex envelope. Its derivatives are carried in the
# combinations that stay finite at r = 0,
#
#     K1  = h_r/r            = ½ ∫ (1-s²) G'''(t+rs) ds ,
#     K1t = ∂_t K1           = ½ ∫ (1-s²) G''''(t+rs) ds ,
#     K2  = (h_rr - h_r/r)/r² = ⅛ ∫ (1-s²)² G⁽⁵⁾(t+rs) ds ,
#
# so that ∂_i h = x_i K1 and ∂_i∂_j h = x_i x_j K2 + δ_ij K1. Far from the
# center the closed forms are used; within `r_switch` the closed forms cancel
# catastrophically and the integrals are evaluated by Gauss-Legendre
# quadrature instead. The integral forms follow from the closed forms by
# integration by parts, and the test suite checks that the two branches agree.
#
# The scalar ℓ = 1 dipole is ψ_inc = Re[N (x + iσy) K1], which is (∂_x + iσ∂_y)h
# up to the normalization N of Y_1m, so that its incoming half is exactly the
# advanced dipole Re[Y_1m G_1] of `IncomingMultipolePulseIC`.

"""
    AbstractIncidentWave

An exact free solution that the scattered-field formulation adds back to the
evolved field. It provides `incident_fU(inc, xμ)`, the first-order state of
the incident field at the spacetime point `xμ = (t,x,y,z)`, in the evolved
system's own variables. `NoIncident()` (src/ic/abstract.jl) is the absence of
one, for which boundary conditions take their homogeneous form.
"""
AbstractIncidentWave

# ---------------------------------------------------------------------------
# Profile derivatives through fifth order.

# The four lower derivatives of the existing profiles feed the injectors and
# the initial data; the regular solutions need two more. The carrier
# exp(iθ), θ = phase - frequency (v - center), is combined by Leibniz' rule.
@inline function _carrier_combine(carrier,λ,b0,b1,b2,b3,b4,b5)
    λ2 = λ*λ; λ3 = λ2*λ; λ4 = λ3*λ; λ5 = λ4*λ
    f0 = carrier*b0
    f1 = carrier*(b1+λ*b0)
    f2 = carrier*(b2+2*λ*b1+λ2*b0)
    f3 = carrier*(b3+3*λ*b2+3*λ2*b1+λ3*b0)
    f4 = carrier*(b4+4*λ*b3+6*λ2*b2+4*λ3*b1+λ4*b0)
    f5 = carrier*(b5+5*λ*b4+10*λ2*b3+10*λ3*b2+5*λ4*b1+λ5*b0)
    return f0,f1,f2,f3,f4,f5
end

"""
    _envelope_derivatives5(profile, v) -> (f0, f1, f2, f3, f4, f5)

The complex envelope of an incoming-multipole profile and its first five
derivatives in its argument. Agrees with `_incoming_envelope_derivatives`
on the first four.
"""
Base.@propagate_inbounds @inline function _envelope_derivatives5(ic::IncomingMultipolePulseIC,v)
    z = (v-ic.center)/ic.width
    zr = zero(z)
    cz = complex(zr,zr)
    abs(z) >= one(z) && return (cz,cz,cz,cz,cz,cz)
    d = one(z)-z^2
    # b = A exp(φ), φ = 1 - 1/d; E_j = d^jφ/dz^j.
    E1 = -2*z/d^2
    E2 = -2/d^2-8*z^2/d^3
    E3 = -24*z/d^3-48*z^3/d^4
    E4 = -24/d^3-288*z^2/d^4-384*z^4/d^5
    E5 = -720*z/d^4-3840*z^3/d^5-3840*z^5/d^6
    # Leibniz on b' = b E1, in z.
    b0 = ic.amplitude*exp(one(z)-one(z)/d)
    b1 = b0*E1
    b2 = b1*E1+b0*E2
    b3 = b2*E1+2*b1*E2+b0*E3
    b4 = b3*E1+3*b2*E2+3*b1*E3+b0*E4
    b5 = b4*E1+4*b3*E2+6*b2*E3+4*b1*E4+b0*E5
    iw = one(z)/ic.width
    θ = ic.phase-ic.frequency*(v-ic.center)
    return _carrier_combine(complex(cos(θ),sin(θ)),complex(zr,-ic.frequency),
                            b0,b1*iw,b2*iw^2,b3*iw^3,b4*iw^4,b5*iw^5)
end

# The degree-15 C7 step's fourth and fifth derivatives, with p = q(1-q) and
# step''' = 720720 p^5 g, g = 3 - 13q + 13q².
@inline function _c7_step_derivatives45(q)
    p = q*(one(q)-q)
    p1 = one(q)-2*q
    g = Data.Number(3)-Data.Number(13)*q+Data.Number(13)*q^2
    g1 = Data.Number(26)*q-Data.Number(13)
    c = Data.Number(720720)
    s4 = c*(5*p^4*p1*g+p^5*g1)
    s5 = c*(20*p^3*p1^2*g-10*p^4*g+10*p^4*p1*g1+Data.Number(26)*p^5)
    return s4,s5
end

Base.@propagate_inbounds @inline function _envelope_derivatives5(ic::IncomingMultipoleToneBurstIC,v)
    support_start,support_stop = incoming_profile_support(ic)
    half_plateau = ic.plateau_width/2
    zr = zero(v)
    cz = complex(zr,zr)
    (v <= support_start || v >= support_stop) && return (cz,cz,cz,cz,cz,cz)
    iw = inv(ic.ramp_width)
    A = ic.amplitude
    b0,b1,b2,b3,b4,b5 = if v < ic.center-half_plateau
        q = (v-support_start)*iw
        s,s1,s2,s3 = _incoming_c7_step_derivatives(q)
        s4,s5 = _c7_step_derivatives45(q)
        (A*s,A*s1*iw,A*s2*iw^2,A*s3*iw^3,A*s4*iw^4,A*s5*iw^5)
    elseif v <= ic.center+half_plateau
        (A,zr,zr,zr,zr,zr)
    else
        q = (support_stop-v)*iw
        s,s1,s2,s3 = _incoming_c7_step_derivatives(q)
        s4,s5 = _c7_step_derivatives45(q)
        (A*s,-A*s1*iw,A*s2*iw^2,-A*s3*iw^3,A*s4*iw^4,-A*s5*iw^5)
    end
    θ = ic.phase-ic.frequency*(v-ic.center)
    return _carrier_combine(complex(cos(θ),sin(θ)),complex(zr,-ic.frequency),b0,b1,b2,b3,b4,b5)
end

# The length over which a profile's envelope changes, used to place the
# switch between the closed-form and quadrature branches.
@inline _profile_scale(ic::IncomingMultipolePulseIC) = ic.width/4
@inline _profile_scale(ic::IncomingMultipoleToneBurstIC) = ic.ramp_width/8

# ---------------------------------------------------------------------------
# Gauss-Legendre rule on [-1,1] (FastGaussQuadrature, as `incoming_profile_energy`),
# carried on the incident wave itself so that kernels read it as a plain isbits field.

const INCIDENT_QUADRATURE_POINTS = 16

# ---------------------------------------------------------------------------
# The regular radial function and its finite combinations.

"""
    _regular_radial(G, nodes, weights, r_switch, t, r) -> (h, h_t, h_tt, K1, K1t, K2)

The regular solution `h = (G(t+r) - G(t-r))/r` and the combinations listed in
the file header, complex, from the closed form for `r ≥ r_switch` and from
Gauss-Legendre quadrature of the integral forms below it.
"""
Base.@propagate_inbounds @inline function _regular_radial(profile,nodes,weights,r_switch,t,r)
    if r >= r_switch
        a0,a1,a2,_,_,_ = _envelope_derivatives5(profile,t+r)
        b0,b1,b2,_,_,_ = _envelope_derivatives5(profile,t-r)
        ir = one(r)/r
        h    = (a0-b0)*ir
        h_t  = (a1-b1)*ir
        h_tt = (a2-b2)*ir
        h_r  = (a1+b1)*ir-(a0-b0)*ir^2
        h_rr = (a2-b2)*ir-2*(a1+b1)*ir^2+2*(a0-b0)*ir^3
        h_tr = (a2+b2)*ir-(a1-b1)*ir^2
        K1  = h_r*ir
        K1t = h_tr*ir
        K2  = (h_rr-K1)*ir^2
        return h,h_t,h_tt,K1,K1t,K2
    end
    zr = zero(r)
    cz = complex(zr,zr)
    h = h_t = h_tt = K1 = K1t = K2 = cz
    for j in eachindex(nodes)
        s = nodes[j]; w = weights[j]
        _,g1,g2,g3,g4,g5 = _envelope_derivatives5(profile,t+r*s)
        q = one(s)-s^2
        h    += w*g1
        h_t  += w*g2
        h_tt += w*g3
        K1   += w*q*g3
        K1t  += w*q*g4
        K2   += w*q^2*g5
    end
    return h,h_t,h_tt,K1/2,K1t/2,K2/8
end

# ---------------------------------------------------------------------------
# Scalar ℓ = 1 dipole.

"""
    RegularScalarDipole(profile)

A scalar dipole wave that comes in, passes through the centre and leaves again, for
[`BinaryScatteringIC`](@ref). It is an exact solution that is finite everywhere:

```math
\\psi = \\mathrm{Re}\\left[Y_{1m}\\left(\\frac{F'(v)+F'(u)}{r} - \\frac{F(v)-F(u)}{r^2}\\right)\\right],
\\qquad v = t+r, \\quad u = t-r .
```

`profile` gives the complex pulse shape ``F``: a [`PolynomialPulseIC`](@ref),
[`IncomingMultipolePulseIC`](@ref) or [`IncomingMultipoleToneBurstIC`](@ref) with `ell=1` and
`m=1` or `m=-1`. The incoming half of the wave is the one that `profile` describes, so
[`incoming_profile_energy`](@ref)`(profile)` is its energy.

Close to the centre the formula loses accuracy, and an integral form is used instead. The
keywords `r_switch` and `quadrature=16` set the radius of the change and the number of
integration points.
"""
struct RegularScalarDipole{P<:AbstractIncomingMultipoleIC,N} <: AbstractIncidentWave
    profile::P
    nodes::NTuple{N,Float64}
    weights::NTuple{N,Float64}
    r_switch::Float64
end

function RegularScalarDipole(profile::AbstractIncomingMultipoleIC;
                             r_switch=nothing, quadrature::Integer=INCIDENT_QUADRATURE_POINTS)
    @smart_assert profile.ell == 1 && abs(profile.m) == 1 "the regular scalar dipole needs an ℓ = 1, m = ±1 profile (got ℓ=$(profile.ell), m=$(profile.m))"
    rs = r_switch === nothing ? 0.5*_profile_scale(profile) : Float64(r_switch)
    @smart_assert rs > 0 "r_switch must be positive"
    x,w = gausslegendre(quadrature)
    return RegularScalarDipole(profile,Tuple(x),Tuple(w),rs)
end

state_type(::RegularScalarDipole) = ScalarState

Base.@propagate_inbounds @inline function incident_fU(inc::RegularScalarDipole,xμ)
    t,x,y,z = xμ[1],xμ[2],xμ[3],xμ[4]
    r = sqrt(x^2+y^2+z^2)
    _,_,_,K1,K1t,K2 = _regular_radial(inc.profile,inc.nodes,inc.weights,inc.r_switch,t,r)
    m = inc.profile.m
    σ = m > 0 ? one(r) : -one(r)
    # Y_1m = N (x + iσy)/r with the convention of `_sectoral_harmonic_derivatives`.
    N = -Data.Number(sign(m))*sqrt(Data.Number(3)/(Data.Number(8)*Data.Number(pi)))
    P = complex(x,σ*y)
    psi = real(N*P*K1)
    Dx  = real(N*(K1+P*x*K2))
    Dy  = real(N*(complex(zero(r),σ)*K1+P*y*K2))
    Dz  = real(N*P*z*K2)
    Psi = -real(N*P*K1t)
    return StateVector(psi,Dx,Dy,Dz,Psi)
end

# ---------------------------------------------------------------------------
# Electromagnetic dipoles from the regular Hertz potential.

"""
    RegularHertzDipole(profile; parity=:electric)

An electromagnetic dipole wave that comes in, passes through the centre and leaves again, for
[`BinaryScatteringIC`](@ref). `parity` is `:electric` or `:magnetic`.

It is an exact solution that is finite everywhere. With ``h = (G(t+r)-G(t-r))/r``, the complex
pulse shape ``G`` of `profile`, and ``p_m = (\\hat x + i m\\hat y)/\\sqrt 2``, the 4-potential is the
real part of

- magnetic: ``a_t = 0`` and ``\\vec a = \\nabla h\\times p_m``
- electric: ``a_t = p_m\\cdot\\nabla h`` and ``\\vec a = p_m\\,\\partial_t h``

Both satisfy the Lorenz gauge condition. `profile` and the keywords `r_switch` and `quadrature`
are as in [`RegularScalarDipole`](@ref).
"""
struct RegularHertzDipole{P<:AbstractIncomingMultipoleIC,N} <: AbstractIncidentWave
    profile::P
    electric::Bool
    nodes::NTuple{N,Float64}
    weights::NTuple{N,Float64}
    r_switch::Float64
end

function RegularHertzDipole(profile::AbstractIncomingMultipoleIC; parity::Symbol=:electric,
                            r_switch=nothing, quadrature::Integer=INCIDENT_QUADRATURE_POINTS)
    @smart_assert parity in (:electric,:magnetic) "parity must be :electric or :magnetic, got :$parity"
    @smart_assert profile.ell == 1 && abs(profile.m) == 1 "the regular Hertz dipole needs an ℓ = 1, m = ±1 profile (got ℓ=$(profile.ell), m=$(profile.m))"
    rs = r_switch === nothing ? 0.5*_profile_scale(profile) : Float64(r_switch)
    @smart_assert rs > 0 "r_switch must be positive"
    x,w = gausslegendre(quadrature)
    return RegularHertzDipole(profile,parity === :electric,Tuple(x),Tuple(w),rs)
end

state_type(::RegularHertzDipole) = PotentialState

"""
    regular_dipole_potential(inc, t, x, y, z) -> (a, da)

The covector potential `a_ν` and its derivatives `∂_μ a_ν` (real), indexed as
`a[ν]` and `da[μ][ν]` over `(t,x,y,z)`.
"""
Base.@propagate_inbounds @inline function regular_dipole_potential(inc::RegularHertzDipole,t,x,y,z)
    r = sqrt(x^2+y^2+z^2)
    _,ht,htt,K1,K1t,K2 = _regular_radial(inc.profile,inc.nodes,inc.weights,inc.r_switch,t,r)
    X = (x,y,z)
    hi  = (x*K1,y*K1,z*K1)
    hti = (x*K1t,y*K1t,z*K1t)
    hij(i) = (X[i]*x*K2+(i == 1 ? K1 : zero(K1)),
              X[i]*y*K2+(i == 2 ? K1 : zero(K1)),
              X[i]*z*K2+(i == 3 ? K1 : zero(K1)))
    s = Data.Number(sign(inc.profile.m))
    zc = zero(ht)
    p = (complex(inv(sqrt(Data.Number(2))),zero(r)),complex(zero(r),s/sqrt(Data.Number(2))),zc)
    cross_p(u) = (u[2]*p[3]-u[3]*p[2],u[3]*p[1]-u[1]*p[3],u[1]*p[2]-u[2]*p[1])
    dot_p(u) = u[1]*p[1]+u[2]*p[2]+u[3]*p[3]
    if inc.electric
        a  = (dot_p(hi),p[1]*ht,p[2]*ht,p[3]*ht)
        dt = (dot_p(hti),p[1]*htt,p[2]*htt,p[3]*htt)
        dl = ntuple(l -> (hl = hij(l); (dot_p(hl),p[1]*hti[l],p[2]*hti[l],p[3]*hti[l])),Val(3))
    else
        c  = cross_p(hi)
        a  = (zc,c[1],c[2],c[3])
        ct = cross_p(hti)
        dt = (zc,ct[1],ct[2],ct[3])
        dl = ntuple(l -> (cl = cross_p(hij(l)); (zc,cl[1],cl[2],cl[3])),Val(3))
    end
    return map(real,a),(map(real,dt),map(real,dl[1]),map(real,dl[2]),map(real,dl[3]))
end

Base.@propagate_inbounds @inline function incident_fU(inc::RegularHertzDipole,xμ)
    a,da = regular_dipole_potential(inc,xμ[1],xμ[2],xμ[3],xμ[4])
    fv(v) = FourVector(v[1],v[2],v[3],v[4])
    return StateVector(fv(a),fv(da[2]),fv(da[3]),fv(da[4]),-fv(da[1]))
end

# ---------------------------------------------------------------------------
# Radiation of the incident waves on scri.
#
# On scri only the outgoing half -G(u)/r of h survives, with r ∂_t h → -G'(u)
# and r ∂_i h → n_i G'(u). The retarded time on the scri plane of the
# embedded layer is u = τ - S (the binary references' `scri_retarded_time`).

"""
    incident_scri_radiation(inc::RegularScalarDipole, nx, ny, nz, u) -> (F, N, gx, gy, gz)

The scalar incident's radiation field `F = lim rψ = Re[Y_1m F'(u)]` and its
news `N = ∂_u F` in the direction `n`, as `extract_scri!` defines them.
`F = Re[c·n]` is linear in `n`, and `g = Re[c]` is its gradient in `n`, from
which the rotation generators follow as `n × g`.
"""
@inline function incident_scri_radiation(inc::RegularScalarDipole,nx,ny,nz,u)
    _,f1,f2,_,_,_ = _envelope_derivatives5(inc.profile,u)
    m = inc.profile.m
    σ = m > 0 ? one(nx) : -one(nx)
    norm = -Data.Number(sign(m))*sqrt(Data.Number(3)/(Data.Number(8)*Data.Number(pi)))
    Y = norm*complex(nx,σ*ny)
    c1 = norm*f1
    return real(Y*f1),real(Y*f2),real(c1),real(complex(zero(nx),σ)*c1),zero(nx)
end

"""
    incident_scri_news(inc::RegularHertzDipole, nx, ny, nz, u) -> NTuple{4}

The news `𝒩_μ = ∂_u lim r a_μ` of each Cartesian component of the incident
potential, as `maxwell_scri_fluxes` defines it: with `p_m` as in
`RegularHertzDipole`, electric `(p·n, -p) G''(u)`, magnetic `(0, n×p) G''(u)`.
"""
@inline function incident_scri_news(inc::RegularHertzDipole,nx,ny,nz,u)
    _,_,g2,_,_,_ = _envelope_derivatives5(inc.profile,u)
    s = Data.Number(sign(inc.profile.m))
    zr = zero(nx)
    p = (complex(inv(sqrt(Data.Number(2))),zr),complex(zr,s/sqrt(Data.Number(2))),complex(zr,zr))
    if inc.electric
        pn = p[1]*nx+p[2]*ny+p[3]*nz
        return (real(pn*g2),real(-p[1]*g2),real(-p[2]*g2),real(-p[3]*g2))
    else
        c = (ny*p[3]-nz*p[2],nz*p[1]-nx*p[3],nx*p[2]-ny*p[1])
        return (zr,real(c[1]*g2),real(c[2]*g2),real(c[3]*g2))
    end
end
