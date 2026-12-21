"""
    OutgoingDipolePulseIC(; Amp=1, r0=150, width=60, shape=1,
                           direction=(1,2,3))

Smooth, compactly supported, purely outgoing dipole solution of the flat
massless wave equation. Starting with

    phi0(t,r) = f(t-r)/r,

the evolved physical field is `phi = p·grad(phi0)`, where `p` is the
normalized `direction` and `f` is a C-infinity bump centered at retarded
time `-r0` with half-width `width`. Requiring `r0>width` keeps the support
away from the Cartesian origin for all `t>=0`, so the solution is smooth on
the complete numerical domain while remaining angularly nontrivial.

The positive parameter `shape` multiplies the bump exponent,

    f(q) = Amp * exp(shape * (1 - 1/(1-z^2))),
    z = (q+r0)/width,

inside `|z|<1`.  The historical profile is `shape=1`.  Larger values retain
the same compact support and C-infinity regularity while moving derivative
power away from extremely narrow endpoint lobes; this is useful for
resolved flux-convergence tests without changing the propagation geometry.

This IC also implements the regular conformal state used by the stationary
hyperboloidal layer, including its finite value directly on scri.
"""
struct OutgoingDipolePulseIC <: AbstractInitialCondition
    Amp::Data.Number
    r0::Data.Number
    width::Data.Number
    shape::Data.Number
    px::Data.Number
    py::Data.Number
    pz::Data.Number
end
# Preserve the original six-field positional construction for downstream
# callers; it denotes the historical `shape=1` profile.
OutgoingDipolePulseIC(Amp::Data.Number,r0::Data.Number,width::Data.Number,
                      px::Data.Number,py::Data.Number,pz::Data.Number) =
    OutgoingDipolePulseIC(Amp,r0,width,one(Data.Number),px,py,pz)
has_reference_solution(::OutgoingDipolePulseIC) = true
has_reference_solution(::VacuumWave,::OutgoingDipolePulseIC,mass) = iszero(mass)
supports_excision_boundary(::OutgoingDipolePulseIC) = true
supports_finite_outer_boundary(::OutgoingDipolePulseIC,mass) = iszero(mass)
supports_excision_boundary(::OutgoingDipolePulseIC,mass) = iszero(mass)

function OutgoingDipolePulseIC(; Amp=one(Data.Number), r0=Data.Number(150),
                                width=Data.Number(60), shape=one(Data.Number),
                                direction=(1,2,3))
    @smart_assert isfinite(width) && width > 0 "width must be finite and positive"
    @smart_assert isfinite(r0) && r0 > width "r0 must be finite and exceed width so the outgoing pulse is smooth at the origin"
    @smart_assert isfinite(shape) && shape > 0 "shape must be finite and positive"
    pnorm = sqrt(direction[1]^2+direction[2]^2+direction[3]^2)
    @smart_assert pnorm > 0 "direction must be nonzero"
    return OutgoingDipolePulseIC(Data.Number(Amp),Data.Number(r0),Data.Number(width),Data.Number(shape),
                                 Data.Number(direction[1]/pnorm),Data.Number(direction[2]/pnorm),Data.Number(direction[3]/pnorm))
end

supports_hyperboloidal_layer(::OutgoingDipolePulseIC) = true
supports_hyperboloidal_reference(::OutgoingDipolePulseIC) = true

# f and its first three retarded-time derivatives. Writing these in terms of
# derivatives of the bump exponent keeps the compact support exact (not just
# exponentially small) and avoids ForwardDiff inside RHS/error GPU kernels.
Base.@propagate_inbounds @inline function pulse_profile_derivatives(ic::OutgoingDipolePulseIC,q)
    z = (q+ic.r0)/ic.width
    abs(z) >= one(Data.Number) && return (zero(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number))

    d = one(Data.Number)-z^2
    f = ic.Amp*exp(ic.shape*(one(Data.Number)-one(Data.Number)/d))
    E1 = ic.shape*(-2z/d^2)
    E2 = ic.shape*(-2/d^2-8z^2/d^3)
    E3 = ic.shape*(-24z/d^3-48z^3/d^4)
    invw = one(Data.Number)/ic.width

    f1 = f*E1*invw
    f2 = f*(E1^2+E2)*invw^2
    f3 = f*(E1^3+3*E1*E2+E3)*invw^3
    return (f,f1,f2,f3)
end

Base.@propagate_inbounds @inline function _dipole_geometry(ic::OutgoingDipolePulseIC,x,y,z,r)
    nx,ny,nz = x/r,y/r,z/r
    mu = ic.px*nx+ic.py*ny+ic.pz*nz
    return nx,ny,nz,mu
end

Base.@propagate_inbounds @inline function fU(ic::OutgoingDipolePulseIC,x)
    t,xc,yc,zc = x[1],x[2],x[3],x[4]
    r = sqrt(xc^2+yc^2+zc^2)
    f0,f1,f2,_ = pulse_profile_derivatives(ic,t-r)
    iszero(r) && return Zero
    iszero(f0) && iszero(f1) && iszero(f2) && return Zero

    nx,ny,nz,mu = _dipole_geometry(ic,xc,yc,zc,r)
    Q = -f1/r-f0/r^2
    Qt = -f2/r-f1/r^2
    Qr = f2/r+2*f1/r^2+2*f0/r^3
    angular = Q/r

    Dx = nx*mu*Qr+angular*(ic.px-mu*nx)
    Dy = ny*mu*Qr+angular*(ic.py-mu*ny)
    Dz = nz*mu*Qr+angular*(ic.pz-mu*nz)
    Psi = -mu*Qt
    return StateVector(mu*Q,Dx,Dy,Dz,Psi)
end

Base.@propagate_inbounds @inline function ∂tfU(ic::OutgoingDipolePulseIC,x)
    t,xc,yc,zc = x[1],x[2],x[3],x[4]
    r = sqrt(xc^2+yc^2+zc^2)
    f0,f1,f2,f3 = pulse_profile_derivatives(ic,t-r)
    iszero(r) && return Zero
    iszero(f0) && iszero(f1) && iszero(f2) && iszero(f3) && return Zero

    nx,ny,nz,mu = _dipole_geometry(ic,xc,yc,zc,r)
    Qt = -f2/r-f1/r^2
    Qtt = -f3/r-f2/r^2
    Qrt = f3/r+2*f2/r^2+2*f1/r^3
    angular_t = Qt/r

    Dxt = nx*mu*Qrt+angular_t*(ic.px-mu*nx)
    Dyt = ny*mu*Qrt+angular_t*(ic.py-mu*ny)
    Dzt = nz*mu*Qrt+angular_t*(ic.pz-mu*nz)
    Psit = -mu*Qtt
    return StateVector(mu*Qt,Dxt,Dyt,Dzt,Psit)
end

"""
    hyperboloidal_fU(ic, x_tau, coeff)

Exact regular layer state `(u,D_X,D_Y,D_Z,P)`, with the fifth component the
densitized conservative momentum used by the transformed RHS. No physical
radius or physical time is formed, so this method is regular at `Omega=0`.
"""
Base.@propagate_inbounds @inline function hyperboloidal_fU(ic::OutgoingDipolePulseIC,x_tau,coeff::HyperboloidalCoefficients)
    tau,X,Y,Z = x_tau[1],x_tau[2],x_tau[3],x_tau[4]
    rho = sqrt(X^2+Y^2+Z^2)
    nx,ny,nz,mu = _dipole_geometry(ic,X,Y,Z,rho)
    f0,f1,f2,_ = pulse_profile_derivatives(ic,tau-rho)

    Q = -f1/rho-coeff.omega*f0/rho^2
    Qt = -f2/rho-coeff.omega*f1/rho^2
    Qrho = (f2/rho+f1/rho^2-coeff.omega_prime*f0/rho^2
            +coeff.omega*f1/rho^2+2coeff.omega*f0/rho^3)
    angular = Q/rho

    Dx = nx*mu*Qrho+angular*(ic.px-mu*nx)
    Dy = ny*mu*Qrho+angular*(ic.py-mu*ny)
    Dz = nz*mu*Qrho+angular*(ic.pz-mu*nz)
    Dn = mu*Qrho
    P = -(mu*Qt+coeff.b*Dn)/coeff.a
    return StateVector(mu*Q,Dx,Dy,Dz,P)
end

"""Exact time derivative of `hyperboloidal_fU`, used by residual tests."""
Base.@propagate_inbounds @inline function ∂tau_hyperboloidal_fU(ic::OutgoingDipolePulseIC,x_tau,coeff::HyperboloidalCoefficients)
    tau,X,Y,Z = x_tau[1],x_tau[2],x_tau[3],x_tau[4]
    rho = sqrt(X^2+Y^2+Z^2)
    nx,ny,nz,mu = _dipole_geometry(ic,X,Y,Z,rho)
    _,f1,f2,f3 = pulse_profile_derivatives(ic,tau-rho)

    Qt = -f2/rho-coeff.omega*f1/rho^2
    Qtt = -f3/rho-coeff.omega*f2/rho^2
    Qrhot = (f3/rho+f2/rho^2-coeff.omega_prime*f1/rho^2
             +coeff.omega*f2/rho^2+2coeff.omega*f1/rho^3)
    angular_t = Qt/rho

    Dxt = nx*mu*Qrhot+angular_t*(ic.px-mu*nx)
    Dyt = ny*mu*Qrhot+angular_t*(ic.py-mu*ny)
    Dzt = nz*mu*Qrhot+angular_t*(ic.pz-mu*nz)
    Dnt = mu*Qrhot
    Pt = -(mu*Qtt+coeff.b*Dnt)/coeff.a
    return StateVector(mu*Qt,Dxt,Dyt,Dzt,Pt)
end
