"""
    PotentialMagneticDipolePulseIC(; Amp=1, r0=150, width=60, shape=1,
                                    direction=(1,2,3), outer_bc=ExactOuterBC(),
                                    γ0=DEFAULT_GAUGE_DAMPING,
                                    layer=CovectorPotential())

Exact outgoing magnetic dipole in homogeneous conformal Lorenz gauge.
The profile `f` is the compact bump of [`OutgoingDipolePulseIC`](@ref),
centered at retarded time `-r0`; `direction` gives its unit magnetic axis.
In compact Cartesian coordinates, with `u = τ-ρ`,

    A_τ = 0,
    A_i = (m̂ × n)_i [f'(u)/ρ + Ω f(u)/ρ²].

This is the coordinate pullback of `A = curl(m̂ f(t-r)/r)`. The potential
is tangential, so its physical and conformal Lorenz divergences both vanish.
The state includes analytic spatial derivatives and the densitized layer
momentum, `P_μ = -(∂_τ A_μ + b ∂_ρ A_μ)/a`. Explicit endpoint formulas are
used at scri; neither physical radius nor physical time is evaluated there.

`r0 > width` keeps this outgoing solution off the origin for `τ ≥ 0`.
To start the pulse entirely inside the Cartesian block of side `l`, choose
`r0 + width < l/2`. It then propagates without a driven volume source.
The electric dipole IC is unchanged: its pulled-back potential would require
a nonzero conformal gauge source, so it is not a reference for this gauge.

The same data serve the [`InertialPotential`](@ref) layer unchanged. There
`u_μ = A_μ/Ω` for the inertial components, and for this field `A_t = 0` and
`n·A = 0`: the compact-basis Jacobian maps a tangential inertial component
by `r/ρ = 1/Ω`, so the covector components above ARE `u_μ`, together with
all derivative slots. Both gauges hold, since the divergences vanish.
"""
struct PotentialMagneticDipolePulseIC{B<:AbstractOuterBC,G<:AbstractGaugeSource,F<:AbstractPotentialLayerForm} <: AbstractInitialCondition
    dipole::OutgoingDipolePulseIC
    outer_bc::B
    gauge::G
    layer::F
end

function PotentialMagneticDipolePulseIC(; Amp=one(Data.Number), r0=Data.Number(150),
                                        width=Data.Number(60), shape=one(Data.Number),
                                        direction=(1,2,3),
                                        outer_bc::AbstractOuterBC=ExactOuterBC(),
                                        γ0=DEFAULT_GAUGE_DAMPING,
                                        layer::AbstractPotentialLayerForm=CovectorPotential())
    dip = OutgoingDipolePulseIC(; Amp=Amp,r0=r0,width=width,shape=shape,direction=direction)
    return PotentialMagneticDipolePulseIC(dip,outer_bc,with_damping(LorenzGauge(),γ0),layer)
end

state_type(::PotentialMagneticDipolePulseIC) = PotentialState
gauge_source(ic::PotentialMagneticDipolePulseIC) = ic.gauge
potential_layer_form(ic::PotentialMagneticDipolePulseIC) = ic.layer
outer_bc(ic::PotentialMagneticDipolePulseIC) = ic.outer_bc
has_reference_solution(::PotentialMagneticDipolePulseIC) = true
has_reference_solution(::VacuumWave,::PotentialMagneticDipolePulseIC,mass) = iszero(mass)
supports_finite_outer_boundary(::PotentialMagneticDipolePulseIC,mass) = iszero(mass)
supports_excision_boundary(::PotentialMagneticDipolePulseIC) = true
supports_excision_boundary(::PotentialMagneticDipolePulseIC,mass) = iszero(mass)
supports_hyperboloidal_layer(::PotentialMagneticDipolePulseIC) = true
supports_hyperboloidal_reference(::PotentialMagneticDipolePulseIC) = true

# Assemble A_i = G (m × n)_i and ∂_j A_i. Differentiating the unit vector
# supplies (m × e_j - n_j m × n)/ρ, including its radial projection term.
@inline function _magnetic_dipole_assemble(G,Gr,P,n,m,rho)
    nx,ny,nz = n
    mx,my,mz = m
    z = zero(Data.Number)
    s = FourVector(z,my*nz-mz*ny,mz*nx-mx*nz,mx*ny-my*nx)
    angular = G/rho
    radial = Gr-angular
    Dx = (nx*radial)*s + angular*FourVector(z,z,mz,-my)
    Dy = (ny*radial)*s + angular*FourVector(z,-mz,z,mx)
    Dz = (nz*radial)*s + angular*FourVector(z,my,-mx,z)
    return StateVector(G*s,Dx,Dy,Dz,P*s)
end

@inline function _magnetic_dipole_radial(f0,f1,f2,rho,C::HyperboloidalCoefficients)
    if iszero(C.omega)
        # Analytically imposed scri limit, Ω' = -ell/ρ. In particular the
        # finite ell*f/ρ³ term in P must not be dropped with Ω*f/ρ².
        G = f1/rho
        Gr = -f2/rho-f1/rho^2-C.ell*f0/rho^3
        P = -f2/rho+f1/rho^2+C.ell*f0/rho^3
        return G,Gr,P
    end
    G = f1/rho+C.omega*f0/rho^2
    Gt = f2/rho+C.omega*f1/rho^2
    Gr = (-f2/rho-(one(Data.Number)+C.omega)*f1/rho^2
          +C.omega_prime*f0/rho^2-2C.omega*f0/rho^3)
    return G,Gr,-(Gt+C.b*Gr)/C.a
end

# One profile evaluation supplies both the state and its exact time rate.
@inline function _magnetic_dipole_potential(ic::PotentialMagneticDipolePulseIC,x,C)
    tau,X,Y,Z = x[1],x[2],x[3],x[4]
    rho = sqrt(X^2+Y^2+Z^2)
    iszero(rho) && return (zero(PotentialState),zero(PotentialState))
    f0,f1,f2,f3 = pulse_profile_derivatives(ic.dipole,tau-rho)
    (iszero(f0) && iszero(f1) && iszero(f2) && iszero(f3)) &&
        return (zero(PotentialState),zero(PotentialState))
    n = (X/rho,Y/rho,Z/rho)
    m = (ic.dipole.px,ic.dipole.py,ic.dipole.pz)
    G,Gr,P = _magnetic_dipole_radial(f0,f1,f2,rho,C)
    Gt,Grt,Pt = _magnetic_dipole_radial(f1,f2,f3,rho,C)
    return (_magnetic_dipole_assemble(G,Gr,P,n,m,rho),
            _magnetic_dipole_assemble(Gt,Grt,Pt,n,m,rho))
end

@inline function _magnetic_flat_coefficients()
    o,z = one(Data.Number),zero(Data.Number)
    return HyperboloidalCoefficients(o,z,o,o,z,z)
end

@inline fU(ic::PotentialMagneticDipolePulseIC,x) =
    _magnetic_dipole_potential(ic,x,_magnetic_flat_coefficients())[1]
@inline ∂tfU(ic::PotentialMagneticDipolePulseIC,x) =
    _magnetic_dipole_potential(ic,x,_magnetic_flat_coefficients())[2]

@inline hyperboloidal_fU(ic::PotentialMagneticDipolePulseIC,x_tau,C::HyperboloidalCoefficients) =
    _magnetic_dipole_potential(ic,x_tau,C)[1]
@inline ∂tau_hyperboloidal_fU(ic::PotentialMagneticDipolePulseIC,x_tau,C::HyperboloidalCoefficients) =
    _magnetic_dipole_potential(ic,x_tau,C)[2]

"""
    dipole_flux(ic::PotentialMagneticDipolePulseIC, t, R)

Exact finite-sphere Poynting flux in physical coordinates. Electromagnetic
duality gives the same flux as [`PotentialDipolePulseIC`](@ref), including
the near field. Uses the solver's Heaviside–Lorentz units, without `1/(4π)`.
"""
function dipole_flux(ic::PotentialMagneticDipolePulseIC,t,R)
    f0,f1,f2,_ = pulse_profile_derivatives(ic.dipole,t-R)
    Frt = -f2/R-f1/R^2
    Fr = -f1/R-f0/R^2
    return (8*Data.Number(π)/3)*R^2*Frt*(Fr/R-f2/R)
end

"""
    dipole_scri_flux(ic::PotentialMagneticDipolePulseIC, tau, S)

Exact radiation power at scri, `(8π/3) f''(τ-S)^2`, in Heaviside–Lorentz
units. In arXiv:2612.12985's Gaussian convention this is divided by `4π`.
"""
@inline function dipole_scri_flux(ic::PotentialMagneticDipolePulseIC,tau,S)
    f2 = pulse_profile_derivatives(ic.dipole,tau-S)[3]
    return (8*Data.Number(π)/3)*f2^2
end
