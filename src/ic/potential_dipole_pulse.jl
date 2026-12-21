"""
    PotentialDipolePulseIC(; Amp=1, r0=150, width=60, shape=1, direction=(1,2,3),
                             outer_bc=ExactOuterBC(), γ0=DEFAULT_GAUGE_DAMPING,
                             layer=CovectorPotential())

Exact, compactly supported, purely outgoing ELECTRIC DIPOLE in Lorenz gauge,
built from the Hertz potential

    Π = p̂ F,   F = f(t-r)/r,

with `f` the C∞ bump of [`OutgoingDipolePulseIC`](@ref) (same `Amp`, `r0`,
`width`, `shape`; `p̂` the normalized `direction`). The 4-potential is

    A_t = ∇·Π = p̂·∇F,     A_i = ∂_t Π_i = p̂_i ∂_t F .

Each component solves the wave equation because `F` does, and the Lorenz
condition holds identically: `∇^μA_μ = -∂_t(∇·Π) + ∇·(∂_tΠ) = 0`, so `C = 0`
and gauge damping leaves the solution exact. `A_t` IS the scalar
`OutgoingDipolePulseIC` field, and each `A_i` is `p̂_i` times the monopole
`f'(t-r)/r`; both are smooth on the whole domain for `t ≥ 0` because
`r0 > width` keeps the support off the origin.

The fields are those of electric dipole radiation with moment
`p(t) = 4π p̂ f(t)` (Heaviside-Lorentz, `∇·E = ρ`): `E = ∇(∇·Π) - ∂_t²Π`,
`B = ∇ × ∂_tΠ`. The exact energy flux through a sphere of radius `R` is
[`dipole_flux`](@ref).

Layer data exist for the [`InertialPotential`](@ref) layer only: each
Cartesian component is rescaled like the scalar, `A_μ = Ω u_μ`
([`hyperboloidal_fU`](@ref)). Pass `layer=InertialPotential()` to use one.
In the default [`CovectorPotential`](@ref) layer the radial covector component
of this physical-Lorenz field grows like `𝓛/Ω` at scri; that layer would need
a conformal gauge source, which is not implemented.
"""
struct PotentialDipolePulseIC{B<:AbstractOuterBC,G<:AbstractGaugeSource,F<:AbstractPotentialLayerForm} <: AbstractInitialCondition
    dipole::OutgoingDipolePulseIC
    outer_bc::B
    gauge::G
    layer::F
end

function PotentialDipolePulseIC(; Amp=one(Data.Number), r0=Data.Number(150),
                                width=Data.Number(60), shape=one(Data.Number),
                                direction=(1,2,3), outer_bc::AbstractOuterBC=ExactOuterBC(),
                                γ0=DEFAULT_GAUGE_DAMPING,
                                layer::AbstractPotentialLayerForm=CovectorPotential())
    dip = OutgoingDipolePulseIC(; Amp=Amp, r0=r0, width=width, shape=shape, direction=direction)
    return PotentialDipolePulseIC(dip,outer_bc,with_damping(LorenzGauge(),γ0),layer)
end

state_type(::PotentialDipolePulseIC) = PotentialState
gauge_source(ic::PotentialDipolePulseIC) = ic.gauge
potential_layer_form(ic::PotentialDipolePulseIC) = ic.layer
outer_bc(ic::PotentialDipolePulseIC) = ic.outer_bc
has_reference_solution(::PotentialDipolePulseIC) = true
has_reference_solution(::VacuumWave,::PotentialDipolePulseIC,mass) = iszero(mass)
supports_finite_outer_boundary(::PotentialDipolePulseIC,mass) = iszero(mass)
supports_excision_boundary(::PotentialDipolePulseIC) = true
supports_excision_boundary(::PotentialDipolePulseIC,mass) = iszero(mass)
supports_hyperboloidal_layer(ic::PotentialDipolePulseIC) = ic.layer isa InertialPotential
supports_hyperboloidal_reference(ic::PotentialDipolePulseIC) = ic.layer isa InertialPotential

# The monopole g = f'(t-r)/r carried by every spatial component, and its time
# derivative, as scalar states (ψ, ψ_i, Ψ = -∂_t ψ).
@inline function _hertz_monopole(f1,f2,f3,n,r)
    ψ  = f1/r
    gr = -f2/r - f1/r^2                     # ∂_r (f'(t-r)/r)
    gs = ScalarState(ψ, n[1]*gr, n[2]*gr, n[3]*gr, -f2/r)
    grt = -f3/r - f2/r^2
    gt = ScalarState(f2/r, n[1]*grt, n[2]*grt, n[3]*grt, -f3/r)
    return gs, gt
end

@inline _assemble(at::ScalarState,g::ScalarState,p) =
    StateVector(FourVector(at.ψ, p[1]*g.ψ, p[2]*g.ψ, p[3]*g.ψ),
                FourVector(at.ψx,p[1]*g.ψx,p[2]*g.ψx,p[3]*g.ψx),
                FourVector(at.ψy,p[1]*g.ψy,p[2]*g.ψy,p[3]*g.ψy),
                FourVector(at.ψz,p[1]*g.ψz,p[2]*g.ψz,p[3]*g.ψz),
                FourVector(at.Ψ, p[1]*g.Ψ, p[2]*g.Ψ, p[3]*g.Ψ))

# Both the value and the time derivative, from one profile evaluation.
@inline function _dipole_potential(ic::PotentialDipolePulseIC,x)
    d = ic.dipole
    t,xc,yc,zc = x[1],x[2],x[3],x[4]
    r = sqrt(xc^2+yc^2+zc^2)
    _,f1,f2,f3 = pulse_profile_derivatives(d,t-r)
    p = (d.px,d.py,d.pz)
    (iszero(r) || (iszero(f1) && iszero(f2) && iszero(f3))) &&
        return (_assemble(fU(d,x),zero(ScalarState),p), _assemble(∂tfU(d,x),zero(ScalarState),p))
    gs, gt = _hertz_monopole(f1,f2,f3,(xc/r,yc/r,zc/r),r)
    return _assemble(fU(d,x),gs,p), _assemble(∂tfU(d,x),gt,p)
end

@inline fU(ic::PotentialDipolePulseIC,x) = _dipole_potential(ic,x)[1]
@inline ∂tfU(ic::PotentialDipolePulseIC,x) = _dipole_potential(ic,x)[2]

# The monopole g = F(t-r)/r, F = f′, rescaled: since rΩ = ρ and t - r = τ - ρ,
# u = g/Ω = F(τ-ρ)/ρ exactly, with no physical radius or time. Returned as
# the layer variables (u, D_i, P) and their τ derivative, P from
# ∂_τ u = -a P - b D_n.
@inline function _layer_monopole(F0,F1,F2,n,ρ,coeff)
    u   = F0/ρ
    Dρ  = -F1/ρ - F0/ρ^2
    uτ  = F1/ρ
    Dρτ = -F2/ρ - F1/ρ^2
    gs = ScalarState(u, n[1]*Dρ, n[2]*Dρ, n[3]*Dρ, -(uτ + coeff.b*Dρ)/coeff.a)
    uττ = F2/ρ
    gt = ScalarState(uτ, n[1]*Dρτ, n[2]*Dρτ, n[3]*Dρτ, -(uττ + coeff.b*Dρτ)/coeff.a)
    return gs, gt
end

@inline function _layer_dipole_potential(ic::PotentialDipolePulseIC,x_tau,coeff)
    d = ic.dipole
    τ,X,Y,Z = x_tau[1],x_tau[2],x_tau[3],x_tau[4]
    ρ = sqrt(X^2+Y^2+Z^2)
    _,f1,f2,f3 = pulse_profile_derivatives(d,τ-ρ)
    gs, gt = _layer_monopole(f1,f2,f3,(X/ρ,Y/ρ,Z/ρ),ρ,coeff)
    p = (d.px,d.py,d.pz)
    return _assemble(hyperboloidal_fU(d,x_tau,coeff),gs,p),
           _assemble(∂tau_hyperboloidal_fU(d,x_tau,coeff),gt,p)
end

"""
    hyperboloidal_fU(ic::PotentialDipolePulseIC, x_tau, coeff)

Exact layer state of the dipole, component by component: `A_t` is the scalar
dipole's layer state, and each `A_i` is `p̂_i` times the rescaled monopole
`u = f′(τ-ρ)/ρ`. Regular at `Ω = 0`.
"""
@inline hyperboloidal_fU(ic::PotentialDipolePulseIC,x_tau,coeff) =
    _layer_dipole_potential(ic,x_tau,coeff)[1]
"""Exact `τ` derivative of `hyperboloidal_fU`, used by residual tests."""
@inline ∂tau_hyperboloidal_fU(ic::PotentialDipolePulseIC,x_tau,coeff) =
    _layer_dipole_potential(ic,x_tau,coeff)[2]

"""
    dipole_flux(ic::PotentialDipolePulseIC, t, R) -> P

Exact electromagnetic energy flux OUT through the sphere `r = R` at time `t`,
near-zone terms included. With `F = f(t-r)/r`, the Poynting vector's radial
part is `∂_r∂_tF (∂_rF/R - ∂_t²F) (1 - (p̂·n)²)`, and `∮(1-(p̂·n)²)dΩ = 8π/3`:

    P(t,R) = (8π/3) R² ∂_r∂_tF · (∂_rF/R - ∂_t²F) .

Far from the source this is Larmor's `|p̈|²/(6π)` for `p = 4π p̂ f`.
"""
function dipole_flux(ic::PotentialDipolePulseIC,t,R)
    f0,f1,f2,_ = pulse_profile_derivatives(ic.dipole,t-R)
    Frt = -f2/R - f1/R^2
    Fr  = -f1/R - f0/R^2
    Ftt = f2/R
    return (8*Data.Number(π)/3)*R^2*Frt*(Fr/R - Ftt)
end
