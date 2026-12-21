# Electromagnetic fields for the diagnostics: one exact static solution with a known charge,
# and one localized pulse whose data are compatible with a homogeneous
# boundary condition.

"""
    CoulombIC(; q=1, center=(3.1,-2.2,1.3), γ0=DEFAULT_GAUGE_DAMPING)

The static field of a point charge `q` at `center` (Heaviside-Lorentz units,
`∇·E = ρ`): `A_t = -q/(4π|x - center|)`, `A_i = 0`, so `E = q r̂/(4π r²)` and
`∮ E·dS = q` through every surface enclosing `center`.

An exact solution of the vacuum 4-potential system wherever it is evaluated
(`□A_t = 0` off the charge; `∇^μA_μ = -∂_tA_t = 0`, so `C = 0`), so it must be
run EXCISED, with `center` inside the excised sphere for all time; asserted
in `initial_data_safety_checks`. The default centre is off the origin on
purpose (a symmetric fixture cannot see a swapped field component) and
off the grid nodes of the usual resolutions (the interior fill evaluates `fU`
at excised points too, and a node on the charge would be `Inf`). `C = 0`, so
the gauge damping `γ0` leaves it exact.
"""
struct CoulombIC <: AbstractInitialCondition
    q::Data.Number
    center::NTuple{3,Data.Number}
    γ0::Data.Number
end
CoulombIC(; q=one(Data.Number), center=(3.1,-2.2,1.3), γ0=DEFAULT_GAUGE_DAMPING) =
    CoulombIC(Data.Number(q),Data.Number.(Tuple(center)),Data.Number(γ0))
gauge_source(ic::CoulombIC) = with_damping(LorenzGauge(),ic.γ0)

state_type(::CoulombIC) = PotentialState
has_reference_solution(::CoulombIC) = true
has_reference_solution(::VacuumWave,::CoulombIC,mass) = iszero(mass)
supports_finite_outer_boundary(::CoulombIC,mass) = iszero(mass)
supports_excision_boundary(::CoulombIC) = true
supports_excision_boundary(::CoulombIC,mass) = iszero(mass)

function initial_data_safety_checks(ic::CoulombIC,params,op)
    @smart_assert params.excise "CoulombIC is singular at its charge; run it with excise=true"
    d = sqrt(sum(abs2,ic.center))
    @smart_assert d + params.R_orbit < params.r_exc "the charge at distance $d from the origin must stay inside the excised sphere (R_orbit = $(params.R_orbit), r_exc = $(params.r_exc))"
    return nothing
end

@inline function fU(ic::CoulombIC,x)
    dx, dy, dz = x[2]-ic.center[1], x[3]-ic.center[2], x[4]-ic.center[3]
    r2 = dx^2+dy^2+dz^2
    c = ic.q/(4*Data.Number(π)*r2*sqrt(r2))     # ∂_i(-q/4πr) = q x_i/(4π r³)
    t = _t_slot
    return StateVector(t(-ic.q/(4*Data.Number(π)*sqrt(r2))), t(c*dx), t(c*dy), t(c*dz),
                       zero(FourVector))
end
@inline ∂tfU(::CoulombIC,x) = zero(PotentialState)

"""
    MagneticPulseIC(; Amp=1, σ=8, center=(4,-3,2), outer_bc=MaxwellBC(),
                      gauge=LorenzGauge(), γ0=DEFAULT_GAUGE_DAMPING, violation=0,
                      layer=CovectorPotential())

Initial data only: a localized, time-symmetric magnetic pulse
`A = ∇ × (ẑ g)`, `g = Amp exp(-|x - center|²/σ²)`, `A_t = 0`, `∂_t A = 0`.

Constraint-satisfying: `∇·A = ∂_x∂_y g - ∂_y∂_x g = 0` and `Ψ_t = 0`, so
`C = 0`; `∂_t C = 0` and `E = 0` initially, so Gauss's law holds too. The
pulse is negligible at the outer boundary at `t = 0`, so its data are
compatible with any homogeneous boundary condition -- unlike a plane wave,
which has incoming content everywhere on a sphere.

There is no exact solution, so the outer boundary must be a homogeneous
`MaxwellBC` (default: transparent); `data = true` is refused.

`violation ≠ 0` seeds a gauge-constraint violation that changes NO field
strength: `Ψ_t += violation·exp(-|x - center|²/σ²)` (`Ψ_t = -∂_t A_t` does
not enter `E_i = ∂_i A_t - ∂_t A_i`), so `C = Ψ_t ≠ 0` while `F` is the
pulse's. It is the probe for gauge damping (`gauge = DampedGauge(...)`):
afterwards `∇·E = -∂_t C - γ0 C`, so the violation reaches F only through
its evolution. The gauge must have `H = 0` (the data assume it); it is
damped at `γ0` unless that is `0` or `gauge` is already a `DampedGauge`.

In a hyperboloidal layer the pulse is seeded from the Cauchy data where
`Ω = 1` and as zero beyond the onset, so it is valid data for either
`layer` formulation ([`AbstractPotentialLayerForm`](@ref)).
"""
struct MagneticPulseIC{B<:MaxwellBC,G<:AbstractGaugeSource,F<:AbstractPotentialLayerForm} <: AbstractInitialCondition
    Amp::Data.Number
    σ::Data.Number
    center::NTuple{3,Data.Number}
    outer_bc::B
    gauge::G
    violation::Data.Number
    layer::F
end
function MagneticPulseIC(; Amp=one(Data.Number), σ=Data.Number(8), center=(4.0,-3.0,2.0),
                         outer_bc::MaxwellBC=MaxwellBC(),
                         gauge::Union{LorenzGauge,DampedGauge{LorenzGauge}}=LorenzGauge(),
                         γ0=DEFAULT_GAUGE_DAMPING, violation=zero(Data.Number),
                         layer::AbstractPotentialLayerForm=CovectorPotential())
    @smart_assert !has_boundary_data(outer_bc) "MagneticPulseIC has no exact solution to supply boundary data"
    return MagneticPulseIC(Data.Number(Amp),Data.Number(σ),Data.Number.(Tuple(center)),
                           outer_bc,with_damping(gauge,γ0),Data.Number(violation),layer)
end
outer_bc(ic::MagneticPulseIC) = ic.outer_bc
gauge_source(ic::MagneticPulseIC) = ic.gauge
potential_layer_form(ic::MagneticPulseIC) = ic.layer

state_type(::MagneticPulseIC) = PotentialState
supports_finite_outer_boundary(::MagneticPulseIC,mass) = iszero(mass)

# ∂_i g = -2ρ_i g/σ²,  ∂_i∂_j g = (4ρ_iρ_j/σ⁴ - 2δ_ij/σ²) g,  ρ = x - center.
# A_x = ∂_y g, A_y = -∂_x g, so ∂_i A_x = ∂_i∂_y g and ∂_i A_y = -∂_i∂_x g.
@inline function seed_fU(ic::MagneticPulseIC,x)
    ρ = (x[2]-ic.center[1], x[3]-ic.center[2], x[4]-ic.center[3])
    s2 = ic.σ^2
    e = exp(-(ρ[1]^2+ρ[2]^2+ρ[3]^2)/s2)
    g = ic.Amp*e
    gi(i) = -2ρ[i]*g/s2
    gij(i,j) = (4ρ[i]*ρ[j]/s2^2 - (i == j ? 2/s2 : zero(s2)))*g
    z = zero(g)
    A(i) = FourVector(z, gij(i,2), -gij(i,1), z)
    Ψt = ic.violation*e
    return StateVector(FourVector(z, gi(2), -gi(1), z), A(1), A(2), A(3), FourVector(Ψt, z, z, z))
end

# In a hyperboloidal layer. Where Ω = 1 the layer slice is the
# Cauchy slice (τ = t) and the layer variables are the Cauchy ones (a = 1,
# b = 0, so P = Ψ) in BOTH formulations, so the seed is `seed_fU` there. Beyond the onset the
# slices differ; the pulse is required to be negligible there, and the seed
# is zero.
supports_hyperboloidal_layer(::MagneticPulseIC) = true
@inline hyperboloidal_seed_fU(ic::MagneticPulseIC,x_tau,coeff) =
    coeff.omega == 1 ? seed_fU(ic,x_tau) : zero(PotentialState)

function initial_data_safety_checks(ic::MagneticPulseIC,params,op)
    params.hyperboloidal_layer || return nothing
    d = params.Rlayer - sqrt(sum(abs2,ic.center))
    @smart_assert d > 0 && exp(-(d/ic.σ)^2) < 1e-16 "MagneticPulseIC is seeded as zero beyond the layer onset R=$(params.Rlayer), but its Gaussian (σ=$(ic.σ), |center|=$(sqrt(sum(abs2,ic.center)))) is not negligible there: exp(-(d/σ)²) = $(exp(-(d/ic.σ)^2))"
    return nothing
end
