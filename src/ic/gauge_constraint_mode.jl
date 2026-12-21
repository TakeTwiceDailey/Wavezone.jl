"""
    GaugeConstraintModeIC(; Amp=1, kx=3/250, ky=-2/250, kz=1/250, γ0=DEFAULT_GAUGE_DAMPING)

Exact solution of the gauge-DAMPED 4-potential system that violates the
gauge constraint, so that its decay can be measured against a closed form:

    A_t = Amp E(t) cos(K·x),   A_i = 0,   K = 2π k,
    E(t) = e^{-γ0 t/2} cos(Ω t)    (Ω² = |K|² - γ0²/4 > 0, underdamped)
    E(t) = e^{-γ0 t/2} cosh(μ t)   (μ² = γ0²/4 - |K|² ≥ 0, overdamped/critical)

evolved in `DampedGauge(LorenzGauge(); γ0)` (`gauge_source(ic)`).

Derivation: with `H = 0` the damped system is `□A_ν = γ0 n_ν C`,
`C = ∇^μ A_μ`, `n_ν = (-1,0,0,0)`. The ansatz `A_ν = a_ν e^{st + iK·x}` gives
`(s² + |K|²) a_i = 0` and `(s² + |K|²) a_t = γ0 C = -γ0 s a_t`, so `a_i = 0`
and `s² + γ0 s + |K|² = 0` -- the telegraph dispersion relation
(arXiv:2612.12985 Eq. GaugeConstraintDamped). Above, the real part of the
oscillatory pair, or the even combination of the two real roots `-γ0/2 ± μ`
(at critical damping, `μ = 0`, that is the single root's `e^{-γ0 t/2}`).
Its constraint is `C = -∂_t A_t ≠ 0`; with `γ0 = 0` it is an undamped wave
of pure constraint violation. In the overdamped branch the slow root
`-γ0/2 + μ ≈ -|K|²/γ0` dominates: long modes decay SLOWLY under strong
damping, which this solution exhibits.
"""
struct GaugeConstraintModeIC <: AbstractInitialCondition
    Amp::Data.Number
    kx::Data.Number
    ky::Data.Number
    kz::Data.Number
    γ0::Data.Number
end

function GaugeConstraintModeIC(; Amp=one(Data.Number), kx=Data.Number(3//250),
                               ky=Data.Number(-2//250), kz=Data.Number(1//250),
                               γ0=DEFAULT_GAUGE_DAMPING)
    @smart_assert γ0 >= 0 "γ0 must be non-negative"
    return GaugeConstraintModeIC(Data.Number(Amp),Data.Number(kx),Data.Number(ky),
                                 Data.Number(kz),Data.Number(γ0))
end

state_type(::GaugeConstraintModeIC) = PotentialState
gauge_source(ic::GaugeConstraintModeIC) = DampedGauge(LorenzGauge(),ic.γ0)

has_reference_solution(::GaugeConstraintModeIC) = true
has_reference_solution(::VacuumWave,::GaugeConstraintModeIC,mass) = iszero(mass)
supports_finite_outer_boundary(::GaugeConstraintModeIC,mass) = iszero(mass)
supports_excision_boundary(::GaugeConstraintModeIC) = true
supports_excision_boundary(::GaugeConstraintModeIC,mass) = iszero(mass)

@inline _K2(ic::GaugeConstraintModeIC) = TWO_PI^2*(ic.kx^2+ic.ky^2+ic.kz^2)

# Temporal factor E(t) and its first two derivatives; E solves
# E'' + γ0 E' + |K|² E = 0, which gives E'' without a third formula.
@inline function _mode_time(ic::GaugeConstraintModeIC,t)
    d = exp(-ic.γ0*t/2)
    Ω2 = _K2(ic) - ic.γ0^2/4
    if Ω2 > 0
        Ω = sqrt(Ω2); c, s = cos(Ω*t), sin(Ω*t)
        E  = d*c
        E1 = d*(-ic.γ0/2*c - Ω*s)
    else
        μ = sqrt(-Ω2); c, s = cosh(μ*t), sinh(μ*t)
        E  = d*c
        E1 = d*(-ic.γ0/2*c + μ*s)
    end
    E2 = -ic.γ0*E1 - _K2(ic)*E
    return E, E1, E2
end

# A_t only: every state slot is (value, 0, 0, 0).
@inline _t_slot(v) = (z = zero(v); FourVector(v,z,z,z))

@inline function fU(ic::GaugeConstraintModeIC,x)
    E, E1, _ = _mode_time(ic,x[1])
    φ = TWO_PI*(ic.kx*x[2] + ic.ky*x[3] + ic.kz*x[4])
    c, s = cos(φ), sin(φ)
    a = ic.Amp
    return StateVector(_t_slot(a*E*c), _t_slot(-a*E*TWO_PI*ic.kx*s),
                       _t_slot(-a*E*TWO_PI*ic.ky*s), _t_slot(-a*E*TWO_PI*ic.kz*s),
                       _t_slot(-a*E1*c))                                # Ψ = -∂_t A
end

@inline function ∂tfU(ic::GaugeConstraintModeIC,x)
    _, E1, E2 = _mode_time(ic,x[1])
    φ = TWO_PI*(ic.kx*x[2] + ic.ky*x[3] + ic.kz*x[4])
    c, s = cos(φ), sin(φ)
    a = ic.Amp
    return StateVector(_t_slot(a*E1*c), _t_slot(-a*E1*TWO_PI*ic.kx*s),
                       _t_slot(-a*E1*TWO_PI*ic.ky*s), _t_slot(-a*E1*TWO_PI*ic.kz*s),
                       _t_slot(-a*E2*c))
end
