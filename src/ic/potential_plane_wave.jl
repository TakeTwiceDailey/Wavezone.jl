"""
    PotentialPlaneWaveIC(; Amp=1, kx=3/250, ky=3/250, kz=3/250,
                           polarization=(0,1,-1,0), gauge=LorenzGauge(),
                           outer_bc=ExactOuterBC(), γ0=DEFAULT_GAUGE_DAMPING)

Exact electromagnetic plane wave in 4-potential form, optionally carrying a
pure-gauge wave that makes the gauge source nonzero:

    A_μ = Amp ε_μ cos(2π(k·x - ωt))  +  ∂_μ χ ,     ω = |k| .

- The radiative part has wave vector `k` (cycle wavenumbers, as
  `PlaneWaveIC`) and polarization `ε_μ = polarization` (index down,
  `μ = t,x,y,z`). Its Lorenz condition `ω ε_t + ε⃗·k⃗ = 0` is asserted, so the
  wave satisfies the gauge constraint exactly; `ε` need not be purely spatial
  or transverse beyond that (a component along `k_μ` is itself pure gauge).
- With `gauge = PlaneWaveGauge(...)` the pure-gauge part `χ` is that gauge's
  plane wave and the problem is evolved with `H = □χ ≠ 0`
  (`gauge_source(ic)`), so the source term is exercised against a closed-form
  solution. With the default `LorenzGauge()` there is no `χ` and `H = 0`.
- `γ0` damps the gauge constraint (`DampedGauge`; `0` turns it off, an
  explicit `DampedGauge` passed as `gauge` wins). Both parts have `C = 0`, so
  the damping term vanishes on this solution and it stays exact.
- `outer_bc` selects the outer-boundary condition (`ExactOuterBC` or
  `MaxwellBC`); the wave has incoming content everywhere on a sphere, so the
  homogeneous `MaxwellBC` changes the solution and only `data = true` keeps
  it exact.

Both parts solve the system exactly, and so does their sum: the radiative part
has `∇^μA_μ = 0`, `□A = 0`; the gauge part has `∇^μA_μ = H`, `□A = ∇H`.
"""
struct PotentialPlaneWaveIC{G<:AbstractGaugeSource,B<:AbstractOuterBC} <: AbstractInitialCondition
    Amp::Data.Number
    kx::Data.Number
    ky::Data.Number
    kz::Data.Number
    ε::FourVector
    gauge::G
    outer_bc::B
end

function PotentialPlaneWaveIC(; Amp=one(Data.Number), kx=Data.Number(3//250),
                              ky=Data.Number(3//250), kz=Data.Number(3//250),
                              polarization=(0,1,-1,0), gauge::AbstractGaugeSource=LorenzGauge(),
                              outer_bc::AbstractOuterBC=ExactOuterBC(),
                              γ0=DEFAULT_GAUGE_DAMPING)
    ε = FourVector(Data.Number.(Tuple(polarization))...)
    ω = sqrt(kx^2+ky^2+kz^2)
    @smart_assert ω > 0 "the wave vector must be nonzero"
    lorenz = ω*ε[1] + ε[2]*kx + ε[3]*ky + ε[4]*kz
    @smart_assert abs(lorenz) <= 100*eps(Data.Number)*ω*maximum(abs,ε) "polarization violates the Lorenz condition ω ε_t + ε⃗·k⃗ = 0 (residual $lorenz)"
    return PotentialPlaneWaveIC(Data.Number(Amp),Data.Number(kx),Data.Number(ky),
                                Data.Number(kz),ε,with_damping(gauge,γ0),outer_bc)
end

state_type(::PotentialPlaneWaveIC) = PotentialState
gauge_source(ic::PotentialPlaneWaveIC) = ic.gauge
outer_bc(ic::PotentialPlaneWaveIC) = ic.outer_bc

has_reference_solution(::PotentialPlaneWaveIC) = true
has_reference_solution(::VacuumWave,::PotentialPlaneWaveIC,mass) = iszero(mass)
supports_finite_outer_boundary(::PotentialPlaneWaveIC,mass) = iszero(mass)
supports_excision_boundary(::PotentialPlaneWaveIC) = true
supports_excision_boundary(::PotentialPlaneWaveIC,mass) = iszero(mass)

@inline _ω(ic::PotentialPlaneWaveIC) = sqrt(ic.kx^2+ic.ky^2+ic.kz^2)
@inline _phase(ic::PotentialPlaneWaveIC,x) =
    TWO_PI*(-_ω(ic)*x[1] + ic.kx*x[2] + ic.ky*x[3] + ic.kz*x[4])

# Radiative part, A = Amp ε cos φ with ∂_t φ = -2πω, ∂_i φ = 2π k_i.
@inline function _radiative_fU(ic::PotentialPlaneWaveIC,x)
    c, s = cos(_phase(ic,x)), sin(_phase(ic,x))
    a = ic.Amp*ic.ε
    return StateVector(c*a, (-TWO_PI*ic.kx*s)*a, (-TWO_PI*ic.ky*s)*a,
                       (-TWO_PI*ic.kz*s)*a, (-TWO_PI*_ω(ic)*s)*a)   # Ψ = -∂_t A
end

@inline function _radiative_∂tfU(ic::PotentialPlaneWaveIC,x)
    c, s = cos(_phase(ic,x)), sin(_phase(ic,x))
    a = ic.Amp*ic.ε
    w = TWO_PI*_ω(ic)
    return StateVector((w*s)*a, (TWO_PI*ic.kx*w*c)*a, (TWO_PI*ic.ky*w*c)*a,
                       (TWO_PI*ic.kz*w*c)*a, (w*w*c)*a)
end

# Pure-gauge part, A_μ = ∂_μ χ for the gauge's own plane wave
# χ = b cos φ_g, ∂_μ φ_g = g_μ = 2π(-ω_g, k_g):
#     A_μ = -b g_μ sin φ_g,  ∂_i A_μ = -b g_μ g_i cos φ_g,  Ψ_μ = -∂_t A_μ = b g_μ g_t cos φ_g.
@inline _gauge_fU(::LorenzGauge,x) = zero(PotentialState)
@inline _gauge_∂tfU(::LorenzGauge,x) = zero(PotentialState)

@inline _gauge_covector(g::PlaneWaveGauge) =
    FourVector(-TWO_PI*g.ω, TWO_PI*g.kx, TWO_PI*g.ky, TWO_PI*g.kz)

@inline function _gauge_fU(g::PlaneWaveGauge,x)
    φ = _gauge_phase(g,x); c, s = cos(φ), sin(φ)
    gμ = _gauge_covector(g)
    return StateVector((-g.Amp*s)*gμ, (-g.Amp*gμ[2]*c)*gμ, (-g.Amp*gμ[3]*c)*gμ,
                       (-g.Amp*gμ[4]*c)*gμ, (g.Amp*gμ[1]*c)*gμ)
end

# ∂_t of the above: ∂_t sin φ_g = g_t cos φ_g, ∂_t cos φ_g = -g_t sin φ_g.
@inline function _gauge_∂tfU(g::PlaneWaveGauge,x)
    φ = _gauge_phase(g,x); c, s = cos(φ), sin(φ)
    gμ = _gauge_covector(g); gt = gμ[1]
    return StateVector((-g.Amp*gt*c)*gμ, (g.Amp*gμ[2]*gt*s)*gμ, (g.Amp*gμ[3]*gt*s)*gμ,
                       (g.Amp*gμ[4]*gt*s)*gμ, (-g.Amp*gt*gt*s)*gμ)
end

# Damping changes nothing here: both parts have C = 0, so the damping term
# vanishes on this solution and the wave is exact in the damped gauge too.
@inline _gauge_fU(g::DampedGauge,x) = _gauge_fU(g.source,x)
@inline _gauge_∂tfU(g::DampedGauge,x) = _gauge_∂tfU(g.source,x)

@inline fU(ic::PotentialPlaneWaveIC,x) = _radiative_fU(ic,x) + _gauge_fU(ic.gauge,x)
@inline ∂tfU(ic::PotentialPlaneWaveIC,x) = _radiative_∂tfU(ic,x) + _gauge_∂tfU(ic.gauge,x)
