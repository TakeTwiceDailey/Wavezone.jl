# Generalized Lorenz gauge for the electromagnetic 4-potential.
#
# The 4-potential system (arXiv:2612.12985 Eqs. EMStaticSystem1-3) is the scalar
# system with a free index plus one source: imposing `∇^μ A_μ = H(x^α)` turns
# Maxwell's equations into `□A_ν = ∇_ν H`, so in first-order form
#
#     ∂_t Ψ_μ + ∇_i(α ψ^i_μ - β^i Ψ_μ) = α ∂_μ H .
#
# `H` is a function of spacetime, chosen with the problem. It travels with the
# initial condition (`gauge_source(ic)`) because an exact solution exists only
# in a particular gauge: keeping the two together makes it impossible to
# evolve analytic data in a gauge other than the one they solve.
#
# The source enters ONLY the `Ψ_μ` equation. The reduction constraints
# `C_{iμ} = ∂_i A_μ - ψ_{iμ}` involve only the `A_μ` and `ψ_{iμ}` equations,
# which are the scalar's per component, so the scalar's constraint damping
# and its SAT corrections carry over unchanged. The gauge constraint
# `C = ∇^μ A_μ - H` is damped in the bulk only when the source is wrapped in
# `DampedGauge` (arXiv:2612.12985 Eq. EMStaticSystem3Damped) -- the default for the
# 4-potential initial conditions, at `DEFAULT_GAUGE_DAMPING`; otherwise it is
# held by the initial data and the boundary.

"""Supertype for the gauge source `H(x^α)` of the generalized Lorenz gauge."""
abstract type AbstractGaugeSource end

"""
    LorenzGauge()

The classical Lorenz gauge, `H = 0`. The default for every initial condition;
adds nothing to the right-hand side, so the source-free arithmetic is
unchanged.
"""
struct LorenzGauge <: AbstractGaugeSource end

"""
    gauge_source(ic) -> AbstractGaugeSource

The gauge the problem is evolved in. Defaults to `LorenzGauge()`; an
initial condition whose analytic solution lives in another gauge returns that
gauge here.
"""
gauge_source(::AbstractInitialCondition) = LorenzGauge()

"""
    gauge_value(g, xμ) -> H(xμ)
    gauge_gradient(g, xμ) -> ∂_μ H(xμ)   (index down, `μ = t,x,y,z`)

A concrete gauge source implements both, as closed-form functions of the
spacetime point `xμ = (t,x,y,z)`; they are evaluated inside kernels.
"""
function gauge_value end
function gauge_gradient end

@inline gauge_value(::LorenzGauge,xμ) = zero(Data.Number)
@inline gauge_gradient(::LorenzGauge,xμ) = zero(FourVector)

"""
    DampedGauge(source; γ0)

`source` with bulk damping of the gauge constraint (arXiv:2612.12985 Eqs.
EMDamped, EMStaticSystem3Damped): `□A_ν = ∇_ν H + γ0 n_ν C`, i.e.

    ∂_t Ψ_μ += γ0 α n_μ C ,   C = n^μ Ψ_μ + γ^{ij} ψ_{ij} - Γ^μ A_μ - H .

In the flat Cauchy blocks (`α = 1`, `n_μ = (-1,0,0,0)`, `Γ^μ = 0`) only the
`Ψ_t` slot changes, by `-γ0 C`, and `C` then obeys the telegraph equation
`∂_t²C + γ0 ∂_t C - ∇²C = 0`: every nonconstant mode decays, the constant
one does not, and `γ0 < 0` is unstable (refused). The term is algebraic in
the state, so no characteristic variable or SAT changes.

`H` and `∂H` are `source`'s. The exact solution of a damped problem depends
on `γ0`, which is why the damping lives in the gauge, and so with the
initial condition, rather than in the solver. Pure damping (`H = 0`) runs in
every block, the moving body shells included; a nonzero `H` is refused with
the inner shells.
"""
struct DampedGauge{G<:AbstractGaugeSource} <: AbstractGaugeSource
    source::G
    γ0::Data.Number
    function DampedGauge(source::G,γ0) where {G<:AbstractGaugeSource}
        @smart_assert !(source isa DampedGauge) "the gauge is already damped"
        @smart_assert γ0 >= 0 "γ0 < 0 makes the gauge constraint grow (got γ0 = $γ0)"
        return new{G}(source,Data.Number(γ0))
    end
end
DampedGauge(source::AbstractGaugeSource=LorenzGauge(); γ0) = DampedGauge(source,γ0)

"""
    DEFAULT_GAUGE_DAMPING = 1

The `γ0` every 4-potential initial condition uses unless told otherwise.
Measured: in a conducting box a
gauge-only violation decays as the telegraph equation predicts, and every
measured quantity -- the constraint, the Gauss charge it induces, the
leakage of gauge energy into F -- kept improving up to `γ0 = 1`, the largest
value tried. `γ0 = 0` turns the damping off.
"""
const DEFAULT_GAUGE_DAMPING = one(Data.Number)

"""
    with_damping(gauge, γ0)

`gauge` damped at rate `γ0`; unchanged if `γ0 = 0` or it is already damped
(an explicit `DampedGauge` wins over an IC's default).
"""
with_damping(g::DampedGauge,γ0) = g
with_damping(g::AbstractGaugeSource,γ0) = iszero(γ0) ? g : DampedGauge(g,γ0)

@inline gauge_value(g::DampedGauge,xμ) = gauge_value(g.source,xμ)
@inline gauge_gradient(g::DampedGauge,xμ) = gauge_gradient(g.source,xμ)

"""
    gauge_constraint(U, H)

`C = ∇^μ A_μ - H` from a 4-potential state in a flat block with Cartesian
`ψ_i`: `Ψ_t + ψ_{x,x} + ψ_{y,y} + ψ_{z,z} - H`.
"""
@inline gauge_constraint(U,H) = U.Ψ[1] + U.ψx[2] + U.ψy[3] + U.ψz[4] - H

# The Cauchy blocks are flat Minkowski in their own (Cartesian or mapped)
# coordinates, so `α = 1` and `∂_μ H` is the Cartesian-time gradient. `U` is
# the point's own state, read only by the damping.
# `gs` scales the damping rate at this point (`damp_scale`, src/core/rhs.jl):
# γ0·gs, the boundary-localized profile. 1 is the uniform γ0.
@inline add_gauge_source(::LorenzGauge,rhs,U,xμ,gs=one(Data.Number)) = rhs
# Only a PotentialState reaches this method: `solve` refuses a nonzero gauge
# source for any other state type.
@inline add_gauge_source(g::AbstractGaugeSource,rhs,U,xμ,gs=one(Data.Number)) =
    rhs + StateVector(zero(FourVector),zero(FourVector),zero(FourVector),
                      zero(FourVector),gauge_gradient(g,xμ))
@inline function add_gauge_source(g::DampedGauge,rhs,U,xμ,gs=one(Data.Number))
    rhs = add_gauge_source(g.source,rhs,U,xμ)
    C = gauge_constraint(U,gauge_value(g.source,xμ))
    z = zero(eltype(C))
    return rhs + StateVector(zero(FourVector),zero(FourVector),zero(FourVector),
                             zero(FourVector),FourVector(-g.γ0*gs*C,z,z,z))
end

# Shell form: the position is read from the block's geometry array only when
# a source is actually present, so the `H = 0` path adds no memory traffic.
@inline add_gauge_source(::LorenzGauge,rhs,U,Λ,inds,t,gs=one(Data.Number)) = rhs
Base.@propagate_inbounds @inline function add_gauge_source(g::AbstractGaugeSource,rhs,U,Λ,inds,t,gs=one(Data.Number))
    x = Λ[inds...].x
    return add_gauge_source(g,rhs,U,FourVector(t,x[1],x[2],x[3]),gs)
end
# Damping alone needs no position, so it adds no geometry read. The moving
# body shells use it too: their coordinates co-move but their components stay
# in the inertial basis and their slices are t' = t, so n_ν = (-1,0,0,0) and
# `C` is the flat expression (the shift enters only n^μ, i.e. the shifted
# fluxes). Co-moving components would instead need the inhomogeneous H' of an
# accelerating frame; this formulation does not.
@inline function add_gauge_source(g::DampedGauge{LorenzGauge},rhs,U,Λ,inds,t,gs=one(Data.Number))
    z = zero(eltype(U.Ψ))
    return add_gauge_source(g,rhs,U,FourVector(z,z,z,z),gs)
end

# ---------------------------------------------------------------------------
# The hyperboloidal layer (arXiv:2612.12985 Sec. "The layer as a
# stationary 3+1 background").
#
# Each Cartesian component is rescaled like the scalar, A_μ = Ω u_μ, and a
# physical source S_μ of the wave equation enters the layer's P equation as
# 𝓛 Ω⁻³ S_μ. It stays regular at scri only if S = O(Ω³). The gauge constraint
# falls off like Ω (C = Ω ĉ, `layer_gauge_constraint`), so the damping rate is
# weighted γ0 → γ0 Ω², the minimal weight: the term becomes -𝓛 γ0 ĉ in the
# P_t slot, finite and nonzero at scri. Since Ω ≡ 1 (and 𝓛 = 1) for ρ ≤ R
# and Ω is infinitely flat there, this is exactly the Cauchy term inside the
# onset, so no separate window is needed. A nonzero H would need H = Ω³ Ĥ;
# no gauge source implements that, so `solve` requires one that vanishes in
# the layer.

"""
    gauge_vanishes_in_layer(gauge) -> Bool

Whether the gauge source `H` is zero wherever the layer coefficients differ
from the Cauchy ones, which the layer kernels assume.
"""
gauge_vanishes_in_layer(::LorenzGauge) = true
gauge_vanishes_in_layer(g::DampedGauge) = gauge_vanishes_in_layer(g.source)
gauge_vanishes_in_layer(::AbstractGaugeSource) = false

"""
    layer_gauge_constraint(U, C, n) -> ĉ = C/Ω

The gauge constraint of the rescaled potential, in the layer variables
`(u_μ, D_{iμ}, P_μ)` with layer coefficients `C` and compact radial normal
`n`, for `H = 0`. With `v_μ = ∂_τ u_μ = -a P_μ - b n^j D_{jμ}`,

    ĉ = -(v_t + n^i v_i) + (Ω²/𝓛) n^i v_i + (ΩΩ′/𝓛) n^i u_i
        + (Ω²/𝓛 - Ω) n^i n^j D_{ji} + Ω D_{ii} ,

regular at scri, where it reduces to `-(v_t + n^i v_i)`. At Ω = 1 it is the
Cauchy `gauge_constraint`. Checked against `C/Ω` of a non-Lorenz outgoing
field to 1e-11 at S-ρ = 1e-4.
"""
@inline function layer_gauge_constraint(U,C,n)
    nx,ny,nz = n
    Ω,Ωp,L = C.omega,C.omega_prime,C.ell
    Dn = nx*U.ψx + ny*U.ψy + nz*U.ψz          # n^j D_{jμ}
    v  = -C.a*U.Ψ - C.b*Dn                    # ∂_τ u_μ
    nv = nx*v[2] + ny*v[3] + nz*v[4]
    nu = nx*U.ψ[2] + ny*U.ψ[3] + nz*U.ψ[4]
    nnD = nx*Dn[2] + ny*Dn[3] + nz*Dn[4]
    trD = U.ψx[2] + U.ψy[3] + U.ψz[4]
    return -(v[1] + nv) + (Ω^2/L)*nv + (Ω*Ωp/L)*nu + (Ω^2/L - Ω)*nnD + Ω*trD
end

"""
    add_layer_gauge_source(gauge, Pt, U, C, n) -> Pt

The gauge terms of the layer's `P` equation: none for `H = 0`, and
`-𝓛 γ0 ĉ` in the `P_t` slot for damping (see the weighting note above).
"""
@inline add_layer_gauge_source(::LorenzGauge,Pt,U,C,n) = Pt
@inline function add_layer_gauge_source(g::DampedGauge{LorenzGauge},Pt,U,C,n)
    c = layer_gauge_constraint(U,C,n)
    z = zero(c)
    return Pt + FourVector(-C.ell*g.γ0*c,z,z,z)
end

"""
    PlaneWaveGauge(; Amp, kx, ky, kz, ω)

`H = □χ` for the plane wave `χ = Amp cos(2π(k·x - ωt))` (cycle wavenumbers,
as `PlaneWaveIC`), i.e.

    H = (2π)²(ω² - |k|²) χ .

The pure-gauge potential `A_μ = ∂_μ χ` is then an exact solution with this
`H` (`∇^μ ∂_μ χ = □χ = H`, `□ ∂_ν χ = ∂_ν H`), which is what makes it a
manufactured test of the source. `ω = |k|` gives `H = 0`: a residual gauge
wave of the classical Lorenz gauge.
"""
struct PlaneWaveGauge <: AbstractGaugeSource
    Amp::Data.Number
    kx::Data.Number
    ky::Data.Number
    kz::Data.Number
    ω::Data.Number
end
PlaneWaveGauge(; Amp=one(Data.Number), kx=Data.Number(2//250), ky=Data.Number(-1//250),
               kz=Data.Number(3//250), ω=Data.Number(5//250)) =
    PlaneWaveGauge(Data.Number(Amp),Data.Number(kx),Data.Number(ky),
                   Data.Number(kz),Data.Number(ω))

@inline _gauge_phase(g::PlaneWaveGauge,xμ) =
    TWO_PI*(-g.ω*xμ[1] + g.kx*xμ[2] + g.ky*xμ[3] + g.kz*xμ[4])
@inline _gauge_factor(g::PlaneWaveGauge) =
    TWO_PI^2*(g.ω^2 - (g.kx^2 + g.ky^2 + g.kz^2))

@inline gauge_value(g::PlaneWaveGauge,xμ) =
    _gauge_factor(g)*g.Amp*cos(_gauge_phase(g,xμ))

# ∂_μ cos(φ) = -sin(φ) ∂_μ φ, with ∂_μ φ = 2π(-ω, kx, ky, kz).
@inline function gauge_gradient(g::PlaneWaveGauge,xμ)
    c = -_gauge_factor(g)*g.Amp*sin(_gauge_phase(g,xμ))*TWO_PI
    return FourVector(-c*g.ω, c*g.kx, c*g.ky, c*g.kz)
end
