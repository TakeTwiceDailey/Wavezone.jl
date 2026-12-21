# Incoming electromagnetic dipoles injected by a conserved current, for the
# 4-potential system . The
# electromagnetic counterpart of `IncomingMultipoleInjector`; the field is the
# arXiv:2612.12985's Hertz-potential dipole  with the scalar injector's envelope.

"""
    IncomingPotentialDipoleInjector(profile; parity=:electric, inner_radius, outer_radius)

Compact source that injects an incoming electric- or magnetic-parity `ℓ = 1`
dipole through the annulus `inner_radius < r < outer_radius`, in Lorenz gauge.
`profile` is an `IncomingMultipoleToneBurstIC` or `IncomingMultipolePulseIC`
with `ℓ = 1`; its complex envelope `f(v)`, `v = t + r`, and its `m = ±1` are
used, its normalization `Y_1m` is not.

With the Hertz potential `h = f(t+r)/r` and `p_m = (x̂ + i m ŷ)/√2`, the incoming
covector potentials (real parts taken) are

    magnetic:  a_t = 0,          a⃗ = ∇h × p_m,
    electric:  a_t = p_m·∇h,     a⃗ = p_m ∂_t h,

both exact vacuum solutions in Lorenz gauge, with `(E,B)_E = (B,-E)_M`.

**The source is arXiv:2612.12985's conserved current, not the scalar commutator per
component.** Tapering with `χ` (1 inside, 0 outside, the scalar injector's
`C7` step) gives `F_tap = d(χa)`, and the current that makes it a solution is
`R_ν = -∂^μ F^tap_{μν}`. In terms of the potential, with `W = ∂_t² - Δ`,

    R_ν = W(χ a_ν) + ∂_ν g,    g = ∂^μ(χ a_μ) = χ' n·a⃗,
    W(χ a_ν) = -[2χ' ∂_r a_ν + (χ'' + 2χ'/r) a_ν]       (W a_ν = 0).

The first term alone is the scalar injector applied to each component; it is
NOT conserved, because `χa` is not Lorenz in the annulus. The `∂_ν g` term
makes `∂^ν R_ν = 0` exactly, so with `H = 0` the evolved system `W A_ν = R_ν`
keeps the gauge constraint `C = ∂^μ A_μ` at zero. The evolved potential then
differs from `χa` by a pure gauge `∂_ν λ`, `W λ = -g`: the field `F` is
exactly arXiv:2612.12985's, `F_tap`. Check the injected field against `F`, not
against `χa` pointwise.

The field outside the annulus is zero before the wave arrives, so
`ZeroPotentialIC` is consistent initial data; `injection_time_window` is the
same as the scalar injector's.
"""
struct IncomingPotentialDipoleInjector{P<:AbstractIncomingMultipoleIC} <: AbstractWaveModel
    profile::P
    electric::Bool
    inner_radius::Data.Number
    outer_radius::Data.Number
end

function IncomingPotentialDipoleInjector(profile::AbstractIncomingMultipoleIC;
                                         parity::Symbol=:electric, inner_radius, outer_radius)
    @smart_assert parity in (:electric, :magnetic) "parity must be :electric or :magnetic, got :$parity"
    @smart_assert profile.ell == 1 && abs(profile.m) == 1 "the dipole injector needs an ℓ = 1, m = ±1 profile (got ℓ=$(profile.ell), m=$(profile.m))"
    @smart_assert isfinite(inner_radius) && isfinite(outer_radius) "injection radii must be finite"
    @smart_assert 0 < inner_radius < outer_radius "need 0 < inner_radius < outer_radius"
    return IncomingPotentialDipoleInjector(profile, parity === :electric,
                                           Data.Number(inner_radius), Data.Number(outer_radius))
end

@inline injection_time_window(model::IncomingPotentialDipoleInjector) =
    let (support_start,support_stop) = incoming_profile_support(model.profile)
        (support_start-model.outer_radius, support_stop-model.inner_radius)
    end

# The scalar injector's cutoff, which reads only the two radii.
@inline _annular_cutoff_derivatives(model::IncomingPotentialDipoleInjector,r) =
    _annular_cutoff_derivatives(
        IncomingMultipoleInjector(model.profile,model.inner_radius,model.outer_radius),r)

# Derivatives of h = f(t+r)/r through second order (complex), at r > 0:
# h_t, h_i, h_tt, h_ti, h_ij.
Base.@propagate_inbounds @inline function _hertz_derivatives(profile,t,x,y,z,r)
    f0,f1,f2,_ = _incoming_envelope_derivatives(profile,t+r)
    n = (x/r,y/r,z/r)
    D1 = f1/r - f0/r^2
    D2 = f2/r - 2*f1/r^2 + 2*f0/r^3
    Dt = f2/r - f1/r^2
    ht  = f1/r
    htt = f2/r
    hi  = ntuple(i -> n[i]*D1, Val(3))
    hti = ntuple(i -> n[i]*Dt, Val(3))
    hij = ntuple(i -> ntuple(j -> n[i]*n[j]*(D2 - D1/r) + (i == j ? D1/r : zero(D1)), Val(3)), Val(3))
    return ht,hi,htt,hti,hij,n
end

# The incoming covector potential a_ν and its derivatives ∂_μ a_ν (real),
# as a_ν = a[ν] and ∂_μ a_ν = da[μ][ν], indices (t,x,y,z).
Base.@propagate_inbounds @inline function incoming_dipole_potential(
        model::IncomingPotentialDipoleInjector,t,x,y,z)
    r = sqrt(x^2+y^2+z^2)
    ht,hi,htt,hti,hij,n = _hertz_derivatives(model.profile,t,x,y,z,r)
    s = Data.Number(sign(model.profile.m))
    zc = zero(ht)
    p = (complex(inv(sqrt(Data.Number(2))),zero(r)), complex(zero(r),s/sqrt(Data.Number(2))), zc)
    # Cross product (u × p)_i for a complex 3-tuple u.
    cross_p(u) = (u[2]*p[3]-u[3]*p[2], u[3]*p[1]-u[1]*p[3], u[1]*p[2]-u[2]*p[1])
    dot_p(u) = u[1]*p[1] + u[2]*p[2] + u[3]*p[3]
    if model.electric
        a  = (dot_p(hi), p[1]*ht, p[2]*ht, p[3]*ht)
        dt = (dot_p(hti), p[1]*htt, p[2]*htt, p[3]*htt)
        dl = ntuple(l -> (dot_p(hij[l]), p[1]*hti[l], p[2]*hti[l], p[3]*hti[l]), Val(3))
    else
        c  = cross_p(hi)
        a  = (zc, c[1], c[2], c[3])
        ct = cross_p(hti)
        dt = (zc, ct[1], ct[2], ct[3])
        dl = ntuple(l -> (cl = cross_p(hij[l]); (zc, cl[1], cl[2], cl[3])), Val(3))
    end
    return map(real,a), (map(real,dt), map(real,dl[1]), map(real,dl[2]), map(real,dl[3])), n, r
end

"""
    injector_current(model, t, x, y, z) -> NTuple{4}

The conserved source `R_ν` (covector, `(t,x,y,z)`) of
[`IncomingPotentialDipoleInjector`](@ref); zero outside the annulus and the
injection window.
"""
Base.@propagate_inbounds @inline function injector_current(
        model::IncomingPotentialDipoleInjector,t,x,y,z)
    zr = zero(Data.Number)
    Z4 = (zr,zr,zr,zr)
    start,stop = injection_time_window(model)
    (t <= start || t >= stop) && return Z4
    r2 = x^2+y^2+z^2
    (r2 <= model.inner_radius^2 || r2 >= model.outer_radius^2) && return Z4
    a,da,n,r = incoming_dipole_potential(model,t,x,y,z)
    _,chip,chipp = _annular_cutoff_derivatives(model,r)
    iszero(chip) && iszero(chipp) && return Z4
    # ∂_r a_ν and n·a⃗, n·∂_μ a⃗.
    dr(ν) = n[1]*da[2][ν] + n[2]*da[3][ν] + n[3]*da[4][ν]
    na = n[1]*a[2] + n[2]*a[3] + n[3]*a[4]
    nda(μ) = n[1]*da[μ][2] + n[2]*da[μ][3] + n[3]*da[μ][4]
    # ∂_ν g, g = χ' n·a⃗:  ∂_t g = χ' n·∂_t a⃗,
    # ∂_i g = χ'' n_i n·a⃗ + χ' [(a_i - n_i n·a⃗)/r + n·∂_i a⃗].
    dg = (chip*nda(1),
          chipp*n[1]*na + chip*((a[2]-n[1]*na)/r + nda(2)),
          chipp*n[2]*na + chip*((a[3]-n[2]*na)/r + nda(3)),
          chipp*n[3]*na + chip*((a[4]-n[3]*na)/r + nda(4)))
    lap = chipp + 2*chip/r
    return ntuple(ν -> -(2*chip*dr(ν) + lap*a[ν]) + dg[ν], Val(4))
end

supports_potential_state(::IncomingPotentialDipoleInjector) = true

# Ψ_ν = -∂_t A_ν, so a source R_ν of W A_ν = R_ν enters ∂_t Ψ_ν as -R_ν.
Base.@propagate_inbounds @inline function cartesian_source(
        model::IncomingPotentialDipoleInjector,U::PotentialState,x,t,params)
    R = injector_current(model,t,x[1],x[2],x[3])
    z = zero(FourVector)
    return StateVector(z,z,z,z,FourVector(-R[1],-R[2],-R[3],-R[4]))
end

function model_safety_checks(model::IncomingPotentialDipoleInjector,initial_data,params,op)
    @smart_assert state_type(initial_data) === PotentialState "the dipole injector drives the 4-potential system; pair it with a PotentialState initial condition (e.g. ZeroPotentialIC)"
    @smart_assert iszero(params.m) "the dipole injector solves the massless Maxwell equations"
    @smart_assert gauge_source(initial_data) isa Union{LorenzGauge,DampedGauge{LorenzGauge}} "the injector's current is conserved only for the Lorenz gauge source H = 0"
    # As for the scalar injector: no prescribed data may reach a surface the
    # scattered field crosses.
    @smart_assert !params.excise || !(excision_bc(initial_data) isa ExactExcisionBC) "incoming-wave injection cannot be combined with an EXACT excision boundary: prescribed data cannot include the unknown scattered field"
    @smart_assert !params.excise || !(interior_fill(initial_data) isa ExactInterior) "incoming-wave injection cannot be combined with the exact interior fill: use shell_interior=true"
    @smart_assert !params.excise || !(inner_shell_bc(initial_data) isa ExactExcisionBC) "incoming-wave injection cannot be combined with an EXACT inner-shell boundary"
    @smart_assert params.hyperboloidal_layer "incoming-wave injection requires a hyperboloidal exterior: no finite-radius data exist for the unknown scattered field"
    @smart_assert model.outer_radius < params.l/2 "the injection annulus must lie strictly inside the cube's inscribed sphere"
    start,_ = injection_time_window(model)
    @smart_assert start > 0 "the target profile must vanish initially on the annulus: support_start > outer_radius"
    return nothing
end

"""
    ZeroPotentialIC(; γ0=DEFAULT_GAUGE_DAMPING, layer=CovectorPotential())

Identically zero 4-potential data in Lorenz gauge (`H = 0`, damped at `γ0`):
the seed for radiation created later by a source such as
[`IncomingPotentialDipoleInjector`](@ref). The electromagnetic counterpart of
`ZeroInitialData`.
"""
struct ZeroPotentialIC{G<:AbstractGaugeSource,F<:AbstractPotentialLayerForm} <: AbstractInitialCondition
    gauge::G
    layer::F
end
ZeroPotentialIC(; γ0=DEFAULT_GAUGE_DAMPING, layer::AbstractPotentialLayerForm=CovectorPotential()) =
    ZeroPotentialIC(with_damping(LorenzGauge(),γ0), layer)

state_type(::ZeroPotentialIC) = PotentialState
gauge_source(ic::ZeroPotentialIC) = ic.gauge
potential_layer_form(ic::ZeroPotentialIC) = ic.layer
supports_hyperboloidal_layer(::ZeroPotentialIC) = true
@inline seed_fU(::ZeroPotentialIC,x) = zero(PotentialState)
@inline hyperboloidal_seed_fU(::ZeroPotentialIC,x_tau,coeff) = zero(PotentialState)
