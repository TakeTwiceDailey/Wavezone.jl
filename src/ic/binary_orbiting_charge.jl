# Exact retarded-time solution for two equal scalar charges on a common
# circular orbit, diametrically opposite each other (φ and φ+π). The
# massless flat-wave problem is the default and has only the Liénard-Wiechert
# term. An optional nonzero Klein–Gordon mass adds the Bessel tail used by
# finite-radius Cauchy runs (Poisson 2011 formalism).

using SpecialFunctions, FastGaussQuadrature

# The whole IC struct is passed as an argument to every GPU kernel that
# needs fU/∂tfU, whether or not that kernel touches the seed field --
# CUDA requires the *entire* argument type to be isbits, not just the
# fields a given kernel reads. A Symbol field breaks that (Symbol is
# boxed), so the seed selector is stored as this bits-backed enum
# internally; the constructor still accepts the friendlier seed::Symbol
# keyword and converts it once, at construction time.
@enum SeedMode EternalSeed UniformSeed ZeroSeed

"""
    BinaryScalarChargeIC(; q=1.0, R=100/6, ω=0.75/(100/6), φ=0.0, m=default_mass(),
                            t_lookback=200.0, n_panels=64, quad_order=8, seed=:eternal,
                            exact_outer_bc=true)

Exact retarded-time solution for two equal scalar charges on a common
circular orbit of radius `R`, diametrically opposite each other (phases `φ`
and `φ+π`). For `m=0` this is the Liénard-Wiechert solution of the flat
massless wave equation. An optional nonzero `m` adds the Bessel-function
tail required by the massive Klein–Gordon equation (Poisson 2011 formalism).
The excision boundaries orbit with the charges themselves (see
`orbit_params`/`φ_of`/`crossing_velocity` below).

Keyword arguments:
- `q`, `R`, `ω`, `φ`: charge magnitude, orbital radius, angular velocity, and
  initial phase of charge 1 (charge 2 sits at `φ+π`).
- `m`: Klein-Gordon mass, shared with `solve(...; m=...)`.
- `t_lookback`, `n_panels`, `quad_order`: the tail integral's look-back
  window, composite-quadrature panel count, and Gauss-Legendre order per
  panel -- chosen empirically for convergence, not fixed constants.
- `seed`: what `solve()` uses to seed active grid points at t=0 --
  `:eternal` (default: the true orbiting solution everywhere), `:uniform`
  (a uniform-motion stand-in, useful for isolating boundary-injection error
  from background dispersion error), or `:zero` (cold start). The excision
  boundaries always inject the true orbiting solution regardless of `seed`.
- `exact_outer_bc`: whether the outer radial boundary (`SAT_out`) relaxes
  toward the true retarded-time solution (default, `true`) or toward `Zero`
  (`false`) -- `fU` is expensive here (a root solve plus quadrature per
  point per stage), so `false` is a deliberate, cheap stand-in for
  iterating on other parts of a run. It makes the outer boundary condition
  physically wrong, so leave this at `true` for any run whose accuracy or
  convergence you intend to trust.
"""
struct BinaryScalarChargeIC{Nq} <: AbstractInitialCondition
    q::Float64            # charge magnitude (both charges, same sign)
    R::Float64            # orbital radius (both charges)
    ω::Float64            # angular velocity
    φ::Float64            # initial phase of charge 1 (charge 2 is φ+π)
    m::Float64            # Klein-Gordon mass
    t_lookback::Float64   # tail-integral look-back window (coordinate time)
    n_panels::Int         # composite-quadrature panel count over that window
    seed::SeedMode        # t=0 seeding mode; see the constructor's docstring
    exact_outer_bc::Bool   # SAT_out target: true fU (default) vs. Zero; see constructor's docstring
    absorbing_boundary::Bool    # excision surfaces: rotating-impedance absorber vs. transparent exact fU (default)
    absorber_Z::Float64         # impedance of that absorber; 1 is the matched (perfectly absorbing) value
    normalized_level_set::Bool  # store Φ as a signed distance (divide by |∇φ|); see normalized_level_set
    # v2: excise TWO SPHERES, one per charge, instead of the harmonic-mean
    # two-lobe surface. A spherical annulus cannot wrap a lobe -- at
    # R_out/R_orbit = 0.65 they are strongly distorted and nowhere near
    # well-separated -- so this is REQUIRED for the shell configuration and
    # forbidden elsewhere by nothing: the lobes remain the default, and every
    # existing binary result is on them.
    #
    # ⚠ It changes the EXCISED REGION, so a `two_spheres` run is a different
    # problem from a lobe run and their errors are not comparable. The shell's
    # reference must be an exact-interior run with `two_spheres` ALSO set.
    two_spheres::Bool
    shell_interface::Bool   # Cartesian cut surface is the SBP-SAT interface to the shells
    shell_interior::Bool    # excised band filled from the shells' own volume solution
    gl_nodes::SVector{Nq,Float64}    # order-Nq Gauss-Legendre nodes on [-1,1]
    gl_weights::SVector{Nq,Float64}  # matching weights
end
has_reference_solution(::BinaryScalarChargeIC) = true
has_reference_solution(::VacuumWave,ic::BinaryScalarChargeIC,mass) = ic.m == mass
supports_excision_boundary(::BinaryScalarChargeIC) = true
supports_finite_outer_boundary(ic::BinaryScalarChargeIC,mass) = ic.m == mass
supports_excision_boundary(ic::BinaryScalarChargeIC,mass) = ic.m == mass

# For m=0 the tail vanishes identically and the Lienard-Wiechert radiation
# has a regular conformal limit at future null infinity. The massive field
# is deliberately excluded: the stationary layer currently evolves the
# conformally invariant massless equation only.
supports_hyperboloidal_layer(ic::BinaryScalarChargeIC) = iszero(ic.m)
supports_hyperboloidal_reference(ic::BinaryScalarChargeIC) = iszero(ic.m)

function BinaryScalarChargeIC(; q=1.0, R=100/6, ω=0.75/(100/6), φ=0.0, m=default_mass(),
                                 t_lookback=200.0, n_panels=64, quad_order=8, seed=:eternal,
                                 exact_outer_bc=true,
                                 absorbing_boundary=false, absorber_Z=1.0,
                                 normalized_level_set=false,
                                 two_spheres=false, shell_interface=false,
                                 shell_interior=false)
    @smart_assert seed in (:eternal, :uniform, :zero) "seed must be :eternal, :uniform, or :zero (got $seed)"
    seedmode = seed === :eternal ? EternalSeed : seed === :uniform ? UniformSeed : ZeroSeed
    nodes, weights = FastGaussQuadrature.gausslegendre(quad_order)
    gl_nodes   = SVector{quad_order,Float64}(nodes)
    gl_weights = SVector{quad_order,Float64}(weights)
    return BinaryScalarChargeIC{quad_order}(Float64(q), Float64(R), Float64(ω), Float64(φ), Float64(m),
                                             Float64(t_lookback), Int(n_panels), seedmode, Bool(exact_outer_bc),
                                             Bool(absorbing_boundary), Float64(absorber_Z),
                                             Bool(normalized_level_set),
                                             Bool(two_spheres), Bool(shell_interface),
                                             Bool(shell_interior),
                                             gl_nodes, gl_weights)
end

# Validation switch (see the constructor's docstring): the excised interior is
# normally filled from this IC's own exact solution, but can be switched to
# extrapolation so the fill can be measured against an interior that is still
# analytically known.
@inline interior_fill(ic::BinaryScalarChargeIC) =
    ic.shell_interior ? ShellInterior() : ExactInterior()

# The two-lobe level set is a constant-potential surface, not a distance
# function (|∇φ| ≈ 1.5 near the surface), so the excision machinery's
# cells-to-the-surface reading of Φ does not hold for it unnormalized.
# Kept as a switch rather than forced on, so the two can be compared
# directly on the same problem.
@inline normalized_level_set(ic::BinaryScalarChargeIC) = ic.normalized_level_set

# The sharp binary absorber: the two excision surfaces
# corotate with the binary, so the helical generator in the boundary
# condition is the configuration's own K = ∂_t + ω∂_φ. Ω is taken from
# `ic.ω` rather than carried as an independent field precisely so the two
# cannot drift apart -- a surface absorbing in the wrong frame would look
# like a physics result rather than a bookkeeping error.
#
# Only meaningful together with `shell_interior`: an absorbing surface has no
# analytic interior to fall back on, so the fill must come from the shell's own
# solution. `excision_safety_checks` asserts that pairing rather than leaving it
# to the caller.
@inline excision_bc(ic::BinaryScalarChargeIC) =
    ic.shell_interface    ? InterfaceExcisionBC() :
    ic.absorbing_boundary ? AbsorbingExcisionBC(Z=ic.absorber_Z, Ω=ic.ω) :
                            ExactExcisionBC()

# Each shell's INNER surface is the charge's own body, and takes this IC's own
# condition -- never the interface, which belongs to the CUT surface. See
# inner_shell_bc's docstring (src/ic/abstract.jl) for why routing both through
# `excision_bc` hands the absorber a zero donor and fails silently.
@inline inner_shell_bc(ic::BinaryScalarChargeIC) =
    ic.absorbing_boundary ? AbsorbingExcisionBC(Z=ic.absorber_Z, Ω=ic.ω) :
                            ExactExcisionBC()

# The excised geometry, and with it the level set, the shell count and the
# donor-slot layout. `TwoSpheres` only when asked; the harmonic-mean lobes stay
# the default so no existing binary result moves.
@inline excision_geometry(ic::BinaryScalarChargeIC) =
    ic.two_spheres ? TwoSpheres() : HarmonicMeanLobes()

"""
    outer_bc_fU(ic::BinaryScalarChargeIC, xμ)

`SAT_out`'s boundary target: the true retarded-time solution `fU(ic, xμ)`
when `ic.exact_outer_bc` (the default), or `Zero` when it's been switched
off as a cheap stand-in -- see the constructor's `exact_outer_bc` docstring.
"""
@inline outer_bc_fU(ic::BinaryScalarChargeIC, xμ) = ic.exact_outer_bc ? fU(ic, xμ) : Zero

# --- Per-charge kinematics ---------------------------------------------------
# `which` selects the phase offset: 0.0 for charge 1, 1.0 for charge 2 (φ+π).
# Prescribed (kinematic) worldlines, not solved from mutual attraction.

@inline function charge_position(ic::BinaryScalarChargeIC, t, which)
    θ = ic.ω*t + ic.φ + which*π
    return (ic.R*cos(θ), ic.R*sin(θ), zero(θ))
end

@inline function charge_velocity(ic::BinaryScalarChargeIC, t, which)
    θ = ic.ω*t + ic.φ + which*π
    v = ic.R*ic.ω
    return (-v*sin(θ), v*cos(θ), zero(θ))
end

@inline function charge_acceleration(ic::BinaryScalarChargeIC, t, which)
    θ = ic.ω*t + ic.φ + which*π
    return (-ic.R*ic.ω^2*cos(θ), -ic.R*ic.ω^2*sin(θ), zero(θ))
end

# --- Retarded time ------------------------------------------------------------
# t - t_ret = r(t_ret) = |x⃗ - R⃗(t_ret)|, solved via RootSolvers.find_zero with
# BrentsMethod (same bracketed-root-finding pattern used in every
# src/operators/dp*.jl's zero_interpolation). Bracket [t-(ρ+R)(1+ε), t] is
# always valid by the triangle inequality (r(t') ≤ ρ+R for any t', where
# ρ = |x⃗|): f(lo) ≥ 0, f(hi) ≤ 0.

@inline function light_distance(ic::BinaryScalarChargeIC, tp, x, y, z, which)
    Rx, Ry, Rz = charge_position(ic, tp, which)
    return sqrt((x-Rx)^2 + (y-Ry)^2 + (z-Rz)^2)
end

@inline function retarded_time(ic::BinaryScalarChargeIC, t::Float64, x::Float64, y::Float64, z::Float64, which)
    f(tr) = (t - tr) - light_distance(ic, tr, x, y, z, which)
    ρ  = sqrt(x^2 + y^2 + z^2)
    lo = t - (ρ + ic.R)*(1 + 1e-6)
    hi = t
    sol = find_zero(f, BrentsMethod(lo, hi), CompactSolution())
    return sol.root
end

# Dual-valued overload: ForwardDiff can't differentiate through Brent's
# iterative solve on GPU (the extra register pressure pushes the compiled
# kernel's threads-per-block over CUDA's per-kernel limit), so instead we
# solve for t_ret on the plain (non-Dual) values only, then inject the known
# closed-form derivative directly into the Dual's partials via the chain
# rule: ∂t_ret/∂t = 1/κ, ∂t_ret/∂x^i = -n̂^i/κ, with κ=1-n̂·v⃗ evaluated at the
# solved t_ret (the standard Liénard-Wiechert retarded-time derivative).
#
# This recurses correctly through nested Duals (needed by ∂tfU's Hessian
# row): ForwardDiff.value(t) on a nested Dual is itself a Dual, so the
# recursive call dispatches back into this same method, and n̂/v⃗/κ are then
# computed with ordinary Dual arithmetic at that level -- no
# acceleration/jerk terms need to be derived by hand.
@inline function retarded_time(ic::BinaryScalarChargeIC, t::D, x::D, y::D, z::D, which) where D<:ForwardDiff.Dual
    t0 = ForwardDiff.value(t); x0 = ForwardDiff.value(x); y0 = ForwardDiff.value(y); z0 = ForwardDiff.value(z)
    tr0 = retarded_time(ic, t0, x0, y0, z0, which)

    Rx,Ry,Rz = charge_position(ic, tr0, which)
    vx,vy,vz = charge_velocity(ic, tr0, which)
    rx,ry,rz = x0-Rx, y0-Ry, z0-Rz
    r = sqrt(rx^2+ry^2+rz^2)
    nx,ny,nz = rx/r, ry/r, rz/r
    κ = 1 - (nx*vx+ny*vy+nz*vz)

    dtr_dt =  1/κ
    dtr_dx = -nx/κ
    dtr_dy = -ny/κ
    dtr_dz = -nz/κ

    p = dtr_dt*ForwardDiff.partials(t) + dtr_dx*ForwardDiff.partials(x) +
        dtr_dy*ForwardDiff.partials(y) + dtr_dz*ForwardDiff.partials(z)

    return D(tr0, p)
end

# --- Liénard-Wiechert term -----------------------------------------------------
# ψ_LW = q / ((1 - r̂·v⃗) r) |_{t_ret}

@inline function ψ_LW(ic::BinaryScalarChargeIC, t, x, y, z, which)
    tret = retarded_time(ic, t, x, y, z, which)
    Rx, Ry, Rz = charge_position(ic, tret, which)
    vxr, vyr, vzr = charge_velocity(ic, tret, which)
    rx, ry, rz = x - Rx, y - Ry, z - Rz
    r = sqrt(rx^2 + ry^2 + rz^2)
    rdotv = (rx*vxr + ry*vyr + rz*vzr)/r
    return ic.q/((1 - rdotv)*r)
end

# --- Tail term -----------------------------------------------------------------
# ψ_tail = -q m ∫_{t_ret - t_lookback}^{t_ret} J1(m w) / w dt',
#   w = sqrt((t-t')² - r²(t'))
# Rewritten as -q*m² * (J1(z)/z) with z = m*w to avoid the 0/0 at w→0 (which
# occurs exactly at t'=t_ret by construction). J1(z)/z needs a small-z series
# guard (1/2 - z²/16 + z⁴/384) around besselj1(z)/z, since the division --
# not besselj1 itself -- is what's ill-conditioned there. Composite
# Gauss-Legendre over n_panels uniform panels spanning
# [t_ret - t_lookback, t_ret], each using the shared Nq-point (gl_nodes,
# gl_weights) rule.

@inline function besselj1_ratio(z)
    az = abs(z)
    if az < 1e-3
        z2 = z*z
        return 0.5 - z2/16 + z2*z2/384
    else
        return besselj1(z)/z
    end
end

@inline function ψ_tail(ic::BinaryScalarChargeIC, t, x, y, z, which)
    # m=0 collapses the tail term to exactly zero; checked before the
    # retarded-time solve so an m=0 run never pays for either the Brent
    # solve or the quadrature loop below.
    ic.m == 0 && return zero(t)

    tret    = retarded_time(ic, t, x, y, z, which)
    Δ       = ic.t_lookback/ic.n_panels        # panel width
    t_start = tret - ic.t_lookback

    acc = zero(tret)
    for p in 1:ic.n_panels
        panel_mid = t_start + (p - 0.5)*Δ
        for k in 1:length(ic.gl_nodes)
            tp = panel_mid + (Δ/2)*ic.gl_nodes[k]
            Rx, Ry, Rz = charge_position(ic, tp, which)
            r2 = (x-Rx)^2 + (y-Ry)^2 + (z-Rz)^2
            Δt = t - tp
            w2 = max(Δt^2 - r2, zero(Δt))       # guards roundoff just inside the light cone
            w  = sqrt(w2)
            acc += ic.gl_weights[k]*besselj1_ratio(ic.m*w)
        end
    end

    return -ic.q*ic.m^2*(Δ/2)*acc
end

# --- Assembly + AD-derived StateVector fields -----------------------------------
# fU/∂tfU need ψ plus its first partials (t,x,y,z) and, for ∂tfU, the
# t-mixed second partials (∂tt,∂tx,∂ty,∂tz) -- obtained via
# ForwardDiff.gradient/hessian over ψ_total rather than hand-derived
# analytic formulas, since the root solve and quadrature are both plain
# arithmetic and differentiate through with no extra bookkeeping.

@inline function ψ_total(ic::BinaryScalarChargeIC, t, x, y, z)
    ψ_LW(ic,t,x,y,z,0.0) + ψ_tail(ic,t,x,y,z,0.0) +
    ψ_LW(ic,t,x,y,z,1.0) + ψ_tail(ic,t,x,y,z,1.0)
end

# fU is called far more often (initial-condition seeding, every SAT boundary
# evaluation, excise_state_reset!) than ∂tfU (only the excised-interior
# derivative-feeding path needs it), so fU must not pay for second-derivative
# computation it never uses -- it does a plain single-level gradient. ∂tfU
# alone pays for the (t-row-only, not full-Hessian) second derivative.
@inline function fU(ic::BinaryScalarChargeIC, xμ)
    t,x,y,z = xμ[1], xμ[2], xμ[3], xμ[4]
    f(v) = ψ_total(ic, v[1], v[2], v[3], v[4])
    v0 = SVector(t,x,y,z)
    ψ = f(v0)
    g = ForwardDiff.gradient(f, v0)   # (ψt, ψx, ψy, ψz)
    return StateVector(ψ, g[2], g[3], g[4], -g[1])
end

@inline function ∂tfU(ic::BinaryScalarChargeIC, xμ)
    t,x,y,z = xμ[1], xμ[2], xμ[3], xμ[4]
    f(v) = ψ_total(ic, v[1], v[2], v[3], v[4])
    v0 = SVector(t,x,y,z)
    g = ForwardDiff.gradient(f, v0)   # (ψt, ψx, ψy, ψz)

    # Only the t-row of the Hessian (ψtt,ψtx,ψty,ψtz) is needed, not the full
    # symmetric 4x4 -- an asymmetric 1-wide-outer (t only) x 4-wide-inner
    # nested Dual computes exactly these 4 entries via ordinary
    # derivative-of-gradient, cheaper than ForwardDiff.hessian's full 4x4.
    grad_of_t(tt) = ForwardDiff.gradient(f, SVector(tt,x,y,z))
    htrow = ForwardDiff.derivative(grad_of_t, t)    # (ψtt, ψtx, ψty, ψtz)

    ψt = g[1]
    ψtt, ψtx, ψty, ψtz = htrow[1], htrow[2], htrow[3], htrow[4]
    return StateVector(ψt, ψtx, ψty, ψtz, -ψtt)
end

# --- Exact massless solution in the stationary hyperboloidal layer -----------
#
# This is the same physical retarded solution as ψ_LW above, expressed in
# the existing layer coordinates
#
#     X = ρ n,       r = ρ/Ω,       t = τ+r-ρ,       u = ψ/Ω.
#
# No source information enters the layer evolution. These routines are only
# the exact initial state/error reference requested by solve(). For a source
# position z(s), velocity v(s), and the same physical retarded time s, set
#
#     A = X-Ω z,       d = |A|.
#
# Directly subtracting t-r near scri loses all precision. The null-cone
# equation is instead evaluated in the algebraically identical regular form
#
#     τ-ρ-s = (d-ρ)/Ω
#           = (-2 X⋅z + Ω |z|²)/(d+ρ).
#
# The conformal Lienard-Wiechert field is then
#
#     u_q = q/[d-A⋅v].
#
# Both formulas are regular as Ω→0. Nevertheless hyperboloidal_fU uses a
# separate, analytically derived Ω=0 branch below: the exact scri value and
# its compact radial derivative are imposed explicitly, rather than relying
# on floating-point evaluation to discover a limiting cancellation.

"""Cancellation-free residual of the physical null-cone equation."""
Base.@propagate_inbounds @inline function hyperboloidal_retarded_residual(
        ic::BinaryScalarChargeIC,s,τ,X,Y,Z,ωc,which)
    ρ = sqrt(X^2+Y^2+Z^2)
    zx,zy,zz = charge_position(ic,s,which)
    Ax,Ay,Az = X-ωc*zx,Y-ωc*zy,Z-ωc*zz
    d = sqrt(Ax^2+Ay^2+Az^2)
    N = -2*(X*zx+Y*zy+Z*zz)+ωc*(zx^2+zy^2+zz^2)
    return τ-ρ-s-N/(d+ρ)
end

"""
    hyperboloidal_retarded_time(ic, τ, X, Y, Z, Ω, which)

The ordinary physical retarded time, evaluated from its regularized
null-cone equation in the layer. Since `|r-|x-z|| ≤ ic.R`, the root lies
in `[τ-ρ-ic.R,τ-ρ+ic.R]`, independently of compactification.
"""
Base.@propagate_inbounds @inline function hyperboloidal_retarded_time(
        ic::BinaryScalarChargeIC,τ,X,Y,Z,ωc,which)
    ρ = sqrt(X^2+Y^2+Z^2)
    uret = τ-ρ
    pad = ic.R*(1+1e-6)
    f(s) = hyperboloidal_retarded_residual(ic,s,τ,X,Y,Z,ωc,which)
    sol = find_zero(f,BrentsMethod(uret-pad,uret+pad),CompactSolution())
    return sol.root
end

"""Explicit scri limit of the same physical retarded-time equation."""
Base.@propagate_inbounds @inline function scri_retarded_time(
        ic::BinaryScalarChargeIC,τ,X,Y,Z,which)
    ρ = sqrt(X^2+Y^2+Z^2)
    nx,ny,nz = X/ρ,Y/ρ,Z/ρ
    uret = τ-ρ
    pad = ic.R*(1+1e-6)
    f(s) = begin
        zx,zy,zz = charge_position(ic,s,which)
        uret-s+nx*zx+ny*zy+nz*zz
    end
    sol = find_zero(f,BrentsMethod(uret-pad,uret+pad),CompactSolution())
    return sol.root
end

# Return (u,u_τ,u_X|Ω,u_Y|Ω,u_Z|Ω,u_Ω) for one charge at Ω>0. The
# derivatives follow by implicit differentiation of the regular null-cone
# residual; this avoids differentiating through Brent and needs only one root
# solve per charge.
Base.@propagate_inbounds @inline function hyperboloidal_charge_derivatives(
        ic::BinaryScalarChargeIC,τ,X,Y,Z,ωc,which)
    ρ = sqrt(X^2+Y^2+Z^2)
    nx,ny,nz = X/ρ,Y/ρ,Z/ρ
    s = hyperboloidal_retarded_time(ic,τ,X,Y,Z,ωc,which)

    zx,zy,zz = charge_position(ic,s,which)
    vx_,vy_,vz_ = charge_velocity(ic,s,which)
    ax_,ay_,az_ = charge_acceleration(ic,s,which)

    Ax,Ay,Az = X-ωc*zx,Y-ωc*zy,Z-ωc*zz
    d = sqrt(Ax^2+Ay^2+Az^2)
    mx,my,mz = Ax/d,Ay/d,Az/d
    z2 = zx^2+zy^2+zz^2
    Xdotz = X*zx+Y*zy+Z*zz
    mdotz = mx*zx+my*zy+mz*zz
    mdotv = mx*vx_+my*vy_+mz*vz_

    N = -2Xdotz+ωc*z2
    B = d+ρ
    B2 = B^2

    # Partial derivatives of Q=N/B at fixed retarded time s.
    QX = ((-2zx)*B-N*(mx+nx))/B2
    QY = ((-2zy)*B-N*(my+ny))/B2
    QZ = ((-2zz)*B-N*(mz+nz))/B2
    Qω = z2*B-N*(-mdotz)
    Qω /= B2

    # Since Q=(d-rho)/Omega algebraically, Q_s=-m⋅v exactly. Use this
    # simplified identity rather than differentiating N/B and introducing a
    # needless cancellation near scri.
    FT = -one(s)+mdotv

    sτ = -one(s)/FT
    sX = -(-nx-QX)/FT
    sY = -(-ny-QY)/FT
    sZ = -(-nz-QZ)/FT
    sω = -(-Qω)/FT

    # Kbar=d-A⋅v is Ω times the physical Lienard-Wiechert denominator.
    # Its total derivatives include both the implicit retarded-time response
    # and the charge acceleration.
    Adotv = Ax*vx_+Ay*vy_+Az*vz_
    Adota = Ax*ax_+Ay*ay_+Az*az_
    Kbar = d-Adotv

    Aτx,Aτy,Aτz = -ωc*vx_*sτ,-ωc*vy_*sτ,-ωc*vz_*sτ
    AXx,AXy,AXz = one(X)-ωc*vx_*sX,-ωc*vy_*sX,-ωc*vz_*sX
    AYx,AYy,AYz = -ωc*vx_*sY,one(Y)-ωc*vy_*sY,-ωc*vz_*sY
    AZx,AZy,AZz = -ωc*vx_*sZ,-ωc*vy_*sZ,one(Z)-ωc*vz_*sZ
    Aωx,Aωy,Aωz = -zx-ωc*vx_*sω,-zy-ωc*vy_*sω,-zz-ωc*vz_*sω

    Kτ = mx*Aτx+my*Aτy+mz*Aτz -
         (Aτx*vx_+Aτy*vy_+Aτz*vz_) - Adota*sτ
    KX = mx*AXx+my*AXy+mz*AXz -
         (AXx*vx_+AXy*vy_+AXz*vz_) - Adota*sX
    KY = mx*AYx+my*AYy+mz*AYz -
         (AYx*vx_+AYy*vy_+AYz*vz_) - Adota*sY
    KZ = mx*AZx+my*AZy+mz*AZz -
         (AZx*vx_+AZy*vy_+AZz*vz_) - Adota*sZ
    Kω = mx*Aωx+my*Aωy+mz*Aωz -
         (Aωx*vx_+Aωy*vy_+Aωz*vz_) - Adota*sω

    fac = -ic.q/Kbar^2
    return (ic.q/Kbar,fac*Kτ,fac*KX,fac*KY,fac*KZ,fac*Kω)
end

# Explicit Ω=0 values of the same six quantities. In particular u_Ω is
# retained: the physical compact derivative at scri is
# D_i=u_{X_i}|Ω+Ω'(S)n_i*u_Ω, so replacing the field merely by its leading
# radiation value would give the wrong radial derivative.
Base.@propagate_inbounds @inline function scri_charge_derivatives(
        ic::BinaryScalarChargeIC,τ,X,Y,Z,which)
    ρ = sqrt(X^2+Y^2+Z^2)
    nx,ny,nz = X/ρ,Y/ρ,Z/ρ
    s = scri_retarded_time(ic,τ,X,Y,Z,which)

    zx,zy,zz = charge_position(ic,s,which)
    vx_,vy_,vz_ = charge_velocity(ic,s,which)
    ax_,ay_,az_ = charge_acceleration(ic,s,which)
    ndotz = nx*zx+ny*zy+nz*zz
    ndotv = nx*vx_+ny*vy_+nz*vz_
    ndota = nx*ax_+ny*ay_+nz*az_
    zdotv = zx*vx_+zy*vy_+zz*vz_
    zperp2 = zx^2+zy^2+zz^2-ndotz^2
    kappa = one(s)-ndotv

    sτ = one(s)/kappa
    sX = (-nx+(zx-ndotz*nx)/ρ)/kappa
    sY = (-ny+(zy-ndotz*ny)/ρ)/kappa
    sZ = (-nz+(zz-ndotz*nz)/ρ)/kappa
    sω = -zperp2/(2ρ*kappa)

    Kbar = ρ*kappa
    Kτ = -ρ*ndota*sτ
    KX = nx-vx_-ρ*ndota*sX
    KY = ny-vy_-ρ*ndota*sY
    KZ = nz-vz_-ρ*ndota*sZ
    Kω = -ndotz+zdotv-ρ*ndota*sω

    fac = -ic.q/Kbar^2
    return (ic.q/Kbar,fac*Kτ,fac*KX,fac*KY,fac*KZ,fac*Kω)
end

"""
    hyperboloidal_fU(ic::BinaryScalarChargeIC, x_tau, coeff)

Exact regular state `(u,D_X,D_Y,D_Z,P)` of the massless two-charge solution
in the existing stationary layer. At `coeff.omega == 0` the analytically
calculated scri limit is selected explicitly.
"""
Base.@propagate_inbounds @inline function hyperboloidal_fU(
        ic::BinaryScalarChargeIC,x_tau,coeff::HyperboloidalCoefficients)
    τ,X,Y,Z = x_tau[1],x_tau[2],x_tau[3],x_tau[4]
    ρ = sqrt(X^2+Y^2+Z^2)
    nx,ny,nz = X/ρ,Y/ρ,Z/ρ

    # Single assignment, and the six sums written out rather than gathered with
    # `ntuple(i->U1[i]+U2[i],6)`. That closure captured U1/U2, which were
    # assigned in BOTH branches of an if/else -- Julia boxes a captured variable
    # assigned in more than one place, the box heap-allocates, and on GPU the
    # allocation lowers to `gpu_gc_pool_alloc`, which has no device
    # implementation. The kernel then fails to compile with InvalidIRError
    # ("unsupported call to an unknown function", stacktrace frame [1] `Box`,
    # ./boot.jl), which made calculate_hyperboloidal_error! -- and with it the
    # whole aligned-layer path -- unrunnable on GPU. The CPU-pinned test suite
    # (test/LocalPreferences.toml) cannot see this. Arithmetic is unchanged.
    U1, U2 = iszero(coeff.omega) ?
        (scri_charge_derivatives(ic,τ,X,Y,Z,0.0),
         scri_charge_derivatives(ic,τ,X,Y,Z,1.0)) :
        (hyperboloidal_charge_derivatives(ic,τ,X,Y,Z,coeff.omega,0.0),
         hyperboloidal_charge_derivatives(ic,τ,X,Y,Z,coeff.omega,1.0))

    u  = U1[1]+U2[1]
    uτ = U1[2]+U2[2]
    uX = U1[3]+U2[3]
    uY = U1[4]+U2[4]
    uZ = U1[5]+U2[5]
    uω = U1[6]+U2[6]
    Dx = uX+coeff.omega_prime*nx*uω
    Dy = uY+coeff.omega_prime*ny*uω
    Dz = uZ+coeff.omega_prime*nz*uω
    Dn = nx*Dx+ny*Dy+nz*Dz
    P = -(uτ+coeff.b*Dn)/coeff.a
    return StateVector(u,Dx,Dy,Dz,P)
end

# Preserve BinaryScalarChargeIC's cold-start semantics in the compact layer.
# The exact diagnostic remains hyperboloidal_fU regardless of this choice.
Base.@propagate_inbounds @inline function hyperboloidal_seed_fU(
        ic::BinaryScalarChargeIC,x_tau,coeff::HyperboloidalCoefficients)
    ic.seed === ZeroSeed && return Zero
    return hyperboloidal_fU(ic,x_tau,coeff)
end

function hyperboloidal_seed_safety_checks(ic::BinaryScalarChargeIC)
    @smart_assert ic.seed !== UniformSeed "BinaryScalarChargeIC(seed=:uniform) has no compact hyperboloidal seed implementation; use seed=:eternal or seed=:zero"
    return nothing
end

# --- Non-eternal seed field (ic.seed != EternalSeed): uniform-motion stand-in --
# Diagnostic tool, not a physical alternative: when seed=:uniform, solve()'s
# t=0 seeding (only) calls seed_fU instead of fU, starting active grid points
# from the field of two charges that have always moved in a straight line at
# the true orbit's t=0 position/velocity -- deliberately not a solution of
# anything except momentarily at t=0. The excision boundaries keep injecting
# the true orbiting solution regardless, so a genuine causal correction front
# should propagate outward from each excision surface as the true solution
# washes into the (initially wrong) far field -- this lets a real
# moving-boundary/SAT error be distinguished from ordinary background
# dispersion error, which the eternal-orbit IC (exact everywhere from t=0)
# can't isolate.
#
# Retarded time has a closed form for uniform motion, unlike the true
# circular orbit. With R(t')=R0+v*t' extrapolated for all t', solving
# t-t'=|x-R(t')| for τ=t-t' reduces to the quadratic
# (1-v²)τ² - 2(d·v)τ - d² = 0, where d = x-R0-v*t is the field point's offset
# from where the charge would be (under linear extrapolation) at time t. The
# causal (τ≥0) root is the "+" branch.
@inline function retarded_time_seed(ic::BinaryScalarChargeIC, t, x, y, z, which)
    R0x, R0y, R0z = charge_position(ic, 0.0, which)
    vx, vy, vz = charge_velocity(ic, 0.0, which)
    dx, dy, dz = x - R0x - vx*t, y - R0y - vy*t, z - R0z - vz*t
    d2 = dx^2 + dy^2 + dz^2
    dv = dx*vx + dy*vy + dz*vz
    v2 = vx^2 + vy^2 + vz^2
    τ = (dv + sqrt(dv^2 + (1-v2)*d2)) / (1-v2)
    return t - τ
end

@inline function ψ_LW_seed(ic::BinaryScalarChargeIC, t, x, y, z, which)
    tret = retarded_time_seed(ic, t, x, y, z, which)
    R0x, R0y, R0z = charge_position(ic, 0.0, which)
    vx, vy, vz = charge_velocity(ic, 0.0, which)   # constant under linear motion
    Rx, Ry, Rz = R0x + vx*tret, R0y + vy*tret, R0z + vz*tret
    rx, ry, rz = x - Rx, y - Ry, z - Rz
    r = sqrt(rx^2 + ry^2 + rz^2)
    rdotv = (rx*vx + ry*vy + rz*vz)/r
    return ic.q/((1 - rdotv)*r)
end

# Same structure as ψ_tail, over the linear (not circular) past trajectory.
@inline function ψ_tail_seed(ic::BinaryScalarChargeIC, t, x, y, z, which)
    ic.m == 0 && return zero(t)

    tret    = retarded_time_seed(ic, t, x, y, z, which)
    R0x, R0y, R0z = charge_position(ic, 0.0, which)
    vx, vy, vz = charge_velocity(ic, 0.0, which)
    Δ       = ic.t_lookback/ic.n_panels
    t_start = tret - ic.t_lookback

    acc = zero(tret)
    for p in 1:ic.n_panels
        panel_mid = t_start + (p - 0.5)*Δ
        for k in 1:length(ic.gl_nodes)
            tp = panel_mid + (Δ/2)*ic.gl_nodes[k]
            Rx, Ry, Rz = R0x + vx*tp, R0y + vy*tp, R0z + vz*tp
            r2 = (x-Rx)^2 + (y-Ry)^2 + (z-Rz)^2
            Δt = t - tp
            w2 = max(Δt^2 - r2, zero(Δt))
            w  = sqrt(w2)
            acc += ic.gl_weights[k]*besselj1_ratio(ic.m*w)
        end
    end

    return -ic.q*ic.m^2*(Δ/2)*acc
end

@inline function ψ_total_seed(ic::BinaryScalarChargeIC, t, x, y, z)
    ψ_LW_seed(ic,t,x,y,z,0.0) + ψ_tail_seed(ic,t,x,y,z,0.0) +
    ψ_LW_seed(ic,t,x,y,z,1.0) + ψ_tail_seed(ic,t,x,y,z,1.0)
end

@inline function fU_seed(ic::BinaryScalarChargeIC, xμ)
    t,x,y,z = xμ[1], xμ[2], xμ[3], xμ[4]
    f(v) = ψ_total_seed(ic, v[1], v[2], v[3], v[4])
    v0 = SVector(t,x,y,z)
    ψ = f(v0)
    g = ForwardDiff.gradient(f, v0)   # (ψt, ψx, ψy, ψz)
    return StateVector(ψ, g[2], g[3], g[4], -g[1])
end

# The generic seed_fU(ic,xμ)=fU(ic,xμ) default (solve.jl) covers every other
# IC; this override is what makes ic.seed actually take effect for
# BinaryScalarChargeIC's own t=0 seeding. Only ever called from solve()'s
# host-side seeding loop (never inside a @parallel_indices kernel), so a
# plain enum branch costs nothing to worry about on GPU.
@inline function seed_fU(ic::BinaryScalarChargeIC, xμ)
    ic.seed === EternalSeed && return fU(ic, xμ)
    ic.seed === UniformSeed && return fU_seed(ic, xμ)
    return Zero
end

# --- Excision-boundary level set: a two-source constant-potential surface ----
# Not a union of two coordinate spheres -- a genuine constant-value surface
# of the combined potential Φpot = 2/(1/r1+1/r2) = 2 r1 r2/(r1+r2), smooth
# everywhere except exactly at the two point sources. φ_of/crossing_velocity
# dispatch on ic (src/domain/cubed_sphere.jl defines the generic
# single-sphere fallback every other IC uses).

"""
    φ_of(ic::BinaryScalarChargeIC, xs, t, params)

Level-set function for the two-source excision boundary: the constant-value
surface of the combined potential `Φpot = 2 r1 r2/(r1+r2)` (r1, r2 the
distances to each orbiting charge), offset by `params.r_exc`. Zero on the
excision surface, positive outside it -- matches the calling convention of
the generic single-sphere `φ_of` in `src/domain/cubed_sphere.jl`.
"""
# The two-lobe surface as a literal scalar function, generic in the element
# type so ∇φ_of can differentiate this exact definition (see `level_set`,
# src/domain/cubed_sphere.jl). The harmonic mean of the two source distances
# is what gives a single connected surface once the lobes overlap, which is
# the property a merger needs and which two explicit spheres cannot provide.
Base.@propagate_inbounds @inline function level_set(ic::BinaryScalarChargeIC,x,y,z,t,params)
    @unpack r_exc = params
    # Two spheres when the shell configuration asks for it: a spherical annulus
    # cannot wrap a harmonic-mean lobe. `two_sphere_level_set` reads the bodies
    # from `excision_center`, which `orbit_params` has already matched to
    # `charge_position` phase and all -- so the two forms excise around the
    # same charges, just with different surfaces.
    ic.two_spheres && return two_sphere_level_set(x,y,z,t,params)
    c1 = charge_position(ic,t,0.0)
    c2 = charge_position(ic,t,1.0)
    r1 = sqrt((x-c1[1])^2 + (y-c1[2])^2 + (z-c1[3])^2)
    r2 = sqrt((x-c2[1])^2 + (y-c2[2])^2 + (z-c2[3])^2)
    return 2*r1*r2/(r1+r2) - r_exc
end

Base.@propagate_inbounds @inline function φ_of(ic::BinaryScalarChargeIC, xs, t, params)
    @unpack excise = params
    !excise && return Data.Number(100.)
    return level_set(ic,xs[1],xs[2],xs[3],t,params)
end

"""
    crossing_velocity(ic::BinaryScalarChargeIC, xcross, t, params, cart)

Normal speed of the two-source excision boundary at a level-set crossing
point. Which source a crossing belongs to is resolved by nearest distance
(`r1<=r2 ? source 1 : source 2`) -- ordinary per-thread scalar branching on
data, not a type/generated-code choice, so it carries no GPU-codegen risk.
"""
Base.@propagate_inbounds @inline function crossing_velocity(ic::BinaryScalarChargeIC, xcross, t, params, cart)
    c1 = ThreeVector(charge_position(ic,t,0.0)); v1 = ThreeVector(charge_velocity(ic,t,0.0))
    c2 = ThreeVector(charge_position(ic,t,1.0)); v2 = ThreeVector(charge_velocity(ic,t,1.0))
    xr1, xr2 = xcross-c1, xcross-c2
    r1 = sqrt(@einsum xr1[i]*xr1[i])
    r2 = sqrt(@einsum xr2[i]*xr2[i])
    xrel, vcenter = r1 <= r2 ? (xr1,v1) : (xr2,v2)
    num = xrel[1]*vcenter[1] + xrel[2]*vcenter[2] + xrel[3]*vcenter[3]
    den = xrel[1]*cart[1]     + xrel[2]*cart[2]     + xrel[3]*cart[3]
    return num/den
end

# --- Excision-geometry safety checks -----------------------------------------
# Both charges sit on a common orbital circle of radius R about the origin,
# diametrically opposite, so at any instant the two sources and the origin
# are exactly colinear, separation d=2R, constant in time -- a one-time
# static check, same style as the single-sphere check in src/solve.jl, not a
# sweep over the orbit.

"""
    excision_safety_checks(ic::BinaryScalarChargeIC, params, op)

Geometry safety checks for the two-source excision boundary: asserts the
two lobes stay topologically disjoint (`r_exc < R`), maintain enough
clearance from each other and from the domain's cube edge for the
operator's boundary stencil width, and that the boundary's motion satisfies
the moving-boundary CFL bound. Called once at the top of `solve()`, ahead
of the main timestepping loop, via dispatch on `ic` (overrides the generic
single-sphere check in `src/solve.jl`).
"""
function excision_safety_checks(ic::BinaryScalarChargeIC, params, op)
    @unpack excise, l, h, ht, r_exc = params
    excise || return nothing
    R = ic.R
    d = 2*R
    margin = (2*max_boundary_width(op)+3)*h   # same margin style as the single-sphere check

    # The retarded null-cone equation is single-valued only for a timelike
    # prescribed worldline; this also keeps kappa=1-n⋅v strictly positive
    # in both the physical and scri exact evaluators.
    @smart_assert abs(R*ic.ω) < 1

    # Exact topological disjointness: the two lobes' saddle point (the
    # potential's "L1 point") sits exactly on the line through both sources
    # at Φpot=R -- below r_exc=R, "two excision regions" doesn't
    # topologically exist at all.
    @smart_assert r_exc < R

    # Mutual (inner) clearance and the on-axis outward extent of one region,
    # for the geometry actually excised. Two spheres of radius r_exc leave
    # the gap 2(R - r_exc) and reach r_exc outward. The harmonic-mean lobes'
    # formulas are looser than that (2√(R(R-r_exc)) ≥ 2(R-r_exc)), so
    # applying them to spheres passed configurations with too little room.
    if excision_geometry(ic) isa TwoSpheres
        gap_inner = 2*(R - r_exc)
        x_out = r_exc
    else
        # Lobes: near the saddle, Φpot(d/2+ε)=R-2ε²/d (quadratic in the
        # offset), giving the on-axis gap; the outward extent solves Φpot=r_exc
        # for x in r1=x,r2=d+x -- not well approximated by the near-field
        # r_exc/2 estimate except in the well-separated limit.
        gap_inner = 2*sqrt(R*(R - r_exc))
        x_out = (-(d-r_exc) + sqrt((d-r_exc)^2 + 2*r_exc*d)) / 2
    end
    @smart_assert gap_inner >= margin "the two excised regions leave a gap of $(gap_inner) between them, below the stencil margin $(margin)"
    @smart_assert l/2 - (R + x_out) >= margin "an excised region reaches within $(l/2 - (R + x_out)) of the cube edge, below the stencil margin $(margin)"

    # Boundary-motion CFL, same form as the single-sphere check.
    @smart_assert R*ic.ω*ht/h <= 1


    if ic.absorbing_boundary
        # An absorbing surface has no analytic interior behind it, so the
        # exact fill has nothing to evaluate. Refuse that combination rather
        # than silently continuing an `fU` that is no longer a solution.
        #
        # ⚠ This used to demand `ExtrapolatedInterior` by name, which forbade
        # the one fill that actually belongs behind an absorber: the
        # body-fitted shell carries its OWN solution there. The condition was
        # never about extrapolation -- it is that the fill must not consult
        # `fU`. Stated that way now, which is also why it survives the
        # retirement of the extrapolated fill.
        @smart_assert !(interior_fill(ic) isa ExactInterior) "an absorbing excision surface has no analytic interior behind it, so the exact fill has nothing to evaluate: pass shell_interior=true"

        # Light cylinder. The rotating impedance condition is maximally
        # dissipative in the helical norm only while K = ∂_t + Ω∂_φ is
        # timelike, i.e. inside |Ω|ρ < 1, and the farthest point of either
        # excision lobe from the rotation axis is R + x_out. Outside that the
        # boundary condition stops being dissipative and the run is not
        # merely inaccurate, it is unstable -- the same constraint the volume
        # absorber already carries.
        @smart_assert abs(ic.ω)*(R + x_out) < 1

        # Z = 0 is admitted deliberately: it sends `Um -> Up`, hence
        # `s·∇ψ = (Um-Up)/√2 = 0` -- a perfectly REFLECTING surface that
        # transfers no energy at all. That is the matched control for a
        # superradiance measurement, and it is the sharp-surface analogue of
        # the volume model's `α₀ = 0`: same geometry, same cut cells, same
        # mortar, one boundary coefficient changed and the bulk equation
        # untouched. Negative Z would be a source rather than a sink.
        @smart_assert ic.absorber_Z >= 0 "absorber_Z must be non-negative (0 is the reflecting control, 1 the matched absorber)"
    end

    return nothing
end

"""
    orbit_params(ic::BinaryScalarChargeIC, R_orbit)

Excision-boundary orbit parameters for `Params`, overriding the generic
single-sphere default in `src/solve.jl`. The excision surfaces orbit at
`ic.R`/`ic.ω` (the same values `φ_of`/`crossing_velocity` read directly), so
`R_orbit` is not a separate, independently-settable `solve()` parameter for
this IC -- pass it at its `0.0` default (or omit it).
"""
function orbit_params(ic::BinaryScalarChargeIC, R_orbit)
    @smart_assert R_orbit == 0.0 "R_orbit is not a separate solve() parameter for BinaryScalarChargeIC -- its excision surfaces orbit at ic.R/ic.ω directly; omit R_orbit (or leave it at its 0.0 default) instead of passing it explicitly"
    # `φ_orbit` too: `excision_center` must reproduce `charge_position` exactly,
    # or the shells are built at one angle and the level set cut at another.
    return (R_orbit=ic.R, ω=ic.ω, φ_orbit=ic.φ)
end
