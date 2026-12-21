# Exact retarded 4-potential of two equal point charges, each carrying a
# magnetic dipole along the orbital axis, on a common circular orbit -- the
# electromagnetic analogue of an equal-mass, aligned-spin binary (charge for
# mass, magnetic dipole for spin; Kerr-Newman has μ = q a). The orbit, the
# retarded-time solve, the level set and every excision trait are a massless
# `BinaryScalarChargeIC`'s, held in `orbit`.

"""
    BinaryChargeDipoleIC(; q=1, μ=0, R=100/6, ω=0.75/(100/6), φ=0,
                           two_spheres=false, shell_interface=false, shell_interior=false,
                           γ0=DEFAULT_GAUGE_DAMPING, inner_bc=ExactExcisionBC(),
                           layer=InertialPotential())

Exact Lorenz-gauge 4-potential of two equal charges `q` at phases `ω t + φ` and
`ω t + φ + π` on a circle of radius `R`, each with magnetic moment `μ ẑ` in its
own rest frame (aligned spins).

Each body contributes the retarded potential of a point source with charge and
dipole moment tensor (Heaviside-Lorentz units, `η = diag(-1,1,1,1)`):

    A^μ = q u^μ/(4πρ) + ∂_ν F^{μν},    F^{μν} = M^{μν}/(4πρ),

`ρ = γ r (1 - n·v)` the retarded distance, everything at the retarded time.
`M^{μν} = -ε^{μνρσ} u_ρ m_σ` (`ε^{0123} = 1`) is the rest-frame magnetic moment
`M^{ij} = ε_{ijk} m_k` carried along the worldline. With `m = μ ẑ` and the
motion in the orbital plane, Fermi-Walker transport keeps `m` constant (Thomas
precession only turns in-plane components), and the only nonzero entries are

    M^{12} = γμ,    M^{0i} = -γ (v × m)_i,

i.e. the moving dipole carries the electric dipole `p = γ v × m`. The `γ`s
cancel against `ρ`, so with `s = 1/(4π r (1 - n·v))`

    A^0 = q s + μ [∂_y(v_x s) - ∂_x(v_y s)],
    A^1 = q v_x s + μ [∂_t(v_y s) + ∂_y s],
    A^2 = q v_y s - μ [∂_t(v_x s) + ∂_x s],    A^3 = 0.

At rest this is `A = μ ẑ × r/(4π r³)`. `∂_μ A^μ = 0` exactly (the charge term
by current conservation, the dipole term because `F` is antisymmetric), so the
gauge constraint vanishes and the damping `γ0` leaves the solution exact.

Like charges with aligned dipoles have no electric dipole moment overall, so
the leading radiation is quadrupolar at `2ω`, as for an equal-mass binary's
gravitational waves.

The worldlines are prescribed, not dynamical; `two_spheres`,
`shell_interface` and `shell_interior` select the excised geometry and its
coupling exactly as for [`BinaryScalarChargeIC`](@ref).

Exact layer data exist for the [`InertialPotential`](@ref) layer (the
default `layer`), scri included; see `hyperboloidal_fU`. The
[`CovectorPotential`](@ref) layer is in conformal Lorenz gauge, which this
physical-Lorenz field violates wherever it has a radial or time component
(the charges' Coulomb fields), so no exact state is offered there.
"""
struct BinaryChargeDipoleIC{O<:BinaryScalarChargeIC,G<:AbstractGaugeSource,B<:AbstractExcisionBC,
                            F<:AbstractPotentialLayerForm} <: AbstractInitialCondition
    orbit::O
    q::Data.Number
    μ::Data.Number
    gauge::G
    inner_bc::B     # shell 3's inner surface; ExactExcisionBC unless a test asks otherwise
    layer::F
end

function BinaryChargeDipoleIC(; q=1.0, μ=0.0, R=100/6, ω=0.75/(100/6), φ=0.0,
                              two_spheres=false, shell_interface=false, shell_interior=false,
                              γ0=DEFAULT_GAUGE_DAMPING, inner_bc::AbstractExcisionBC=ExactExcisionBC(),
                              layer::AbstractPotentialLayerForm=InertialPotential())
    orbit = BinaryScalarChargeIC(; q=1.0, R=R, ω=ω, φ=φ, m=0.0,
                                 two_spheres=two_spheres, shell_interface=shell_interface,
                                 shell_interior=shell_interior)
    return BinaryChargeDipoleIC(orbit, Data.Number(q), Data.Number(μ), with_damping(LorenzGauge(), γ0), inner_bc, layer)
end

state_type(::BinaryChargeDipoleIC) = PotentialState
gauge_source(ic::BinaryChargeDipoleIC) = ic.gauge
potential_layer_form(ic::BinaryChargeDipoleIC) = ic.layer
supports_hyperboloidal_layer(ic::BinaryChargeDipoleIC) = ic.layer isa InertialPotential
supports_hyperboloidal_reference(ic::BinaryChargeDipoleIC) = ic.layer isa InertialPotential
has_reference_solution(::BinaryChargeDipoleIC) = true
has_reference_solution(::VacuumWave,::BinaryChargeDipoleIC,mass) = iszero(mass)
supports_finite_outer_boundary(::BinaryChargeDipoleIC,mass) = iszero(mass)
supports_excision_boundary(::BinaryChargeDipoleIC) = true
supports_excision_boundary(::BinaryChargeDipoleIC,mass) = iszero(mass)

# Geometry and excision traits: the orbit's. The absorbing surface is the
# scalar's impedance condition and is not offered here.
@inline φ_of(ic::BinaryChargeDipoleIC,xs,t,params) = φ_of(ic.orbit,xs,t,params)
@inline level_set(ic::BinaryChargeDipoleIC,x,y,z,t,params) = level_set(ic.orbit,x,y,z,t,params)
@inline crossing_velocity(ic::BinaryChargeDipoleIC,xcross,t,params,cart) =
    crossing_velocity(ic.orbit,xcross,t,params,cart)
@inline excision_geometry(ic::BinaryChargeDipoleIC) = excision_geometry(ic.orbit)
@inline normalized_level_set(ic::BinaryChargeDipoleIC) = normalized_level_set(ic.orbit)
@inline interior_fill(ic::BinaryChargeDipoleIC) = interior_fill(ic.orbit)
@inline excision_bc(ic::BinaryChargeDipoleIC) = excision_bc(ic.orbit)
@inline inner_shell_bc(ic::BinaryChargeDipoleIC) = ic.inner_bc
orbit_params(ic::BinaryChargeDipoleIC,R_orbit) = orbit_params(ic.orbit,R_orbit)
excision_safety_checks(ic::BinaryChargeDipoleIC,params,op) = excision_safety_checks(ic.orbit,params,op)

function initial_data_safety_checks(ic::BinaryChargeDipoleIC,params,op)
    @smart_assert params.excise "BinaryChargeDipoleIC is singular at its charges; run it with excise=true"
    return nothing
end

# s = 1/(4π r (1 - n·v)) and the velocity, at body `which`'s retarded time.
# Generic in the number type: `retarded_time` injects the retarded-time
# derivatives into Duals, nested or not.
@inline function _retarded_kernel(o::BinaryScalarChargeIC,t,x,y,z,which)
    tr = retarded_time(o,t,x,y,z,which)
    Rx,Ry,Rz = charge_position(o,tr,which)
    vx,vy,_ = charge_velocity(o,tr,which)
    rx,ry,rz = x-Rx,y-Ry,z-Rz
    r = sqrt(rx^2+ry^2+rz^2)
    κ = 1 - (rx*vx+ry*vy)/r
    s = 1/(4*Data.Number(π)*r*κ)
    return s,vx,vy
end

@inline function _retarded_moments(o::BinaryScalarChargeIC,Y,which)
    s,vx,vy = _retarded_kernel(o,Y[1],Y[2],Y[3],Y[4],which)
    return SVector(s,vx*s,vy*s)
end

# Covector A_μ of one body at X = (t,x,y,z). The differentiated function is
# kept free of assignments to this scope's locals: a closure that assigns a
# captured name boxes it (fatal on the GPU, and here it would also overwrite
# the outer value with the Jacobian's Duals).
@inline function _body_potential(ic::BinaryChargeDipoleIC,X,which)
    o = ic.orbit
    s,vxs,vys = _retarded_moments(o,X,which)
    J = ForwardDiff.jacobian(Y -> _retarded_moments(o,Y,which),X)   # rows (s, v_x s, v_y s); columns (t,x,y,z)
    q,μ = ic.q,ic.μ
    A0 = q*s   + μ*(J[2,3] - J[3,2])
    A1 = q*vxs + μ*(J[3,1] + J[1,3])
    A2 = q*vys - μ*(J[2,1] + J[1,2])
    return SVector(-A0,A1,A2,zero(A0))
end

@inline binary_charge_dipole_potential(ic::BinaryChargeDipoleIC,X) =
    _body_potential(ic,X,0.0) + _body_potential(ic,X,1.0)

@inline _fourvec(v) = FourVector(v[1],v[2],v[3],v[4])

@inline function fU(ic::BinaryChargeDipoleIC,xμ)
    X = SVector(xμ[1],xμ[2],xμ[3],xμ[4])
    f(Y) = binary_charge_dipole_potential(ic,Y)
    A = f(X)
    J = ForwardDiff.jacobian(f,X)       # J[μ,ν] = ∂_ν A_μ
    return StateVector(_fourvec(A),_fourvec(J[:,2]),_fourvec(J[:,3]),_fourvec(J[:,4]),
                       _fourvec(-J[:,1]))
end

@inline function ∂tfU(ic::BinaryChargeDipoleIC,xμ)
    t,x,y,z = xμ[1],xμ[2],xμ[3],xμ[4]
    f(Y) = binary_charge_dipole_potential(ic,Y)
    Jt(tt) = ForwardDiff.jacobian(f,SVector(tt,x,y,z))
    J = Jt(t)
    D = ForwardDiff.derivative(Jt,t)    # D[μ,ν] = ∂_t ∂_ν A_μ
    return StateVector(_fourvec(J[:,1]),_fourvec(D[:,2]),_fourvec(D[:,3]),_fourvec(D[:,4]),
                       _fourvec(-D[:,1]))
end

# --- Exact state in the InertialPotential layer -------------------------------
#
# The layer coordinates are those of the scalar binary's layer solution
# (`hyperboloidal_charge_derivatives`): X = ρ n, r = ρ/Ω, t = τ + r - ρ, and
# each inertial component is rescaled like the scalar, u_μ = A_μ/Ω. With
# A_c = X - Ω z(s), d = |A_c|, the physical separation is x - z = A_c/Ω, so
#
#     s/Ω = 1/(4π D̃),     D̃ = d - A_c·v = d κ,     κ = 1 - n̂·v,  n̂ = A_c/d.
#
# The dipole needs physical first derivatives of (s, v_x s, v_y s). With
# D = r κ = D̃/Ω the retarded distance, the closed forms
#
#     ∂_t t_ret = 1/κ,   ∂_i t_ret = -n̂_i/κ,
#     Ω ∂_t D = [Ω(v² - n̂·v) - A_c·a]/κ,
#     Ω ∂_i D = [Ω(n̂_i - κ v_i - v² n̂_i) + (A_c·a) n̂_i]/κ,
#
# give ∂_μ s/Ω = -(Ω∂_μ D)/(4π D̃²) and ∂_μ(v_k s)/Ω = v_k ∂_μ s/Ω + a_k (s/Ω) ∂_μ t_ret.
# Every quantity is a polynomial in Ω over D̃ and κ, so u_μ is regular, and
# evaluated as is, at Ω = 0: the 1/Ω of the acceleration term in ∂D is what
# makes the dipole radiate, and it cancels against one power of Ω in ∂s.
# The retarded time solves the scalar binary's cancellation-free null-cone
# residual, which is itself exact at Ω = 0.

# Retarded time as a function of (τ,X,Y,Z,Ω), differentiable: the root is
# found on values, and Duals receive the implicit-function derivative
# -r_p/r_s of the null-cone residual r(s; τ,X,Y,Z,Ω).
@inline _layer_retarded_time(o::BinaryScalarChargeIC,τ::Float64,X::Float64,Y::Float64,Z::Float64,ω::Float64,which) =
    hyperboloidal_retarded_time(o,τ,X,Y,Z,ω,which)

@inline function _layer_retarded_time(o::BinaryScalarChargeIC,τ::D,X::D,Y::D,Z::D,ω::D,which) where D<:ForwardDiff.Dual
    v = SVector(ForwardDiff.value(τ),ForwardDiff.value(X),ForwardDiff.value(Y),
                ForwardDiff.value(Z),ForwardDiff.value(ω))
    s0 = _layer_retarded_time(o,v[1],v[2],v[3],v[4],v[5],which)
    g = ForwardDiff.gradient(w -> hyperboloidal_retarded_residual(o,w[1],w[2],w[3],w[4],w[5],w[6],which),
                             SVector(s0,v[1],v[2],v[3],v[4],v[5]))
    p = -(g[2]*ForwardDiff.partials(τ) + g[3]*ForwardDiff.partials(X) + g[4]*ForwardDiff.partials(Y) +
          g[5]*ForwardDiff.partials(Z) + g[6]*ForwardDiff.partials(ω))/g[1]
    return D(s0,p)
end

# u_μ of one body, as an SVector (t,x,y,z), at w = (τ,X,Y,Z,Ω).
@inline function _layer_body_potential(ic::BinaryChargeDipoleIC,w,which)
    o = ic.orbit
    τ,X,Y,Z,ω = w[1],w[2],w[3],w[4],w[5]
    s = _layer_retarded_time(o,τ,X,Y,Z,ω,which)
    zx,zy,zz = charge_position(o,s,which)
    vx,vy,_ = charge_velocity(o,s,which)
    ax,ay,_ = charge_acceleration(o,s,which)
    Ax,Ay,Az = X-ω*zx,Y-ω*zy,Z-ω*zz
    d = sqrt(Ax^2+Ay^2+Az^2)
    nx,ny,nz = Ax/d,Ay/d,Az/d
    κ = 1 - (nx*vx+ny*vy)
    Dt = d*κ
    v2 = vx^2+vy^2
    Aa = Ax*ax+Ay*ay
    fourπ = 4*Data.Number(π)
    ŝ = 1/(fourπ*Dt)                                    # s/Ω
    # Ω ∂_μ D, μ = t,x,y
    Et = (ω*(v2 - (nx*vx+ny*vy)) - Aa)/κ
    Ex = (ω*(nx - κ*vx - v2*nx) + Aa*nx)/κ
    Ey = (ω*(ny - κ*vy - v2*ny) + Aa*ny)/κ
    # ∂_μ s/Ω and ∂_μ t_ret
    c = -1/(fourπ*Dt^2)
    Gt,Gx,Gy = c*Et,c*Ex,c*Ey
    Tt,Tx,Ty = 1/κ,-nx/κ,-ny/κ
    # ∂_μ (v_k s)/Ω for the entries the dipole uses
    VXt = vx*Gt + ax*ŝ*Tt;  VXy = vx*Gy + ax*ŝ*Ty
    VYt = vy*Gt + ay*ŝ*Tt;  VYx = vy*Gx + ay*ŝ*Tx
    q,μ = ic.q,ic.μ
    U0 = q*ŝ    + μ*(VXy - VYx)
    U1 = q*vx*ŝ + μ*(VYt + Gy)
    U2 = q*vy*ŝ - μ*(VXt + Gx)
    return SVector(-U0,U1,U2,zero(U0))
end

@inline _layer_charge_dipole_potential(ic::BinaryChargeDipoleIC,w) =
    _layer_body_potential(ic,w,0.0) + _layer_body_potential(ic,w,1.0)

"""
    hyperboloidal_fU(ic::BinaryChargeDipoleIC, x_tau, coeff)

Exact layer state of the charge-plus-dipole binary in the
[`InertialPotential`](@ref) layer: per component the scalar layer state
`(u, D_i, P)` of `u_μ = A_μ/Ω`, with `D_i = ∂_{X_i}u|_Ω + Ω'(ρ) n_i ∂_Ω u`
and `P = -(∂_τ u + b D_n)/a`. One formula holds on the whole layer, scri
(`Ω = 0`) included; see the comment above `_layer_retarded_time`.
"""
@inline function hyperboloidal_fU(ic::BinaryChargeDipoleIC,x_tau,coeff::HyperboloidalCoefficients)
    τ,X,Y,Z = x_tau[1],x_tau[2],x_tau[3],x_tau[4]
    w = SVector(τ,X,Y,Z,coeff.omega)
    u = _layer_charge_dipole_potential(ic,w)
    J = ForwardDiff.jacobian(v -> _layer_charge_dipole_potential(ic,v),w)   # J[μ,k], k = (τ,X,Y,Z,Ω)
    ρ = sqrt(X^2+Y^2+Z^2)
    nx,ny,nz = X/ρ,Y/ρ,Z/ρ
    Ωp = coeff.omega_prime
    Dx = J[:,2] + (Ωp*nx)*J[:,5]
    Dy = J[:,3] + (Ωp*ny)*J[:,5]
    Dz = J[:,4] + (Ωp*nz)*J[:,5]
    P = -(J[:,1] + coeff.b*(nx*Dx + ny*Dy + nz*Dz))/coeff.a
    return StateVector(_fourvec(u),_fourvec(Dx),_fourvec(Dy),_fourvec(Dz),_fourvec(P))
end

"""
    binary_charge_dipole_scri_flux(ic, τ, S; nθ=48, nφ=96) -> P

Exact electromagnetic power through scri (compact radius `S`) at layer time
`τ`, by the
formula `MaxwellScriDiagnosticSpec` applies to the evolved state:
`P = ∮ |𝒩_⊥|² dω` with the news `𝒩 = S ∂_τ u = ∂_τ(r A)`, on a Gauss-Legendre × trapezoid sphere. Gauge
invariant, so it is also the reference for the covector layer's scri flux.
For the circular orbit it is independent of `τ`.
"""
function binary_charge_dipole_scri_flux(ic::BinaryChargeDipoleIC,τ,S; nθ::Integer=48,nφ::Integer=96)
    xg,wg = gausslegendre(nθ)
    P = 0.0
    for i in 1:nθ, j in 1:nφ
        ct = xg[i]; st = sqrt(1-ct^2); φ = 2π*(j-1)/nφ
        n = SVector(st*cos(φ),st*sin(φ),ct)
        N = ForwardDiff.derivative(t -> _layer_charge_dipole_potential(ic,SVector(t,S*n[1],S*n[2],S*n[3],0.0)),τ)*S
        Nn = n[1]*N[2]+n[2]*N[3]+n[3]*N[4]
        P += wg[i]*(2π/nφ)*(N[2]^2+N[3]^2+N[4]^2 - Nn^2)
    end
    return P
end
