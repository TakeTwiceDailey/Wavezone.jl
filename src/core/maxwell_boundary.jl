# The electromagnetic outer boundary family (`MaxwellBC`, src/ic/abstract.jl;
# arXiv:2612.12985 Sec. "Boundary Conditions / Electrodynamics").
#
# Unlike everything in src/core/components.jl, these conditions contract over
# the free index `μ` -- the gauge constraint and the radiative reflection mix
# components -- so they cannot be evaluated one scalar component at a time.
# Only the final reconstruction of the boundary state from `U^±_μ, U^⊥_{αμ}`
# is per component, and it is the scalar's.
#
# Static boundary with zero shift and unit lapse (the outer sphere of the
# cubed-sphere shells), so `λ_± = |ξ|` and the adapted basis is built from
# the spatial unit normal `s` alone:
#
#     ℓ = (n + s)/√2,  k = (n - s)/√2,  σ = g + ℓ⊗k + k⊗ℓ   (the tangent projector).

"""
    static_null_basis(s) -> (ℓ, k, ℓup, kup, σ)

The adapted basis at a boundary at rest with outward spatial unit normal
`s = (0, s⃗)` (index up): `ℓ`, `k` index down, `ℓup`, `kup` index up, and
`σ[μ,ν] = σ_μ^ν`. The same expressions `SAT_out` builds inline.
"""
@inline function static_null_basis(s)
    one_ = one(eltype(s)); z = zero(eltype(s))
    n_  = @Vec [-one_,z,z,z]
    nup = @Vec [one_,z,z,z]
    ℓ = (n_ + s)/sqrt(2*one_)
    k = (n_ - s)/sqrt(2*one_)
    ℓup = (nup + s)/sqrt(2*one_)
    kup = (nup - s)/sqrt(2*one_)
    δ = one(FourTensor)
    σ = FourTensor((μ,ν) -> δ[μ,ν] + k[μ]*ℓup[ν] + ℓ[μ]*kup[ν]) # μ down, ν up
    return ℓ, k, ℓup, kup, σ
end

"""
    potential_gradient(U) -> D

`D[β,μ] = ∂_β A_μ` from a 4-potential state, `∂_t A = -Ψ` (unit lapse, zero
shift), `∂_i A = ψ_i`.
"""
@inline potential_gradient(U::PotentialState) =
    FourTensor((β,μ) -> β == 1 ? -U.Ψ[μ] : β == 2 ? U.ψx[μ] : β == 3 ? U.ψy[μ] : U.ψz[μ])

# Rotation of a tangent covector about the normal by θ, for the orientation
# s⃗·(p⃗ × q⃗) = 1 of arXiv:2612.12985 (ε_{μναβ} u^μ r^ν p^α q^β = 1, with
# ε_{0123} = +1): R p = cos θ p + sin θ q, i.e. R v = cos θ v + sin θ (s⃗ × v).
# Basis-free, so no tangent frame is needed at the boundary point.
@inline function _rotate_tangent(v,s,θ)
    c, sn = cos(θ), sin(θ)
    z = zero(eltype(v))
    sxv = @Vec [z, s[3]*v[4]-s[4]*v[3], s[4]*v[2]-s[2]*v[4], s[2]*v[3]-s[3]*v[2]]
    return c*v + sn*sxv
end

"""
    maxwell_incoming(bc, D, s, H) -> U^-_μ   (`FourVector`, field index down)

The incoming characteristics `U^-_μ = ℓ^β ∂_β A_μ` the family `bc` assigns,
from the boundary's own outgoing and transverse data in `D = ∂_β A_μ`, at a
static boundary with outward unit normal `s`, gauge source value `H`:

    k^μ U^-_μ = σ^{μν} U^⊥_{μν} - ℓ^μ U^+_μ - H                 (C = 0)
    ℓ^μ U^-_μ = -κg k^μ U^+_μ                                   (gauge)
    σ_a^μ U^-_μ = ℓ^ν U^⊥_{aν} - M_a^b (k^ν U^⊥_{bν} - U^+_b)   (radiative)

reassembled as `U^-_μ = -k_μ (ℓ·U^-) - ℓ_μ (k·U^-) + T_μ`, `T` the tangential
part. Only `U^+` and `U^⊥` of `D` are read: its own `U^-` is never used, so
the result is a boundary condition and not an identity. (`Γ^μ = 0`: flat
Cartesian components.)

Pure and kernel-safe; the algebraic tests call it directly.
"""
@inline function maxwell_incoming(bc::MaxwellBC,D,s,H)
    ℓ, k, ℓup, kup, σ = static_null_basis(s)
    η = FourTensor((α,β) -> α == β ? (α == 1 ? -one(eltype(s)) : one(eltype(s))) : zero(eltype(s)))

    Up = @einsum kup[β]*D[β,μ]            # U^+_μ
    U0 = @einsum σ[α,β]*D[β,μ]            # U^⊥_{αμ}, α tangent

    ℓUp = @einsum ℓup[μ]*Up[μ]
    kUp = @einsum kup[μ]*Up[μ]
    trU0 = @einsum η[α,γ]*σ[γ,μ]*U0[α,μ]  # σ^{αμ} U^⊥_{αμ}

    kUm = trU0 - ℓUp - H
    ℓUm = -bc.κg*kUp

    X = @einsum U0[α,ν]*ℓup[ν]                     # ℓ^ν U^⊥_{aν}
    Y = (@einsum U0[α,ν]*kup[ν]) - (@einsum σ[α,μ]*Up[μ])   # W^+_a/√2
    T = X - bc.κ*_rotate_tangent(Y,s,bc.θ)

    return -k*ℓUm - ℓ*kUm + T
end

# The scalar condition per component, against `outer_bc_fU` (the behaviour
# before `outer_bc` existed).
@inline SAT_out(op,ic,Upq::PotentialState,st,Xs,params,xi,t) =
    SAT_out(op,outer_bc(ic),ic,Upq,st,Xs,params,xi,t)

@inline SAT_out(op,::ExactOuterBC,ic,Upq::PotentialState,st,Xs,params,xi,t) =
    pack_potential(ntuple(μ->SAT_out(op,ComponentIC(ic,μ),component(Upq,μ),
                                     st,Xs,params,xi,t),Val(4))...)

"""
    SAT_out(op, bc::MaxwellBC, ic, Upq::PotentialState, st, Xs, params, xi, t)

The outer-boundary penalty for the electromagnetic family: `U^-_μ` from
`maxwell_incoming`, then the scalar `SAT_out`'s reconstruction and penalty
per component, with the same rate `ε`.

Constraint damping: the γ₂ shift `+params.con_damp ψ/√2` is applied to both
branches with the boundary's OWN `ψ_μ` (as `AbsorbingExcisionBC` does --
there is no exact `ψ` to refer to), so it cancels identically and the
conditions act on the physical `U^-_μ`. The gauge damping γ₀ is algebraic
and changes no characteristic variable.
"""
Base.@propagate_inbounds @inline function SAT_out(op,bc::MaxwellBC,ic,Upq::PotentialState,st,Xs,params,xi,t)

    @unpack h = params

    sx,sy,sz = st./sqrt(st[1]^2 + st[2]^2 + st[3]^2)
    s = @Vec [zero(Data.Number),sx,sy,sz]
    ℓ, k, ℓup, kup, σ = static_null_basis(s)

    xμ = @Vec [t,xi[1],xi[2],xi[3]]
    H = gauge_value(gauge_source(ic),xμ)

    D = potential_gradient(Upq)
    # ONE assignment: `UmBC` is captured by the ntuple closure below, and a
    # captured variable assigned twice is boxed -- GPU-fatal (src/backend.jl).
    UmBC = maxwell_incoming(bc,D,s,H) + _maxwell_data(bc,ic,xμ,s,ℓup,H)

    Up = @einsum kup[β]*D[β,μ]
    U0 = @einsum σ[α,β]*D[β,μ]

    Jr = sqrt(@einsum Xs[i]*Xs[i])
    ε = tau_sat(op)/(H_table(op)[1]*h*Jr)
    # Assigned once, so the closure below does not box it (src/backend.jl).
    γ2 = params.con_damp

    return pack_potential(ntuple(μ->_outer_relax(ε,component(Upq,μ),Up[μ],
                                                 (@Vec [U0[1,μ],U0[2,μ],U0[3,μ],U0[4,μ]]),
                                                 UmBC[μ],ℓ,k,γ2),Val(4))...)
end

# `data = true`: the exact solution's own residual of every condition,
# `U^-_exact - Φ(U_exact)`; zero otherwise.
@inline _maxwell_data(::MaxwellBC{false},ic,xμ,s,ℓup,H) = zero(FourVector)
@inline function _maxwell_data(bc::MaxwellBC{true},ic,xμ,s,ℓup,H)
    De = potential_gradient(outer_bc_fU(ic,xμ))
    return (@einsum ℓup[β]*De[β,μ]) - maxwell_incoming(bc,De,s,H)
end

# The scalar `SAT_out`'s reconstruction and penalty for one component, given
# its unshifted `U^+`, `U^⊥_α` and assigned `U^-`; the γ₂ shift uses the
# component's own ψ on both branches.
@inline function _outer_relax(ε,U::ScalarState,Up,U0,UmBC,ℓ,k,γ2)
    one_ = one(Data.Number)
    Up   += γ2*U.ψ/sqrt(2*one_)
    UmBC += γ2*U.ψ/sqrt(2*one_)
    ΨBC  = -(Up + UmBC)/sqrt(2*one_)
    ∂ψBC = U0 - k*UmBC - ℓ*Up
    return ScalarState(zero(Data.Number), ε*(∂ψBC[2] - U.ψx), ε*(∂ψBC[3] - U.ψy),
                       ε*(∂ψBC[4] - U.ψz), ε*(ΨBC - U.Ψ) + ε*γ2*U.ψ)
end

# ---------------------------------------------------------------------------
# The family on a MOVING worldtube (RotatingMaxwellBC, src/ic/abstract.jl).
# ---------------------------------------------------------------------------

@inline _lower(v) = @Vec [-v[1],v[2],v[3],v[4]]

"""
    worldtube_null_basis(rup, ξup) -> (ℓ, k, ℓup, kup, σ, u, rup)

arXiv:2612.12985's adapted basis (`Eq:WT-u` to `Eq:WT-basis`) at a worldtube with
unit spacelike normal `r^μ` (out of the domain) and timelike Killing vector
`ξ^μ`: `u` the normalized projection of `ξ` into the worldtube,
`λ_± = ξ_u ∓ ξ_r`, `ℓ = √(λ_-/|ξ|)(u+r)/√2`, `k = √(λ_+/|ξ|)(u-r)/√2`,
`σ_μ^ν = δ_μ^ν + k_μ ℓ^ν + ℓ_μ k^ν`. With `r = (0,s⃗)`, `ξ = ∂_t` it is
`static_null_basis(s)`.
"""
@inline function worldtube_null_basis(rup,ξup)
    one_ = one(eltype(rup))
    ξr = @einsum _lower(rup)[μ]*ξup[μ]
    hξ = ξup - ξr*rup
    u  = hξ/sqrt(-(@einsum _lower(hξ)[μ]*hξ[μ]))
    ξu = -(@einsum _lower(u)[μ]*ξup[μ])
    ξmag = sqrt(-(@einsum _lower(ξup)[μ]*ξup[μ]))
    λp, λm = ξu - ξr, ξu + ξr
    ℓup = sqrt(λm/ξmag)*(u + rup)/sqrt(2*one_)
    kup = sqrt(λp/ξmag)*(u - rup)/sqrt(2*one_)
    ℓ, k = _lower(ℓup), _lower(kup)
    δ = one(FourTensor)
    σ = FourTensor((μ,ν) -> δ[μ,ν] + k[μ]*ℓup[ν] + ℓ[μ]*kup[ν])
    return ℓ, k, ℓup, kup, σ, u, rup
end

"""
    body_frame_basis(s, vb, Ωs, xrel) -> (ℓ, k, ℓup, kup, σ, u, rup)

The adapted basis of Sec. "Absorbing bodies" at a point of a body's surface:
`worldtube_null_basis` with

  * `r^μ = (s·v_b, s⃗)/√(1 - (s·v_b)²)`, the spacetime normal of the sphere
    translating at `v_b` (out of the domain, into the body), and
  * `ξ^μ = (1, v_b + Ω_s ẑ×x_rel)`, the velocity of the body's material:
    its center's velocity plus a spin `Ω_s` about its own center (`x_rel` is
    the point relative to that center).

`Ω_s = Ω_b` (the orbital rate) gives the helical Killing vector
`∂_t + Ω_b ∂_φ` (corotation); `Ω_s = 0` the translating, nonspinning body.
Either is tangent to the worldtube, so `ξ_r = 0` and `λ_± = |ξ|`.
"""
@inline function body_frame_basis(s,vb,Ωs,xrel)
    one_ = one(eltype(s)); z = zero(eltype(s))
    vn = s[2]*vb[1] + s[3]*vb[2] + s[4]*vb[3]
    N = sqrt(one_ - vn^2)
    rup = @Vec [vn/N, s[2]/N, s[3]/N, s[4]/N]
    ξup = @Vec [one_, vb[1] - Ωs*xrel[2], vb[2] + Ωs*xrel[1], vb[3]]
    return worldtube_null_basis(rup,ξup)
end

# Totally antisymmetric symbol with ε_{0123} = +1 (indices 1..4 = t,x,y,z).
@inline function _levi(a,b,c,d)
    (a == b || a == c || a == d || b == c || b == d || c == d) && return 0
    p = (a,b,c,d); s = 1
    for i in 1:4, j in i+1:4
        p[i] > p[j] && (s = -s)
    end
    return s
end

# Rotation by θ in the 2-plane orthogonal to u and r, of a covector v in it:
# (R v)_a = cos θ v_a - sin θ ε_{abμν} u^μ r^ν v^b. With u = ∂_t, r = (0,s⃗)
# this is `_rotate_tangent` (cos θ v + sin θ s⃗×v); the sign is fixed by that.
@inline function _rotate_tangent_moving(v,u,r,θ)
    vup = _lower(v)
    w = ntuple(a -> sum(_levi(a,b,μ,ν)*u[μ]*r[ν]*vup[b] for b in 1:4, μ in 1:4, ν in 1:4), Val(4))
    return cos(θ)*v - sin(θ)*FourVector(w...)
end

"""
    maxwell_incoming_basis(bc, D, B, H) -> U^-_μ in the adapted basis `B`

`maxwell_incoming` with the basis `B = worldtube_null_basis(...)` in place of
the static one: the three conditions are written in `ℓ, k, σ` and hold as they
stand in any adapted basis; only the tangent rotation needs `u, r`.
"""
@inline function maxwell_incoming_basis(bc::RotatingMaxwellBC,D,B,H)
    ℓ, k, ℓup, kup, σ, u, r = B
    η = FourTensor((α,β) -> α == β ? (α == 1 ? -one(Data.Number) : one(Data.Number)) : zero(Data.Number))
    Up = @einsum kup[β]*D[β,μ]
    U0 = @einsum σ[α,β]*D[β,μ]
    ℓUp = @einsum ℓup[μ]*Up[μ]
    kUp = @einsum kup[μ]*Up[μ]
    trU0 = @einsum η[α,γ]*σ[γ,μ]*U0[α,μ]
    kUm = trU0 - ℓUp - H
    ℓUm = -bc.κg*kUp
    X = @einsum U0[α,ν]*ℓup[ν]
    Y = (@einsum U0[α,ν]*kup[ν]) - (@einsum σ[α,μ]*Up[μ])
    T = X - bc.κ*_rotate_tangent_moving(Y,u,r,bc.θ)
    return -k*ℓUm - ℓ*kUm + T
end

# Residual of the condition: ℓ_K·D - U^-_BC(D), zero when D satisfies it.
@inline _rotating_residual(bc,D,B,H) =
    (@einsum B[3][β]*D[β,μ]) - maxwell_incoming_basis(bc,D,B,H)

"""
    rotating_maxwell_incoming(bc, ic, D, s, vb, x, t, xrel) -> (U^-_lab, ℓ, k, ℓup, kup, σ)

The lab-frame incoming characteristic `U^-_μ = ℓ_lab·∂A_μ` (the one the shell's
SAT penalizes) for which the full gradient satisfies the `K`-frame condition.

Replacing the lab incoming mode by `U^- + δ` changes the gradient by
`ΔD_{βμ} = -k^lab_β δ_μ`. The residual is affine in `D`, so
`M δ = -residual(D)` with columns `M[:,ν] = residual_0(-k^lab ⊗ e_ν)` (the
linear part). At `Ω = 0` on a static surface `M = I` and this is
`maxwell_incoming`.

Spacetime normal of a sphere translating at `vb`: `r_μ ∝ (-s·vb, s⃗)`.
"""
Base.@propagate_inbounds @inline function rotating_maxwell_incoming(bc::RotatingMaxwellBC{DATA},ic,D,s,vb,x,t,xrel) where DATA
    z = zero(Data.Number)
    ℓL, kL, ℓLup, kLup, σL = static_null_basis(s)
    # The body frame of Sec. "Absorbing bodies": ξ = (1, v_b + Ω_s ẑ×x_rel).
    B = body_frame_basis(s,vb,bc.Ω,xrel)
    xμ = @Vec [t,x[1],x[2],x[3]]
    H = gauge_value(gauge_source(ic),xμ)
    res = _rotating_residual(bc,D,B,H) - _rotating_data(Val(DATA),bc,ic,xμ,B,H)
    col(ν) = _rotating_residual(bc,FourTensor((β,μ) -> μ == ν ? -kL[β] : z),B,z)
    c1,c2,c3,c4 = col(1),col(2),col(3),col(4)
    M = SMatrix{4,4,Data.Number}(c1[1],c1[2],c1[3],c1[4], c2[1],c2[2],c2[3],c2[4],
                                 c3[1],c3[2],c3[3],c3[4], c4[1],c4[2],c4[3],c4[4])
    δ = M \ SVector(-res[1],-res[2],-res[3],-res[4])
    Um_now = @einsum ℓLup[β]*D[β,μ]
    return Um_now + FourVector(δ[1],δ[2],δ[3],δ[4]), ℓL, kL, ℓLup, kLup, σL
end

@inline _rotating_data(::Val{false},bc,ic,xμ,B,H) = _rotating_incident_data(bc.incident,bc,xμ,B)
@inline _rotating_data(::Val{true},bc,ic,xμ,B,H) =
    _rotating_residual(bc,potential_gradient(fU(ic,xμ)),B,H)

# Scattered-field formulation (arXiv:2612.12985 Eq. scattered-bc): the condition is
# affine, res(D) = lin(D) + c(H), and holds for the TOTAL gradient, so the
# scattered field must satisfy res(D_s) = -lin(D_inc). The incident is in
# Lorenz gauge with H = 0, so its linear part is its residual at H = 0.
# Note the sign: `data = true` imposes res(D) = +res(D_exact) instead.
@inline _rotating_incident_data(::NoIncident,bc,xμ,B) = zero(FourVector)
Base.@propagate_inbounds @inline _rotating_incident_data(inc::AbstractIncidentWave,bc,xμ,B) =
    -_rotating_residual(bc,potential_gradient(incident_fU(inc,xμ)),B,zero(Data.Number))

"""
    SAT_inner(op, bc::RotatingMaxwellBC, ic, U::PotentialState, cov, params, xi, t, vb)

Shell 3's inner-surface penalty for the moving electromagnetic family: the
lab-frame `U^-_μ` from `rotating_maxwell_incoming`, then the scalar
`SAT_inner`'s reconstruction, incoming-speed weight `1 + s·vb` and lifting per
component. The γ₂ shift uses the boundary's own `ψ_μ` on both branches, as for
`AbsorbingExcisionBC`.
"""
Base.@propagate_inbounds @inline function SAT_inner(op,bc::RotatingMaxwellBC,ic,U::PotentialState,
                                                    boundary_covector,params,xi,t,vb)
    @unpack h = params
    gradmag = sqrt(boundary_covector[1]^2+boundary_covector[2]^2+boundary_covector[3]^2)
    sx,sy,sz = boundary_covector[1]/gradmag, boundary_covector[2]/gradmag, boundary_covector[3]/gradmag
    s = @Vec [zero(Data.Number),sx,sy,sz]
    D = potential_gradient(U)
    cb, _ = body_kinematics(params,xi,t)
    xrel = @Vec [xi[1]-cb[1], xi[2]-cb[2], xi[3]-cb[3]]
    UmBC, ℓ, k, ℓup, kup, σ = rotating_maxwell_incoming(bc,ic,D,s,vb,xi,t,xrel)
    Up = @einsum kup[β]*D[β,μ]
    U0 = @einsum σ[α,β]*D[β,μ]
    Um = @einsum ℓup[β]*D[β,μ]
    wminus = one(Data.Number) + (sx*vb[1] + sy*vb[2] + sz*vb[3])
    ε = tau_sat(op)*gradmag/(h*H_table(op)[1])
    # Local γ2 at this surface point (xi is the current position); assigned
    # once, so the closure below does not box it.
    γ2 = params.con_damp*damp_scale(params.damp_peak,params,xi,t)
    return pack_potential(ntuple(μ->_inner_relax(ε,component(U,μ),Up[μ],
                                                 (@Vec [U0[1,μ],U0[2,μ],U0[3,μ],U0[4,μ]]),
                                                 Um[μ],UmBC[μ],wminus,ℓ,k,γ2),Val(4))...)
end

# The scalar `SAT_inner`'s reconstruction and penalty for one component, from
# its lab-frame U^+, U^⊥, current U^- and assigned U^-.
@inline function _inner_relax(ε,U::ScalarState,Up,U0,Um,UmBC,wminus,ℓ,k,γ2)
    one_ = one(Data.Number)
    shift = γ2*U.ψ/sqrt(2*one_)
    Up   += shift
    UmBC += shift
    Um_now = Um + shift
    UmEff = Um_now + wminus*(UmBC - Um_now)
    ΨBC  = -(Up + UmEff)/sqrt(2*one_)
    ∂ψBC = U0 - k*UmEff - ℓ*Up
    return ScalarState(zero(Data.Number), ε*(∂ψBC[2] - U.ψx), ε*(∂ψBC[3] - U.ψy),
                       ε*(∂ψBC[4] - U.ψz), ε*(ΨBC - U.Ψ) + ε*γ2*U.ψ)
end
