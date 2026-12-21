# SBP-SAT boundary-condition terms. `op` and `ic` are threaded through every
# function that needs the active operator's coefficients or the analytic
# solution (fU/∂tfU) for boundary data.

"""
    SAT_out(op, ic, Upq, st, Xs, params, xi, t)

SAT penalty term at the outer (radial) boundary of the cubed-sphere shell,
relaxing the incoming characteristic field toward its boundary value at
rate `ε = tau_sat(op)/(H_table(op)[1]*h*Jr)`, where `Jr` is the local
radial physical/logical Jacobian. See `SAT_line`/`SAT_interface` for the
excision and block-interface counterparts.
"""
Base.@propagate_inbounds @inline function SAT_out(op,ic,Upq,st,Xs,params,xi,t)

    @unpack h = params

    sx,sy,sz = st./sqrt(st[1]^2 + st[2]^2 + st[3]^2)#(ri .== (nx,ny,nz)) .- (ri .== (1,1,1))

    s = @Vec [zero(Data.Number),sx,sy,sz]

    n_ = @Vec [-one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]

    nup = @Vec [one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]

    ℓ = (n_ + s)/sqrt(2*one(Data.Number))
    k = (n_ - s)/sqrt(2*one(Data.Number))

    ℓup = (nup + s)/sqrt(2*one(Data.Number))
    kup = (nup - s)/sqrt(2*one(Data.Number))

    δ = one(FourTensor)

    σ = FourTensor((μ,ν) -> δ[μ,ν] + k[μ]*ℓup[ν] + ℓ[μ]*kup[ν]) # μ down, ν up

    ψx = Upq.ψx
    ψy = Upq.ψy
    ψz = Upq.ψz
    Ψ  = Upq.Ψ
    ψ  = Upq.ψ

    ∂ψ = @Vec [-Ψ,ψx,ψy,ψz] # down

    Up = (@einsum kup[α]*∂ψ[α])
    U0 = @einsum σ[α,β]*∂ψ[β]

    xμ = @Vec [t,xi[1],xi[2],xi[3]]

    Uexact = outer_bc_fU(ic,xμ)
    fψx,fψy,fψz,fΨ = Uexact.ψx,Uexact.ψy,Uexact.ψz,Uexact.Ψ

    ∂ψexact = @Vec [-fΨ,fψx,fψy,fψz] # down

    UmBC = @einsum ℓup[μ]*∂ψexact[μ]

    # Constraint-damping correction to the normal characteristic fields
    # (Lindblom, Scheel, Kidder, Owen & Rinne 2006, arXiv:gr-qc/0512093, Eq.
    # 33: u^{1±}=Π±n·Φ-γ2ψ), re-derived from Wavezone's own
    # ∂tψi=-∂iΨ+con_damp*(∂iψ-ψi): the characteristic speeds are unaffected
    # by con_damp, but the left eigenvectors pick up a -con_damp*ψ term on
    # both the outgoing (Up) and incoming (UmBC) branches, each using that
    # branch's own ψ (numerical vs. exact). U0/σ (the transverse field)
    # gets no such term.
    Up   += params.con_damp*ψ/sqrt(2*one(Data.Number))
    UmBC += params.con_damp*Uexact.ψ/sqrt(2*one(Data.Number))

    ΨBC  = -(Up + UmBC)/sqrt(2*one(Data.Number))
    ∂ψBC =  U0 - k*UmBC - ℓ*Up

    # h*H_table(op)[1] is the SBP boundary quadrature weight in the
    # *logical* radial coordinate s, but the outer shell's radial map
    # (cube_to_sphere_face_point) is a quadratic stretch that grows large
    # near Rout -- a fixed physical damping rate at the boundary requires
    # dividing by the local physical/logical Jacobian |Xs|=|dx/ds| too, or
    # the penalty is diluted by the grid-stretching factor exactly where it
    # matters most (1D curvilinear SBP-SAT energy estimate: τ/(H·J), not
    # τ/H, once solved explicitly for ∂ₜU).
    Jr = sqrt(@einsum Xs[i]*Xs[i])

    ε = tau_sat(op)/(H_table(op)[1]*h*Jr)

    # Second piece of the constraint-damping fix: ψ itself never receives a
    # SAT correction (SATψ≡0 below), so relaxing Ψ̃=Ψ-con_damp*ψ toward its
    # boundary value at rate ε means Ψ itself must relax toward
    # Ψ̃BC+con_damp*ψ -- i.e. SATΨ needs the extra +ε*con_damp*ψ term on top
    # of the usual ε*(ΨBC-Ψ) (full discrete SBP energy derivation folds in
    # Lindblom et al.'s Eq. 30 symmetrizer cross-term).
    SATΨ  = ε*(ΨBC - Ψ) + ε*params.con_damp*ψ
    SATψx = ε*(∂ψBC[2] - ψx)
    SATψy = ε*(∂ψBC[3] - ψy)
    SATψz = ε*(∂ψBC[4] - ψz)
    SATψ  = 0.

    return StateVector(SATψ,SATψx,SATψy,SATψz,SATΨ)

end

# Incoming characteristic the excision surface is relaxed toward, plus the ψ
# that branch's constraint-damping shift should use. Dispatched on the IC's
# AbstractExcisionBC; `Ub` is the interpolated boundary state on that side.
#
# ExactExcisionBC: read both off the analytic solution at the crossing point,
# exactly as before this became a dispatch.
Base.@propagate_inbounds @inline function excision_incoming(::ExactExcisionBC,ic,ℓup,xμ,Ub,Up,U0,s,Ud,vb,xrel)
    Ue  = fU(ic,xμ)
    ∂ψe = @Vec [-Ue.Ψ,Ue.ψx,Ue.ψy,Ue.ψz] # down
    return (@einsum ℓup[μ]*∂ψe[μ]), Ue.ψ
end

# AbsorbingExcisionBC: the impedance surface of Sec. "Absorbing bodies"
# (arXiv:2612.12985 Eqs. absorbing-scalar, impedance-scalar), stated in the body's
# own frame and imposed through the SAT's incoming field.
#
#   * Body frame: `body_frame_basis` builds (ℓ_ξ, k_ξ) from the worldtube normal
#     r^μ and the material velocity ξ^μ = (1, v_b + Ω_s ẑ×x_rel), so that
#     U^±_ξ = k_ξ^α∂_αψ, ℓ_ξ^α∂_αψ are the outgoing/incoming waves the body sees.
#   * Condition (Eq. Static-BCa): U^-_ξ = -κ U^+_ξ, κ = (1-Z)/(1+Z), i.e.
#     L^α ∂_αψ = 0 with L^α = ℓ_ξ^α + κ k_ξ^α. Z = 1 is the totally absorbing body.
#   * The SAT penalizes the LAB incoming field U^- = ℓ^α∂_αψ (the static basis
#     of the spatial normal s). Replacing it leaves U^+ and U⊥ alone, and the
#     gradient is rebuilt as (Eq. Recon-Psi/psi)
#         ∂_αψ = U⊥_α - k_α U^- - ℓ_α U^+ ,
#     so the condition is linear in U^- and is solved for it:
#         U^- = L^α(U⊥_α - ℓ_α U^+) / (L^α k_α).
#     Only the lab incoming field changes, which is what keeps the penalty a
#     characteristic one; using the body basis as a projection instead is
#     unstable (measured in a 2D test problem).
#
# Static check: v_b = 0, Ω_s = 0 makes (ℓ_ξ,k_ξ) the lab pair, L^α U⊥_α = 0 and
# L^α ℓ_α = -κ, L^α k_α = -1, so U^- = -κ U^+ (Z = 1: U^- = 0, Sommerfeld).
#
# `Up` and `U0` are the physical (pre-constraint-damping) fields; SAT_line /
# SAT_inner add the γ2 shift to both branches afterwards with the boundary's
# own ψ, which is why that ψ is returned. No analytic solution is consulted.
Base.@propagate_inbounds @inline function excision_incoming(bc::AbsorbingExcisionBC,ic,ℓup,xμ,Ub,Up,U0,s,Ud,vb,xrel)
    one_ = one(Data.Number)
    ℓ, k, _, _, _ = static_null_basis(s)                        # lab pair, index down
    _, _, ℓξup, kξup, _, _, _ = body_frame_basis(s,vb,bc.Ω,xrel)  # body pair, index up
    κ = (one_ - bc.Z)/(one_ + bc.Z)
    L = ℓξup + κ*kξup
    V = U0 - ℓ*Up
    Um = (@einsum L[α]*V[α] + _incident_drive(bc.incident,L,xμ)) / (@einsum L[α]*k[α])
    return Um, Ub.ψ
end

# Scattered-field formulation (arXiv:2612.12985 Eq. scattered-absorbing-scalar): the
# condition L^α∂_α(ψ_s + ψ_inc) = 0 holds for the total field, so the evolved
# ψ_s gets L^α∂_αψ_inc on the right-hand side of the solve above. Zero, and
# folded away at compile time, without an incident wave.
@inline _incident_drive(::NoIncident,L,xμ) = zero(Data.Number)
Base.@propagate_inbounds @inline function _incident_drive(inc::AbstractIncidentWave,L,xμ)
    Ui = incident_fU(inc,xμ)
    ∂ψi = @Vec [-Ui.Ψ,Ui.ψx,Ui.ψy,Ui.ψz] # down
    return @einsum L[α]*∂ψi[α]
end

# InterfaceExcisionBC: the incoming characteristic is the SHELL's, carried
# across the non-conforming mortar and delivered here as `Ud`. Structurally
# identical to ExactExcisionBC except that the donor state is read rather than
# evaluated -- which is the whole point: the shell's numerical solution replaces
# analytic data, so this works for problems with no closed form.
#
# `Ud.ψ` is returned as the constraint-damping branch's ψ for the same reason
# ExactExcisionBC returns `Ue.ψ`: the Lindblom shift must reference the same
# continuous ψ on both sides of the penalty.
Base.@propagate_inbounds @inline function excision_incoming(::InterfaceExcisionBC,ic,ℓup,xμ,Ub,Up,U0,s,Ud,vb,xrel)
    ∂ψd = @Vec [-Ud.Ψ,Ud.ψx,Ud.ψy,Ud.ψz] # down
    return (@einsum ℓup[μ]*∂ψd[μ]), Ud.ψ
end


"""
    boundary_state(op, Uslice, α, sid)

The embedded boundary's state, interpolated from the closure row `sid` of
`e_coeffs_table` at fractional offset `α`.

Factored out because the mortar's crossing gather must reconstruct the SAME value
`SAT_line` penalizes against -- the mortar transfers boundary states, so if the
two reconstructions differed the interface would be consistent with neither
side. One expression, two callers.

The rows form a partition of unity where they are active (M0, verified to
roundoff for all eight operators at seven `α` apiece), and every active row of
a given crossing returns the same value; `mortar_index_map` relies on that to
name one gathering row per crossing.
"""
Base.@propagate_inbounds @inline boundary_state(op, Uslice, α, sid) =
    sum(Uslice .* map(c -> evalpoly(α, c), e_coeffs_table(op)[sid,:]))

"""
    boundary_weight(op, α, sid)

The self-coefficient of that same reconstruction -- `e[sid,1]`, the weight the
updated point carries. `SAT_line` uses it as the penalty amplitude, and Phase
8's per-crossing `tau` rescaling multiplies it.
"""
Base.@propagate_inbounds @inline boundary_weight(op, α, sid) =
    evalpoly(α, e_coeffs_table(op)[sid,1])

"""
    SAT_line(op, ic, Uslice, params, αs, sid, inds, cart, t, Udl, Udr, rl, rr)

SAT penalty term at an embedded/excision boundary that sits between grid
points, interpolating the boundary state from `Uslice` (via `e_coeffs_table`)
at fractional offsets `αs` on both the left and right side of the excised
region.
"""
Base.@propagate_inbounds @inline function SAT_line(op,ic,Uslice,params,αs,sid,inds,cart,t,Udl,Udr,rl,rr)

    @unpack h, n, l = params

    elq = 1; erq = 1;

    sid in sat_zero_range_l(op) && (elq = 0)
    sid in sat_zero_range_r(op) && (erq = 0)

    αl,αr = αs

    Ubl = boundary_state(op, Uslice, αl, sid)
    Ubr = boundary_state(op, Uslice, αr, sid)

    sl = @Vec [zero(Data.Number),-cart[1],-cart[2],-cart[3]]
    sr = @Vec [zero(Data.Number),cart[1],cart[2],cart[3]]

    n_ = @Vec [-one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]

    nup = @Vec [one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]

    ℓl = (n_ + sl)/sqrt(2*one(Data.Number))
    kl = (n_ - sl)/sqrt(2*one(Data.Number))

    ℓr = (n_ + sr)/sqrt(2*one(Data.Number))
    kr = (n_ - sr)/sqrt(2*one(Data.Number))

    ℓupl = (nup + sl)/sqrt(2*one(Data.Number))
    kupl = (nup - sl)/sqrt(2*one(Data.Number))

    ℓupr = (nup + sr)/sqrt(2*one(Data.Number))
    kupr = (nup - sr)/sqrt(2*one(Data.Number))

    δ = one(FourTensor)

    σl = FourTensor((μ,ν) -> δ[μ,ν] + kl[μ]*ℓupl[ν] + ℓl[μ]*kupl[ν]) # μ down, ν up
    σr = FourTensor((μ,ν) -> δ[μ,ν] + kr[μ]*ℓupr[ν] + ℓr[μ]*kupr[ν]) # μ down, ν up

    ψxl,ψyl,ψzl,Ψl,ψl_ = Ubl.ψx,Ubl.ψy,Ubl.ψz,Ubl.Ψ,Ubl.ψ
    ψxr,ψyr,ψzr,Ψr,ψr_ = Ubr.ψx,Ubr.ψy,Ubr.ψz,Ubr.Ψ,Ubr.ψ

    ∂ψl = @Vec [-Ψl,ψxl,ψyl,ψzl] # down
    ∂ψr = @Vec [-Ψr,ψxr,ψyr,ψzr] # down

    Upl = (@einsum kupl[α]*∂ψl[α])
    U0l = @einsum σl[α,β]*∂ψl[β]

    Upr = (@einsum kupr[α]*∂ψr[α])
    U0r = @einsum  σr[α,β]*∂ψr[β]

    x,y,z = coord(inds,h,l)

    xl,yl,zl = (x,y,z) .- (cart .* ((αl+sid-1)*h))
    xr,yr,zr = (x,y,z) .+ (cart .* ((αr+(2*boundary_width(op)+1-sid))*h))

    xμl = @Vec [t,xl,yl,zl]
    xμr = @Vec [t,xr,yr,zr]

    bc = excision_bc(ic)
    # The motion of the surface each crossing lies on: center c and velocity v
    # of the nearest body (only the absorbing condition reads them).
    cl, vl = body_kinematics(params,(xl,yl,zl),t)
    cr, vr = body_kinematics(params,(xr,yr,zr),t)
    xrell = @Vec [xl-cl[1], yl-cl[2], zl-cl[3]]
    xrelr = @Vec [xr-cr[1], yr-cr[2], zr-cr[3]]
    UmBCl, ψBCl = excision_incoming(bc,ic,ℓupl,xμl,Ubl,Upl,U0l,sl,Udl,vl,xrell)
    UmBCr, ψBCr = excision_incoming(bc,ic,ℓupr,xμr,Ubr,Upr,U0r,sr,Udr,vr,xrelr)

    # Constraint-damping correction (see SAT_out's comment, this file, for
    # the derivation): +γ2*ψ/√2 on each branch, using that branch's own data
    # source. γ2 is the local coefficient at the UPDATED point, the point this
    # penalty is added to, so it matches the bulk term there (damp_scale).
    γ2 = params.con_damp*damp_scale(params.damp_peak,params,(x,y,z),t)
    Upl   += γ2*ψl_/sqrt(2*one(Data.Number))
    Upr   += γ2*ψr_/sqrt(2*one(Data.Number))
    UmBCl += γ2*ψBCl/sqrt(2*one(Data.Number))
    UmBCr += γ2*ψBCr/sqrt(2*one(Data.Number))

    ΨBCl  = -(Upl + UmBCl)/sqrt(2*one(Data.Number))
    ∂ψBCl =  U0l - kl*UmBCl - ℓl*Upl

    ΨBCr  = -(Upr + UmBCr)/sqrt(2*one(Data.Number))
    ∂ψBCr =  U0r - kr*UmBCr - ℓr*Upr

    # `boundary_weight` is the slice's SELF coefficient -- the first element is
    # always the updated point (M0's `e_hat`), which is what makes the vector of
    # self-coefficients the global restriction operator and the H_alpha*h
    # cancellation exact.
    # `rl`/`rr` are the per-crossing penalty rescalings (`w_fit/w_nat`), 1 for
    # every configuration that does not moment-fit the cut-point rule. They
    # belong HERE and not outside the call, because the two crossings of a line
    # carry different ratios and this function returns their sum.
    #
    # The derivation is exact rather than approximate: H_alpha*h cancels
    # identically, `Ub = sum(e_hat*u)` with `e_hat = e[sid,1]`, and `B =
    # -e_hat e_hat'`, so the A-side cross term pairs in `diag(tau_p*w^a(p))`
    # and scaling tau_p by r_p moves that pairing by exactly r_p. The damping
    # term stays negative-definite for any positive r_p, so this is a
    # CONSISTENCY correction and cannot cost stability -- subject only to
    # `tau*min(r) >= tau_min`, measured at (0.3, 0.4) with `tau_sat = 1`.
    #
    # ⚠ `eps` also multiplies the con_damp terms, so this rescales Lindblom's
    # gamma_2 at that crossing by the same r_p. A few per cent variation in the
    # constraint-damping strength is harmless, but it is a consequence, not an
    # accident.
    εl = rl*tau_sat(op)*elq*boundary_weight(op,αl,sid)/evalpoly(αl,Halpha_table(op)[sid])/h
    εr = rr*tau_sat(op)*erq*boundary_weight(op,αr,sid)/evalpoly(αr,Halpha_table(op)[sid])/h

    # Moving-boundary SAT scaling by the incoming characteristic speed
    # relative to the moving crossing (thesis §1.4.3's τ=|c⁻| rule, would
    # reduce to ×1 when crossing_velocity=0) -- disabled, found unstable.
    # Guarded by elq/erq so a
    # disabled side's (extrapolated) crossing position is never evaluated.
    # elq == 1 && (εl *= abs(1 + crossing_velocity(ic,(@Vec [xl,yl,zl]),t,params,cart)))
    # erq == 1 && (εr *= abs(1 - crossing_velocity(ic,(@Vec [xr,yr,zr]),t,params,cart)))

    # Second constraint-damping term (see SAT_out's comment, this file):
    # +ε*con_damp*ψ on each branch, using that branch's own ψ.
    SATΨ  = εl*(ΨBCl - Ψl)       + εr*(ΨBCr - Ψr)       + εl*γ2*ψl_ + εr*γ2*ψr_
    SATψx = εl*(∂ψBCl[2] - ψxl)  + εr*(∂ψBCr[2] - ψxr)
    SATψy = εl*(∂ψBCl[3] - ψyl)  + εr*(∂ψBCr[3] - ψyr)
    SATψz = εl*(∂ψBCl[4] - ψzl)  + εr*(∂ψBCr[4] - ψzr)

    SATi = cart .* (SATψx,SATψy,SATψz)

    return StateVector(0,SATi...,SATΨ)

end

# Dead code: only extrapolate! (disabled everywhere) calls this. Unlike
# SAT_out/SAT_line/SAT_interface, it does NOT carry the constraint-damping
# characteristic correction, since it operates in *rate* space (∂tfU, not
# fU) and Lindblom Eq. 33's -γ2ψ term would need re-deriving as its own time
# derivative (-γ2*∂tψ = +γ2Ψ) -- revisit if extrapolate! is ever re-enabled.
Base.@propagate_inbounds @inline function BC_replace(ic,Uf,params,inds,cart,t)

    @unpack h, n, l = params

    s = @Vec [zero(Data.Number),cart[1],cart[2],cart[3]]

    n_ = @Vec [-one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]

    nup = @Vec [one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]

    ℓ = (n_ + s)/sqrt(2*one(Data.Number))
    k = (n_ - s)/sqrt(2*one(Data.Number))

    ℓup = (nup + s)/sqrt(2*one(Data.Number))
    kup = (nup - s)/sqrt(2*one(Data.Number))

    δ = one(FourTensor)

    σ = FourTensor((μ,ν) -> δ[μ,ν] + k[μ]*ℓup[ν] + ℓ[μ]*kup[ν]) # μ down, ν up

    ψ,ψx,ψy,ψz,Ψ = Uf.ψ,Uf.ψx,Uf.ψy,Uf.ψz,Uf.Ψ

    ∂ψ = @Vec [-Ψ,ψx,ψy,ψz] # down

    Up = (@einsum kup[α]*∂ψ[α])
    U0 = @einsum  σ[α,β]*∂ψ[β]

    x,y,z = coord(inds,h,l)

    xμ = @Vec [t,x,y,z]

    Uexact = ∂tfU(ic,xμ)

    ∂ψexact = @Vec [-Uexact.Ψ,Uexact.ψx,Uexact.ψy,Uexact.ψz] # down

    UmBC = @einsum ℓup[μ]*∂ψexact[μ]

    ΨBC  = -(Up + UmBC)/sqrt(2*one(Data.Number))
    ∂ψBC =  U0 - k*UmBC - ℓ*Up

    return StateVector(ψ,∂ψBC[2],∂ψBC[3],∂ψBC[4],ΨBC)

end


@inline function _cross_components(a,b)
    return (a[2]*b[3]-a[3]*b[2],
            a[3]*b[1]-a[1]*b[3],
            a[1]*b[2]-a[2]*b[1])
end

@inline _dot_components(a,b) = a[1]*b[1]+a[2]*b[2]+a[3]*b[3]

"""
    interface_boundary_covector(point, axis, side=1)

Return the outward-oriented inverse-Jacobian column
`side*grad(xi^axis)` for a curvilinear block boundary.  Unlike a normalized
Jacobian tangent such as `X_s/|X_s|`, this is both normal to the coordinate
surface and carries the correct SBP lifting magnitude `|grad(xi^axis)|` on a
nonorthogonal map.
"""
Base.@propagate_inbounds @inline function interface_boundary_covector(
        point::BoundaryPoint,::Val{:radial},side=1)
    dual = _cross_components(point.Xp,point.Xq)
    detJ = _dot_components(point.Xs,dual)
    scale = side/detJ
    return ThreeVector(scale*dual[1],scale*dual[2],scale*dual[3])
end

Base.@propagate_inbounds @inline function interface_boundary_covector(
        point::BoundaryPoint,::Val{:p},side=1)
    dual = _cross_components(point.Xq,point.Xs)
    detJ = _dot_components(point.Xp,dual)
    scale = side/detJ
    return ThreeVector(scale*dual[1],scale*dual[2],scale*dual[3])
end

Base.@propagate_inbounds @inline function interface_boundary_covector(
        point::BoundaryPoint,::Val{:q},side=1)
    dual = _cross_components(point.Xs,point.Xp)
    detJ = _dot_components(point.Xq,dual)
    scale = side/detJ
    return ThreeVector(scale*dual[1],scale*dual[2],scale*dual[3])
end

"""
    SAT_interface(op, U1, U2, boundary_covector, params)

SAT penalty term at a block-to-block interface (inner-cube/outer-shell seam,
or between two outer cubed-sphere blocks): relaxes side 1's incoming
characteristic field toward the value carried in from side 2 (`U2`).
`boundary_covector` is side 1's outward-oriented inverse-Jacobian column
`grad(xi)`.  Its direction supplies the physical unit normal and its magnitude
supplies the curvilinear SBP lifting factor.
"""
Base.@propagate_inbounds @inline function SAT_interface(op,U1,U2,boundary_covector,params::Params,
                                                        vb=ThreeVector(zero(Data.Number),
                                                                       zero(Data.Number),
                                                                       zero(Data.Number)),
                                                        γ2=params.con_damp)
    # `γ2`: the local reduction-constraint damping at this interface point
    # (`con_damp·damp_scale_shell` on the body shells; the floor elsewhere,
    # where the damping profile is asserted negligible).
    # ⚠ `params::Params` IS LOad-BEARING, not decoration. Without it this
    # 6-argument form is all-Any and silently OVERWRITES the orthogonal-Jacobian
    # compatibility method below, which is also 6-argument -- Julia reports it
    # as "Method overwriting is not permitted during Module precompilation".
    # The annotation separates them: position 5 is a Params here and a Jacobian
    # column there. Same trap as the `make_inner_block` and `total_rhs_update!`
    # forwarders; a default argument is what turns one method into two.

    @unpack h = params

    gradmag = sqrt(boundary_covector[1]^2+boundary_covector[2]^2+
                   boundary_covector[3]^2)
    sx = boundary_covector[1]/gradmag
    sy = boundary_covector[2]/gradmag
    sz = boundary_covector[3]/gradmag

    s = @Vec [zero(Data.Number),sx,sy,sz]

    n_ = @Vec [-one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]

    nup = @Vec [one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]

    ℓ = (n_ + s)/sqrt(2*one(Data.Number))
    k = (n_ - s)/sqrt(2*one(Data.Number))

    ℓup = (nup + s)/sqrt(2*one(Data.Number))
    kup = (nup - s)/sqrt(2*one(Data.Number))

    δ = one(FourTensor)

    σ = FourTensor((μ,ν) -> δ[μ,ν] + k[μ]*ℓup[ν] + ℓ[μ]*kup[ν]) # μ down, ν up

    ψx1 = U1.ψx
    ψy1 = U1.ψy
    ψz1 = U1.ψz
    Ψ1  = U1.Ψ

    ∂ψ1 = @Vec [-Ψ1,ψx1,ψy1,ψz1] # down

    Up1 = (@einsum kup[α]*∂ψ1[α])
    U01 = @einsum σ[α,β]*∂ψ1[β]

    ψx2 = U2.ψx
    ψy2 = U2.ψy
    ψz2 = U2.ψz
    Ψ2  = U2.Ψ

    ∂ψ2 = @Vec [-Ψ2,ψx2,ψy2,ψz2] # down

    Um2 = (@einsum ℓup[α]*∂ψ2[α])

    # Constraint-damping correction (see SAT_out's comment, this file, for
    # the derivation): +con_damp*ψ/√2 on each branch, using that side's own
    # ψ -- U1.ψ for this side's own outgoing field, U2.ψ for the other
    # side's data feeding the incoming field.
    Up1 += γ2*U1.ψ/sqrt(2*one(Data.Number))
    Um2 += γ2*U2.ψ/sqrt(2*one(Data.Number))

    ΨBC  = -(Up1 + Um2)/sqrt(2*one(Data.Number))
    ∂ψBC =  U01 - k*Um2 - ℓ*Up1

    # In logical coordinates the inverse mass norm contributes 1/(h*H_1).
    # Solving the mapped conservation law for dt(U) contributes the boundary
    # covector magnitude |grad(xi)|.  Only for an orthogonal map does this
    # equal 1/|X_xi|; using the latter on the cube-shaped shell boundary
    # under-penalizes its edges and corners.
    ε = tau_sat(op)*gradmag/(h*H_table(op)[1])

    # A co-moving block (a body shell: its seams and its outer ring) carries the
    # body's velocity as a shift, and there the penalty acts on the flux form's
    # own incoming field. At rest (`vb = 0`) the two are the same field and the
    # static penalty below is kept exactly.
    if !iszero(vb)
        return SAT_interface_flux_form(U1,U2,ThreeVector(sx,sy,sz),vb,γ2,ε)
    end

    # Second constraint-damping term (see SAT_out's comment, this file):
    # +ε*con_damp*ψ, using U1's own ψ since Ψ1 (this side) is what's being
    # corrected.
    SATΨ  = ε*(ΨBC - Ψ1) + ε*γ2*U1.ψ
    SATψx = ε*(∂ψBC[2] - ψx1)
    SATψy = ε*(∂ψBC[3] - ψy1)
    SATψz = ε*(∂ψBC[4] - ψz1)
    SATψ  = 0

    return StateVector(SATψ,SATψx,SATψy,SATψz,SATΨ)

end

"""
    SAT_inner(op, ic, U, boundary_covector, params, xi, t)

SAT penalty at shell 3's INNER radial surface (`ri=1`) -- the physical
boundary of the domain, where the excised body sits.

Structurally this is `SAT_interface` with the incoming characteristic supplied
by the boundary condition instead of by a neighbouring block: everything down
to `Up`/`U0` is identical, then `excision_incoming` produces `Um` and the `ψ`
its constraint-damping branch should use, exactly as `SAT_line` does for the
embedded excision surface. Dispatching on `excision_bc(ic)` means the shell's
inner boundary automatically agrees with whatever the Cartesian excision would
have imposed for the same initial condition -- exact data for the analytic test
ICs, the rotating impedance absorber for `BinaryScalarChargeIC`.

`boundary_covector` must be the INWARD-pointing radial covector, i.e.
`interface_boundary_covector(Λ, Val(:radial), -1)`: at `ri=1` the outward
direction *out of the domain* is the direction of decreasing `r`. Two things
are deliberately NOT copied from `outer_boundary_update!`/`SAT_out` here --
that path takes the position vector as the outward direction, which assumes an
origin-centred surface and is wrong for a shell wrapping an off-centre body,
and it consults `outer_bc_fU` for analytic data, which is the OUTER boundary's
data source, not the excision's.
"""
Base.@propagate_inbounds @inline function SAT_inner(op,ic,U,boundary_covector,params,xi,t,
                                                    vb=ThreeVector(zero(Data.Number),
                                                                   zero(Data.Number),
                                                                   zero(Data.Number)))

    @unpack h = params

    gradmag = sqrt(boundary_covector[1]^2+boundary_covector[2]^2+
                   boundary_covector[3]^2)
    sx = boundary_covector[1]/gradmag
    sy = boundary_covector[2]/gradmag
    sz = boundary_covector[3]/gradmag

    s = @Vec [zero(Data.Number),sx,sy,sz]

    n_  = @Vec [-one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]
    nup = @Vec [ one(Data.Number),zero(Data.Number),zero(Data.Number),zero(Data.Number)]

    ℓ = (n_ + s)/sqrt(2*one(Data.Number))
    k = (n_ - s)/sqrt(2*one(Data.Number))

    ℓup = (nup + s)/sqrt(2*one(Data.Number))
    kup = (nup - s)/sqrt(2*one(Data.Number))

    δ = one(FourTensor)

    σ = FourTensor((μ,ν) -> δ[μ,ν] + k[μ]*ℓup[ν] + ℓ[μ]*kup[ν]) # μ down, ν up

    ψx = U.ψx
    ψy = U.ψy
    ψz = U.ψz
    Ψ  = U.Ψ

    ∂ψ = @Vec [-Ψ,ψx,ψy,ψz] # down

    Up = (@einsum kup[α]*∂ψ[α])
    U0 = @einsum σ[α,β]*∂ψ[β]

    xμ = @Vec [t,xi[1],xi[2],xi[3]]

    # `inner_shell_bc`, NOT `excision_bc`: this surface is physical. See that
    # function's docstring -- routing it through `excision_bc` would hand the
    # absorber an InterfaceExcisionBC with a zero donor whenever the Cartesian
    # cut surface is an interface, which fails silently.
    #
    # The donor argument is `Zero` because no interface condition can reach
    # here; `inner_shell_bc` guarantees the BC never reads it.
    # The body's center at this time; `vb` is its velocity (the shell's shift).
    cb, _ = body_kinematics(params,xi,t)
    xrel = @Vec [xi[1]-cb[1], xi[2]-cb[2], xi[3]-cb[3]]
    UmBC, ψBC = excision_incoming(inner_shell_bc(ic),ic,ℓup,xμ,U,Up,U0,s,Zero,vb,xrel)

    # Constraint-damping correction, each branch using its own ψ -- see
    # SAT_out's comment in this file for the derivation.
    # γ2 at this physical surface point (xi is the CURRENT position).
    γ2 = params.con_damp*damp_scale(params.damp_peak,params,xi,t)
    Up   += γ2*U.ψ/sqrt(2*one(Data.Number))
    UmBC += γ2*ψBC/sqrt(2*one(Data.Number))

    # ── THE SHIFT'S CHARACTERISTIC SPEEDS, AND THE WEIGHTS THE ENERGY
    #    ESTIMATE ASKS FOR ───────────────────────────────────────────────────
    # dE/dt = -∮[ c₊|U₊|² + c₋|U₋|² + c⊥|U⊥|² ]dS with c± = ±α - s·β and
    # c⊥ = -s·β. A SAT ε(U_X^BC - U_X), ε = τ|∇s|/(h·H₁), contributes -2τ|U_X|²
    # once the h·H₁ cancels, so it dominates the inflow term only when
    #
    #     τ ≥ |c_X| / 2      -- τ MUST SCALE WITH THE INCOMING SPEED.
    #
    # Production applies one speed-blind ε to U₋ and nothing at all to U⊥. At
    # α=1 that leaves, with |v| = 0.55:
    #   U₋   |c₋| = 1 + s·v   needs τ ≥ 0.775; τ=1.0 gives 1.29x margin, against
    #                         2.0x at v=0 and 1.14x at |v|=0.75.
    #   U⊥   |c⊥| = |s·v|     needs τ ≥ 0.275 wherever s·v > 0; it gets ZERO.
    # Multiplying each family's penalty by its own |c_X| restores a uniform 2x
    # margin at any speed, and reduces to production EXACTLY at v=0 (|c₋| = 1,
    # |c⊥| = 0) -- which is what keeps the static path bit-identical.
    #
    # A violated estimate grows at a rate ∝ 1/h because ε itself does. That is
    # the prediction under test: the isolated shell must get WORSE under RADIAL
    # refinement (measured: nr3 13→17 at fixed na3 gives 2.047e-3 → 1.583e-2)
    # and be indifferent to ANGULAR refinement (measured: na3 15→19 at fixed
    # nr3 gives 2.047e-3 → 2.064e-3).
    sdotv = sx*vb[1] + sy*vb[2] + sz*vb[3]

    # The current incoming value, carrying the SAME constraint-damping shift as
    # UmBC above, so that weight 1 reproduces the unscaled penalty exactly.
    Um_now = (@einsum ℓup[α]*∂ψ[α]) + γ2*U.ψ/sqrt(2*one(Data.Number))
    # Unconditional: the speed scaling restores a uniform 2x tau margin at any
    # speed (a v=0-calibrated tau keeps only 1.29x at |v|=0.55). Required by the
    # energy estimate rather than by any measured failure.
    wminus = one(Data.Number) + sdotv
    UmEff  = Um_now + wminus*(UmBC - Um_now)

    ΨBC  = -(Up + UmEff)/sqrt(2*one(Data.Number))
    ∂ψBC =  U0 - k*UmEff - ℓ*Up

    # ⚠ The transverse family is NOT imposed at the physical inner surface.
    # It has no neighbour to read, so the data would come from differentiating
    # phi on the shell's own angular grid: 1-5% error at production `na3`
    # against exact data's ~0.01%, carried by a penalty of weight eps ~ 1/h.
    # Measured and decided; the validated ladder runs without it.

    # Same lifting as SAT_interface: 1/(h*H_1) from the inverse mass norm,
    # times |grad(xi)| from solving the mapped system for dt(U). Not 1/|X_s|,
    # which is only equal on an orthogonal map.
    #
    # No velocity dependence: the co-moving grid velocity is a SHIFT carried
    # inside the divergence flux (see shell_shift_state, src/core/rhs.jl), so
    # the boundary treatment is the same one the static shell uses.
    ε = tau_sat(op)*gradmag/(h*H_table(op)[1])

    SATΨ  = ε*(ΨBC - Ψ) + ε*γ2*U.ψ
    SATψx = ε*(∂ψBC[2] - ψx)
    SATψy = ε*(∂ψBC[3] - ψy)
    SATψz = ε*(∂ψBC[4] - ψz)
    SATψ  = 0

    return StateVector(SATψ,SATψx,SATψy,SATψz,SATΨ)

end

"""
    SAT_interface_flux_form(U1, U2, s, vb, γ2, ε)

Interface penalty in a co-moving block, whose coordinates move at the body's
velocity `v_b`, so the system there is the flux form with shift `β = v_b`
(`∂tO_shift`). At a face with unit normal `s` (out of side 1) its
characteristic fields are (arXiv:2612.12985 Eq. FluxChar, `α = 1`)

    w^± = ψ_s ± Ψ̃ ∓ β_T^i ψ_i/(1 ∓ β_s) ,   speeds  ±1 - β_s ,

together with the transverse derivatives `ψ_T`, at rest relative to the grid.
`Ψ̃ = Ψ - γ2 ψ` carries the constraint-damping shift, as every SAT here does.

`w^-` is the only incoming field, and this is the classical characteristic
coupling: side 1's `w^-` is replaced by its value on side 2's state, with
`w^+` and `ψ_T` kept. The stationary energy symmetrizes the system, so its
boundary flux is diagonal in the characteristic fields (`ψ_T` drops out with
speed 0), and the SBP-SAT interface estimate holds as for any symmetric
hyperbolic system. It replaces the earlier lab-frame penalty with a
transverse patch, which acted on fields that are not incoming here.
Validated in a 2D test problem:
stable, within 3-7% of the alternatives' accuracy.
"""
Base.@propagate_inbounds @inline function SAT_interface_flux_form(U1,U2,s,vb,γ2,ε)
    one_ = one(Data.Number)
    β = ThreeVector(vb[1],vb[2],vb[3])                          # shift = body velocity
    βs = @einsum s[i]*β[i]

    ψ1 = ThreeVector(U1.ψx,U1.ψy,U1.ψz); Ψ̃1 = U1.Ψ - γ2*U1.ψ
    ψ2 = ThreeVector(U2.ψx,U2.ψy,U2.ψz); Ψ̃2 = U2.Ψ - γ2*U2.ψ

    ψs1 = @einsum s[i]*ψ1[i];  ψT1 = ψ1 - ψs1*s;  βT1 = @einsum β[i]*ψT1[i]   # β_T^i ψ_i
    ψs2 = @einsum s[i]*ψ2[i];  ψT2 = ψ2 - ψs2*s;  βT2 = @einsum β[i]*ψT2[i]

    wp = ψs1 + Ψ̃1 - βT1/(one_ - βs)        # outgoing: side 1's own
    wm = ψs2 - Ψ̃2 + βT2/(one_ + βs)        # incoming: side 2's value of the same field

    # Invert (w^+, w^-, ψ_T) -> (ψ_s, Ψ̃), keeping side 1's ψ_T.
    ψsBC = (wp + wm)/2 + βT1/2*(one_/(one_ - βs) - one_/(one_ + βs))
    Ψ̃BC  = (wp - wm)/2 + βT1/2*(one_/(one_ - βs) + one_/(one_ + βs))
    ψBC  = ψsBC*s + ψT1

    return StateVector(zero(Data.Number), ε*(ψBC[1] - ψ1[1]), ε*(ψBC[2] - ψ1[2]),
                       ε*(ψBC[3] - ψ1[3]), ε*(Ψ̃BC - Ψ̃1))
end

# Compatibility for older external callers that supply a physical normal and
# one *orthogonal* Jacobian column.  Production interface stitching below uses
# the covector method above, because this 1/|X_xi| reconstruction is invalid
# on a nonorthogonal coordinate boundary.
Base.@propagate_inbounds @inline function SAT_interface(op,U1,U2,st,Jcol,params)
    stmag = sqrt(st[1]^2+st[2]^2+st[3]^2)
    Jmag = sqrt(Jcol[1]^2+Jcol[2]^2+Jcol[3]^2)
    scale = one(Data.Number)/(stmag*Jmag)
    boundary_covector = ThreeVector(scale*st[1],scale*st[2],scale*st[3])
    return SAT_interface(op,U1,U2,boundary_covector,params)
end

# ---------------------------------------------------------------------------
# Hyperboloidal cubed-sphere patch SAT
# ---------------------------------------------------------------------------

Base.@propagate_inbounds @inline function _inverse_jacobian_column(Λi,::Val{:radial})
    return (Λi[1],Λi[2],Λi[3])
end
Base.@propagate_inbounds @inline function _inverse_jacobian_column(Λi,::Val{:p})
    return (Λi[4],Λi[5],Λi[6])
end
Base.@propagate_inbounds @inline function _inverse_jacobian_column(Λi,::Val{:q})
    return (Λi[7],Λi[8],Λi[9])
end

# Value-indexed form (1=radial, 2=p, 3=q), for the seam kernels whose column
# is only known at run time. Selecting by value rather than by Val keeps the
# caller's type signature fixed, which is what stops a @parallel launch site
# from union-splitting into one GPU kernel specialization per combination --
# see outer_edge_column (src/domain/connections.jl) for why that matters.
Base.@propagate_inbounds @inline function _inverse_jacobian_column(Λi,col::Integer)
    return (Λi[3col-2],Λi[3col-1],Λi[3col])
end

Base.@propagate_inbounds @inline function hyperboloidal_incoming_characteristic_normal(
        U,C,n,s,γ2)
    nx,ny,nz = n
    Dn = nx*U.ψx+ny*U.ψy+nz*U.ψz
    Ds = s[1]*U.ψx+s[2]*U.ψy+s[3]*U.ψz
    sqrtA = sqrt(C.ell/C.a)
    G = 2*one(Data.Number)-one(Data.Number)/C.a
    return U.Ψ+(C.b/C.a)*Dn-sqrtA*Ds-γ2*G*U.ψ
end

Base.@propagate_inbounds @inline function hyperboloidal_incoming_characteristic(
        U,C,Λi,s,γ2)
    return hyperboloidal_incoming_characteristic_normal(
        U,C,compact_radial_normal(Λi),s,γ2)
end

"""
    SAT_hyperboloidal_interface(op_axis,U1,U2,C1,C2,Lambda_i1,Lambda_i2,axis,side,params)

Characteristic penalty on one side of an angular cubed-sphere seam in the
layer. `axis` is the side's actual p/q boundary coordinate and `side` is
`+1` at its upper endpoint or `-1` at its lower endpoint. The penalty
replaces only the incoming field and uses its physical speed
`sqrt(a*ell)` times the exact mapped normal factor `|grad xi^axis|`.
"""
Base.@propagate_inbounds @inline function SAT_hyperboloidal_interface_normal(
        op_axis,U1,U2,C1,C2,n1,n2,Λi1,axis,side,params)

    @unpack h = params
    lambda = _inverse_jacobian_column(Λi1,axis)
    lambdamag = sqrt(lambda[1]^2+lambda[2]^2+lambda[3]^2)
    s = (side*lambda[1]/lambdamag,side*lambda[2]/lambdamag,side*lambda[3]/lambdamag)

    win1 = hyperboloidal_incoming_characteristic_normal(U1,C1,n1,s,params.con_damp)
    win2 = hyperboloidal_incoming_characteristic_normal(U2,C2,n2,s,params.con_damp)
    mismatch = win2-win1

    sqrtA = sqrt(C1.ell/C1.a)
    speed = sqrt(C1.a*C1.ell)
    rate = tau_sat(op_axis)*speed*lambdamag/(H_table(op_axis)[1]*h)
    dDs = -mismatch/(2*sqrtA)
    dP = mismatch/2

    return rate*StateVector(zero(dP),s[1]*dDs,s[2]*dDs,s[3]*dDs,dP)
end

Base.@propagate_inbounds @inline function SAT_hyperboloidal_interface(
        op_axis,U1,U2,C1,C2,Λi1,Λi2,axis,side,params)
    return SAT_hyperboloidal_interface_normal(
        op_axis,U1,U2,C1,C2,compact_radial_normal(Λi1),
        compact_radial_normal(Λi2),Λi1,axis,side,params)
end
