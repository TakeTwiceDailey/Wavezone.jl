# Per-timestep right-hand-side kernels. `op` and `ic` are threaded through
# wherever the active operator's coefficients or the analytic solution is
# needed (near-boundary SAT terms, the "really slow branch" excision-boundary
# clamp).

# γ2 floor: `params.con_damp` (types.jl Params, default 0.1; solve(...; con_damp=)), formerly `const con_damp = 0.1`.
# Constraint damping: κ*(∂_iψ - ψ_i), suppressing the constraint-violating
# mode ψ_i≠∂_iψ (Lindblom, Scheel, Kidder, Owen & Rinne 2006,
# arXiv:gr-qc/0512093, Eq. 33). The mode this targets isn't itself what
# ultimately fixed the residual non-propagating ψ error near a moving
# excision boundary -- dissipation on ψ (Diss_select, types.jl) did. This term
# does need the matching characteristic-decomposition correction in
# SAT_out/SAT_line/SAT_interface (boundary.jl) to avoid instability at
# interface corners, which those functions now include.

# ── Boundary-localized damping (Params damp_*) ──
# The damping coefficient at a point is `floor·damp_scale(...)`, a Gaussian ring
# of radius `damp_radius` and width `damp_width` about each body. It enters the
# bulk ψ_i (γ2) and Ψ_t (γ0) equations AND every characteristic SAT that carries
# γ2 (the Ũ± = U± + γ2 ψ/√2 shift), each evaluated at the point the term is
# applied to, so the bulk and its boundary terms see one coefficient.
#
# Two evaluations, which agree to the tolerance `damping_profile_checks`
# asserts:
#   * `damp_scale`       -- a PHYSICAL position at time t: the cube. Sums both
#                           bodies, so the profile is smooth everywhere.
#   * `damp_scale_shell` -- a shell node's SETUP position (Λ.x): its own body
#                           only, at t = 0. The body shells translate rigidly,
#                           so the distance to their own centre never changes,
#                           and the other body's ring is below the asserted
#                           tolerance on any shell node. Needs no t and no
#                           displacement, so no kernel gains an argument.
# Far boundaries (cube faces, the outer shells' seams, the layer, SAT_out) keep
# the floor: the bump is asserted below tolerance there.
@inline _damp_bump(params,d) = exp(-((d - params.damp_radius)/params.damp_width)^2)

@inline _nbodies(params) = params.excise ? (params.n_crossings == 4 ? 2 : 1) : 0

"""
    body_kinematics(params, x, t) -> (c, v)

Center `c` and velocity `v` of the body nearest the physical point `x` at time
`t`: what a boundary point on that body's surface moves with.
"""
Base.@propagate_inbounds @inline function body_kinematics(params,x,t)
    c1 = excision_center(t,params,1)
    _nbodies(params) < 2 && return c1, excision_velocity(t,params,1)
    c2 = excision_center(t,params,2)
    d1 = (x[1]-c1[1])^2 + (x[2]-c1[2])^2 + (x[3]-c1[3])^2
    d2 = (x[1]-c2[1])^2 + (x[2]-c2[2])^2 + (x[3]-c2[3])^2
    return d1 <= d2 ? (c1, excision_velocity(t,params,1)) : (c2, excision_velocity(t,params,2))
end

Base.@propagate_inbounds @inline function damp_scale(peak,params,x,t)
    peak == one(peak) && return one(peak)
    s = zero(peak)
    nb = _nbodies(params)
    for k in 1:2
        k > nb && break
        c = excision_center(t,params,k)
        s += _damp_bump(params,sqrt((x[1]-c[1])^2 + (x[2]-c[2])^2 + (x[3]-c[3])^2))
    end
    return one(peak) + (peak - one(peak))*s
end

Base.@propagate_inbounds @inline function damp_scale_shell(peak,params,x0)
    peak == one(peak) && return one(peak)
    nb = _nbodies(params)
    nb == 0 && return one(peak)
    z = zero(peak)
    c1 = excision_center(z,params,1)
    d = sqrt((x0[1]-c1[1])^2 + (x0[2]-c1[2])^2 + (x0[3]-c1[3])^2)
    if nb == 2
        c2 = excision_center(z,params,2)
        d = min(d, sqrt((x0[1]-c2[1])^2 + (x0[2]-c2[2])^2 + (x0[3]-c2[3])^2))
    end
    return one(peak) + (peak - one(peak))*_damp_bump(params,d)
end







# DIAGNOSTIC -- fill the layer with the exact solution plus a *controlled*
# error, to find what accuracy the fill actually has to deliver.
#
# The exact fill converges at ~2.8 with the same moving boundary; every
# polynomial fill plateaus. Rather than guessing which property of the exact
# fill matters, degrade it by a known amount: a relative error of
# `PERTURB_AMP` at the coarsest grid of the ladder, shrinking as h^PERTURB_P.
# Sweeping P answers directly whether an O(h²) fill can work at all.
#
# The perturbation is applied to ψ and ψᵢ with the same smooth profile, so
# δψᵢ ≠ ∂ᵢ(δψ): it is constraint-violating, like a real extrapolation error.
const PERTURB_FILL = false
const PERTURB_P    = 2
const PERTURB_AMP  = 1//10
# Spatial character of the injected error: smooth on the domain scale, or
# alternating cell to cell. Same magnitude and same order either way, so this
# isolates *roughness* from accuracy.
const PERTURB_ROUGH = false

# DIAGNOSTIC -- run the SAME extrapolation operator, over the same support,
# but reading the analytic field instead of the evolving numerical one.
#
# Magnitude, order and spatial character of the fill error are then unchanged;
# the only thing removed is the feedback loop, in which ghost values are built
# from active cells that are themselves driven by those ghost values through
# the stencils. Every other property of the fill has now been eliminated as the
# cause (E24: an O(h) error at 10% relative size converges fine; E24b: a
# maximally grid-scale error converges *better* than a smooth one), so the loop
# is what is left.
const FILL_FROM_EXACT = false


# Under-relaxation of the ghost state update: U_ghost <- (1-θ)U_ghost + θ E(U).
#
# θ = 1 is the hard overwrite used until now, i.e. an instantaneous algebraic
# map from the active region to the ghost region -- one half of the feedback
# loop E26 identified as the cause. θ < 1 makes it a first-order filter
# instead, reducing the loop's gain at the frequencies where a time-varying `E`
# excites it. Directly tests whether loop gain is the controlling quantity.
const FILL_RELAX = 1//1


# Klein-Gordon mass term: ∂tt ψ = ∇²ψ - m²ψ, i.e. ∂tΨ = -∇²ψ + m²ψ, so it
# enters as a plain pointwise +m²ψ added to the flux-divergence result --
# algebraic, not a stencil operation, so it doesn't touch SBP/SAT boundary
# treatment. m=0 (the default) recovers the original massless equation
# exactly. Note that PlaneWaveIC's dispersion relation (ω0=|k0|) is only
# exact for m=0 -- using it as the analytic reference with m≠0 will no
# longer give a consistent convergence test.

"""
    ∂tU_fast(op, model, gauge, Ux, Uy, Uz, Uxyz, params, xs, t, inds)

RHS of the first-order Klein-Gordon system at an inner-cube point far
enough from any embedded boundary that the operator's full-width interior
stencil applies directly (the "fast branch" of `inner_rhs_update!`).
"""
Base.@propagate_inbounds @inline function ∂tU_fast(op,model,gauge,Ux,Uy,Uz,Uxyz,params,xs,t,inds)

    @unpack h, n, m = params

    xi,yi,zi = inds

    ψ = Uxyz.ψ; ψx = Uxyz.ψx; ψy = Uxyz.ψy; ψz = Uxyz.ψz; Ψ = Uxyz.Ψ

    ∂tψ = -Ψ

    ∂tψi_temp = Grad(op,ψu,Ux,Uy,Uz,params,inds...) 

    Cons = Grad(op,fψ,Ux,Uy,Uz,params,inds...) .- (ψx,ψy,ψz) 
    γ2 = params.con_damp*damp_scale(params.damp_peak,params,xs,t)
    (∂tψx,∂tψy,∂tψz) = ∂tψi_temp .+ γ2 .* Cons

    # if !any(inds .∈ ((1,n),(1,n),(1,n))) 

    # else
    #     (∂tψx,∂tψy,∂tψz) = ∂tψi_temp
    # end

    ∂tΨ  = -Div(op,vx,vy,vz,Ux,Uy,Uz,params,inds...) + m^2*ψ

    ∂tU  = StateVector(∂tψ,∂tψx,∂tψy,∂tψz,∂tΨ)

    ∂tU += diss_select(params).*Dissipation(op,Ux,Uy,Uz,params,xi,yi,zi)

    ∂tU = add_cartesian_source(model,∂tU,Uxyz,xs,t,params)

    ∂tU = add_gauge_source(gauge,∂tU,Uxyz,FourVector(t,xs[1],xs[2],xs[3]),
                           damp_scale(params.gauge_damp_peak,params,xs,t))

    return ∂tU

end


"""
    ∂tU_slow(op, model, gauge, ic, Ux, Uy, Uz, Uxyz, params, int_data, xs, t, ri, Ubar)

RHS of the first-order Klein-Gordon system at an inner-cube point close
enough to an embedded boundary to need the interpolated/one-sided stencil
data in `int_data` and the boundary SAT term `SAT_in` (the "slow branch" of
`inner_rhs_update!`).
"""
Base.@propagate_inbounds @inline function ∂tU_slow(op,model,gauge,ic,Ux,Uy,Uz,Uxyz,params,int_data,xs,t,ri,Ubar)

    @unpack h, n, m = params

    xi,yi,zi = ri

    ψ = Uxyz.ψ; ψx = Uxyz.ψx; ψy = Uxyz.ψy; ψz = Uxyz.ψz; Ψ = Uxyz.Ψ

    ∂tψ = -Ψ

    Cons = Grad(op,fψ,Ux,Uy,Uz,params,int_data,xi,yi,zi) .- (ψx,ψy,ψz)

    γ2 = params.con_damp*damp_scale(params.damp_peak,params,xs,t)
    (∂tψx,∂tψy,∂tψz) = Grad(op,ψu,Ux,Uy,Uz,params,int_data,xi,yi,zi) .+ γ2 .* Cons

    ∂tΨ  = -Div(op,vx,vy,vz,Ux,Uy,Uz,params,int_data,xi,yi,zi) + m^2*ψ

    ∂tU  = StateVector(∂tψ,∂tψx,∂tψy,∂tψz,∂tΨ)

    ∂tU += diss_select(params).*Dissipation(op,Ux,Uy,Uz,params,int_data,xi,yi,zi)

    ∂tU = add_cartesian_source(model,∂tU,Uxyz,xs,t,params)

    ∂tU = add_gauge_source(gauge,∂tU,Uxyz,FourVector(t,xs[1],xs[2],xs[3]),
                           damp_scale(params.gauge_damp_peak,params,xs,t))

    ∂tU += SAT_in(op,ic,Ux,Uy,Uz,params,int_data,ri,t,Ubar)

    return ∂tU

end

"""
    shell_gradient_rate(Λi, ∂tψs,∂tψp,∂tψq, Dsψ,Dpψ,Dqψ, ψx,ψy,ψz) -> NTuple{3}

Cartesian `∂tψi` at a shell point from the logical-coordinate derivatives:
`Λi·∂tψa` plus the constraint damping `γ2*(Λi·Daψ - ψi)`, `γ2` the local
coefficient (`params.con_damp·damp_scale_shell`). A
`FourVector` field is evaluated per component (src/core/components.jl).
"""
Base.@propagate_inbounds @inline function shell_gradient_rate(Λi_center,
        ∂tψs::Number,∂tψp::Number,∂tψq::Number,Dsψ::Number,Dpψ::Number,Dqψ::Number,
        ψx::Number,ψy::Number,ψz::Number,γ2)

    ∂tψa = @Vec [∂tψs,∂tψp,∂tψq]

    Daψ  = @Vec [Dsψ,Dpψ,Dqψ]

    Diψ = @einsum Λi_center[i,b]*Daψ[b]

    ψi  = @Vec [ψx,ψy,ψz]

    ∂tψi = (@einsum Λi_center[i,b]*∂tψa[b]) + γ2 .* (Diψ - ψi)

    return ∂tψi.data
end

Base.@propagate_inbounds @inline shell_gradient_rate(Λi_center,
        ∂tψs::FourVector,∂tψp::FourVector,∂tψq::FourVector,
        Dsψ::FourVector,Dpψ::FourVector,Dqψ::FourVector,
        ψx::FourVector,ψy::FourVector,ψz::FourVector,γ2) =
    pack_potential(ntuple(μ->shell_gradient_rate(Λi_center,∂tψs[μ],∂tψp[μ],∂tψq[μ],
                                                 Dsψ[μ],Dpψ[μ],Dqψ[μ],ψx[μ],ψy[μ],ψz[μ],γ2),
                          Val(4))...)

"""
    ∂tO(op, gauge, Λ, Or, Op, Oq, Oxyz, Λi, Λixyz, SqrtDetMetric,
         SqrtDetMetricxyz, params, radial_extent, t, inds)

RHS of the first-order Klein-Gordon system at an outer cubed-sphere shell
point, in curvilinear (radial/p/q) computational coordinates -- converts
logical derivatives to Cartesian via the local Jacobian `Λi` and applies
the curvilinear Mattsson flux-split dissipation `BDissipation`.
"""
Base.@propagate_inbounds @inline function ∂tO(op,gauge,Λ,Or,Op,Oq,Oxyz,Λi,Λixyz,SqrtDetMetric,SqrtDetMetricxyz,params,radial_extent,angular_extent,t,inds)

    @unpack  h, l, m = params

    block,ri,pi,qi = inds

    ψ = Oxyz.ψ
    ψx = Oxyz.ψx; ψy = Oxyz.ψy; ψz = Oxyz.ψz;
    Ψ = Oxyz.Ψ

    Λi_center = ThreeTensor(Tuple(Λixyz))

    # Λixyz (the center point's covariant->Cartesian conversion tensor) is
    # precomputed once per point at setup (outer_geometry(), src/types.jl)
    # since Λ never changes after that -- was recomputed here on every RHS
    # evaluation via a 3x3 matrix inverse, now just a direct read.

    ∂tψ = -Ψ

    (Dsψ,Dpψ,Dqψ) = BGrad(op,fψ,Or,Op,Oq,params,radial_extent,angular_extent,inds)

    (∂tψs,∂tψp,∂tψq) = BGrad(op,ψu,Or,Op,Oq,params,radial_extent,angular_extent,inds)

    # Setup position, read only when a damping profile is on (no extra memory
    # traffic on the production path). Static shells: setup = physical.
    x0 = (params.damp_peak == one(Data.Number) && params.gauge_damp_peak == one(Data.Number)) ?
         zero(ThreeVector) : Λ[inds...].x
    ∂tψi = shell_gradient_rate(Λi_center,∂tψs,∂tψp,∂tψq,Dsψ,Dpψ,Dqψ,ψx,ψy,ψz,
                               params.con_damp*damp_scale_shell(params.damp_peak,params,x0))

    # Λi/SqrtDetMetric are passed through as the raw arrays plus the center
    # point's own value -- BDiv slices its own per-axis stencil window
    # directly, right before it's consumed (see its own comment,
    # operators/abstract.jl), rather than this caller pre-gathering all
    # three axes' worth up front just to hand them through unused by BGrad
    # above.
    Div_phys = BDiv(op,vs,vp,vq,Or,Op,Oq,Λi,Λixyz,SqrtDetMetric,SqrtDetMetricxyz,params,radial_extent,angular_extent,inds)
    ∂tΨ  = -Div_phys + m^2*ψ

    ∂tO = StateVector(∂tψ,∂tψi...,∂tΨ)

    # Curvilinear Mattsson flux-split dissipation, derived directly from this
    # PDE's first-order reduction in computational coordinates (BDissipation's
    # own comment, operators/abstract.jl, has the full derivation): Ψ
    # self-damps weighted by √(g^aa) per axis, ψx,ψy,ψz self-damp (no
    # cross-coupling to Ψ) but only along each axis's own physical direction
    # n^a=Λi[·,a] -- both fall out of |Bᵃ|, not a guess.
    ∂tO += diss_select(params).*BDissipation(op,Or,Op,Oq,Λi_center,params,radial_extent,angular_extent,inds)

    ∂tO = add_gauge_source(gauge,∂tO,Oxyz,Λ,inds,t,damp_scale_shell(params.gauge_damp_peak,params,x0))

    return ∂tO

end

"""
    layer_gradient_rate(Λi, Dav1,Dav2,Dav3, Dsu,Dpu,Dqu, Dx,Dy,Dz, kappa) -> NTuple{3}

Cartesian `∂τ D_i` in the hyperboloidal layer: `Λi·Dav` plus the layer's
constraint damping `kappa*(Λi·Dau - D_i)`. A `FourVector` field is evaluated
per component (src/core/components.jl).
"""
Base.@propagate_inbounds @inline function layer_gradient_rate(Λi_center,
        Dav1::Number,Dav2::Number,Dav3::Number,Dsu::Number,Dpu::Number,Dqu::Number,
        Dx::Number,Dy::Number,Dz::Number,kappa)
    Di = @Vec [Dx,Dy,Dz]
    Dav = @Vec [Dav1,Dav2,Dav3]
    gradv = @einsum Λi_center[i,a]*Dav[a]
    Dau = @Vec [Dsu,Dpu,Dqu]
    gradu = @einsum Λi_center[i,a]*Dau[a]
    Dt = gradv+kappa.*(gradu-Di)
    return Dt.data
end

Base.@propagate_inbounds @inline layer_gradient_rate(Λi_center,
        Dav1::FourVector,Dav2::FourVector,Dav3::FourVector,
        Dsu::FourVector,Dpu::FourVector,Dqu::FourVector,
        Dx::FourVector,Dy::FourVector,Dz::FourVector,kappa) =
    pack_potential(ntuple(μ->layer_gradient_rate(Λi_center,Dav1[μ],Dav2[μ],Dav3[μ],
                                                 Dsu[μ],Dpu[μ],Dqu[μ],Dx[μ],Dy[μ],Dz[μ],kappa),
                          Val(4))...)

struct ScalarLayerSystem end
struct PotentialLayerSystem{G}
    gauge::G
end
# InertialPotential(): four conformally coupled scalars, plus the Ω-weighted
# gauge damping of src/models/gauge.jl.
struct InertialPotentialLayerSystem{G}
    gauge::G
end

# The storage type alone cannot distinguish Maxwell from FourScalarIC, nor
# the two 4-potential formulations. Resolve this once on the host from the
# IC's types, keeping each kernel's argument concrete.
@inline layer_system(ic::AbstractInitialCondition) =
    layer_system(state_type(ic),potential_layer_form(ic),gauge_source(ic))
@inline layer_system(::Type{ScalarState},form,gauge) = ScalarLayerSystem()
@inline layer_system(::Type{PotentialState},::CovectorPotential,gauge) = PotentialLayerSystem(gauge)
@inline layer_system(::Type{PotentialState},::InertialPotential,gauge) = InertialPotentialLayerSystem(gauge)
@inline layer_system(::FourScalarIC) = ScalarLayerSystem()

@inline layer_momentum_source(::ScalarLayerSystem,U,C,n,rho,params,t) =
    -C.source*U.ψ
@inline layer_momentum_source(system::PotentialLayerSystem,U,C,n,rho,params,t) =
    potential_layer_source(system.gauge,U,C,n,rho,params,t)
@inline layer_momentum_source(system::InertialPotentialLayerSystem,U,C,n,rho,params,t) =
    add_layer_gauge_source(system.gauge,-C.source*U.ψ,U,C,n)

"""
    ∂tH(op, Hr, Hp, Hq, Hxyz, C, Cxyz, Lambda_i, ...)

RHS of the conformally invariant massless wave equation in stationary
hyperboloidal-layer variables `(u,D_X,D_Y,D_Z,P)`. `P` uses the same sign as
the Cauchy variable `Psi` and equals it exactly at the matching sphere.
Artificial dissipation is intentionally omitted here: the existing
`BDissipation` is derived from the flat Cauchy principal symbol, whereas the
upwind SBP pair used below already supplies its native numerical damping.
"""
Base.@propagate_inbounds @inline function ∂tH(op,Hr,Hp,Hq,Hxyz,C,Cxyz,
        Λi,Λixyz,SqrtDetMetric,SqrtDetMetricxyz,params,radial_extent,
        angular_extent,t,inds,system=ScalarLayerSystem())

    Λi_center = ThreeTensor(Tuple(Λixyz))

    v = hyperboloidal_v(Hxyz,Cxyz,Λixyz)
    (Dav_tuple,divF) = HyperboloidalDerivatives(op,Hr,Hp,Hq,C,Cxyz,Λi,Λixyz,
                                                SqrtDetMetric,SqrtDetMetricxyz,params,radial_extent,
                                                angular_extent,inds)
    # First-order reduction constraint damping. c=G/(2-G)=2a-1 equals one
    # at the matching sphere and vanishes at scri, matching the Cauchy
    # damping continuously. This taper alone is not a full-state stability
    # estimate at the characteristic endpoint.
    (Dsu,Dpu,Dqu) = BGrad(op,fψ,Hr,Hp,Hq,params,radial_extent,angular_extent,inds)
    kappa = params.con_damp*(2Cxyz.a-one(Data.Number))
    Dt = layer_gradient_rate(Λi_center,Dav_tuple[1],Dav_tuple[2],Dav_tuple[3],
                             Dsu,Dpu,Dqu,Hxyz.ψx,Hxyz.ψy,Hxyz.ψz,kappa)

    rho = hyperboloidal_layer_radius(params,inds[2])
    Pt = -divF+layer_momentum_source(system,Hxyz,Cxyz,
        compact_radial_normal(Λixyz),rho,params,t)
    return StateVector(v,Dt...,Pt)
end

"""Embedded-layer form of `∂tH`, using fully pointwise profile fields."""
Base.@propagate_inbounds @inline function ∂tH_pointwise(
        op,Hr,Hp,Hq,Hxyz,C,Cxyz,N,Nxyz,Λi,Λixyz,
        SqrtDetMetric,SqrtDetMetricxyz,params,radial_extent,angular_extent,t,inds,
        system=ScalarLayerSystem(),rho=zero(Data.Number))

    Λi_center = ThreeTensor(Tuple(Λixyz))

    v = hyperboloidal_v_normal(Hxyz,Cxyz,Nxyz)
    (Dav_tuple,divF) = PointwiseHyperboloidalDerivatives(
        op,Hr,Hp,Hq,C,Cxyz,N,Nxyz,Λi,Λixyz,SqrtDetMetric,
        SqrtDetMetricxyz,params,radial_extent,angular_extent,inds)
    (Dsu,Dpu,Dqu) = BGrad(op,fψ,Hr,Hp,Hq,params,radial_extent,angular_extent,inds)
    kappa = params.con_damp*(2Cxyz.a-one(Data.Number))
    Dt = layer_gradient_rate(Λi_center,Dav_tuple[1],Dav_tuple[2],Dav_tuple[3],
                             Dsu,Dpu,Dqu,Hxyz.ψx,Hxyz.ψy,Hxyz.ψz,kappa)

    Pt = -divF+layer_momentum_source(system,Hxyz,Cxyz,Nxyz,rho,params,t)
    return StateVector(v,Dt...,Pt)
end

"""
    inner_rhs_update!(op, model, gauge, ic, Us, Φ, params, t, Ubar, O34, centers)

RHS update for every point in the inner cube, dispatching per point to the
fast interior branch (`∂tU_fast`), the near-boundary branch (`∂tU_slow`),
or -- inside the excision region -- the interior rate, based on the excision
level set `Φ`.

The interior rate is the IC's analytic `∂tfU` under `ExactInterior`; under
`ShellInterior` it is left to `excise_rate_fill!`, which must run as a second
pass, because at this point the shell's own RHS has not yet been evaluated.
"""
@parallel_indices (xi,yi,zi) function inner_rhs_update!(op,model,gauge,ic,Us,Φ,params,t,Ubar,O34,centers)

    U  = Us[1]
    Uf = Us[end]

    φ = Φ[xi,yi,zi]

    @unpack h, l, n = params

    inds = (xi,yi,zi)

    x,y,z = coord(inds,h,l)
    xs = ThreeVector(x,y,z)

    # Explicit array slicing, no other array reads occur
    Uxyz = U[xi,yi,zi]

    if φ > max_boundary_width(op) + 1  # fast branch

        Ux,Uy,Uz = slice_inner_array(op,U,Uxyz,params,inds)

        ∂tUxyz   = ∂tU_fast(op,model,gauge,Ux,Uy,Uz,Uxyz,params,xs,t,inds)

        Uf[xi,yi,zi] = ∂tUxyz

    elseif φ > 0  # slow branch

        int_data = find_boundary(op,Φ,φ,inds,params)

        Ux,Uy,Uz = slice_inner_array(op,U,Uxyz,params,int_data,inds)

        ∂tUxyz   = ∂tU_slow(op,model,gauge,ic,Ux,Uy,Uz,Uxyz,params,int_data,xs,t,inds,Ubar)

        Uf[xi,yi,zi] = ∂tUxyz

    else  # inside the excision boundary (φ≤0, static or moving): feed a
          # time-derivative as the ordinary RHS every stage, exactly like
          # ∂tU_fast/∂tU_slow compute a genuine derivative for their
          # branches -- this integrates the interior forcing through the
          # same recursion used everywhere else, preserving the scheme's
          # real order (unlike resetting the *state* every stage; see
          # excise_state_reset!). This alone would let small numerical
          # drift accumulate and gives no correct value to a point freshly
          # covered by the excision boundary; excise_state_reset! (once per
          # timestep, not here) handles both on top of this.

        inner_excised_rate!(interior_fill(ic),op,ic,Uf,Φ,φ,params,inds,t,O34,centers)

    end

    return

end

"""
    inner_rhs_no_excision_update!(op, model, gauge, Us, params, t)

RHS update for an inner cube with no embedded excision boundary. This is a
separate kernel so ordinary scattering evolutions do not construct/read the
level set or compile analytic excision injection into every grid point.
"""
@parallel_indices (xi,yi,zi) function inner_rhs_no_excision_update!(op,model,gauge,Us,params,t)

    U = Us[1]
    Uf = Us[end]
    inds = (xi,yi,zi)

    @unpack h,l = params
    x,y,z = coord(inds,h,l)
    xs = ThreeVector(x,y,z)
    Uxyz = U[inds...]
    Ux,Uy,Uz = slice_inner_array(op,U,Uxyz,params,inds)

    Uf[inds...] = ∂tU_fast(op,model,gauge,Ux,Uy,Uz,Uxyz,params,xs,t,inds)
    return
end

# Controlled fill error for the PERTURB_FILL diagnostic: relative size
# PERTURB_AMP at the ladder's coarsest spacing (l/63), shrinking as h^PERTURB_P,
# modulated smoothly in space so it is neither a constant offset nor noise.
# `ψ_scale` is the Lienard-Wiechert field's own amplitude in this domain.
Base.@propagate_inbounds @inline function _fill_perturbation(h,l,x,y,z,inds)
    ψ_scale = Data.Number(2//100)
    h0 = l/63
    amp = Data.Number(PERTURB_AMP)*ψ_scale*(h/h0)^PERTURB_P
    g = if PERTURB_ROUGH
        # Maximally grid-scale: alternates every cell, so the error field has no
        # smooth component at all while keeping the same amplitude and order.
        isodd(inds[1]+inds[2]+inds[3]) ? one(Data.Number) : -one(Data.Number)
    else
        cos(x/20)*cos(y/20)*cos(z/20)
    end
    return StateVector(amp*g, amp*g, amp*g, amp*g, amp*g)
end

# Excised-interior *rate*, dispatched on the IC's fill strategy -- the ∂t
# counterpart of excised_state below, and the replacement for the
# analytic ∂tfU.
#
# ExactInterior: the IC's analytic time derivative, as before.
Base.@propagate_inbounds @inline function excised_rate(::ExactInterior,op,ic,Uf,Φ,φ,params,inds,t,O34,centers)
    @unpack h, l = params
    x,y,z = coord(inds,h,l)
    return ∂tfU(ic, @Vec [t,x,y,z])
end


# Write (or deliberately do not write) the excised rate from inside
# inner_rhs_update!.
#
# ExactInterior evaluates a closed-form function of position and time, so it
# is safe to do in place, in the same pass as every other point.
Base.@propagate_inbounds @inline function inner_excised_rate!(f::ExactInterior,op,ic,Uf,Φ,φ,params,inds,t,O34,centers)
    Uf[inds...] = excised_rate(f,op,ic,Uf,Φ,φ,params,inds,t,O34,centers)
    return
end


# ShellInterior writes nothing here either, for a DIFFERENT reason worth
# stating: its rate comes from `Os3[end]`, and at this point in the stage the
# shell's own RHS has not run -- its bulk, its twelve seams, its inner absorber
# and its outer interface SAT all land later. Filling here would hand the band
# the PREVIOUS stage's shell rate, which is a plausible-looking answer and a
# wrong one. `excise_rate_fill!`, launched after the shell block, is the only
# correct place.
#
# (`O34` is threaded through this kernel although no branch here reads it: the
# ExactInterior path shares one `excised_rate` with the deferred pass, and one
# unused argument is cheaper than two sources of truth for the interior rate.
# When the shell is off it is the 1-deep placeholder, never indexed.)
Base.@propagate_inbounds @inline function inner_excised_rate!(::ShellInterior,op,ic,Uf,Φ,φ,params,inds,t,O34,centers)
    return
end

"""
    excise_rate_fill!(op, ic, Us, Φ, params, t)

Second pass filling `Uf` inside the excision boundary from the body-fitted
shell, run immediately after `inner_rhs_update!` in `total_rhs_update!` and
only for an IC whose `interior_fill` is `ShellInterior`.

Race-free by construction: it reads the SHELL's registers and writes only
`φ ≤ 0` cells of the Cartesian band, so the two arrays are disjoint. The
retired extrapolated fill needed a support argument here because it read
neighbouring band cells this same kernel was producing; the shell fill does
not.
"""
@parallel_indices (xi,yi,zi) function excise_rate_fill!(op,ic,Us,Φ,params,t,O34,centers)

    φ = Φ[xi,yi,zi]

    if φ <= 0

        Uf = Us[end]

        Uf[xi,yi,zi] = excised_rate(interior_fill(ic),op,ic,Uf,Φ,φ,params,(xi,yi,zi),t,O34,centers)

    end

    return

end

# Excised-interior state, dispatched on the IC's fill strategy.
#
# ExactInterior reproduces the original behaviour exactly: the IC's analytic
# continuation everywhere inside.
Base.@propagate_inbounds @inline function excised_state(::ExactInterior,op,ic,U,Φ,φ,params,inds,t,O34,centers)
    @unpack h, l = params
    x,y,z = coord(inds,h,l)
    return fU(ic, @Vec [t,x,y,z])
end

#
# The support cells are guaranteed to lie outside the surface, which is what
# makes reading `U` here race-free against this kernel's own writes (it only
# writes `φ ≤ 0`): with `|∇φ| = 1` the worst case is a normal along the cube
# diagonal, whose largest axial component is 1/√3 ≈ 0.577 > |αmin| = 1/2, so
# one step along the chosen axis already clears φ = 0. Surface curvature eats
# into that margin at ~1/(2R) per cell, which is why `r_exc/h` carries a setup
# assert rather than being assumed -- see extrapolation_safety_checks.

# ShellInterior: transfer (iii). The band inside the cut surface takes its
# value -- and, separately, its RATE -- from shell 3's own volume solution by
# local tensor interpolation.
#
# ⚠ **THE STATE AND THE RATE ARE SCHEDULED DIFFERENTLY, AND THAT IS NOT A
# DETAIL.** The rate is filled EVERY STAGE (excise_rate_fill!, after the shell
# block); the state ONCE PER TIMESTEP at the true physical start-of-step
# (excise_state_reset!, from src/rk/abstract.jl). Resetting the STATE every
# stage overwrites low-storage RK's S1 register mid-recursion, and this project
# measured what that costs: DP31 at read floor 0 went from 2.35 to 1.39 -- about
# an order -- with per-stage extension on. The exact-interior path that
# converges at 3.18 does NOT do it, and ShellInterior reproducing that
# convergence depends on reproducing its scheduling, not merely its accuracy.
#
# Race-freedom is inherited rather than argued afresh: this reads only `O34`
# (shell 3) and writes only the Cartesian band, two disjoint arrays, so unlike
# the extrapolated fill it never reads a value another thread is writing.
#
# ⚠ **THE DEEP INTERIOR MUST BE EXCLUDED, and it is not optional here the way
# it is for the extrapolated fill.** `excise_state_reset!` visits EVERY cell
# with `φ <= 0`, right down to the centre of the body -- and those cells are
# not merely outside the fill band, they are outside SHELL 3 ALTOGETHER
# (`r < R3_in`). `inner_shell_interp` would clamp its window and extrapolate
# far past the data, and the result would be large rather than merely
# inaccurate. Cutting at `fill_floor(op)` is the same rule `ExtrapolatedInterior`
# uses and rests on the same argument: a deeper cell is neither read as stencil
# support nor revealed by the surface within one timestep, so its value is
# unobservable. `inner_shell_safety_checks` asserts the shell is thick enough
# to contain everything above that floor.
Base.@propagate_inbounds @inline function excised_state(::ShellInterior,op,ic,U,Φ,φ,params,inds,t,O34,centers)
    @unpack h, l = params
    x,y,z = coord(inds,h,l)
    O, c = fill_shell(params,x,y,z,O34,centers)
    # FILL THE WHOLE SHELL-COVERED INTERIOR, down to `R3_in`.
    #
    # ⚠ This replaces `fill_floor(op)` = -1/2 cell, which `ShellInterior`
    # INHERITED from `ExtrapolatedInterior` without re-deriving it. That floor
    # was the second of two defects behind the binary's convergence floor:
    # measured, `exact/exact` -- perfectly exact state AND rate, no shell and no
    # interpolation -- still floored at order 0.662 with the deep region zeroed,
    # and became BIT-IDENTICAL to `ExactInterior` (order 2.906, all five rungs)
    # once it was filled. Those cells ARE read; the extrapolated path's
    # "neither read nor revealed" argument does not carry over to this one.
    #
    # The cut is GEOMETRIC, not a cell count, because the real limit is where
    # the shell HAS data: inside `R3_in` the interpolation window clamps and
    # extrapolates past its own nodes. A depth in cells would have to be
    # re-derived per operator and re-checked against the shell's thickness at
    # the coarsest rung, where the margin is zero (4 cells at n=81 against
    # `max_boundary_width(DP52) = 4`).
    #
    # It also RETIRES the fill's CFL constraint. A layer only `|alpha_min|` deep
    # needs `v_boundary*CFL <= |alpha_min|` so a revealed cell is never one the
    # fill skipped; covering everything the shell covers means a revealed cell
    # always carries data at any surface speed. What is left is a stability
    # limit, not a kinematic one.
    #
    # Cost measured, not assumed: the annulus is ~26.3k cells at n=161 against
    # the cube's 4.17M, i.e. 0.63%.
    (x-c[1])^2 + (y-c[2])^2 + (z-c[3])^2 < params.R3_in^2 && return zero(eltype(O))
    return inner_shell_interp(O,params,x,y,z,c,Val(fill_degree(op)))
end

Base.@propagate_inbounds @inline function excised_rate(::ShellInterior,op,ic,Uf,Φ,φ,params,inds,t,O34,centers)
    @unpack h, l = params
    x,y,z = coord(inds,h,l)
    # THE CO-MOVING -> CARTESIAN TRANSFORM. The fill is a time-dependent
    # operator `U_fill(t,x) = I[O(t)](ξ)` with `ξ = x - c(t)`, so the rate the
    # band needs is its TOTAL time derivative at fixed `x`:
    #
    #     ∂t U_fill|_x  =  I[∂t O](ξ)  -  v·∇_x I[O](ξ)
    #
    # The first term is what the shell's rate register holds; the second is
    # chain rule on the moving map and was missing. Measured without it, the
    # binary floored at order 0.90 against `:iface`'s 2.91.
    #
    # The correction differentiates the STATE interpolant -- the derivative of
    # exactly what `excised_state` writes -- which is what makes the two fills
    # a consistent pair. `Λi`'s column `b` is `∇ξ^b` in Cartesian components,
    # and the `1/h` converts to the interpolant's own index units.
    bundle, c = fill_shell(params,x,y,z,O34,centers)
    Orate, Ostate, Λi3, vb = bundle
    # Same geometric cut as the state fill; see its note.
    (x-c[1])^2 + (y-c[2])^2 + (z-c[3])^2 < params.R3_in^2 && return zero(eltype(Orate))
    rate = inner_shell_interp(Orate,params,x,y,z,c,Val(fill_degree(op)))
    iszero(vb[1]) && iszero(vb[2]) && iszero(vb[3]) && return rate
    g = inner_shell_interp(Λi3,params,x,y,z,c,Val(fill_degree(op)))
    wu = @Vec [(vb[1]*g[1]+vb[2]*g[2]+vb[3]*g[3])/h,
               (vb[1]*g[4]+vb[2]*g[5]+vb[3]*g[6])/h,
               (vb[1]*g[7]+vb[2]*g[8]+vb[3]*g[9])/h]
    return rate - inner_shell_interp_dir(Ostate,params,x,y,z,c,wu,Val(fill_degree(op)))
end


"""
    fill_shell(params, x, y, z, O34, centers) -> (O, center)

Which of the two body-fitted shells a band cell is filled from, and that
shell's centre.

`O34` and `centers` are always 2-tuples, so this changes no ARITY and no
kernel-argument count; with one body both entries are shell 3 and the early
return takes it without touching the distances.

The choice is the same nearest-centre partition `nearest_body` and
`mortar_donor_slot` use, and it MUST be: a band cell whose donor came from body
1 but whose volume fill came from body 2's shell would be inconsistent at the
surface, with nothing out of range to show it.

Both branches read an identically-shaped window from identically-typed arrays,
so this is a coherent data branch and not a varying read footprint
(src/backend.jl rule 6). It is coherent in practice too: the two bodies'
neighbourhoods are contiguous and separated by the clearance condition.
"""
Base.@propagate_inbounds @inline function fill_shell(params,x,y,z,O34,centers)
    params.n_shells < 2 && return (O34[1], centers[1])
    c1, c2 = centers
    r1 = (x-c1[1])^2 + (y-c1[2])^2 + (z-c1[3])^2
    r2 = (x-c2[1])^2 + (y-c2[2])^2 + (z-c2[3])^2
    return r1 <= r2 ? (O34[1], c1) : (O34[2], c2)
end

# Layer fill shared by the state and rate paths -- one switch point, so the two
# can never drift apart.
#
# Every component is extrapolated independently, which does not respect the
# first-order reduction's own constraint `ψᵢ = ∂ᵢψ`. That is deliberate and
# measured, not an oversight: taking `ψᵢ` from the derivative of the ψ
# extrapolant makes it consistent but only O(h) accurate (`[2,-1]` is linear),
# and `ψᵢ` is read straight into `∂tΨ` through `Div(op,vx,vy,vz,…)` -- that
# trade cost a factor 2.25 in the solution error. Sharpening `ψᵢ` a rung
# instead bought only 7% at the finest resolution.
#
# Neither helps because the residual error floor is not an extrapolation defect
# at all: it comes from `E` reconfiguring every RK stage while the layer state
# is only re-extended once per timestep (E17, same notes).
"""
    excise_state_reset!(op, Us, Φ, ic, params, t)

Refreshes the state inside the excision boundary (φ≤0) -- from the IC's exact
`fU` under `ExactInterior`, or from the body-fitted shell's own volume
solution under `ShellInterior` (`interior_fill(ic)`). Called exactly once per
timestep, at the true physical start-of-step time, from `rk/abstract.jl`'s
`time_step!` variants (right alongside `rk3s_init!`/`rk2s_init!`) -- never
once per stage.

This is layered on top of, not instead of, `inner_rhs_update!`'s continuous
`∂tfU` derivative feeding every stage: the continuous feeding is what
preserves the scheme's real order (a state reset every stage would
collapse it to first order, since low-storage RK's S1 register isn't
meant to be overwritten mid-recursion); this once-per-timestep reset only
corrects numerical drift and gives a point freshly covered by the excision
boundary a valid starting value, at the one moment (start of timestep,
before any stage has touched the registers) doing so is safe.
"""
@parallel_indices (xi,yi,zi) function excise_state_reset!(op,Us,Φ,ic,params,t,O34,centers)

    φ = Φ[xi,yi,zi]

    if φ <= 0

        U = Us[1]

        new = excised_state(interior_fill(ic),op,ic,U,Φ,φ,params,(xi,yi,zi),t,O34,centers)
        # Under-relax only the maintained layer; a cell arriving from the deep
        # region has no meaningful previous value to blend with, and the deep
        # region is never read anyway (E23).
        if FILL_RELAX == 1 || φ < fill_floor(op)
            U[xi,yi,zi] = new
        else
            θ = Data.Number(FILL_RELAX)
            U[xi,yi,zi] = (one(θ)-θ)*U[xi,yi,zi] + θ*new
        end

    end

    return

end

"""
    outer_rhs_update!(op, gauge, Λ, Os, Λi, SqrtDetMetric, params, radial_extent, angular_extent, t)

RHS update for every point in the outer cubed-sphere shell (curvilinear
interior, no boundary handling -- that's `outer_boundary_update!`'s job).
"""
@parallel_indices (linear_index) function outer_rhs_update!(op,gauge,Λ,Os,Λi,SqrtDetMetric,params,radial_extent,angular_extent,t)

    O  = Os[1]
    Of = Os[end]

    inds = Tuple(CartesianIndices(O)[linear_index])
    block,ri,pi,qi = inds

    Oxyz = O[block,ri,pi,qi]
    Λixyz = Λi[block,ri,pi,qi]
    SqrtDetMetricxyz = SqrtDetMetric[block,ri,pi,qi]

    Or, Op, Oq = slice_outer_array(op,O,Oxyz,params,radial_extent,angular_extent,inds)

    # ∂tO takes the raw Λi/SqrtDetMetric arrays plus this center-point read
    # of each -- it converts Λixyz to a genuine ThreeTensor itself (its
    # @einsum indexes it as a 2-index tensor; the stored Λixyz is a flat
    # SVector, see outer_geometry(), src/types.jl, for why) and passes the
    # raw arrays down to BDivAndDivDiss, which slices its own per-axis
    # stencil window right before consuming it (see its own comment,
    # operators/abstract.jl).
    ∂tOxyz = ∂tO(op,gauge,Λ,Or,Op,Oq,Oxyz,Λi,Λixyz,SqrtDetMetric,SqrtDetMetricxyz,params,radial_extent,angular_extent,t,inds)

    Of[inds...] = ∂tOxyz

    return

end

# ---------------------------------------------------------------------------
# Co-moving shell (v2): the body-fitted shell translates rigidly with its body.
#
# The shell's logical grid is attached to the body, so the stored field is
# u(X(ξ) + c(t), t) and
#
#     ∂ũ/∂t|_ξ = ∂u/∂t|_x + ċ·∇u = RHS_physical + v·∇u
#
# i.e. the physical RHS gains `+v·∇u` on EVERY component, with the SAME `v`.
# Using one velocity for all five is what keeps the first-order reduction's
# constraint ψᵢ = ∂ᵢψ intact under motion: differentiating the advected ψ gives
# exactly the advected ψᵢ. A per-component velocity would break it silently.
#
# ⚠ THE SHELL'S GEOMETRY IS NOT REBUILT, and that is not an approximation.
# `inner_shell_face_point` adds `center` purely additively, so ∂x/∂ξ -- and with
# it Λ, Λi and SqrtDetMetric -- is INDEPENDENT of the centre. A rigidly
# translating shell has a constant metric; only its base point moves. This is
# what makes a moving shell cheap, and it would stop being true the moment the
# shell rotated or deformed.
#
# WHY A SEPARATE KERNEL rather than a `vadv` argument on `outer_rhs_update!`:
# the term needs four extra `BGrad` evaluations, and shells 1 and 2 are the big
# ones (6·nr·n² reaches millions of points) where `vadv` is identically zero.
# Paying twelve extra stencil reads there to compute a guaranteed zero would
# slow every existing run. Additive launch, no shared path, no cost to what
# already works -- the same reasoning as the inner-shell block.

"""
    shell_shift_state(U, v)

The co-moving shell's SHIFTED-FLUX state `W = (φ, ψ_i − v_i Π, Π − v·ψ⃗)`.

The grid velocity of a body-fitted shell is a SHIFT: `x = ξ + c(t)` gives
`ds² = −dt² + δ_ij(dξ^i + v^i dt)(dξ^j + v^j dt)`, i.e. `α = 1`, `γ_ij = δ_ij`,
`β^i = v^i`. The shifted wave system (Dailey, *IBVP*, Eqs 1–3) puts the shift
INSIDE the flux:

    ∂t φ   = β^i ψ_i − α Π
    ∂t ψ_i + ∂_i( α Π − β^j ψ_j ) = 0
    ∂t Π   + ∇̄_i( α ψ^i − β^i Π ) = 0

⚠ This is NOT the same as adding `+v·∇U` to each component, which is what this
function replaced. For `ψ_i` the flux form gives `∂_i(v^j ψ_j)` where the
advective form gives `v^j ∂_j ψ_i`; the two differ by `v^j(∂_iψ_j − ∂_jψ_i)`,
the CURL CONSTRAINT. That is zero analytically and on exact data -- so the
advective form passed every consistency test, converging at the closure order
-- but nonzero discretely, leaving a constraint-violating mode free to grow.
Measured on the isolated shell at |v|=0.75: the advective form reached a
relative error of 2.1e+3 by t=80 while the flux form holds 1.0e-3, the static
shell's own level.

Evaluating the STOCK selectors `ψu`/`vs`/`vp`/`vq` on `W` reproduces the
shifted fluxes exactly (verified to 1.1e-15 against a direct implementation,
on a deliberately constraint-violating state), which is why this costs one
register and no change to any selector, signature or kernel argument type.
"""
Base.@propagate_inbounds @inline function shell_shift_state(U::StateVector, v)
    StateVector(U.ψ,
                U.ψx - v[1]*U.Ψ, U.ψy - v[2]*U.Ψ, U.ψz - v[3]*U.Ψ,
                U.Ψ - (v[1]*U.ψx + v[2]*U.ψy + v[3]*U.ψz))
end

@parallel_indices (linear_index) function shell_shift_update!(Os,Ws,vadv)
    O = Os[1]
    inds = Tuple(CartesianIndices(O)[linear_index])
    Ws[inds...] = shell_shift_state(O[inds...],vadv)
    return
end

"""
    ∂tO_shift(...)

`∂tO` for the co-moving shell. Identical in structure -- the flux terms read
the shifted state `W` (see `shell_shift_state`) while the pointwise terms and
the dissipation read the original `U`, so at `v = 0` (`W ≡ U`) this reduces to
`∂tO` expression for expression.
"""
Base.@propagate_inbounds @inline function ∂tO_shift(op,gauge,Λ,Wr,Wp,Wq,Or,Op,Oq,Oxyz,Wxyz,
        Λi,Λixyz,SqrtDetMetric,SqrtDetMetricxyz,params,radial_extent,angular_extent,t,inds)

    @unpack m = params
    ψ = Oxyz.ψ
    Λi_center = ThreeTensor(Tuple(Λixyz))

    # ∂t φ = β^i ψ_i − α Π, which is exactly the ψ_i flux scalar at this point.
    ∂tψ = -Wxyz.Ψ

    (Dsψ,Dpψ,Dqψ) = BGrad(op,fψ,Wr,Wp,Wq,params,radial_extent,angular_extent,inds)
    (∂tψs,∂tψp,∂tψq) = BGrad(op,ψu,Wr,Wp,Wq,params,radial_extent,angular_extent,inds)

    # The node's SETUP position: its distance to its own body is invariant
    # under the shell's rigid translation (`damp_scale_shell`).
    x0 = Λ[inds...].x
    ∂tψi = shell_gradient_rate(Λi_center,∂tψs,∂tψp,∂tψq,Dsψ,Dpψ,Dqψ,
                               Oxyz.ψx,Oxyz.ψy,Oxyz.ψz,
                               params.con_damp*damp_scale_shell(params.damp_peak,params,x0))

    Div_phys = BDiv(op,vs,vp,vq,Wr,Wp,Wq,Λi,Λixyz,SqrtDetMetric,SqrtDetMetricxyz,
                    params,radial_extent,angular_extent,inds)
    ∂tΨ = -Div_phys + m^2*ψ

    ∂tO = StateVector(∂tψ,∂tψi...,∂tΨ)
    # Dissipation is a stabiliser on the EVOLVED variables, so it reads the
    # original state, not the flux-transformed one.
    ∂tO += diss_select(params).*BDissipation(op,Or,Op,Oq,Λi_center,params,radial_extent,angular_extent,inds)
    # Gauge-constraint damping γ0 n_ν C, as in ∂tO and the cube: the state is in
    # INERTIAL-basis components (only the coordinates co-move), the slices are
    # t' = t, so n_ν = (-1,0,0,0) and C is the flat expression of the ORIGINAL
    # state -- the shift lives in n^μ, which the shifted fluxes already carry.
    ∂tO = add_gauge_source(gauge,∂tO,Oxyz,Λ,inds,t,damp_scale_shell(params.gauge_damp_peak,params,x0))
    return ∂tO
end

@parallel_indices (linear_index) function outer_rhs_update_moving!(op,gauge,Λ,Os,Ws,Λi,SqrtDetMetric,
        params,radial_extent,angular_extent,t)

    O  = Os[1]
    Of = Os[end]

    inds = Tuple(CartesianIndices(O)[linear_index])
    block,ri,pi,qi = inds

    Oxyz  = O[block,ri,pi,qi]
    Wxyz  = Ws[block,ri,pi,qi]
    Λixyz = Λi[block,ri,pi,qi]
    SqrtDetMetricxyz = SqrtDetMetric[block,ri,pi,qi]

    # Two stencil windows: the flux terms read the SHIFTED state, the
    # dissipation reads the original. `Ws` is filled by shell_shift_update!
    # earlier in the same stage, so it is never mid-write here.
    Or, Op, Oq = slice_outer_array(op,O,Oxyz,params,radial_extent,angular_extent,inds)
    Wr, Wp, Wq = slice_outer_array(op,Ws,Wxyz,params,radial_extent,angular_extent,inds)

    Of[inds...] = ∂tO_shift(op,gauge,Λ,Wr,Wp,Wq,Or,Op,Oq,Oxyz,Wxyz,Λi,Λixyz,
                            SqrtDetMetric,SqrtDetMetricxyz,
                            params,radial_extent,angular_extent,t,inds)

    return

end

"""Pointwise shell-2 update for the stationary hyperboloidal system."""
@parallel_indices (linear_index) function hyperboloidal_rhs_update!(op,system,Os,Λi,SqrtDetMetric,C,params,t)

    @unpack nr2, n = params
    H = Os[1]
    Hf = Os[end]
    inds = Tuple(CartesianIndices(H)[linear_index])
    block,ri,pi,qi = inds

    Hxyz = H[inds...]
    Cxyz = C[ri]
    Λixyz = Λi[inds...]
    Sxyz = SqrtDetMetric[inds...]
    Hr,Hp,Hq = slice_outer_array(op,H,Hxyz,params,nr2,n,inds)

    Hf[inds...] = ∂tH(op,Hr,Hp,Hq,Hxyz,C,Cxyz,Λi,Λixyz,
                           SqrtDetMetric,Sxyz,params,nr2,n,t,inds,system)
    return
end

"""Pointwise shell-1 bulk update for an embedded stationary layer."""
@parallel_indices (linear_index) function embedded_hyperboloidal_rhs_update!(
        op,system,Os,Λ,Λi,SqrtDetMetric,C,N,params,t)

    @unpack nr, n = params
    H = Os[1]
    Hf = Os[end]
    inds = Tuple(CartesianIndices(H)[linear_index])

    Hxyz = H[inds...]
    Cxyz = C[inds...]
    Nxyz = N[inds...]
    Λixyz = Λi[inds...]
    Sxyz = SqrtDetMetric[inds...]
    Hr,Hp,Hq = slice_outer_array(op,H,Hxyz,params,nr,n,inds)
    x = Λ[inds...].x
    rho = inds[2] == nr ? params.Rscri : sqrt(x[1]^2+x[2]^2+x[3]^2)

    Hf[inds...] = ∂tH_pointwise(
        op,Hr,Hp,Hq,Hxyz,C,Cxyz,N,Nxyz,Λi,Λixyz,
        SqrtDetMetric,Sxyz,params,nr,n,t,inds,system,rho)
    return
end

"""Evaluate the layer bulk RHS and all 12 angular patch SATs."""
@inline function hyperboloidal_layer_rhs_update!(op,Os,Λgeom,params,t,system=ScalarLayerSystem())
    @parallel (1:length(Os[1])) hyperboloidal_rhs_update!(op,system,Os,Λgeom.Λi,Λgeom.SqrtDetMetric,Λgeom.Hyper,params,t)
    for face_index in 1:12
        launch_hyperboloidal_outer_face_sync!(op,Os,Λgeom.Λi,Λgeom.Hyper,params,face_index)
    end
    return
end

"""
    outer_boundary_update!(op, ic, Os, Λ, params, radial_extent, t, block)

Adds the outer (radial) SAT boundary term to the given `block`'s
already-computed interior RHS at `ri=radial_extent`. This is shell 1's
outer ring when the second shell is disabled and shell 2's outer ring for a
legacy finite-radius Cauchy buffer.
"""
@parallel_indices (pi,qi) function outer_boundary_update!(op,ic,Os,Λ,params,radial_extent,t,block)

    @unpack h, l = params

    O  = Os[1]
    Of = Os[end]

    inds = (block,radial_extent,pi,qi)

    ∂tOxyz = Of[inds...]
    Oxyz = O[inds...]
    Λxyz = Λ[inds...]
    xi = Λxyz.x

    # SAT_out is always the physical (radial) outer boundary -- resolve the
    # radial axis's operator here rather than inside SAT_out itself. Λxyz.Xs
    # (∂(x,y,z)/∂s, already computed once at setup in outer_Jacobian) is the
    # local radial-stretching Jacobian SAT_out needs to keep its penalty
    # strength physically correct on this non-uniformly-stretched shell.
    ∂tOxyz += SAT_out(axis_op(op, Val(:radial)),ic,Oxyz,xi,Λxyz.Xs,params,xi,t)

    Of[inds...] = ∂tOxyz

    return

end

"""
    inner_boundary_update!(op, ic, Os, Λ, params, t, block, xoff, vb, angular_extent)

Adds shell 3's INNER radial SAT to the already-computed interior RHS at
`ri=1` -- the physical boundary where the excised body sits.

Mirrors `outer_boundary_update!` in shape but not in substance: see
`SAT_inner`'s docstring (src/core/boundary.jl) for the two things that path
does which are wrong here, and for why the covector is built with `side=-1`.
"""
@parallel_indices (pi,qi) function inner_boundary_update!(op,ic,Os,Λ,params,t,block,xoff,vb,
                                                          angular_extent)

    O  = Os[1]
    Of = Os[end]

    inds = (block,1,pi,qi)

    ∂tOxyz = Of[inds...]
    Oxyz   = O[inds...]
    Λxyz   = Λ[inds...]
    # ⚠ THE STORED POSITION IS THE SETUP POSITION. Λ is built once, at t=0, and
    # is never rebuilt -- correct for the Jacobian columns, which are
    # translation-invariant, but WRONG for the base point once the body moves.
    # `xoff = c(t) - c(0)` restores it. Without this the exact boundary data
    # would be sampled where the shell USED to be: a silent O(|c(t)-c(0)|)
    # error that grows over an orbit and looks like a plain accuracy problem.
    xi     = Λxyz.x + xoff

    # side=-1: at ri=1 the direction out of the DOMAIN is decreasing r.
    cov = interface_boundary_covector(Λxyz,Val(:radial),-1)

    # ── THE TRANSVERSE FAMILY'S DATA: THE ANGULAR PART OF ∇φ ─────────────
    # Where c⊥ = −s·v is negative the transverse family is incoming and needs
    # data; `SAT_inner` builds it from the derivative constraint C_i = ∂_iφ − ψ_i,
    # which needs ∇φ here. ONLY the two angular derivatives are taken: the
    # condition uses P(C) and P(∇r) = 0 identically, so the radial term would
    # cancel anyway -- see SAT_inner's derivation. That is deliberate, and it is
    # what keeps a one-sided radial stencil out of the boundary condition.
    #
    # ⚠ NO TRANSVERSE DATA IS COMPUTED HERE ANY MORE. `SAT_inner` used to
    # take the angular part of grad(phi) so it could impose the U-perp family at
    # this PHYSICAL surface; that condition is retired (1-5% data error at
    # production `na3`, carried at weight eps ~ 1/h). With it goes two angular slices, two 1-D
    # derivatives and two covector evaluations per surface point per stage.
    ∂tOxyz += SAT_inner(axis_op(op,Val(:radial)),ic,Oxyz,cov,params,xi,t,vb)

    Of[inds...] = ∂tOxyz

    return

end

"""
    shell_outer_exact_update!(op, ic, Os, Λ, params, t, block)

Exact-data SAT at shell 3's OUTER radial surface (ri=nr3), the counterpart of
`inner_boundary_update!` at ri=1.

Reuses `SAT_inner` unchanged: that function takes the boundary covector, which
already carries the outward direction, so `side=+1` is the only difference. The
name says "inner" because of where it was first needed, not because of anything
in its algebra.

This exists to make the shell well-posed WITHOUT the interface, so the co-moving
advection term can be evolved and its convergence measured before the mortar's
per-step rebuild exists. It is not part of the coupled method.
"""
@parallel_indices (pi,qi) function shell_outer_exact_update!(op,ic,Os,Λ,params,t,block,xoff,vb)

    O  = Os[1]
    Of = Os[end]

    inds = (block,params.nr3,pi,qi)

    ∂tOxyz = Of[inds...]
    Oxyz   = O[inds...]
    Λxyz   = Λ[inds...]
    xi     = Λxyz.x + xoff   # see inner_boundary_update! for why

    # side=+1: at ri=nr3 the direction out of the DOMAIN is increasing r.
    cov = interface_boundary_covector(Λxyz,Val(:radial),+1)

    ∂tOxyz += SAT_inner(axis_op(op,Val(:radial)),ic,Oxyz,cov,params,xi,t,vb)

    Of[inds...] = ∂tOxyz

    return

end

# ---------------------------------------------------------------------------
# The crossing gather (Cartesian side -> mortar row space)
# ---------------------------------------------------------------------------
#
# One thread per crossing, not per band point. The band carries ~3 rows per
# crossing and every one of them reconstructs the same boundary value, so a
# band-anchored kernel would have three threads racing for one slot: the
# values agree only to roundoff, the winner is not reproducible, and the
# bit-identical state-hash gate would go red for a reason with no physics in
# it. `mortar_index_map` names ONE row per crossing at setup, and this kernel
# simply visits them.
#
# Three launches rather than one branching kernel: the slice direction is a
# `Val` resolved inside `_slice_axis_sid`'s `@generated` body, so each launch
# has a single fixed read footprint -- the rule in src/backend.jl. A runtime
# axis would vary the read shape per thread, which is the exact construct that
# segfaulted LLVM's LazyCallGraph before (see src/domain/connections.jl).

Base.@propagate_inbounds @inline function _gather_crossing(op, U, ai, aj, ak, asid, aal, k, ::Val{axis}) where axis
    xi, yi, zi = Int(ai[k]), Int(aj[k]), Int(ak[k])
    inds  = (xi, yi, zi)
    Us    = _slice_axis_sid(op, U, U[xi,yi,zi], Int(asid[k]), inds, Val(axis))
    return boundary_state(op, Us, aal[k], Int(asid[k]))
end

for (name, ax) in ((:crossing_gather_x!, 1), (:crossing_gather_y!, 2), (:crossing_gather_z!, 3))
    @eval @parallel_indices (k,) function $name(op, U, F, ai, aj, ak, asid, aal, arow)
        @inbounds F[arow[k]] = _gather_crossing(op, U, ai, aj, ak, asid, aal, k, Val($ax))
        return
    end
end

"""
    launch_crossing_gather!(op, U, F, m)

Fill the mortar's dense A-side row vector `F` from the Cartesian state `U`,
one launch per axis family. `m` is a `MortarIndexMap` whose anchor arrays have
already been moved to the compute backend.
"""
@inline function launch_crossing_gather!(op, U, F, g)
    @parallel (1:length(g.row[1])) crossing_gather_x!(
        axis_op(op,Val(:x)), U, F, g.i[1], g.j[1], g.k[1], g.sid[1], g.alpha[1], g.row[1])
    @parallel (1:length(g.row[2])) crossing_gather_y!(
        axis_op(op,Val(:y)), U, F, g.i[2], g.j[2], g.k[2], g.sid[2], g.alpha[2], g.row[2])
    @parallel (1:length(g.row[3])) crossing_gather_z!(
        axis_op(op,Val(:z)), U, F, g.i[3], g.j[3], g.k[3], g.sid[3], g.alpha[3], g.row[3])
    return F
end

"""
    donor_scatter!(D, F, lin, row)

Write the transferred cut-point states back into one axis family's donor array.

No `Val` and no three variants, unlike the gather: this is a plain permutation
with no slice in it, so the read shape does not depend on the axis. Injective
by construction (`mortar_index_map` asserts it), which is why a scatter is
expressible at all in a codebase with no atomics.
"""
@parallel_indices (k,) function donor_scatter!(D, F, lin, row)
    @inbounds D[lin[k]] = F[row[k]]
    return
end

"""
    shell_launch(na3) -> (nblocks, nthreads)

Explicit launch configuration for the shells' `(na3, na3)` surface kernels.

⚠ **ParallelStencil's own heuristic can exceed the device's 256-thread block
limit.** `compute_nthreads` takes `nthreads_x = min(32, size_x)` and then
`nthreads_y = ceil(nthreads_max / nthreads_x)` -- and that CEIL overshoots
whenever `size_x` does not divide 256. Measured: `na3 = 17` gives (17,16) = 272
and `na3 = 19` gives (19,14) = 266, both of which abort the run with
`Number of threads per block exceeds kernel limit`. It is a launch-shape bug,
not a sizing one: the same geometry runs fine at `na3 = 11`.

Capping `nthreads_x` at 16 keeps the product at 256 for every `na3`, and for
`na3 <= 16` it reproduces the heuristic's own choice exactly, so every existing
configuration launches bit-identically.

The threads backend ignores both arguments (`parallel_call_cpu` forwards to its
range-only form), so this is safe to pass unconditionally.
"""
@inline function shell_launch(na3)
    tx = min(na3, 16)
    ty = min(na3, max(1, 256 ÷ tx))
    return ((cld(na3,tx), cld(na3,ty), 1), (tx, ty, 1))
end

"""
    launch_mortar_transfer!(op_inner, Us, Os3, m, Ubar, params)

Both directions of the non-conforming interface, once per stage, before any
RHS kernel reads a donor.

Ordering, and why it is this and not something cleverer: both gathers read only
the STATE (`Us[1]`, `Os3[1]`), never a rate, so both sides' boundary values are
available at the top of the stage and the two directions can be done back to
back. `F` is reused for both -- `A->B` has consumed it by the time `B->A`
overwrites it -- so the interface costs three buffers, not four.

Measured cost at the production collar geometry: ~0.2% of a stage (nA~2010,
nB=486, harmonic core 81, against the cube's ~177M FMA). There is no
performance reason for anything more elaborate.
"""
@inline function launch_mortar_transfer!(op_inner, Us, Os3, m, Ubar, params)
    @unpack na3 = params

    # A -> B: reconstruct the cube's boundary state at every crossing, then
    # project it onto the shell's ring.
    launch_crossing_gather!(op_inner, Us[1], m.F, m.gather)
    mortar_to_shell!(m.Gd, m.T, m.F)

    # B -> A: the ring's own nodal values back to the crossings.
    for block in 1:6
        nb, nt = shell_launch(na3)
        @parallel (1:na3,1:na3) nb nt ring_gather!(Os3, m.Gs, params, block)
    end
    mortar_to_cuts!(m.F, m.T, m.Gs)
    for a in 1:3
        # `gather.row` is the DEVICE copy; `map.rows` is its host original.
        @parallel (1:length(m.lin[a])) donor_scatter!(Ubar.U[a], m.F, m.lin[a], m.gather.row[a])
    end
    return
end

"""
    ring_gather!(Os, Gs, params, block)

Copy shell 3's OUTER ring (`ri = nr3`) into the mortar's dense row space.

No reconstruction here, unlike the Cartesian side: the ring nodes sit exactly
ON the coordinate surface `r = R3_out`, so the boundary value is the nodal
value. That asymmetry is the whole reason the two sides need a mortar rather
than a shared grid.
"""
@parallel_indices (pi,qi) function ring_gather!(Os, Gs, params, block)
    @unpack nr3, na3 = params
    Gs[mortar_ring_row(block,pi,qi,na3)] = Os[1][block,nr3,pi,qi]
    return
end

"""
    shell_interface_update!(op, Os, Λ, Gd, tau_B, params, block)

Shell 3's OUTER radial SAT at `ri = nr3` -- the non-conforming interface with
the Cartesian cut surface, with the donor `Gd` already transferred through the
mortar.

`SAT_interface` is used UNCHANGED: it already takes an arbitrary donor state
and an arbitrary covector, and already carries the curvilinear lifting. Only
where the donor comes from is new.

**The per-node `tau` rescaling multiplies the returned penalty rather than
`SAT_interface`'s internal `eps`, and the two are identical** -- every
component of that return is proportional to `eps` (`SATPsi = eps*(...)`,
`SATpsi_i = eps*(...)`), so an outside scalar is exactly an inside one. Doing
it outside leaves `SAT_interface` and its four existing call sites untouched,
and adds no second specialization at a launch site.

The rescaling is needed because moment-fitting the ring rule moves `w_B` off
the pairing `SAT_interface`'s boundary term lives in; `tau_ratio_B` is
`w_fit/w_nat`, and it is a CONSISTENCY correction, never a stability one --
adjointness is untouched by any diagonal reweighting, so positivity of the
ratio (asserted at setup) is all that stability needs.
"""
@parallel_indices (pi,qi) function shell_interface_update!(op,Os,Λ,Gd,tau_B,params,block,vb)

    @unpack nr3, na3 = params

    O  = Os[1]
    Of = Os[end]

    inds = (block, nr3, pi, qi)
    row  = mortar_ring_row(block, pi, qi, na3)

    # side=+1: at ri=nr3 the direction out of the shell is increasing r.
    P = Λ[inds...]
    cov = interface_boundary_covector(P,Val(:radial),1)
    γ2 = params.con_damp*damp_scale_shell(params.damp_peak,params,P.x)

    Of[inds...] += tau_B[row]*SAT_interface(axis_op(op,Val(:radial)),
                                            O[inds...],Gd[row],cov,params,vb,γ2)

    return
end

"""
    total_rhs_update!(op, model, ic, Us, shells, Φ, params, t_stage)

Full per-stage RHS evaluation, shared by every RK algorithm's `time_step!`
(`src/rk/abstract.jl`): refreshes the excision level set, updates the inner
cube and outer shell(s) concurrently, applies outer boundary/interface SAT
terms, and syncs the block-to-block faces. `Os2`/`Λgeom2` (the second outer
shell layer, `params.outer_layers`) are always passed -- sized down to a
1-deep placeholder when disabled (never `Union`/`Nothing`) to keep this
signature type-stable either way -- but only touched when the flag is on.

`shells` is a host-only bundle, `(s1=(O=,g=), s2=(O=,g=), ...)`. Arity stops
growing as shells are added -- a third copied the old way would have pushed
this to 13 arguments and `time_step!` to 14. Safe because these bundles were
ALREADY host-only: every kernel launch below takes `Λgeom.Λi` /
`Λgeom.SqrtDetMetric` individually, so no kernel signature changes and the
GPU still sees one specialization per shell. The flat signature is kept
below as a repacking forwarder for external callers.
"""
@inline function total_rhs_update!(op,model,ic,Us,shells,Φ,params,t_stage)

    Os,  Λgeom  = shells.s1.O, shells.s1.g
    Os2, Λgeom2 = shells.s2.O, shells.s2.g
    # The generalized-Lorenz source travels with the initial condition; a
    # concrete isbits value, resolved here on the host (src/backend.jl rule 1).
    gauge = gauge_source(ic)
    layer_equations = layer_system(ic)
    Os3, Λgeom3 = shells.s3.O, shells.s3.g
    # Donor states at the Cartesian cut points, written by the mortar transfer.
    # Zero and unread for every excision BC except
    # InterfaceExcisionBC, which is the only one that consults it.
    #
    # ONE donor set for BOTH bodies, not one each: the array is indexed by
    # crossing slot, and `mortar_donor_slot` gives body 1 slots 1:2 and body 2
    # slots 3:4. Two shells write disjoint slots of the same arrays.
    Ubar        = shells.s3.donor
    # The mortar bundle, or `nothing` when the shell is off. `nothing` is
    # acceptable HERE and nowhere near a kernel: `shells` is a host-only
    # bundle, so this never becomes a kernel argument and the
    # 1-deep-placeholder idiom -- which exists to keep KERNEL argument types
    # fixed -- has nothing to protect. Building a token mortar for the
    # disabled case would mean enumerating a cut set that does not exist.
    mortar      = shells.s3.mortar
    # Both shells' state registers and both bodies' centres, as 2-TUPLES. The
    # interior fill takes them together and picks per band cell (`fill_shell`),
    # so the kernels' argument COUNT is the same whether there are one or two
    # bodies -- with one, both entries are shell 3 and the pick is an early
    # return. Keeping the arity fixed is what lets the second shell be additive
    # rather than another widening of every signature on this path.
    Os4         = shells.s4.O
    # Shell 4's metric, needed by the rate fill's frame transform. One-body
    # runs alias s4 to s3, so this is the same array there.
    Λgeom4     = shells.s4.g
    centers     = (excision_center(t_stage,params,1), excision_center(t_stage,params,2))

    @unpack n, nr, nr2, outer_layers, hyperboloidal_layer,
            embedded_layer, excise, inner_shell, nr3, na3 = params
    op_inner, op_outer = op.inner, op.outer

    # Needed every stage (not just once at setup) now that the excision
    # boundary can move; must complete before inner_rhs_update! reads Φ
    # below (Φ_update! and outer_rhs_update! touch disjoint data and could
    # in principle run concurrently, not done here).
    if excise
        @parallel (1:length(Φ)) Φ_update!(Φ,ic,params,t_stage)

        # Per-stage state extension, for an extrapolated interior only.
        #
        # The layer is not a set of degrees of freedom -- its values are
        # slaved to the active region by `U_L = E(t)·U_A`. The semi-discrete
        # system is therefore `d/dt U_A = F(U_A, E(t)·U_A, t)`, and a
        # method-of-lines stage of *that* system needs `U_L⁽ⁱ⁾ = E(t⁽ⁱ⁾)·U_A⁽ⁱ⁾`
        # at every stage, not once per step. `E` reconfigures whenever `Φ`
        # does -- which is right here, every stage -- so extending only at the
        # step start leaves every later stage evaluating its stencils on a
        # layer state from the previous configuration. That mismatch is the
        # measured error floor :
        # it vanishes at ω=0, where `E` never reconfigures.
        #
        # This is G&vR Algorithm 1's `E⁽ⁱ⁾[ũ⁽ⁱ⁾]`, and `excise_state_reset!`
        # already supplies their `Z⁽ⁱ⁾` too, zeroing below `αmin` in the same
        # pass. Safe before the RHS: it reads only exterior (φ>0) cells and
        # writes only φ≤0, and nothing is mid-write on `Us[1]` here.
    end

    # The non-conforming interface, BOTH directions, before anything reads a
    # donor. It must follow Phi_update!/excise_state_reset! (the cut geometry
    # and the extended state are inputs to the gather) and precede
    # inner_rhs_update! and shell_interface_update! (both consume its output).
    #
    # `mortar === nothing` is the UNCOUPLED shell -- bulk and seams only, no
    # radial coupling, which is a validation configuration. It is unreachable
    # from `solve()`: `inner_shell_safety_checks` asserts `excise` (the
    # interface's other side IS the cut surface) and `solve()` builds a mortar
    # whenever the shell is on. It survives so the seam-energy property can
    # still be measured in isolation, where the radial surfaces contribute
    # nothing; `test_inner_shell_geometry.jl` both uses it and asserts that the
    # public entry point refuses the configuration.
    # ONE TRANSFER PER BODY. Each mortar owns its own body's crossings (slots
    # 1:2 and 3:4 of the shared donor arrays) and its own shell's ring, so the
    # two are independent and neither can overwrite the other. Missing the
    # second is a SILENT failure of exactly the kind `InterfaceExcisionBC`'s
    # assert describes: body 2's donors stay zero, its cut surface imposes a
    # vanishing incoming characteristic, and the run stays stable and bounded
    # while being wrong -- measured as a flat 1.0e-2 against the reference's
    # 1.7e-3, not converging, with body 1 tracking to 0.08% throughout.
    if inner_shell
        for si in 1:params.n_shells
            sh = si == 1 ? shells.s3 : shells.s4
            sh.mortar === nothing && continue
            launch_mortar_transfer!(op_inner,Us,sh.O,sh.mortar,Ubar,params)
        end
        # Overset coupling: the shell -> cube transfer is interpolation at the
        # stage's crossings, for both bodies at once (each crossing picks its
        # shell by the nearest-centre partition). Same place in the stage as
        # the mortar transfer, before any RHS kernel reads a donor.
        params.shell_overlap && launch_overlap_donor_fill!(
            op_inner,Ubar,Φ,(Os3[1],Os4[1]),centers,params,t_stage,excision_geometry(ic))
    end

    # inner_rhs_update! (Us only) and outer_rhs_update! (Os only) touch
    # completely disjoint arrays -- genuinely independent, so run them on
    # separate CUDA streams concurrently. On the CPU backend @overlap is a
    # no-op fallback (runs the same calls sequentially), so this is safe on
    # either backend without a USE_GPU branch.
    if embedded_layer
        if excise
            @overlap begin
                @parallel (1:n,1:n,1:n) inner_rhs_update!(op_inner,model,gauge,ic,Us,Φ,params,t_stage,Ubar,(Os3[1],Os4[1]),centers)
                @parallel (1:length(Os[1])) embedded_hyperboloidal_rhs_update!(
                    op_outer,layer_equations,Os,Λgeom.Λ,Λgeom.Λi,Λgeom.SqrtDetMetric,Λgeom.Hyper,
                    Λgeom.Normal,params,t_stage)
            end
        else
            @overlap begin
                @parallel (1:n,1:n,1:n) inner_rhs_no_excision_update!(op_inner,model,gauge,Us,params,t_stage)
                @parallel (1:length(Os[1])) embedded_hyperboloidal_rhs_update!(
                    op_outer,layer_equations,Os,Λgeom.Λ,Λgeom.Λi,Λgeom.SqrtDetMetric,Λgeom.Hyper,
                    Λgeom.Normal,params,t_stage)
            end
        end
    else
        if excise
            @overlap begin
                @parallel (1:n,1:n,1:n) inner_rhs_update!(op_inner,model,gauge,ic,Us,Φ,params,t_stage,Ubar,(Os3[1],Os4[1]),centers)
                @parallel (1:length(Os[1])) outer_rhs_update!(
                    op_outer,gauge,Λgeom.Λ,Os,Λgeom.Λi,Λgeom.SqrtDetMetric,params,nr,n,t_stage)
            end
        else
            @overlap begin
                @parallel (1:n,1:n,1:n) inner_rhs_no_excision_update!(op_inner,model,gauge,Us,params,t_stage)
                @parallel (1:length(Os[1])) outer_rhs_update!(
                    op_outer,gauge,Λgeom.Λ,Os,Λgeom.Λi,Λgeom.SqrtDetMetric,params,nr,n,t_stage)
            end
        end
    end

    # ⚠ ORDER: the shell block must PRECEDE the interior fill below. Under
    # `ShellInterior` the fill reads `Os3[end]`, so the shell's bulk RHS, its
    # angular seams, its inner absorber and its outer interface SAT must all
    # have landed -- the band has to inherit the shell's TOTAL rate, not a
    # partial one. Moving it here is free: the shell touches only Os3, so it is
    # independent of everything above it.
    # Shell 3: the body-fitted inner shell, evolved in isolation --
    # bulk RHS plus the twelve angular patch seams; the inner radial physical
    # boundary and the outer non-conforming interface come later, so nothing
    # yet couples this to the cube and its solution is meaningless. What it
    # does exercise is the extent-parametric machinery at na3 != n.
    #
    # A SEPARATE top-level block, deliberately NOT folded into the @overlap
    # branch tree above: that tree is already embedded_layer x excise = 4
    # blocks and each is a distinct GPU launch specialization. A run-time
    # branch reaching a launch site segfaulted Julia's LLVM LazyCallGraph once
    # already (connections.jl). Keep the count additive. The lost concurrency
    # is irrelevant -- 6*nr3*na3^2 against n^3.
    #
    # `op_outer` because shell 3 is a curvilinear block like shells 1 and 2,
    # not the embedded Cartesian operator.
    if inner_shell
        # ONE body per iteration, on the HOST, over a tuple whose entries have
        # identical types -- so the GPU sees the same launches it saw with one
        # shell, repeated, and no launch site acquires a runtime branch. The
        # two shells ARE the same geometry at different centres, which is what
        # makes a loop the right shape here and a second code path the wrong
        # one.
        for si in 1:params.n_shells
            sh     = si == 1 ? shells.s3 : shells.s4
            Osh    = sh.O
            Λgeomh = sh.g
            mortarh = sh.mortar
            # This body's centre, and its displacement since solve() built the
            # shell's geometry at t=0. Rigid translation leaves the Jacobian
            # columns alone, so only the base point goes stale and `xoff`
            # restores it wherever a POSITION is read.
            xoff = excision_center(t_stage,params,si) -
                   excision_center(zero(t_stage),params,si)
            # The body's own velocity -- the SHIFT seen by this shell's radial
            # surfaces. Zero when static, which makes the weights below collapse
            # to production's and keeps the static path bit-identical.
            vbody = excision_velocity(t_stage,params,si)
            # Static and co-moving shells take DIFFERENT kernels, chosen on a
            # host Bool so the GPU sees two fixed specializations rather than a
            # runtime branch inside the hot loop. `R_orbit == 0` keeps the v1
            # path bit-identical -- the moving kernel is not merely passed a
            # zero velocity, it is not launched at all.
            if params.R_orbit > 0
                # Fill the shifted-flux state first; outer_rhs_update_moving!
                # reads it, so the two launches must not be merged.
                @parallel (1:length(Osh[1])) shell_shift_update!(
                    Osh,sh.W,excision_velocity(t_stage,params,si))
                @parallel (1:length(Osh[1])) outer_rhs_update_moving!(
                    op_outer,gauge,Λgeomh.Λ,Osh,sh.W,Λgeomh.Λi,Λgeomh.SqrtDetMetric,
                    params,nr3,na3,t_stage)
            else
                @parallel (1:length(Osh[1])) outer_rhs_update!(
                    op_outer,gauge,Λgeomh.Λ,Osh,Λgeomh.Λi,Λgeomh.SqrtDetMetric,params,nr3,na3,t_stage)
            end
            # ONE seam treatment, static and moving alike. With the shift inside
            # the flux the seams need no velocity-dependent penalty: measured on
            # the isolated shell at |v|=0.75, the plain characteristic interface
            # SAT gives 1.0e-3 against 9.1e-4 with an added advected-mode penalty,
            # both at the static shell's own accuracy.
            for face_index in 1:12
                launch_outer_face_sync!(
                    op_outer,Osh,Λgeomh.Λ,params,nr3,na3,face_index,vbody)
            end
            # Inner radial physical boundary (ri=1, the absorber) and outer radial
            # interface (ri=nr3, the non-conforming seam to the cube). With both
            # in place the shell is a well-posed problem -- the interface only
            # when a mortar exists; see the note above the transfer.
            nbs, nts = shell_launch(na3)
            for block in 1:6
                @parallel (1:na3,1:na3) nbs nts inner_boundary_update!(
                    op_outer,ic,Osh,Λgeomh.Λ,params,t_stage,block,xoff,vbody,na3)
                if params.shell_overlap
                    # Overset coupling: the ring against the cube's state
                    # interpolated at the ring node's current position.
                    @parallel (1:na3,1:na3) nbs nts shell_overlap_update!(
                        op_outer,Osh,Λgeomh.Λ,Us[1],params,block,vbody,xoff)
                elseif mortarh === nothing
                    # Isolated shell: the IC's own exact condition closes the
                    # outer surface. Opt-in, so the isolated-shell seam test -- which
                    # calls the flat forwarder with mortar=nothing and measures
                    # bulk+seams ALONE -- keeps measuring exactly that.
                    params.shell_exact_outer && @parallel (1:na3,1:na3) nbs nts shell_outer_exact_update!(
                        op_outer,ic,Osh,Λgeomh.Λ,params,t_stage,block,xoff,vbody)
                else
                    @parallel (1:na3,1:na3) nbs nts shell_interface_update!(
                        op_outer,Osh,Λgeomh.Λ,mortarh.Gd,mortarh.tau_B,params,block,vbody)
                end
            end
        end
    end

    # Extrapolated interior rate. This has to be its own pass
    # rather than a branch of inner_rhs_update!: it reads neighbouring `Uf`
    # values that the loop above is still writing. Placed here, after
    # @overlap's synchronization, so every exterior `Uf` it reads is final.
    #
    # It runs before the face syncs below, which is harmless -- those touch
    # only the cube's outer faces, while the extrapolation support lies within
    # a few cells of the excision surface, deep in the interior.
    #
    # `interior_fill` is decided by a runtime field, not a type parameter, so
    # this is a genuine branch: the kernel is compiled either way, it simply
    # is not *launched* for an exact-interior problem. Keep the number of such
    # trait unions small -- each one multiplies the GPU launch specializations
    # inflicted on the enclosing host function, which is what broke the
    # backend outright once already (see outer_edge_axis,
    # src/domain/connections.jl).
    if excise && interior_fill(ic) isa ShellInterior
        # ⚠ THE RATE FILL CARRIES A FRAME TRANSFORM, so it needs more than the
        # shell's rate register. `Os3[end]` is `∂t U|_ξ` -- the derivative
        # following the MOVING body -- while a band cell at fixed `x` needs
        # `∂t U|_x`. See `inner_shell_interp_dir` for the chain rule and the
        # measurement; it needs the STATE register (to differentiate), the
        # metric (to get a Cartesian direction) and the body's velocity.
        #
        # All four ride INSIDE the existing `O34` slot rather than widening the
        # kernel: `fill_shell` only indexes `O34[1]`/`O34[2]`, so it is generic
        # in what each entry holds, and `excised_state`'s `(Os3[1],Os4[1])`
        # keeps working unchanged. No new kernel argument, no new launch
        # specialization -- the registers.jl APPEND-NEVER-INSERT hazard and the
        # arity growth the bundle exists to stop are both avoided.
        rfill = ((Os3[end], Os3[1], Λgeom3.Λi, excision_velocity(t_stage,params,1)),
                 (Os4[end], Os4[1], Λgeom4.Λi, excision_velocity(t_stage,params,2)))
        @parallel (1:n,1:n,1:n) excise_rate_fill!(op_inner,ic,Us,Φ,params,t_stage,rfill,centers)
    end

    # Looped over the 6 cubed-sphere faces outside @parallel (matching
    # inner_face_sync!/outer_face_sync! below), rather than folding `block`
    # into the @parallel range as a 3rd (1:6,1:n,1:n) dimension:
    # ParallelStencil's thread-tiling heuristic for a leading dimension of 6
    # requests 258 threads/block (6*ceil(256/6)), 2 over its own 256 cap --
    # a kernel expensive enough to need a lower per-kernel thread ceiling
    # then fails to launch outright. Looping outside sidesteps the bad
    # tiling shape entirely.
    #
    # When shell 2 is off, shell 1's outer ring (ri=nr) is the true physical
    # boundary. When it's on, that ring becomes an interior seam
    # (outer_shell_sync! below handles it instead) and the true boundary
    # moves out to shell 2's own outer ring -- same SAT_out call, just
    # pointed at Os2/Λgeom2 instead of Os/Λgeom.
    if !outer_layers && !embedded_layer
        for block in 1:6 @parallel (1:n,1:n) outer_boundary_update!(op_outer,ic,Os,Λgeom.Λ,params,nr,t_stage,block) end
    end

    for face_index in 1:6  @parallel (1:n,1:n)  inner_face_sync!(op_inner,op_outer,Os,Us,Λgeom.Λ,params,face_index) end
    if embedded_layer
        for face_index in 1:12
            launch_embedded_hyperboloidal_outer_face_sync!(
                op_outer,Os,Λgeom.Λi,Λgeom.Hyper,Λgeom.Normal,
                params,face_index)
        end
    else
        for face_index in 1:12
            launch_outer_face_sync!(
                op_outer,Os,Λgeom.Λ,params,nr,n,face_index)
        end
    end

    if outer_layers

        if hyperboloidal_layer
            hyperboloidal_layer_rhs_update!(op_outer,Os2,Λgeom2,params,t_stage,layer_equations)
        else
            @parallel (1:length(Os2[1])) outer_rhs_update!(op_outer,gauge,Λgeom2.Λ,Os2,Λgeom2.Λi,Λgeom2.SqrtDetMetric,params,nr2,n,t_stage)
            for face_index in 1:12
                launch_outer_face_sync!(
                    op_outer,Os2,Λgeom2.Λ,params,nr2,n,face_index)
            end
        end

        # Omega and every derivative of the switch equal their Cauchy values
        # at Rout, so both state and characteristic system are exactly the
        # existing flat system here. The proven two-sided radial SAT can be
        # reused without a transformed-state interpolation.
        for block in 1:6 @parallel (1:n,1:n) outer_shell_sync!(op_outer,op_outer,Os,Os2,Λgeom.Λ,Λgeom2.Λ,params,block) end

        # A legacy Cauchy buffer still has a finite timelike outer boundary.
        # In hyperboloidal mode ri=nr2 is future null infinity: its incoming
        # speed is zero, so imposing SAT_out there would be both unnecessary
        # and incorrect.
        if !hyperboloidal_layer
            for block in 1:6 @parallel (1:n,1:n) outer_boundary_update!(op_outer,ic,Os2,Λgeom2.Λ,params,nr2,t_stage,block) end
        end

    end


    # @parallel (1:n,1:n,1:n)             extrapolate!(op_inner,ic,Us,Φ,params,t_stage)
    # extrapolate! is disabled everywhere (see solve.jl) — not ready for regular use.

end

# Compatibility entry point for existing callers that directly exercise a
# complete RHS evaluation. New code passes the WaveProblem's model explicitly.
# NO default argument here: the model-ful forwarder below already generates a
# 14-argument method, and a default on this 13-argument one would generate a
# second, colliding with it. (Defaults create one method per arity -- the same
# reason `excision_incoming` takes its donor positionally.)
@inline total_rhs_update!(op,ic,Us,Os,Λgeom,Φ,params,t_stage,Os2,Λgeom2,Os3,Λgeom3,Ubar) =
    total_rhs_update!(op,VacuumWave(),ic,Us,Os,Λgeom,Φ,params,t_stage,Os2,Λgeom2,Os3,Λgeom3,Ubar,Os3[1])

# Flat-signature forwarder: repacks the two shells into the bundle. Kept so
# external callers (scripts/profile_gpu.jl, tests) need no change.
#
# `Ws3` (the shifted-flux state, see shell_shift_state) defaults to `Os3[1]`
# so a static caller need not supply it: at `R_orbit == 0` the moving branch is
# never launched and the array is never read, and passing a REAL array rather
# than a placeholder keeps the argument's type fixed for every caller.
@inline total_rhs_update!(op,model,ic,Us,Os,Λgeom,Φ,params,t_stage,Os2,Λgeom2,Os3,Λgeom3,Ubar,Ws3=Os3[1]) =
    total_rhs_update!(op,model,ic,Us,
                      (s1=(O=Os,g=Λgeom), s2=(O=Os2,g=Λgeom2),
                       s3=(O=Os3,g=Λgeom3,donor=Ubar,mortar=nothing,W=Ws3),
                       s4=(O=Os3,g=Λgeom3,donor=Ubar,mortar=nothing,W=Ws3)),Φ,params,t_stage)
