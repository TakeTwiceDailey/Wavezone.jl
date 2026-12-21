# Cubed-sphere outer-shell geometry and inner excision-boundary finding: maps
# between cube and sphere coordinates, computes the outer-shell Jacobian, and
# locates the level-set crossing (find_boundary/ray_intersection) that
# separates the excised interior from the active domain.

"""
    cube_to_sphere_face_point(block, params, xa)

Gnomonic-blend map from logical cubed-sphere coordinates `xa=(s,p,q)` on
face `block` to physical Cartesian `(x,y,z)`: blends from cube-shaped at
the inner edge (`s=l/2`, matching the flat inner cube) to sphere-shaped at
the outer edge (`s=Rout`). `xa` is a continuous point (used for
`ForwardDiff.jacobian` in `outer_Jacobian`); see the `(params,inds)` method
below for the discrete-grid-index form.
"""
@inline function cube_to_sphere_face_point(block,params,xa)

    @unpack nr, l, Rout, h, shell1_slope = params

    s,p,q = xa[1],xa[2],xa[3]

    pt = p/(l/2)
    qt = q/(l/2)

    L1 = h*(nr-1)
    u = (s-l/2)/L1

    a = shell1_slope

    b = (Rout - l/2 - a)

    r = l/2 + a*u + b*u^2

    x,y,z = ((one(Data.Number),-pt,-qt),(qt,one(Data.Number),pt),(qt,-pt,one(Data.Number)),(-qt,-pt,-one(Data.Number)),(qt,-one(Data.Number),-pt),(-one(Data.Number),-pt,qt))[block]

    F = sqrt(((Rout-r)+(r-l/2)*(1+pt^2+qt^2))/(Rout-l/2))

    return [x,y,z].*(r/F)

end

# Discrete-grid-index form of cube_to_sphere_face_point above (same map,
# xa=(s,p,q) computed from the grid indices instead of passed continuously).
@inline function cube_to_sphere_face_point(params,inds)

    @unpack nr, l, Rout, h, shell1_slope = params

    block,ri,pi,qi = inds

    s =  l/2 + h*(ri-1)
    p = -l/2 + h*(pi-1)
    q = -l/2 + h*(qi-1)

    pt = p/(l/2)
    qt = q/(l/2)

    L1 = h*(nr-1)
    u = (s-l/2)/L1

    a = shell1_slope

    b = (Rout - l/2 - a)

    r = l/2 + a*u + b*u^2

    # Indexes a tuple of per-face direction literals rather than branching on
    # `block`, to avoid divergent control flow across GPU threads.
    x,y,z = ((one(Data.Number),-pt,-qt),(qt,one(Data.Number),pt),(qt,-pt,one(Data.Number)),(-qt,-pt,-one(Data.Number)),(qt,-one(Data.Number),-pt),(-one(Data.Number),-pt,qt))[block]

    F = sqrt(((Rout-r)+(r-l/2)*(1+pt^2+qt^2))/(Rout-l/2))

    return (x,y,z).*(r/F)

end

"""
    cube_to_sphere_face_point2(block, params, xa)

Shell-2 (`params.outer_layers=true`) analog of `cube_to_sphere_face_point`:
same gnomonic construction and angular tiling, re-anchored to blend from
`Rout` (the seam with shell 1) out to `Rout2` (shell 2's own outer
boundary). Its normalized coordinate spans the independent logical length
`L2=h*(nr2-1)`. `a2` is chosen to match shell 1's own outer-edge physical
stretch `dr/ds`, avoiding an unnecessary resolution jump at the seam (the
SAT interface remains valid even when the two stretches differ).
"""
@inline function cube_to_sphere_face_point2(block,params,xa)

    @unpack nr, nr2, l, Rout, Rout2, h, shell1_slope = params

    s,p,q = xa[1],xa[2],xa[3]

    pt = p/(l/2)
    qt = q/(l/2)

    L1 = h*(nr-1)
    L2 = h*(nr2-1)
    u = (s-l/2)/L2

    a1 = shell1_slope
    b1 = (Rout - l/2 - a1)

    a2 = L2*(a1 + 2*b1)/L1
    b2 = (Rout2 - Rout - a2)

    r = Rout + a2*u + b2*u^2

    x,y,z = ((one(Data.Number),-pt,-qt),(qt,one(Data.Number),pt),(qt,-pt,one(Data.Number)),(-qt,-pt,-one(Data.Number)),(qt,-one(Data.Number),-pt),(-one(Data.Number),-pt,qt))[block]

    # Constant, not blended like shell 1's F: shell 1 blends from cube-shaped
    # (F=1) at its inner edge to sphere-shaped (F=sqrt(1+pt²+qt²)) at its
    # outer edge, but shell 2's both ends (Rout seam, Rout2 boundary) are
    # already spherical, so F is the constant sphere-normalization throughout.
    F = sqrt(1+pt^2+qt^2)

    return [x,y,z].*(r/F)

end

# Discrete-grid-index form of cube_to_sphere_face_point2 above.
@inline function cube_to_sphere_face_point2(params,inds)

    @unpack nr, nr2, l, Rout, Rout2, h, shell1_slope = params

    block,ri,pi,qi = inds

    s =  l/2 + h*(ri-1)
    p = -l/2 + h*(pi-1)
    q = -l/2 + h*(qi-1)

    pt = p/(l/2)
    qt = q/(l/2)

    L1 = h*(nr-1)
    L2 = h*(nr2-1)
    u = (s-l/2)/L2

    a1 = shell1_slope
    b1 = (Rout - l/2 - a1)

    a2 = L2*(a1 + 2*b1)/L1
    b2 = (Rout2 - Rout - a2)

    r = Rout + a2*u + b2*u^2

    x,y,z = ((one(Data.Number),-pt,-qt),(qt,one(Data.Number),pt),(qt,-pt,one(Data.Number)),(-qt,-pt,-one(Data.Number)),(qt,-one(Data.Number),-pt),(-one(Data.Number),-pt,qt))[block]

    # Constant, not blended -- see the (block,params,xa) method above.
    F = sqrt(1+pt^2+qt^2)

    return (x,y,z).*(r/F)

end

"""
    outer_Jacobian2(params, xμ, inds)

Local Jacobian columns `(Xs,Xp,Xq) = ∂(x,y,z)/∂(s,p,q)` of shell 2's
cube-to-sphere map at grid point `inds`, via `ForwardDiff.jacobian` over
`cube_to_sphere_face_point2`. See `outer_Jacobian` for the shell-1 form.
"""
@inline function outer_Jacobian2(params,xμ,inds)

    @unpack l, h = params

    block,ri,pi,qi = inds

    s =  l/2 + h*(ri-1)
    p = -l/2 + h*(pi-1)
    q = -l/2 + h*(qi-1)

    xa = @Vec [s,p,q]

    Xa = ForwardDiff.jacobian(xa->cube_to_sphere_face_point2(block,params,xa),xa)

    Xs = Xa[:,1]
    Xp = Xa[:,2]
    Xq = Xa[:,3]

    t,x,y,z = xμ.data

    return BoundaryPoint(ThreeVector(x,y,z),ThreeVector(Xs), ThreeVector(Xp), ThreeVector(Xq),ThreeVector(0,0,0))

end

# ---------------------------------------------------------------------------
# Stationary hyperboloidal layer
# ---------------------------------------------------------------------------

@inline hyperboloidal_radii(params::Params) = (params.Rlayer,params.Rscri)

# Small profile-only NamedTuples are useful in analytic tests and external
# diagnostics. Retain the historical `(Rout,Rout2)` spelling there while the
# production `Params` type uses the unambiguous `(Rlayer,Rscri)` names.
@inline hyperboloidal_radii(params::NamedTuple{(:Rout,:Rout2)}) =
    (params.Rout,params.Rout2)

"""
    hyperboloidal_layer_face_point(block, params, xa)

Map shell 2 to compact Cartesian coordinates `X=rho*n(p,q)`, with `rho`
uniform between the matching sphere `Rlayer` and future null infinity at the
finite coordinate radius `Rscri`. This is deliberately separate from
`cube_to_sphere_face_point2`, which remains the legacy finite-radius Cauchy
buffer map.
"""
@inline function hyperboloidal_layer_face_point(block,params,xa)

    @unpack nr2, l, Rlayer, Rscri, h = params

    s,p,q = xa[1],xa[2],xa[3]
    pt = p/(l/2)
    qt = q/(l/2)
    L2 = h*(nr2-1)
    u = (s-l/2)/L2
    rho = Rlayer + (Rscri-Rlayer)*u

    x,y,z = ((one(Data.Number),-pt,-qt),(qt,one(Data.Number),pt),(qt,-pt,one(Data.Number)),(-qt,-pt,-one(Data.Number)),(qt,-one(Data.Number),-pt),(-one(Data.Number),-pt,qt))[block]
    F = sqrt(1+pt^2+qt^2)

    return [x,y,z].*(rho/F)
end

# Discrete-grid-index form. The radial grid coordinate is rho itself; the
# pre-existing logical `s` only parameterizes the affine map used by the SBP
# implementation and never appears in the continuum equations.
Base.@propagate_inbounds @inline function hyperboloidal_layer_radius(params,ri)
    @unpack nr2, Rlayer, Rscri, h_layer = params
    ri == 1 && return Rlayer
    ri == nr2 && return Rscri
    return muladd(h_layer,ri-1,Rlayer)
end

@inline function hyperboloidal_layer_face_point(params,inds)

    @unpack l, h = params
    block,ri,pi,qi = inds

    rho = hyperboloidal_layer_radius(params,ri)
    p = -l/2 + h*(pi-1)
    q = -l/2 + h*(qi-1)
    pt = p/(l/2)
    qt = q/(l/2)

    x,y,z = ((one(Data.Number),-pt,-qt),(qt,one(Data.Number),pt),(qt,-pt,one(Data.Number)),(-qt,-pt,-one(Data.Number)),(qt,-one(Data.Number),-pt),(-one(Data.Number),-pt,qt))[block]
    F = sqrt(1+pt^2+qt^2)

    return (x,y,z).*(rho/F)
end

"""
    hyperboloidal_layer_Jacobian(params, xmu, inds)

Jacobian of the regular compact map `X(s,p,q)`. In particular, this never
forms the divergent physical radius `r=rho/Omega`, including on scri.
"""
@inline function hyperboloidal_layer_Jacobian(params,xμ,inds)

    @unpack l, h = params
    block,ri,pi,qi = inds

    s = l/2 + h*(ri-1)
    p = -l/2 + h*(pi-1)
    q = -l/2 + h*(qi-1)
    xa = @Vec [s,p,q]

    Xa = ForwardDiff.jacobian(xa->hyperboloidal_layer_face_point(block,params,xa),xa)
    Xs = Xa[:,1]
    Xp = Xa[:,2]
    Xq = Xa[:,3]
    _,x,y,z = xμ.data

    return BoundaryPoint(ThreeVector(x,y,z),ThreeVector(Xs),ThreeVector(Xp),ThreeVector(Xq),ThreeVector(0,0,0))
end

"""
    hyperboloidal_profile(params, rho)

Characteristic-preserving compactification coefficients for

    sigma(chi) = exp(1-1/chi),  chi=(rho-Rlayer)/(Rscri-Rlayer),
    Omega = 1-sigma.

The switch and all of its derivatives vanish at the matching sphere. The
returned tuple is `(Omega,Omega',Omega'',ell,a,b,source)`, where
`ell=Omega-rho*Omega'`, `a=ell/(2ell-Omega^2)`,
`b=(ell-Omega^2)/(2ell-Omega^2)`, and

    source = ell*Omega^(-3)*box_eta(Omega)
           = Omega*(2ell*Omega' + rho*Omega*Omega'')/(rho*ell^2).

All quantities are evaluated without physical `r` and have regular endpoint
values at both the interface and scri.
"""
Base.@propagate_inbounds @inline function hyperboloidal_profile(params,rho)

    Rlayer,Rscri = hyperboloidal_radii(params)
    oneT = one(Data.Number)
    zeroT = zero(Data.Number)

    if rho <= Rlayer
        return (oneT,zeroT,zeroT,oneT,oneT,zeroT,zeroT)
    end

    delta = Rscri-Rlayer
    if rho >= Rscri
        ell = Rscri/delta
        omega_prime = -oneT/delta
        omega_double_prime = oneT/delta^2
        half = oneT/2
        return (zeroT,omega_prime,omega_double_prime,ell,half,half,zeroT)
    end

    chi = (rho-Rlayer)/delta
    exponent = oneT-oneT/chi
    sigma = exp(exponent)
    # Near scri, `sigma` is close to one.  `-expm1(exponent)` evaluates
    # Omega=1-sigma without losing the small conformal factor to
    # cancellation.
    omega = -expm1(exponent)

    if iszero(sigma)
        omega_prime = zeroT
        omega_double_prime = zeroT
    else
        omega_prime = -sigma/(delta*chi^2)
        omega_double_prime = -sigma*(oneT-2chi)/(delta^2*chi^4)
    end

    ell = omega-rho*omega_prime
    A = 2ell-omega^2
    a = ell/A
    b = (ell-omega^2)/A
    source = omega*(2ell*omega_prime+rho*omega*omega_double_prime)/(rho*ell^2)

    return (omega,omega_prime,omega_double_prime,ell,a,b,source)
end

"""Precompute the stationary coefficients at one compact radius `rho`."""
Base.@propagate_inbounds @inline function hyperboloidal_coefficients(params,rho::Number)
    omega,omega_prime,_,ell,a,b,source = hyperboloidal_profile(params,rho)
    return HyperboloidalCoefficients(omega,omega_prime,ell,a,b,source)
end

"""
    outer_Jacobian(params, xμ, inds)

Local Jacobian columns `(Xs,Xp,Xq) = ∂(x,y,z)/∂(s,p,q)` of shell 1's
cube-to-sphere map at grid point `inds`, via `ForwardDiff.jacobian` over
`cube_to_sphere_face_point`. Precomputed once at setup (`outer_geometry`,
`src/types.jl`) since the map is static.
"""
@inline function outer_Jacobian(params,xμ,inds)

    @unpack l, h = params

    block,ri,pi,qi = inds

    s =  l/2 + h*(ri-1)
    p = -l/2 + h*(pi-1)
    q = -l/2 + h*(qi-1)

    xa = @Vec [s,p,q]

    Xa = ForwardDiff.jacobian(xa->cube_to_sphere_face_point(block,params,xa),xa)

    Xs = Xa[:,1]
    Xp = Xa[:,2]
    Xq = Xa[:,3]

    t,x,y,z = xμ.data

    return BoundaryPoint(ThreeVector(x,y,z),ThreeVector(Xs), ThreeVector(Xp), ThreeVector(Xq),ThreeVector(0,0,0))

end

"""
    find_boundary(op, Φ, φ, inds, params)

Locates the excision-boundary crossing along all 6 axis directions from
grid point `inds`, via `ray_intersection`. Returns a 6-tuple of
`(α, n)` pairs (fractional offset, bounding grid index) in
`(+x,+y,+z,-z,-y,-x)` order, consumed by the near-boundary stencil
machinery (`slice_inner_array`, `SAT_in`).
"""
Base.@propagate_inbounds @inline function find_boundary(op,Φ,φ,inds,params)

    @unpack n = params

    φ > max_boundary_width(op) + 1 && return ((zero(Data.Number),n),(zero(Data.Number),n),(zero(Data.Number),n),(zero(Data.Number),1),(zero(Data.Number),1),(zero(Data.Number),1))

    return (

        ray_intersection(op,Φ,inds,2,1,params),   # +x
        ray_intersection(op,Φ,inds,2,2,params),   # +y
        ray_intersection(op,Φ,inds,2,3,params),   # +z

        ray_intersection(op,Φ,inds,1,3,params),   # -z
        ray_intersection(op,Φ,inds,1,2,params),   # -y
        ray_intersection(op,Φ,inds,1,1,params)    # -x
    )

end

"""
    ray_intersection(op, ϕ, inds, sind, cart, params)

Searches along axis `cart` (direction `sind`) from grid point `inds` for
the excision level-set's zero crossing, within the operator's boundary
width. Returns `(α, n)`: the fractional offset `α` of the crossing (via
`zero_interpolation`) and the bounding grid index `n` the offset is
measured from.
"""
Base.@propagate_inbounds @inline function ray_intersection(op,ϕ,inds,sind,cart,params)

    @unpack n,h = params

    opc = axis_op(op, (Val(:x),Val(:y),Val(:z))[cart])
    bwc = boundary_width(opc)
    αminc = alpha_range(opc)[1]

    ϕ0 = ϕ[inds...]

    if ϕ0 > 0

        sign = (-1,1)[sind]

        dir = sign.*((1,0,0),(0,1,0),(0,0,1))[cart]

        for i in 0:bwc+1

            inds1 = inds .+ i.*dir
            inds2 = inds .+ (i+1).*dir

            ϕ1 = ϕ[inds1...]
            ϕ2 = ϕ[inds2...]

            if signbit(ϕ1) != signbit(ϕ2)

                α = zero_interpolation(opc,ϕ,inds2,dir)

                α < αminc ? (return (1+α ,inds1[cart])) : (return (α ,inds2[cart]))

            end
        end

        return (zero(Data.Number), (1,n)[sind])

    elseif αminc <= ϕ0 <= 0

        sign = (1,-1)[sind]

        dir = sign.*((1,0,0),(0,1,0),(0,0,1))[cart]

        inds1 = inds .+ dir

        ϕ1 = ϕ[inds1...]

        if signbit(ϕ0) != signbit(ϕ1)

            α = zero_interpolation(opc,ϕ,inds,(-1 .*dir))

            α < αminc ? (return (Data.Number(Inf) , inds[cart])) : (return (1+α ,inds[cart]))

        end

        return (Data.Number(Inf) , (1,n)[sind])

    end

    return (zero(Data.Number), (1,n)[sind])

end

"""
    excision_center(t, params)

Center of the (possibly orbiting) inner excision sphere at time `t`: a
circular orbit of radius `R_orbit` in the xy-plane, angular frequency `ω`
(`R_orbit=0` recovers the static sphere centered at the origin).
"""
Base.@propagate_inbounds @inline function excision_center(t,params)
    @unpack R_orbit, ω, φ_orbit = params
    θ = ω*t + φ_orbit
    return @Vec [R_orbit*cos(θ), R_orbit*sin(θ), zero(Data.Number)]
end

"""
    excision_center(t, params, body)

Centre of excised body `body` (1 or 2). The two-sphere geometry places them
diametrically opposite on the same orbit, so body 2 is body 1 negated -- the
same convention `BinaryScalarChargeIC` uses for its charges (phase `φ` and
`φ+π`).

`body` is an ordinary `Int` multiplied into the result rather than branched on,
so a kernel that evaluates both bodies emits no divergent control flow. One
sphere is `body = 1` and is bit-identical to the two-argument form.
"""
Base.@propagate_inbounds @inline function excision_center(t,params,body::Integer)
    c = excision_center(t,params)
    s = body == 1 ? one(Data.Number) : -one(Data.Number)
    return @Vec [s*c[1], s*c[2], s*c[3]]
end

Base.@propagate_inbounds @inline function excision_velocity(t,params,body::Integer)
    v = excision_velocity(t,params)
    s = body == 1 ? one(Data.Number) : -one(Data.Number)
    return @Vec [s*v[1], s*v[2], s*v[3]]
end

# Velocity of the excision center -- the time-derivative of excision_center.
# Used by crossing_velocity below to compute how fast the level-set crossing
# moves along a fixed grid line, which is what the moving-boundary SAT
# penalty correction in src/core/boundary.jl's SAT_line needs (not the
# sphere's own rigid-translation speed -- see crossing_velocity).
Base.@propagate_inbounds @inline function excision_velocity(t,params)
    @unpack R_orbit, ω, φ_orbit = params
    θ = ω*t + φ_orbit
    return @Vec [-R_orbit*ω*sin(θ), R_orbit*ω*cos(θ), zero(Data.Number)]
end

"""
    crossing_velocity(xcross, t, params, cart)

Rate of change of the level-set crossing's coordinate along a fixed grid
line through crossing point `xcross`, in axis direction `cart`. By the
implicit function theorem, `Φ(x_c(t),t)=0` along the line gives
`ẋ_c = -∂ₜΦ/∂ₓΦ`; for the orbiting sphere's closed-form `φ_of` this reduces
to `(x⃗-center)·ċenter / (x⃗-center)·cart`. Diverges at grazing incidence (a
line nearly tangent to the sphere) -- expected, not a bug: a tangent line's
crossing point moves arbitrarily fast along that line for an arbitrarily
small sphere translation. Feeds the moving-excision-boundary SAT scaling in
`src/core/boundary.jl`.
"""
Base.@propagate_inbounds @inline function crossing_velocity(xcross,t,params,cart)
    xrel = xcross - excision_center(t,params)
    vcenter = excision_velocity(t,params)
    num = xrel[1]*vcenter[1] + xrel[2]*vcenter[2] + xrel[3]*vcenter[3]
    den = xrel[1]*cart[1]     + xrel[2]*cart[2]     + xrel[3]*cart[3]
    return num/den
end

# Generic ic-dispatched entry point: any IC that doesn't specialize (e.g.
# PlaneWaveIC) forwards to the single-sphere function above unchanged. An IC
# whose level set has more than one source (e.g. BinaryScalarChargeIC)
# overrides this with its own method.
Base.@propagate_inbounds @inline crossing_velocity(ic::AbstractInitialCondition,xcross,t,params,cart) = crossing_velocity(xcross,t,params,cart)

# Per-body form, for the two-sphere geometry: the crossing belongs to one
# sphere and moves with THAT sphere's centre, so the implicit-function-theorem
# expression above is evaluated against body `b` alone.
Base.@propagate_inbounds @inline function crossing_velocity(xcross,t,params,cart,body::Integer)
    xrel = xcross - excision_center(t,params,body)
    vcenter = excision_velocity(t,params,body)
    num = xrel[1]*vcenter[1] + xrel[2]*vcenter[2] + xrel[3]*vcenter[3]
    den = xrel[1]*cart[1]     + xrel[2]*cart[2]     + xrel[3]*cart[3]
    return num/den
end

"""
    φ_of(xs, t, params)

Analytic level-set value at point `xs`/time `t` for the default (single,
static-or-orbiting) excision sphere: `φ = (|xs - center(t)| - r_exc)/h`,
crossing zero exactly at the excision boundary. `params.excise=false`
returns a uniformly large value so every point takes
`inner_rhs_update!`'s fast (non-excising) branch. Only called from
`Φ_update!` below (once per grid point per stage, into an array) -- not
from the per-axis root-finding consumers (`ray_intersection`/
`zero_interpolation`), which read many overlapping points per search and
so read the precomputed array instead of re-evaluating this. An IC with a
non-closed-form level set (e.g. a dynamically-evolved GR lapse isosurface)
would fill that same array differently but doesn't change this contract.
"""
Base.@propagate_inbounds @inline function φ_of(xs,t,params)
    @unpack excise = params
    !excise && return Data.Number(100.)
    return sphere_level_set(xs[1],xs[2],xs[3],t,params)
end

# Generic ic-dispatched entry point, same forwarding idiom as
# crossing_velocity above. BinaryScalarChargeIC overrides this with a
# genuine two-source constant-potential level set, not a union of two
# spheres.
Base.@propagate_inbounds @inline φ_of(ic::AbstractInitialCondition,xs,t,params) = φ_of(xs,t,params)

"""
    level_set(ic, x, y, z, t, params)

The excision level set as a literal scalar function of position: plain
numbers in, one number out, generic in the element type and free of any
`Data.Number`-typed container. `φ_of` is the ordinary entry point and just
wraps this; keeping the mathematics here, unadorned, is what lets the
gradient be differentiated straight out of the same definition rather than
hand-derived alongside it and left to drift when the surface changes.

The default is the single sphere `|x - center(t)| - r_exc`.
"""
Base.@propagate_inbounds @inline function sphere_level_set(x,y,z,t,params)
    @unpack r_exc = params
    c = excision_center(t,params)
    return sqrt((x-c[1])^2 + (y-c[2])^2 + (z-c[3])^2) - r_exc
end

"""
    two_sphere_level_set(x, y, z, t, params)

`φ = min(|x − c₁|, |x − c₂|) − r_exc`: two excised spheres, one per orbiting
body, each wrappable by a spherical shell.

**Chosen over the harmonic-mean lobes `2r₁r₂/(r₁+r₂)` for the shell
configuration, and it is better behaved for this purpose in two ways that
matter.** `|∇φ| = 1` exactly, which is what the embedded operators want and
what `normalized_level_set` otherwise has to divide for; and its only kink is
the midplane, `R_orbit` from each centre against surfaces at `r_exc`, so at the
production geometry the kink is 33.3 out while the surfaces are at 21.75 --
far outside both. The harmonic mean's virtue is that it stays a single
connected surface once the lobes overlap, which is what a MERGER needs and
what two explicit spheres cannot give; it remains the default whenever
`inner_shell = false` so no existing result moves.

`min` on two smooth branches is a data branch, uniform in `t` across a whole
grid line's worth of threads and cheap -- the same kind `crossing_velocity`
already uses to decide which source a crossing belongs to.
"""
Base.@propagate_inbounds @inline function two_sphere_level_set(x,y,z,t,params)
    @unpack r_exc = params
    c = excision_center(t,params)
    r1 = sqrt((x-c[1])^2 + (y-c[2])^2 + (z-c[3])^2)
    r2 = sqrt((x+c[1])^2 + (y+c[2])^2 + (z+c[3])^2)
    return min(r1,r2) - r_exc
end

"""
    nearest_body(x, y, z, t, params) -> 1 or 2

Which excised body a point belongs to, by nearest centre. This is the partition
the two-sphere level set implies, and every per-body quantity downstream -- the
donor slots, the shell that fills a band cell, the crossing velocity -- must
agree with it or a band point will be handed another body's data.

Ties (the midplane) go to body 1. A tie is `r_exc` away from either surface by
construction, so no band point is ever near one.
"""
Base.@propagate_inbounds @inline function nearest_body(x,y,z,t,params)
    c = excision_center(t,params)
    r1 = (x-c[1])^2 + (y-c[2])^2 + (z-c[3])^2
    r2 = (x+c[1])^2 + (y+c[2])^2 + (z+c[3])^2
    return r1 <= r2 ? 1 : 2
end

Base.@propagate_inbounds @inline level_set(::AbstractInitialCondition,x,y,z,t,params) =
    sphere_level_set(x,y,z,t,params)

"""
    ∇φ_of(ic, xs, t, params)

Gradient of the level set, by forward-mode AD of `level_set` itself. One
definition, so the gradient cannot disagree with the surface -- which matters
because this is the quantity the whole cells-to-the-surface reading of `Φ`
rests on, and because the level set is expected to change (a merger needs a
surface that can change topology).

Not finite differences: `level_set` is closed form, so differencing it would
add O(h²) error to exactly the quantity that needs to be exact, cost six
extra evaluations per point per stage, and return 1 only approximately for a
sphere -- making normalization perturb every existing excision result instead
of being the exact no-op it should be.
"""
Base.@propagate_inbounds @inline function ∇φ_of(ic,xs,t,params)
    @unpack excise = params
    # Mirrors φ_of's constant when excision is off: magnitude 1, so the stored
    # value stays φ/h exactly as before.
    !excise && return ThreeVector(one(Data.Number),zero(Data.Number),zero(Data.Number))
    X = SVector{3,Data.Number}(xs[1],xs[2],xs[3])
    g = ForwardDiff.gradient(V -> level_set(ic,V[1],V[2],V[3],t,params), X)
    return ThreeVector(g[1],g[2],g[3])
end

"""|∇φ| at `xs`."""
Base.@propagate_inbounds @inline function level_set_grad_mag(ic,xs,t,params)
    g = ∇φ_of(ic,xs,t,params)
    return sqrt(@einsum g[i]*g[i])
end

# Whether `Φ_update!` renormalizes the stored level set to a signed distance.
#
# Every metric test in the excision machinery reads `Φ` as "cells to the
# surface": `region_alpha_min`'s maintained layer, `ray_intersection`'s
# `αminc <= ϕ0 <= 0` gate, the boundary-motion CFL bound `v·CFL <= |αmin|`,
# and the support argument that one axial step moves φ by at least 1/√3. All
# four are only true when `|∇φ| = 1`. A sphere's `|x-c| - r_exc` satisfies
# that identically; a constant-potential surface does not -- the orbiting
# binary measures `|∇φ| ≈ 1.5` near its surface. Dividing by `|∇φ|` leaves the
# zero set, and hence the geometry, untouched while restoring that reading.
#
# Off by default. With the analytic gradient a sphere normalizes by exactly 1,
# so turning it on there is a true no-op -- it is kept as a switch only so the
# normalized and unnormalized binary can be compared on the same problem.
normalized_level_set(::AbstractInitialCondition) = false

"""
    Φ_update!(Φ, ic, params, t)

Writes the excision boundary's level-set value `φ_of(ic,xs,t,params)/h` into
`Φ` at every grid point, divided by `|∇φ|` when the IC asks for a normalized
level set (see `normalized_level_set`). Called once per RK stage, since a
moving excision boundary needs it fresh every stage. `Φ` stores only the
scalar `φ`, not a full `StateVector`.
"""
@parallel_indices (linear_index) function Φ_update!(Φ,ic,params,t)

    @unpack h, l = params

    inds = Tuple(CartesianIndices(Φ)[linear_index])

    xs = ThreeVector(coord(inds,h,l))

    φ = φ_of(ic,xs,t,params)

    # The floor only guards against a critical point of the level set, where
    # ∇φ vanishes -- for the binary that is the saddle between the lobes. The
    # existing `gap_inner >= margin` assert keeps that point many cells clear
    # of the surface, so it never falls in the band where the normalization
    # matters; the floor is there so a run cannot divide by zero if it does.
    g = normalized_level_set(ic) ?
        max(level_set_grad_mag(ic,xs,t,params), Data.Number(1//8)) :
        one(Data.Number)

    Φ[inds...] = φ/(g*h)

    return

end
