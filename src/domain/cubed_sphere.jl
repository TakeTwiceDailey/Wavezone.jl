# Cubed-sphere outer-shell geometry and inner excision-boundary finding: maps
# between cube and sphere coordinates, computes the outer-shell Jacobian, and
# locates the level-set crossing (cut_line/ray_intersection) that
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
finite coordinate radius `Rscri`.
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
    ray_intersection(op, ϕ, inds, sind, cart, params)

Searches along axis `cart` (direction `sind`) from grid point `inds` for
the excision level-set's zero crossing, within the operator's boundary
width. Returns `(α, n)`: the fractional offset `α` of the crossing (via
`zero_interpolation`) and the bounding grid index `n` the offset is
measured from.

A point is inside when `ϕ ≤ 0`, as in the kernels. An offset of exactly `αmin`
is measured from the outside node instead, so that an operator with `αmin = 0`
never uses a node on the surface as its boundary node.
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

            1 <= inds2[cart] <= n || break   # the cube face

            ϕ1 = ϕ[inds1...]
            ϕ2 = ϕ[inds2...]

            if (ϕ1 > 0) != (ϕ2 > 0)

                α = zero_interpolation(opc,ϕ,inds2,dir)

                α <= αminc ? (return (1+α ,inds1[cart])) : (return (α ,inds2[cart]))

            end
        end

        return (zero(Data.Number), (1,n)[sind])

    elseif αminc <= ϕ0 <= 0

        sign = (1,-1)[sind]

        dir = sign.*((1,0,0),(0,1,0),(0,0,1))[cart]

        inds1 = inds .+ dir

        ϕ1 = ϕ[inds1...]

        if (ϕ0 > 0) != (ϕ1 > 0)

            α = zero_interpolation(opc,ϕ,inds,(-1 .*dir))

            α <= αminc ? (return (Data.Number(Inf) , inds[cart])) : (return (1+α ,inds[cart]))

        end

        return (Data.Number(Inf) , (1,n)[sind])

    end

    return (zero(Data.Number), (1,n)[sind])

end

const _AXES = (Val(:x), Val(:y), Val(:z))

"""Φ at the node `m` along axis `a` of the grid line through `(xi, yi, zi)`."""
Base.@propagate_inbounds @inline _Φ_axis(Φ, xi, yi, zi, m, ::Val{1}) = Φ[m, yi, zi]
Base.@propagate_inbounds @inline _Φ_axis(Φ, xi, yi, zi, m, ::Val{2}) = Φ[xi, m, zi]
Base.@propagate_inbounds @inline _Φ_axis(Φ, xi, yi, zi, m, ::Val{3}) = Φ[xi, yi, m]

"""
    line_points(Φ, inds, Val(a), n, m) -> Int

The number of evolved nodes on the axis-`a` grid line through the evolved node `inds`, up to an
excised node or a cube face on either side, or `m` if there are at least `m`. Every node of the
line gets the same answer.
"""
Base.@propagate_inbounds @inline function line_points(Φ, inds, ax::Val{a}, n, m) where {a}
    xi, yi, zi = inds
    c = 1
    for s in (-1, 1)
        j = inds[a] + s
        while true
            c >= m && return m
            (j < 1 || j > n) && break
            _Φ_axis(Φ, xi, yi, zi, j, ax) <= 0 && break
            c += 1
            j += s
        end
    end
    return c
end

"""
    near_cut(op, φ, inds, n) -> Bool

Whether the evolved point `inds`, `φ` cells from the nearest excised surface, needs `cut_lines`:
because a closure at the surface reaches it, or because it can lie on a line between the surface
and a cube face that is too short for the operator. Every point of such a line is within
`2*max_boundary_width(op)` cells of both.
"""
@inline function near_cut(op, φ, inds, n)
    b = max_boundary_width(op)
    φ <= b + 1 && return true
    φ > 2b && return false
    x, y, z = inds
    return min(x - 1, n - x, y - 1, n - y, z - 1, n - z) < 2b
end

# Which of a line's operators it takes: the widest that fits.
Base.@propagate_inbounds @inline _line_level(::Tuple{Any}, Φ, inds, ax, n) = 1
Base.@propagate_inbounds @inline function _line_level(ops::Tuple, Φ, inds, ax, n)
    m = line_points(Φ, inds, ax, n, 2*boundary_width(ops[1]))
    return 1 + sum(map(o -> Int(m < 2*boundary_width(o)), Base.front(ops)))
end

"""
    cut_line(op, Φ, inds, Val(a), params) -> CutRow

The axis-`a` grid line through the evolved point `inds` near an excised region: its row of
`op`'s line tables and the offsets of the crossings below and above. The operator is `op`'s for
that axis or, on a line too short for it, the widest narrower one that fits (`line_operators`).
"""
Base.@propagate_inbounds @inline function cut_line(op, Φ, inds, ax::Val{a}, params) where {a}
    ops = line_operators(axis_op(op, _AXES[a]))
    return _cut_line(ops, _line_level(ops, Φ, inds, ax, params.n), 0, Φ, inds, ax, params)
end
# `base` is the number of table rows of the wider operators passed over.
Base.@propagate_inbounds @inline _cut_line(ops::Tuple, level, base, Φ, inds, ax, params) =
    level == 1 ? _cut_line((ops[1],), 1, base, Φ, inds, ax, params) :
                 _cut_line(Base.tail(ops), level - 1, base + 2*boundary_width(ops[1]) + 1, Φ, inds, ax, params)
Base.@propagate_inbounds @inline function _cut_line(ops::Tuple{Any}, level, base, Φ, inds, ::Val{a}, params) where {a}
    op = ops[1]
    αr, nr = ray_intersection(op, Φ, inds, 2, a, params)
    αl, nl = ray_intersection(op, Φ, inds, 1, a, params)
    sid, α = stencil_id(inds[a], nl, nr, boundary_width(op), αl, αr)
    return CutRow{Data.Number}(base + sid, α, αl, αr, nl > 1, nr < params.n)
end

"""The three grid lines through the evolved point `inds`: `cut_line` along x, y and z."""
Base.@propagate_inbounds @inline cut_lines(op, Φ, inds, params) =
    (cut_line(op, Φ, inds, Val(1), params),
     cut_line(op, Φ, inds, Val(2), params),
     cut_line(op, Φ, inds, Val(3), params))

"""
    face_norm_ratio(op, Φ, inds, Val(a), params)

At the cube-face point `inds`, the end weight of `op`'s norm along axis `a` over that of the
operator the grid line takes: 1, unless the line meets an excised surface too close to the face
(`cut_line`). It is the factor by which the face's penalty grows on such a line.
"""
Base.@propagate_inbounds @inline function face_norm_ratio(op, Φ, inds, ax::Val{a}, params) where {a}
    params.excise || return one(Data.Number)
    opa = axis_op(op, _AXES[a])
    φ = Φ[inds...]
    0 < φ <= 2*boundary_width(opa) || return one(Data.Number)
    row = cut_line(op, Φ, inds, ax, params)
    return H_table(opa)[1]/evalpoly(row.α, line_H(opa)[row.sid])
end

"""
    line_crossing(op, Φ, inds, sind, Val(a), params) -> (α, n)

`ray_intersection` with the operator the axis-`a` line through the evolved point `inds` takes,
so that the crossing is the one `cut_line` finds.
"""
Base.@propagate_inbounds @inline function line_crossing(op, Φ, inds, sind, ax::Val{a}, params) where {a}
    ops = line_operators(axis_op(op, _AXES[a]))
    return _line_crossing(ops, _line_level(ops, Φ, inds, ax, params.n), Φ, inds, sind, a, params)
end
Base.@propagate_inbounds @inline _line_crossing(ops::Tuple{Any}, level, Φ, inds, sind, a, params) =
    ray_intersection(ops[1], Φ, inds, sind, a, params)
Base.@propagate_inbounds @inline _line_crossing(ops::Tuple, level, Φ, inds, sind, a, params) =
    level == 1 ? ray_intersection(ops[1], Φ, inds, sind, a, params) :
                 _line_crossing(Base.tail(ops), level - 1, Φ, inds, sind, a, params)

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
matter.** `|∇φ| = 1` exactly, which is what the embedded operators want (they
read `Φ` as cells to the surface); and its only kink is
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
    snap_to_surface(φ, xs, params)

Zero if the level-set value `φ` at `xs` is zero to round-off, else `φ`. A grid
node on the excision surface is then inside (`φ ≤ 0`) whichever way its
coordinates round. Otherwise the sign of the round-off decides which of two
mirror nodes is evolved.
"""
Base.@propagate_inbounds @inline function snap_to_surface(φ,xs,params)
    @unpack r_exc, R_orbit = params
    tol = 64*eps(Data.Number)*(abs(xs[1]) + abs(xs[2]) + abs(xs[3]) + abs(r_exc) + abs(R_orbit))
    return ifelse(abs(φ) <= tol, zero(φ), φ)
end

"""
    Φ_update!(Φ, ic, params, t)

Writes the excision boundary's level-set value `φ_of(ic,xs,t,params)/h` into
`Φ` at every grid point. Called once per RK stage, since a moving excision
boundary needs it fresh every stage. `Φ` stores only the
scalar `φ`, not a full `StateVector`.
"""
@parallel_indices (linear_index) function Φ_update!(Φ,ic,params,t)

    @unpack h, l = params

    inds = Tuple(CartesianIndices(Φ)[linear_index])

    xs = ThreeVector(coord(inds,h,l))

    φ = φ_of(ic,xs,t,params)

    Φ[inds...] = snap_to_surface(φ,xs,params)/h

    return

end
