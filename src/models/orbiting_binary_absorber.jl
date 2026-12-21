"""
    OrbitingBinaryAbsorber(; alpha0, orbit_radius, core_radius,
                            outer_radius, omega, phase=0)

Two identical, compact volume absorbers on a circular binary orbit.  Their
centres are

```math
z_1(t)=R(cos(Omega t+phi_0),sin(Omega t+phi_0),0),
qquad z_2(t)=-z_1(t),
```

and the non-negative absorption coefficient is

```math
alpha(t,x)=alpha_0 [W(|x-z_1(t)|)+W(|x-z_2(t)|)].
```

`W` is one through `core_radius`, tapers to zero between `core_radius`
and `outer_radius`, and vanishes identically outside.  Its degree-15
smoothstep has seven zero derivatives at both ends, so the plateau/taper
profile is `C7`.  The constructor requires disjoint supports and places the
whole support inside the helical light cylinder.

The modeled equation is

```math
Box psi=alpha K psi,
K=partial_t+Omega partial_varphi,
```

where the code stores `Psi=-partial_t(psi)`.  Consequently

```math
K psi=-Psi+Omega(-y psi_x+x psi_y),
```

and `cartesian_source` adds `+alpha*Kpsi` only to the fifth first-order
equation.  All fields are backend-precision scalars, making the immutable
model safe to pass by value to CPU and GPU kernels.
"""
struct OrbitingBinaryAbsorber <: AbstractWaveModel
    alpha0::Data.Number
    orbit_radius::Data.Number
    core_radius::Data.Number
    outer_radius::Data.Number
    omega::Data.Number
    phase::Data.Number

    function OrbitingBinaryAbsorber(alpha0::Data.Number,
                                     orbit_radius::Data.Number,
                                     core_radius::Data.Number,
                                     outer_radius::Data.Number,
                                     omega::Data.Number,
                                     phase::Data.Number)
        @smart_assert isfinite(alpha0) "alpha0 must be finite"
        @smart_assert alpha0 >= 0 "alpha0 must be non-negative"
        @smart_assert isfinite(orbit_radius) && orbit_radius > 0 "orbit_radius must be finite and positive"
        @smart_assert isfinite(core_radius) && core_radius >= 0 "core_radius must be finite and non-negative"
        @smart_assert isfinite(outer_radius) && outer_radius > core_radius "outer_radius must be finite and exceed core_radius"
        @smart_assert outer_radius < orbit_radius "the two absorber supports must be disjoint: outer_radius < orbit_radius"
        @smart_assert isfinite(omega) "omega must be finite"
        @smart_assert isfinite(phase) "phase must be finite"
        @smart_assert abs(omega)*(orbit_radius+outer_radius) < 1 "the complete absorber support must lie strictly inside the helical light cylinder: abs(omega)*(orbit_radius+outer_radius) < 1"
        return new(alpha0,orbit_radius,core_radius,outer_radius,omega,phase)
    end
end

function OrbitingBinaryAbsorber(; alpha0,
                                  orbit_radius,
                                  core_radius,
                                  outer_radius,
                                  omega,
                                  phase=0)
    return OrbitingBinaryAbsorber(
        Data.Number(alpha0),Data.Number(orbit_radius),
        Data.Number(core_radius),Data.Number(outer_radius),
        Data.Number(omega),Data.Number(phase))
end

# Complement of the degree-15 C7 smoothstep.  Evaluation from the nearer
# endpoint retains the small, positive tail instead of subtracting two
# nearly equal floating-point numbers close to q=1.
Base.@propagate_inbounds @inline function _binary_absorber_window(
        distance_squared,core_radius,outer_radius)
    z = zero(distance_squared)
    distance_squared >= outer_radius^2 && return z
    distance_squared <= core_radius^2 && return one(distance_squared)

    distance = sqrt(distance_squared)
    q = (distance-core_radius)/(outer_radius-core_radius)
    qnear = q <= Data.Number(0.5) ? q : one(q)-q
    q2 = qnear*qnear
    q4 = q2*q2
    q8 = q4*q4
    step_near = (Data.Number(6435)*q8
                 -Data.Number(40040)*q8*qnear
                 +Data.Number(108108)*q8*q2
                 -Data.Number(163800)*q8*q2*qnear
                 +Data.Number(150150)*q8*q4
                 -Data.Number(83160)*q8*q4*qnear
                 +Data.Number(25740)*q8*q4*q2
                 -Data.Number(3432)*q8*q4*q2*qnear)
    window = q <= Data.Number(0.5) ? one(q)-step_near : step_near
    # Roundoff in the high-degree polynomial must not violate alpha>=0.
    return min(one(window),max(zero(window),window))
end

"""
    absorber_centers(model, t)

Return the two Cartesian centre positions as a pair of three-tuples.  The
centres corotate with the same `omega` that defines the helical derivative.
The tuple-only return type is allocation-free and device compatible.
"""
Base.@propagate_inbounds @inline function absorber_centers(
        model::OrbitingBinaryAbsorber,t)
    angle = model.omega*t+model.phase
    sine = sin(angle)
    cosine = cos(angle)
    xc = model.orbit_radius*cosine
    yc = model.orbit_radius*sine
    z = zero(xc)
    return ((xc,yc,z),(-xc,-yc,z))
end

"""
    absorber_coefficient(model, x, t)

Evaluate the compact, non-negative coefficient `alpha(t,x)`.  It is exactly
zero beyond the two `outer_radius` supports and equals `alpha0` on either
plateau (the constructor prevents the supports from overlapping).
"""
Base.@propagate_inbounds @inline function absorber_coefficient(
        model::OrbitingBinaryAbsorber,x,t)
    iszero(model.alpha0) && return zero(model.alpha0)

    centers = absorber_centers(model,t)
    x1,x2,x3 = x[1],x[2],x[3]
    c1,c2 = centers
    d1_squared = (x1-c1[1])^2+(x2-c1[2])^2+(x3-c1[3])^2
    d2_squared = (x1-c2[1])^2+(x2-c2[2])^2+(x3-c2[3])^2
    w1 = _binary_absorber_window(
        d1_squared,model.core_radius,model.outer_radius)
    w2 = _binary_absorber_window(
        d2_squared,model.core_radius,model.outer_radius)
    return model.alpha0*(w1+w2)
end

"""
    helical_derivative(model, U, x)

Evaluate `Kpsi=(partial_t+omega*partial_phi)psi` from the stored Cartesian
first-order state, using `Psi=-partial_t(psi)` and
`partial_phi=-y*partial_x+x*partial_y`.
"""
Base.@propagate_inbounds @inline function helical_derivative(
        model::OrbitingBinaryAbsorber,U,x)
    dphi_psi = -x[2]*U.ψx+x[1]*U.ψy
    return -U.Ψ+model.omega*dphi_psi
end

"""
    helical_dissipation_density(model, U, x, t)

Return the non-negative continuum density `alpha*(Kpsi)^2` entering the
helical balance law

```math
P_E-Omega P_J=-integral alpha (K psi)^2 d^3x.
```

This pointwise helper uses no grid quadrature and is safe in diagnostics or
device kernels.
"""
Base.@propagate_inbounds @inline function helical_dissipation_density(
        model::OrbitingBinaryAbsorber,U,x,t)
    alpha = absorber_coefficient(model,x,t)
    Kpsi = helical_derivative(model,U,x)
    return alpha*Kpsi^2
end

Base.@propagate_inbounds @inline function cartesian_source(
        model::OrbitingBinaryAbsorber,U,x,t,params)
    alpha = absorber_coefficient(model,x,t)
    iszero(alpha) && return Zero
    source = alpha*helical_derivative(model,U,x)
    z = zero(source)
    return StateVector(z,z,z,z,source)
end

function model_safety_checks(model::OrbitingBinaryAbsorber,
                             initial_data,params,op)
    support_extent = model.orbit_radius+model.outer_radius
    @smart_assert iszero(params.m) "the orbiting binary absorber currently supports the massless wave equation"
    @smart_assert !params.excise "the volume-absorber model requires excise=false; moving excision is a separate boundary model"
    @smart_assert support_extent < params.l/2 "the binary absorber must lie strictly inside the cube's inscribed sphere: orbit_radius+outer_radius < l/2"
    @smart_assert model.outer_radius < model.orbit_radius "the two absorber supports must remain disjoint"
    @smart_assert abs(model.omega)*support_extent < 1 "the complete absorber support must remain strictly inside the helical light cylinder"
    return nothing
end

# The matched injector assumes vacuum through its source annulus.  Traverse
# arbitrary nested binary compositions so this check cannot be bypassed by a
# different `CompositeWaveModel` tree shape.
_largest_absorber_extent(::AbstractWaveModel) = -Inf
_largest_absorber_extent(model::OrbitingBinaryAbsorber) =
    Float64(model.orbit_radius+model.outer_radius)
_largest_absorber_extent(model::CompositeWaveModel) = max(
    _largest_absorber_extent(model.first),
    _largest_absorber_extent(model.second))

_smallest_injector_radius(::AbstractWaveModel) = Inf
_smallest_injector_radius(model::IncomingMultipoleInjector) =
    Float64(model.inner_radius)
_smallest_injector_radius(model::CompositeWaveModel) = min(
    _smallest_injector_radius(model.first),
    _smallest_injector_radius(model.second))

function composite_model_safety_checks(model::CompositeWaveModel)
    absorber_extent = _largest_absorber_extent(model)
    injector_radius = _smallest_injector_radius(model)
    @smart_assert absorber_extent < injector_radius "every binary absorber must be disjoint from every incoming-wave injection annulus: orbit_radius+outer_radius < inner_radius"
    return nothing
end
