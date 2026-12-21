# Core types shared by every part of Wavezone: simulation parameters, the
# per-gridpoint state/geometry cell types, and small tensor-type aliases.
# Must be included before src/physics.jl and src/operators/*.jl, both of
# which reference StateVector/ThreeTensor/etc. at parse time.

"""
    AbstractHyperboloidalPlacement

Supertype of the placements of a hyperboloidal layer in the grid,
[`EmbeddedLayer`](@ref) and [`AlignedLayer`](@ref).
"""
abstract type AbstractHyperboloidalPlacement end

"""
    AlignedLayer()

Put the hyperboloidal layer on its own, second set of six patches, with `nr2` radial
points. The first set ends at the onset, which must be larger than `l`.
"""
struct AlignedLayer <: AbstractHyperboloidalPlacement end

"""
    EmbeddedLayer()

Start the hyperboloidal layer inside the outer patches, which then end at null infinity.
The onset must enclose the cube: `onset > sqrt(3)*l/2`.
"""
struct EmbeddedLayer <: AbstractHyperboloidalPlacement end

"""
    HyperboloidalLayerSpec(; onset, scri, placement=AlignedLayer())

A hyperboloidal layer from radius `onset` to future null infinity at radius `scri`. Pass
it to [`solve`](@ref) as `layer`.

`placement` is [`EmbeddedLayer`](@ref)`()`, which gives the smaller grid, or
[`AlignedLayer`](@ref)`()`. It changes the grid but not the equations.

```julia
layer = HyperboloidalLayerSpec(onset=90.0, scri=120.0, placement=EmbeddedLayer())
```
"""
struct HyperboloidalLayerSpec{P<:AbstractHyperboloidalPlacement,T<:Real}
    onset::T
    scri::T
    placement::P
    function HyperboloidalLayerSpec(onset::T,scri::T,placement::P) where {
            P<:AbstractHyperboloidalPlacement,T<:Real}
        @smart_assert isfinite(onset) && isfinite(scri) "layer radii must be finite"
        @smart_assert scri > onset "scri must lie outside the layer onset"
        return new{P,T}(onset,scri,placement)
    end
end

"""
    AbstractPotentialLayerForm

Supertype of the two ways to store the electromagnetic 4-potential in a hyperboloidal
layer. Fields inside the cube are the same for both.

- [`CovectorPotential`](@ref): components in the coordinates of the layer
- [`InertialPotential`](@ref): Cartesian components, each rescaled like a scalar field

The initial condition carries this choice, as its `layer` keyword.
"""
abstract type AbstractPotentialLayerForm end

"""
    CovectorPotential()

Store the 4-potential in the coordinates of the layer, without rescaling, in the Lorenz
gauge of the conformal metric ``g = \\Omega^2\\eta``.

Its diagnostic is [`MaxwellDiagnosticSpec`](@ref).
"""
struct CovectorPotential <: AbstractPotentialLayerForm end

"""
    InertialPotential()

Store the Cartesian components of the 4-potential, each rescaled like a scalar field,
``A_\\mu = \\Omega\\,\\phi_\\mu``, in the physical Lorenz gauge. arXiv:2612.12985 uses this form.

Its diagnostics are [`MaxwellScriDiagnosticSpec`](@ref) and
[`LayerEnergyDiagnosticSpec`](@ref).
"""
struct InertialPotential <: AbstractPotentialLayerForm end

function HyperboloidalLayerSpec(; onset, scri,
                                 placement::AbstractHyperboloidalPlacement=AlignedLayer())
    R = Data.Number(onset)
    S = Data.Number(scri)
    @smart_assert isfinite(R) && isfinite(S) "layer radii must be finite"
    @smart_assert S > R "scri must lie outside the layer onset"
    return HyperboloidalLayerSpec(R,S,placement)
end

"""Default derivative constraint damping floor γ2 (`Params.con_damp`), the production value."""
const DEFAULT_CON_DAMP = 0.1

"""
    Params

Simulation parameters (grid resolution, timestep, mass, excision-boundary
geometry, etc.), built via keyword-argument defaults (`@with_kw`) from
`solve()`'s own arguments. Threaded through every kernel that needs a
scalar simulation constant, rather than those kernels closing over
module-level globals.
"""
@with_kw struct Params
    n::Int64                                              # inner cube grid size
    nr::Int64         = n                                 # shell-1 radial extent
    nr2::Int64        = nr                                # shell-2 radial extent (independent, but legacy-compatible by default)
    l::Data.Number;                                       # coordinate length of inner cube sides
    Rout::Data.Number = 3l                              # outer radius of simulation
    hyperboloidal_layer::Bool = false                     # evolve a stationary, characteristic-preserving hyperboloidal layer
    embedded_layer::Bool = false                          # place the coefficient onset inside shell 1 rather than on a shell-1/shell-2 seam
    outer_layers::Bool = hyperboloidal_layer && !embedded_layer # allocate/evolve shell 2; embedded placement uses shell 1 itself
    Rout2::Data.Number = 2Rout                            # outer radius of shell 2 -- only meaningful when outer_layers=true; harmless unused default otherwise
    Rlayer::Data.Number = Rout                            # coefficient-transition onset; independent of grid topology
    Rscri::Data.Number = Rout2                            # compact radius of future null infinity
    h::Data.Number    = l/(n-1)                           # coordinate grid spacing
    hr::Data.Number   = l/(nr-1)                          # coordinate grid spacing
    h_layer::Data.Number = (Rscri-Rlayer)/(nr2-1)         # uniform rho spacing in an aligned hyperboloidal shell 2
    # Shell 1's radial map is r(u) = l/2 + a u + b u², u = (s-l/2)/(h(nr-1)) in
    # [0,1], b = Rout-l/2-a; `shell1_slope` is a = dr/du at the cube face. The
    # default a = h(nr-1) makes the face spacing exactly h, but then the MAP
    # depends on nr: a ladder whose nr is rounded from n solves on a
    # differently stretched grid at every rung, and the error constant jumps
    # with it (scalar DP52 ladder, 2026-10-23: local orders alternating 2 and
    # 8). Fixing a geometrically (e.g. 0.4l) keeps the continuum map identical
    # for any nr; the face spacing is then a/(nr-1) ≈ h.
    shell1_slope::Data.Number = h*(nr-1)
    # CFL-equivalent shell-1 spacing relative to the empirically calibrated
    # Rout=3l/2, nr=n map. The two corner factors account for the gnomonic
    # blend at the cube and sphere ends, against the face spacing σh and the
    # outer spacing (2(Rout-l/2)-a)/(nr-1); their reference value is 1/2,
    # hence the factors of 2. σ = a/(h(nr-1)) is 1 for the default slope, which
    # leaves all established Rout>=3l/2, nr=n timesteps unchanged.
    h_shell1_cfl::Data.Number = h*min(shell1_slope/(h*(nr-1)),
        2*(shell1_slope/(h*(nr-1)))*(one(Data.Number)-l/(2*(Rout-l/2))),
        2*(2*(Rout-l/2)/(h*(nr-1))-shell1_slope/(h*(nr-1)))
         *(one(Data.Number)-Rout/(3*(Rout-l/2))))
    CFL::Data.Number  = 0.3                               # CFL factor (probably should be around 0.25)
    # Embedded placement replaces this provisional value after its mapped
    # characteristic-speed bound has been evaluated during setup.
    ht::Data.Number   = CFL*(hyperboloidal_layer && !embedded_layer ? min(h_shell1_cfl,h_layer) : h)
    m::Data.Number    = 0.0                               # Klein-Gordon scalar mass (0 = standard massless wave equation)
    tmax::Data.Number                                     # maximum coordinate time
    nt::Int64         = round(Int64,tmax/ht, RoundUp)     # number of time steps to take
    excise::Bool      = true                              # enable the embedded inner excision boundary at all
    r_exc::Data.Number = l/14                             # excision sphere radius
    R_orbit::Data.Number = l/6                            # orbit radius of the excision sphere's center (0 = static, centered at the origin)
    ω::Data.Number    = R_orbit > 0 ? Data.Number(0.75)/R_orbit : zero(Data.Number)  # orbital angular frequency -- default gives max orbital speed = c/2 (wave speed = 1 in these units)
    # --- Shell 3: body-fitted inner shell (src/domain/inner_shell.jl) -------
    # Every field below is inert while inner_shell=false, which is the default
    # and the only setting any existing result was produced with.
    #
    # NOTE two natural-looking fields are deliberately ABSENT: `op_shell`
    # and `excision_geometry`. Params is a CONCRETE, non-parametric struct
    # threaded into every kernel, so an abstractly-typed field here would make
    # every kernel that unpacks it type-unstable. Both are dispatched types and
    # are passed alongside `op`/`ic` exactly as those already are -- and the
    # excision shape in particular already dispatches on `ic` through
    # `excision_level_set`, so it needs no new Params field at all.
    inner_shell::Bool = false                             # allocate/evolve shell 3
    # R3_in is the INPUT and R3_out the OUTPUT, not the other way round. R3_in
    # is the absorber -- the physical edge of the domain -- so it is fixed
    # across a convergence ladder. R3_out is the internal shell/cube seam,
    # derived per resolution by inner_shell_geometry as
    # min(R3_in + 2*bw*h, ceiling) so the collar keeps a fixed point count and
    # a spacing of h. Both must be passed explicitly; R3_in deliberately
    # defaults to 0 so that a caller who forgets trips
    # inner_shell_safety_checks' `R3_out > R3_in > 0` loudly. (An earlier
    # default of 0.474*R3_out was silently WRONG under this design: R3_out
    # varies per rung, so R3_in would have drifted with it and moved the
    # domain boundary between resolutions.)
    R3_in::Data.Number  = zero(Data.Number)               # absorber radius: shell 3's inner surface, and the physical domain boundary
    R3_out::Data.Number = zero(Data.Number)               # seam radius: shell 3's outer surface, and the Cartesian cut surface (unless shell_overlap)
    # How the shell couples to the cube. false: the cube's cut surface IS the
    # shell's outer surface (r_exc = R3_out), glued by the spherical-harmonic
    # mortar. true: OVERSET grids -- the cube's sphere sits inside the shell
    # (r_exc = R3_out - shell_gap*h, set in solve()), the shell's outer ring
    # takes the cube's interpolated state and the cube's crossings the shell's
    # (src/domain/overlap.jl).
    shell_overlap::Bool = false
    nr3::Int64        = 9                                 # shell-3 radial extent  -- set from inner_shell_geometry, not by hand
    na3::Int64        = 9                                 # shell-3 angular extent -- likewise
    max_cfl_penalty::Data.Number = Data.Number(1.5)       # budget for ht = min(cube,shell); the sized binary geometry costs 1.34 at its coarsest rung
    n_crossings::Int64 = 2                                # crossings of the excision surface per grid line; 2 for one sphere, 4 for two
    # How many body-fitted inner shells exist: `inner_shell_count` of the IC's
    # excision geometry. An Int and not the geometry marker itself, because
    # Params is a concrete non-parametric struct threaded into every kernel and
    # an abstractly-typed field would make every kernel that unpacks it
    # type-unstable -- the same reason `op_shell` and `excision_geometry` are
    # NOT Params fields. The allocators need only the count.
    n_shells::Int64 = 1
    # Orbital PHASE of excised body 1, so `excision_center` and an IC's own
    # body positions are ONE quantity rather than two that happen to agree.
    # `BinaryScalarChargeIC` places its charges at `ω t + φ` and `ω t + φ + π`;
    # without this the shells, the donor-slot labelling and the interior fill
    # would all be built at an angle the level set does not use, and nothing
    # would report a mismatch. Zero by default, so the single orbiting sphere
    # is untouched.
    φ_orbit::Data.Number = zero(Data.Number)
    # Isolated-shell validation configuration: impose the IC's own exact
    # condition at shell 3's OUTER radial surface instead of the mortar
    # interface. With the inner surface already carrying `SAT_inner`, this makes
    # the shell a well-posed problem ON ITS OWN -- which is what let the
    # co-moving advection term be evolved and measured (order 3.23) before the
    # interface, and its per-stage mortar rebuild, existed.
    #
    # RETAINED DELIBERATELY as a regression harness (decided 2026-10-06), not
    # because production uses it -- production never sets it. It is the only way
    # to exercise the shell's bulk, its shift term and its inner absorber
    # WITHOUT the mortar, so a regression in the shell alone can be separated
    # from one in the transfer. The cleanup that removed the other shell
    # switches kept this one for that reason.
    #
    # Defaults false, so no existing configuration changes; asserted
    # incompatible with a live mortar.
    shell_exact_outer::Bool = false
    # Boundary-localized constraint damping.
    # Each body carries a Gaussian ring on its distance d from the body centre,
    #   γ(x) = floor·(1 + (peak - 1)·Σ_k exp(-((d_k - damp_radius)/damp_width)²)),
    # with floor `con_damp` (src/core/rhs.jl) for the reduction constraints and
    # the gauge's γ0 for the EM gauge constraint. Lengths are physical, so the
    # profile is the same function on every rung. Peak 1 is the uniform
    # production damping, and the code path is then bit-identical.
    # See `damp_scale` (src/core/rhs.jl) and `damping_profile_checks` (solve.jl).
    damp_peak::Data.Number = one(Data.Number)          # γ2 (reduction constraints): peak/floor
    gauge_damp_peak::Data.Number = one(Data.Number)    # γ0 (EM gauge constraint): peak/floor
    damp_radius::Data.Number = zero(Data.Number)       # ring radius about each body centre
    damp_width::Data.Number = one(Data.Number)         # Gaussian width
    # Derivative (reduction) constraint damping floor γ2 in ∂tψi += γ2*(∂iψ - ψi), formerly the module
    # constant `con_damp = 0.1` (src/core/rhs.jl). A field so a run can choose it, e.g. γ2 = 0 to
    # reproduce undamped results; the default keeps every existing configuration bit-identical.
    con_damp::Data.Number = Data.Number(DEFAULT_CON_DAMP)
    # Artificial dissipation on ψ itself: 1 (production, see `Diss_select`), or 0 for the operators paper's scheme
    # (arXiv 2607.14403), which dissipated only ψi and Ψ. Read through `diss_select(params)`.
    diss_psi::Data.Number = one(Data.Number)
end

# Alias for symmetric 4 tensor
const StateTensor = SymmetricSecondOrderTensor{4,Data.Number,10}

# Alias for non-symmetric 4 tensor
const FourTensor = SecondOrderTensor{4,Data.Number,16}

const ThreeTensor = SecondOrderTensor{3,Data.Number,9}

const TwoTensor   = SymmetricSecondOrderTensor{2,Data.Number,3}

# Symmetric 3x3 tensor (6 independent components) -- used for the outer-shell
# inverse metric γ=inv(ΛᵀΛ), which is symmetric by construction (a Gram
# matrix), unlike the general (non-symmetric) ThreeTensor above.
const SymmetricThreeTensor = SymmetricSecondOrderTensor{3,Data.Number,6}

const SurfaceProjector = Tensor{Tuple{3,2},Data.Number,2}

# Alias for 3 vector
const ThreeVector = Tensor{Tuple{3},Data.Number,1,3}

# Alias for 4 vector: one free spacetime index, the per-component type of the
# electromagnetic 4-potential state.
const FourVector = Tensor{Tuple{4},Data.Number,1,4}

"""
    StateVector{T}

Per-gridpoint five-field first-order state. In the Cauchy blocks these are
the field `ψ`, its Cartesian gradient (`ψx`,`ψy`,`ψz`), and the
normal-projection variable `Ψ=-∂tψ`. In a hyperboloidal shell the same
storage slots hold `(u,D_X,D_Y,D_Z,P)`, where

    P = -(u_tau+b*D_n)/a.

The two meanings coincide exactly at the layer interface (`a=1,b=0`), so
the existing Runge-Kutta storage and radial SAT can be shared safely.

The component type `T` selects the evolved system:

- `T = Data.Number` (`ScalarState`): the scalar wave/Klein--Gordon field.
- `T = FourVector` (`PotentialState`): the electromagnetic 4-potential in
  generalized Lorenz gauge, the same system with a free index `μ` on every
  slot -- `ψ=A_μ`, `ψi=ψ_{iμ}=∂_i A_μ`, `Ψ=Ψ_μ=-n^α∂_α A_μ`.

The two systems share their principal part, so every derivative,
dissipation and SAT-lifting routine is written once against this type and
applies per component. Only code that contracts over `μ` (the gauge source,
the electromagnetic boundary conditions) dispatches on `T`. The positional
constructor infers `T` from its arguments, so `StateVector(∂tψ,...)` in a
kernel builds whichever state its inputs belong to.
"""
struct StateVector{T} <: FieldVector{5,T}
    ψ::T  # field
    ψx::T # x-derivative
    ψy::T # y-derivative
    ψz::T # z-derivative
    Ψ::T  # normal projection derivative
end

const ScalarState = StateVector{Data.Number}
const PotentialState = StateVector{FourVector}

# Numbers are converted to the working precision exactly as the former
# non-parametric `FieldVector{5,Data.Number}` did, so the scalar arithmetic
# path is unchanged.
@inline StateVector(ψ::Number,ψx::Number,ψy::Number,ψz::Number,Ψ::Number) =
    ScalarState(ψ,ψx,ψy,ψz,Ψ)
@inline StateVector(ψ::Tensorial.Vec{4},ψx::Tensorial.Vec{4},ψy::Tensorial.Vec{4},ψz::Tensorial.Vec{4},Ψ::Tensorial.Vec{4}) =
    PotentialState(ψ,ψx,ψy,ψz,Ψ)

# Elementwise results keep the state type when their element is a field
# component (a mask `StateVector(1,...)` times a potential state is a
# potential state); anything else (e.g. `isnan.(U)`) falls back to `SVector`,
# as for the former non-parametric type.
StaticArrays.similar_type(::Type{<:StateVector},::Type{T},::Size{(5,)}) where {T} =
    SVector{5,T}
StaticArrays.similar_type(::Type{<:StateVector},::Type{Data.Number},::Size{(5,)}) =
    ScalarState
StaticArrays.similar_type(::Type{<:StateVector},::Type{<:Tensorial.Vec{4}},::Size{(5,)}) =
    PotentialState

"""Element type of the state a problem evolves (`Data.Number` or `FourVector`)."""
state_eltype(::Type{StateVector{T}}) where {T} = T
state_eltype(U::StateVector) = state_eltype(typeof(U))

# Per-gridpoint geometry for a moving (excision) boundary point: physical
# position plus the three logical-coordinate tangent/normal directions.
struct BoundaryPoint <: FieldVector{5,ThreeVector}
    x::ThreeVector
    Xs::ThreeVector
    Xp::ThreeVector
    Xq::ThreeVector
    X::ThreeVector
end

"""
    HyperboloidalCoefficients

Stationary coefficients stored at each compactified shell point. `omega`
is the areal conformal factor, `ell = omega-rho*omega'`, and `a`,`b` give

    u_tau = -a*P - b*D_n.

`source` is `ell*Omega^(-3)*box_eta(Omega)`, the regular conformal-curvature
potential appearing with a minus sign in `P_tau`. The coefficients are
functions only of the physical compact radius `rho`. A grid-aligned layer
therefore stores one radial array, while an embedded layer evaluates the
same profile pointwise because `rho` varies across a logical grid plane.
"""
struct HyperboloidalCoefficients <: FieldVector{6,Data.Number}
    omega::Data.Number
    omega_prime::Data.Number
    ell::Data.Number
    a::Data.Number
    b::Data.Number
    source::Data.Number
end

Jacobian(B::BoundaryPoint) = ThreeTensor(B.Xs.data..., B.Xp.data..., B.Xq.data...)

# Static outer-shell geometry derived from a BoundaryPoint's Jacobian --
# precomputed once at setup (src/solve.jl) since Λ never changes after that,
# instead of recomputing Λi=Λ*inv(ΛᵀΛ) and sqrt(det(ΛᵀΛ)) from scratch on
# every RHS evaluation (formerly duplicated independently in ∂tO and BDiv at
# the center point, plus once per stencil neighbor inside every call to
# vs/vp/vq -- see src/core/rhs.jl, src/operators/abstract.jl,
# src/physics.jl). The inverse metric inv(ΛᵀΛ) itself is only ever needed as
# an intermediate to build Λi -- nothing downstream reads it directly (see
# physics.jl's vs/vp/vq, which pull the equivalent contraction out of Λi's
# own columns instead), so it isn't part of the returned/stored state. The
# metric ΛᵀΛ is symmetric by construction (a Gram matrix) -- annotating the
# @einsum output type lets Tensorial.jl skip computing the redundant half.
"""
    outer_geometry(Λxyz::BoundaryPoint) -> (Λi::SVector{9}, sqrtdetmetric)

Precomputes the outer-shell's curvilinear geometry (inverse-Jacobian `Λi`,
flattened to a plain `SVector` for `CellArray` storage, and `sqrt(det)` of
the induced metric) from a `BoundaryPoint`'s Jacobian, once at setup, since
neither depends on the solution and both are otherwise expensive to
recompute at every RHS evaluation.
"""
function outer_geometry(Λxyz::BoundaryPoint)
    J = Jacobian(Λxyz)
    η = one(ThreeTensor)
    metric = @einsum SymmetricThreeTensor J[i,a]*J[j,b]*η[i,j]
    invmetric = inv(metric)
    Λi = @einsum η[i,j]*J[j,a]*invmetric[a,b]
    sqrtdetmetric = sqrt(det(metric))
    # Λi is stored as a flat SVector, not a ThreeTensor: CellArray requires
    # its element type to be a Number/FieldArray/SArray, which a bare
    # Tensorial.Tensor (unlike this codebase's own FieldVector-derived
    # StateVector/BoundaryPoint) does not satisfy. Column-major, matching
    # ThreeTensor's own .data order (verified: Tensor{Tuple{3,3}}'s .data is
    # (t[1,1],t[2,1],t[3,1], t[1,2],t[2,2],t[3,2], t[1,3],t[2,3],t[3,3])) --
    # physics.jl's vs/vp/vq index this directly (columns 1/2/3 = elements
    # 1:3/4:6/7:9) with no conversion needed; rhs.jl's ∂tO converts the
    # center-point value back to a ThreeTensor for its @einsum use.
    return SVector{9,Data.Number}(Λi.data), sqrtdetmetric
end

###############################################################################################

# Some convenience values for these types
const NotANumber = StateVector(NaN,NaN,NaN,NaN,NaN)
const Infinity = StateVector(Inf,Inf,Inf,Inf,Inf)
const Zero = StateVector(0,0,0,0,0)
# Component mask multiplied into Dissipation's (inner cube) / BDissipation's
# (outer shell) output, letting each RHS kernel select which of the 5 state
# components actually receive artificial dissipation. Dissipation on ψ
# itself (not just ψx,ψy,ψz,Ψ) is what damps the non-propagating
# static-error mode left behind where a moving excision boundary slides past
# a grid point; kept as a
# named, GPU-safe StateVector constant so excluding specific components
# again is a one-line change here.
const Diss_select = StateVector(1,1,1,1,1)
# The mask the kernels apply: `Diss_select` with ψ's entry taken from `params.diss_psi` (1 in production, so the
# product is unchanged bit for bit; 0 reproduces the operators paper's ψ-undissipated scheme).
Base.@propagate_inbounds @inline diss_select(params) =
    StateVector(params.diss_psi, one(Data.Number), one(Data.Number), one(Data.Number), one(Data.Number))
const One = StateVector(1,1,1,1,1)

"""
Marker for the shape of the excised region, and hence how many inner shells
exist. `OneSphere` is the v1 configuration and the simplest one;
`TwoSpheres` (the moving binary, two shells, `phi = min(|x-c1|,|x-c2|) - R`)
and `HarmonicMeanLobes` (the existing `2 r1 r2/(r1+r2)` level set, which a
spherical annulus cannot wrap and which is therefore valid only with
`inner_shell = false`) are declared here so the dispatch shape is fixed.
"""
abstract type AbstractExcisionGeometry end

"""A single excised sphere. One inner shell. The v1 configuration."""
struct OneSphere <: AbstractExcisionGeometry end

"""Two excised spheres, one inner shell each. Requires the advection term (v2)."""
struct TwoSpheres <: AbstractExcisionGeometry end

"""The harmonic-mean two-lobe level set. Incompatible with `inner_shell=true`."""
struct HarmonicMeanLobes <: AbstractExcisionGeometry end

"""Number of inner shells implied by the excision geometry."""
inner_shell_count(::OneSphere)  = 1
inner_shell_count(::TwoSpheres) = 2
inner_shell_count(::HarmonicMeanLobes) = 0


allnan(X::StateVector) = all(isnan.((X.ψ,X.ψx,X.ψy,X.ψz,X.Ψ)))
anynan(X::StateVector) = any(isnan.((X.ψ,X.ψx,X.ψy,X.ψz,X.Ψ)))

@inline fψ(U::StateVector) = U.ψ
@inline fψ(φ::Data.Number) = φ   # lets make_inner_block (visualization/makie.jl) plot Φ (now a bare scalar array) with the same code path as a StateVector-typed grid

Base.@propagate_inbounds @inline function coord(ri,h,l)
    return  (ri.-1).*h .- l/2
end
