"""
    AbstractInitialCondition

Supertype for initial data. A concrete subtype carries its physical
parameters as ordinary fields so `solve()` can pass it through setup and,
when requested, analytic boundary/error kernels without global state.

Every problem must provide `seed_fU(ic,xμ)`. Its default calls `fU`, so exact
solutions need only implement `fU`; initial-data-only problems override
`seed_fU` directly and need no analytic continuation in time. A
hyperboloidal problem additionally provides `hyperboloidal_seed_fU` and opts
in via `supports_hyperboloidal_layer`.

Optional overrides (defaults live in `src/solve.jl`):
- `has_reference_solution(ic)=true`, with `fU(ic,xμ)`, enables analytic
  vacuum error diagnostics. A non-vacuum model must opt in separately for
  the complete `(model,ic)` pair. A layer reference additionally opts in via
  `supports_hyperboloidal_reference` and implements `hyperboloidal_fU`.
- `outer_bc_fU(ic, xμ)`: the exact value `SAT_out` relaxes the outer radial
  boundary toward; defaults to `fU`. Only override this to `Zero` (or
  similar) as a deliberate, temporary stand-in when `fU` is expensive to
  evaluate repeatedly -- it makes the outer boundary condition physically
  wrong, so any accuracy/convergence result taken with it overridden is not
  meaningful (see `BinaryScalarChargeIC`'s `outer_bc` field for the
  supported way to do this).
- `∂tfU(ic,xμ)`: required together with `fU` when `excise=true`; an IC
  that supplies non-reference boundary data opts in via
  `supports_excision_boundary`.
- `φ_of`, `crossing_velocity`, `orbit_params`, `excision_safety_checks`:
  only needed if the IC has its own excision-boundary geometry/motion (see
  `BinaryScalarChargeIC` for a non-default example).
"""
abstract type AbstractInitialCondition end

"""
    state_type(ic) -> Type{<:StateVector}

The per-point state the problem evolves, and with it the evolved system:
`ScalarState` (the default) for the scalar wave, `PotentialState` for the
electromagnetic 4-potential. `solve` allocates every register from this, so
choosing the initial condition is all a user does to choose the system.
"""
state_type(::AbstractInitialCondition) = ScalarState

# Exact evolution data are optional. Initial-data-only problems default to
# false and need implement only seed_fU/hyperboloidal_seed_fU. Analytic
# manufactured solutions opt in so solve() evaluates its legacy error norms.
has_reference_solution(::AbstractInitialCondition) = false

# These capabilities are intentionally separate from the model-aware error
# reference trait. A non-vacuum model can invalidate a global manufactured
# solution while an IC still supplies the local analytic data needed by a
# finite outer SAT or an excision boundary. Excision is always an explicit
# opt-in because it also requires `partial_t fU`, not merely `fU`.
supports_finite_outer_boundary(ic::AbstractInitialCondition) =
    has_reference_solution(ic)
supports_excision_boundary(::AbstractInitialCondition) = false
supports_finite_outer_boundary(ic::AbstractInitialCondition,mass) =
    supports_finite_outer_boundary(ic)
supports_excision_boundary(ic::AbstractInitialCondition,mass) =
    supports_excision_boundary(ic)

# The layer evolution itself is independent of the interior source. An IC
# opts in when it can seed regular compact variables directly; analytic ICs
# may use the same method for diagnostics at scri, while initial-data-only
# ICs need not define an exact evolution at all.
supports_hyperboloidal_layer(::AbstractInitialCondition) = false

"""
    potential_layer_form(ic) -> AbstractPotentialLayerForm

The 4-potential layer formulation `ic` is written for; `CovectorPotential()`
unless the IC stores another. Only read for `PotentialState` problems that
are not `FourScalarIC` (which keeps the scalar layer equations).
"""
potential_layer_form(::AbstractInitialCondition) = CovectorPotential()
supports_hyperboloidal_reference(::AbstractInitialCondition) = false

# Hyperboloidal initial data normally use the same regular exact state as the
# error diagnostic. ICs with a deliberately different seed (for example a
# cold start) can override this without changing the layer equations.
hyperboloidal_seed_fU(ic,x_tau,coeff) = hyperboloidal_fU(ic,x_tau,coeff)
hyperboloidal_seed_safety_checks(::AbstractInitialCondition) = nothing

# Host-side validation of initial-data geometry after Params has fixed the
# actual cube size and spacing but before any arrays are allocated or seeded.
# Compact incident packets specialize this to guarantee exact zero data on
# every cube face and throughout the outer blocks.
initial_data_safety_checks(::AbstractInitialCondition,params,op) = nothing

"""
    AbstractInteriorFill

How the excised interior (`φ ≤ 0`) is supplied with the state and rate that
`excise_state_reset!` and `inner_rhs_update!` write there.
"""
abstract type AbstractInteriorFill end

"""
    ExactInterior

The IC's own analytic continuation fills the excised interior (`fU` for the
state, `∂tfU` for the rate). Requires `supports_excision_boundary(ic)`.
"""
struct ExactInterior <: AbstractInteriorFill end


"""
    ShellInterior

The excised interior is filled from shell 3's own volume solution (transfer
iii), by local tensor-product Lagrange interpolation in the shell's logical
coordinates -- `inner_shell_interp`, src/domain/inner_shell.jl.

**This is the point of the whole inner-shell design.** Extrapolation is what
this project measured as the source of its order deficit: the extrapolant is
hard-capped at the boundary closure order, the residual floor was identical
across two operators and three read floors, and the analytically EXACT rate was
no better than the extrapolated one. INTERPOLATED data behaved like exact data
instead (E42: degree-3 interpolation from a non-aligned auxiliary grid
reproduced the exact-interior ladder to 3-4% at every resolution). The shell
exists to supply that interpolant from a body-fitted grid.

⚠ Unlike the two SURFACE transfers it does NOT enter the energy estimate -- it
is an injection, not a penalty -- so the mortar's global construction is not
needed here and must not be assumed to be.

Requires `inner_shell = true` and a shell thick enough to contain the whole
fill band; both are asserted in `inner_shell_safety_checks`.
"""
struct ShellInterior <: AbstractInteriorFill end

# Defaults to the exact fill so every existing IC keeps its current behaviour
# byte for byte; only a problem with no analytic interior opts out.
interior_fill(::AbstractInitialCondition) = ExactInterior()

"""
    AbstractExcisionBC

Which incoming characteristic `SAT_line` relaxes the excision surface toward.
This is the boundary condition *at* the surface, and is independent of how
the interior behind it is filled (`AbstractInteriorFill`).
"""
abstract type AbstractExcisionBC end

"""
    ExactExcisionBC

The incoming characteristic is read off the IC's analytic solution at the
crossing point, so the surface is transparent and the evolution reproduces
`fU`. This is the manufactured-solution setup every existing convergence
test uses, and it requires `supports_excision_boundary(ic)`.
"""
struct ExactExcisionBC <: AbstractExcisionBC end

# The incident wave of the scattered-field formulation
# (src/ic/scattering_incident.jl). Declared here because the absorbing
# conditions below carry one: with an incident wave, a condition stated for
# the TOTAL field becomes, for the evolved scattered field, the same condition
# with the incident's residual as data.
abstract type AbstractIncidentWave end

"""
    NoIncident()

No incident wave: the evolved field is the total field and the absorbing
conditions are homogeneous. The default for every absorbing condition.
"""
struct NoIncident <: AbstractIncidentWave end

"""
    scattered_incident(ic) -> AbstractIncidentWave

The incident wave the diagnostics must add to the evolved field to form the
total field: `NoIncident()` unless `ic` evolves a scattered field.
"""
scattered_incident(ic) = NoIncident()

"""
    AbsorbingExcisionBC(; Z=1, Ω=0)

The scalar absorbing surface of arXiv:2612.12985's Sec. "Absorbing bodies"
(Eqs. absorbing-scalar, impedance-scalar): in the body's own frame,

    U^-_ξ = -κ U^+_ξ ,   κ = (1-Z)/(1+Z),   i.e.  u^μ∂_μψ + Z r^μ∂_μψ = 0,

with `U^+_ξ = k^μ∂_μψ`, `U^-_ξ = ℓ^μ∂_μψ` the null derivatives of the basis
(Eq. WT-basis) built from the worldtube normal `r^μ` (out of the domain) and
the material velocity

    ξ^μ = (1, v_b + Ω ẑ×(x - c)) ,

`c`, `v_b` the body's center and velocity and `Ω` its SPIN about its own
center. `Ω = Ω_b` (the orbital rate) makes `ξ` the helical Killing vector
`∂_t + Ω_b ∂_φ` (corotation); `Ω = 0` is the nonspinning, translating body.
Both are tangent to the worldtube (`ξ_r = 0`). `Z = 1` is the totally
absorbing body: no wave leaves its surface in its own frame.

Every point of the surface then obeys (Eq. Static-Flux with `ξ_r = 0`)

    r^μ T_μν ξ^ν = -(|ξ|/2)(1 - κ²)(U^+_ξ)² ≤ 0 ,

so the body absorbs energy in its own frame. For the corotating body `ξ` is
Killing, the helical charge `H = E - Ω_b J` can only fall, and the field can
gain energy only for `0 < ω < mΩ_b`.

Imposed through the SAT's LAB incoming field (`excision_incoming`, which
solves the condition for it): only that field changes, the lab outgoing and
transverse fields are the interior's. `ξ` must be timelike on the surface:
`|v_b + Ω ẑ×(x - c)| < 1`.

Carrying `Z` and `Ω` as *values* on one type, rather than splitting outflow
and impedance into two types, is deliberate: `excision_bc` is selected by a
runtime field, so every extra BC type widens a Union that reaches a
`@parallel` launch site. See `outer_edge_axis` (src/domain/connections.jl)
for what that cost the GPU backend once already.

`incident`, when not `NoIncident()`, makes this the condition of the
scattered-field formulation: the condition holds for the total field
`ψ_s + ψ_inc`, so the evolved scattered field `ψ_s` receives the incident's
residual as data (arXiv:2612.12985 Eq. scattered-bc). The incident is a TYPE
parameter, fixed by the IC's type, so it adds no runtime Union.
"""
struct AbsorbingExcisionBC{T<:Real,I<:AbstractIncidentWave} <: AbstractExcisionBC
    Z::T
    Ω::T
    incident::I
end
AbsorbingExcisionBC(Z::T, Ω::T) where {T<:Real} = AbsorbingExcisionBC(Z, Ω, NoIncident())
AbsorbingExcisionBC(; Z=one(Data.Number), Ω=zero(Data.Number), incident::AbstractIncidentWave=NoIncident()) =
    AbsorbingExcisionBC(promote(Data.Number(Z), Data.Number(Ω))..., incident)

"""
    RotatingMaxwellBC(; κ=0, θ=π, κg=0, Ω=0, data=false)

The electromagnetic boundary family of `MaxwellBC` on a MOVING worldtube, for
the 4-potential at shell 3's inner surface (`inner_shell_bc`), stated in the
body's own frame (arXiv:2612.12985 Sec. "Absorbing bodies", Eq. absorbing-em). The
adapted basis (`Eq:WT-normal` to `Eq:WT-basis`) uses the material velocity

    ξ^μ = (1, v_b + Ω ẑ×(x - c)) ,

`Ω` the spin about the body's own center: `Ω = Ω_b` (the orbital rate) is the
helical Killing vector `K = ∂_t + Ω_b ∂_φ` (corotation), `Ω = 0` the
nonspinning, translating body. Either is tangent to the worldtube, so
`ξ_r = 0`, `λ_± = |ξ|`, and the flux law becomes (for `ξ = K`, the helical
identity)

    r^μ T_μν ξ^ν = (|ξ|/16π)(κ² - 1) σ^ab W^+_a W^+_b ≤ 0.

Members (arXiv:2612.12985, after `Eq:EM-BCFamily`):
- `κ = 0` is the totally absorbing surface (`Z = 1`) in the body frame;
- `κ = (1-Z)/(1+Z)`, `θ = π` is an impedance `Z`;
- `κ = 1`, `θ = π` is a perfect conductor moving with the body, which dissipates nothing
  (the reflecting control).

The gauge sector is `C^BC = 0` and `ℓ·U^- = -κg k·U^+`, as for `MaxwellBC`.
The condition is imposed by solving for the lab-frame incoming characteristic
(see `SAT_inner` for `PotentialState`), so the shell's validated moving SAT is
unchanged. `ξ` must be timelike on the surface: `|v_b + Ω ẑ×(x - c)| < 1`.

`data = true` adds the exact solution's residual of the condition, so `fU`
solves the IBVP for every member. That is a test of the moving machinery, not
of the physics.

`incident`, when not `NoIncident()`, is the scattered-field formulation: the
condition holds for the total potential, so the evolved scattered potential
receives MINUS the incident's residual as data (arXiv:2612.12985 Eq. scattered-bc).
That is the opposite sign to `data = true`, which makes the evolved field
itself equal `fU`; the two cannot be combined.
"""
struct RotatingMaxwellBC{D,I<:AbstractIncidentWave} <: AbstractExcisionBC
    κ::Data.Number
    θ::Data.Number
    κg::Data.Number
    Ω::Data.Number
    incident::I
    function RotatingMaxwellBC(κ,θ,κg,Ω,data::Bool,incident::I=NoIncident()) where {I<:AbstractIncidentWave}
        @smart_assert abs(κ) <= 1 "|κ| > 1 injects radiative energy (got κ = $κ)"
        @smart_assert abs(κg) <= 1 "|κg| > 1 is outside the supported gauge-reflection range (got κg = $κg)"
        @smart_assert !(data && !(incident isa NoIncident)) "data=true (the evolved field equals fU) and an incident wave (the evolved field is the scattered part) are exclusive"
        return new{data,I}(Data.Number(κ),Data.Number(θ),Data.Number(κg),Data.Number(Ω),incident)
    end
end
RotatingMaxwellBC(; κ=0, θ=π, κg=0, Ω=0, data::Bool=false, incident::AbstractIncidentWave=NoIncident()) =
    RotatingMaxwellBC(κ,θ,κg,Ω,data,incident)

# Whether a boundary condition reads the IC's analytic solution.
consults_data(::AbstractExcisionBC) = true
consults_data(::AbsorbingExcisionBC) = false
consults_data(::RotatingMaxwellBC{D}) where {D} = D

"""
    excision_consults_data(ic, inner_shell) -> Bool

Whether an excised run of `ic` evaluates `fU`/`∂tfU` anywhere: at the Cartesian
excision surface (unless it is the shell interface), in the excised interior
(unless it is filled from the shell), or on the shell's inner surface. Only
then must `ic` supply equation-compatible analytic data.
"""
function excision_consults_data(ic, inner_shell::Bool)
    bc = excision_bc(ic)
    at_cut = !(bc isa InterfaceExcisionBC) && consults_data(bc)
    in_fill = !(interior_fill(ic) isa ShellInterior)
    on_shell = inner_shell && consults_data(inner_shell_bc(ic))
    return at_cut || in_fill || on_shell
end

# Defaults to the exact condition, so every existing problem is unchanged.
"""
    InterfaceExcisionBC

The excision surface is a two-sided SBP-SAT INTERFACE with the body-fitted
inner shell, not a physical boundary: the incoming characteristic is taken from
the shell's own solution, transferred across by the non-conforming mortar
(src/domain/mortar.jl), instead of from analytic data or an impedance model.

Carries no parameters -- the donor state arrives through `excision_incoming`'s
donor argument, not on the type, so this cannot multiply launch-site
specializations.
"""
struct InterfaceExcisionBC <: AbstractExcisionBC end

excision_bc(::AbstractInitialCondition) = ExactExcisionBC()

"""
    AbstractOuterBC

Which condition `SAT_out` imposes at the outer radial boundary of the
cubed-sphere shells. Selected by `outer_bc(ic)`; an IC that offers a choice
carries it as a TYPE parameter, so the kernel argument stays concrete.
"""
abstract type AbstractOuterBC end

"""
    ExactOuterBC

The incoming characteristic is taken from `outer_bc_fU(ic, xμ)` (the exact
solution, or zero for plain outflow). For a 4-potential state it is imposed
on every component `μ` separately, which with exact data is a valid
4-potential condition: every incoming `U^-_μ` is the exact one.
"""
struct ExactOuterBC <: AbstractOuterBC end

"""
    MaxwellBC(; κ=0, θ=0, κg=0, data=false)

The electromagnetic boundary family of arXiv:2612.12985 (Sec. "Boundary
Conditions / Electrodynamics"), for the 4-potential state at a static
boundary. The four incoming components of `U^-_μ` are set by

- the gauge constraint `C^BC = 0` (`Eq:ConstraintBC`), fixing `k^μ U^-_μ`;
- the gauge mode `l^μ U^-_μ = -κg k^μ U^+_μ` (`Eq:GaugeBC`);
- the radiative reflection `W^-_a = M_a^b W^+_b`, `M = κ R(θ)`
  (`Eq:EM-BCSolved`), fixing the two tangential components.

`κ = 0` is transparent, `(κ,θ) = (1,π)` a perfect conductor,
`(1,0)` its magnetic counterpart, `((1-Z)/(1+Z), π)` an impedance boundary.
`|κ| ≤ 1` makes the physical radiative flux outward or zero at a static
boundary. The supported gauge-reflection range is `|κg| ≤ 1`; both bounds
are asserted. These conditions do not by themselves establish an energy
estimate for the full potential system: its incoming fields also depend
on tangential derivatives. See the counterexample in `test_maxwell_bc.jl`.

`data = true` adds the exact solution's own residual of every condition,
`U^-_exact - Φ(U_exact)`, so that `outer_bc_fU` solves the IBVP for ANY
member of the family. That is a test of the family's stability and
consistency, not of its physics: a mis-wired `M` would cancel against itself.

`data` is the type parameter `D`, not a field: a runtime flag would make the
GPU kernel compile the `data = true` branch for every IC, including those
with no exact solution to read (`has_boundary_data(bc)` queries it).
"""
struct MaxwellBC{D} <: AbstractOuterBC
    κ::Data.Number
    θ::Data.Number
    κg::Data.Number
    function MaxwellBC(κ,θ,κg,data::Bool)
        @smart_assert abs(κ) <= 1 "|κ| > 1 injects radiative energy (got κ = $κ)"
        @smart_assert abs(κg) <= 1 "|κg| > 1 is outside the supported gauge-reflection range (got κg = $κg)"
        return new{data}(Data.Number(κ),Data.Number(θ),Data.Number(κg))
    end
end
MaxwellBC(; κ=0, θ=0, κg=0, data::Bool=false) = MaxwellBC(κ,θ,κg,data)
has_boundary_data(::MaxwellBC{D}) where {D} = D

outer_bc(::AbstractInitialCondition) = ExactOuterBC()

"""
    excision_geometry(ic) -> AbstractExcisionGeometry

Shape of the excised region this IC implies, and hence how many inner shells
exist and which level set is evaluated. `OneSphere` unless an IC says
otherwise, so every existing IC keeps the single-sphere level set and no
existing result moves. The markers themselves live in src/types.jl, because
`SAT_in` dispatches on them and is compiled well before this file.
"""
excision_geometry(::AbstractInitialCondition) = OneSphere()

"""
    inner_shell_bc(ic)

Excision BC for shell 3's INNER radial surface, which is a physical boundary
and never an interface.

⚠ This exists because `excision_bc(ic)` is a property of the INITIAL CONDITION,
while a run with `inner_shell=true` has TWO excision-like surfaces that need
DIFFERENT conditions: the Cartesian cut surface at `R3_out`, which becomes an
`InterfaceExcisionBC` coupling to the shell, and the shell's own inner surface
at `R3_in`, which is the absorber. Routing both through `excision_bc` would have
silently given the inner boundary an interface condition with a zero donor --
i.e. an absorber with the wrong impedance, failing quietly rather than loudly.

The branch is on a TYPE and so folds at compile time; it does not make the
kernel type-unstable.

⚠ **THE FALLBACK IS AN ABSORBER, AND THAT IS WRONG FOR AN ACCURACY TEST.** An
IC that selects `InterfaceExcisionBC` says what the Cartesian CUT surface does;
it says nothing about what the body at `R3_in` is. Forcing an absorber there is
right for the binary -- the body IS a horizon -- and wrong for a plane-wave
convergence ladder, where it makes the solution no longer the plane wave and
`final_L2_error` no longer an error but a scattered amplitude. An IC that has a
meaningful inner condition of its own should say so by overloading this, as
`PlaneWaveIC` does; the absorber remains the default only because it is the
safe answer when nothing is known.
"""
@inline inner_shell_bc(ic) =
    (b = excision_bc(ic); b isa InterfaceExcisionBC ? AbsorbingExcisionBC() : b)
