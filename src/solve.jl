# Top-level solve() API. `op`/`alg` are explicit positional arguments (SciML
# `solve(prob, alg)` convention) rather than fields of WaveProblem, since
# they're solver-method choices, not part of the problem definition.

"""
    WaveProblem(ic; model=VacuumWave(), l=100.0, Rout=3l, tmax=20.0)

The problem to solve: initial data, equation, domain and final time.

- `ic`: the initial condition, an [`AbstractInitialCondition`](@ref). It also selects
  the evolved system, scalar or electromagnetic.
- `model`: an [`AbstractWaveModel`](@ref) that adds sources inside the cube.
- `l`: side length of the central cube.
- `Rout`: outer radius of the grid. Leave it out when `solve` gets a hyperboloidal
  `layer`, which sets the radius itself.
- `tmax`: final time. The default is read from `WaveConfig.toml`.
"""
struct WaveProblem{IC<:AbstractInitialCondition,M<:AbstractWaveModel}
    ic::IC
    model::M
    l::Float64
    Rout::Union{Float64,Nothing}
    tmax::Float64
end
WaveProblem(ic::AbstractInitialCondition; model::AbstractWaveModel=VacuumWave(),
            l=100.0, Rout=nothing, tmax=default_tmax()) =
    WaveProblem(ic,model,Float64(l),Rout,Float64(tmax))
# Backward-compatible positional form from the pre-model API.
WaveProblem(ic::AbstractInitialCondition,l::Float64,
            Rout::Union{Float64,Nothing},tmax::Float64) =
    WaveProblem(ic,VacuumWave(),l,Rout,tmax)

"""
    WaveResult

The return value of [`solve`](@ref).

Errors are relative: each is divided by the same norm of the exact solution, over the
same grid points. They are `nothing` when the problem has no exact solution or when
`compute_error=false`.

- `final_L2_error`, `final_Linf_error`: error over the cube and the outer patches,
  including a hyperboloidal layer.
- `cartesian_L2_error`: error over the cube alone.
- `shell3_L2_error`: error over the body-fitted shells, or `nothing` without shells.
- `t_final`: the time reached.
- `state`: the final fields `(U, O, O2, O3, O4)` with `return_state=true`: the cube, the
  outer patches, the second set of patches and the body-fitted shells.

The other fields hold the requested diagnostics and are `nothing` otherwise:

- `radiation`: [`RadiationDiagnostics`](@ref)
- `interaction`: [`InteractionDiagnostics`](@ref)
- `slice_charges`: [`SliceChargeDiagnostics`](@ref)
- `absorber_flux`: [`AbsorberFluxDiagnostics`](@ref)
- `maxwell`: [`MaxwellDiagnostics`](@ref)
- `maxwell_scri`: [`MaxwellScriDiagnostics`](@ref)
- `layer_energy`: [`LayerEnergyDiagnostics`](@ref)
- `scri_error`: [`ScriErrorDiagnostics`](@ref)
"""
struct WaveResult
    final_L2_error::Union{Nothing,Float64}
    final_Linf_error::Union{Nothing,Float64}
    t_final::Float64
    radiation::Union{Nothing,RadiationDiagnostics}
    interaction::Union{Nothing,InteractionDiagnostics}
    slice_charges::Union{Nothing,SliceChargeDiagnostics}
    # APPENDED, never inserted -- the convenience constructors below are
    # positional, so a new field in the middle would silently reassign every
    # one of them (the same invariant registers.jl carries for the allocators).
    #
    # Shell 3's own relative L2, or `nothing` when there is no inner shell.
    # Deliberately NOT part of `final_L2_error`: see the error launch in the
    # stepping loop. `final_L2_error` covers the Cartesian cube and shell 1
    # in every configuration, so a run with a shell and a run without one
    # remain directly comparable, which is what the v1 ladder needs.
    shell3_L2_error::Union{Nothing,Float64}
    # The CARTESIAN CUBE's relative L2 on its own, excluding shell 1.
    #
    # `final_L2_error` sums cube AND shell 1, which makes the measured quantity
    # sensitive to shell 1's radial resolution -- and shell 1 defaults to
    # `nr = n`, i.e. 6*n^3 points and ~79% of all GPU work, while only needing
    # `nr > 2*bw`. Coarsening it to make a convergence ladder affordable is
    # exactly what INVALIDATED one sweep in this project: at `nr=9` shell 1
    # dominated and all four configurations agreed to eight significant
    # figures on a quantity that was RISING with resolution.
    #
    # Reporting the cube alone makes shell 1's contribution visible instead of
    # assumed, so its resolution can be cut deliberately and checked rather
    # than cut and hoped for. `last_L2_in` was already computed and discarded.
    cartesian_L2_error::Union{Nothing,Float64}
    # Work done by a SHARP absorbing excision surface, the boundary-condition
    # counterpart of `interaction`'s volume absorber. Appended, never inserted.
    absorber_flux::Union{Nothing,AbsorberFluxDiagnostics}
    # Host copies of the final state, `(U, O, O2, O3, O4)` for the cube and the
    # shells (placeholder-sized where a shell is disabled), or `nothing`
    # unless `solve(...; return_state=true)`. Appended, never inserted.
    state::Union{Nothing,NamedTuple}
    # Electromagnetic energy, gauge constraint, outer Poynting flux and Gauss
    # charges (src/diagnostics/maxwell.jl). Appended, never inserted.
    maxwell::Union{Nothing,MaxwellDiagnostics}
    # Electromagnetic radiation through scri (src/diagnostics/maxwell_scri.jl).
    # Appended, never inserted.
    maxwell_scri::Union{Nothing,MaxwellScriDiagnostics}
    # Energy budget and constraint monitors of an embedded layer
    # (src/diagnostics/layer_energy.jl). Appended, never inserted.
    layer_energy::Union{Nothing,LayerEnergyDiagnostics}
    # The scri plane against the exact layer state
    # (src/diagnostics/scri_error.jl). Appended, never inserted.
    scri_error::Union{Nothing,ScriErrorDiagnostics}
end
WaveResult(L2,Linf,t) = WaveResult(L2,Linf,t,nothing,nothing,nothing,nothing)
WaveResult(L2,Linf,t,radiation) =
    WaveResult(L2,Linf,t,radiation,nothing,nothing,nothing)
WaveResult(L2,Linf,t,radiation,interaction) =
    WaveResult(L2,Linf,t,radiation,interaction,nothing,nothing)
WaveResult(L2,Linf,t,radiation,interaction,slice_charges) =
    WaveResult(L2,Linf,t,radiation,interaction,slice_charges,nothing,nothing)
WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3) =
    WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,nothing)
WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian) =
    WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,nothing)
WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber) =
    WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber,nothing)
WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber,state) =
    WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber,state,nothing)
WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber,state,maxwell) =
    WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber,state,maxwell,nothing)
WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber,state,maxwell,mscri) =
    WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber,state,maxwell,mscri,nothing)
WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber,state,maxwell,mscri,layer) =
    WaveResult(L2,Linf,t,radiation,interaction,slice_charges,shell3,cartesian,absorber,state,maxwell,mscri,layer,nothing)

"""Host-resident copy of a (CPU or GPU) `CellArray`."""
function host_copy(A)
    B = CPUCellArray{eltype(A)}(undef, size(A)...)
    copy!(B.data, A.data)
    return B
end

"""
    excision_safety_checks(ic, params, op)

Geometry safety checks for the excision boundary, called unconditionally at
the top of `solve()`, dispatched on `ic` so an IC with a differently-shaped
excision level set (e.g. `BinaryScalarChargeIC`'s two-source surface) can
fully replace this default single-sphere check with its own asserts (see
`src/ic/binary_orbiting_charge.jl`'s override).

The default below only checks a genuinely *moving* excision boundary (gated
on `R_orbit>0`); the long-validated static (origin-centered) case is
unaffected.
"""
function excision_safety_checks(ic, params, op)

    @unpack excise, R_orbit, ω, ht, h, l, r_exc = params

    excise && R_orbit > 0 || return nothing

    # Boundary-motion CFL: the excision boundary must move no more than
    # ~1 grid cell per timestep, or ray_intersection's fixed-depth
    # crossing search (src/domain/cubed_sphere.jl) can miss the true
    # crossing entirely.
    @smart_assert R_orbit*ω*ht/h <= 1

    # Orbit/sphere resolution safeguard: a "slow branch" grid point can
    # sit up to (max_boundary_width+1) grid cells outside the true
    # excision surface, and ray_intersection's own crossing search then
    # walks up to (boundary_width+2) cells further from THAT point -- so
    # the farthest any array access can reach from the origin is
    # R_orbit + r_exc + (2*max_boundary_width+3)*h (triangle inequality
    # against the moving center, not just the sphere's own surface).
    @smart_assert l/2 - (R_orbit + r_exc) >= (2*max_boundary_width(op)+3)*h

    return nothing
end

"""
    orbit_params(ic, R_orbit)

Excision-boundary orbit parameters fed into `Params`. Default: just
`solve()`'s own `R_orbit` keyword (`Params`'s own default formula fills in
`ω` from it) -- the single-sphere behavior. An IC whose excision surfaces
move with their own prescribed orbit (e.g. `BinaryScalarChargeIC`) overrides
this so that orbit has exactly one source of truth: the IC's own fields,
also consumed directly by its `φ_of`/`crossing_velocity`.
"""
orbit_params(ic, R_orbit) = (R_orbit=R_orbit,)

"""
    seed_fU(ic, xμ)

What `solve()`'s t=0 seeding loops feed active grid points, as opposed to
`fU` (the ongoing exact/boundary-injection/error-comparison value used
everywhere else at every timestep). Defaults to `fU` itself; an IC may
override this to seed a different (e.g. simplified or cold-start) initial
field while still injecting the true solution at its excision boundaries
and using it for the error metric.
"""
seed_fU(ic, xμ) = fU(ic, xμ)

"""
    outer_bc_fU(ic, xμ)

The exact/analytic value `SAT_out` (`core/boundary.jl`) relaxes the outer
radial boundary toward. Defaults to `fU` itself -- the correct, physical
boundary condition. An IC whose `fU` is expensive (e.g.
`BinaryScalarChargeIC`'s retarded-time root solve) may override this to
return `Zero` instead, as a cheap stand-in for iterating on other parts of
a run -- but doing so makes the outer boundary condition physically wrong,
so it should never be the default and should be switched back to `fU`
before trusting any convergence/accuracy result.
"""
outer_bc_fU(ic, xμ) = fU(ic, xμ)

"""Conservative sum-of-coordinate-speeds bound for embedded shell 1."""
function embedded_coordinate_speed_bound(geom,params)
    @unpack n,nr = params
    max_axis = zero(Data.Number)
    max_sum = zero(Data.Number)
    rho_at_axis_max = zero(Data.Number)

    for block in 1:6,ri in 1:nr,pi in 1:n,qi in 1:n
        inds = (block,ri,pi,qi)
        C = geom.Hyper[inds...]
        nx,ny,nz = geom.Normal[inds...]
        K = geom.Λi[inds...]
        local_sum = zero(Data.Number)
        for first_index in (1,4,7)
            lx,ly,lz = K[first_index],K[first_index+1],K[first_index+2]
            mu = nx*lx+ny*ly+nz*lz
            lambda2 = lx^2+ly^2+lz^2
            disc = C.a*(C.ell*lambda2+(C.a-C.ell)*mu^2)
            root = sqrt(max(zero(Data.Number),disc))
            axis_speed = max(abs(C.b*mu+root),abs(C.b*mu-root))
            local_sum += axis_speed
            if axis_speed > max_axis
                max_axis = axis_speed
                x,y,z = geom.Λ[inds...].x.data
                rho_at_axis_max = sqrt(x^2+y^2+z^2)
            end
        end
        max_sum = max(max_sum,local_sum)
    end

    return (max_axis=max_axis,max_sum=max_sum,
            rho_at_axis_max=rho_at_axis_max)
end

"""
    absorber_kinematics_checks(ic, params)

The absorbing conditions (`AbsorbingExcisionBC`, `RotatingMaxwellBC`) build
their basis from the body's material velocity `v_b + Ω ẑ×(x - c)`, which must
be subluminal on the whole surface: `|v_b| + |Ω| R < 1`, `R` the absorbing
radius (shell 3's inner radius, or the cut radius without a shell).
"""
function absorber_kinematics_checks(ic, params)
    bcs = (excision_bc(ic), params.inner_shell ? inner_shell_bc(ic) : excision_bc(ic))
    for bc in bcs
        bc isa Union{AbsorbingExcisionBC,RotatingMaxwellBC} || continue
        R = params.inner_shell ? params.R3_in : params.r_exc
        vmax = abs(params.ω*params.R_orbit) + abs(bc.Ω)*R
        @smart_assert vmax < 1 "the absorbing surface moves at up to $vmax (|v_b| + |Ω| R) >= 1; its body-frame basis needs a subluminal surface"
    end
    return nothing
end

# Far below the discretization error; 1e-9 refused the DP9-4 n131 rung at 1.1e-9 (2026-11-03).
const DAMP_TOL = 1e-6

"""
    damping_profile_checks(params)

The boundary-localized damping (`damp_scale`, src/core/rhs.jl) is evaluated
from the bodies' current positions in the cube, from each body shell's OWN body
only, and not at all on the far boundaries (cube faces, the outer shells'
seams and outer surface, the layer), which keep the uniform floor. Each of
those shortcuts is exact only if the Gaussian ring has decayed there, so this
asserts that its excess `(peak-1)·bump` is below `DAMP_TOL` at
  * the cube faces, `d = l/2 - R_orbit` from the nearest body centre, which
    bounds every far boundary (all lie outside the cube);
  * any body-shell node seen from the OTHER body, `d >= 2 R_orbit - R3_out`.
"""
function damping_profile_checks(params)
    @unpack damp_peak, gauge_damp_peak, damp_radius, damp_width, l, R_orbit, excise = params
    (damp_peak == 1 && gauge_damp_peak == 1) && return nothing
    @smart_assert excise == true "a damping profile is centered on the excised bodies; it needs excise=true"
    @smart_assert damp_peak >= 0 && gauge_damp_peak >= 0 "damping peaks must be non-negative (got $damp_peak, $gauge_damp_peak)"
    @smart_assert damp_width > 0 && damp_radius >= 0 "damp_width must be positive and damp_radius non-negative"
    excess(d) = max(abs(damp_peak - 1), abs(gauge_damp_peak - 1))*
                (d > damp_radius ? exp(-((d - damp_radius)/damp_width)^2) : 1.0)
    dface = l/2 - R_orbit
    @smart_assert excess(dface) < DAMP_TOL "the damping ring reaches the cube faces ($(excess(dface)) > $DAMP_TOL at d = $dface), where the far boundaries use the uniform floor; narrow damp_width or reduce damp_radius"
    if params.n_crossings == 4
        R3o = params.inner_shell ? params.R3_out : params.r_exc
        dother = 2R_orbit - R3o
        @smart_assert excess(dother) < DAMP_TOL "the damping ring of one body reaches the other body's shell ($(excess(dother)) > $DAMP_TOL at d = $dother); the shells see only their own body's ring"
    end
    return nothing
end

# Thin wrapper around `_solve_impl`: `GC.gc(true)`/`CUDA.reclaim()` only free
# anything once `_solve_impl` has returned and its large arrays (`Us`, `Os`,
# `Λgeom`, `Φ`) have gone out of scope. Called inside its body, while those
# are still live local variables, they would do nothing.
"""
    solve(prob::WaveProblem, op, alg; kwargs...) -> WaveResult

Evolve `prob` to its final time.

`op` is the spatial operator, for example `Asymmetric(DP52())`, or a
[`WaveOperator`](@ref) that combines several. `alg` is the time integrator, for example
`RK53()`.

```julia
prob = WaveProblem(PlaneWaveIC(); tmax=5.0)
result = solve(prob, Asymmetric(DP52()), RK53();
               n=32, CFL=0.3, excise=false, save=false)
result.final_L2_error
```

# Resolution and time step

- `n`: grid points along each side of the cube, and along the angular directions of the
  outer patches. Without it, `res` from 1 to 6 selects `n` from 81 to 181.
- `nr=n`: radial points of the outer patches.
- `nr2=nr`: radial points of the second set of patches, which only an aligned layer uses.
- `CFL`: sets the time step. The default is read from `WaveConfig.toml`. Its meaning
  depends on the grid: the step is `CFL*h` on the plain grid, and `CFL*h` divided by the
  largest sum of coordinate speeds with an embedded layer.

# Equation

- `m`: Klein-Gordon mass. The default is read from `WaveConfig.toml`. It must be zero with
  a hyperboloidal layer.
- `layer`: a [`HyperboloidalLayerSpec`](@ref), to extend the grid to null infinity.
- `con_damp=0.1`: damping rate ``\\gamma_2`` of the derivative constraint.
- `damp_peak=1`, `gauge_damp_peak=1`, `damp_radius`, `damp_width`: multiply the derivative
  and gauge damping by up to these peaks in a Gaussian ring around each excised body.

# Excision

- `excise=true`: cut the excised region out of the cube.
- `r_exc=l/14`: radius of the excised sphere.
- `R_orbit=0`: radius of the sphere's circular orbit; zero keeps it at the centre.
- `ω=0.75/R_orbit`: angular velocity of the orbit.

Initial conditions for binaries set the orbit themselves.

# Body-fitted shells

- `inner_shell=false`: surround each excised body with its own spherical grid. The initial
  condition must support this.
- `R3_in`, `R3_out`: inner and outer radius of the shells. Both are required.
- `nr3=9`, `na3=9`: radial and angular points of the shells.
- `shell_glue`: coupling to the cube, `:overlap` for overlapping grids or `:mortar` for a
  shared surface.
- `shell_gap=4`: width of the overlap in grid cells. The radius of the hole in the cube is
  then `R3_out - shell_gap*h`, and `r_exc` must not be given.
- `max_cfl_penalty=1.5`: stop with an error if the shells would shorten the time step by
  more than this factor.

# Diagnostics

- `compute_error`: compare with the exact solution. By default this happens whenever there
  is one.
- `error_every`: time steps between error samples. The default gives about 100 samples.
- `scri_diagnostics`: a [`ScriDiagnosticSpec`](@ref)
- `interaction_diagnostics`: an [`InteractionDiagnosticSpec`](@ref)
- `slice_charge_diagnostics`: a [`SliceChargeDiagnosticSpec`](@ref)
- `absorber_flux_diagnostics`: an [`AbsorberFluxDiagnosticSpec`](@ref)
- `layer_energy_diagnostics`: a [`LayerEnergyDiagnosticSpec`](@ref)
- `scri_error_diagnostics`: a [`ScriErrorDiagnosticSpec`](@ref)
- `maxwell_diagnostics`: a [`MaxwellDiagnosticSpec`](@ref)
- `maxwell_scri_diagnostics`: a [`MaxwellScriDiagnosticSpec`](@ref)

# Output

- `save=true`: write an HDF5 file to `outdir="3D_wave_data"`.
- `checkpoint_file`: append every error sample to this text file as it is taken.
- `history_prefix`: append the radiation and surface-flux samples to text files that start
  with this prefix; see [`read_live_history`](@ref). `history_meta` is added to their
  header.
- `visualize=false`: draw frames of the equatorial plane in `framedir="frame_output"`,
  every `frame_every` steps.
- `return_state=false`: return the final fields in `result.state`.

# Expert options

- `discrete_seed=true`: start from discrete gradients of the initial field, so that the
  constraints vanish on the grid at the start. `false` uses the exact derivatives.
- `shell1_slope`: radial slope of the grid map at the surface of the cube. The default
  depends on `nr`. Fix it in convergence studies where `nr` is not proportional to `n`.
- `diss_psi=true`: apply the scheme's dissipation to the field itself as well as to its
  derivatives. `false` gives the scheme of arXiv:2607.14403.

The keywords `hyperboloidal_layer`, `outer_layers` and `Rout2` are an older way to set up
an aligned layer; use `layer` instead. `mortar_L`, `mortar_theta`, `mortar_cadence` and
`shell_exact_outer` exist for testing the shell coupling.
"""
function solve(prob::WaveProblem, op::Union{AbstractSpatialOperator,WaveOperator}, alg::AbstractRKAlgorithm; kwargs...)
    try
        return _solve_impl(prob, op, alg; kwargs...)
    finally
        GC.gc(true)
        USE_GPU && CUDA.reclaim()
    end
end

function _solve_impl(prob::WaveProblem, op::Union{AbstractSpatialOperator,WaveOperator}, alg::AbstractRKAlgorithm;
               res::Integer=default_res(), n::Union{Int,Nothing}=nothing, CFL::Float64=default_CFL(),
               nr::Union{Int,Nothing}=nothing, nr2::Union{Int,Nothing}=nothing,
               shell1_slope::Union{Real,Nothing}=nothing,
               discrete_seed::Bool=true,
               m::Float64=default_mass(),
               visualize::Bool=false, save::Bool=true, excise::Bool=true, R_orbit::Float64=0.0,
               r_exc::Union{Float64,Nothing}=nothing,
               outer_layers::Bool=false, hyperboloidal_layer::Bool=false,
               layer::Union{Nothing,HyperboloidalLayerSpec}=nothing,
               Rout2::Union{Float64,Nothing}=nothing,
               frame_every::Union{Int,Nothing}=nothing,
               error_every::Union{Int,Nothing}=nothing,
               compute_error::Union{Bool,Nothing}=nothing,
               scri_diagnostics::Union{Nothing,ScriDiagnosticSpec}=nothing,
               interaction_diagnostics::Union{Nothing,InteractionDiagnosticSpec}=nothing,
               slice_charge_diagnostics::Union{Nothing,SliceChargeDiagnosticSpec}=nothing,
               absorber_flux_diagnostics::Union{Nothing,AbsorberFluxDiagnosticSpec}=nothing,
               maxwell_diagnostics::Union{Nothing,MaxwellDiagnosticSpec}=nothing,
               maxwell_scri_diagnostics::Union{Nothing,MaxwellScriDiagnosticSpec}=nothing,
               layer_energy_diagnostics::Union{Nothing,LayerEnergyDiagnosticSpec}=nothing,
               scri_error_diagnostics::Union{Nothing,ScriErrorDiagnosticSpec}=nothing,
               checkpoint_file::Union{String,Nothing}=nothing,
               history_prefix::Union{String,Nothing}=nothing,
               history_meta::String="",
               inner_shell::Bool=false, mortar_L::Int=0,
               mortar_theta::Union{Symbol,Float64}=:auto,
               shell_exact_outer::Bool=false,
               # How the inner shell couples to the cube: `:mortar` (the cube's
               # cut surface is the shell's outer surface, r_exc = R3_out) or
               # `:overlap` (overset grids: the cube's
               # sphere sits `shell_gap` cells inside the shell, r_exc is
               # derived as R3_out - shell_gap*h; src/domain/overlap.jl).
               shell_glue::Union{Symbol,Nothing}=nothing, shell_gap::Real=4,
               # The shifted-shell characteristic conditions. ON by default:
               # they are what the SBP energy estimate demands once the grid
               # velocity is a shift (a BC wherever a speed is negative, tau
               # scaled by |c_X|), and both reduce to the unshifted scheme
               # EXACTLY at v=0, which is what keeps the static path
               # bit-identical. See SAT_inner for the derivation.
               # WHEN the moving mortar is re-derived. `:stage` is the only
               # cadence that matches the excision it couples to -- see the
               # rebuild block in the time loop for the measurement.
               mortar_cadence::Symbol=:stage,
               # Orbital angular frequency override. Params' default ties it to
               # R_orbit as 0.75/R_orbit, which PINS the orbital speed at
               # R_orbit*ω = 0.75 however R_orbit is varied -- so a velocity
               # study is impossible without this. `nothing` keeps the default.
               ω::Union{Nothing,Float64}=nothing,
               R3_out::Union{Float64,Nothing}=nothing,
               R3_in::Union{Float64,Nothing}=nothing,
               nr3::Union{Int,Nothing}=nothing, na3::Union{Int,Nothing}=nothing,
               max_cfl_penalty::Union{Float64,Nothing}=nothing,
               return_state::Bool=false,
               # Boundary-localized constraint damping (Params damp_*): a
               # Gaussian ring of radius damp_radius and width damp_width about
               # each body, peaking at damp_peak (γ2) and gauge_damp_peak (γ0)
               # times the uniform value. Peaks of 1 are the uniform damping.
               damp_peak::Real=1.0, gauge_damp_peak::Real=1.0,
               damp_radius::Real=0.0, damp_width::Real=1.0,
               con_damp::Real=DEFAULT_CON_DAMP, diss_psi::Bool=true,
               outdir::String="3D_wave_data", framedir::String="frame_output")

    wop = op isa WaveOperator ? op : WaveOperator(op)
    ic = prob.ic
    model = prob.model
    equation_mass = Data.Number(m)
    reference_available = has_reference_solution(model,ic,equation_mass)
    do_error = isnothing(compute_error) ? reference_available : compute_error

    @smart_assert isfinite(prob.l) && prob.l > 0 "l must be finite and positive"
    @smart_assert isfinite(prob.tmax) && prob.tmax > 0 "tmax must be finite and positive"
    @smart_assert isfinite(CFL) && CFL > 0 "CFL must be finite and positive"
    @smart_assert isfinite(m) "mass must be finite"
    @smart_assert isfinite(con_damp) && con_damp >= 0 "con_damp (the γ2 floor) must be finite and non-negative"
    @smart_assert !do_error || reference_available "compute_error=true requires an analytic reference for the complete model/initial-data pair"
    @smart_assert isnothing(checkpoint_file) || do_error "checkpoint_file records analytic errors and requires compute_error=true"
    @smart_assert !USE_GPU || isbitstype(typeof(model)) "GPU wave models must be immutable isbits values"

    t = zero(Data.Number)

    resolved_n = isnothing(n) ? (81,101,121,141,161,181)[res] : n #(76,96,116,136,156,176)[res]
    @smart_assert resolved_n > 1 "n must be at least 2"
    resolved_nr = isnothing(nr) ? resolved_n : nr
    resolved_nr2 = isnothing(nr2) ? resolved_nr : nr2
    @smart_assert resolved_nr > 1 "nr must be at least 2"
    @smart_assert resolved_nr2 > 1 "nr2 must be at least 2"
    @smart_assert resolved_n > 2*max(max_boundary_width(wop.inner),
                                     max_boundary_width(wop.outer)) "n is too small for the selected Cartesian/angular SBP closures"
    @smart_assert resolved_nr > 2*max_boundary_width(wop.outer) "nr is too small for the selected outer radial SBP closure"

    # Resolve the host-side layer description before constructing the isbits
    # Params value carried into kernels. The historical boolean/Rout/Rout2
    # spelling remains an aligned-placement compatibility path.
    @smart_assert isnothing(layer) || !hyperboloidal_layer "pass either layer=HyperboloidalLayerSpec(...) or hyperboloidal_layer=true, not both"
    layer_spec = if !isnothing(layer)
        layer
    elseif hyperboloidal_layer
        onset = isnothing(prob.Rout) ? 3*prob.l/2 : prob.Rout
        scri = isnothing(Rout2) ? onset+3*prob.l/4 : Rout2
        HyperboloidalLayerSpec(onset=onset,scri=scri,placement=AlignedLayer())
    else
        nothing
    end
    have_layer = !isnothing(layer_spec)
    embedded_layer = have_layer && layer_spec.placement isa EmbeddedLayer
    aligned_layer = have_layer && layer_spec.placement isa AlignedLayer
    @smart_assert !have_layer || embedded_layer || aligned_layer "unsupported hyperboloidal layer placement"
    @smart_assert isnothing(scri_diagnostics) || have_layer "scri diagnostics require a hyperboloidal layer"
    @smart_assert !(embedded_layer && outer_layers) "embedded placement uses shell 1 and cannot be combined with outer_layers=true"
    @smart_assert isnothing(interaction_diagnostics) || !excise "Cartesian interaction diagnostics currently require excise=false; excision needs cut-cell weights and an inner-boundary flux"
    diagnostic_specs = (
        scri_diagnostics,interaction_diagnostics,slice_charge_diagnostics)
    diagnostic_names = ("scri","interaction","slice-charge")
    for first in 1:2, second in first+1:3
        a,b = diagnostic_specs[first],diagnostic_specs[second]
        (a === nothing || b === nothing) && continue
        rotation_scale = max(1.0,abs(a.rotation_rate),abs(b.rotation_rate))
        @smart_assert abs(a.rotation_rate-b.rotation_rate) <=
            16*eps(Float64)*rotation_scale "$(diagnostic_names[first]) and $(diagnostic_names[second]) diagnostics must use the same rotation_rate"
        normalization_scale = max(1.0,abs(a.normalization),
                                  abs(b.normalization))
        @smart_assert abs(a.normalization-b.normalization) <=
            16*eps(Float64)*normalization_scale "$(diagnostic_names[first]) and $(diagnostic_names[second]) diagnostics must use the same normalization"
    end

    if !isnothing(layer)
        @smart_assert isnothing(Rout2) "layer.scri replaces the legacy Rout2 keyword"
        expected_radius = embedded_layer ? layer_spec.scri : layer_spec.onset
        @smart_assert isnothing(prob.Rout) || prob.Rout == expected_radius "WaveProblem.Rout conflicts with layer geometry; omit Rout when using layer=..."
    end

    have_shell2 = outer_layers || aligned_layer
    resolved_Rout = have_layer ?
        (embedded_layer ? layer_spec.scri : layer_spec.onset) : prob.Rout
    resolved_Rout2 = have_layer ? layer_spec.scri : Rout2
    resolved_Rlayer = have_layer ? layer_spec.onset :
        (isnothing(resolved_Rout) ? 3*prob.l : resolved_Rout)
    resolved_Rscri = have_layer ? layer_spec.scri :
        (isnothing(resolved_Rout2) ? 2*resolved_Rlayer : resolved_Rout2)

    @smart_assert !aligned_layer || resolved_Rout > prob.l "aligned placement requires onset>l so shell 1 remains nonsingular"
    @smart_assert !have_layer || resolved_Rscri > resolved_Rlayer "scri must exceed the hyperboloidal onset"
    @smart_assert !embedded_layer || resolved_Rlayer > sqrt(3)*prob.l/2 "embedded onset must strictly enclose the Cartesian cube"
    # ⚠ The SAME condition applies to shell 1 in EVERY placement, not only the
    # embedded one: shell 1 runs from the cube's surface out to `Rout`, so a
    # `Rout` inside the cube's corner radius folds the map. Until this assert
    # existed that configuration ran and produced NaN in silence -- found by
    # setting Rout=150 with l=200 for a convergence ladder and getting NaN from
    # the EXACT-interior reference, which has nothing to do with the shell.
    # (on `resolved_Rlayer`, not `resolved_Rout`: the latter is `prob.Rout`
    # verbatim and is `nothing` whenever the caller took the default, while
    # `resolved_Rlayer` is shell 1's actual outer radius in every placement.)
    @smart_assert resolved_Rlayer > sqrt(3)*prob.l/2 "shell 1's outer radius $(resolved_Rlayer) is inside the Cartesian cube's corner radius $(sqrt(3)*prob.l/2); the map folds and the run produces NaN"
    # Shell 1's map r(u) = l/2 + a u + b u² is monotone iff 0 < a < 2(Rout-l/2).
    # The slope is nr-derived unless the caller fixes it (Params' shell1_slope).
    resolved_shell1_slope = isnothing(shell1_slope) ? prob.l/(resolved_n-1)*(resolved_nr-1) : Float64(shell1_slope)
    @smart_assert resolved_shell1_slope > 0 "shell1_slope must be positive, got $(resolved_shell1_slope)"
    shell1_Rout = something(resolved_Rout, 3*prob.l)      # Params' default Rout
    @smart_assert resolved_shell1_slope < 2*(shell1_Rout-prob.l/2) "shell 1's radial slope $(resolved_shell1_slope) makes its map fold (needs < 2(Rout-l/2) = $(2*(shell1_Rout-prob.l/2))); reduce nr or shell1_slope, or increase the grid outer radius"

    common_kwargs = merge(
        (n=resolved_n,nr=resolved_nr,nr2=resolved_nr2,l=prob.l,CFL=CFL,
         shell1_slope=resolved_shell1_slope,
         m=m,tmax=prob.tmax,excise=excise,outer_layers=have_shell2,
         hyperboloidal_layer=have_layer,embedded_layer=embedded_layer,
         Rlayer=resolved_Rlayer,Rscri=resolved_Rscri),
        orbit_params(ic,R_orbit),
        isnothing(ω) ? NamedTuple() : (ω=ω,),
        (damp_peak=Data.Number(damp_peak),gauge_damp_peak=Data.Number(gauge_damp_peak),
         damp_radius=Data.Number(damp_radius),damp_width=Data.Number(damp_width),
         con_damp=Data.Number(con_damp),diss_psi=Data.Number(diss_psi)),
    )
    rout_kwargs = isnothing(resolved_Rout) ? NamedTuple() : (Rout=resolved_Rout,)
    # Default glue: the overset coupling wherever there is a coupling to choose
    # (the shell is on, the cube's cut surface is its interface, and the
    # shell's outer surface is not closed with exact data); otherwise :mortar,
    # which in those configurations is the legacy no-op/exact path.
    shell_glue = something(shell_glue,
        inner_shell && !shell_exact_outer && excision_bc(ic) isa InterfaceExcisionBC ? :overlap : :mortar)
    @smart_assert shell_glue in (:mortar,:overlap) "shell_glue must be :mortar or :overlap, got :$shell_glue"
    shell_overlap = shell_glue === :overlap
    @smart_assert !shell_overlap || inner_shell "shell_glue=:overlap couples the inner shell to the cube; it needs inner_shell=true"
    @smart_assert !shell_overlap || !shell_exact_outer "shell_exact_outer closes the shell's outer surface with exact data, so there is no coupling to choose; drop shell_glue=:overlap"
    @smart_assert !shell_overlap || !isnothing(R3_out) "shell_glue=:overlap derives the cube's sphere from the shell's outer radius: pass R3_out"
    @smart_assert !shell_overlap || isnothing(r_exc) "under shell_glue=:overlap the cube's sphere is derived as R3_out - shell_gap*h; do not pass r_exc"
    @smart_assert !shell_overlap || shell_gap > 0 "shell_gap must be positive (cells), got $shell_gap"
    # Overset: the cube's sphere sits shell_gap cells inside the shell.
    r_exc_resolved = shell_overlap ? R3_out - Float64(shell_gap)*prob.l/(resolved_n-1) : r_exc
    rexc_kwargs = isnothing(r_exc_resolved) ? NamedTuple() : (r_exc=r_exc_resolved,)
    rout2_kwargs = isnothing(resolved_Rout2) ? NamedTuple() : (Rout2=resolved_Rout2,)
    # Shell 3. Each is omitted when unset so Params' own default expression
    # runs. Note R3_in and R3_out are BOTH required when inner_shell=true:
    # R3_in is the fixed physical boundary, R3_out the per-resolution seam
    # from inner_shell_geometry. Neither has a usable default.
    shell3_kwargs = (; inner_shell=inner_shell, shell_exact_outer=shell_exact_outer,
                     shell_overlap=shell_overlap,
                     (isnothing(R3_out) ? NamedTuple() : (R3_out=R3_out,))...,
                     (isnothing(R3_in)  ? NamedTuple() : (R3_in=R3_in,))...,
                     (isnothing(nr3)    ? NamedTuple() : (nr3=nr3,))...,
                     (isnothing(na3)    ? NamedTuple() : (na3=na3,))...,
                     (isnothing(max_cfl_penalty) ? NamedTuple() : (max_cfl_penalty=max_cfl_penalty,))...,
                     # Both DERIVED from the IC's excision geometry, never
                     # passed by a caller: they must agree with the level set,
                     # and a caller who set one of them inconsistently would get
                     # a silently wrong donor layout rather than an error.
                     # `n_crossings` is 4 for two spheres because a grid line
                     # can meet both; see mortar_donor_slot.
                     n_shells = inner_shell_count(excision_geometry(ic)),
                     n_crossings = 2*max(1, inner_shell_count(excision_geometry(ic))))
    params = Params(;common_kwargs...,rout_kwargs...,rexc_kwargs...,rout2_kwargs...,shell3_kwargs...)

    @unpack n,nr,nr2,l,Rout,Rout2,Rlayer,Rscri,h,CFL,ht,m,tmax,nt,
            r_exc,R_orbit,ω,outer_layers,hyperboloidal_layer,
            embedded_layer,inner_shell,nr3,na3,R3_in,R3_out,
            max_cfl_penalty = params

    damping_profile_checks(params)
    excise && absorber_kinematics_checks(ic, params)

    @smart_assert !hyperboloidal_layer || iszero(m) "the conformally regular hyperboloidal layer supports only m=0"
    @smart_assert !hyperboloidal_layer || supports_hyperboloidal_layer(ic) "$(typeof(ic)) has no regular hyperboloidal initial-data implementation$(state_type(ic) === PotentialState && !(ic isa FourScalarIC) ? " for the $(typeof(potential_layer_form(ic))) layer" : "")"
    @smart_assert !do_error || !hyperboloidal_layer || supports_hyperboloidal_reference(ic) "$(typeof(ic)) has no analytic reference implementation in regular hyperboloidal variables; use compute_error=false or implement that capability"
    @smart_assert !outer_layers || Rout2 > Rout "Rout2 must exceed Rout when shell 2 is enabled"
    @smart_assert !outer_layers || nr2 > 2*max_boundary_width(wop.outer) "nr2 is too small for the selected shell-2 radial SBP closure"
    @smart_assert !excise || !excision_consults_data(ic,inner_shell) || supports_excision_boundary(ic,m) "$(typeof(ic)) does not provide equation-compatible fU/dt-fU data, and its excision consults analytic data (an exact excision BC, the exact interior fill, or data on the inner shell); use excise=false, a data-free excision, or implement that capability"
    @smart_assert have_layer || supports_finite_outer_boundary(ic,m) "$(typeof(ic)) does not provide equation-compatible finite-radius outer-boundary data; use a hyperboloidal layer or implement that capability"

    # The 4-potential system (src/models/gauge.jl). Each refusal names the
    # property it protects; lift it when that property is implemented.
    S_ic = state_type(ic)
    gauge = gauge_source(ic)
    @smart_assert gauge isa LorenzGauge || S_ic === PotentialState "a gauge source H and gauge-constraint damping only exist for the 4-potential state; $(typeof(ic)) evolves $(S_ic)"
    # The inner shells store CO-MOVING coordinates, so the shell kernels have
    # no physical position at which to evaluate H(x^α), and in those
    # accelerating coordinates the gauge constraint is not the flat-block
    # expression the damping uses.
    # Damping alone is supported in the body shells: they keep INERTIAL-basis
    # components (only the coordinates co-move, slices t' = t), so n_ν and C are
    # the flat ones and γ0 n_ν C is the cube's term (`∂tO`, `∂tO_shift`). A
    # nonzero H is not: the shell kernels read H at the node's t = 0 position.
    @smart_assert gauge isa Union{LorenzGauge,DampedGauge{LorenzGauge}} || !inner_shell "a nonzero gauge source H needs each node's current physical position, which the body-shell kernels do not have (they read the t = 0 geometry); $(typeof(gauge)) has one. Damping alone (DampedGauge(LorenzGauge(); γ0)) is supported"
    # Maxwell diagnostics reconstruct F with the metric of each block.
    # Scalar radiation/injection diagnostics have a different field scaling.
    @smart_assert isnothing(maxwell_diagnostics) || S_ic === PotentialState "Maxwell diagnostics need the 4-potential state; $(typeof(ic)) evolves $(S_ic)"
    @smart_assert isnothing(maxwell_diagnostics) || !(have_layer && ic isa FourScalarIC) "FourScalarIC evolves four conformal scalars in the layer, not a Maxwell covector"
    is_potential = S_ic === PotentialState && !(ic isa FourScalarIC)
    # The two 4-potential layer formulations store different fields in the
    # layer (types.jl, AbstractPotentialLayerForm), so each layer diagnostic
    # reads exactly one of them.
    inertial_layer = have_layer && is_potential && potential_layer_form(ic) isa InertialPotential
    @smart_assert !is_potential || isnothing(scri_diagnostics) "ScriDiagnosticSpec uses scalar radiation variables; use MaxwellDiagnosticSpec for the potential system"
    @smart_assert !is_potential || isnothing(interaction_diagnostics) "InteractionDiagnosticSpec uses the scalar source model, not Maxwell fields"
    @smart_assert !is_potential || !have_layer || isnothing(slice_charge_diagnostics) "use MaxwellDiagnosticSpec for electromagnetic charges on hyperboloidal slices"
    @smart_assert isnothing(maxwell_diagnostics) || !inertial_layer "MaxwellDiagnosticSpec reconstructs F from compact covector components; the InertialPotential() layer uses MaxwellScriDiagnosticSpec and LayerEnergyDiagnosticSpec"
    @smart_assert isnothing(maxwell_scri_diagnostics) || S_ic === PotentialState "Maxwell scri diagnostics need the 4-potential state; $(typeof(ic)) evolves $(S_ic)"
    @smart_assert isnothing(maxwell_scri_diagnostics) || have_layer "Maxwell scri diagnostics require a hyperboloidal layer"
    @smart_assert isnothing(maxwell_scri_diagnostics) || !is_potential || inertial_layer "MaxwellScriDiagnosticSpec reads the news of rescaled inertial components; the CovectorPotential() layer reports scri flux through MaxwellDiagnosticSpec"
    @smart_assert isnothing(scri_error_diagnostics) || embedded_layer "the scri error diagnostic reads shell 1's outer face, so it needs the embedded layer placement"
    @smart_assert isnothing(scri_error_diagnostics) || supports_hyperboloidal_reference(ic) "$(typeof(ic)) has no exact layer state to compare the scri plane against"
    # The budget is written for one layer block: shell 1, ending at scri.
    @smart_assert isnothing(layer_energy_diagnostics) || embedded_layer "the layer energy budget needs a layer whose scri is shell 1's outer face (the embedded placement)"
    @smart_assert isnothing(layer_energy_diagnostics) || !is_potential || inertial_layer "the layer energy budget is the Killing energy of four conformally coupled scalars; it applies to the InertialPotential() layer, not the CovectorPotential() one"
    @smart_assert !(outer_bc(ic) isa MaxwellBC) || S_ic === PotentialState "MaxwellBC is a boundary condition on the 4-potential; $(typeof(ic)) evolves $(S_ic)"
    # CovectorPotential() layers evaluate a prescribed gauge source at compact
    # coordinates. In the InertialPotential() layer a gauge source must fall
    # off like Ω³; only H = 0 there is implemented (src/models/gauge.jl).
    @smart_assert !inertial_layer || gauge_vanishes_in_layer(gauge) "the InertialPotential() layer assumes a gauge source H that vanishes in the hyperboloidal layer (a nonzero H must fall off like Ω³, not implemented); $(typeof(gauge)) does not"
    @smart_assert S_ic === ScalarState || ic isa FourScalarIC || iszero(m) "the 4-potential system is massless (no Proca term); got m=$m"
    @smart_assert S_ic === ScalarState || ic isa FourScalarIC || supports_potential_state(model) "Cartesian source models are written for the scalar field; $(typeof(model)) has no 4-potential form"

    initial_data_safety_checks(ic,params,wop)
    inner_shell_safety_checks(ic,params,wop.inner)
    hyperboloidal_layer && hyperboloidal_seed_safety_checks(ic)

    VISUAL = visualize

    # Array allocations
    if USE_GPU

        Us,Os,Λgeom,Φ,U_CPU,O_CPU,Λgeom_CPU,Φ_CPU,Os2,Λgeom2,O2_CPU,Λgeom2_CPU,
            Os3,Λgeom3,O3_CPU,Λgeom3_CPU,Ubar,Ubar_CPU,Ws3,
            Os4,Λgeom4,O4_CPU,Λgeom4_CPU,Ws4 = GPU_allocations(alg,params; S=state_type(ic))

        Un = Us[1]
        On = Os[1]
        On2 = Os2[1]
        On3 = Os3[1]

    else

        Us,Os,Λgeom,Φ,Os2,Λgeom2,Os3,Λgeom3,Ubar,Ws3,Os4,Λgeom4,Ws4 = CPU_allocations(alg,params; S=state_type(ic))

        Un = Us[1]
        On = Os[1]
        On2 = Os2[1]
        On3 = Os3[1]

    end

    # Excision geometry is absent from the ordinary scattering path. When it
    # is enabled, this setup launch gives frame 0 and the first reset a valid
    # level set; subsequent stages refresh it at their own stage time.
    if excise
        @parallel (1:length(Φ)) Φ_update!(Φ,ic,params,t)

        # ⚠ STAGE IT TO THE HOST. `mortar_setup` below reads
        # `USE_GPU ? Φ_CPU : Φ`, and this is the ONLY thing that populates
        # `Φ_CPU` before it. Without it the mortar is built against an
        # UNINITIALIZED host array: no cell reads negative, the cut set comes
        # back EMPTY, and the moment fit dies with "Gram is not positive
        # definite ... with 0 points". GPU-only, so the CPU-pinned suite
        # cannot see it -- this copy used to ride inside the extrapolation
        # setup audit and was lost with it when that was retired.
        @static if USE_GPU
            copy!(Φ_CPU.data, Φ.data)
        end
    end

    Threads.@threads for xi in 1:n

        for yi in 1:n, zi in 1:n

            ri = (xi,yi,zi)
            x,y,z = coord(ri,h,l)

            xμ = @Vec [t,x,y,z]

            if USE_GPU
                U_CPU[xi,yi,zi] = seed_fU(ic,xμ)
            else
                Un[xi,yi,zi] = seed_fU(ic,xμ)
            end

        end

    end

    Threads.@threads for ri in 1:nr

        for block in 1:6, pi in 1:n, qi in 1:n

            inds = (block,ri,pi,qi)

            x,y,z = cube_to_sphere_face_point(params,inds)

            xμ = @Vec [t,x,y,z]

            # In embedded placement shell 1 is the compact domain itself.
            # Its profile is pointwise because rho varies across a logical
            # radial plane of the cube-to-sphere transition. Select the
            # endpoint exactly so the analytic scri branch is guaranteed.
            rho = sqrt(x^2+y^2+z^2)
            rho_coeff = embedded_layer && ri == nr ? Rscri : rho

            if USE_GPU
                Λxyz = outer_Jacobian(params,xμ,inds)
                Λgeom_CPU.Λ[block,ri,pi,qi] = Λxyz
                Λgeom_CPU.Λi[block,ri,pi,qi], Λgeom_CPU.SqrtDetMetric[block,ri,pi,qi] = outer_geometry(Λxyz)
                if embedded_layer
                    Cxyz = hyperboloidal_coefficients(params,rho_coeff)
                    Λgeom_CPU.Hyper[block,ri,pi,qi] = Cxyz
                    Λgeom_CPU.Normal[block,ri,pi,qi] = SVector{3,Data.Number}(x/rho,y/rho,z/rho)
                    O_CPU[block,ri,pi,qi] = hyperboloidal_seed_fU(ic,xμ,Cxyz)
                else
                    O_CPU[block,ri,pi,qi] = seed_fU(ic,xμ)
                end
            else
                Λxyz = outer_Jacobian(params,xμ,inds)
                Λgeom.Λ[block,ri,pi,qi] = Λxyz
                Λgeom.Λi[block,ri,pi,qi], Λgeom.SqrtDetMetric[block,ri,pi,qi] = outer_geometry(Λxyz)
                if embedded_layer
                    Cxyz = hyperboloidal_coefficients(params,rho_coeff)
                    Λgeom.Hyper[block,ri,pi,qi] = Cxyz
                    Λgeom.Normal[block,ri,pi,qi] = SVector{3,Data.Number}(x/rho,y/rho,z/rho)
                    On[block,ri,pi,qi] = hyperboloidal_seed_fU(ic,xμ,Cxyz)
                else
                    On[block,ri,pi,qi] = seed_fU(ic,xμ)
                end
            end
        end

    end

    # Shell 2 is either the legacy finite-radius Cauchy buffer or the regular
    # compact layer. In the latter case every coordinate/Jacobian below is
    # compact X=rho*n and the exact state is evaluated directly in (tau,X),
    # including at Omega=0; physical r is never formed.
    if outer_layers

        if hyperboloidal_layer
            for ri in 1:nr2
                rho = hyperboloidal_layer_radius(params,ri)
                if USE_GPU
                    Λgeom2_CPU.Hyper[ri] = hyperboloidal_coefficients(params,rho)
                else
                    Λgeom2.Hyper[ri] = hyperboloidal_coefficients(params,rho)
                end
            end
        end

        Threads.@threads for ri in 1:nr2

            for block in 1:6, pi in 1:n, qi in 1:n

                inds = (block,ri,pi,qi)

                x,y,z = hyperboloidal_layer ? hyperboloidal_layer_face_point(params,inds) : cube_to_sphere_face_point2(params,inds)

                xμ = @Vec [t,x,y,z]

                if USE_GPU
                    O2_CPU[block,ri,pi,qi] = hyperboloidal_layer ? hyperboloidal_seed_fU(ic,xμ,Λgeom2_CPU.Hyper[ri]) : seed_fU(ic,xμ)
                    Λxyz = hyperboloidal_layer ? hyperboloidal_layer_Jacobian(params,xμ,inds) : outer_Jacobian2(params,xμ,inds)
                    Λgeom2_CPU.Λ[block,ri,pi,qi] = Λxyz
                    Λgeom2_CPU.Λi[block,ri,pi,qi], Λgeom2_CPU.SqrtDetMetric[block,ri,pi,qi] = outer_geometry(Λxyz)
                else
                    On2[block,ri,pi,qi] = hyperboloidal_layer ? hyperboloidal_seed_fU(ic,xμ,Λgeom2.Hyper[ri]) : seed_fU(ic,xμ)
                    Λxyz = hyperboloidal_layer ? hyperboloidal_layer_Jacobian(params,xμ,inds) : outer_Jacobian2(params,xμ,inds)
                    Λgeom2.Λ[block,ri,pi,qi] = Λxyz
                    Λgeom2.Λi[block,ri,pi,qi], Λgeom2.SqrtDetMetric[block,ri,pi,qi] = outer_geometry(Λxyz)
                end
            end

        end

    end

    # Shell 3: the body-fitted inner shell. Structurally parallel to the
    # `outer_layers` block above and, like it, entirely skipped when its flag
    # is off -- the registers are 1-deep placeholders in that case and must
    # never be written (they are `undef`, and writing them would make the
    # bit-identity checks nondeterministic).
    #
    # No `Hyper`/`Normal`: shell 3 is never hyperboloidal, which is why its
    # geometry bundle is the 3-field flat shape.
    if inner_shell

        # Each shell's geometry is built ONCE, at ITS body's position at `t=0`.
        # Rigid translation leaves the Jacobian columns untouched, so only the
        # base point goes stale, and the per-body `xoff` (src/core/rhs.jl)
        # restores it everywhere a position is read.
        #
        # Two bodies are the SAME geometry at different centres, so this is one
        # loop and not a second block. The host tuple's entries have identical
        # types, so it unrolls without a branch.
        for si in 1:params.n_shells

            centerS  = excision_center(t,params,si)
            # ⚠ THE HOST-STAGING NAMES ARE SELECTED INSIDE `if USE_GPU`, NOT
            # HOISTED HERE. `O3_CPU`/`Λgeom3_CPU`/... are assigned only by the
            # GPU branch of the allocator destructuring, so on CPU they are
            # undefined LOCALS. `? :` is lazy, so the danger is not that both
            # branches run -- it is that this assignment sits OUTSIDE any
            # `USE_GPU` guard, so whichever branch it takes is evaluated on
            # every backend. Hoisting them broke every `inner_shell=true` run on
            # CPU with `UndefVarError: O3_CPU not defined in local scope`, while
            # the GPU path was untouched. Same family as the `Phi_CPU`/`Φ_CPU`
            # bug: a name that exists on one backend only, referenced where both
            # backends reach it.
            OnS      = si == 1 ? On3 : Os4[1]
            ΛgeomS   = si == 1 ? Λgeom3 : Λgeom4

            Threads.@threads for ri in 1:nr3

                for block in 1:6, pi in 1:na3, qi in 1:na3

                    inds = (block,ri,pi,qi)

                    x,y,z = inner_shell_face_point(params,inds,centerS)

                    xμ = @Vec [t,x,y,z]

                    Λxyz = outer_Jacobian3(params,xμ,inds,centerS)

                    if USE_GPU
                        OS_CPU   = si == 1 ? O3_CPU : O4_CPU
                        ΛgeomS_C = si == 1 ? Λgeom3_CPU : Λgeom4_CPU
                        OS_CPU[block,ri,pi,qi] = seed_fU(ic,xμ)
                        ΛgeomS_C.Λ[block,ri,pi,qi] = Λxyz
                        ΛgeomS_C.Λi[block,ri,pi,qi], ΛgeomS_C.SqrtDetMetric[block,ri,pi,qi] = outer_geometry(Λxyz)
                    else
                        OnS[block,ri,pi,qi] = seed_fU(ic,xμ)
                        ΛgeomS.Λ[block,ri,pi,qi] = Λxyz
                        ΛgeomS.Λi[block,ri,pi,qi], ΛgeomS.SqrtDetMetric[block,ri,pi,qi] = outer_geometry(Λxyz)
                    end
                end

            end

        end

        center3 = excision_center(t,params,1)

    end

    # Discretely consistent initial data (src/core/discrete_seed.jl): every block's ψ_i becomes the discrete gradient its RHS
    # measures the derivative constraint with, so that constraint starts at
    # zero; a 4-potential's gauge constraint keeps its pointwise value.
    if discrete_seed
        target = is_potential ? seed_gauge_target(ic) : :none
        repair_flat = Val(target)
        repair_layer = Val(is_potential && potential_layer_form(ic) isa InertialPotential ? target : :none)
        seed_gauge = gauge_source(ic)
        Φ_host = excise ? (USE_GPU ? Φ_CPU : Φ) : nothing
        discrete_seed_cube!(USE_GPU ? U_CPU : Un,Φ_host,wop.inner,params,repair_flat,seed_gauge,t)
        if USE_GPU
            if embedded_layer
                discrete_seed_layer!(O_CPU,Λgeom_CPU.Λi,inds->Λgeom_CPU.Hyper[inds...],inds->Λgeom_CPU.Normal[inds...],
                                     wop.outer,params,nr,n,repair_layer)
            else
                discrete_seed_shell!(O_CPU,Λgeom_CPU.Λ,Λgeom_CPU.Λi,wop.outer,params,nr,n,repair_flat,seed_gauge,t)
            end
            if outer_layers
                hyperboloidal_layer ?
                    discrete_seed_layer!(O2_CPU,Λgeom2_CPU.Λi,inds->Λgeom2_CPU.Hyper[inds[2]],
                                         inds->compact_radial_normal(Λgeom2_CPU.Λi[inds...]),
                                         wop.outer,params,nr2,n,repair_layer) :
                    discrete_seed_shell!(O2_CPU,Λgeom2_CPU.Λ,Λgeom2_CPU.Λi,wop.outer,params,nr2,n,repair_flat,seed_gauge,t)
            end
            if inner_shell
                discrete_seed_shell!(O3_CPU,Λgeom3_CPU.Λ,Λgeom3_CPU.Λi,wop.outer,params,params.nr3,params.na3,repair_flat,seed_gauge,t)
                params.n_shells >= 2 &&
                    discrete_seed_shell!(O4_CPU,Λgeom4_CPU.Λ,Λgeom4_CPU.Λi,wop.outer,params,params.nr3,params.na3,repair_flat,seed_gauge,t)
            end
        else
            if embedded_layer
                discrete_seed_layer!(On,Λgeom.Λi,inds->Λgeom.Hyper[inds...],inds->Λgeom.Normal[inds...],
                                     wop.outer,params,nr,n,repair_layer)
            else
                discrete_seed_shell!(On,Λgeom.Λ,Λgeom.Λi,wop.outer,params,nr,n,repair_flat,seed_gauge,t)
            end
            if outer_layers
                hyperboloidal_layer ?
                    discrete_seed_layer!(On2,Λgeom2.Λi,inds->Λgeom2.Hyper[inds[2]],
                                         inds->compact_radial_normal(Λgeom2.Λi[inds...]),
                                         wop.outer,params,nr2,n,repair_layer) :
                    discrete_seed_shell!(On2,Λgeom2.Λ,Λgeom2.Λi,wop.outer,params,nr2,n,repair_flat,seed_gauge,t)
            end
            if inner_shell
                discrete_seed_shell!(On3,Λgeom3.Λ,Λgeom3.Λi,wop.outer,params,params.nr3,params.na3,repair_flat,seed_gauge,t)
                params.n_shells >= 2 &&
                    discrete_seed_shell!(Os4[1],Λgeom4.Λ,Λgeom4.Λi,wop.outer,params,params.nr3,params.na3,repair_flat,seed_gauge,t)
            end
        end
    end

    if USE_GPU
        copy!(On.data, O_CPU.data); copy!(Un.data, U_CPU.data)
        copy!(Λgeom.Λ.data, Λgeom_CPU.Λ.data)
        copy!(Λgeom.Λi.data, Λgeom_CPU.Λi.data)
        copy!(Λgeom.SqrtDetMetric.data, Λgeom_CPU.SqrtDetMetric.data)
        if embedded_layer
            copy!(Λgeom.Hyper.data,Λgeom_CPU.Hyper.data)
            copy!(Λgeom.Normal.data,Λgeom_CPU.Normal.data)
        end
        if outer_layers
            copy!(On2.data, O2_CPU.data)
            copy!(Λgeom2.Λ.data, Λgeom2_CPU.Λ.data)
            copy!(Λgeom2.Λi.data, Λgeom2_CPU.Λi.data)
            copy!(Λgeom2.SqrtDetMetric.data, Λgeom2_CPU.SqrtDetMetric.data)
            hyperboloidal_layer && copy!(Λgeom2.Hyper.data, Λgeom2_CPU.Hyper.data)
        end
        if inner_shell
            copy!(On3.data, O3_CPU.data)
            copy!(Λgeom3.Λ.data, Λgeom3_CPU.Λ.data)
            copy!(Λgeom3.Λi.data, Λgeom3_CPU.Λi.data)
            copy!(Λgeom3.SqrtDetMetric.data, Λgeom3_CPU.SqrtDetMetric.data)
            if params.n_shells >= 2
                copy!(Os4[1].data, O4_CPU.data)
                copy!(Λgeom4.Λ.data, Λgeom4_CPU.Λ.data)
                copy!(Λgeom4.Λi.data, Λgeom4_CPU.Λi.data)
                copy!(Λgeom4.SqrtDetMetric.data, Λgeom4_CPU.SqrtDetMetric.data)
            end
        end
    end

    # The non-conforming (mortar) interface. Built HERE and not in the allocators:
    # `nA` is the size of the cut set, known only once `Phi` is realized (just
    # above) and shell 3's Jacobian is built (just above that) -- both AFTER
    # CPU_allocations/GPU_allocations run. It is host-only and joins the
    # `shells` bundle, so no kernel signature changes.
    #
    # This is the build at the body's INITIAL position. A static body never
    # needs another; a moving one is re-derived once per step by
    # `mortar_rebuild`, in the time loop below. The invariant half of the
    # mortar -- everything on the ring side -- comes from HERE in both cases.
    # `shell_exact_outer` is the ISOLATED-shell configuration: the outer radial
    # surface takes the IC's own exact condition instead of the interface, so no
    # mortar is built at all.
    mortar3 = nothing
    mortar4 = nothing
    # The overset coupling transfers by interpolation on the device and builds
    # no mortar at all (src/domain/overlap.jl).
    if inner_shell && !shell_exact_outer && !params.shell_overlap
        # Both inputs must be HOST arrays; the same `USE_GPU ? _CPU : _` idiom
        # the speed-bound block below uses (a ternary evaluates one branch, so
        # the GPU-only locals are never touched on CPU).
        #
        # ONE MORTAR PER BODY. They share the donor arrays, writing disjoint
        # crossing slots (body 1 -> 1:2, body 2 -> 3:4, see mortar_donor_slot),
        # so the second is additive and neither can overwrite the other. Each
        # is built against its OWN body's geometry, and `geom` is passed so
        # `mortar_cut_points` can label each crossing with the body it belongs
        # to -- without it the labels would all be 1 and the two mortars would
        # collide in slots 1:2.
        geom = excision_geometry(ic)
        mortar3 = mortar_setup(wop.inner, wop.outer, params,
                               USE_GPU ? Φ_CPU : Φ,
                               (USE_GPU ? Λgeom3_CPU : Λgeom3).Λ,
                               excision_center(t,params,1), geom, 1;
                               L_override=mortar_L, theta=mortar_theta, S=state_type(ic))
        if params.n_shells >= 2
            mortar4 = mortar_setup(wop.inner, wop.outer, params,
                                   USE_GPU ? Φ_CPU : Φ,
                                   (USE_GPU ? Λgeom4_CPU : Λgeom4).Λ,
                                   excision_center(t,params,2), geom, 2;
                                   L_override=mortar_L, theta=mortar_theta, S=state_type(ic))
        end

        # The per-crossing penalty rescaling the A-side moment fit requires.
        # Laid out in the donor arrays' own shape so `SAT_in` reads it with the
        # same index arithmetic, and 1 everywhere there is no crossing. The
        # second body writes only ITS slots, so the order of these two calls
        # does not matter -- but both must run, or one body's crossings keep
        # the unfitted ratio 1 while its weights were fitted.
        upload_mortar_tau!((mortar3, mortar4), Ubar, USE_GPU ? Ubar_CPU : nothing)
    end

    # The host-only shell bundle, assembled once. solve() calls the BUNDLE form
    # of time_step! rather than the flat forwarder, because the mortar is not a
    # flat argument -- see the forwarders' comment in src/rk/abstract.jl.
    shells = (s1=(O=Os,  g=Λgeom),
              s2=(O=Os2, g=Λgeom2),
              s3=(O=Os3, g=Λgeom3, donor=Ubar, mortar=mortar3, W=Ws3),
              s4=(O=Os4, g=Λgeom4, donor=Ubar, mortar=mortar4, W=Ws4),
              # Filled in below once `ht` is known. `nothing` for every cadence
              # but `:stage`, and for every run without a moving mortar, so the
              # stage loop's check folds away.
              rebuild=nothing)

    # The embedded shell is nonorthogonal and its characteristic speeds are
    # genuinely pointwise. Use the precomputed host geometry to obtain its
    # conservative sum-of-axes bound. In every placement, convert the target
    # CFL step to an integer step count and reduce dt just enough to land
    # exactly on tmax.
    embedded_speeds = nothing
    target_dt = ht
    if embedded_layer
        host_geom = USE_GPU ? Λgeom_CPU : Λgeom
        embedded_speeds = embedded_coordinate_speed_bound(host_geom,params)
        @smart_assert embedded_speeds.max_sum > 0 "embedded characteristic-speed bound must be positive"
        target_dt = CFL*h/embedded_speeds.max_sum
    end

    # Shell 3 MAY bind the timestep -- deliberately, and within a budget. The
    # original design asserted it never does; that was relaxed because the
    # binary's two coarsest ladder rungs are only feasible at a small dt cost
    # (see `inner_shell_geometry`). What replaces the assert
    # is this: take the min, print both bounds, and fail only if the penalty
    # exceeds the declared budget -- a 1.34x penalty is a design choice, a 6x
    # one is a mistake.
    #
    # The cube's own value of this functional is exactly CUBE_MAX_SUM=3 (an
    # identity map), which is what makes the two comparable at all.
    shell3_max_sum = nothing
    # The step the run WOULD have taken without a shell, kept so the print can
    # report the penalty that is actually realized. See that print for why the
    # two differ.
    dt_no_shell = target_dt
    if inner_shell
        host_geom3 = USE_GPU ? Λgeom3_CPU : Λgeom3
        shell3_max_sum = flat_coordinate_speed_bound(host_geom3,nr3,na3)
        @smart_assert shell3_max_sum > 0 "shell-3 characteristic-speed bound must be positive"
        # ⚠ THE SHELL'S BOUND MUST BE EXPRESSED IN THE CUBE'S OWN
        #   NORMALIZATION, and for a long time it was not.
        #
        # `flat_coordinate_speed_bound` returns Σ_a |∇ξ^a|, which is 3 for an
        # identity map. But the cube's own step is `ht = CFL*h` (types.jl) --
        # it does NOT divide by 3, so `CFL` already absorbs it and the cube is
        # effectively running at CFL_true = 3*CFL against this functional.
        # Dividing the shell's step by the RAW Σ_a|∇ξ^a| therefore held the
        # shell to a step 3x smaller than the same criterion gives the cube.
        #
        # Measured, binary ladder n=81: exact nt=534, shell nt=3376 -- a 6.32x
        # step penalty where the geometry ratio is 6.33/3 = 2.11. The setup
        # line printed BOTH numbers ("geometry ratio=2.11 || REALIZED dt
        # penalty=6.33") and the disagreement between them was the symptom.
        #
        # `cube_ref` is the cube's value of whichever functional ITS step used:
        # the embedded layer divides by its own `max_sum`, so there the two
        # already agreed and this reduces to the previous behaviour exactly.
        cube_ref = embedded_layer ? embedded_speeds.max_sum : CUBE_MAX_SUM
        cfl_penalty = max(one(Data.Number), shell3_max_sum/cube_ref)
        @smart_assert cfl_penalty <= max_cfl_penalty "shell 3 costs a $(cfl_penalty)x timestep penalty, over the max_cfl_penalty=$(max_cfl_penalty) budget: max_sum=$(shell3_max_sum) against the cube's $(CUBE_MAX_SUM). The collar is squeezed by the R3_out ceiling at this resolution; raise the ceiling, raise R3_in, or raise the budget deliberately."
        target_dt = min(target_dt, dt_no_shell*cube_ref/shell3_max_sum)
    end
    @smart_assert tmax > 0 "tmax must be positive"
    steps = max(1,ceil(Int,tmax/target_dt))
    params = reconstruct(params;ht=tmax/steps,nt=steps)
    ht,nt = params.ht,params.nt

    excision_safety_checks(ic,params,wop.inner)
    model_safety_checks(model,ic,params,wop)
    if interaction_diagnostics !== nothing
        @smart_assert supports_interaction_diagnostics(model) "$(typeof(model)) does not provide a complete interaction-work decomposition"
        validate_interaction_rotation(
            model,interaction_diagnostics.rotation_rate)
    end

    mem = memory_estimate(alg,params; S=state_type(ic))
    placement_name = embedded_layer ? "embedded" : aligned_layer ? "aligned" : "none"
    println("Using "*(USE_GPU ? "GPU" : "CPU")*" || Memory Estimate: ",mem," GB")
    println("Spatial Operator: "*operator_name(wop.inner)*" || Scheme Type: "*operator_type_name(wop.inner)*" || RK Algorithm: "*rk_name(alg)*"|| CFL: "*string(CFL)*" || mass: "*string(m)*" || model: "*string(nameof(typeof(model))))
    println("Grid: n=$n, nr=$nr, nr2=$nr2 || Rout=$Rout, Rout2=$Rout2 || layer=$placement_name R=$Rlayer S=$Rscri || dt=$ht, nt=$nt")
    if embedded_layer
        println("Embedded speed bound: max_axis=$(embedded_speeds.max_axis), max_sum=$(embedded_speeds.max_sum), rho_at_max=$(embedded_speeds.rho_at_axis_max)")
    end
    if inner_shell
        # Printed unconditionally, not only when it binds: a shell that costs
        # nothing and a shell that costs 1.34x must be distinguishable in the
        # first lines of output, since the penalty is an expected part of the
        # result at the coarse rungs and an unexpected one anywhere else.
        # ⚠ TWO PENALTIES, and they differ by a factor of 3 unless an embedded
        # layer is present. `max_sum/CUBE_MAX_SUM` is what `max_cfl_penalty`
        # budgets against and is the right comparison of the two GEOMETRIES --
        # the cube's own value of this functional is exactly 3. But without an
        # embedded layer the baseline step is `CFL*h`, not `CFL*h/3`, so the
        # step the run actually loses is 3x larger than that ratio. Reporting
        # only the ratio understates the cost: a shell printed at "2.11x" cost
        # 6.33x in wall clock, which is enough to turn a feasible ladder into
        # an infeasible one. Both are printed; the budget still gates on the
        # first, so no existing configuration changes meaning.
        realized = dt_no_shell/target_dt
        println("Shell 3: R3_in=$R3_in R3_out=$R3_out, nr3=$nr3, na3=$na3 || max_sum=$(shell3_max_sum) vs cube $(CUBE_MAX_SUM) || geometry ratio=$(max(one(Data.Number),shell3_max_sum/CUBE_MAX_SUM)) || REALIZED dt penalty=$(realized)")
    end
    if mortar3 !== nothing
        # ⚠ THE PENALTY MARGIN IS PRINTED BECAUSE IT IS THIN, not because it is
        # interesting. `MORTAR_TAU_FLOOR` gates at 0.35 while the production
        # binary ladder measures 0.403 at its worst orbital phase -- a 15%
        # margin over a floor that was itself bracketed, not resolved. The
        # under-penalized failure is silent (see MORTAR_TAU_FLOOR), so the only
        # thing standing between it and a quietly wrong run is somebody reading
        # this number. It also moves with phase, so the setup value is a sample
        # rather than a bound; the per-rebuild assert is what covers the rest.
        mo = mortar3.ops
        println("Mortar: L=$(mortar3.L), nA=$(mortar3.nA), nB=$(mortar3.nB) || "*
                "theta=$(round(mo.moment_theta,digits=3)) || "*
                "tauA=$(round.(extrema(mo.tau_ratio),digits=3)) "*
                "tauB=$(round.(extrema(mo.tau_ratio_B),digits=3)) || "*
                "MARGIN=$(round(min(minimum(mo.tau_ratio),minimum(mo.tau_ratio_B)),digits=3)) "*
                "(floor $(MORTAR_TAU_FLOOR)) || "*
                "K&W resid=$(mo.accuracy_residual)")
    end

    # The shells' state and the bodies' centres, for the frame renderer. On GPU
    # the shells must be staged to the host first, like every other array the
    # renderer touches. `nothing` without a shell, which is how `make_frame`
    # knows to leave the excised region blank.
    frame_shells(tf) = begin
        if !inner_shell
            (nothing, nothing)
        else
            if USE_GPU
                copy!(O3_CPU.data, Os3[1].data)
                params.n_shells >= 2 && copy!(O4_CPU.data, Os4[1].data)
                ((O3_CPU, O4_CPU),
                 (excision_center(tf,params,1), excision_center(tf,params,2)))
            else
                ((Os3[1], Os4[1]),
                 (excision_center(tf,params,1), excision_center(tf,params,2)))
            end
        end
    end

    default_output_every = max(1,Int(round(nt/100,RoundUp)))
    nout = isnothing(frame_every) ? default_output_every : frame_every
    noutsave = isnothing(error_every) ? default_output_every : error_every
    @smart_assert nout > 0 "frame_every must be positive"
    @smart_assert noutsave > 0 "error_every must be positive"

    # Scri extraction is a host-side diagnostic. Geometry and weighted
    # harmonic tables are built once; on GPU only the (6,n,n) endpoint plane
    # is gathered for each sample, rather than copying an entire shell.
    scri_extractor = nothing
    scri_history = nothing
    scri_host_slice = nothing
    scri_device_slice = nothing
    scri_radial_index = 0
    active_scri_state = nothing
    if scri_diagnostics !== nothing
        scri_radial_index = aligned_layer ? nr2 : nr
        active_scri_state = aligned_layer ? Os2[1] : Os[1]
        host_geometry = if USE_GPU
            aligned_layer ? Λgeom2_CPU.Λ : Λgeom_CPU.Λ
        else
            aligned_layer ? Λgeom2.Λ : Λgeom.Λ
        end
        quadrature = build_scri_quadrature(
            host_geometry,scri_radial_index,params,wop.outer,
            scri_diagnostics.lmax)
        scri_extractor = ScriExtractor(scri_diagnostics,quadrature)
        nscri = scri_sample_count(nt,scri_diagnostics.every)
        scri_history = ScriHistory(nscri,length(quadrature.mode_l))
        if USE_GPU
            scri_host_slice = CPUCellArray{eltype(Us[1])}(undef,6,n,n)
            scri_device_slice = CuCellArray{eltype(Us[1])}(undef,6,n,n)
        end
        @printf("Scri diagnostics: lmax=%d, every=%d, cuts=%d, quadrature area=%.15g (error %.3e)\n",
                scri_diagnostics.lmax,scri_diagnostics.every,nscri,
                quadrature.area,quadrature.area-4pi)
    end

    maxwell_scri_quadrature = nothing
    maxwell_scri_history = nothing
    maxwell_mode_buffers = nothing
    if maxwell_scri_diagnostics !== nothing
        scri_radial_index = aligned_layer ? nr2 : nr
        active_scri_state = aligned_layer ? Os2[1] : Os[1]
        host_geometry = if USE_GPU
            aligned_layer ? Λgeom2_CPU.Λ : Λgeom_CPU.Λ
        else
            aligned_layer ? Λgeom2.Λ : Λgeom.Λ
        end
        maxwell_scri_quadrature = build_scri_quadrature(
            host_geometry,scri_radial_index,params,wop.outer,maxwell_scri_diagnostics.lmax)
        nms = scri_sample_count(nt,maxwell_scri_diagnostics.every)
        if maxwell_scri_diagnostics.lmax >= 1
            maxwell_mode_buffers = MaxwellModeBuffers(maxwell_scri_quadrature)
        end
        maxwell_scri_history = MaxwellScriHistory(nms,
            maxwell_mode_buffers === nothing ? 0 : length(maxwell_mode_buffers.mode_l))
        if USE_GPU && scri_host_slice === nothing
            scri_host_slice = CPUCellArray{eltype(Us[1])}(undef,6,n,n)
            scri_device_slice = CuCellArray{eltype(Us[1])}(undef,6,n,n)
        end
        @printf("Maxwell scri diagnostics: every=%d, cuts=%d\n",
                maxwell_scri_diagnostics.every,nms)
    end

    # Scri plane against the exact layer state (src/diagnostics/scri_error.jl).
    scri_error_quadrature = nothing
    scri_error_reference = nothing
    scri_error_history = nothing
    if scri_error_diagnostics !== nothing
        host_layer = USE_GPU ? Λgeom_CPU : Λgeom
        scri_error_quadrature = build_scri_quadrature(host_layer.Λ,nr,params,wop.outer,0)
        scri_error_reference = ScriErrorReference(params,host_layer.Hyper,nr,eltype(Os[1]))
        scri_error_history = ScriErrorHistory(scri_sample_count(nt,scri_error_diagnostics.every))
        if USE_GPU && scri_host_slice === nothing
            scri_host_slice = CPUCellArray{eltype(Us[1])}(undef,6,n,n)
            scri_device_slice = CuCellArray{eltype(Us[1])}(undef,6,n,n)
        end
        @printf("Scri error diagnostics: every=%d, cuts=%d\n",
                scri_error_diagnostics.every,length(scri_error_history.times))
    end

    # Cartesian volume diagnostics reuse the inactive second RK register as
    # pointwise scratch. On GPU, U_CPU is also reused for the host reduction;
    # neither buffer contains live evolution state between completed steps.
    interaction_history = nothing
    interaction_host_scratch = nothing
    if interaction_diagnostics !== nothing
        ninteraction = scri_sample_count(nt,interaction_diagnostics.every)
        interaction_history = InteractionHistory(ninteraction)
        USE_GPU && (interaction_host_scratch = U_CPU)
        @printf("Interaction diagnostics: every=%d, samples=%d, rotation_rate=%.15g\n",
                interaction_diagnostics.every,ninteraction,
                interaction_diagnostics.rotation_rate)
    end

    # Complete-slice charges are reduced on the host. GPU runs copy only the
    # active state into staging buffers; their static host geometry was
    # already populated during grid setup.
    slice_charge_history = nothing
    slice_charge_host_buffers = nothing
    if slice_charge_diagnostics !== nothing
        nslice = scri_sample_count(nt,slice_charge_diagnostics.every)
        slice_charge_history = SliceChargeHistory(nslice)
        @static if USE_GPU
            slice_charge_host_buffers = (
                inner=U_CPU,shell1=O_CPU,phi=Φ_CPU,shell2=O2_CPU,
                shell1_geometry=Λgeom_CPU,
                shell2_geometry=Λgeom2_CPU,
                shell3=O3_CPU,shell3_geometry=Λgeom3_CPU)
        end
        @printf("Slice-charge diagnostics: every=%d, samples=%d, rotation_rate=%.15g\n",
                slice_charge_diagnostics.every,nslice,
                slice_charge_diagnostics.rotation_rate)
    end

    layer_energy_history = nothing
    layer_energy_host_buffers = nothing
    if layer_energy_diagnostics !== nothing
        nle = scri_sample_count(nt,layer_energy_diagnostics.every)
        layer_energy_history = LayerEnergyHistory(nle)
        @static if USE_GPU
            layer_energy_host_buffers = (inner=U_CPU,shell1=O_CPU,phi=Φ_CPU,
                                         shell1_geometry=Λgeom_CPU)
        end
        @printf("Layer energy diagnostics: every=%d, samples=%d\n",
                layer_energy_diagnostics.every,nle)
    end

    # Electromagnetic diagnostics: host-side, staged like the slice charges.
    maxwell_history = nothing
    maxwell_host_buffers = nothing
    if maxwell_diagnostics !== nothing
        nmax = scri_sample_count(nt,maxwell_diagnostics.every)
        maxwell_history = MaxwellHistory(nmax,params.nr+(outer_layers ? params.nr2 : 0))
        @static if USE_GPU
            maxwell_host_buffers = (inner=U_CPU,shell1=O_CPU,phi=Φ_CPU,
                                    shell1_geometry=Λgeom_CPU,
                                    shell3=O3_CPU,shell3_geometry=Λgeom3_CPU,
                                    shell2=O2_CPU,shell2_geometry=Λgeom2_CPU)
        end
        maxwell_history.surface_radius .= maxwell_surface_radii(
            (@static USE_GPU ? Λgeom_CPU : Λgeom),params,
            (@static USE_GPU ? Λgeom2_CPU : Λgeom2))
        @printf("Maxwell diagnostics: every=%d, samples=%d\n",
                maxwell_diagnostics.every,nmax)
    end

    # The sharp absorber's work. Reduced on the host like the slice charges,
    # over shell 3's INNER ring only -- ~6*na3^2 points per body against the
    # cube's n^3, so the cadence is irrelevant to the cost.
    absorber_flux_history = nothing
    absorber_flux_rings = nothing
    absorber_flux_bc = nothing
    if absorber_flux_diagnostics !== nothing
        bc = inner_shell_bc(ic)
        @smart_assert params.inner_shell "absorber-flux diagnostics need the inner shell: the absorbing surface is shell 3's inner radial boundary"
        @smart_assert bc isa Union{AbsorbingExcisionBC,RotatingMaxwellBC} "absorber-flux diagnostics need an absorbing inner-shell boundary (AbsorbingExcisionBC or RotatingMaxwellBC), got $(typeof(bc))"
        # The helical combination is only the physical one when the diagnostic's
        # rotation rate IS the generator the boundary condition absorbs in.
        # Letting them drift would make `P_E - Omega P_J <= 0` fail for a
        # bookkeeping reason and look like a physics result.
        @smart_assert absorber_flux_diagnostics.rotation_rate == Float64(bc.Ω) "absorber-flux rotation_rate=$(absorber_flux_diagnostics.rotation_rate) must equal the absorbing boundary's own Omega=$(Float64(bc.Ω)); the helical identity is stated in the generator the surface absorbs in"
        nabs = scri_sample_count(nt,absorber_flux_diagnostics.every)
        absorber_flux_history = AbsorberFluxHistory(nabs)
        absorber_flux_bc = bc
        # One quadrature per body. Built from each shell's own setup-time
        # Jacobian; the two are the same geometry at different centres, so the
        # weights and normals agree, but they are built separately rather than
        # shared so a future non-identical pair needs no change here.
        absorber_flux_rings = params.n_shells >= 2 ?
            (absorber_ring_quadrature(wop.outer,params,(USE_GPU ? Λgeom3_CPU : Λgeom3).Λ),
             absorber_ring_quadrature(wop.outer,params,(USE_GPU ? Λgeom4_CPU : Λgeom4).Λ)) :
            (absorber_ring_quadrature(wop.outer,params,(USE_GPU ? Λgeom3_CPU : Λgeom3).Λ),)
        @printf("Absorber-flux diagnostics: every=%d, samples=%d, %s, Omega=%.15g, bodies=%d\n",
                absorber_flux_diagnostics.every,nabs,absorber_strength_label(bc),
                Float64(bc.Ω),length(absorber_flux_rings))
    end

    if VISUAL

        # Frame output is irrelevant when visualization is disabled. In
        # particular, do not empty the caller's/default frame directory for
        # an ordinary convergence run that will never write a frame.
        ENV["GKSwstype"]="nul"
        mkpath(framedir)
        for path in readdir(framedir;join=true)
            name = basename(path)
            owned_frame = occursin(r"^frame_[0-9]+\.png$",name)
            if isfile(path) && (owned_frame || name == "palette.png" ||
                                name == "wave_animation.gif")
                rm(path;force=true)
            end
        end

        frame_number = 0

        if USE_GPU
            copy!(O_CPU.data, On.data)
            copy!(U_CPU.data, Un.data)
            excise && copy!(Φ_CPU.data, Φ.data)
            outer_layers && copy!(O2_CPU.data, On2.data)

            sh34, shc = frame_shells(t)
            fig = make_frame(O_CPU,U_CPU,Φ_CPU,model,ic,params,t,O2_CPU;
                             show_error=do_error, O34=sh34, centers=shc)
        else
            sh34, shc = frame_shells(t)
            fig = make_frame(On,Un,Φ,model,ic,params,t,On2;
                             show_error=do_error, O34=sh34, centers=shc)
        end

        FileIO.save(framedir*"/frame_$(lpad(frame_number,3,'0')).png", fig)

    end

    iter = 1

    iterator = ProgressBar(1:nt)

    last_L2 = do_error ? NaN : nothing
    last_L2_shell3 = do_error && inner_shell ? NaN : nothing
    last_L2_in = do_error ? NaN : nothing
    last_Linf = do_error ? NaN : nothing
    last_energy = do_error ? NaN : nothing   # discrete energy E_h of the numerical solution (slot 5)

    # Tracks actual completed steps, separately from the planned `nt` -- so
    # that a run stopped early (Ctrl+C or any other exception caught below)
    # still reports an accurate T_eff instead of dividing the (correctly
    # partial) elapsed wtime by the full planned step count.
    steps_done = 0

    wtime0 = Base.time()
    datafile = nothing
    checkpoint_io = nothing
    live_history = nothing
    scri_output = nothing
    radiation_result = nothing
    interaction_output = nothing
    interaction_result = nothing
    slice_charge_output = nothing
    slice_charge_result = nothing

    try

    # Open diagnostic outputs only after the initial frame has rendered
    # successfully, and keep both handles under this try/finally so any setup,
    # evolution, error, or output exception closes them deterministically.
    if save
        mkpath(outdir)
        geometry_tag = have_layer ?
            "_layer_$(placement_name)_R$(Rlayer)_S$(Rscri)" :
            outer_layers ? "_shell2_R$(Rout)_R2$(Rout2)" : "_R$(Rout)"
        datafile = h5open(outdir*"/data_"*operator_name(wop.inner)*"_"*
            operator_type_name(wop.inner)*"_"*rk_name(alg)*"_n"*string(n)*
            "_nr"*string(nr)*"_nr2"*string(nr2)*geometry_tag*".h5","w")
        nsave = cld(nt,noutsave)
        if do_error
            Linfdata = create_dataset(datafile,"error_Linf",datatype(Data.Number),dataspace(nsave,1))
            L2data = create_dataset(datafile,"error_L2",datatype(Data.Number),dataspace(nsave,1))
            L2indata = create_dataset(datafile,"error_L2_in",datatype(Data.Number),dataspace(nsave,1))
            # The body-fitted shells' OWN volume error, over time. Written as a
            # separate series and deliberately NOT folded into `error_L2`: the
            # exact-interior reference has no shells, so summing them in would
            # make the two runs' totals cover different domains and destroy the
            # control the whole comparison rests on. NaN when there is no shell,
            # so a reader cannot mistake an absent series for a zero one.
            L2shelldata = create_dataset(datafile,"error_L2_shell",datatype(Data.Number),dataspace(nsave,1))
            # The EXACT solution's own norms, over the identical point set,
            # weights and excision mask -- i.e. the denominators the reported
            # errors are divided by. Saved so a convergence rate can be taken
            # BOTH ways from one run: a relative rate carries an extra
            # `log(N2/N1)/log(h1/h2)` term, and whether that term matters is a
            # question about the data, not something to argue from the formula.
            # Without these the absolute errors are unrecoverable from the file.
            normL2data    = create_dataset(datafile,"norm_L2",datatype(Data.Number),dataspace(nsave,1))
            normL2indata  = create_dataset(datafile,"norm_L2_in",datatype(Data.Number),dataspace(nsave,1))
            normLinfdata  = create_dataset(datafile,"norm_Linf",datatype(Data.Number),dataspace(nsave,1))
            normL2shdata  = create_dataset(datafile,"norm_L2_shell",datatype(Data.Number),dataspace(nsave,1))
        end
        tdata = create_dataset(datafile,"times",datatype(Data.Number),dataspace(nsave,1))
        if scri_extractor !== nothing
            scri_output = create_scri_datasets(
                datafile,length(scri_history.times),scri_extractor,
                placement_name,wop.outer)
        end
        if interaction_history !== nothing
            interaction_output = create_interaction_datasets(
                datafile,length(interaction_history.times),
                interaction_diagnostics)
        end
        if slice_charge_history !== nothing
            slice_charge_output = create_slice_charge_datasets(
                datafile,length(slice_charge_history.times),
                slice_charge_diagnostics)
        end
    end

    if !isnothing(checkpoint_file)
        mkpath(dirname(checkpoint_file))
        checkpoint_io = open(checkpoint_file,"w")
        println(checkpoint_io,"# Wavezone live convergence checkpoint v1")
        println(checkpoint_io,"# n=$n\tnr=$nr\tnr2=$nr2\tRout=$Rout\tRout2=$Rout2\tlayer=$placement_name\tR=$Rlayer\tS=$Rscri\tdt=$ht\tnt=$nt")
        println(checkpoint_io,"step\ttau\terror_L2\terror_L2_inner\terror_Linf\terror_L2_shells\terror_L2_all\terror_L2_center\tnorm_L2\tnorm_L2_inner\tnorm_Linf\tenergy")
        flush(checkpoint_io)
    end
    if !isnothing(history_prefix)
        live_meta = "n=$n\tnr=$nr\tnr2=$nr2\tdt=$ht\tnt=$nt\tlayer=$placement_name\tR=$Rlayer\tS=$Rscri" *
            (absorber_flux_history !== nothing ?
                "\tabsorber_Omega=$(Float64(absorber_flux_bc.Ω))\tnormalization=$(absorber_flux_diagnostics.normalization)" : "") *
            (isempty(history_meta) ? "" : "\t" * history_meta)
        live_history = open_live_history(history_prefix, live_meta;
            scri_modes = scri_extractor === nothing ? nothing :
                (scri_extractor.quadrature.mode_l, scri_extractor.quadrature.mode_m),
            mscri = maxwell_scri_history !== nothing,
            mscri_modes = maxwell_mode_buffers === nothing ? nothing :
                (maxwell_mode_buffers.mode_l, maxwell_mode_buffers.mode_m),
            surface = absorber_flux_history !== nothing)
    end

    # Include the initial cut so time-integrated radiation covers the full
    # evolution and exact compact pulses can be compared without a missing
    # first interval.
    if scri_extractor !== nothing
        sample = extract_current_scri!(scri_extractor,active_scri_state,
                                       scri_radial_index,scri_host_slice,
                                       scri_device_slice;
                                       incident=scattered_incident(ic),τ=t)
        sample_index = record_scri_sample!(scri_history,t,sample)
        scri_output !== nothing &&
            write_scri_sample!(scri_output,sample_index,t,sample)
        write_scri_live!(live_history,0,t,sample)
    end
    if interaction_history !== nothing
        sample = extract_current_interaction!(
            wop.inner,model,Us,params,t,
            interaction_diagnostics.normalization,interaction_host_scratch)
        sample_index = record_interaction_sample!(
            interaction_history,t,sample)
        interaction_output !== nothing && write_interaction_sample!(
            interaction_output,sample_index,t,sample,interaction_diagnostics)
    end
    if slice_charge_history !== nothing
        sample = extract_current_slice_charge(
            wop,Us,Os,Λgeom,Φ,Os2,Λgeom2,params,
            slice_charge_diagnostics,slice_charge_host_buffers,Os3,Λgeom3)
        sample_index = record_slice_charge_sample!(
            slice_charge_history,t,sample)
        slice_charge_output !== nothing && write_slice_charge_sample!(
            slice_charge_output,sample_index,t,sample)
    end
    layer_energy_history !== nothing && record_layer_energy_sample!(
        layer_energy_history,t,extract_current_layer_energy(
            wop,Us,Os,Λgeom,Φ,params,layer_energy_host_buffers))
    if maxwell_scri_history !== nothing
        mfluxes = extract_current_maxwell_scri(
            maxwell_scri_quadrature,active_scri_state,scri_radial_index,
            scri_host_slice,scri_device_slice;incident=scattered_incident(ic),τ=t,
            modes=maxwell_mode_buffers)
        record_maxwell_scri_sample!(maxwell_scri_history,t,mfluxes)
        write_mscri_live!(live_history,0,t,mfluxes)
    end
    scri_error_history !== nothing && record_scri_error_sample!(
        scri_error_history,t,scri_error_sample(scri_error_reference,scri_error_quadrature,ic,
            _gather_scri_plane(Os[1],nr,scri_host_slice,scri_device_slice),t))
    maxwell_history !== nothing && record_maxwell_sample!(
        maxwell_history,t,extract_current_maxwell(
            wop,ic,Us,Os,Λgeom,Φ,params,t,maxwell_host_buffers,Os3,Λgeom3,Os2,Λgeom2))
    if absorber_flux_history !== nothing
        O3s = @static if USE_GPU
            copy!(O3_CPU.data,Os3[1].data)
            params.n_shells >= 2 && copy!(O4_CPU.data,Os4[1].data)
            params.n_shells >= 2 ? (O3_CPU,O4_CPU) : (O3_CPU,)
        else
            params.n_shells >= 2 ? (Os3[1],Os4[1]) : (Os3[1],)
        end
        asample = absorber_surface_work(absorber_flux_rings,O3s,absorber_flux_bc,t,params,
                                        absorber_flux_diagnostics.normalization)
        record_absorber_flux_sample!(absorber_flux_history,t,asample)
        write_surface_live!(live_history,0,t,asample)
    end

    # ------------------------------------------------------------------
    # THE MOVING MORTAR'S CADENCE
    # ------------------------------------------------------------------
    # One function, three cadences, so the wrong ones stay MEASURABLE instead of
    # being deleted -- the first binary shell ladder was run on one of them and
    # measured order 0.85 against an exact column's 3.03.
    #
    # A mortar built for the body at `tau` hands the shell the field sampled on
    # the body's position at `tau`, so a stage at `t_i` reads a donor wrong by
    # `(t_i - tau)*v*grad(psi)`. `total_rhs_update!` calls `Φ_update!` at
    # `t_stage`, so the excision this transfer couples to moves at EVERY stage:
    # a mortar fixed for the whole step is the COARSER cadence, not a matched
    # one. Weighted over the stages the residual lag is
    #     sum_i b_i (t_i - tau) = (t - tau) + ht/2        (sum b_i c_i = 1/2)
    #
    #   :stage     tau = t_stage, lag identically 0  -> the scheme's order
    #   :frozen    never rebuilt                     -> Phase-10 timing control
    #
    # The step-based cadences that measured this (`:step`, `:step_mid`, and
    # `mortar_rebuild_every`) were removed once the
    # finding is settled: `:step` is O(h) and caps the scheme at FIRST order,
    # and `:step_mid` only cancels the leading term. Neither is a setting to
    # reach for.
    #
    # Measured host-only at five R/h with a smooth field (scratchpad `stale.jl`):
    # a fresh mortar transfers at order 2.96, a one-step-stale one at 1.00, and a
    # four-step-stale one at 1.00 with exactly 4x the constant. Refreshing the
    # sampling POSITIONS alone removes only 17% of it -- the harmonics and the
    # fitted weights are evaluated against the same displaced surface, so the
    # geometry has to move as a whole. Confirmed on the real scheme at n=81,
    # tmax=100: 1.500760e-3 at `every=4` against 5.136736e-4 at `every=1`.
    #
    # `:stage` costs one rebuild per stage. That is the honest price of the
    # order; the cut scan that dominates it is the natural target, and optimising
    # it is a separate change with this as its correctness reference.
    # ⚠ `let`, NOT a bare closure. `params` is REASSIGNED in this function
    # (`params = reconstruct(params; ht=..., nt=...)`), and Julia boxes any
    # captured variable that is assigned anywhere in the enclosing scope. A
    # `Core.Box` reaching `Φ_update!` is one of the CPU-fine/GPU-fatal
    # constructs catalogued in src/backend.jl -- the CPU suite cannot see it.
    # Binding fresh names here pins the captures by value.
    rebuild_mortars_at = let P  = params, IC = ic, PHI = Φ,
                             PHIH = (USE_GPU ? Φ_CPU : Φ),
                             UB = Ubar, UBH = (USE_GPU ? Ubar_CPU : nothing),
                             OPI = wop.inner, GEOM = excision_geometry(ic)
        function (sh, tau)
            @parallel (1:length(PHI)) Φ_update!(PHI,IC,P,tau)
            USE_GPU && copy!(PHIH.data, PHI.data)
            # ONE band list per stage, shared by both bodies and by each
            # body's two sweeps -- so the `n^3` membership scan runs ONCE here
            # where it used to run FOUR times (2 bodies x 2 sweeps). The band
            # depends only on `Φ`, which was just refreshed above, so there is
            # exactly one correct list for this stage.
            bnd = mortar_band(P, PHIH, max_boundary_width(OPI))
            fbc = mortar_find_boundary_cache(OPI, P, PHIH, bnd)
            m3 = mortar_rebuild(sh.s3.mortar, OPI, P, PHIH,
                                excision_center(tau,P,1), GEOM, 1; band=bnd, fbcache=fbc)
            m4 = sh.s4.mortar === nothing ? nothing :
                 mortar_rebuild(sh.s4.mortar, OPI, P, PHIH,
                                excision_center(tau,P,2), GEOM, 2; band=bnd, fbcache=fbc)
            # ONE call for both bodies: the reset that clears stale ratios would
            # otherwise clobber the other body's slots, which share these arrays.
            upload_mortar_tau!((m3, m4), UB, UBH)
            # Host-only, so swapping the bundle costs a NamedTuple and touches no
            # kernel argument -- which is why it is a bundle.
            (s1=sh.s1, s2=sh.s2,
             s3=(O=sh.s3.O, g=sh.s3.g, donor=sh.s3.donor, mortar=m3, W=sh.s3.W),
             s4=(O=sh.s4.O, g=sh.s4.g, donor=sh.s4.donor, mortar=m4, W=sh.s4.W),
             rebuild=sh.rebuild)
        end
    end
    # ⚠ ONLY :stage AND :frozen. The step-based cadences (:step, :step_mid)
    # and `mortar_rebuild_every` are retired: the level set moves at EVERY
    # stage, so a mortar rebuilt once per step lags it and contributes an
    # O(ht) = O(h) donor error that caps the coupled scheme at FIRST order --
    # measured, fresh transfer 2.96 against one-step-stale 1.00. The cadence is
    # not a tuning knob.
    #
    # `:frozen` is kept because it is the kernels-only CONTROL that separates
    # serial host work from GPU work.
    @smart_assert mortar_cadence in (:stage, :frozen) """
        mortar_cadence=$mortar_cadence is not :stage (the default, and the only
        cadence whose lag matches the excision) or :frozen (the Phase-10
        kernels-only control)."""
    mortar_moves = mortar3 !== nothing && params.R_orbit > 0 &&
                   mortar_cadence !== :frozen
    mortar_moves && mortar_cadence === :stage &&
        (shells = (s1=shells.s1, s2=shells.s2, s3=shells.s3, s4=shells.s4,
                   rebuild=rebuild_mortars_at))

    # Time loop
    for it in iterator

        if (it==11)  wtime0 = Base.time()  end


        time_step!(alg,Us,shells,Φ,params,t,wop,model,ic)

        t += ht
        steps_done = it

        if scri_extractor !== nothing &&
                (mod(it,scri_diagnostics.every)==0 || it==nt)
            sample = extract_current_scri!(scri_extractor,active_scri_state,
                                           scri_radial_index,scri_host_slice,
                                           scri_device_slice;
                                           incident=scattered_incident(ic),τ=t)
            sample_index = record_scri_sample!(scri_history,t,sample)
            scri_output !== nothing &&
                write_scri_sample!(scri_output,sample_index,t,sample)
            write_scri_live!(live_history,it,t,sample)
        end
        if interaction_history !== nothing &&
                (mod(it,interaction_diagnostics.every)==0 || it==nt)
            sample = extract_current_interaction!(
                wop.inner,model,Us,params,t,
                interaction_diagnostics.normalization,
                interaction_host_scratch)
            sample_index = record_interaction_sample!(
                interaction_history,t,sample)
            interaction_output !== nothing && write_interaction_sample!(
                interaction_output,sample_index,t,sample,
                interaction_diagnostics)
        end
        if slice_charge_history !== nothing &&
                (mod(it,slice_charge_diagnostics.every)==0 || it==nt)
            sample = extract_current_slice_charge(
                wop,Us,Os,Λgeom,Φ,Os2,Λgeom2,params,
                slice_charge_diagnostics,slice_charge_host_buffers,Os3,Λgeom3)
            sample_index = record_slice_charge_sample!(
                slice_charge_history,t,sample)
            slice_charge_output !== nothing && write_slice_charge_sample!(
                slice_charge_output,sample_index,t,sample)
        end
        if layer_energy_history !== nothing &&
                (mod(it,layer_energy_diagnostics.every)==0 || it==nt)
            record_layer_energy_sample!(layer_energy_history,t,extract_current_layer_energy(
                wop,Us,Os,Λgeom,Φ,params,layer_energy_host_buffers))
        end
        if maxwell_scri_history !== nothing &&
                (mod(it,maxwell_scri_diagnostics.every)==0 || it==nt)
            mfluxes = extract_current_maxwell_scri(
                maxwell_scri_quadrature,active_scri_state,scri_radial_index,
                scri_host_slice,scri_device_slice;incident=scattered_incident(ic),τ=t,
                modes=maxwell_mode_buffers)
            record_maxwell_scri_sample!(maxwell_scri_history,t,mfluxes)
            write_mscri_live!(live_history,it,t,mfluxes)
        end
        if scri_error_history !== nothing &&
                (mod(it,scri_error_diagnostics.every)==0 || it==nt)
            record_scri_error_sample!(scri_error_history,t,scri_error_sample(
                scri_error_reference,scri_error_quadrature,ic,
                _gather_scri_plane(Os[1],nr,scri_host_slice,scri_device_slice),t))
        end
        if maxwell_history !== nothing &&
                (mod(it,maxwell_diagnostics.every)==0 || it==nt)
            record_maxwell_sample!(maxwell_history,t,extract_current_maxwell(
                wop,ic,Us,Os,Λgeom,Φ,params,t,maxwell_host_buffers,Os3,Λgeom3,Os2,Λgeom2))
        end
        if absorber_flux_history !== nothing &&
                (mod(it,absorber_flux_diagnostics.every)==0 || it==nt)
            O3s = @static if USE_GPU
                copy!(O3_CPU.data,Os3[1].data)
                params.n_shells >= 2 && copy!(O4_CPU.data,Os4[1].data)
                params.n_shells >= 2 ? (O3_CPU,O4_CPU) : (O3_CPU,)
            else
                params.n_shells >= 2 ? (Os3[1],Os4[1]) : (Os3[1],)
            end
            asample = absorber_surface_work(absorber_flux_rings,O3s,
                                            absorber_flux_bc,t,params,
                                            absorber_flux_diagnostics.normalization)
            record_absorber_flux_sample!(absorber_flux_history,t,asample)
            write_surface_live!(live_history,it,t,asample)
        end

        # Visualization. Always include the completed final state even when
        # the regular frame cadence does not divide nt.
        if VISUAL && (mod(it,nout)==0 || it==nt)

            frame_number +=1

            if USE_GPU
                copy!(O_CPU.data, Os[1].data)
                copy!(U_CPU.data, Us[1].data)
                excise && copy!(Φ_CPU.data, Φ.data)
                outer_layers && copy!(O2_CPU.data, Os2[1].data)

                sh34, shc = frame_shells(t)
                fig = make_frame(O_CPU,U_CPU,Φ_CPU,model,ic,params,t,O2_CPU;
                                 show_error=do_error, O34=sh34, centers=shc)
            else
                sh34, shc = frame_shells(t)
                fig = make_frame(Os[1],Us[1],Φ,model,ic,params,t,Os2[1];
                                 show_error=do_error, O34=sh34, centers=shc)
            end

            FileIO.save(framedir*"/frame_$(lpad(frame_number,3,'0')).png", fig)

        end

        # Diagnostics at save cadence and unconditionally on the final step.
        # Initial-data-only problems still record sample times, but never call
        # an analytic evaluator or launch an error kernel.
        if mod(it,noutsave)==0 || it==nt

            if do_error
                # The legacy finite-radius Cauchy buffer remains excluded.
                # A hyperboloidal layer is part of the compact physical
                # domain and is included, including its scri plane.
                if excise
                    @parallel (1:n,1:n,1:n) calculate_inner_error!(wop.inner,ic,Us,Φ,params,t)
                else
                    @parallel (1:n,1:n,1:n) calculate_inner_error_no_excision!(wop.inner,ic,Us,params,t)
                end
                if embedded_layer
                    @parallel (1:length(Os[1])) calculate_embedded_hyperboloidal_error!(
                        wop.outer,ic,Os,Λgeom.Λ,Λgeom.SqrtDetMetric,
                        Λgeom.Hyper,params,t)
                else
                    @parallel (1:length(Os[1])) calculate_outer_error!(
                        wop.outer,ic,Os,Λgeom.Λ,params,t,params.nr,params.n,
                        zero(ThreeVector))   # shell 1 never moves
                end
                # Shell 3's own volume error, kept in its OWN register and
                # DELIBERATELY NOT folded into the reduction below.
                #
                # Folding it in would change `full` (which has a shell) while
                # leaving `exact` (which does not) untouched, so the two would
                # no longer measure the same domain -- destroying the control
                # the whole v1 ladder rests on. It is reported separately
                # instead, which is what makes the shell's own accuracy
                # visible without disturbing the comparison.
                if inner_shell
                    for si in 1:params.n_shells
                        Osh   = si == 1 ? Os3 : Os4
                        Λh    = si == 1 ? Λgeom3.Λ : Λgeom4.Λ
                        @parallel (1:length(Osh[1])) calculate_outer_error!(
                            wop.outer,ic,Osh,Λh,params,t,params.nr3,params.na3,
                            excision_center(t,params,si)-excision_center(zero(t),params,si))
                    end
                end
                if aligned_layer
                    @parallel (1:length(Os2[1])) calculate_hyperboloidal_error!(
                        wop.outer,ic,Os2,Λgeom2.Λ,Λgeom2.Hyper,params,t)
                end

                # Slots 1,2 hold the error norms; slots 3,4 hold the same two
                # norms of the exact solution over the identical point set and
                # weights (see `_error_entry`). Both are reduced here and
                # divided, so the reported figures are relative.
                if USE_GPU
                    copy!(O_CPU.data,Os[2].data)
                    copy!(U_CPU.data,Us[2].data)
                    aligned_layer && copy!(O2_CPU.data,Os2[2].data)

                    # One reduction per array, both norms read off it.
                    sum_out = sum(O_CPU)
                    sum_in = sum(U_CPU)
                    sum_al = aligned_layer ? sum(O2_CPU) : Zero

                    error_L2_in = over_components(sum_in.ψ)
                    error_L2 = over_components(sum_out.ψ) + error_L2_in + over_components(sum_al.ψ)

                    exact_L2_in = over_components(sum_in.ψy)
                    exact_L2 = over_components(sum_out.ψy) + exact_L2_in + over_components(sum_al.ψy)

                    error_out = maximum(max_components,getfield.(O_CPU,2))
                    error_in = maximum(max_components,getfield.(U_CPU,2))
                    aligned_layer && (error_out = max(error_out,maximum(max_components,getfield.(O2_CPU,2))))

                    exact_max = max(maximum(max_components,getfield.(O_CPU,4)),maximum(max_components,getfield.(U_CPU,4)))
                    aligned_layer && (exact_max = max(exact_max,maximum(max_components,getfield.(O2_CPU,4))))

                    # Cauchy blocks only: the hyperboloidal kernels leave slot 5 zero.
                    last_energy = over_components(sum_out.Ψ) + over_components(sum_in.Ψ)
                else
                    error_L2 = over_components(sum(getfield.(Os[2],1)))
                    error_L2_in = over_components(sum(getfield.(Us[2],1)))
                    error_L2 += error_L2_in
                    aligned_layer && (error_L2 += over_components(sum(getfield.(Os2[2],1))))

                    exact_L2 = over_components(sum(getfield.(Os[2],3)))
                    exact_L2_in = over_components(sum(getfield.(Us[2],3)))
                    exact_L2 += exact_L2_in
                    aligned_layer && (exact_L2 += over_components(sum(getfield.(Os2[2],3))))

                    error_out = maximum(max_components,getfield.(Os[2],2))
                    error_in = maximum(max_components,getfield.(Us[2],2))
                    aligned_layer && (error_out = max(error_out,maximum(max_components,getfield.(Os2[2],2))))

                    exact_max = max(maximum(max_components,getfield.(Os[2],4)),maximum(max_components,getfield.(Us[2],4)))
                    aligned_layer && (exact_max = max(exact_max,maximum(max_components,getfield.(Os2[2],4))))

                    last_energy = over_components(sum(getfield.(Os[2],5))) + over_components(sum(getfield.(Us[2],5)))
                end

                last_L2 = relative_norm(sqrt(abs(error_L2)), sqrt(abs(exact_L2)))
                last_L2_in = relative_norm(sqrt(abs(error_L2_in)), sqrt(abs(exact_L2_in)))
                last_Linf = relative_norm(max(error_in,error_out), exact_max)

                # Shell 3's own relative L2, reduced separately and reported
                # separately -- see the launch above for why it is not summed
                # into `last_L2`. Each branch uses the same idiom the branch
                # around it already uses: staged copy-back on GPU (no scalar
                # indexing), direct field reduction on CPU.
                if inner_shell
                    # BOTH shells, summed before the ratio is taken -- one
                    # relative norm over the shells' whole volume, not the mean
                    # of two ratios (which would weight a small shell equally
                    # with a large one and is not a norm of anything).
                    err_s3 = exa_s3 = zero(Data.Number)
                    for si in 1:params.n_shells
                        Osh = si == 1 ? Os3 : Os4
                        if USE_GPU
                            OS_CPU = si == 1 ? O3_CPU : O4_CPU
                            copy!(OS_CPU.data,Osh[2].data)
                            sum_s = sum(OS_CPU)
                            err_s3 += over_components(sum_s.ψ); exa_s3 += over_components(sum_s.ψy)
                        else
                            err_s3 += over_components(sum(getfield.(Osh[2],1)))
                            exa_s3 += over_components(sum(getfield.(Osh[2],3)))
                        end
                    end
                    last_L2_shell3 = relative_norm(sqrt(abs(err_s3)),sqrt(abs(exa_s3)))
                end
                # The same squared sums combined over the body shells too, for
                # the checkpoint's time series:
                # the whole grid, and the central block with its body shells.
                # One ratio of summed norms each, as for the shells above.
                last_L2_all = inner_shell ?
                    relative_norm(sqrt(abs(error_L2+err_s3)),sqrt(abs(exact_L2+exa_s3))) : last_L2
                last_L2_center = inner_shell ?
                    relative_norm(sqrt(abs(error_L2_in+err_s3)),sqrt(abs(exact_L2_in+exa_s3))) : last_L2_in
            end

            if save
                if do_error
                    Linfdata[iter,:] = last_Linf
                    L2data[iter,:] = last_L2
                    L2indata[iter,:] = last_L2_in
                    L2shelldata[iter,:] = inner_shell ? last_L2_shell3 : NaN
                    normL2data[iter,:]   = sqrt(abs(exact_L2))
                    normL2indata[iter,:] = sqrt(abs(exact_L2_in))
                    normLinfdata[iter,:] = exact_max
                    normL2shdata[iter,:] = inner_shell ? sqrt(abs(exa_s3)) : NaN
                end
                tdata[iter,:] = t
            end

            if checkpoint_io !== nothing
                # Columns 6-8 (appended): the body shells alone, the whole grid
                # with them, and the central block with them; NaN without shells.
                # Columns 9-11 (appended): the exact solution's norms that divide
                # error_L2, error_L2_inner and error_Linf, so absolute errors are
                # recoverable as error*norm (the same point sets and weights).
                # Column 12 (appended 2026-12-10): the discrete energy E_h of the
                # numerical solution over the Cauchy blocks (cube + cubed-sphere
                # shells, excised points excluded), same weights as error_L2.
                @printf(checkpoint_io,"%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\n",
                        it,t,last_L2,last_L2_in,last_Linf,
                        inner_shell ? last_L2_shell3 : NaN,
                        inner_shell ? last_L2_all : NaN, inner_shell ? last_L2_center : NaN,
                        sqrt(abs(exact_L2)), sqrt(abs(exact_L2_in)), exact_max, last_energy)
                flush(checkpoint_io)
                @printf("CHECKPOINT n=%d nr=%d nr2=%d step=%d tau=%.6f L2=%.12e Linf=%.12e\n",
                        n,nr,nr2,it,t,last_L2,last_Linf)
                flush(stdout)
            end

            iter += 1

        end

    end

    if scri_extractor !== nothing
        radiation_result = finalize_scri_history(scri_history,scri_extractor)
        scri_output !== nothing &&
            write_scri_integrals!(scri_output,radiation_result)
    end
    if interaction_history !== nothing
        interaction_result = finalize_interaction_history(
            interaction_history,interaction_diagnostics)
        interaction_output !== nothing &&
            write_interaction_integrals!(interaction_output,interaction_result)
    end
    if slice_charge_history !== nothing
        slice_charge_result = finalize_slice_charge_history(
            slice_charge_history,slice_charge_diagnostics)
    end

    catch error

        # Cannot free Us/Os/Λgeom/Φ here -- they're still this function's own
        # live local variables at this point (solve()'s wrapper does the
        # real cleanup once _solve_impl returns). Only useful for whatever
        # *other* garbage accumulated during the run (e.g. per-stage
        # temporaries), cheap enough to attempt before the error message
        # below (which also needs to allocate).
        GC.gc(true)
        USE_GPU && CUDA.reclaim()
        st = stacktrace(catch_backtrace())

        j = 1
        for i in 1:length(st)
            if st[i].file == Symbol(@__FILE__)
                j = i
                break
            end
        end

        println(" ")
        println("Exited with error on line ", st[j].line)
        println(" ")
        printstyled(stderr,"ERROR: ", bold=true, color=:red)
        printstyled(stderr,sprint(showerror,error))
        println(stderr)
        rethrow()

    finally

        datafile !== nothing && close(datafile)
        if checkpoint_io !== nothing && isopen(checkpoint_io)
            close(checkpoint_io)
        end
        close_live_history!(live_history)

    end

    # Performance metrics -- steps_done (not nt) reflects however many
    # timesteps actually completed, so a run stopped early (Ctrl+C, or any
    # other exception caught above) still gets an accurate T_eff instead of
    # dividing the (correctly partial) elapsed wtime by the full planned
    # step count. Needs >10 completed steps (the warmup exclusion below)
    # for a meaningful estimate at all.
    wtime = Base.time() - wtime0

    if steps_done > 10
        T_eff = effective_throughput(alg, wop, params, wtime, steps_done; S=state_type(ic))
        @printf("Total steps=%d, t=%1.3f, time=%1.3f min (@ T_eff = %1.2f GB/s) \n", steps_done, t, wtime/60, round(T_eff, sigdigits=3))
    else
        @printf("Total steps=%d, t=%1.3f, time=%1.3f min (too few steps completed for a T_eff estimate) \n", steps_done, t, wtime/60)
    end

    if VISUAL
        ffmpeg = Sys.which("ffmpeg")
        if isnothing(ffmpeg)
            @warn "ffmpeg is not on PATH; keeping rendered PNG frames without assembling a GIF" framedir
        else
            run(pipeline(`$ffmpeg -y -i $framedir/frame_%03d.png
                        -vf palettegen $framedir/palette.png`,
                        stdout=devnull, stderr=devnull))

            run(pipeline(`$ffmpeg -y -framerate 15 -i $framedir/frame_%03d.png
                        -i $framedir/palette.png -lavfi paletteuse $framedir/wave_animation.gif`,
                        stdout=devnull, stderr=devnull))
        end

    end

    absorber_flux_result = absorber_flux_history === nothing ? nothing :
        finalize_absorber_flux_history(absorber_flux_history,
                                       absorber_flux_diagnostics)

    final_state = return_state ?
        (U=host_copy(Us[1]), O=host_copy(Os[1]), O2=host_copy(Os2[1]),
         O3=host_copy(Os3[1]), O4=host_copy(Os4[1])) : nothing

    maxwell_result = maxwell_history === nothing ? nothing :
        finalize_maxwell_history(maxwell_history)
    layer_energy_result = layer_energy_history === nothing ? nothing :
        finalize_layer_energy_history(layer_energy_history)
    maxwell_scri_result = maxwell_scri_history === nothing ? nothing :
        finalize_maxwell_scri_history(maxwell_scri_history,maxwell_scri_quadrature.radius,
            maxwell_mode_buffers === nothing ? Int[] : maxwell_mode_buffers.mode_l,
            maxwell_mode_buffers === nothing ? Int[] : maxwell_mode_buffers.mode_m)
    scri_error_result = scri_error_history === nothing ? nothing :
        finalize_scri_error_history(scri_error_history)

    return WaveResult(
        last_L2,last_Linf,t,radiation_result,interaction_result,
        slice_charge_result,last_L2_shell3,last_L2_in,absorber_flux_result,
        final_state,maxwell_result,maxwell_scri_result,layer_energy_result,
        scri_error_result)

end

"""
    run_simulation(res=1; kwargs...) -> WaveResult

Run the default setup: two orbiting scalar charges with excision, using `DP94` and `RK205`.

`res` from 1 to 6 selects the resolution, `n` from 81 to 181. These are large runs.

The initial condition, model, operators and integrator can be replaced with the keywords
`ic`, `model`, `op` (cube), `op_outer` (outer patches) and `alg`. Many keywords of
[`WaveProblem`](@ref) and [`solve`](@ref) are accepted too. Use `solve` directly for full
control.
"""
run_simulation(res::Integer=default_res(); visualize::Bool=false, tmax::Float64=default_tmax(),
    ic::AbstractInitialCondition=BinaryScalarChargeIC(),
    model::AbstractWaveModel=VacuumWave(),
    op::AbstractSpatialOperator=Asymmetric(DP94()),
    op_outer::AbstractSpatialOperator=OuterDirectionalOperator(radial=Asymmetric(DP94()), transverse=Asymmetric(DP94())),
    alg::AbstractRKAlgorithm=RK205(),
    l::Float64=100.0, Rout::Union{Float64,Nothing}=nothing,
    outer_layers::Bool=false, hyperboloidal_layer::Bool=false,
    layer::Union{Nothing,HyperboloidalLayerSpec}=nothing,
    scri_diagnostics::Union{Nothing,ScriDiagnosticSpec}=nothing,
    interaction_diagnostics::Union{Nothing,InteractionDiagnosticSpec}=nothing,
    slice_charge_diagnostics::Union{Nothing,SliceChargeDiagnosticSpec}=nothing,
    Rout2::Union{Float64,Nothing}=nothing,
    excise::Bool=true, n::Union{Int,Nothing}=nothing,
    nr::Union{Int,Nothing}=nothing, nr2::Union{Int,Nothing}=nothing,
    CFL::Float64=0.5) =
    solve(WaveProblem(ic; model=model, l=l, Rout=Rout, tmax=tmax),
    WaveOperator(op, op_outer),
    alg;
    res=res, n=n, nr=nr, nr2=nr2, CFL=CFL, visualize=visualize,
    excise=excise, outer_layers=outer_layers,
    hyperboloidal_layer=hyperboloidal_layer, layer=layer,
    scri_diagnostics=scri_diagnostics,
    interaction_diagnostics=interaction_diagnostics,
    slice_charge_diagnostics=slice_charge_diagnostics, Rout2=Rout2)
