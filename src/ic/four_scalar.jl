"""
    FourScalarIC(a, b, c, d)

Four scalar initial-data sets carried as the four components of the
electromagnetic 4-potential: `A_μ = (ψ_a, ψ_b, ψ_c, ψ_d)`, with every other
state slot packed the same way.

With a vanishing gauge source and boundary conditions applied per component,
the 4-potential system is four *decoupled* copies of the scalar system, so a
problem built from this IC must reproduce the four scalar problems' own
evolutions component by component, to roundoff. That is the representation
gate of the 4-potential implementation : it needs no electromagnetic physics, and any index or stride error
in the free-index transcription shows up as an O(1) disagreement.

Everything that fixes the GRID -- the excision level set and its motion, the
interior fill, the excision boundary type -- is taken from `a`. Those must be
identical across the four for the comparison to mean anything, which
`initial_data_safety_checks` asserts. The analytic data, by contrast, may
differ freely between components, and should: four identical components
cannot detect a permutation of `μ`.
"""
struct FourScalarIC{A<:AbstractInitialCondition,B<:AbstractInitialCondition,
                    C<:AbstractInitialCondition,D<:AbstractInitialCondition} <:
       AbstractInitialCondition
    a::A
    b::B
    c::C
    d::D
end

state_type(::FourScalarIC) = PotentialState

# Analytic data: per component.
@inline fU(ic::FourScalarIC,x) =
    pack_potential(fU(ic.a,x),fU(ic.b,x),fU(ic.c,x),fU(ic.d,x))
@inline ∂tfU(ic::FourScalarIC,x) =
    pack_potential(∂tfU(ic.a,x),∂tfU(ic.b,x),∂tfU(ic.c,x),∂tfU(ic.d,x))
@inline seed_fU(ic::FourScalarIC,x) =
    pack_potential(seed_fU(ic.a,x),seed_fU(ic.b,x),seed_fU(ic.c,x),seed_fU(ic.d,x))
@inline outer_bc_fU(ic::FourScalarIC,x) =
    pack_potential(outer_bc_fU(ic.a,x),outer_bc_fU(ic.b,x),
                   outer_bc_fU(ic.c,x),outer_bc_fU(ic.d,x))

# Capabilities: available only when all four components provide them.
has_reference_solution(ic::FourScalarIC) =
    all(has_reference_solution,(ic.a,ic.b,ic.c,ic.d))
has_reference_solution(::VacuumWave,ic::FourScalarIC,mass) =
    all(x->has_reference_solution(VacuumWave(),x,mass),(ic.a,ic.b,ic.c,ic.d))
supports_finite_outer_boundary(ic::FourScalarIC,mass) =
    all(x->supports_finite_outer_boundary(x,mass),(ic.a,ic.b,ic.c,ic.d))
supports_excision_boundary(ic::FourScalarIC,mass) =
    all(x->supports_excision_boundary(x,mass),(ic.a,ic.b,ic.c,ic.d))

# Grid geometry and boundary types: from `a` (asserted common below).
@inline φ_of(ic::FourScalarIC,xs,t,params) = φ_of(ic.a,xs,t,params)
@inline level_set(ic::FourScalarIC,x,y,z,t,params) = level_set(ic.a,x,y,z,t,params)
@inline crossing_velocity(ic::FourScalarIC,xcross,t,params,cart) =
    crossing_velocity(ic.a,xcross,t,params,cart)
@inline excision_geometry(ic::FourScalarIC) = excision_geometry(ic.a)
@inline interior_fill(ic::FourScalarIC) = interior_fill(ic.a)
@inline excision_bc(ic::FourScalarIC) = excision_bc(ic.a)
@inline inner_shell_bc(ic::FourScalarIC) = inner_shell_bc(ic.a)
orbit_params(ic::FourScalarIC,R_orbit) = orbit_params(ic.a,R_orbit)

function initial_data_safety_checks(ic::FourScalarIC,params,op)
    parts = (ic.a,ic.b,ic.c,ic.d)
    for p in parts
        @smart_assert state_type(p) === ScalarState "FourScalarIC components must be scalar initial conditions"
        initial_data_safety_checks(p,params,op)
    end
    # The grid is built from `a` alone; a component with a different excision
    # geometry or boundary would be evolved on the wrong grid without error.
    for p in parts[2:end]
        @smart_assert excision_geometry(p) == excision_geometry(ic.a) "FourScalarIC components must share the excision geometry"
        @smart_assert interior_fill(p) == interior_fill(ic.a) "FourScalarIC components must share the interior fill"
        @smart_assert excision_bc(p) == excision_bc(ic.a) "FourScalarIC components must share the excision boundary condition"
        @smart_assert inner_shell_bc(p) == inner_shell_bc(ic.a) "FourScalarIC components must share the inner-shell boundary condition"
    end
    return nothing
end

# Hyperboloidal layer: per component, available when all four provide it.
supports_hyperboloidal_layer(ic::FourScalarIC) =
    all(supports_hyperboloidal_layer,(ic.a,ic.b,ic.c,ic.d))
supports_hyperboloidal_reference(ic::FourScalarIC) =
    all(supports_hyperboloidal_reference,(ic.a,ic.b,ic.c,ic.d))
@inline hyperboloidal_fU(ic::FourScalarIC,x_tau,coeff) =
    pack_potential(hyperboloidal_fU(ic.a,x_tau,coeff),hyperboloidal_fU(ic.b,x_tau,coeff),
                   hyperboloidal_fU(ic.c,x_tau,coeff),hyperboloidal_fU(ic.d,x_tau,coeff))
@inline hyperboloidal_seed_fU(ic::FourScalarIC,x_tau,coeff) =
    pack_potential(hyperboloidal_seed_fU(ic.a,x_tau,coeff),hyperboloidal_seed_fU(ic.b,x_tau,coeff),
                   hyperboloidal_seed_fU(ic.c,x_tau,coeff),hyperboloidal_seed_fU(ic.d,x_tau,coeff))
function hyperboloidal_seed_safety_checks(ic::FourScalarIC)
    foreach(hyperboloidal_seed_safety_checks,(ic.a,ic.b,ic.c,ic.d))
    return nothing
end
