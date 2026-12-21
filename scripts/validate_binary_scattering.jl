#!/usr/bin/env julia

"""
Low-cost end-to-end checks for the orbiting binary absorber and its Cartesian
work diagnostics.  The compact-pulse case compares identical initial data in
vacuum and with the absorber.  The injector case compares identical
zero-data/injector evolutions without and with the absorber.

These are balance and sign tests, not precision superradiance measurements.
Use `--help` for the available controls.
"""

using Wavezone
using Printf

const OPTION_NAMES = Set([
    "scenario","n","nr","tfinal","cfl","every","lmax","alpha0","omega",
    "profile","amplitude","center","width","plateau-width",
    "ramp-width","frequency","phase","absorber-phase","ell","m",
    "injector-inner","injector-outer","orbit-radius","core-radius",
    "absorber-radius","save-dir","output","timeseries",
])

function usage(io=stdout)
    println(io,"""
Usage:
  julia --threads=auto --project=. scripts/validate_binary_scattering.jl [OPTIONS]

Options use --name=value syntax:
  --scenario=compact   compact, injector, or all
  --n=25               Cartesian/angular resolution
  --nr=17              shell radial resolution
  --tfinal=TIME        defaults to 200 (compact) or 260 (injector)
  --cfl=0.8            CFL factor
  --every=1            scri and Cartesian diagnostic cadence
  --lmax=6             largest spherical-harmonic degree stored at scri
  --alpha0=0.05        absorber strength
  --omega=0.04         orbital/helical angular velocity
  --profile=bump       bump or tone
  --amplitude=1        incident-wave amplitude (injector scenario)
  --center=AUTO        advanced-time profile centre (80 bump, 1460 tone)
  --width=30           compact-profile half width
  --plateau-width=1200 tone-burst plateau duration
  --ramp-width=800     tone-burst C7 turn-on/off duration
  --frequency=AUTO     incident carrier (0.15 bump, 0.0275 tone)
  --phase=0            incident carrier phase
  --absorber-phase=0   initial orbital phase of the binary absorber
  --ell=1 --m=1        incident sectoral multipole
  --injector-inner=28  inner radius of the source annulus
  --injector-outer=46  outer radius of the source annulus
  --orbit-radius=12    binary centre orbit radius
  --core-radius=2      absorber plateau radius
  --absorber-radius=8  absorber support radius
  --save-dir=PATH      save raw HDF5 histories in control/ and absorber/
  --output=PATH        optional summary TSV
  --timeseries=PATH    optional cumulative-balance time-series TSV
  --help               show this message

The compact check performs a matched vacuum/absorber pair and tests the
finite-time identity

  H_slice(absorber) + H_scri(absorber) + D_H(absorber)
    = H_slice(vacuum) + H_scri(vacuum).

The injector check performs a matched injector-only/injector-plus-absorber
pair, both from zero data, and tests

  Delta H_slice + Delta H_scri + D_H
    = I_H(absorber run) - I_H(control run).
""")
end

function parse_options(args)
    parsed = Dict{String,String}()
    for argument in args
        argument in ("--help","-h") && (usage(); exit())
        startswith(argument,"--") || error("expected --name=value: $argument")
        pair = split(argument[3:end],'=';limit=2)
        length(pair) == 2 || error("expected --name=value: $argument")
        pair[1] in OPTION_NAMES || error("unknown option --$(pair[1])")
        parsed[pair[1]] = pair[2]
    end
    return parsed
end

final_value(values) = values[end]

function relative_residual(residual,scale_values...)
    scale = max(eps(Float64),maximum(abs,scale_values))
    return abs(residual)/scale
end

function assert_roundoff_identity(lhs,rhs,scale_values...)
    scale = max(1.0,maximum(abs,scale_values))
    @assert abs(lhs-rhs) <= 2048*eps(Float64)*scale
    return nothing
end

function make_specs(omega,every,lmax)
    scri = ScriDiagnosticSpec(
        lmax=lmax,every=every,rotation_rate=omega)
    interaction = InteractionDiagnosticSpec(
        every=every,rotation_rate=omega)
    slice = SliceChargeDiagnosticSpec(
        every=every,rotation_rate=omega)
    return scri,interaction,slice
end

function run_problem(ic,model,n,nr,tfinal,cfl,scri_spec;
                     interaction_spec=nothing,slice_spec,save_dir=nothing)
    layer = HyperboloidalLayerSpec(
        onset=90.0,scri=120.0,placement=EmbeddedLayer())
    problem = WaveProblem(ic;model=model,l=100.0,tmax=tfinal)
    return solve(
        problem,Asymmetric(DP52()),RK53();
        n=n,nr=nr,CFL=cfl,layer=layer,excise=false,
        save=save_dir !== nothing,
        outdir=save_dir === nothing ? "3D_wave_data" : save_dir,
        compute_error=false,scri_diagnostics=scri_spec,
        interaction_diagnostics=interaction_spec,
        slice_charge_diagnostics=slice_spec)
end

function common_checks(result)
    radiation = result.radiation
    interaction = result.interaction
    charges = result.slice_charges
    @assert radiation !== nothing
    @assert interaction !== nothing
    @assert charges !== nothing
    energy_scale = max(eps(Float64),maximum(charges.energy))
    @assert all(charges.energy .>= -32*eps(Float64)*energy_scale)
    @assert maximum(abs,charges.helical_charge .-
        (charges.energy .-
         charges.rotation_rate.*charges.angular_momentum_z)) <=
        32*eps(Float64)*energy_scale
    @assert all(interaction.helical_dissipation_rate .>= -1e-13)
    @assert all(diff(interaction.dissipated_helical_energy) .>= -1e-13)
    identity = maximum(abs,
        interaction.absorber_helical_power .+
        interaction.helical_dissipation_rate)
    identity_scale = max(eps(Float64),maximum(abs,
        interaction.helical_dissipation_rate))
    @assert identity <= 2e-12*identity_scale
    return identity/identity_scale
end

# Finite-time charge balance for one zero-data injector evolution.  Source
# work is evaluated on the evolved field, so it is generally different in
# the control and absorber runs even though the prescribed injector itself is
# identical.  Keeping every term here avoids accidentally assuming those two
# source works cancel in the matched comparison.
function injector_balance_terms(result,index;absorber::Bool)
    radiation = result.radiation
    interaction = result.interaction
    charges = result.slice_charges

    delta_slice_energy = charges.energy[index]-charges.energy[1]
    delta_slice_angular = charges.angular_momentum_z[index]-
                          charges.angular_momentum_z[1]
    delta_slice_helical = charges.helical_charge[index]-
                          charges.helical_charge[1]
    scri_energy = radiation.radiated_energy[index]
    scri_angular = radiation.radiated_angular_momentum[index,3]
    scri_helical = radiation.radiated_helical_energy[index]
    absorber_energy_work = absorber ?
        interaction.absorber_energy_work[index] : 0.0
    absorber_angular_work = absorber ?
        interaction.absorber_angular_momentum_work[index] : 0.0
    dissipation = absorber ?
        interaction.dissipated_helical_energy[index] : 0.0
    injected_energy = interaction.injected_energy[index]
    injected_angular = interaction.injected_angular_momentum[index]
    injected_helical = interaction.injected_helical_energy[index]

    energy_residual = delta_slice_energy+scri_energy-
                      absorber_energy_work-injected_energy
    angular_residual = delta_slice_angular+scri_angular-
                       absorber_angular_work-injected_angular
    helical_residual = delta_slice_helical+scri_helical+dissipation-
                       injected_helical
    omega = charges.rotation_rate
    assert_roundoff_identity(
        helical_residual,energy_residual-omega*angular_residual,
        delta_slice_energy,delta_slice_angular,delta_slice_helical,
        scri_energy,scri_angular,scri_helical,absorber_energy_work,
        absorber_angular_work,dissipation,injected_energy,
        injected_angular,injected_helical)

    return (
        delta_slice_energy=delta_slice_energy,
        delta_slice_angular=delta_slice_angular,
        delta_slice_helical=delta_slice_helical,
        scri_energy=scri_energy,scri_angular=scri_angular,
        scri_helical=scri_helical,
        absorber_energy_work=absorber_energy_work,
        absorber_angular_work=absorber_angular_work,
        dissipation=dissipation,
        injected_energy=injected_energy,
        injected_angular=injected_angular,
        injected_helical=injected_helical,
        energy_residual=energy_residual,
        angular_residual=angular_residual,
        helical_residual=helical_residual,
    )
end

function matched_injector_balance(control,absorbed,index)
    baseline = injector_balance_terms(control,index;absorber=false)
    model = injector_balance_terms(absorbed,index;absorber=true)

    slice_energy_difference = model.delta_slice_energy-
                              baseline.delta_slice_energy
    slice_angular_difference = model.delta_slice_angular-
                               baseline.delta_slice_angular
    slice_helical_difference = model.delta_slice_helical-
                               baseline.delta_slice_helical
    scri_energy_difference = model.scri_energy-baseline.scri_energy
    scri_angular_difference = model.scri_angular-baseline.scri_angular
    scri_helical_difference = model.scri_helical-baseline.scri_helical
    injected_energy_difference = model.injected_energy-
                                 baseline.injected_energy
    injected_angular_difference = model.injected_angular-
                                  baseline.injected_angular
    injected_helical_difference = model.injected_helical-
                                  baseline.injected_helical

    energy_residual = slice_energy_difference+scri_energy_difference-
                      model.absorber_energy_work-
                      injected_energy_difference
    angular_residual = slice_angular_difference+scri_angular_difference-
                       model.absorber_angular_work-
                       injected_angular_difference
    helical_residual = slice_helical_difference+scri_helical_difference+
                       model.dissipation-injected_helical_difference
    omega = absorbed.slice_charges.rotation_rate

    # These equalities are the decisive script-level checks: the explicitly
    # assembled matched balance must be precisely the difference of the two
    # complete individual balances, and H must remain E-Omega*J.
    all_terms = (
        values(baseline)...,values(model)...,
        slice_energy_difference,slice_angular_difference,
        slice_helical_difference,scri_energy_difference,
        scri_angular_difference,scri_helical_difference,
        injected_energy_difference,injected_angular_difference,
        injected_helical_difference)
    assert_roundoff_identity(energy_residual,
        model.energy_residual-baseline.energy_residual,all_terms...)
    assert_roundoff_identity(angular_residual,
        model.angular_residual-baseline.angular_residual,all_terms...)
    assert_roundoff_identity(helical_residual,
        model.helical_residual-baseline.helical_residual,all_terms...)
    assert_roundoff_identity(helical_residual,
        energy_residual-omega*angular_residual,all_terms...)

    matched = (
        slice_energy_difference=slice_energy_difference,
        slice_angular_difference=slice_angular_difference,
        slice_helical_difference=slice_helical_difference,
        scri_energy_difference=scri_energy_difference,
        scri_angular_difference=scri_angular_difference,
        scri_helical_difference=scri_helical_difference,
        injected_energy_difference=injected_energy_difference,
        injected_angular_difference=injected_angular_difference,
        injected_helical_difference=injected_helical_difference,
        absorber_energy_work=model.absorber_energy_work,
        absorber_angular_work=model.absorber_angular_work,
        dissipation=model.dissipation,
        energy_residual=energy_residual,
        angular_residual=angular_residual,
        helical_residual=helical_residual,
    )
    return (baseline=baseline,model=model,matched=matched)
end

function run_compact(
        options,n,nr,cfl,every,lmax,alpha0,omega,absorber_phase)
    tfinal = parse(Float64,get(options,"tfinal","200.0"))
    pulse = IncomingMultipolePulseIC(
        amplitude=1.0,center=34.0,width=13.0,frequency=0.15,
        phase=0.0,ell=1,m=1)
    absorber = OrbitingBinaryAbsorber(
        alpha0=alpha0,orbit_radius=12.0,core_radius=2.0,
        outer_radius=8.0,omega=omega,phase=absorber_phase)
    scri_spec,interaction_spec,slice_spec = make_specs(omega,every,lmax)

    println("\nCompact initial packet: matched vacuum run")
    vacuum = run_problem(
        pulse,VacuumWave(),n,nr,tfinal,cfl,scri_spec;
        slice_spec=slice_spec)
    println("\nCompact initial packet: orbiting absorber run")
    absorbed = run_problem(
        pulse,absorber,n,nr,tfinal,cfl,scri_spec;
        interaction_spec=interaction_spec,slice_spec=slice_spec)
    identity_relative = common_checks(absorbed)

    rv,ra = vacuum.radiation,absorbed.radiation
    qv,qa = vacuum.slice_charges,absorbed.slice_charges
    ia = absorbed.interaction
    vacuum_H = final_value(rv.radiated_helical_energy)
    absorbed_H = final_value(ra.radiated_helical_energy)
    dissipation = final_value(ia.dissipated_helical_energy)
    cleared_helical_residual = absorbed_H+dissipation-vacuum_H
    vacuum_helical_residual = qv.helical_charge[end]+vacuum_H-
                              qv.helical_charge[1]
    model_helical_residual = qa.helical_charge[end]+absorbed_H+
                             dissipation-qa.helical_charge[1]
    helical_residual = model_helical_residual-vacuum_helical_residual

    vacuum_E = final_value(rv.radiated_energy)
    absorbed_E = final_value(ra.radiated_energy)
    absorber_E_work = final_value(ia.absorber_energy_work)
    vacuum_energy_residual = qv.energy[end]+vacuum_E-qv.energy[1]
    model_energy_residual = qa.energy[end]+absorbed_E-absorber_E_work-
                            qa.energy[1]
    energy_residual = model_energy_residual-vacuum_energy_residual

    vacuum_J = final_value(view(rv.radiated_angular_momentum,:,3))
    absorbed_J = final_value(view(ra.radiated_angular_momentum,:,3))
    absorber_J_work = final_value(ia.absorber_angular_momentum_work)
    vacuum_angular_residual = qv.angular_momentum_z[end]+vacuum_J-
                              qv.angular_momentum_z[1]
    model_angular_residual = qa.angular_momentum_z[end]+absorbed_J-
                             absorber_J_work-qa.angular_momentum_z[1]
    angular_residual = model_angular_residual-vacuum_angular_residual
    @assert isapprox(helical_residual,
        energy_residual-omega*angular_residual;atol=1e-13,rtol=1e-11)
    endpoint_fraction = abs(ra.energy_flux[end])/
        max(eps(Float64),maximum(abs,ra.energy_flux))
    angular_energy_scale = abs(omega)*max(
        maximum(abs,qv.angular_momentum_z),
        maximum(abs,qa.angular_momentum_z),abs(vacuum_J),abs(absorbed_J),
        abs(absorber_J_work))
    positive_scale = max(maximum(qv.energy),maximum(qa.energy),
        vacuum_E,absorbed_E,abs(absorber_E_work),dissipation,
        angular_energy_scale,eps(Float64))

    row = (
        scenario="compact",n=n,nr=nr,tfinal=tfinal,
        helical_residual=helical_residual,
        helical_relative=abs(helical_residual)/positive_scale,
        energy_residual=energy_residual,
        energy_relative=abs(energy_residual)/positive_scale,
        angular_residual=angular_residual,
        angular_relative=relative_residual(
            angular_residual,vacuum_J,absorbed_J,absorber_J_work),
        identity_relative=identity_relative,
        emitted_energy=absorbed_E,dissipation=dissipation,
        injected_helical_energy=0.0,endpoint_flux_fraction=endpoint_fraction,
        cleared_helical_residual=cleared_helical_residual,
        vacuum_helical_residual=vacuum_helical_residual,
        model_helical_residual=model_helical_residual,
        initial_energy=qa.energy[1],final_slice_energy=qa.energy[end],
    )
    @printf("\nfinite-time matched H balance = %.6e (energy-relative %.6e)\n",
            row.helical_residual,row.helical_relative)
    @printf("vacuum H balance %.6e, absorber H balance %.6e; cleared-grid residual %.6e\n",
            row.vacuum_helical_residual,row.model_helical_residual,
            row.cleared_helical_residual)
    @printf("energy residual %.6e (relative %.6e), Jz residual %.6e (relative %.6e)\n",
            row.energy_residual,row.energy_relative,
            row.angular_residual,row.angular_relative)
    @printf("pointwise helical identity %.3e, endpoint flux fraction %.3e\n",
            row.identity_relative,row.endpoint_flux_fraction)
    haskey(options,"timeseries") && write_compact_timeseries(
        options["timeseries"],rv,ra,ia,qv,qa)
    return row
end

function run_injector(
        options,n,nr,cfl,every,lmax,alpha0,omega,absorber_phase)
    profile = Symbol(get(options,"profile","bump"))
    profile in (:bump,:tone) || error("--profile must be bump or tone")
    default_tfinal = profile == :tone ? "3050.0" : "260.0"
    default_center = profile == :tone ? "1460.0" : "80.0"
    default_frequency = profile == :tone ? "0.0275" : "0.15"
    tfinal = parse(Float64,get(options,"tfinal",default_tfinal))
    amplitude = parse(Float64,get(options,"amplitude","1.0"))
    center = parse(Float64,get(options,"center",default_center))
    width = parse(Float64,get(options,"width","30.0"))
    plateau_width = parse(Float64,get(options,"plateau-width","1200.0"))
    ramp_width = parse(Float64,get(options,"ramp-width","800.0"))
    frequency = parse(Float64,get(options,"frequency",default_frequency))
    phase = parse(Float64,get(options,"phase","0.0"))
    ell = parse(Int,get(options,"ell","1"))
    m_mode = parse(Int,get(options,"m","1"))
    injector_inner = parse(Float64,get(options,"injector-inner","28.0"))
    injector_outer = parse(Float64,get(options,"injector-outer","46.0"))
    orbit_radius = parse(Float64,get(options,"orbit-radius","12.0"))
    core_radius = parse(Float64,get(options,"core-radius","2.0"))
    absorber_radius = parse(Float64,get(options,"absorber-radius","8.0"))
    pulse = if profile == :bump
        IncomingMultipolePulseIC(
            amplitude=amplitude,center=center,width=width,
            frequency=frequency,phase=phase,ell=ell,m=m_mode)
    else
        IncomingMultipoleToneBurstIC(
            amplitude=amplitude,center=center,plateau_width=plateau_width,
            ramp_width=ramp_width,frequency=frequency,phase=phase,
            ell=ell,m=m_mode)
    end
    injector = IncomingMultipoleInjector(
        pulse;inner_radius=injector_inner,outer_radius=injector_outer)
    absorber = OrbitingBinaryAbsorber(
        alpha0=alpha0,orbit_radius=orbit_radius,core_radius=core_radius,
        outer_radius=absorber_radius,omega=omega,phase=absorber_phase)
    model = CompositeWaveModel(injector,absorber)
    scri_spec,interaction_spec,slice_spec = make_specs(omega,every,lmax)

    println("\nMatched annular injector: injector-only control")
    save_root = get(options,"save-dir",nothing)
    control_save = save_root === nothing ? nothing :
        joinpath(save_root,"control")
    absorber_save = save_root === nothing ? nothing :
        joinpath(save_root,"absorber")
    control = run_problem(
        ZeroInitialData(),injector,n,nr,tfinal,cfl,scri_spec;
        interaction_spec=interaction_spec,slice_spec=slice_spec,
        save_dir=control_save)
    println("\nMatched annular injector: injector plus orbiting absorber")
    absorbed = run_problem(
        ZeroInitialData(),model,n,nr,tfinal,cfl,scri_spec;
        interaction_spec=interaction_spec,slice_spec=slice_spec,
        save_dir=absorber_save)
    control_identity = common_checks(control)
    model_identity = common_checks(absorbed)
    identity_relative = max(control_identity,model_identity)

    rc,ra = control.radiation,absorbed.radiation
    qc,qa = control.slice_charges,absorbed.slice_charges
    balances = matched_injector_balance(control,absorbed,length(ra.times))
    baseline,model_terms,matched =
        balances.baseline,balances.model,balances.matched

    emitted_E = model_terms.scri_energy
    dissipation = model_terms.dissipation
    injected_H = model_terms.injected_helical
    cleared_helical_residual = matched.scri_helical_difference+
        dissipation-matched.injected_helical_difference
    endpoint_fraction = max(abs(rc.energy_flux[end]),abs(ra.energy_flux[end]))/
        max(eps(Float64),maximum(abs,rc.energy_flux),maximum(abs,ra.energy_flux))
    angular_energy_scale = abs(omega)*max(
        maximum(abs,qc.angular_momentum_z),
        maximum(abs,qa.angular_momentum_z),abs(baseline.scri_angular),
        abs(model_terms.scri_angular),
        abs(model_terms.absorber_angular_work),
        abs(baseline.injected_angular),
        abs(model_terms.injected_angular))
    positive_scale = max(maximum(qc.energy),maximum(qa.energy),
        baseline.scri_energy,model_terms.scri_energy,
        abs(model_terms.absorber_energy_work),
        abs(baseline.injected_energy),abs(model_terms.injected_energy),
        dissipation,angular_energy_scale,eps(Float64))
    # Two deliberately distinct incident-energy normalizations.  The exact
    # one-dimensional profile integral is independent of this evolution;
    # the cleared control flux is the actual fixed-grid S-matrix
    # normalization.  Their ratio is an end-to-end injection/propagation/
    # extraction accuracy check and must converge to one.
    analytic_incident_energy = incoming_profile_energy(pulse)
    analytic_incident_energy > 0 ||
        error("the selected real incoming profile has zero incident energy")
    control_scri_energy = baseline.scri_energy
    control_recovered_energy = baseline.scri_energy+
                               baseline.delta_slice_energy
    incident_energy = max(eps(Float64),control_scri_energy)
    interaction_energy_scale = max(
        eps(Float64),abs(matched.scri_energy_difference),
        abs(model_terms.absorber_energy_work))
    interaction_helical_scale = max(eps(Float64),dissipation)

    row = (
        scenario="injector",n=n,nr=nr,tfinal=tfinal,
        helical_residual=matched.helical_residual,
        helical_relative=abs(matched.helical_residual)/positive_scale,
        energy_residual=matched.energy_residual,
        energy_relative=abs(matched.energy_residual)/positive_scale,
        angular_residual=matched.angular_residual,
        angular_relative=relative_residual(
            matched.angular_residual,baseline.scri_angular,
            model_terms.scri_angular,model_terms.absorber_angular_work,
            baseline.injected_angular,model_terms.injected_angular,
            maximum(abs,qc.angular_momentum_z),
            maximum(abs,qa.angular_momentum_z)),
        identity_relative=identity_relative,
        emitted_energy=emitted_E,dissipation=dissipation,
        injected_helical_energy=injected_H,
        endpoint_flux_fraction=endpoint_fraction,
        cleared_helical_residual=cleared_helical_residual,
        vacuum_helical_residual=NaN,
        baseline_helical_residual=baseline.helical_residual,
        model_helical_residual=model_terms.helical_residual,
        baseline_energy_residual=baseline.energy_residual,
        model_energy_residual=model_terms.energy_residual,
        baseline_angular_residual=baseline.angular_residual,
        model_angular_residual=model_terms.angular_residual,
        slice_helical_difference=matched.slice_helical_difference,
        scri_helical_difference=matched.scri_helical_difference,
        injected_helical_difference=matched.injected_helical_difference,
        slice_energy_difference=matched.slice_energy_difference,
        scri_energy_difference=matched.scri_energy_difference,
        absorber_energy_work=matched.absorber_energy_work,
        injected_energy_difference=matched.injected_energy_difference,
        slice_angular_difference=matched.slice_angular_difference,
        scri_angular_difference=matched.scri_angular_difference,
        absorber_angular_work=matched.absorber_angular_work,
        injected_angular_difference=matched.injected_angular_difference,
        incident_energy=incident_energy,
        analytic_incident_energy=analytic_incident_energy,
        control_scri_energy=control_scri_energy,
        control_recovered_energy=control_recovered_energy,
        control_scri_over_analytic=
            control_scri_energy/analytic_incident_energy,
        control_recovered_over_analytic=
            control_recovered_energy/analytic_incident_energy,
        control_injected_over_analytic=
            baseline.injected_energy/analytic_incident_energy,
        field_amplification=matched.scri_energy_difference/incident_energy,
        object_amplification=matched.absorber_energy_work/incident_energy,
        source_correction=matched.injected_energy_difference/incident_energy,
        energy_residual_over_interaction=
            abs(matched.energy_residual)/interaction_energy_scale,
        helical_residual_over_interaction=
            abs(matched.helical_residual)/interaction_helical_scale,
        initial_energy=qa.energy[1],
        final_slice_energy=qa.energy[end],
        control_final_slice_energy=qc.energy[end],
    )
    @printf("\nfinite-time matched injector H balance = %.6e (energy-relative %.6e)\n",
            row.helical_residual,row.helical_relative)
    @printf("  Delta H_slice %.6e + Delta H_scri %.6e + D %.6e - Delta I_H %.6e\n",
            row.slice_helical_difference,row.scri_helical_difference,
            row.dissipation,row.injected_helical_difference)
    @printf("individual H residuals: control %.6e, absorber %.6e\n",
            row.baseline_helical_residual,row.model_helical_residual)
    @printf("matched energy residual %.6e (relative %.6e), Jz residual %.6e (relative %.6e)\n",
            row.energy_residual,row.energy_relative,
            row.angular_residual,row.angular_relative)
    @printf("  Delta E_slice %.6e + Delta E_scri %.6e - W_E_abs %.6e - Delta I_E %.6e\n",
            row.slice_energy_difference,row.scri_energy_difference,
            row.absorber_energy_work,row.injected_energy_difference)
    @printf("  Delta J_slice %.6e + Delta J_scri %.6e - W_J_abs %.6e - Delta I_J %.6e\n",
            row.slice_angular_difference,row.scri_angular_difference,
            row.absorber_angular_work,row.injected_angular_difference)
    @printf("individual E residuals: control %.6e, absorber %.6e; Jz: control %.6e, absorber %.6e\n",
            row.baseline_energy_residual,row.model_energy_residual,
            row.baseline_angular_residual,row.model_angular_residual)
    @printf("cleared matched H residual %.6e; final slice energies control %.6e, absorber %.6e\n",
            row.cleared_helical_residual,row.control_final_slice_energy,
            row.final_slice_energy)
    @printf("pointwise helical identity %.3e, endpoint flux fraction %.3e\n",
            row.identity_relative,row.endpoint_flux_fraction)
    @printf("control-scri E_in %.6e; Z_field %.6e, Z_object %.6e, Z_source %.6e\n",
            row.incident_energy,row.field_amplification,
            row.object_amplification,row.source_correction)
    @printf("analytic E_in %.6e; control scri/analytic %.6e, (scri+slice)/analytic %.6e, injected-work/analytic %.6e\n",
            row.analytic_incident_energy,row.control_scri_over_analytic,
            row.control_recovered_over_analytic,
            row.control_injected_over_analytic)
    @printf("interaction-scaled defects: energy %.6e, helical %.6e\n",
            row.energy_residual_over_interaction,
            row.helical_residual_over_interaction)
    haskey(options,"timeseries") && write_injector_timeseries(
        options["timeseries"],control,absorbed)
    return row
end

function write_compact_timeseries(path,vacuum,absorbed,interaction,
                                  vacuum_charges,absorbed_charges)
    @assert vacuum.times == absorbed.times == interaction.times ==
            vacuum_charges.times == absorbed_charges.times
    path = abspath(path)
    mkpath(dirname(path))
    open(path,"w") do io
        println(io,"time\tvacuum_energy_flux\tabsorbed_energy_flux\tvacuum_helical_energy\tabsorbed_helical_energy\tdissipated_helical_energy\tvacuum_slice_helical_charge\tabsorbed_slice_helical_charge\tcleared_helical_residual\tfinite_time_helical_residual\tvacuum_global_helical_residual\tabsorber_global_helical_residual\thelical_identity_residual")
        for i in eachindex(vacuum.times)
            cleared = absorbed.radiated_helical_energy[i]+
                interaction.dissipated_helical_energy[i]-
                vacuum.radiated_helical_energy[i]
            vacuum_global = vacuum_charges.helical_charge[i]+
                vacuum.radiated_helical_energy[i]-
                vacuum_charges.helical_charge[1]
            absorber_global = absorbed_charges.helical_charge[i]+
                absorbed.radiated_helical_energy[i]+
                interaction.dissipated_helical_energy[i]-
                absorbed_charges.helical_charge[1]
            finite_time = absorber_global-vacuum_global
            identity = interaction.absorber_helical_power[i]+
                       interaction.helical_dissipation_rate[i]
            @printf(io,"%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\n",
                    vacuum.times[i],vacuum.energy_flux[i],
                    absorbed.energy_flux[i],vacuum.radiated_helical_energy[i],
                    absorbed.radiated_helical_energy[i],
                    interaction.dissipated_helical_energy[i],
                    vacuum_charges.helical_charge[i],
                    absorbed_charges.helical_charge[i],cleared,finite_time,
                    vacuum_global,absorber_global,identity)
        end
    end
    println("Wrote $path")
    return path
end

function injector_timeseries_row(control,absorbed,index)
    balances = matched_injector_balance(control,absorbed,index)
    baseline,model,matched =
        balances.baseline,balances.model,balances.matched
    rc,ra = control.radiation,absorbed.radiation
    identity = absorbed.interaction.absorber_helical_power[index]+
               absorbed.interaction.helical_dissipation_rate[index]
    return (
        time=ra.times[index],
        control_energy_flux=rc.energy_flux[index],
        absorbed_energy_flux=ra.energy_flux[index],
        control_delta_slice_energy=baseline.delta_slice_energy,
        control_scri_energy=baseline.scri_energy,
        control_injected_energy=baseline.injected_energy,
        control_energy_residual=baseline.energy_residual,
        control_delta_slice_angular=baseline.delta_slice_angular,
        control_scri_angular=baseline.scri_angular,
        control_injected_angular=baseline.injected_angular,
        control_angular_residual=baseline.angular_residual,
        control_delta_slice_helical=baseline.delta_slice_helical,
        control_scri_helical=baseline.scri_helical,
        control_injected_helical=baseline.injected_helical,
        control_helical_residual=baseline.helical_residual,
        absorbed_delta_slice_energy=model.delta_slice_energy,
        absorbed_scri_energy=model.scri_energy,
        absorber_energy_work=model.absorber_energy_work,
        absorbed_injected_energy=model.injected_energy,
        absorbed_energy_residual=model.energy_residual,
        absorbed_delta_slice_angular=model.delta_slice_angular,
        absorbed_scri_angular=model.scri_angular,
        absorber_angular_work=model.absorber_angular_work,
        absorbed_injected_angular=model.injected_angular,
        absorbed_angular_residual=model.angular_residual,
        absorbed_delta_slice_helical=model.delta_slice_helical,
        absorbed_scri_helical=model.scri_helical,
        dissipated_helical_energy=model.dissipation,
        absorbed_injected_helical=model.injected_helical,
        absorbed_helical_residual=model.helical_residual,
        matched_slice_energy=matched.slice_energy_difference,
        matched_scri_energy=matched.scri_energy_difference,
        matched_injected_energy=matched.injected_energy_difference,
        matched_energy_residual=matched.energy_residual,
        matched_slice_angular=matched.slice_angular_difference,
        matched_scri_angular=matched.scri_angular_difference,
        matched_injected_angular=matched.injected_angular_difference,
        matched_angular_residual=matched.angular_residual,
        matched_slice_helical=matched.slice_helical_difference,
        matched_scri_helical=matched.scri_helical_difference,
        matched_injected_helical=matched.injected_helical_difference,
        matched_helical_residual=matched.helical_residual,
        matched_cleared_helical_residual=
            matched.scri_helical_difference+model.dissipation-
            matched.injected_helical_difference,
        helical_identity_residual=identity,
    )
end

function write_injector_timeseries(path,control,absorbed)
    @assert control.radiation.times == control.interaction.times ==
            control.slice_charges.times == absorbed.radiation.times ==
            absorbed.interaction.times == absorbed.slice_charges.times
    path = abspath(path)
    mkpath(dirname(path))
    open(path,"w") do io
        first_row = injector_timeseries_row(control,absorbed,1)
        println(io,join(string.(keys(first_row)),'\t'))
        for i in eachindex(absorbed.radiation.times)
            row = injector_timeseries_row(control,absorbed,i)
            println(io,join((@sprintf("%.17g",Float64(value)) for
                             value in values(row)),'\t'))
        end
    end
    println("Wrote $path")
    return path
end

function write_summary(path,rows,parameters)
    path = abspath(path)
    mkpath(dirname(path))
    open(path,"w") do io
        println(io,"# Wavezone binary-scattering balance validation")
        println(io,"# "*join(("$key=$value" for
                              (key,value) in pairs(parameters)),"\t"))
        columns = (
            :scenario,:n,:nr,:tfinal,:helical_residual,:helical_relative,
            :energy_residual,:energy_relative,:angular_residual,
            :angular_relative,:identity_relative,:emitted_energy,
            :dissipation,:injected_helical_energy,:endpoint_flux_fraction,
            :cleared_helical_residual,:vacuum_helical_residual,
            :baseline_helical_residual,:model_helical_residual,
            :baseline_energy_residual,:model_energy_residual,
            :baseline_angular_residual,:model_angular_residual,
            :slice_helical_difference,:scri_helical_difference,
            :injected_helical_difference,
            :slice_energy_difference,:scri_energy_difference,
            :absorber_energy_work,:injected_energy_difference,
            :slice_angular_difference,:scri_angular_difference,
            :absorber_angular_work,:injected_angular_difference,
            :incident_energy,:analytic_incident_energy,
            :control_scri_energy,:control_recovered_energy,
            :control_scri_over_analytic,
            :control_recovered_over_analytic,
            :control_injected_over_analytic,
            :field_amplification,:object_amplification,
            :source_correction,:energy_residual_over_interaction,
            :helical_residual_over_interaction,
            :initial_energy,:final_slice_energy,
            :control_final_slice_energy)
        println(io,join(string.(columns),'\t'))
        for row in rows
            println(io,join((string(hasproperty(row,column) ?
                getproperty(row,column) : NaN) for column in columns),'\t'))
        end
    end
    return path
end

options = parse_options(ARGS)
scenario = Symbol(get(options,"scenario","compact"))
scenario in (:compact,:injector,:all) ||
    error("--scenario must be compact, injector, or all")
n = parse(Int,get(options,"n","25"))
nr = parse(Int,get(options,"nr","17"))
cfl = parse(Float64,get(options,"cfl","0.8"))
every = parse(Int,get(options,"every","1"))
lmax = parse(Int,get(options,"lmax","6"))
alpha0 = parse(Float64,get(options,"alpha0","0.05"))
omega = parse(Float64,get(options,"omega","0.04"))
absorber_phase = parse(Float64,get(options,"absorber-phase","0.0"))

rows = NamedTuple[]
scenario in (:compact,:all) &&
    push!(rows,run_compact(
        options,n,nr,cfl,every,lmax,alpha0,omega,absorber_phase))
scenario in (:injector,:all) &&
    push!(rows,run_injector(
        options,n,nr,cfl,every,lmax,alpha0,omega,absorber_phase))

if haskey(options,"output")
    metadata = (
        cfl=cfl,every=every,lmax=lmax,alpha0=alpha0,omega=omega,
        profile=get(options,"profile","bump"),
        amplitude=get(options,"amplitude","1.0"),
        center=get(options,"center",
            get(options,"profile","bump") == "tone" ? "1460.0" : "80.0"),
        width=get(options,"width","30.0"),
        plateau_width=get(options,"plateau-width","1200.0"),
        ramp_width=get(options,"ramp-width","800.0"),
        frequency=get(options,"frequency",
            get(options,"profile","bump") == "tone" ? "0.0275" : "0.15"),
        phase=get(options,"phase","0.0"),absorber_phase=absorber_phase,
        ell=get(options,"ell","1"),m=get(options,"m","1"),
        layer_onset=90.0,scri=120.0,operator="DP5-2",integrator="RK53",
    )
    println("Wrote "*write_summary(options["output"],rows,metadata))
end

println("Binary-scattering validation completed.")
