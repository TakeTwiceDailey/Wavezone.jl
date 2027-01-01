# CPU/GPU parity.
#
# The backend is a load-time Preferences setting (src/backend.jl) because
# ParallelStencil compiles kernels for one backend per session, so a single
# Julia process cannot exercise both. This test therefore runs the GPU half in
# a subprocess whose own project pins backend="GPU", and compares its results
# against the same problems solved in-process on the CPU.
#
# Why this exists: test/LocalPreferences.toml pins the suite to CPU, so before
# this file *no* GPU code path was exercised by Pkg.test() on any branch. A
# regression that broke GPU kernel compilation entirely could land, pass the
# full suite, and only be discovered by hand later. That is exactly what
# happened: the hyperboloidal-layer commit passed every CPU test while
# segfaulting Julia's JIT before a single GPU kernel ran, on five branches, by
# passing a run-time-chosen Val into a @parallel launch site (see
# outer_edge_axis, src/domain/connections.jl).
#
# That history is why the cases below are not just the plain Cauchy problem:
# the seam SAT kernels reached only by the layer placements are precisely the
# ones that broke, so both placements are run explicitly.
#
# Skips cleanly, with a printed reason, when the host has no usable GPU, so
# CI and CPU-only laptops are unaffected.

const REPO_ROOT = dirname(@__DIR__)
const GPU_ENV   = joinpath(REPO_ROOT, "test", ".gpuenv")

"""Cheap host probe: no GPU driver, no point spawning Julia at all."""
function gpu_host_available()
    try
        return success(pipeline(`nvidia-smi -L`, devnull, devnull))
    catch
        return false
    end
end

# Pkg.test() narrows JULIA_LOAD_PATH to the temporary test project, which does
# not include @stdlib. A child process inheriting that cannot even `using Pkg`
# -- so drop the inherited load path (and any JULIA_PROJECT) and let the child
# resolve against the default path plus the --project we hand it explicitly.
# Without this the very first run on a fresh checkout fails, while every later
# one succeeds off the cached env, which is about as unhelpful as a failure
# mode gets.
function subprocess_env()
    env = copy(ENV)
    delete!(env, "JULIA_LOAD_PATH")
    delete!(env, "JULIA_PROJECT")
    return env
end

# A project that pins backend="GPU" and dev's this repo. Created once and
# reused; the resolve/precompile cost is real, so it must not be paid per run.
# Returns nothing if the project could not be created.
function ensure_gpu_env()
    prefs = joinpath(GPU_ENV, "LocalPreferences.toml")
    if !isfile(joinpath(GPU_ENV, "Manifest.toml"))
        mkpath(GPU_ENV)
        write(prefs, "[Wavezone]\nbackend = \"GPU\"\n")
        cmd = setenv(`$(Base.julia_cmd()) --project=$GPU_ENV -e
                      "using Pkg; Pkg.develop(path=raw\"$REPO_ROOT\")"`,
                     subprocess_env())
        ok = try
            success(pipeline(cmd, devnull, devnull))
        catch
            false
        end
        ok || return nothing
    end
    # Rewrite every run: cheap, and guarantees the pin survives a stale env.
    write(prefs, "[Wavezone]\nbackend = \"GPU\"\n")
    return GPU_ENV
end

# Defined once as source text and evaluated identically on both sides, so the
# two backends cannot drift apart through an edit to only one of them.
#
# Deliberately small and short: this is about "does the GPU path run and
# agree", not about accuracy, which the CPU convergence tests already cover.
#
# n=32 throughout rather than the examples' n=25: ParallelStencil's
# thread-tiling heuristic overshoots the 256-thread hardware limit at some
# smaller n (n=25 requests 25*ceil(256/25)=275 and the launch is rejected),
# a pre-existing launch bug independent of parity. Picking a safe n keeps this test measuring
# what it claims to measure.
const PARITY_CASES_SRC = raw"""
function parity_cases()
    out = Tuple{String,Float64,Float64}[]

    # 1. Plain two-shell Cauchy evolution -- the common path.
    l = 100.0; n = 32
    prob = Wavezone.WaveProblem(Wavezone.PlaneWaveIC(); l=l, tmax=3*0.3*l/(n-1),
                              Rout=3l/2)
    r = Wavezone.solve(prob, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                     n=n, CFL=0.3, save=false, excise=false)
    push!(out, ("cauchy", r.final_L2_error, r.final_Linf_error))

    # 2. Grid-aligned hyperboloidal layer (onset on the shell-1/shell-2 seam).
    ic1 = Wavezone.OutgoingDipolePulseIC(Amp=1.0, r0=125.0, width=80.0)
    p1  = Wavezone.WaveProblem(ic1; l=100.0, tmax=0.5)
    L1  = Wavezone.HyperboloidalLayerSpec(onset=125.0, scri=150.0,
                                        placement=Wavezone.AlignedLayer())
    r1 = Wavezone.solve(p1, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                      layer=L1, n=32, nr=32, nr2=16, CFL=0.1, m=0.0,
                      excise=false, save=false)
    push!(out, ("aligned", r1.final_L2_error, r1.final_Linf_error))

    # 3. Embedded hyperboloidal layer (onset a level set inside shell 1).
    ic2 = Wavezone.OutgoingDipolePulseIC(Amp=1.0, r0=100.0, width=80.0)
    p2  = Wavezone.WaveProblem(ic2; l=100.0, tmax=0.5)
    L2  = Wavezone.HyperboloidalLayerSpec(onset=90.0, scri=120.0,
                                        placement=Wavezone.EmbeddedLayer())
    r2 = Wavezone.solve(p2, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                      layer=L2, n=32, nr=16, CFL=0.1, m=0.0,
                      excise=false, save=false)
    push!(out, ("embedded", r2.final_L2_error, r2.final_Linf_error))

    # 4. Moving excision. Every other case here runs excise=false, so without
    # this one the excision kernels get no GPU coverage at all. The retired
    # extrapolated fill used to provide this case; `ExactInterior` exercises
    # the same excision path, and the shell fill is covered separately by
    # test_shell_overlap.jl.
    ic3 = Wavezone.PlaneWaveIC()
    p3  = Wavezone.WaveProblem(ic3; l=100.0, tmax=5*0.3*100.0/31, Rout=150.0)
    r3 = Wavezone.solve(p3, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                      n=32, CFL=0.3, save=false, excise=true, R_orbit=5.0)
    push!(out, ("excised", r3.final_L2_error, r3.final_Linf_error))

    # 5. Aligned layer driven by BinaryScalarChargeIC -- the PRODUCTION initial
    # condition, and the case 1-4 all miss.
    #
    # Why this is not redundant with case 2: those vary the layer PLACEMENT but
    # always with OutgoingDipolePulseIC, and the layer's exact-solution entry
    # point `hyperboloidal_fU` dispatches on the IC TYPE. Each IC therefore
    # gets its own method and its own GPU codegen, and this file covered
    # exactly one of them.
    #
    # The hole was not hypothetical. `hyperboloidal_fU(::BinaryScalarChargeIC,
    # ...)` built its six summed derivatives with `ntuple(i->U1[i]+U2[i],6)`,
    # whose closure captured variables assigned in BOTH branches of an
    # if/else. Julia boxes such a variable, the box heap-allocates, and on GPU
    # that lowers to `gpu_gc_pool_alloc` -- which has no device implementation,
    # so calculate_hyperboloidal_error! failed to compile and the entire
    # aligned-layer path was unrunnable on GPU. Every CPU test passed
    # throughout, and so did this file. Varying the placement was not enough;
    # the IC has to vary too.
    ic4 = Wavezone.BinaryScalarChargeIC()
    p4  = Wavezone.WaveProblem(ic4; l=100.0, tmax=0.1)
    L4  = Wavezone.HyperboloidalLayerSpec(onset=150.0, scri=225.0,
                                        placement=Wavezone.AlignedLayer())
    # n=61: the default binary's two spheres leave a gap that solve's clearance
    # check needs to span 11 cells, which fails below n=59.
    r4 = Wavezone.solve(p4, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                      layer=L4, n=61, CFL=0.1, m=0.0,
                      excise=true, save=false)
    push!(out, ("binary-aligned", r4.final_L2_error, r4.final_Linf_error))

    # 5b. Two bodies 5.2 cells apart: grid lines too short for DP73, which take
    # the narrower operators' rows of the stacked tables (short_lines.jl).
    ic5 = Wavezone.BinaryScalarChargeIC(R=14.0, ω=0.5/14, m=0.0)
    r5 = Wavezone.solve(Wavezone.WaveProblem(ic5; l=100.0, tmax=1.5, Rout=150.0),
                      Wavezone.Asymmetric(Wavezone.DP73()), Wavezone.RK53();
                      n=61, CFL=0.3, m=0.0, excise=true, r_exc=14.0-2.6*100.0/60, save=false)
    push!(out, ("binary-short-lines", r5.final_L2_error, r5.final_Linf_error))

    # 5c. A moving sphere that comes within 4.2 cells of a cube face: short lines
    # that end at the face, and the face penalty's norm for them.
    p5c = Wavezone.WaveProblem(Wavezone.PlaneWaveIC(); l=100.0, tmax=2.0, Rout=150.0)
    r5c = Wavezone.solve(p5c, Wavezone.Asymmetric(Wavezone.DP73()), Wavezone.RK53();
                      n=41, CFL=0.3, save=false, excise=true, r_exc=12.0, R_orbit=38.0-4.2*2.5, ω=0.5/27.5)
    push!(out, ("sphere-near-face", r5c.final_L2_error, r5c.final_Linf_error))

    # 6. The 4-potential state with a nonzero gauge source, under moving
    # excision. The nested FourVector cell, the per-component SAT lift and
    # `add_gauge_source` (which dispatches on the user-facing gauge type, see
    # src/backend.jl's testing note) all reach kernels only through this case.
    ic6 = Wavezone.PotentialPlaneWaveIC(Amp=1.0, kx=3/250, ky=-2/250, kz=1/250,
                                      polarization=(0.0, 1.0, 2.0, 1.0),
                                      gauge=Wavezone.PlaneWaveGauge())
    p6  = Wavezone.WaveProblem(ic6; l=100.0, tmax=5*0.3*100.0/31, Rout=150.0)
    r6 = Wavezone.solve(p6, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                      n=32, CFL=0.3, save=false, excise=true, R_orbit=5.0)
    push!(out, ("potential-gauge-excised", r6.final_L2_error, r6.final_Linf_error))

    # 7. The electromagnetic outer-boundary family (`MaxwellBC`, contracting
    # over μ in SAT_out) with a nonzero source and gauge-constraint damping
    # (`DampedGauge`, which reads the point state in add_gauge_source). Both
    # are user-facing types reaching kernels only through this case. A
    # generic (κ,θ,κg) so no term of the family vanishes.
    ic7 = Wavezone.PotentialPlaneWaveIC(Amp=1.0, kx=3/250, ky=-2/250, kz=1/250,
                                      polarization=(0.0, 1.0, 2.0, 1.0),
                                      gauge=Wavezone.DampedGauge(Wavezone.PlaneWaveGauge(); γ0=0.1),
                                      outer_bc=Wavezone.MaxwellBC(κ=0.6, θ=0.7, κg=0.3, data=true))
    p7  = Wavezone.WaveProblem(ic7; l=100.0, tmax=5*0.3*100.0/31, Rout=150.0)
    r7 = Wavezone.solve(p7, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                      n=32, CFL=0.3, save=false, excise=false)
    push!(out, ("potential-maxwellbc-damped", r7.final_L2_error, r7.final_Linf_error))

    # 8. A HOMOGENEOUS MaxwellBC on initial data with no exact solution, read
    # through the Maxwell diagnostics. Case 7 cannot cover this: with
    # `data = true` the boundary kernel reads `outer_bc_fU`, and a runtime
    # `data` flag once made every IC compile that read on GPU -- including
    # this one, which has no `fU` (InvalidIRError, CPU fine). No reference
    # error exists, so the compared numbers are the final energy and the
    # final gauge-constraint norm.
    ic8 = Wavezone.MagneticPulseIC(σ=12.0, outer_bc=Wavezone.MaxwellBC(κ=0.6, θ=0.7, κg=0.3))
    p8  = Wavezone.WaveProblem(ic8; l=100.0, tmax=5*0.3*100.0/31, Rout=150.0)
    r8 = Wavezone.solve(p8, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                      n=32, CFL=0.3, save=false, excise=false,
                      maxwell_diagnostics=Wavezone.MaxwellDiagnosticSpec(every=5))
    push!(out, ("potential-pulse-maxwellbc", r8.maxwell.energy[end],
                r8.maxwell.gauge_constraint_l2[end]))

    # 9. The exact electromagnetic dipole (Hertz potential, damped by
    # default) through the exact outer BC: its fU/∂tfU, built from the scalar
    # dipole's, are evaluated in the boundary kernels.
    ic9 = Wavezone.PotentialDipolePulseIC(r0=40.0, width=25.0, shape=4.0, direction=(1.0,-2.0,0.5))
    p9  = Wavezone.WaveProblem(ic9; l=100.0, tmax=5*0.3*100.0/31, Rout=150.0)
    r9 = Wavezone.solve(p9, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                      n=32, CFL=0.3, save=false, excise=false)
    push!(out, ("potential-dipole", r9.final_L2_error, r9.final_Linf_error))

    # 10. The default CovectorPotential() layer, both placements. The
    # conformal-Lorenz sources, endpoint reconstruction and diagnostic staging
    # are separate from the scalar layer and finite-domain Maxwell.
    for (name,placement,R,S) in (("aligned",Wavezone.AlignedLayer(),125.0,150.0),
                                ("embedded",Wavezone.EmbeddedLayer(),90.0,120.0))
        ic10 = Wavezone.PotentialMagneticDipolePulseIC(
            r0=100.0,width=70.0,shape=4.0,direction=(1.0,-2.0,0.5))
        r10 = Wavezone.solve(Wavezone.WaveProblem(ic10;l=100.0,tmax=0.2),
                          Wavezone.Asymmetric(Wavezone.DP52()),Wavezone.RK53();
                          layer=Wavezone.HyperboloidalLayerSpec(onset=R,scri=S,
                                                            placement=placement),
                          n=32,CFL=0.15,save=false,excise=false,
                          maxwell_diagnostics=Wavezone.MaxwellDiagnosticSpec(every=1))
        push!(out,("potential-layer-"*name,r10.final_L2_error,
                   r10.maxwell.outer_flux[end]))
    end

    # 11. The InertialPotential() 4-potential in the embedded layer, damped
    # by default: the layer kernel's gauge term (-𝓛 γ0 ĉ) and the scri EM
    # flux gather reach kernels only through this case. Compared: the reference
    # error and the final scri energy flux.
    ic11 = Wavezone.PotentialDipolePulseIC(layer=Wavezone.InertialPotential(), Amp=1.0e4, r0=105.0, width=35.0, shape=4.0,
                                         direction=(1.0,-2.0,0.5))
    p11  = Wavezone.WaveProblem(ic11; l=100.0, tmax=2.0)
    L11  = Wavezone.HyperboloidalLayerSpec(onset=90.0, scri=120.0,
                                         placement=Wavezone.EmbeddedLayer())
    r11 = Wavezone.solve(p11, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                       layer=L11, n=32, nr=16, CFL=0.1, excise=false, save=false,
                       maxwell_scri_diagnostics=Wavezone.MaxwellScriDiagnosticSpec(every=4))
    push!(out, ("inertial-potential-embedded-layer", r11.final_L2_error, r11.maxwell_scri.energy_flux[end]))

    # 12. The same field through the ALIGNED layer, whose shell-2 kernel takes
    # the radial normal from Λi rather than a stored field.
    ic12 = Wavezone.PotentialDipolePulseIC(layer=Wavezone.InertialPotential(), Amp=1.0e4, r0=125.0, width=35.0, shape=4.0,
                                         direction=(1.0,-2.0,0.5))
    p12  = Wavezone.WaveProblem(ic12; l=100.0, tmax=1.0)
    L12  = Wavezone.HyperboloidalLayerSpec(onset=125.0, scri=150.0,
                                         placement=Wavezone.AlignedLayer())
    r12 = Wavezone.solve(p12, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                       layer=L12, n=32, nr=32, nr2=16, CFL=0.1, excise=false, save=false)
    push!(out, ("inertial-potential-aligned-layer", r12.final_L2_error, r12.final_Linf_error))

    # 13. Overset cube/shell coupling (src/domain/overlap.jl): donor fill and
    # ring kernels, static sphere, plane wave.
    h13 = 100/60; R3o13 = 18.0
    r13 = Wavezone.solve(Wavezone.WaveProblem(Wavezone.PlaneWaveIC(shell_interface=true, shell_interior=true);
                                          l=100.0, tmax=1.0, Rout=150.0),
                       Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                       n=61, CFL=0.3, excise=true, R_orbit=0.0, save=false,
                       inner_shell=true, R3_in=R3o13-8h13-0.1, R3_out=R3o13, nr3=11, na3=11,
                       max_cfl_penalty=99.0)
    push!(out, ("shell-overlap", r13.final_L2_error, r13.final_Linf_error))

    # 14/15. The exact EM binary on orbiting overset shells: the 4-potential
    # through the moving shells, exact data (nested ForwardDiff in kernels),
    # then the moving electromagnetic BC family with exact data.
    n14 = 81; h14 = 100/(n14-1); R3o14 = 4.0 + 8.1h14
    # The damped case reaches the moving-shell gauge hook (`∂tO_shift`, 2026-10-25).
    for (name,bc,γ014) in (("em-binary-overlap", Wavezone.ExactExcisionBC(), 0.0),
                           ("em-binary-overlap-damped", Wavezone.ExactExcisionBC(), 1.0),
                           ("em-binary-rotating-bc", Wavezone.RotatingMaxwellBC(κ=0.0, θ=π, Ω=0.75/(100/6), data=true), 0.0))
        ic14 = Wavezone.BinaryChargeDipoleIC(q=1.0, μ=2.0, two_spheres=true, shell_interface=true,
                                           shell_interior=true, γ0=γ014, inner_bc=bc)
        r14 = Wavezone.solve(Wavezone.WaveProblem(ic14; l=100.0, tmax=0.4, Rout=110.0),
                           Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                           n=n14, nr=49, CFL=0.3, excise=true, save=false,
                           inner_shell=true, R3_in=4.0, R3_out=R3o14, nr3=10, na3=9,
                           max_cfl_penalty=99.0)
        push!(out, (name, r14.final_L2_error, r14.final_Linf_error))
    end

    # 16. The production superradiance stack: absorbing binary (RotatingMaxwellBC,
    # data-free), embedded layer, electric dipole injector, absorber and scri
    # diagnostics. No reference exists, so the metrics are the final cube and
    # shell-3 field norms; the pulse is placed so the source is on from t = 1.
    pulse16 = Wavezone.IncomingMultipolePulseIC(amplitude=1.0, center=80.0, width=30.0, frequency=0.1, ell=1, m=1)
    inj16 = Wavezone.IncomingPotentialDipoleInjector(pulse16; parity=:electric, inner_radius=39.0, outer_radius=49.0)
    ic16 = Wavezone.BinaryAbsorberPotentialIC(R=21.0, ω=0.022, κ=0.0, θ=π)
    r16 = Wavezone.solve(Wavezone.WaveProblem(ic16; model=inj16, l=100.0, tmax=3.0), Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                       n=101, nr=41, CFL=0.8, save=false, compute_error=false, return_state=true,
                       layer=Wavezone.HyperboloidalLayerSpec(onset=90.0, scri=120.0, placement=Wavezone.EmbeddedLayer()),
                       excise=true, inner_shell=true, R3_in=8.8, R3_out=16.9, nr3=10, na3=12,
                       max_cfl_penalty=99.0,
                       maxwell_scri_diagnostics=Wavezone.MaxwellScriDiagnosticSpec(every=4),
                       absorber_flux_diagnostics=Wavezone.AbsorberFluxDiagnosticSpec(every=4, rotation_rate=0.022))
    n16(U) = sqrt(sum(u -> sum(abs2, u.Ψ) + sum(abs2, u.ψx) + sum(abs2, u.ψy) + sum(abs2, u.ψz), U))
    push!(out, ("em-absorbing-binary-injector", n16(r16.state[1]), n16(r16.state[4])))

    # 17/18. The scattered-field formulation (src/ic/binary_scattering.jl): the
    # analytic incident evaluated inside the shell kernels as absorber data,
    # scalar and electric EM, with the absorber and scri diagnostics adding the
    # incident on the host. The pulse is on the bodies from t ≈ 1.
    pulse17 = Wavezone.IncomingMultipolePulseIC(amplitude=1.0, center=40.0, width=9.5, frequency=0.0, ell=1, m=1)
    for (name,inc17) in (("scalar-scattered-field", Wavezone.RegularScalarDipole(pulse17)),
                         ("em-scattered-field", Wavezone.RegularHertzDipole(pulse17; parity=:electric)))
        ic17 = Wavezone.BinaryScatteringIC(inc17; R=21.0, ω=0.5/21, κ=(inc17 isa Wavezone.RegularHertzDipole ? 0.0 : nothing))
        diag17 = inc17 isa Wavezone.RegularHertzDipole ?
            (maxwell_scri_diagnostics=Wavezone.MaxwellScriDiagnosticSpec(every=4),) :
            (scri_diagnostics=Wavezone.ScriDiagnosticSpec(lmax=2, every=4),)
        r17 = Wavezone.solve(Wavezone.WaveProblem(ic17; l=100.0, tmax=3.0), Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                           n=101, nr=41, CFL=0.8, save=false, compute_error=false, return_state=true,
                           layer=Wavezone.HyperboloidalLayerSpec(onset=90.0, scri=120.0, placement=Wavezone.EmbeddedLayer()),
                           excise=true, inner_shell=true, R3_in=8.8, R3_out=16.9, nr3=10, na3=12,
                           max_cfl_penalty=99.0,
                           absorber_flux_diagnostics=Wavezone.AbsorberFluxDiagnosticSpec(every=4, rotation_rate=0.0),
                           diag17...)
        n17(U) = sqrt(sum(u -> sum(abs2, u.Ψ) + sum(abs2, u.ψx) + sum(abs2, u.ψy) + sum(abs2, u.ψz), U))
        push!(out, (name, n17(r17.state[1]), n17(r17.state[4])))
    end

    return out
end
"""

# Evaluated at top level, not inside the @testset below: a method defined by
# include_string lands in a newer world age than the expression that ran it,
# so calling parity_cases() from within that same expression would be a
# world-age error under Julia 1.12.
include_string(@__MODULE__, PARITY_CASES_SRC)

const GPU_SCRIPT = """
using Wavezone
Wavezone.USE_GPU || (println("BACKEND-NOT-GPU"); exit(2))
$PARITY_CASES_SRC
for (name,l2,linf) in parity_cases()
    println("GPU-RESULT ", name, " ", l2, " ", linf)
end
"""

function run_gpu_subprocess()
    env = ensure_gpu_env()
    env === nothing &&
        return false, "could not create the GPU-pinned project at $GPU_ENV"
    out = IOBuffer()
    # ⚠ stderr USED TO GO TO devnull, and that is why a hard GPU failure
    # reported itself as a bare line number for months. The subprocess dies
    # with an InvalidIRError whose "Reason:" lines name the exact unsupported
    # construct; discarding them left only Julia's "Exited with error on line
    # 743", which looks like a solve.jl problem and is not. Merge it into the
    # same buffer so the @error below prints something actionable.
    cmd = pipeline(setenv(`$(Base.julia_cmd()) --project=$env -e $GPU_SCRIPT`,
                          subprocess_env()),
                   stdout=out, stderr=out)
    ok = try
        success(cmd)
    catch
        false
    end
    return ok, String(take!(out))
end

"""Parse the subprocess's `GPU-RESULT <name> <l2> <linf>` lines."""
function parse_gpu_results(text)
    results = Dict{String,Tuple{Float64,Float64}}()
    for m in eachmatch(r"^GPU-RESULT (\S+) (\S+) (\S+)$"m, text)
        l2   = tryparse(Float64, m.captures[2])
        linf = tryparse(Float64, m.captures[3])
        (l2 === nothing || linf === nothing) && continue
        results[m.captures[1]] = (l2, linf)
    end
    return results
end

@testset "CPU/GPU parity" begin

    if !gpu_host_available()
        @info "No GPU detected (nvidia-smi unavailable) -- skipping GPU parity test."
        @test_skip false
    else
        cpu = parity_cases()
        @test all(c -> isfinite(c[2]) && isfinite(c[3]), cpu)

        ok, out = run_gpu_subprocess()

        # A crash here means the GPU backend is broken outright -- kernel
        # compilation segfaults, a kernel fails to launch, etc. Report the
        # subprocess output so the failure is actionable rather than a bare
        # `false`.
        if !ok
            @error "GPU subprocess failed; backend is broken on this host" output=out
        end
        @test ok

        if ok
            gpu = parse_gpu_results(out)
            @test length(gpu) == length(cpu)

            for (name, cpu_l2, cpu_linf) in cpu
                @testset "$name" begin
                    @test haskey(gpu, name)
                    haskey(gpu, name) || continue
                    gpu_l2, gpu_linf = gpu[name]

                    # Float64 on both sides; the only expected difference is
                    # reduction/summation order, so agreement should be near
                    # round-off. A loose tolerance here would defeat the point
                    # -- it must be tight enough to catch a genuine numerical
                    # divergence between the two backends, not just a total
                    # failure to run.
                    #
                    # 1e-8 is not a guess. Measured agreement on these very
                    # cases: cauchy 1.4e-13, aligned 4e-15, embedded 3e-14
                    # relative. That leaves five or more orders of margin
                    # against false failures while staying far tighter than
                    # any real divergence.
                    @test isfinite(gpu_l2) && isfinite(gpu_linf)
                    @test isapprox(gpu_l2,   cpu_l2;   rtol=1e-8)
                    @test isapprox(gpu_linf, cpu_linf; rtol=1e-8)
                end
            end
        end
    end
end
