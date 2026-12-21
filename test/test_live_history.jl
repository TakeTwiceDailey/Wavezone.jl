# Streamed diagnostic histories (`solve(...; history_prefix)`, src/diagnostics/live_history.jl).
#
# 1. Exact match: every streamed row equals the in-memory history bit for bit, and the
#    cumulative columns recomputed from the rows equal the result's. Control: a perturbed
#    row is detected.
# 2. Crash survival: a child process killed (SIGKILL, through its own handle) part way
#    leaves readable files whose rows equal the first rows of the uninterrupted run. (A
#    "no file without history_prefix" control would be vacuous: nothing could create one.)
# 3. The same for the electromagnetic scattering run.
# 4. Default off: no file, and streaming does not change the result.
#
# The configuration is GPU-parity cases 17/18 (test_gpu_parity.jl): the scattered-field
# formulation on the absorbing binary, n = 101, tmax = 3, the pulse on the bodies from t ≈ 1.

using Test
using Wavezone

const LIVE_CASE_SRC = raw"""
function live_case(em::Bool; tmax=3.0, history_prefix=nothing)
    pulse = Wavezone.IncomingMultipolePulseIC(amplitude=1.0, center=40.0, width=9.5, frequency=0.0, ell=1, m=1)
    inc = em ? Wavezone.RegularHertzDipole(pulse; parity=:electric) : Wavezone.RegularScalarDipole(pulse)
    ic = Wavezone.BinaryScatteringIC(inc; R=21.0, ω=0.5/21, κ=(em ? 0.0 : nothing))
    diag = em ? (maxwell_scri_diagnostics=Wavezone.MaxwellScriDiagnosticSpec(every=4),) :
                (scri_diagnostics=Wavezone.ScriDiagnosticSpec(lmax=2, every=4),)
    hist = history_prefix === nothing ? NamedTuple() :
        (history_prefix=history_prefix, history_meta="test=live_history")
    return Wavezone.solve(Wavezone.WaveProblem(ic; l=100.0, tmax=tmax), Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53();
                        n=101, nr=41, CFL=0.8, save=false, compute_error=false,
                        layer=Wavezone.HyperboloidalLayerSpec(onset=90.0, scri=120.0, placement=Wavezone.EmbeddedLayer()),
                        excise=true, inner_shell=true, R3_in=8.8, R3_out=16.9, nr3=10, na3=12,
                        max_cfl_penalty=99.0, shell_glue=:overlap,
                        absorber_flux_diagnostics=Wavezone.AbsorberFluxDiagnosticSpec(every=4, rotation_rate=0.0),
                        diag..., hist...)
end
"""
include_string(@__MODULE__, LIVE_CASE_SRC)

col(columns, data, name) = data[:, findfirst(==(name), columns)]

# Streamed scalar scri rows against the in-memory radiation history.
function scri_matches(columns, data, rad)
    size(data, 1) == length(rad.times) || return false
    col(columns, data, "tau") == rad.times || return false
    col(columns, data, "E_flux") == rad.energy_flux || return false
    for (k, a) in enumerate(("Jx_flux", "Jy_flux", "Jz_flux"))
        col(columns, data, a) == rad.angular_momentum_flux[:, k] || return false
    end
    col(columns, data, "H_flux") == rad.helical_flux || return false
    for (k, (l, m)) in enumerate(zip(rad.mode_l, rad.mode_m))
        col(columns, data, "N$(l)_$(m)_re") == real.(rad.news_modes[:, k]) || return false
        col(columns, data, "N$(l)_$(m)_im") == imag.(rad.news_modes[:, k]) || return false
        col(columns, data, "F$(l)_$(m)_re") == real.(rad.field_modes[:, k]) || return false
        col(columns, data, "F$(l)_$(m)_im") == imag.(rad.field_modes[:, k]) || return false
    end
    return true
end

function surface_matches(columns, data, a)
    size(data, 1) == length(a.times) || return false
    col(columns, data, "tau") == a.times || return false
    col(columns, data, "P_E") == a.energy_power || return false
    col(columns, data, "P_J") == a.angular_momentum_power || return false
    col(columns, data, "D_H") == a.helical_dissipation_rate || return false
    col(columns, data, "bc_residual") == a.bc_residual || return false
    col(columns, data, "Pinc_E") == a.incident_energy_power || return false
    col(columns, data, "Pinc_J") == a.incident_angular_momentum_power || return false
    return true
end

function mscri_matches(columns, data, s)
    size(data, 1) == length(s.times) || return false
    return col(columns, data, "tau") == s.times && col(columns, data, "E_flux") == s.energy_flux &&
           col(columns, data, "eta_flux") == s.eta_flux && col(columns, data, "gauge_news") == s.gauge_news
end

@testset "Streamed diagnostic histories" begin
    dir = mktempdir()

    @testset "scalar: exact match, cumulative columns, default off" begin
        prefix = joinpath(dir, "scalar")
        r = live_case(false; history_prefix=prefix)
        meta, sc, sd = read_live_history(prefix * "_scri_live.tsv")
        _, fc, fd = read_live_history(prefix * "_surface_live.tsv")
        @test occursin("test=live_history", meta) && occursin("nt=", meta)
        @test !isfile(prefix * "_mscri_live.tsv")
        @test size(sd, 1) > 5 && size(fd, 1) > 5
        @test scri_matches(sc, sd, r.radiation)
        @test surface_matches(fc, fd, r.absorber_flux)
        @test any(!iszero, col(fc, fd, "P_E"))            # the pulse reached the bodies
        # The cumulative columns from the streamed rows, by the same rule solve uses.
        @test cumulative_time_integral(col(fc, fd, "tau"), col(fc, fd, "P_E")) == r.absorber_flux.energy_work
        @test cumulative_time_integral(col(sc, sd, "tau"), col(sc, sd, "E_flux")) == r.radiation.radiated_energy
        # Control: the comparison detects a single perturbed value.
        bad = copy(fd); bad[end ÷ 2, findfirst(==("P_E"), fc)] *= 1 + 1e-12
        @test !surface_matches(fc, bad, r.absorber_flux)
        bad = copy(sd); bad[2, findfirst(==("N1_1_im"), sc)] += eps()
        @test !scri_matches(sc, bad, r.radiation)
        # Default off: no files, and streaming does not change the result.
        r0 = live_case(false)
        @test r0.absorber_flux.energy_power == r.absorber_flux.energy_power
        @test r0.radiation.news_modes == r.radiation.news_modes
        @test count(f -> occursin("_live.tsv", f), readdir(dir)) == 2
    end

    @testset "electromagnetic: exact match" begin
        prefix = joinpath(dir, "em")
        r = live_case(true; history_prefix=prefix)
        _, mc, md = read_live_history(prefix * "_mscri_live.tsv")
        _, fc, fd = read_live_history(prefix * "_surface_live.tsv")
        @test !isfile(prefix * "_scri_live.tsv")
        @test size(md, 1) > 5
        @test mscri_matches(mc, md, r.maxwell_scri)
        @test surface_matches(fc, fd, r.absorber_flux)
        bad = copy(md); j = findfirst(==("E_flux"), mc); bad[3, j] = nextfloat(bad[3, j])
        @test !mscri_matches(mc, bad, r.maxwell_scri)
    end

    @testset "crash survival (SIGKILL through the child's handle)" begin
        ref = live_case(false)                        # the uninterrupted run, in memory
        project = dirname(Base.active_project())
        function killed_run(prefix, watch, k)
            script = joinpath(dir, "child_$(basename(prefix)).jl")
            write(script, "using Wavezone\n" * LIVE_CASE_SRC *
                          "\nlive_case(false; history_prefix=$(repr(prefix)))\n")
            cmd = `$(Base.julia_cmd()) --startup-file=no --threads=$(Threads.nthreads()) --project=$project $script`
            p = run(pipeline(cmd; stdout=devnull, stderr=devnull); wait=false)
            rows() = isfile(watch) ? max(0, countlines(watch) - 3) : 0
            t0 = time()
            while rows() < k && process_running(p) && time() - t0 < 1800
                sleep(0.2)
            end
            finished_early = !process_running(p)
            kill(p, Base.SIGKILL)                     # the handle, never a name or pattern
            wait(p)
            return finished_early
        end
        prefix = joinpath(dir, "killed")
        early = killed_run(prefix, prefix * "_surface_live.tsv", 6)
        if early
            @warn "child finished before the kill; crash test inconclusive"
            @test_skip false
        else
            _, fc, fd = read_live_history(prefix * "_surface_live.tsv")
            _, sc, sd = read_live_history(prefix * "_scri_live.tsv")
            nf = size(fd, 1)
            @test 6 <= nf < length(ref.absorber_flux.times)
            @test fd[:, 2] == ref.absorber_flux.times[1:nf]
            @test col(fc, fd, "P_E") == ref.absorber_flux.energy_power[1:nf]
            ns = size(sd, 1)
            @test col(sc, sd, "E_flux") == ref.radiation.energy_flux[1:ns]
        end
    end
end
