# API / integration smoke tests -- confirms the dispatch surface
# (WaveProblem/solve/WaveResult) actually works, at small
# resolution, on the CPU/Threads backend (test/LocalPreferences.toml pins
# backend="CPU").
#
# Every solve() call below pins an explicit, short tmax
# rather than relying on the default -- that default is
# tuned for real production runs (long enough to be scientifically
# meaningful) and can change independently of what a smoke test needs.
const TEST_TMAX = 1.0

@testset "solve() API smoke tests" begin

    @testset "a moving binary at a preset resolution, saved to disk" begin
        @test Wavezone.excision_geometry(Wavezone.BinaryScalarChargeIC()) isa Wavezone.TwoSpheres
        @test Wavezone.excision_geometry(Wavezone.BinaryChargeDipoleIC()) isa Wavezone.TwoSpheres
        outdir = mktempdir()
        # res=2 is the coarsest preset that leaves DP94 room between the spheres.
        result = Wavezone.solve(
            Wavezone.WaveProblem(Wavezone.BinaryScalarChargeIC(); tmax=TEST_TMAX),
            Wavezone.Asymmetric(Wavezone.DP94()), Wavezone.RK205();
            res=2, CFL=0.5, outdir=outdir)
        @test result isa Wavezone.WaveResult
        @test isfinite(result.final_L2_error)
        @test isfinite(result.final_Linf_error)
        @test isfinite(result.t_final)
        @test any(endswith(".h5"), readdir(outdir))
    end

    @testset "solve() across operator/algorithm families" begin
        prob = Wavezone.WaveProblem(Wavezone.PlaneWaveIC(); tmax=TEST_TMAX)

        combos = [
            (Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53()),            # asymmetric + 3S*
            (Wavezone.Asymmetric(Wavezone.DP52Dispersive()), Wavezone.RK54()),  # dispersion-preserving + 2S*
            (Wavezone.Asymmetric(Wavezone.DP73()), Wavezone.RK33()),             # asymmetric + 2S*
        ]

        for (op, alg) in combos
            result = Wavezone.solve(prob, op, alg; n=32, CFL=0.3, save=false, excise=false)
            @test result isa Wavezone.WaveResult
            @test isfinite(result.final_L2_error)
            @test isfinite(result.final_Linf_error)
        end
    end

    @testset "mixed WaveOperator(inner, OuterDirectionalOperator(...))" begin
        # A different operator per axis/region -- must compile and run
        # cleanly on both CPU and GPU backends.
        prob = Wavezone.WaveProblem(Wavezone.PlaneWaveIC(); tmax=TEST_TMAX)
        mixed_op = Wavezone.WaveOperator(
            Wavezone.Asymmetric(Wavezone.DP84()),
            Wavezone.OuterDirectionalOperator(radial=Wavezone.Asymmetric(Wavezone.DP63Dispersive()), transverse=Wavezone.Asymmetric(Wavezone.DP63())),
        )
        result = Wavezone.solve(prob, mixed_op, Wavezone.RK184(); n=32, CFL=0.3, save=false, excise=false)
        @test result isa Wavezone.WaveResult
        @test isfinite(result.final_L2_error)
        @test isfinite(result.final_Linf_error)
    end

    @testset "save=false performs no filesystem writes" begin
        outdir = mktempdir()
        datadir = joinpath(outdir, "3D_wave_data")
        prob = Wavezone.WaveProblem(Wavezone.PlaneWaveIC(); tmax=TEST_TMAX)
        Wavezone.solve(prob, Wavezone.Asymmetric(Wavezone.DP52()), Wavezone.RK53(); n=32, CFL=0.3, save=false, excise=false, outdir=datadir)
        @test !isdir(datadir)
    end

    @testset "live checkpoint file is complete and flushed" begin
        mktempdir() do root
            checkpoint = joinpath(root,"checkpoint.tsv")
            prob = Wavezone.WaveProblem(Wavezone.PlaneWaveIC(); tmax=0.2)
            result = Wavezone.solve(
                prob,Wavezone.Asymmetric(Wavezone.DP21()),Wavezone.RK33();
                n=16,CFL=0.1,save=false,excise=false,error_every=1,
                checkpoint_file=checkpoint)
            @test isfile(checkpoint)
            rows = [line for line in eachline(checkpoint)
                    if !isempty(line) && isdigit(first(line))]
            @test !isempty(rows)
            final_fields = split(last(rows),'\t')
            @test length(final_fields) == 12
            # Columns 6-8 belong to the body shells: NaN in a run without them.
            @test all(isnan, parse.(Float64, final_fields[6:8]))
            # Columns 9-11 are the exact solution's norms, column 12 the
            # discrete energy of the numerical solution: finite and positive.
            @test all(x -> isfinite(x) && x > 0, parse.(Float64, final_fields[9:12]))
            @test parse(Float64,final_fields[2]) ≈ result.t_final rtol=2e-15
            @test parse(Float64,final_fields[3]) ≈ result.final_L2_error rtol=2e-15
            @test parse(Float64,final_fields[5]) ≈ result.final_Linf_error rtol=2e-15
        end
    end

    @testset "bare operator kernel rejected by solve()" begin
        # DP52() etc. are SpatialOperatorKernels, not AbstractSpatialOperators
        # -- a scheme choice must be explicit (Asymmetric(...) or
        # Centered(...)) at the call site, so a bare kernel must not silently
        # work as an operator.
        prob = Wavezone.WaveProblem(Wavezone.PlaneWaveIC(); tmax=TEST_TMAX)
        @test_throws MethodError Wavezone.solve(prob, Wavezone.DP52(), Wavezone.RK53(); n=32, CFL=0.3, save=false, excise=false)
    end

    # These used to die with a BoundsError in the crossing search: the static
    # sphere was not checked at all, and the moving one only after the initial
    # data had already read past the edge of the grid.
    @testset "a grid too coarse for the excised region is refused by name" begin
        function refusal(op, ic=Wavezone.PlaneWaveIC(); kw...)
            try
                Wavezone.solve(Wavezone.WaveProblem(ic; l=100.0, tmax=TEST_TMAX, Rout=150.0),
                               Wavezone.Asymmetric(op), Wavezone.RK53(); CFL=0.3, save=false, kw...)
                return ""
            catch err
                return sprint(showerror, err)
            end
        end

        static = refusal(Wavezone.DP94(); n=41, r_exc=41.0)
        @test occursin("too coarse for this excised sphere", static)
        moving = refusal(Wavezone.DP52(); n=41, R_orbit=34.0)
        @test occursin("too coarse for this excised sphere", moving)
        @test occursin("reaches the cube face", refusal(Wavezone.DP52(); n=41, r_exc=60.0))
        @test occursin("the grid lines between them need",
                       refusal(Wavezone.DP52(), Wavezone.BinaryScalarChargeIC(m=0.0); n=33, r_exc=10.0))

        # The suggested n is enough.
        n_ok = parse(Int, match(r"Use n >= (\d+)", static)[1])
        @test n_ok > 41
        @test refusal(Wavezone.DP94(); n=n_ok, r_exc=41.0) == ""
    end

end
