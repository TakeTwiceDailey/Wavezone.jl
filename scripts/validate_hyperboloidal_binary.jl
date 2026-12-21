#!/usr/bin/env julia

"""
Validate the stationary hyperboloidal layer with the exact massless binary
scalar-charge solution, moving Cartesian excision boundaries, DP5-2, and
RK53. The safe default is a short `n=61` smoke run in both placement modes.

Run with `--help` for convergence and production options.
"""

using Wavezone
using Printf

const VALID_OPTIONS = Set([
    "placement", "n", "nr", "nr2", "tfinal", "cfl", "output",
    "min-order", "aligned-onset", "aligned-scri", "embedded-onset",
    "embedded-scri", "visualize", "framedir", "frame-every",
])

function usage(io=stdout)
    println(io, """
Usage:
  julia --threads=auto --project=. scripts/validate_hyperboloidal_binary.jl [OPTIONS]

Options use --name=value syntax:
  --placement=both          both, aligned, or embedded
  --n=61                    comma-separated Cartesian/angular resolutions
  --nr=N[,N...]             shell-1 radial counts; defaults to --n
  --nr2=N[,N...]            aligned layer radial counts; defaults to --n
  --tfinal=0.1              final hyperboloidal time
  --cfl=0.1                 CFL factor
  --aligned-onset=125       aligned matching radius
  --aligned-scri=150        aligned scri coordinate
  --embedded-onset=90       embedded coefficient onset
  --embedded-scri=120       embedded scri coordinate
  --output=PATH             optional summary TSV; no file by default
  --min-order=VALUE         optional lower bound on each fitted L2 order
  --visualize=false         render one full-domain view and assemble a GIF
  --framedir=PATH           frame directory; defaults under run_output/
  --frame-every=N           optional frame cadence in timesteps
  --help                    show this message

A scalar --nr or --nr2 is repeated across all resolutions. Supplying two or
more resolutions prints pairwise and least-squares convergence orders.
Visualization requires exactly one placement and one resolution. Its GIF is
written to FRAMEDIR/wave_animation.gif when ffmpeg is available; otherwise
the rendered PNG frames are retained.
Long runs are never selected implicitly; request them with --tfinal=3000.
""")
end

function parse_options(args)
    options = Dict{String,String}()
    for arg in args
        if arg in ("--help", "-h")
            usage()
            exit()
        end
        startswith(arg, "--") || error("expected --name=value, got: $arg")
        fields = split(arg[3:end], '='; limit=2)
        length(fields) == 2 && !isempty(fields[2]) ||
            error("expected --name=value, got: $arg")
        name, value = fields
        name in VALID_OPTIONS || error("unknown option --$name; use --help")
        haskey(options, name) && error("option --$name was supplied twice")
        options[name] = value
    end
    return options
end

function parse_int_list(value, name)
    values = parse.(Int, split(value, ','))
    all(>(1), values) || error("--$name values must exceed one")
    return values
end

function parse_bool(value, name)
    value == "true" && return true
    value == "false" && return false
    error("--$name must be true or false")
end

function expand_counts(options, name, resolutions)
    values = haskey(options, name) ?
        parse_int_list(options[name], name) : copy(resolutions)
    length(values) == 1 && length(resolutions) > 1 &&
        (values = fill(only(values), length(resolutions)))
    length(values) == length(resolutions) || error(
        "--$name needs one value or $(length(resolutions)) values")
    return values
end

function fitted_order(h, errors)
    x = log.(h)
    y = log.(errors)
    xmean = sum(x) / length(x)
    ymean = sum(y) / length(y)
    return sum((x .- xmean) .* (y .- ymean)) /
           sum(abs2, x .- xmean)
end

options = parse_options(ARGS)
placement_name = get(options, "placement", "both")
placement_name in ("both", "aligned", "embedded") ||
    error("--placement must be both, aligned, or embedded")
placements = placement_name == "both" ? (:aligned, :embedded) :
             (Symbol(placement_name),)

resolutions = parse_int_list(get(options, "n", "61"), "n")
issorted(resolutions) || error("--n resolutions must be in increasing order")
length(unique(resolutions)) == length(resolutions) ||
    error("--n resolutions must be distinct")
nr_values = expand_counts(options, "nr", resolutions)
nr2_values = expand_counts(options, "nr2", resolutions)

tfinal = parse(Float64, get(options, "tfinal", "0.1"))
cfl = parse(Float64, get(options, "cfl", "0.1"))
aligned_onset = parse(Float64, get(options, "aligned-onset", "125"))
aligned_scri = parse(Float64, get(options, "aligned-scri", "150"))
embedded_onset = parse(Float64, get(options, "embedded-onset", "90"))
embedded_scri = parse(Float64, get(options, "embedded-scri", "120"))
minimum_order = haskey(options, "min-order") ?
    parse(Float64, options["min-order"]) : nothing
visualize = parse_bool(get(options, "visualize", "false"), "visualize")
frame_every = haskey(options, "frame-every") ?
    parse(Int, options["frame-every"]) : nothing

tfinal > 0 || error("--tfinal must be positive")
cfl > 0 || error("--cfl must be positive")
isnothing(frame_every) || frame_every > 0 ||
    error("--frame-every must be positive")

if visualize
    length(placements) == 1 ||
        error("--visualize=true requires one --placement, not both")
    length(resolutions) == 1 ||
        error("--visualize=true requires exactly one --n value")
elseif haskey(options, "framedir") || haskey(options, "frame-every")
    error("--framedir and --frame-every require --visualize=true")
end

frame_directory = if visualize
    get(options, "framedir", joinpath(
        "run_output", "hyperboloidal_binary_$(only(placements))_n$(only(resolutions))_frames")) |> abspath
else
    nothing
end

const DOMAIN_LENGTH = 100.0
const OPERATOR = Asymmetric(DP52())
const ALGORITHM = RK53()

rows = NamedTuple[]

for placement in placements
    onset, scri, marker = placement == :aligned ?
        (aligned_onset, aligned_scri, AlignedLayer()) :
        (embedded_onset, embedded_scri, EmbeddedLayer())
    layer = HyperboloidalLayerSpec(
        onset=onset,
        scri=scri,
        placement=marker,
    )

    println("\nValidating $placement layer: R=$onset, S=$scri, " *
            "tfinal=$tfinal, CFL=$cfl")

    for (index, n) in pairs(resolutions)
        nr = nr_values[index]
        nr2 = nr2_values[index]
        ic = BinaryScalarChargeIC(m=0.0, φ=0.23, seed=:eternal)
        problem = WaveProblem(ic; l=DOMAIN_LENGTH, tmax=tfinal)

        grid = placement == :aligned ?
            (n=n, nr=nr, nr2=nr2) : (n=n, nr=nr)
        visual_options = if visualize
            isnothing(frame_every) ?
                (visualize=true, framedir=frame_directory) :
                (visualize=true, framedir=frame_directory,
                 frame_every=frame_every)
        else
            (visualize=false,)
        end
        result = solve(
            problem,
            OPERATOR,
            ALGORITHM;
            grid...,
            layer=layer,
            CFL=cfl,
            m=0.0,
            excise=true,
            save=false,
            visual_options...,
        )

        @assert all(isfinite, (result.final_L2_error,
                               result.final_Linf_error, result.t_final))
        @assert isapprox(result.t_final, tfinal; rtol=2e-14, atol=2e-14)

        row = (
            placement=placement,
            n=n,
            nr=nr,
            nr2=placement == :aligned ? nr2 : 0,
            h=DOMAIN_LENGTH / (n - 1),
            L2=result.final_L2_error,
            Linf=result.final_Linf_error,
            tau=result.t_final,
        )
        push!(rows, row)
        @printf("  n=%d nr=%d%s h=%.8g L2=%.8e Linf=%.8e tau=%.8g\n",
                n, nr, placement == :aligned ? " nr2=$nr2" : "",
                row.h, row.L2, row.Linf, row.tau)
    end

    selected = filter(row -> row.placement == placement, rows)
    if length(selected) >= 2
        h = getproperty.(selected, :h)
        errors = getproperty.(selected, :L2)
        pairwise = [log(errors[i] / errors[i + 1]) /
                    log(h[i] / h[i + 1]) for i in 1:length(errors)-1]
        order = fitted_order(h, errors)
        println("  pairwise L2 orders: $pairwise")
        println("  fitted L2 order: $order")
        if minimum_order !== nothing
            order >= minimum_order || error(
                "$placement fitted order $order is below --min-order=$minimum_order")
        end
    elseif minimum_order !== nothing
        error("--min-order requires at least two resolutions")
    end
end

if visualize
    gif = joinpath(frame_directory, "wave_animation.gif")
    if isfile(gif)
        println("\nAnimation: $gif")
    else
        println("\nRendered frames: $frame_directory")
        println("No GIF was assembled; install ffmpeg and rerun to create it.")
    end
end

if haskey(options, "output")
    output = abspath(options["output"])
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "placement\tn\tnr\tnr2\th\tL2\tLinf\ttau")
        for row in rows
            @printf(io, "%s\t%d\t%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\n",
                    row.placement, row.n, row.nr, row.nr2, row.h,
                    row.L2, row.Linf, row.tau)
        end
    end
    println("\nWrote $(length(rows)) validation rows to $output")
end
