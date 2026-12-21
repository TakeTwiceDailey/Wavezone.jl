# ---------------------------------------------------------------------------
# Live (streamed) diagnostic histories
# ---------------------------------------------------------------------------
#
# `solve` records every diagnostic sample into an in-memory history and turns
# the histories into results only when it returns. A run that dies therefore
# loses its whole record. With `history_prefix`, every scri, Maxwell-scri, and
# absorber-flux sample is ALSO appended to a flushed TSV the moment it is
# recorded, so a killed run keeps every sample up to the kill.
#
# Only per-sample quantities are streamed. The cumulative columns (radiated
# energy, surface work) are integrals over the whole history that `solve`
# computes at the end; post-processing recomputes them from the streamed rows
# with `cumulative_time_integral`, the same rule `solve` uses.
#
# Format: line 1 `# Wavezone live history v1 (<kind>)`, line 2 `# key=value ...`
# metadata, line 3 the tab-separated column names, then one row per sample. Each
# row is written whole and flushed; a crash can leave at most one partial last
# line, which `read_live_history` drops.

const LIVE_HISTORY_VERSION = "# Wavezone live history v1"

mutable struct LiveHistory
    scri::Union{Nothing,IOStream}
    mscri::Union{Nothing,IOStream}
    surface::Union{Nothing,IOStream}
end

_live_fmt(x::Real) = repr(Float64(x))    # shortest round-trip representation

function _open_live(path::AbstractString, kind::AbstractString, meta::AbstractString, columns)
    mkpath(dirname(abspath(path)))
    io = open(path, "w")
    println(io, LIVE_HISTORY_VERSION, " (", kind, ")")
    println(io, "# ", meta)
    println(io, join(columns, "\t"))
    flush(io)
    return io
end

"""
    open_live_history(prefix, meta; scri_modes=nothing, mscri=false, mscri_modes=nothing, surface=false)

Open the streamed histories `<prefix>_scri_live.tsv` (when `scri_modes`, the
`(mode_l, mode_m)` vectors of the scalar scri quadrature, is given),
`<prefix>_mscri_live.tsv`, and `<prefix>_surface_live.tsv`. `meta` is written
verbatim as the second header line. `mscri_modes`, the `(mode_l, mode_m)` of the
Maxwell vector-harmonic modes, adds their columns to the Maxwell scri history:
`E<l>_<m>`, `B<l>_<m>` (total news), then the incident's `IE1_<m>`, `IB1_<m>`.
"""
function open_live_history(prefix::AbstractString, meta::AbstractString;
                           scri_modes=nothing, mscri::Bool=false, mscri_modes=nothing,
                           surface::Bool=false)
    scri_io = nothing
    if scri_modes !== nothing
        ls, ms = scri_modes
        cols = ["step", "tau", "E_flux", "Jx_flux", "Jy_flux", "Jz_flux", "H_flux"]
        for (l, m) in zip(ls, ms), part in ("re", "im")
            push!(cols, "N$(l)_$(m)_$part")
        end
        for (l, m) in zip(ls, ms), part in ("re", "im")
            push!(cols, "F$(l)_$(m)_$part")
        end
        scri_io = _open_live(prefix * "_scri_live.tsv", "scalar scri", meta, cols)
    end
    mcols = ["step", "tau", "E_flux", "eta_flux", "gauge_news"]
    if mscri_modes !== nothing
        ls, ms = mscri_modes
        for fam in ("E", "B"), (l, m) in zip(ls, ms), part in ("re", "im")
            push!(mcols, "$(fam)$(l)_$(m)_$part")
        end
        for fam in ("IE", "IB"), m in -1:1, part in ("re", "im")
            push!(mcols, "$(fam)1_$(m)_$part")
        end
    end
    mscri_io = mscri ? _open_live(prefix * "_mscri_live.tsv", "maxwell scri", meta, mcols) : nothing
    surface_io = surface ? _open_live(prefix * "_surface_live.tsv", "absorber surface", meta,
                                      ["step", "tau", "P_E", "P_J", "D_H", "bc_residual", "area",
                                       "Pinc_E", "Pinc_J"]) : nothing
    return LiveHistory(scri_io, mscri_io, surface_io)
end

function _write_live_row(io::IOStream, step::Integer, t::Real, vals)
    print(io, step, '\t', _live_fmt(t))
    for v in vals
        print(io, '\t', _live_fmt(v))
    end
    print(io, '\n')
    flush(io)
    return nothing
end

"""Append one scalar scri sample (fluxes, news modes, field modes)."""
function write_scri_live!(lh::Union{Nothing,LiveHistory}, step::Integer, t::Real, s::ScriSample)
    (lh === nothing || lh.scri === nothing) && return nothing
    vals = Float64[s.energy_flux, s.angular_momentum_flux[1], s.angular_momentum_flux[2],
                   s.angular_momentum_flux[3], s.helical_flux]
    for z in s.news_modes
        push!(vals, real(z), imag(z))
    end
    for z in s.field_modes
        push!(vals, real(z), imag(z))
    end
    return _write_live_row(lh.scri, step, t, vals)
end

"""Append one Maxwell scri sample: the `(energy, eta, gauge_news)` flux triple, or a
[`MaxwellScriSample`](@ref) with its modes."""
function write_mscri_live!(lh::Union{Nothing,LiveHistory}, step::Integer, t::Real, fluxes)
    (lh === nothing || lh.mscri === nothing) && return nothing
    return _write_live_row(lh.mscri, step, t, fluxes)
end

function write_mscri_live!(lh::Union{Nothing,LiveHistory}, step::Integer, t::Real, s::MaxwellScriSample)
    (lh === nothing || lh.mscri === nothing) && return nothing
    vals = collect(Float64, s.fluxes)
    for v in (s.electric_modes, s.magnetic_modes, s.incident_electric_modes, s.incident_magnetic_modes), z in v
        push!(vals, real(z), imag(z))
    end
    return _write_live_row(lh.mscri, step, t, vals)
end

"""Append one absorber surface-work sample (every field of `AbsorberFluxSample`)."""
function write_surface_live!(lh::Union{Nothing,LiveHistory}, step::Integer, t::Real,
                             s::AbsorberFluxSample)
    (lh === nothing || lh.surface === nothing) && return nothing
    return _write_live_row(lh.surface, step, t,
                           (s.energy_power, s.angular_momentum_power, s.helical_dissipation_rate,
                            s.bc_residual, s.surface_area, s.incident_energy_power,
                            s.incident_angular_momentum_power))
end

function close_live_history!(lh::Union{Nothing,LiveHistory})
    lh === nothing && return nothing
    for io in (lh.scri, lh.mscri, lh.surface)
        io !== nothing && isopen(io) && close(io)
    end
    return nothing
end

"""
    read_live_history(path) -> (meta, columns, data)

Read a text file written by [`solve`](@ref) with `history_prefix`.

Returns the metadata line, the column names, and a matrix with one row per sample.
Incomplete lines, such as the last line of an interrupted run, are skipped.
"""
function read_live_history(path::AbstractString)
    lines = readlines(path)
    @smart_assert length(lines) >= 3 && startswith(lines[1], LIVE_HISTORY_VERSION) "$path is not a Wavezone live history"
    meta = startswith(lines[2], "# ") ? lines[2][3:end] : lines[2]
    columns = split(lines[3], '\t')
    rows = Vector{Vector{Float64}}()
    for line in lines[4:end]
        fields = split(line, '\t')
        length(fields) == length(columns) || continue
        vals = tryparse.(Float64, fields)
        any(isnothing, vals) && continue
        push!(rows, Float64.(vals))
    end
    data = isempty(rows) ? zeros(0, length(columns)) : permutedims(reduce(hcat, rows))
    return meta, String.(columns), data
end

"""
    cumulative_time_integral(times, values)

The running time integral of sampled `values`, starting from zero.

It uses the rule by which [`solve`](@ref) computes radiated energies and work, of fourth
order for uniformly spaced samples. Use it to recompute these from a file read with
[`read_live_history`](@ref).
"""
cumulative_time_integral(times::AbstractVector, values::AbstractVector) =
    _cumulative_interpolatory_integral(times, values)
