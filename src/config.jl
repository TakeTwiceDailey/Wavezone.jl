# User-editable simulation defaults (WaveConfig.toml, repo root): tmax, the
# resolution index, the Klein-Gordon mass, and CFL. Read fresh from disk on
# every call rather than cached at module load time, so editing the file
# takes effect immediately in an already-running session -- unlike the
# Preferences.jl-based backend choice in backend.jl, none of these values
# affect kernel compilation, so there's no reason to fix them at load time.
# Missing keys (or a missing file) fall back to the literal defaults below,
# so a partial or absent config file never breaks a call.
#
# These are consumed as ordinary keyword-argument defaults in solve.jl --
# an explicit keyword always overrides whatever this file contains.

using TOML

const CONFIG_PATH = joinpath(dirname(@__DIR__), "WaveConfig.toml")

_load_config() = isfile(CONFIG_PATH) ? TOML.parsefile(CONFIG_PATH) : Dict{String,Any}()

"default_tmax() -> Float64: `tmax` keyword default, from WaveConfig.toml's `tmax` (falls back to 20.0)."
default_tmax() = Float64(get(_load_config(), "tmax", 20.0))

"default_res() -> Int: `res` keyword default for `run_simulation`, from WaveConfig.toml's `res` (falls back to 1)."
default_res()  = Int(get(_load_config(), "res", 1))

"default_mass() -> Float64: Klein-Gordon mass default, shared by `solve(...; m=...)` and `PlaneWaveIC`/`BinaryScalarChargeIC`'s own `m`, from WaveConfig.toml's `mass` (falls back to 0.0)."
default_mass() = Float64(get(_load_config(), "mass", 0.0))

"default_CFL() -> Float64: `CFL` keyword default, from WaveConfig.toml's `CFL` (falls back to 0.8)."
default_CFL()  = Float64(get(_load_config(), "CFL", 0.8))
