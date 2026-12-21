# Output

[`solve`](@ref) returns its results as a [`WaveResult`](@ref). It can also write them to disk.

## HDF5 files

With `save=true`, the default, each run writes one HDF5 file to `outdir`, by default `3D_wave_data/`.
Its name records the operator, the integrator and the grid. A run with the same settings overwrites
it.

| Dataset | Content |
|:--|:--|
| `times` | sample times |
| `error_L2`, `error_Linf` | relative errors over the grid |
| `error_L2_in` | relative error over the cube alone |
| `error_L2_shell` | relative error on the body-fitted shells, `NaN` without shells |
| `norm_L2`, `norm_Linf`, … | norms of the exact solution, by which the errors were divided |

The errors are present when the problem has an exact solution. The groups `scri`, `interaction` and
`slice_charges` hold the time series of the matching [diagnostics](diagnostics.md), and their
attributes record the conventions used.

```julia
using HDF5
h5open("3D_wave_data/<file>.h5") do f
    t = read(f, "scri/times")
    E = read(f, "scri/radiated_energy")
end
```

## Following a long run

Two options append every sample to a text file as soon as it is taken, so a run that is interrupted
keeps its record:

- `checkpoint_file="errors.tsv"` for the errors, when there is an exact solution
- `history_prefix="run1"` for the diagnostics at null infinity and on absorbing surfaces, in files
  such as `run1_scri_live.tsv`

[`read_live_history`](@ref) reads the second kind. These files record diagnostics only: a run cannot
be restarted from them.

## Animations

With `visualize=true` the solver draws the field in the equatorial plane as PNG frames, in
`framedir` (default `frame_output/`). `frame_every` sets the number of steps between frames. When
`ffmpeg` is installed, the frames are joined into `wave_animation.gif`.

## The final fields

`return_state=true` puts copies of the final fields into `result.state`: `U` for the cube, and `O`,
`O2`, `O3`, `O4` for the outer patches and the body-fitted shells. Each entry is one grid point with
all evolved components.
