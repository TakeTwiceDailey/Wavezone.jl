# CPU and GPU

The same code runs on CPU threads and on NVIDIA GPUs, through
[ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl). The backend is a setting that
takes effect when the package loads, because the kernels are compiled for one backend.

## Threads

On the CPU, start Julia with threads, one per core:

```
julia -t auto
```

## Selecting a GPU

```julia
using Pkg; Pkg.add("Preferences")   # once
using Wavezone, Preferences
set_preferences!(Wavezone, "backend" => "GPU"; force=true)
```

Then restart Julia. The setting is stored in `LocalPreferences.toml` and stays until you change it
back to `"CPU"`. The GPU must be supported by [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl). On a
machine with several GPUs, choose one with the environment variable `CUDA_VISIBLE_DEVICES`.

## Precision

The default is double precision. Single precision is faster and halves the memory, but its rounding
errors set a floor for the accuracy, which can lie above the truncation error of a well-resolved
run. Compare a short run in both before relying on it:

```julia
set_preferences!(Wavezone, "precision" => "Float32"; force=true)
```

## Memory

`solve` prints an estimate of the memory it needs when it starts. The scalar field has 5 components
per grid point and the electromagnetic potential 20. Each 3S* integrator keeps four copies of the
state and each 2S* integrator three. With `nr = n` the grid has about ``7n^3`` points.

## Checking the GPU against the CPU

In a clone of the repository, run

```
julia --project=. scripts/run_tests.jl
```

The test suite runs on the CPU. On a machine with a working `nvidia-smi` it also starts a GPU process
and compares its results with those of the CPU.

`scripts/profile_gpu.jl` prints how long each kernel takes on the GPU.
