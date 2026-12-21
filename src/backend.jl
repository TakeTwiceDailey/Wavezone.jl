# Compute backend and precision selection, both chosen via Preferences.jl
# load-time settings rather than runtime solve() arguments, since
# ParallelStencil compiles kernels for one backend/type at a time. Switch
# with `Preferences.set_preferences!(Wavezone, "backend" => "GPU")` (or "CPU")
# and/or `Preferences.set_preferences!(Wavezone, "precision" => "Float32")` (or
# "Float64"), then restart Julia for it to take effect.
#
# Precision defaults to Float64 and is deliberately left a user choice, not
# hardcoded: benchmarks found Float32 a large, real win
# (3.63x on the dominant kernel) but with a real accuracy floor (~0.01 L2
# for the current wave-equation test problem) that varies enormously by
# operator and resolution -- and is expected to shift further once this
# codebase grows into a full numerical relativity code (far more FLOPs and
# evolved fields per point). There is no single correct default across that
# range, so the choice is exposed here rather than decided once in source.
#
# inbounds=true applies @inbounds to every @parallel_indices kernel's body by
# default (individually overridable per kernel via its own inbounds=...),
# eliding bounds checks in production. This is safe to leave always-on rather
# than exposing it as another Preferences toggle: Pkg.test() unconditionally
# runs with `--check-bounds=yes` (see Pkg's gen_subprocess_flags), and a
# global --check-bounds=yes forces real bounds checking regardless of any
# @inbounds annotation in the source -- so the full test suite already
# exercises genuine bounds checking on every kernel every time it's run,
# giving live confidence that eliding the checks in ordinary (non-test)
# production runs is safe. A user who wants checks in a production run too
# can still get them for free via `julia --check-bounds=yes`, which likewise
# overrides this default -- no source change or extra toggle needed either
# way.
const INBOUNDS = true

# =====================================================================
# WRITING KERNEL-REACHABLE CODE: constructs that are fine on CPU and
# fatal on GPU.
# =====================================================================
#
# Every rule below was learned from a failure in this codebase, not from a
# style guide. They share one cause: on the GPU backend, anything that
# HEAP-ALLOCATES, DISPATCHES DYNAMICALLY, or SPLATS inside a kernel is
# unimplementable, while on the CPU backend all three are at worst slow. A
# construct can therefore be correct, tested and fast on CPU and still make
# the kernel uncompilable.
#
# This applies to any function REACHABLE FROM a kernel, not merely to code
# written inside `@parallel_indices` -- most of these bit inside
# ordinary-looking helpers several calls deep.
#
#  1. NEVER PASS A RUN-TIME-CHOSEN TYPE (e.g. a `Val`) ACROSS A `@parallel`
#     BOUNDARY. Inference union-splits the launch site into one specialization
#     per combination; on CPU `@parallel` is a plain loop and that is free, on
#     GPU each branch drags in a whole cufunction/pack_arguments pipeline.
#     Twelve seams x two sides segfaulted Julia's own JIT (LLVM
#     LazyCallGraph) before a single kernel ran. Resolve on the host and pass
#     a concrete value instead. See src/domain/connections.jl.
#
#  2. NO CLOSURE MAY CAPTURE A VARIABLE ASSIGNED IN MORE THAN ONE PLACE.
#     Julia boxes such a variable; the box heap-allocates; on GPU that lowers
#     to `gpu_gc_pool_alloc`, which has no device implementation. Symptom:
#     `InvalidIRError ... unsupported call to an unknown function`, with
#     frame [1] `Box` at ./boot.jl. Assign once (a ternary suffices) or drop
#     the closure. `ntuple(i->U1[i]+U2[i],6)` over if/else-assigned U1,U2 made
#     the whole aligned-layer path unrunnable on GPU; see
#     src/ic/binary_orbiting_charge.jl.
#
#  3. NO VARIADIC `+` (OR SIMILAR) OVER MANY ARGUMENTS. Past roughly 32 args
#     Julia splats through `afoldl`, producing `jl_f__apply_iterate` -- a
#     dynamic call. Fold explicitly, two at a time. See
#     `inner_shell_interp` in src/domain/inner_shell.jl.
#
#  4. NO WIDE FLAT SUMS EVEN WHEN THEY COMPILE. A flat 64-term accumulation
#     charges local memory to every thread and exhausted device memory at
#     n=144 on a card with 20 GB free. Use nested accumulation. Same site.
#
#  5. NO ATOMICS ANYWHERE. Every transfer is a gather with a host-resolved,
#     fixed-size footprint.
#
#  6. DO NOT VARY THE PER-POINT ARRAY-READ SHAPE. Vary only the coefficients
#     applied to a fixed read; a uniform read footprint is what keeps the
#     branchy embedded/cut-cell logic compilable and coalesced.
#
# TESTING NOTE -- why several of these survived so long. This file's own
# test/LocalPreferences.toml pins the suite to CPU, so NO amount of CPU
# testing can catch any of the above. test/test_gpu_parity.jl is the only
# guard, and it is only as good as the variety it covers: rule 2 slipped
# through a parity test that exercised BOTH layer placements, because the
# broken method dispatched on the INITIAL-CONDITION type and every parity case
# happened to use the same IC. When adding a kernel-reachable method that
# dispatches on a user-facing type, add a parity case instantiating that type.

using Preferences
const USE_GPU = @load_preference("backend", "CPU") == "GPU"
const PRECISION = @load_preference("precision", "Float64") == "Float32" ? Float32 : Float64
# DP9-4's dissipation coefficient (`eps_diss(::DP94)`), default 1. A compile-time constant like the
# backend, so set it from a SEPARATE environment's LocalPreferences.toml (`dp94_eps_diss = 2.0`),
# never in a shared one that queued runs also load. 2 is what the 2D overlap test bed needs to keep
# the moving cut stable at large cut radii (measured 2026-10-31).
const DP94_EPS_DISS = Float64(@load_preference("dp94_eps_diss", 1.0))

ParallelStencil.@reset_parallel_stencil()

@static if USE_GPU
    # Explicit (not relying on @init_parallel_stencil's own internal loading
    # of its backend argument) so CUDA.reclaim() -- see solve.jl's
    # GC.gc(true) call sites -- has a guaranteed, version-independent binding
    # to call through. using an already-loaded package a second time is a
    # harmless no-op.
    using CUDA
    @init_parallel_stencil(CUDA, PRECISION, 3, inbounds=INBOUNDS)
    # Reuse the CuCellArray type (and its already-defined constructors) from
    # ParallelStencil's own CUDA extension, rather than redefining it here via
    # CellArrays.@define_CuCellArray(): that macro defines its constructor
    # methods directly on CellArrays.CellArray (owned by the CellArrays
    # package, not by this module), so calling it a second time redefines the
    # exact same methods and trips Julia's "method overwriting is not
    # permitted during precompilation" check, breaking Wavezone's own precompile
    # cache. Data.CuCellArray (the alias @init_parallel_stencil defines above)
    # doesn't have this problem but also has no working constructors -- see
    # the TODO note in ParallelStencil's ParallelKernel/Data.jl.
    const CuCellArray = Base.get_extension(ParallelStencil, :ParallelStencil_CUDAExt).CuCellArray
else
    @init_parallel_stencil(Threads, PRECISION, 3, inbounds=INBOUNDS)
end

"""
    to_device(A)

Move a host array to the compute backend, or return it unchanged on CPU.

`Data.Array` cannot serve here: it is typed to `PRECISION`, and the setup-time
tables this exists for (the mortar's gather anchors) are `Int32`. Host-side setup
data only -- never call this per step.
"""
@static if USE_GPU
    to_device(A::AbstractArray) = CuArray(A)
else
    to_device(A::AbstractArray) = A
end
