# Runs the test suite with Threads.nthreads()=auto, guaranteed regardless of
# how many threads the invoking `julia` process itself has (Pkg.test() spawns
# its own subprocess for the actual test run, and that subprocess does not
# reliably inherit the caller's thread count unless told to). Several tests
# (e.g. solve()'s IC setup) use Threads.@threads internally, so a plain
# `Pkg.test()` isn't wrong, just silently much slower and not representative.
#
# Usage:
#   julia --project=. scripts/run_tests.jl

using Pkg
Pkg.test(; julia_args=`--threads=auto`)
