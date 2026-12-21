# Live preview of the documentation site at http://localhost:5173:
#   julia --project=docs -i docs/preview.jl
# Call rebuild() after editing docs/src/; the open page refreshes. After editing docstrings in
# src/, restart Julia. The server stops when Julia exits.
using DocumenterVitepress

const SERVER = Ref{Union{Nothing, Base.Process}}(nothing)

stop() = SERVER[] === nothing || (kill(SERVER[]); wait(SERVER[]))

# The server is stopped during a build: it would crash on reading a half-written theme. If the
# build fails, it stays stopped until the next rebuild().
function rebuild(; draft = true)
    stop()
    copy!(ARGS, draft ? ["--draft"] : String[])
    Base.include(Main, joinpath(@__DIR__, "make.jl"))  # Documenter resolves page metadata in Main
    SERVER[] = DocumenterVitepress.node(; adjust_PATH = true, adjust_LIBPATH = true) do _
        cmd = Cmd(`node_modules/.bin/vitepress dev build/.documenter --force --strictPort`; dir = @__DIR__)
        run(pipeline(cmd; stdin = devnull, stdout, stderr); wait = false)
    end
    return nothing
end
atexit(stop)

# The first full build installs the npm packages the server needs.
rebuild(draft = isdir(joinpath(@__DIR__, "node_modules")))
