# Runs and figure of the tutorial docs/src/tutorials/plane_wave.md:
#   julia --project=docs --threads=auto docs/scripts/plane_wave.jl
using Wavezone, CairoMakie, Printf

prob = WaveProblem(PlaneWaveIC(); l=100.0, Rout=150.0, tmax=20.0)
cases = [("DP52, RK53",  Asymmetric(DP52()), RK53(),  0.3, 3),
         ("DP73, RK184", Asymmetric(DP73()), RK184(), 0.8, 4),
         ("DP84, RK205", Asymmetric(DP84()), RK205(), 0.8, 5)]
ns = [48, 56, 64, 80]

fig = Figure(size=(620, 460), fontsize=16)
ax = Axis(fig[1, 1], xscale=log10, yscale=log10, xlabel="points per side n", ylabel="relative L₂ error",
          xticks=(ns, string.(ns)))
for (label, op, rk, CFL, order) in cases
    errs = [solve(prob, op, rk; n=n, CFL=CFL, save=false).final_L2_error for n in ns]
    x = log.(ns .- 1); y = log.(errs); mx = sum(x)/length(x); my = sum(y)/length(y)
    slope = -sum((x .- mx).*(y .- my))/sum((x .- mx).^2)
    @printf("RESULT %s errors %s order %.2f\n", label, join([@sprintf("%.3e", e) for e in errs], " "), slope)
    s = scatterlines!(ax, ns, errs; label=label, linewidth=2, markersize=11)
    lines!(ax, ns, errs[end] .* ((ns[end]-1) ./ (ns .- 1)).^order; linestyle=:dash, color=(s.color[], 0.6))
end
axislegend(ax, position=:lb)
save(joinpath(@__DIR__, "..", "src", "assets", "tutorial_plane_wave.png"), fig; px_per_unit=2)
