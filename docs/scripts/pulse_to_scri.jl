# Runs and figure of the tutorial docs/src/tutorials/pulse_to_scri.md:
#   julia --project=docs --threads=auto docs/scripts/pulse_to_scri.jl
using Wavezone, CairoMakie, Printf

ic = OutgoingDipolePulseIC(r0=44.0, width=42.0, shape=4.0)
S = 120.0
layer = HyperboloidalLayerSpec(onset=90.0, scri=S, placement=EmbeddedLayer())
prob = WaveProblem(ic; l=100.0, tmax=130.0)

# The exact flux through scri: P(τ) = (4π/3) f''(τ-S)²
exact_flux(τ) = 4π/3 * Wavezone.pulse_profile_derivatives(ic, τ - S)[3]^2
exact_energy = sum(exact_flux, range(34.0, 118.0, 200_001)) * (84.0/200_000)   # the pulse crosses scri for 34 < τ < 118

fig = Figure(size=(720, 460), fontsize=16)
ax = Axis(fig[1, 1], xlabel="hyperboloidal time τ", ylabel="energy flux at scri / 10⁻³")
for (n, nr) in ((41, 28), (61, 41), (81, 54))
    r = solve(prob, Asymmetric(DP52()), RK53(); n=n, nr=nr, CFL=0.8, layer=layer, excise=false,
              save=false, scri_diagnostics=ScriDiagnosticSpec(lmax=2, every=2))
    rad = r.radiation
    err = sqrt(sum(abs2, rad.energy_flux .- exact_flux.(rad.times))/sum(abs2, exact_flux.(rad.times)))
    @printf("RESULT n=%d samples=%d energy=%.6e exact=%.6e rel=%.3e fluxerr=%.3e\n", n, length(rad.times),
            rad.radiated_energy[end], exact_energy, rad.radiated_energy[end]/exact_energy-1, err)
    lines!(ax, rad.times, 1e3 .* rad.energy_flux; label="n = $n", linewidth=2)
end
τ = range(0, 130, 1000)
lines!(ax, τ, 1e3 .* exact_flux.(τ); label="exact", color=:black, linestyle=:dash, linewidth=2)
xlims!(ax, 25, 130)
axislegend(ax, position=:rt)
save(joinpath(@__DIR__, "..", "src", "assets", "tutorial_pulse_to_scri.png"), fig; px_per_unit=2)
