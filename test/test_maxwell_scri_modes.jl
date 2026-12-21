# Vector-harmonic modes of the electromagnetic news at scri (src/diagnostics/maxwell_scri.jl).
#
# Gate: the exact regular Hertz dipole, entered as the incident of a
# scattered-field plane whose own field is zero, must land in ℓ = 1 of its own family
# only: electric parity in E_1m, magnetic in B_1m. Its complex response
# c(φ=0) - i c(φ=π/2), the combination the analysis uses, must land in m = +1 alone.
# Controls that make the gate able to fail: the opposite combination c(0) + i c(π/2)
# must move to m = -1, and the other parity must move to the other family. The sum of
# |modes|² must equal the directly integrated flux, which tests the normalization.
#
# The quadrature is a Gauss-Legendre × uniform-φ product grid on the unit sphere (exact
# for these degrees), laid out as the 6 × n × n plane the diagnostic loops over.
using Test, LinearAlgebra
using Wavezone
const WM = Wavezone

function _sphere_quadrature(n::Integer, lmax::Integer; radius=150.0)
    nθ, nφ = 3n, 2n                     # 6n² points, exact to degree 2nθ-1 in cos θ, |m| < nφ
    x, wx = WM.gausslegendre(nθ)
    npts = 6n*n
    dirs = Matrix{Float64}(undef, npts, 3); w = Vector{Float64}(undef, npts)
    k = 0
    for i in 1:nθ, j in 1:nφ
        k += 1
        φ = 2π*(j-1)/nφ; st = sqrt(1-x[i]^2)
        dirs[k, :] .= (st*cos(φ), st*sin(φ), x[i]); w[k] = wx[i]*2π/nφ
    end
    ls, ms = WM._scri_mode_labels(lmax)
    yre = Matrix{Float64}(undef, length(ls), npts); yim = similar(yre)
    for p in 1:npts, q in eachindex(ls)
        Y = WM.scalar_spherical_harmonic(ls[q], ms[q], dirs[p, 1], dirs[p, 2], dirs[p, 3])
        yre[q, p] = w[p]*real(Y); yim[q, p] = -w[p]*imag(Y)
    end
    return WM.ScriQuadrature(radius, w, dirs, ls, ms, yre, yim, sum(w))
end

@testset "Maxwell scri vector-harmonic modes" begin
    n, lmax = 6, 4
    q = _sphere_quadrature(n, lmax)
    @test q.area ≈ 4π rtol=1e-13
    plane = fill(zero(WM.PotentialState), 6, n, n)    # the scattered field: zero
    S = q.radius
    function sample(parity, phase, u)
        prof = WM.PolynomialPulseIC(center=231.0, halfwidth=200.0, order=10, frequency=0.0, m=1,
                                    envelope=:Fprime, phase=phase)
        inc = WM.RegularHertzDipole(prof; parity=parity)
        WM.maxwell_scri_sample(q, plane, nothing; incident=inc, τ=u+S, modes=WM.MaxwellModeBuffers(q))
    end
    ls, ms = WM.maxwell_mode_labels(lmax)
    k(l, m) = findfirst(i -> ls[i] == l && ms[i] == m, eachindex(ls))
    for parity in (:electric, :magnetic), u in (150.0, 260.0, 300.0)   # not 231: the news F'' vanishes at the center
        sx, sy = sample(parity, 0.0, u), sample(parity, π/2, u)
        flux = sx.fluxes[1]
        @test flux > 0
        own, other = parity == :electric ? (:electric_modes, :magnetic_modes) : (:magnetic_modes, :electric_modes)
        # Normalization: Σ|modes|² over both families is the direct flux.
        tot = sum(abs2, sx.electric_modes) + sum(abs2, sx.magnetic_modes)
        @test tot ≈ flux rtol=1e-12
        # Family: everything in the own family, nothing in the other (the control for a swap).
        @test sum(abs2, getfield(sx, other)) < 1e-24*flux
        # ℓ = 1 only.
        @test sum(abs2, getfield(sx, own)[ls .== 1]) ≈ flux rtol=1e-12
        # Complex response: c(0) - i c(π/2) is pure m = +1; the control c(0) + i c(π/2) is pure m = -1.
        Cp = getfield(sx, own) .- im .* getfield(sy, own)
        Cm = getfield(sx, own) .+ im .* getfield(sy, own)
        @test abs2(Cp[k(1, 1)]) > 0
        @test sum(abs2, Cp) - abs2(Cp[k(1, 1)]) < 1e-24*sum(abs2, Cp)
        @test sum(abs2, Cm) - abs2(Cm[k(1, -1)]) < 1e-24*sum(abs2, Cm)
        # The incident's own ℓ = 1 modes equal the total's here (the scattered field is zero).
        @test getfield(sx, Symbol(:incident_, own)) ≈ getfield(sx, own)[ls .== 1] rtol=1e-12
        @test maximum(abs, getfield(sx, Symbol(:incident_, other))) < 1e-12*sqrt(flux)
    end
    # Without buffers the sample carries no modes and the fluxes are unchanged.
    prof = WM.PolynomialPulseIC(center=231.0, halfwidth=200.0, order=10, frequency=0.0, m=1, envelope=:Fprime)
    inc = WM.RegularHertzDipole(prof; parity=:electric)
    s0 = WM.maxwell_scri_sample(q, plane, nothing; incident=inc, τ=260.0+S)
    @test isempty(s0.electric_modes)
    @test s0.fluxes == WM.maxwell_scri_fluxes(q, plane, nothing; incident=inc, τ=260.0+S)
end
