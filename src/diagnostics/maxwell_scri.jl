# Electromagnetic radiation through future null infinity.
#
# In the layer each Cartesian component of the 4-potential is rescaled like
# the scalar, A_μ = Ω u_μ, so on scri every component has the scalar's regular
# radiation field ρ u_μ and news 𝒩_μ = S ∂_τ u_μ = -S (P_μ + D_{n,μ})/2.

"""
    MaxwellScriDiagnosticSpec(; every=1, lmax=0)

Electromagnetic radiation through future null infinity, requested from
[`solve`](@ref) for a 4-potential problem with a hyperboloidal layer. From
the news `𝒩_μ` of each Cartesian component, every sample records:

- `energy_flux = ∮ |𝒩_⊥|² dω`: the electromagnetic power, carried by the
  spatial news transverse to the radial direction `n` alone;
- `eta_flux = ∮ (-𝒩_t² + |𝒩|²) dω`: the η-weighted sum of the four scalar
  fluxes. It equals `energy_flux` up to `∮ (𝒩_r - 𝒩_t)(𝒩_r + 𝒩_t) dω`,
  which vanishes when the field is Lorenz at leading order;
- `gauge_news = ∮ (𝒩_t + 𝒩_r)² dω`, with `𝒩_r = n·𝒩`: the square of that
  leading-order gauge violation. On scri the rescaled gauge constraint is
  `ĉ = -(𝒩_t + 𝒩_r)/S`.

Fluxes are positive outward and use the scalar scri quadrature;
`radiated_energy` is the τ integral of `energy_flux`. The angular-momentum
flux of the vector field (orbital plus spin) is not implemented.

With `lmax ≥ 1` every sample also records the vector-harmonic modes of the
transverse news, `1 ≤ ℓ ≤ lmax`:

- magnetic type `B_ℓm = ∮ 𝒩·conj(X_ℓm) dω`, with `X_ℓm = L Y_ℓm/√(ℓ(ℓ+1))`
  and `L = -i x×∇` (the field of a magnetic multipole);
- electric type `E_ℓm = ∮ 𝒩·conj(n×X_ℓm) dω` (the field of an electric
  multipole).

Both families are orthonormal and tangent to the sphere, so
`Σ |E_ℓm|² + |B_ℓm|²` is `energy_flux` less the power above `lmax`. In the
scattered-field formulation the modes are those of the total news, and the
incident's own ℓ = 1 modes are recorded separately. The projections use only
the scalar `Y_ℓm` table: `L` maps `Y_ℓm` into `Y_ℓ,m±1` and `Y_ℓm`, so each
mode combines the scalar projections of the Cartesian components of `𝒩` and
`𝒩×n`, with no derivative of the data.
"""
struct MaxwellScriDiagnosticSpec
    every::Int
    lmax::Int
end

function MaxwellScriDiagnosticSpec(; every::Integer=1, lmax::Integer=0)
    @smart_assert every > 0 "the scri diagnostic cadence must be positive"
    @smart_assert lmax >= 0 "lmax must be nonnegative (0 records the fluxes only)"
    return MaxwellScriDiagnosticSpec(Int(every),Int(lmax))
end

"""
Time series returned as `WaveResult.maxwell_scri`; see [`MaxwellScriDiagnosticSpec`](@ref).
Rows of the mode matrices correspond to `times`; columns of `electric_modes` and
`magnetic_modes` use `(mode_l, mode_m)`, those of the incident's ℓ = 1 modes
`m = -1, 0, 1`. Without modes (`lmax = 0`) the mode matrices have no columns.
"""
struct MaxwellScriDiagnostics
    times::Vector{Float64}
    energy_flux::Vector{Float64}
    eta_flux::Vector{Float64}
    gauge_news::Vector{Float64}
    radiated_energy::Vector{Float64}
    radius::Float64
    mode_l::Vector{Int}
    mode_m::Vector{Int}
    electric_modes::Matrix{ComplexF64}
    magnetic_modes::Matrix{ComplexF64}
    incident_electric_modes::Matrix{ComplexF64}
    incident_magnetic_modes::Matrix{ComplexF64}
end

"""One Maxwell scri sample: the three fluxes and, with `lmax ≥ 1`, the modes."""
struct MaxwellScriSample
    fluxes::NTuple{3,Float64}
    electric_modes::Vector{ComplexF64}
    magnetic_modes::Vector{ComplexF64}
    incident_electric_modes::Vector{ComplexF64}    # ℓ = 1, m = -1, 0, 1
    incident_magnetic_modes::Vector{ComplexF64}
end

mutable struct MaxwellScriHistory
    count::Int
    times::Vector{Float64}
    energy_flux::Vector{Float64}
    eta_flux::Vector{Float64}
    gauge_news::Vector{Float64}
    electric_modes::Matrix{ComplexF64}
    magnetic_modes::Matrix{ComplexF64}
    incident_electric_modes::Matrix{ComplexF64}
    incident_magnetic_modes::Matrix{ComplexF64}
end

MaxwellScriHistory(nsamples::Integer,nmodes::Integer=0) =
    MaxwellScriHistory(0,zeros(nsamples),zeros(nsamples),zeros(nsamples),zeros(nsamples),
                       zeros(ComplexF64,nsamples,nmodes),zeros(ComplexF64,nsamples,nmodes),
                       zeros(ComplexF64,nsamples,nmodes > 0 ? 3 : 0),
                       zeros(ComplexF64,nsamples,nmodes > 0 ? 3 : 0))

# Vector-harmonic labels: every (ℓ, m) with 1 ≤ ℓ ≤ lmax, in the scalar order.
function maxwell_mode_labels(lmax::Integer)
    ls,ms = _scri_mode_labels(lmax)
    keep = ls .>= 1
    return ls[keep],ms[keep]
end

"""
    MaxwellModeBuffers(quadrature)

Work arrays for the vector-harmonic projection: the six scalar fields
`(𝒩_x, 𝒩_y, 𝒩_z, (𝒩×n)_x, (𝒩×n)_y, (𝒩×n)_z)` of the total news and the same
six of the incident's alone, one column each, and their scalar projections.
`quadrature` must carry the scalar table up to the wanted `lmax`.
"""
struct MaxwellModeBuffers
    fields::Matrix{Float64}        # npoints × 12
    proj_re::Matrix{Float64}       # nscalar × 12
    proj_im::Matrix{Float64}
    mode_l::Vector{Int}
    mode_m::Vector{Int}
end

function MaxwellModeBuffers(grid::ScriQuadrature)
    npoints = length(grid.weights); nscalar = length(grid.mode_l)
    lmax = maximum(grid.mode_l)
    @smart_assert lmax >= 1 "vector-harmonic modes need a scalar table with lmax ≥ 1"
    ls,ms = maxwell_mode_labels(lmax)
    return MaxwellModeBuffers(zeros(npoints,12),zeros(nscalar,12),zeros(nscalar,12),ls,ms)
end

# a(ℓ,m) = ∮ V·conj(L Y_ℓm)/√(ℓ(ℓ+1)) dω from the scalar projections P_k(ℓ,m') = ∮ V_k conj(Y_ℓm'):
# L_x Y = (a₊Y_{m+1} + a₋Y_{m-1})/2, L_y Y = (a₊Y_{m+1} - a₋Y_{m-1})/(2i), L_z Y = mY, so
# a = [a₊(P_x + iP_y)(m+1) + a₋(P_x - iP_y)(m-1)]/2 + m P_z(m), all over √(ℓ(ℓ+1)).
function _vector_mode(P,col0::Integer,ell::Integer,m::Integer)
    ap = sqrt(Float64((ell-m)*(ell+m+1))); am = sqrt(Float64((ell+m)*(ell-m+1)))
    a = complex(0.0)
    if m < ell
        k = scri_mode_index(ell,m+1)
        a += ap/2*(P[k,col0+1] + im*P[k,col0+2])
    end
    if m > -ell
        k = scri_mode_index(ell,m-1)
        a += am/2*(P[k,col0+1] - im*P[k,col0+2])
    end
    a += m*P[scri_mode_index(ell,m),col0+3]
    return a/sqrt(Float64(ell*(ell+1)))
end

function _maxwell_modes(grid::ScriQuadrature,buf::MaxwellModeBuffers)
    mul!(buf.proj_re,grid.ybar_weighted_real,buf.fields)
    mul!(buf.proj_im,grid.ybar_weighted_imag,buf.fields)
    P = complex.(buf.proj_re,buf.proj_im)
    # columns 1-3: 𝒩 (magnetic type), 4-6: 𝒩×n (electric type), 7-12 the incident's
    B = [_vector_mode(P,0,l,m) for (l,m) in zip(buf.mode_l,buf.mode_m)]
    E = [_vector_mode(P,3,l,m) for (l,m) in zip(buf.mode_l,buf.mode_m)]
    IB = [_vector_mode(P,6,1,m) for m in -1:1]
    IE = [_vector_mode(P,9,1,m) for m in -1:1]
    return E,B,IE,IB
end

"""
    maxwell_scri_fluxes(quadrature, state, radial_index) -> (energy, eta, gauge)

The three fluxes of [`MaxwellScriDiagnosticSpec`](@ref) from a host shell
state (or, with `radial_index = nothing`, a gathered `(6,n,n)` scri slice).
"""
function maxwell_scri_fluxes(grid::ScriQuadrature,state,radial_index;
                             incident::AbstractIncidentWave=NoIncident(),τ::Real=0.0,
                             modes::Union{Nothing,MaxwellModeBuffers}=nothing)
    npoints = length(grid.weights)
    n = isqrt(div(npoints,6))
    S = grid.radius
    energy,eta,gauge = 0.0,0.0,0.0
    point = 0
    for qi in 1:n, pi in 1:n, block in 1:6
        point += 1
        U = _scri_state(state,radial_index,block,pi,qi)
        nx,ny,nz = grid.directions[point,1],grid.directions[point,2],grid.directions[point,3]
        Dn = nx*U.ψx + ny*U.ψy + nz*U.ψz
        # At scri a = b = 1/2 exactly, so ∂_τ u_μ = -(P_μ + D_{n,μ})/2.
        N = (-S/2)*(U.Ψ + Dn)
        Nt = Float64(N[1]); Nx,Ny,Nz = Float64(N[2]),Float64(N[3]),Float64(N[4])
        # Scattered-field formulation: add the incident's closed-form news.
        Ix,Iy,Iz = 0.0,0.0,0.0
        if !(incident isa NoIncident)
            It,Ix,Iy,Iz = incident_scri_news(incident,nx,ny,nz,Float64(τ)-S)
            Nt += It; Nx += Ix; Ny += Iy; Nz += Iz
        end
        if modes !== nothing
            F = modes.fields
            F[point,1],F[point,2],F[point,3] = Nx,Ny,Nz
            F[point,4],F[point,5],F[point,6] = Ny*nz-Nz*ny, Nz*nx-Nx*nz, Nx*ny-Ny*nx
            F[point,7],F[point,8],F[point,9] = Ix,Iy,Iz
            F[point,10],F[point,11],F[point,12] = Iy*nz-Iz*ny, Iz*nx-Ix*nz, Ix*ny-Iy*nx
        end
        Nr = nx*Nx + ny*Ny + nz*Nz
        N2 = Nx^2 + Ny^2 + Nz^2
        w = grid.weights[point]
        energy += w*(N2 - Nr^2)
        eta    += w*(N2 - Nt^2)
        gauge  += w*(Nt + Nr)^2
    end
    return energy,eta,gauge
end

"""
    maxwell_scri_sample(quadrature, state, radial_index; incident, τ, modes=nothing)

A [`MaxwellScriSample`](@ref): the fluxes of [`maxwell_scri_fluxes`](@ref) and,
with `modes` (a [`MaxwellModeBuffers`](@ref)), the vector-harmonic modes.
"""
function maxwell_scri_sample(grid::ScriQuadrature,state,radial_index;
                             incident::AbstractIncidentWave=NoIncident(),τ::Real=0.0,
                             modes::Union{Nothing,MaxwellModeBuffers}=nothing)
    fluxes = maxwell_scri_fluxes(grid,state,radial_index;incident=incident,τ=τ,modes=modes)
    modes === nothing && return MaxwellScriSample(fluxes,ComplexF64[],ComplexF64[],ComplexF64[],ComplexF64[])
    return MaxwellScriSample(fluxes,_maxwell_modes(grid,modes)...)
end

function record_maxwell_scri_sample!(history::MaxwellScriHistory,time::Real,fluxes)
    history.count += 1
    k = history.count
    @smart_assert k <= length(history.times) "maxwell scri history is full"
    history.times[k] = time
    history.energy_flux[k],history.eta_flux[k],history.gauge_news[k] = fluxes
    return k
end

function record_maxwell_scri_sample!(history::MaxwellScriHistory,time::Real,s::MaxwellScriSample)
    k = record_maxwell_scri_sample!(history,time,s.fluxes)
    if size(history.electric_modes,2) > 0
        history.electric_modes[k,:] .= s.electric_modes
        history.magnetic_modes[k,:] .= s.magnetic_modes
        history.incident_electric_modes[k,:] .= s.incident_electric_modes
        history.incident_magnetic_modes[k,:] .= s.incident_magnetic_modes
    end
    return k
end

"""Gather the scri plane (on GPU) and extract a [`MaxwellScriSample`](@ref)."""
function extract_current_maxwell_scri(quadrature::ScriQuadrature,state,ri::Integer,
                                      host_slice,device_slice;
                                      incident::AbstractIncidentWave=NoIncident(),τ::Real=0.0,
                                      modes::Union{Nothing,MaxwellModeBuffers}=nothing)
    @static if USE_GPU
        n = isqrt(div(length(quadrature.weights),6))
        @parallel (1:6,1:n,1:n) gather_scri_slice!(device_slice,state,ri)
        copy!(host_slice.data,device_slice.data)
        return maxwell_scri_sample(quadrature,host_slice,nothing;incident=incident,τ=τ,modes=modes)
    else
        return maxwell_scri_sample(quadrature,state,ri;incident=incident,τ=τ,modes=modes)
    end
end

function finalize_maxwell_scri_history(history::MaxwellScriHistory,radius,
                                       mode_l::Vector{Int}=Int[],mode_m::Vector{Int}=Int[])
    n = history.count
    times = history.times[1:n]
    energy = history.energy_flux[1:n]
    return MaxwellScriDiagnostics(times,energy,history.eta_flux[1:n],
                                  history.gauge_news[1:n],
                                  _cumulative_interpolatory_integral(times,energy),
                                  Float64(radius),mode_l,mode_m,
                                  history.electric_modes[1:n,:],history.magnetic_modes[1:n,:],
                                  history.incident_electric_modes[1:n,:],
                                  history.incident_magnetic_modes[1:n,:])
end
