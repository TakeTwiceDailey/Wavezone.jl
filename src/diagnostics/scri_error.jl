# Error of the evolved scri plane against an IC's exact layer state
# (`hyperboloidal_fU`), for convergence ladders.
#
# Each sample gathers the scri plane to the host, evaluates the exact state at
# the same points and coefficients the layer was seeded with, and records
#
#   * the relative L2 and Linf errors of the plane, all components, with the
#     scri quadrature's weights;
#   * the radiated power of BOTH planes through the SAME flux formula and
#     quadrature (`MaxwellScriDiagnosticSpec`'s for the 4-potential, the
#     scalar news flux `∮ N²` otherwise), so their difference measures only
#     the state's error, never a quadrature or formula difference.

"""
    ScriErrorDiagnosticSpec(; every=1)

Compare the solution at null infinity with the exact one. Pass it to [`solve`](@ref) as
`scri_error_diagnostics`; the result is a [`ScriErrorDiagnostics`](@ref).

It needs the [`EmbeddedLayer`](@ref) placement and initial data with an exact solution in the
layer.

- `every`: time steps between samples. The start and the end are always sampled.
  The exact solution can be expensive to evaluate.
"""
struct ScriErrorDiagnosticSpec
    every::Int
end

function ScriErrorDiagnosticSpec(; every::Integer=1)
    @smart_assert every > 0 "the scri error cadence must be positive"
    return ScriErrorDiagnosticSpec(Int(every))
end

"""
    ScriErrorDiagnostics

Errors at null infinity, from [`ScriErrorDiagnosticSpec`](@ref).

Time series, one entry per sample:

- `times`
- `l2_error`, `linf_error`: relative errors of the evolved fields
- `energy_flux`, `energy_flux_exact`: radiated power of the evolved and of the exact solution
"""
struct ScriErrorDiagnostics
    times::Vector{Float64}
    l2_error::Vector{Float64}
    linf_error::Vector{Float64}
    energy_flux::Vector{Float64}
    energy_flux_exact::Vector{Float64}
end

mutable struct ScriErrorHistory
    count::Int
    times::Vector{Float64}
    l2_error::Vector{Float64}
    linf_error::Vector{Float64}
    energy_flux::Vector{Float64}
    energy_flux_exact::Vector{Float64}
end

ScriErrorHistory(nsamples::Integer) =
    ScriErrorHistory(0,zeros(nsamples),zeros(nsamples),zeros(nsamples),zeros(nsamples),zeros(nsamples))

# Host-side tables in the quadrature's point order (qi, pi, block): the compact
# position and the layer coefficients of each scri point, and a buffer for the
# exact plane.
struct ScriErrorReference{C,S}
    positions::Vector{SVector{3,Float64}}
    coefficients::Vector{C}
    exact::Vector{S}
end

function ScriErrorReference(params,hyper,ri::Integer,::Type{S}) where {S}
    n = params.n
    positions = SVector{3,Float64}[]
    coefficients = eltype(hyper)[]
    for qi in 1:n, pi in 1:n, block in 1:6
        x,y,z = cube_to_sphere_face_point(params,(block,ri,pi,qi))
        push!(positions,SVector{3,Float64}(x,y,z))
        push!(coefficients,hyper[block,ri,pi,qi])
    end
    return ScriErrorReference(positions,coefficients,Vector{S}(undef,6n^2))
end

@inline _scri_sq(x::Number) = abs2(Float64(x))
@inline _scri_sq(x::AbstractVector) = sum(_scri_sq,x)
@inline _scri_abs(x::Number) = abs(Float64(x))
@inline _scri_abs(x::AbstractVector) = maximum(_scri_abs,x)

# The radiated power of one plane, in point order. For the 4-potential this is
# `maxwell_scri_fluxes`' energy flux; for a scalar the news flux `∮ N²`,
# `N = S ∂_τ u = -S (Ψ + D_n)/2` (a = b = 1/2 at scri), as `extract_scri!`.
function _scri_plane_power(grid::ScriQuadrature,plane::AbstractVector{<:PotentialState})
    n = isqrt(div(length(plane),6))
    return maxwell_scri_fluxes(grid,reshape(plane,6,n,n),nothing)[1]
end

function _scri_plane_power(grid::ScriQuadrature,plane::AbstractVector)
    S = grid.radius
    P = 0.0
    for k in eachindex(plane)
        U = plane[k]
        nx,ny,nz = grid.directions[k,1],grid.directions[k,2],grid.directions[k,3]
        dn = nx*Float64(U.ψx)+ny*Float64(U.ψy)+nz*Float64(U.ψz)
        N = -0.5*S*(Float64(U.Ψ)+dn)
        P += grid.weights[k]*N^2
    end
    return P
end

"""
    scri_error_sample(reference, grid, ic, plane, t) -> (l2, linf, P, P_exact)

One sample from the gathered evolved plane `plane` (point order) at time `t`.
"""
function scri_error_sample(ref::ScriErrorReference,grid::ScriQuadrature,ic,plane,t)
    Threads.@threads for k in eachindex(ref.exact)
        X = ref.positions[k]
        ref.exact[k] = hyperboloidal_fU(ic,SVector(Data.Number(t),X[1],X[2],X[3]),ref.coefficients[k])
    end
    e2,u2,einf,uinf = 0.0,0.0,0.0,0.0
    for k in eachindex(plane)
        w = grid.weights[k]
        d = plane[k] - ref.exact[k]
        e2 += w*_scri_sq(d); u2 += w*_scri_sq(ref.exact[k])
        einf = max(einf,_scri_abs(d)); uinf = max(uinf,_scri_abs(ref.exact[k]))
    end
    return sqrt(e2/u2), einf/uinf, _scri_plane_power(grid,plane), _scri_plane_power(grid,ref.exact)
end

# The scri plane of `state` in point order, gathered from the device if needed.
function _gather_scri_plane(state,ri::Integer,host_slice,device_slice)
    @static if USE_GPU
        n = size(host_slice,2)
        @parallel (1:6,1:n,1:n) gather_scri_slice!(device_slice,state,ri)
        copy!(host_slice.data,device_slice.data)
        return [host_slice[block,pi,qi] for qi in 1:n for pi in 1:n for block in 1:6]
    else
        n = size(state,3)
        return [state[block,ri,pi,qi] for qi in 1:n for pi in 1:n for block in 1:6]
    end
end

function record_scri_error_sample!(history::ScriErrorHistory,t,sample)
    history.count += 1
    k = history.count
    @smart_assert k <= length(history.times) "scri error history is full"
    history.times[k] = Float64(t)
    history.l2_error[k],history.linf_error[k],history.energy_flux[k],history.energy_flux_exact[k] = sample
    return k
end

finalize_scri_error_history(h::ScriErrorHistory) =
    ScriErrorDiagnostics(h.times[1:h.count],h.l2_error[1:h.count],h.linf_error[1:h.count],
                         h.energy_flux[1:h.count],h.energy_flux_exact[1:h.count])
