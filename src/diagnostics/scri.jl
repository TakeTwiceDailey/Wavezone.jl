"""
    ScriDiagnosticSpec(; lmax=4, every=1, rotation_rate=0, normalization=1)

Record the scalar radiation at null infinity. Pass it to [`solve`](@ref) as
`scri_diagnostics`; the result is a [`RadiationDiagnostics`](@ref). It needs a hyperboloidal
layer.

- `lmax`: record all spherical-harmonic modes with ``\\ell`` up to this value.
- `every`: time steps between samples. The start and the end are always sampled.
- `rotation_rate`: the angular velocity ``\\Omega`` in the helical combination
  ``P_E - \\Omega P_J`` of energy and angular momentum.
- `normalization`: a factor for all fluxes and radiated quantities. The field, the news and
  their modes are not changed.
"""
struct ScriDiagnosticSpec
    lmax::Int
    every::Int
    rotation_rate::Float64
    normalization::Float64
end

function ScriDiagnosticSpec(; lmax::Integer=4, every::Integer=1,
                              rotation_rate::Real=0.0,
                              normalization::Real=1.0)
    @smart_assert lmax >= 0 "lmax must be nonnegative"
    @smart_assert every > 0 "the scri diagnostic cadence must be positive"
    @smart_assert isfinite(rotation_rate) "rotation_rate must be finite"
    @smart_assert isfinite(normalization) && normalization > 0 "normalization must be finite and positive"
    return ScriDiagnosticSpec(Int(lmax),Int(every),Float64(rotation_rate),
                              Float64(normalization))
end

"""
    ScriSample

One sample of the scalar radiation at null infinity, with the fields `energy_flux`,
`angular_momentum_flux`, `helical_flux`, `field_modes` and `news_modes`. The time series is
[`RadiationDiagnostics`](@ref).
"""
struct ScriSample
    energy_flux::Float64
    angular_momentum_flux::SVector{3,Float64}
    helical_flux::Float64
    field_modes::Vector{ComplexF64}
    news_modes::Vector{ComplexF64}
end

"""
    RadiationDiagnostics

Scalar radiation at null infinity, from [`ScriDiagnosticSpec`](@ref). Fluxes are positive
outward.

Time series, one entry or row per sample:

- `times`
- `energy_flux`, `radiated_energy`: the energy flux and its time integral
- `angular_momentum_flux`, `radiated_angular_momentum`: the same for angular momentum, with
  columns `x`, `y`, `z`
- `helical_flux`, `radiated_helical_energy`: the same for the combination
  ``\\dot E - \\Omega\\dot J_z``
- `field_modes`, `news_modes`: modes of the radiation field and of its time derivative, one
  column per mode. `mode_l` and `mode_m` give the mode of each column, and
  [`scri_mode_index`](@ref) the column of a mode.

Constants: `radius` of null infinity on the grid, `quadrature_area` of the unit sphere as
integrated on the grid, `rotation_rate` and `normalization`.
"""
struct RadiationDiagnostics
    times::Vector{Float64}
    energy_flux::Vector{Float64}
    angular_momentum_flux::Matrix{Float64}
    helical_flux::Vector{Float64}
    radiated_energy::Vector{Float64}
    radiated_angular_momentum::Matrix{Float64}
    radiated_helical_energy::Vector{Float64}
    field_modes::Matrix{ComplexF64}
    news_modes::Matrix{ComplexF64}
    mode_l::Vector{Int}
    mode_m::Vector{Int}
    quadrature_area::Float64
    radius::Float64
    rotation_rate::Float64
    normalization::Float64
end

# Host-side, precomputed cubed-sphere surface geometry and weighted harmonic
# tables. Keeping diagnostics out of Params leaves all evolution kernels and
# their isbits parameter object unchanged.
struct ScriQuadrature
    radius::Float64
    weights::Vector{Float64}
    directions::Matrix{Float64}
    mode_l::Vector{Int}
    mode_m::Vector{Int}
    ybar_weighted_real::Matrix{Float64}
    ybar_weighted_imag::Matrix{Float64}
    area::Float64
end

mutable struct ScriExtractor
    spec::ScriDiagnosticSpec
    quadrature::ScriQuadrature
    field::Vector{Float64}
    news::Vector{Float64}
    field_mode_real::Vector{Float64}
    field_mode_imag::Vector{Float64}
    news_mode_real::Vector{Float64}
    news_mode_imag::Vector{Float64}
end

mutable struct ScriHistory
    count::Int
    times::Vector{Float64}
    energy_flux::Vector{Float64}
    angular_momentum_flux::Matrix{Float64}
    helical_flux::Vector{Float64}
    field_modes::Matrix{ComplexF64}
    news_modes::Matrix{ComplexF64}
end

"""
    scri_mode_index(ell, m) -> Int

The column of the mode `(ell, m)` in `field_modes` and `news_modes` of
[`RadiationDiagnostics`](@ref), which is `ell^2 + ell + m + 1`.
"""
@inline scri_mode_index(ell::Integer,m::Integer) = ell^2+ell+m+1

function _scri_mode_labels(lmax::Integer)
    nmodes = (lmax+1)^2
    ls = Vector{Int}(undef,nmodes)
    ms = Vector{Int}(undef,nmodes)
    for ell in 0:lmax, m in -ell:ell
        k = scri_mode_index(ell,m)
        ls[k],ms[k] = ell,m
    end
    return ls,ms
end

"""
    scalar_spherical_harmonic(ell, m, nx, ny, nz)

The complex spherical harmonic ``Y_{\\ell m}`` in the direction of the unit vector
`(nx, ny, nz)`. It is orthonormal and includes the Condon-Shortley phase, so

```math
Y_{11} = -\\sqrt{\\frac{3}{8\\pi}}\\,(n_x + i n_y), \\qquad
Y_{\\ell,-m} = (-1)^m\\,\\overline{Y_{\\ell m}} .
```
"""
function scalar_spherical_harmonic(ell::Integer,m::Integer,
                                    nx::Real,ny::Real,nz::Real)
    @smart_assert ell >= 0 && abs(m) <= ell "spherical-harmonic indices require ell>=0 and |m|<=ell"
    ma = abs(m)
    x = clamp(Float64(nz),-1.0,1.0)

    # Associated Legendre P_ma^ma, including the Condon--Shortley phase.
    pmm = 1.0
    if ma > 0
        root = sqrt(max(0.0,(1.0-x)*(1.0+x)))
        factor = 1.0
        for _ in 1:ma
            pmm *= -factor*root
            factor += 2.0
        end
    end

    plm = if ell == ma
        pmm
    else
        pmmp1 = x*(2ma+1)*pmm
        if ell == ma+1
            pmmp1
        else
            pprev,pcurr = pmm,pmmp1
            for ll in (ma+2):ell
                pnext = ((2ll-1)*x*pcurr-(ll+ma-1)*pprev)/(ll-ma)
                pprev,pcurr = pcurr,pnext
            end
            pcurr
        end
    end

    logratio = loggamma(Float64(ell-ma+1))-loggamma(Float64(ell+ma+1))
    norm = sqrt((2ell+1)/(4pi)*exp(logratio))
    phi = atan(Float64(ny),Float64(nx))
    ypos = norm*plm*cis(ma*phi)
    return m >= 0 ? ypos : (isodd(ma) ? -conj(ypos) : conj(ypos))
end

"""
    build_scri_quadrature(geometry, radial_index, params, operator, lmax)

Precompute the SBP cubed-sphere quadrature and harmonic tables on a scri
grid plane. `geometry` is the host `BoundaryPoint` array for the active
hyperboloidal shell. The surface measure uses
`norm(cross(Xp,Xq))`; the stored `SqrtDetMetric` is a volume Jacobian and is
not appropriate here.
"""
function build_scri_quadrature(geometry,radial_index::Integer,params,
                               op::AbstractSpatialOperator,lmax::Integer)
    n = params.n
    radius = Float64(params.Rscri)
    npoints = 6*n*n
    mode_l,mode_m = _scri_mode_labels(lmax)
    nmodes = length(mode_l)
    weights = Vector{Float64}(undef,npoints)
    directions = Matrix{Float64}(undef,npoints,3)
    yre = Matrix{Float64}(undef,nmodes,npoints)
    yim = Matrix{Float64}(undef,nmodes,npoints)

    opp = axis_op(op,Val(:p))
    opq = axis_op(op,Val(:q))
    hp = H_table(opp)
    hq = H_table(opq)
    bwp = boundary_width(opp)
    bwq = boundary_width(opq)
    logical_h = Float64(params.h)

    point = 0
    for qi in 1:n, pi in 1:n, block in 1:6
        point += 1
        B = geometry[block,radial_index,pi,qi]
        x,y,z = Float64(B.x[1]),Float64(B.x[2]),Float64(B.x[3])
        rho = sqrt(x^2+y^2+z^2)
        nx,ny,nz = x/rho,y/rho,z/rho
        directions[point,1] = nx
        directions[point,2] = ny
        directions[point,3] = nz

        px,py,pz = Float64(B.Xp[1]),Float64(B.Xp[2]),Float64(B.Xp[3])
        qx,qy,qz = Float64(B.Xq[1]),Float64(B.Xq[2]),Float64(B.Xq[3])
        cx = py*qz-pz*qy
        cy = pz*qx-px*qz
        cz = px*qy-py*qx
        surface_jacobian = sqrt(cx^2+cy^2+cz^2)
        wp = Float64(hp[stencil_id(pi,n,bwp)])
        wq = Float64(hq[stencil_id(qi,n,bwq)])
        weight = logical_h^2*wp*wq*surface_jacobian/radius^2
        weights[point] = weight

        for k in 1:nmodes
            Y = scalar_spherical_harmonic(mode_l[k],mode_m[k],nx,ny,nz)
            # Projection is integral f*conj(Y) dOmega.
            yre[k,point] = weight*real(Y)
            yim[k,point] = -weight*imag(Y)
        end
    end

    return ScriQuadrature(radius,weights,directions,mode_l,mode_m,
                          yre,yim,sum(weights))
end

function ScriExtractor(spec::ScriDiagnosticSpec,quadrature::ScriQuadrature)
    npoints = length(quadrature.weights)
    nmodes = length(quadrature.mode_l)
    return ScriExtractor(spec,quadrature,zeros(npoints),zeros(npoints),
                         zeros(nmodes),zeros(nmodes),zeros(nmodes),zeros(nmodes))
end

@inline _scri_state(state,ri::Integer,block,pi,qi) = state[block,ri,pi,qi]
@inline _scri_state(state,::Nothing,block,pi,qi) = state[block,pi,qi]

"""
    extract_scri!(extractor, state, radial_index)

Extract a [`ScriSample`](@ref) from a host shell state. Pass `nothing` as
`radial_index` when `state` is an already gathered `(6,n,n)` scri slice.
"""
function extract_scri!(extractor::ScriExtractor,state,radial_index;
                       incident::AbstractIncidentWave=NoIncident(),τ::Real=0.0)
    grid = extractor.quadrature
    spec = extractor.spec
    npoints = length(grid.weights)
    n = isqrt(div(npoints,6))
    energy = 0.0
    jx,jy,jz = 0.0,0.0,0.0
    point = 0

    for qi in 1:n, pi in 1:n, block in 1:6
        point += 1
        U = _scri_state(state,radial_index,block,pi,qi)
        nx = grid.directions[point,1]
        ny = grid.directions[point,2]
        nz = grid.directions[point,3]
        dx,dy,dz = Float64(U.ψx),Float64(U.ψy),Float64(U.ψz)
        dn = nx*dx+ny*dy+nz*dz

        # At scri a=b=1/2 exactly. F=r*psi=rho*u and N=partial_tau F.
        utau = -0.5*(Float64(U.Ψ)+dn)
        F = grid.radius*Float64(U.ψ)
        N = grid.radius*utau
        # Scattered-field formulation: the evolved plane is the scattered
        # wave's; add the incident's closed-form radiation for the total.
        gx,gy,gz = 0.0,0.0,0.0
        if !(incident isa NoIncident)
            Fi,Ni,gx,gy,gz = incident_scri_radiation(incident,nx,ny,nz,Float64(τ)-grid.radius)
            F += Fi; N += Ni
        end
        extractor.field[point] = F
        extractor.news[point] = N

        # Cartesian rotation generators acting on F=R_scri*u. Compact
        # coordinates are X=R_scri*n, giving an overall R_scri^2 here.
        # The incident's (n×∇_n)F_inc is n×(gx,gy,gz) (zero without one).
        r2 = grid.radius^2
        dphix = r2*(ny*dz-nz*dy) + (ny*gz-nz*gy)
        dphiy = r2*(nz*dx-nx*dz) + (nz*gx-nx*gz)
        dphiz = r2*(nx*dy-ny*dx) + (nx*gy-ny*gx)
        w = grid.weights[point]
        energy += w*N^2
        jx -= w*N*dphix
        jy -= w*N*dphiy
        jz -= w*N*dphiz
    end

    mul!(extractor.field_mode_real,grid.ybar_weighted_real,extractor.field)
    mul!(extractor.field_mode_imag,grid.ybar_weighted_imag,extractor.field)
    mul!(extractor.news_mode_real,grid.ybar_weighted_real,extractor.news)
    mul!(extractor.news_mode_imag,grid.ybar_weighted_imag,extractor.news)

    field_modes = complex.(extractor.field_mode_real,extractor.field_mode_imag)
    news_modes = complex.(extractor.news_mode_real,extractor.news_mode_imag)
    scale = spec.normalization
    J = SVector{3,Float64}(scale*jx,scale*jy,scale*jz)
    energy *= scale
    helical = energy-spec.rotation_rate*J[3]
    return ScriSample(energy,J,helical,field_modes,news_modes)
end

function ScriHistory(nsamples::Integer,nmodes::Integer)
    return ScriHistory(0,zeros(nsamples),zeros(nsamples),zeros(nsamples,3),
                       zeros(nsamples),zeros(ComplexF64,nsamples,nmodes),
                       zeros(ComplexF64,nsamples,nmodes))
end

function record_scri_sample!(history::ScriHistory,time::Real,sample::ScriSample)
    i = history.count+1
    @smart_assert i <= length(history.times) "too many scri diagnostic samples"
    history.count = i
    history.times[i] = Float64(time)
    history.energy_flux[i] = sample.energy_flux
    history.angular_momentum_flux[i,:] .= sample.angular_momentum_flux
    history.helical_flux[i] = sample.helical_flux
    history.field_modes[i,:] .= sample.field_modes
    history.news_modes[i,:] .= sample.news_modes
    return i
end

# Integral of the Lagrange interpolant over one complete block of two or
# three time intervals. Shifting/scaling the nodes to [0,1] avoids loss of
# significance in long evolutions whose absolute times are large.
function _lagrange_block_integral(times,values,first::Int,last::Int)
    width = times[last]-times[first]
    width == 0 && return 0.0
    nodes = [(times[j]-times[first])/width for j in first:last]
    total = zero(eltype(values))
    for (local_j,j) in enumerate(first:last)
        coeffs = [1.0] # ascending powers
        denominator = 1.0
        xj = nodes[local_j]
        for (local_k,xk) in enumerate(nodes)
            local_k == local_j && continue
            next = zeros(length(coeffs)+1)
            for degree in eachindex(coeffs)
                next[degree] -= xk*coeffs[degree]
                next[degree+1] += coeffs[degree]
            end
            coeffs = next
            denominator *= xj-xk
        end
        basis_integral = sum(coeffs[d]/d for d in eachindex(coeffs))/denominator
        total += values[j]*basis_integral
    end
    return width*total
end

# The normal sampling cadence gives equally spaced cuts, but solve() also
# forces the final cut when `every` does not divide the number of steps. A
# short nonuniform tail can give a high-degree interpolatory rule large
# negative weights, so only apply the fourth-order block rules where their
# nodes are uniformly spaced to roundoff.
function _uniform_sample_block(times,first::Int,last::Int)
    h = times[first+1]-times[first]
    h > 0 || return false
    scale = max(1.0,maximum(abs,view(times,first:last)),abs(h))
    tolerance = 256*eps(Float64)*scale
    return all(abs((times[j]-times[j-1])-h) <= tolerance
               for j in first+2:last)
end

function _cumulative_interpolatory_integral(times::AbstractVector,
                                             values::AbstractVector)
    count = length(times)
    @smart_assert length(values) == count "time and diagnostic arrays must have equal length"
    result = zeros(promote_type(Float64,eltype(values)),count)
    count <= 1 && return result
    @smart_assert all(times[j] > times[j-1] for j in 2:count) "diagnostic times must be strictly increasing"
    result[2] = (times[2]-times[1])*(values[1]+values[2])/2
    for last in 3:count
        intervals = last-1
        first = iseven(intervals) ? last-2 : last-3
        if _uniform_sample_block(times,first,last)
            if iseven(intervals)
                result[last] = result[last-2] +
                    _lagrange_block_integral(times,values,last-2,last)
            else
                result[last] = result[last-3] +
                    _lagrange_block_integral(times,values,last-3,last)
            end
        else
            dt = times[last]-times[last-1]
            result[last] = result[last-1] +
                dt*(values[last-1]+values[last])/2
        end
    end
    return result
end

function finalize_scri_history(history::ScriHistory,extractor::ScriExtractor)
    n = history.count
    times = copy(history.times[1:n])
    energy_flux = copy(history.energy_flux[1:n])
    angular_flux = copy(history.angular_momentum_flux[1:n,:])
    helical_flux = copy(history.helical_flux[1:n])
    emitted_energy = _cumulative_interpolatory_integral(times,energy_flux)
    emitted_angular = zeros(Float64,n,3)
    for axis in 1:3
        emitted_angular[:,axis] .= _cumulative_interpolatory_integral(
            times,view(angular_flux,:,axis))
    end
    emitted_helical = _cumulative_interpolatory_integral(times,helical_flux)
    q = extractor.quadrature
    spec = extractor.spec
    return RadiationDiagnostics(
        times,energy_flux,angular_flux,helical_flux,
        emitted_energy,emitted_angular,emitted_helical,
        copy(history.field_modes[1:n,:]),copy(history.news_modes[1:n,:]),
        copy(q.mode_l),copy(q.mode_m),q.area,q.radius,
        spec.rotation_rate,spec.normalization)
end

"""Number of scri samples including the initial and forced-final cuts."""
function scri_sample_count(nt::Integer,every::Integer)
    return 1+fld(nt,every)+(nt % every == 0 ? 0 : 1)
end

# A three-dimensional gather keeps GPU diagnostics from copying a complete
# four-dimensional shell to the host at every extraction time.
@parallel_indices (block,pi,qi) function gather_scri_slice!(destination,source,ri)
    destination[block,pi,qi] = source[block,ri,pi,qi]
    return
end

function extract_current_scri!(extractor::ScriExtractor,state,ri::Integer,
                               host_slice,device_slice;
                               incident::AbstractIncidentWave=NoIncident(),τ::Real=0.0)
    @static if USE_GPU
        n = isqrt(div(length(extractor.quadrature.weights),6))
        @parallel (1:6,1:n,1:n) gather_scri_slice!(device_slice,state,ri)
        copy!(host_slice.data,device_slice.data)
        return extract_scri!(extractor,host_slice,nothing;incident=incident,τ=τ)
    else
        return extract_scri!(extractor,state,ri;incident=incident,τ=τ)
    end
end

function create_scri_datasets(file,nsamples::Integer,extractor::ScriExtractor,
                              placement::AbstractString,operator::AbstractSpatialOperator)
    nmodes = length(extractor.quadrature.mode_l)
    group = create_group(file,"scri")
    datasets = (
        times=create_dataset(group,"times",datatype(Float64),dataspace((nsamples,))),
        energy_flux=create_dataset(group,"energy_flux",datatype(Float64),dataspace((nsamples,))),
        angular_momentum_flux=create_dataset(group,"angular_momentum_flux",datatype(Float64),dataspace(3,nsamples)),
        helical_flux=create_dataset(group,"helical_flux",datatype(Float64),dataspace((nsamples,))),
        radiated_energy=create_dataset(group,"radiated_energy",datatype(Float64),dataspace((nsamples,))),
        radiated_angular_momentum=create_dataset(group,"radiated_angular_momentum",datatype(Float64),dataspace(3,nsamples)),
        radiated_helical_energy=create_dataset(group,"radiated_helical_energy",datatype(Float64),dataspace((nsamples,))),
        field_modes_real=create_dataset(group,"field_modes_real",datatype(Float64),dataspace(nmodes,nsamples)),
        field_modes_imag=create_dataset(group,"field_modes_imag",datatype(Float64),dataspace(nmodes,nsamples)),
        news_modes_real=create_dataset(group,"news_modes_real",datatype(Float64),dataspace(nmodes,nsamples)),
        news_modes_imag=create_dataset(group,"news_modes_imag",datatype(Float64),dataspace(nmodes,nsamples)),
        samples_written=create_dataset(group,"samples_written",datatype(Int64),dataspace((1,))),
        integrals_finalized=create_dataset(group,"integrals_finalized",datatype(Int64),dataspace((1,))),
    )
    datasets.samples_written[1] = Int64(0)
    datasets.integrals_finalized[1] = Int64(0)
    write(group,"mode_l",Int32.(extractor.quadrature.mode_l))
    write(group,"mode_m",Int32.(extractor.quadrature.mode_m))
    attrs = HDF5.attributes(group)
    attrs["placement"] = String(placement)
    attrs["radius"] = extractor.quadrature.radius
    attrs["quadrature_area"] = extractor.quadrature.area
    attrs["rotation_rate"] = extractor.spec.rotation_rate
    attrs["stress_tensor_normalization"] = extractor.spec.normalization
    attrs["normalization_convention"] = "canonical scalar stress tensor; positive outward flux"
    attrs["harmonic_convention"] = "orthonormal complex Y_lm, Condon-Shortley phase, exp(+i*m*phi)"
    # HDF5.jl reverses multidimensional array axes at the file boundary to
    # preserve Julia's column-major values. These Julia datasets are stored
    # as (component_or_mode,time), hence standard C/h5py readers see the
    # conventional (time,component_or_mode) ordering.
    attrs["matrix_axis_order_hdf"] = "time,component_or_mode"
    attrs["matrix_axis_order_julia"] = "component_or_mode,time"
    attrs["angular_operator_p"] = operator_name(axis_op(operator,Val(:p)))
    attrs["angular_operator_q"] = operator_name(axis_op(operator,Val(:q)))
    return (group=group,datasets=datasets)
end

function write_scri_sample!(output,index::Integer,time::Real,sample::ScriSample)
    d = output.datasets
    d.times[index] = Float64(time)
    d.energy_flux[index] = sample.energy_flux
    d.angular_momentum_flux[:,index] = sample.angular_momentum_flux
    d.helical_flux[index] = sample.helical_flux
    d.field_modes_real[:,index] = real.(sample.field_modes)
    d.field_modes_imag[:,index] = imag.(sample.field_modes)
    d.news_modes_real[:,index] = real.(sample.news_modes)
    d.news_modes_imag[:,index] = imag.(sample.news_modes)
    d.samples_written[1] = Int64(index)
    HDF5.flush(output.group)
    return nothing
end

function write_scri_integrals!(output,diagnostics::RadiationDiagnostics)
    n = length(diagnostics.times)
    d = output.datasets
    d.radiated_energy[1:n] = diagnostics.radiated_energy
    d.radiated_angular_momentum[:,1:n] = permutedims(
        diagnostics.radiated_angular_momentum)
    d.radiated_helical_energy[1:n] = diagnostics.radiated_helical_energy
    d.integrals_finalized[1] = Int64(1)
    HDF5.flush(output.group)
    return nothing
end
