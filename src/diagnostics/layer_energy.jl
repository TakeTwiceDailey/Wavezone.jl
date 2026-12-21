# The discrete energy budget of an embedded hyperboloidal layer
# (arXiv:2612.12985 Sec. "The layer as a stationary 3+1 background").
#
# The flux-form system conserves the ∂_τ Killing energy exactly up to its
# boundary rows: with the SBP norm, the bulk RHS satisfies dE/dτ = Σ faces to
# roundoff (test/test_layer_energy_identity.jl). In a full run the remaining
# faces are the scri row, which removes energy point by point, and the
# block interfaces, whose SATs are dissipative. So
#
#     defect(τ) = E(τ) - E(0) + ∫ scri_power dτ
#
# collects ONLY the interface SATs, the damping terms, artificial dissipation
# and time-integration error. The energy is a seminorm on scri (it does not
# see the zero-speed incoming mode there), so a positive norm and that mode
# are recorded alongside as growth monitors. A 4-potential is four scalars:
# every quantity is the Euclidean sum over the Cartesian components.

"""
    LayerEnergyDiagnosticSpec(; every=1)

Record the energy budget and the constraints of a run with an embedded hyperboloidal layer.
Pass it to [`solve`](@ref) as `layer_energy_diagnostics`; the result is a
[`LayerEnergyDiagnostics`](@ref).

It needs the [`EmbeddedLayer`](@ref) placement and, for electromagnetic fields, the
[`InertialPotential`](@ref) form.

- `every`: time steps between samples. The start and the end are always sampled.
  The radiated power is integrated from these samples, so they must resolve it.
"""
struct LayerEnergyDiagnosticSpec
    every::Int
end

function LayerEnergyDiagnosticSpec(; every::Integer=1)
    @smart_assert every > 0 "the layer energy diagnostic cadence must be positive"
    return LayerEnergyDiagnosticSpec(Int(every))
end

"""
    LayerEnergyDiagnostics

Energy budget and constraints with an embedded layer, from
[`LayerEnergyDiagnosticSpec`](@ref). For electromagnetic fields every quantity sums over the
four components of the potential.

Time series, one entry per sample:

- `times`
- `energy`, `cube_energy`, `shell_energy`: the conserved energy, in total, in the cube and in
  the outer patches
- `scri_power`, `radiated_energy`: the power leaving through null infinity, never negative,
  and its time integral
- `defect`: the relative error of the budget,
  ``[E(\\tau) - E(0) + E_{\\rm rad}(\\tau)]/E(0)``. It collects everything that does not
  conserve energy: coupling between grid blocks, damping, dissipation and time-stepping
  errors.
- `norm`: a positive measure of the size of all fields, to detect growth
- `scri_incoming`: the largest incoming characteristic field at null infinity, which the
  energy does not control
- `derivative_constraint_l2`, `derivative_constraint_scri`: root mean square of the
  derivative constraint in the outer patches and at null infinity
- `gauge_constraint_l2`, `gauge_constraint_scri`: the same for the gauge constraint, or `NaN`
  for a scalar field
"""
struct LayerEnergyDiagnostics
    times::Vector{Float64}
    energy::Vector{Float64}
    cube_energy::Vector{Float64}
    shell_energy::Vector{Float64}
    scri_power::Vector{Float64}
    radiated_energy::Vector{Float64}
    defect::Vector{Float64}
    norm::Vector{Float64}
    scri_incoming::Vector{Float64}
    derivative_constraint_l2::Vector{Float64}
    derivative_constraint_scri::Vector{Float64}
    gauge_constraint_l2::Vector{Float64}
    gauge_constraint_scri::Vector{Float64}
end

const _LAYER_ENERGY_FIELDS = (:cube_energy,:shell_energy,:scri_power,:norm,:scri_incoming,
                              :derivative_constraint_l2,:derivative_constraint_scri,
                              :gauge_constraint_l2,:gauge_constraint_scri)

mutable struct LayerEnergyHistory
    count::Int
    times::Vector{Float64}
    samples::Matrix{Float64}          # one column per entry of _LAYER_ENERGY_FIELDS
end

LayerEnergyHistory(nsamples::Integer) =
    LayerEnergyHistory(0,zeros(nsamples),zeros(nsamples,length(_LAYER_ENERGY_FIELDS)))

# The Cartesian components as scalar states.
@inline _scalar_parts(U::ScalarState) = (U,)
@inline _scalar_parts(U::PotentialState) = ntuple(μ -> component(U,μ),Val(4))

@inline _cauchy_scalar_energy(s::ScalarState) =
    Float64(((s.Ψ^2+s.ψx^2)+(s.ψy^2+s.ψz^2))/2)
@inline _euclid_cauchy_density(U,x,mass) =
    (sum(_cauchy_scalar_energy,_scalar_parts(U)),0.0)

@inline function _layer_scalar_energy(s::ScalarState,C,N)
    nx,ny,nz = N
    Dn = nx*s.ψx + ny*s.ψy + nz*s.ψz
    Dperp2 = s.ψx^2 + s.ψy^2 + s.ψz^2 - Dn^2
    return Float64(C.a*s.Ψ^2/2 + C.b*s.Ψ*Dn + (C.ell*Dperp2 + C.a*Dn^2)/2 - C.source*s.ψ^2/2)
end

@inline _scalar_norm2(s::ScalarState) =
    Float64((s.ψ^2 + s.ψx^2 + s.ψy^2 + s.ψz^2 + s.Ψ^2)/2)

_layer_gauge_sq(U::ScalarState,C,N) = NaN
_layer_gauge_sq(U::PotentialState,C,N) = Float64(layer_gauge_constraint(U,C,N))^2

"""
    layer_energy_sample(wop, U, O, geometry, Phi, params) -> NTuple

One sample of [`LayerEnergyDiagnosticSpec`](@ref) from host arrays: the cube
state `U`, shell 1's state `O` and its geometry (embedded placement).
"""
function layer_energy_sample(wop::WaveOperator,U,O,geometry,Phi,params)
    cube = _cartesian_slice_contribution(wop.inner,U,Phi,params;
                                         density=_euclid_cauchy_density)
    op = wop.outer
    n,nr,h = params.n,params.nr,params.h
    opr,opp,opq = axis_op(op,Val(:radial)),axis_op(op,Val(:p)),axis_op(op,Val(:q))
    hr,hp,hq = H_table(opr),H_table(opp),H_table(opq)
    br,bp,bq = boundary_width(opr),boundary_width(opp),boundary_width(opq)

    shell_energy = 0.0; norm2 = 0.0; scri_row = 0.0; incoming = 0.0
    dc2 = 0.0; dc2_scri = 0.0; gc2 = 0.0; gc2_scri = 0.0; vol = 0.0; area = 0.0
    for qi in 1:n, pi in 1:n, ri in 1:nr, block in 1:6
        inds = (block,ri,pi,qi)
        Oxyz = O[inds...]
        C = geometry.Hyper[inds...]; N = geometry.Normal[inds...]
        Λi = geometry.Λi[inds...]; J = geometry.SqrtDetMetric[inds...]
        wp,wq = hp[stencil_id(pi,n,bp)],hq[stencil_id(qi,n,bq)]
        W = h^3*hr[stencil_id(ri,nr,br)]*wp*wq*J
        parts = _scalar_parts(Oxyz)
        shell_energy += W*sum(s -> _layer_scalar_energy(s,C,N),parts)
        norm2 += W*sum(_scalar_norm2,parts)

        # C_i = Λ^a_i D_a u - D_i with the evolution's own gradient (D-).
        Hr,Hp,Hq = slice_outer_array(op,O,Oxyz,params,nr,n,inds)
        Dsu,Dpu,Dqu = BGrad(op,fψ,Hr,Hp,Hq,params,nr,n,inds)
        Λc = ThreeTensor(Tuple(Λi))
        Cx = Λc[1,1]*Dsu + Λc[1,2]*Dpu + Λc[1,3]*Dqu - Oxyz.ψx
        Cy = Λc[2,1]*Dsu + Λc[2,2]*Dpu + Λc[2,3]*Dqu - Oxyz.ψy
        Cz = Λc[3,1]*Dsu + Λc[3,2]*Dpu + Λc[3,3]*Dqu - Oxyz.ψz
        dc = Float64(sum(abs2,Cx) + sum(abs2,Cy) + sum(abs2,Cz))
        gc = _layer_gauge_sq(Oxyz,C,N)
        dc2 += W*dc; gc2 += W*gc; vol += W

        if ri == nr
            # This block's radial face row of the SBP identity, side +1.
            lam = _inverse_jacobian_column(Λi,1)
            row = sum(s -> Float64(hyperboloidal_v_normal(s,C,N)*
                                   hyperboloidal_mapped_flux_normal(s,C,N,lam,J)),parts)
            scri_row += h^2*wp*wq*row
            nx,ny,nz = N
            for s in parts
                incoming = max(incoming,abs(Float64(s.Ψ - (nx*s.ψx + ny*s.ψy + nz*s.ψz))))
            end
            a = h^2*wp*wq
            dc2_scri += a*dc; gc2_scri += a*gc; area += a
        end
    end
    return (cube.energy,shell_energy,-scri_row,norm2 + cube_norm(U,wop,Phi,params),
            incoming,sqrt(dc2/vol),sqrt(dc2_scri/area),sqrt(gc2/vol),sqrt(gc2_scri/area))
end

@inline _euclid_norm_density(U,x,mass) = (sum(_scalar_norm2,_scalar_parts(U)),0.0)
cube_norm(U,wop,Phi,params) =
    _cartesian_slice_contribution(wop.inner,U,Phi,params;density=_euclid_norm_density).energy

function extract_current_layer_energy(wop::WaveOperator,Us,Os,geometry,Phi,params,host_buffers)
    @static if USE_GPU
        copy!(host_buffers.inner.data,Us[1].data)
        copy!(host_buffers.shell1.data,Os[1].data)
        params.excise && copy!(host_buffers.phi.data,Phi.data)
        return layer_energy_sample(wop,host_buffers.inner,host_buffers.shell1,
                                   host_buffers.shell1_geometry,
                                   params.excise ? host_buffers.phi : nothing,params)
    else
        return layer_energy_sample(wop,Us[1],Os[1],geometry,
                                   params.excise ? Phi : nothing,params)
    end
end

function record_layer_energy_sample!(history::LayerEnergyHistory,time::Real,sample)
    history.count += 1
    k = history.count
    @smart_assert k <= length(history.times) "layer energy history is full"
    history.times[k] = time
    history.samples[k,:] .= sample
    return k
end

function finalize_layer_energy_history(history::LayerEnergyHistory)
    k = history.count
    t = history.times[1:k]
    col(name) = history.samples[1:k,findfirst(==(name),_LAYER_ENERGY_FIELDS)]
    cubeE,shellE,power = col(:cube_energy),col(:shell_energy),col(:scri_power)
    E = cubeE .+ shellE
    radiated = _cumulative_interpolatory_integral(t,power)
    defect = (E .- E[1] .+ radiated) ./ E[1]
    return LayerEnergyDiagnostics(t,E,cubeE,shellE,power,radiated,defect,
                                  col(:norm),col(:scri_incoming),
                                  col(:derivative_constraint_l2),col(:derivative_constraint_scri),
                                  col(:gauge_constraint_l2),col(:gauge_constraint_scri))
end
