"""
    SliceChargeDiagnosticSpec(; every=1, rotation_rate=0, normalization=1)

Record the energy and angular momentum of the field on each time slice, including the part
in a hyperboloidal layer. Pass it to [`solve`](@ref) as `slice_charge_diagnostics`; the
result is a [`SliceChargeDiagnostics`](@ref).

- `every`: time steps between samples. The start and the end are always sampled.
- `rotation_rate`: the angular velocity ``\\Omega`` in the helical combination
  ``E - \\Omega J_z`` of energy and angular momentum.
- `normalization`: a factor for all charges. Use the same value in every diagnostic of an
  energy budget.

On a GPU every sample copies the fields to the host, so sample sparsely.
"""
struct SliceChargeDiagnosticSpec
    every::Int
    rotation_rate::Float64
    normalization::Float64
end

function SliceChargeDiagnosticSpec(; every::Integer=1,
                                     rotation_rate::Real=0.0,
                                     normalization::Real=1.0)
    @smart_assert every > 0 "the slice-charge diagnostic cadence must be positive"
    @smart_assert isfinite(rotation_rate) "rotation_rate must be finite"
    @smart_assert isfinite(normalization) && normalization > 0 "normalization must be finite and positive"
    return SliceChargeDiagnosticSpec(
        Int(every),Float64(rotation_rate),Float64(normalization))
end

"""Energy and z-angular momentum carried by one numerical subdomain."""
struct SliceChargeContribution
    energy::Float64
    angular_momentum_z::Float64
end

"""
    SliceChargeSample

One sample of the energy and angular momentum on a time slice. The totals are `energy`,
`angular_momentum_z` and `helical_charge`; the fields `cartesian`, `shell1`, `shell2` and
`shell3` hold the contribution of each part of the grid. The time series is
[`SliceChargeDiagnostics`](@ref).
"""
struct SliceChargeSample
    energy::Float64
    angular_momentum_z::Float64
    helical_charge::Float64
    cartesian::SliceChargeContribution
    shell1::SliceChargeContribution
    shell2::SliceChargeContribution
    # Shell 3 (the body-fitted inner shell) tiles with the Cartesian sum rather
    # than overlapping it: the Cartesian rule drops every point with phi<=0, and
    # shell 3 covers exactly R3_in..R3_out, so the totals below are a partition
    # with no double counting. That is what makes the interface's energy budget
    # closeable from these numbers.
    shell3::SliceChargeContribution
end

"""
    SliceChargeDiagnostics

Energy and angular momentum on each time slice, from
[`SliceChargeDiagnosticSpec`](@ref).

Time series, one entry per sample:

- `times`
- `energy`, `angular_momentum_z`, `helical_charge`: totals over the whole grid. The helical
  charge is ``E - \\Omega J_z``.
- `cartesian_energy`, `cartesian_angular_momentum_z`: the part in the cube
- `shell1_energy`, `shell1_angular_momentum_z`: the part in the outer patches
- `shell2_energy`, `shell2_angular_momentum_z`: the part in the second set of patches
- `shell3_energy`, `shell3_angular_momentum_z`: the part in the body-fitted shells

Constants: `rotation_rate` and `normalization`.
"""
struct SliceChargeDiagnostics
    times::Vector{Float64}
    energy::Vector{Float64}
    angular_momentum_z::Vector{Float64}
    helical_charge::Vector{Float64}
    cartesian_energy::Vector{Float64}
    cartesian_angular_momentum_z::Vector{Float64}
    shell1_energy::Vector{Float64}
    shell1_angular_momentum_z::Vector{Float64}
    shell2_energy::Vector{Float64}
    shell2_angular_momentum_z::Vector{Float64}
    shell3_energy::Vector{Float64}
    shell3_angular_momentum_z::Vector{Float64}
    rotation_rate::Float64
    normalization::Float64
end

mutable struct SliceChargeHistory
    count::Int
    times::Vector{Float64}
    energy::Vector{Float64}
    angular_momentum_z::Vector{Float64}
    helical_charge::Vector{Float64}
    cartesian_energy::Vector{Float64}
    cartesian_angular_momentum_z::Vector{Float64}
    shell1_energy::Vector{Float64}
    shell1_angular_momentum_z::Vector{Float64}
    shell2_energy::Vector{Float64}
    shell2_angular_momentum_z::Vector{Float64}
    shell3_energy::Vector{Float64}
    shell3_angular_momentum_z::Vector{Float64}
end

function SliceChargeHistory(nsamples::Integer)
    @smart_assert nsamples > 0 "slice-charge history must have positive capacity"
    arrays = ntuple(_ -> zeros(Float64,nsamples),12)
    return SliceChargeHistory(0,arrays...)
end

# ---------------------------------------------------------------------------
# Continuum densities
# ---------------------------------------------------------------------------

"""
    cauchy_slice_charge_density(U, x, mass=0) -> (energy, Jz)

Canonical Klein--Gordon energy and z-angular-momentum densities on a
Minkowski `t=constant` slice.  The stored Cauchy variable is
`Psi=-partial_t psi`, so the convention is

    e = (Psi^2 + |grad psi|^2 + mass^2 psi^2)/2,
    jz = Psi * partial_phi psi,
    partial_phi psi = -y psi_x + x psi_y.

This sign is the one used by the interaction and scri diagnostics.
"""
Base.@propagate_inbounds @inline function cauchy_slice_charge_density(
        U::ScalarState,x,mass::Real=0)
    m = mass
    energy = ((U.Ψ^2+U.ψx^2)+(U.ψy^2+U.ψz^2)+m^2*U.ψ^2)/2
    angular_momentum_z = U.Ψ*(-x[2]*U.ψx+x[1]*U.ψy)
    return energy,angular_momentum_z
end

"""
    hyperboloidal_slice_charge_density(U, C, X, normal)
        -> (energy, Jz)

Regular physical energy and z-angular-momentum densities per compact
Euclidean volume `d^3X` on a stationary hyperboloidal slice.  Here the
physical field is `psi=Omega*u`, `r=rho/Omega`, and
`t=tau+r-rho`.  The evolved fields are `(u,D_i,P)`, with

    u_tau = -a*P-b*D_n,
    q = d rho/d r = Omega^2/ell,
    H = d(r-rho)/dr = 1-q.

Writing `D_perp=D-normal*D_n`, the pullback of the canonical physical
stress-tensor charge is

    e_tau = 1/2 [ Z^2/ell + W^2/a + ell*|D_perp|^2 ],
    Z = H*Omega'*u-Omega*P,
    W = a*(D_n+H*P)+(Omega*Omega'/ell)*u.

No division by `Omega` occurs, so this expression includes the scri plane.
For angular momentum, the direct pullback contains an additional radial
coefficient times `u*partial_phi(u)`.  Its integral on every closed sphere
is exactly zero (`u*partial_phi(u)=partial_phi(u^2/2)`).  Removing that
closed-surface divergence before discretization gives the regular,
equivalent global density

    jz_tau = P*partial_phi(u).

At the Cauchy end of the layer (`Omega=ell=a=1`, `Omega'=b=0`) these reduce
pointwise to [`cauchy_slice_charge_density`](@ref) for a massless field.
"""
Base.@propagate_inbounds @inline function hyperboloidal_slice_charge_density(
        U::StateVector,C::HyperboloidalCoefficients,X,normal)
    nx,ny,nz = normal
    dx,dy,dz = U.ψx,U.ψy,U.ψz
    dn = nx*dx+ny*dy+nz*dz
    dpx,dpy,dpz = dx-nx*dn,dy-ny*dn,dz-nz*dn
    dperp2 = dpx^2+dpy^2+dpz^2

    # b/a=1-Omega^2/ell analytically.  The stored ratio is exact at the
    # flat matching side (b=0) and avoids subtracting nearly equal numbers
    # where the infinitely-flat switch first leaves that side.
    height_boost = C.b/C.a
    zcharge = height_boost*C.omega_prime*U.ψ-C.omega*U.Ψ
    wcharge = C.a*(dn+height_boost*U.Ψ)+
              (C.omega*C.omega_prime/C.ell)*U.ψ
    energy = (zcharge^2/C.ell+wcharge^2/C.a+C.ell*dperp2)/2

    dphi = -X[2]*dx+X[1]*dy
    angular_momentum_z = U.Ψ*dphi
    return energy,angular_momentum_z
end

Base.@propagate_inbounds @inline function hyperboloidal_slice_charge_density(
        U::StateVector,C::HyperboloidalCoefficients,X)
    rho = sqrt(X[1]^2+X[2]^2+X[3]^2)
    @assert rho > 0
    normal = (X[1]/rho,X[2]/rho,X[3]/rho)
    return hyperboloidal_slice_charge_density(U,C,X,normal)
end

# A two-component Kahan accumulator matters particularly for Jz, whose
# positive and negative angular sectors can nearly cancel.
Base.@propagate_inbounds @inline function _slice_kahan_add(sum,correction,value)
    adjusted = value-correction
    updated = sum+adjusted
    return updated,(updated-sum)-adjusted
end

Base.@propagate_inbounds @inline function _slice_add_density(
        energy,energy_c,jz,jz_c,weight,density)
    energy,energy_c = _slice_kahan_add(
        energy,energy_c,Float64(weight*density[1]))
    jz,jz_c = _slice_kahan_add(jz,jz_c,Float64(weight*density[2]))
    return energy,energy_c,jz,jz_c
end

# ---------------------------------------------------------------------------
# Tensor-product SBP volume quadrature
# ---------------------------------------------------------------------------

function _cartesian_slice_contribution(op,U,Phi,params;
                                       density::F=cauchy_slice_charge_density) where {F}
    n = params.n
    h = params.h
    l = params.l
    opx = axis_op(op,Val(:x))
    opy = axis_op(op,Val(:y))
    opz = axis_op(op,Val(:z))
    hx,hy,hz = H_table(opx),H_table(opy),H_table(opz)
    bx,by,bz = boundary_width(opx),boundary_width(opy),boundary_width(opz)
    excise = params.excise
    @smart_assert !excise || Phi !== nothing "an excised slice charge requires the host excision level set"

    energy,energy_c,jz,jz_c = 0.0,0.0,0.0,0.0
    for zi in 1:n, yi in 1:n, xi in 1:n
        inds = (xi,yi,zi)
        wx,wy,wz = 0.0,0.0,0.0
        if !excise
            wx = hx[stencil_id(xi,n,bx)]
            wy = hy[stencil_id(yi,n,by)]
            wz = hz[stencil_id(zi,n,bz)]
        else
            phi = Phi[inds...]
            phi <= 0 && continue
            if phi > max_boundary_width(op)+1
                wx = hx[stencil_id(xi,n,bx)]
                wy = hy[stencil_id(yi,n,by)]
                wz = hz[stencil_id(zi,n,bz)]
            else
                int_data = find_boundary(op,Phi,phi,inds,params)
                (alpharx,nrx),(alphary,nry),(alpharz,nrz),
                    (alphalz,nlz),(alphaly,nly),(alphalx,nlx) = int_data
                sx,alphax = stencil_id(xi,nlx,nrx,bx,alphalx,alpharx)
                sy,alphay = stencil_id(yi,nly,nry,by,alphaly,alphary)
                sz,alphaz = stencil_id(zi,nlz,nrz,bz,alphalz,alpharz)
                wx = evalpoly(alphax,Halpha_table(opx)[sx])
                wy = evalpoly(alphay,Halpha_table(opy)[sy])
                wz = evalpoly(alphaz,Halpha_table(opz)[sz])
            end
        end

        x,y,z = coord(inds,h,l)
        d = density(U[inds...],(x,y,z),params.m)
        weight = h^3*wx*wy*wz
        energy,energy_c,jz,jz_c = _slice_add_density(
            energy,energy_c,jz,jz_c,weight,d)
    end
    return SliceChargeContribution(energy,jz)
end

function _shell_slice_contribution(op,O,geometry,params,radial_extent,
                                   angular_extent=params.n;
                                   hyperboloidal::Bool,
                                   pointwise_coefficients::Bool=false,
                                   density::F=cauchy_slice_charge_density) where {F}
    n = angular_extent
    h = params.h
    opr = axis_op(op,Val(:radial))
    opp = axis_op(op,Val(:p))
    opq = axis_op(op,Val(:q))
    hr,hp,hq = H_table(opr),H_table(opp),H_table(opq)
    br,bp,bq = boundary_width(opr),boundary_width(opp),boundary_width(opq)

    energy,energy_c,jz,jz_c = 0.0,0.0,0.0,0.0
    for qi in 1:n, pi in 1:n, ri in 1:radial_extent, block in 1:6
        inds = (block,ri,pi,qi)
        B = geometry.Λ[inds...]
        X = B.x
        d = if hyperboloidal
            C = pointwise_coefficients ? geometry.Hyper[inds...] :
                                         geometry.Hyper[ri]
            normal = if pointwise_coefficients
                geometry.Normal[inds...]
            else
                rho = sqrt(X[1]^2+X[2]^2+X[3]^2)
                (X[1]/rho,X[2]/rho,X[3]/rho)
            end
            hyperboloidal_slice_charge_density(O[inds...],C,X,normal)
        else
            density(O[inds...],X,params.m)
        end
        weight = h^3*hr[stencil_id(ri,radial_extent,br)]*
                 hp[stencil_id(pi,n,bp)]*hq[stencil_id(qi,n,bq)]*
                 geometry.SqrtDetMetric[inds...]
        energy,energy_c,jz,jz_c = _slice_add_density(
            energy,energy_c,jz,jz_c,weight,d)
    end
    return SliceChargeContribution(energy,jz)
end

"""
    extract_slice_charge(wop, inner, shell1, shell1_geometry,
                         excision_level_set, shell2, shell2_geometry,
                         params, spec)

Apply the tensor-product SBP volume norm to all active blocks of one host
state.  Shell volume measures use the precomputed `SqrtDetMetric`.  Both
layer placements are supported:

* aligned: shell 1 is Cauchy and shell 2 is hyperboloidal;
* embedded: shell 1 uses its pointwise hyperboloidal coefficients and shell
  2 is absent.

The legacy finite-radius second Cauchy shell is also included.  When
`params.excise` is true, the Cartesian norm uses the same fractional
embedded-boundary `Halpha` weights as the error norm and omits points inside
the excision surface.

All arrays passed here must be host arrays.  Use
`extract_current_slice_charge` at a solver call site so GPU state is
staged correctly.
"""
function extract_slice_charge(wop::WaveOperator,inner,shell1,shell1_geometry,
                              excision_level_set,shell2,shell2_geometry,
                              params,spec::SliceChargeDiagnosticSpec,
                              shell3=nothing,shell3_geometry=nothing)
    cartesian = _cartesian_slice_contribution(
        wop.inner,inner,excision_level_set,params)
    shell1_charge = _shell_slice_contribution(
        wop.outer,shell1,shell1_geometry,params,params.nr,params.n;
        hyperboloidal=params.embedded_layer,
        pointwise_coefficients=params.embedded_layer)
    shell2_charge = if params.outer_layers
        _shell_slice_contribution(
            wop.outer,shell2,shell2_geometry,params,params.nr2,params.n;
            hyperboloidal=params.hyperboloidal_layer,
            pointwise_coefficients=false)
    else
        SliceChargeContribution(0.0,0.0)
    end
    # Shell 3 is the ONLY caller that needs a non-`params.n` angular extent --
    # it is sized (nr3, na3) by `inner_shell_geometry`, never by the cube.
    shell3_charge = if params.inner_shell && shell3 !== nothing
        _shell_slice_contribution(
            wop.outer,shell3,shell3_geometry,params,params.nr3,params.na3;
            hyperboloidal=false,pointwise_coefficients=false)
    else
        SliceChargeContribution(0.0,0.0)
    end

    scale = spec.normalization
    cartesian = SliceChargeContribution(
        scale*cartesian.energy,scale*cartesian.angular_momentum_z)
    shell1_charge = SliceChargeContribution(
        scale*shell1_charge.energy,scale*shell1_charge.angular_momentum_z)
    shell2_charge = SliceChargeContribution(
        scale*shell2_charge.energy,scale*shell2_charge.angular_momentum_z)
    shell3_charge = SliceChargeContribution(
        scale*shell3_charge.energy,scale*shell3_charge.angular_momentum_z)
    energy = cartesian.energy+shell1_charge.energy+shell2_charge.energy+
             shell3_charge.energy
    jz = cartesian.angular_momentum_z+shell1_charge.angular_momentum_z+
         shell2_charge.angular_momentum_z+shell3_charge.angular_momentum_z
    return SliceChargeSample(
        energy,jz,energy-spec.rotation_rate*jz,
        cartesian,shell1_charge,shell2_charge,shell3_charge)
end

"""
    extract_current_slice_charge(wop, Us, Os, shell1_geometry, Phi, Os2,
                                 shell2_geometry, params, spec,
                                 host_buffers=nothing)

Solver-facing wrapper around [`extract_slice_charge`](@ref).  On CPU,
`host_buffers` is ignored and the active first register is reduced directly.
On GPU it must be the named tuple

    (inner=U_CPU, shell1=O_CPU, phi=Phi_CPU, shell2=O2_CPU,
     shell1_geometry=LambdaGeom_CPU, shell2_geometry=LambdaGeom2_CPU,
     shell3=O3_CPU, shell3_geometry=LambdaGeom3_CPU)

using the staging arrays already allocated by `GPU_allocations`.  Static
geometry is not copied per sample; only active states and, for excision, the
current level set are transferred.
"""
function extract_current_slice_charge(
        wop::WaveOperator,Us,Os,shell1_geometry,Phi,Os2,shell2_geometry,
        params,spec::SliceChargeDiagnosticSpec,host_buffers=nothing,
        Os3=nothing,shell3_geometry=nothing)
    @static if USE_GPU
        @smart_assert host_buffers !== nothing "GPU slice charges require host staging buffers"
        copy!(host_buffers.inner.data,Us[1].data)
        copy!(host_buffers.shell1.data,Os[1].data)
        params.outer_layers && copy!(host_buffers.shell2.data,Os2[1].data)
        params.excise && copy!(host_buffers.phi.data,Phi.data)
        params.inner_shell && Os3 !== nothing &&
            copy!(host_buffers.shell3.data,Os3[1].data)
        return extract_slice_charge(
            wop,host_buffers.inner,host_buffers.shell1,
            host_buffers.shell1_geometry,
            params.excise ? host_buffers.phi : nothing,
            host_buffers.shell2,host_buffers.shell2_geometry,params,spec,
            params.inner_shell ? host_buffers.shell3 : nothing,
            host_buffers.shell3_geometry)
    else
        return extract_slice_charge(
            wop,Us[1],Os[1],shell1_geometry,
            params.excise ? Phi : nothing,Os2[1],shell2_geometry,params,spec,
            params.inner_shell && Os3 !== nothing ? Os3[1] : nothing,
            shell3_geometry)
    end
end

# ---------------------------------------------------------------------------
# Time history and optional HDF5 output
# ---------------------------------------------------------------------------

function record_slice_charge_sample!(history::SliceChargeHistory,time::Real,
                                     sample::SliceChargeSample)
    i = history.count+1
    @smart_assert i <= length(history.times) "too many slice-charge samples"
    history.count = i
    history.times[i] = Float64(time)
    history.energy[i] = sample.energy
    history.angular_momentum_z[i] = sample.angular_momentum_z
    history.helical_charge[i] = sample.helical_charge
    history.cartesian_energy[i] = sample.cartesian.energy
    history.cartesian_angular_momentum_z[i] =
        sample.cartesian.angular_momentum_z
    history.shell1_energy[i] = sample.shell1.energy
    history.shell1_angular_momentum_z[i] = sample.shell1.angular_momentum_z
    history.shell2_energy[i] = sample.shell2.energy
    history.shell2_angular_momentum_z[i] = sample.shell2.angular_momentum_z
    history.shell3_energy[i] = sample.shell3.energy
    history.shell3_angular_momentum_z[i] = sample.shell3.angular_momentum_z
    return i
end

function finalize_slice_charge_history(history::SliceChargeHistory,
                                       spec::SliceChargeDiagnosticSpec)
    n = history.count
    return SliceChargeDiagnostics(
        copy(history.times[1:n]),copy(history.energy[1:n]),
        copy(history.angular_momentum_z[1:n]),
        copy(history.helical_charge[1:n]),
        copy(history.cartesian_energy[1:n]),
        copy(history.cartesian_angular_momentum_z[1:n]),
        copy(history.shell1_energy[1:n]),
        copy(history.shell1_angular_momentum_z[1:n]),
        copy(history.shell2_energy[1:n]),
        copy(history.shell2_angular_momentum_z[1:n]),
        copy(history.shell3_energy[1:n]),
        copy(history.shell3_angular_momentum_z[1:n]),
        spec.rotation_rate,spec.normalization)
end

function create_slice_charge_datasets(file,nsamples::Integer,
                                      spec::SliceChargeDiagnosticSpec)
    group = create_group(file,"slice_charges")
    names = (:times,:energy,:angular_momentum_z,:helical_charge,
             :cartesian_energy,:cartesian_angular_momentum_z,
             :shell1_energy,:shell1_angular_momentum_z,
             :shell2_energy,:shell2_angular_momentum_z,
             :shell3_energy,:shell3_angular_momentum_z)
    datasets = NamedTuple{names}(ntuple(length(names)) do i
        create_dataset(group,String(names[i]),datatype(Float64),
                       dataspace((nsamples,)))
    end)
    samples_written = create_dataset(
        group,"samples_written",datatype(Int64),dataspace((1,)))
    samples_written[1] = Int64(0)
    attrs = HDF5.attributes(group)
    attrs["rotation_rate"] = spec.rotation_rate
    attrs["normalization"] = spec.normalization
    attrs["charge_convention"] = "E, Jz, E-rotation_rate*Jz on tau=constant"
    attrs["field_convention"] = "physical psi=Omega*u in hyperboloidal region"
    return (group=group,datasets=datasets,
            samples_written=samples_written)
end

function write_slice_charge_sample!(output,index::Integer,time::Real,
                                    sample::SliceChargeSample)
    d = output.datasets
    d.times[index] = Float64(time)
    d.energy[index] = sample.energy
    d.angular_momentum_z[index] = sample.angular_momentum_z
    d.helical_charge[index] = sample.helical_charge
    d.cartesian_energy[index] = sample.cartesian.energy
    d.cartesian_angular_momentum_z[index] =
        sample.cartesian.angular_momentum_z
    d.shell1_energy[index] = sample.shell1.energy
    d.shell1_angular_momentum_z[index] = sample.shell1.angular_momentum_z
    d.shell2_energy[index] = sample.shell2.energy
    d.shell2_angular_momentum_z[index] = sample.shell2.angular_momentum_z
    d.shell3_energy[index] = sample.shell3.energy
    d.shell3_angular_momentum_z[index] = sample.shell3.angular_momentum_z
    output.samples_written[1] = Int64(index)
    HDF5.flush(output.group)
    return nothing
end
