# Electromagnetic diagnostics for the 4-potential state.
#
# Everything here is built from the field strength F_{μν} = ∂_μA_ν - ∂_νA_μ
# of the evolved state, so it is gauge invariant and needs no E/B sign
# convention: the energy and the Poynting flux come from the stress tensor
# T_{μν} = F_{μα}F_ν^α - ¼ g_{μν} F², and the charge from E_i = F_{iν}n^ν.
# The one gauge-dependent quantity, the gauge constraint, is reported
# separately.
#
# Volume integrals use the slice-charge SBP rule (src/diagnostics/
# slice_charges.jl) -- excision weights, shell metric and all -- and surface
# integrals the scri cubed-sphere rule (SBP angular weights times the
# oriented area element X_p × X_q), so the two are consistent with every other
# budget in the package.

"""
    faraday(U::PotentialState) -> F

`F[α,μ] = ∂_α A_μ - ∂_μ A_α`, index order `(t,x,y,z)`, both indices down.
"""
@inline function faraday(U::PotentialState)
    D = potential_gradient(U)
    return FourTensor((α,μ) -> D[α,μ] - D[μ,α])
end

"""
    em_mixed_stress(F, inverse_metric) -> T

Conformal electromagnetic stress tensor `T^μ_ν`, in Heaviside--Lorentz
units. The metric is the spacetime metric in the same coordinates as `F`.
This algebraic reconstruction remains regular for finite constraint errors.
"""
@inline function em_mixed_stress(F,inverse_metric)
    Fleft = @einsum FourTensor inverse_metric[μ,α]*F[α,ν]
    Fup = @einsum FourTensor Fleft[μ,α]*inverse_metric[α,ν]
    F2 = @einsum F[μ,ν]*Fup[μ,ν]
    return FourTensor((μ,ν) -> sum(Fup[μ,α]*F[ν,α] for α in 1:4) -
                      (μ == ν ? F2/4 : zero(F2)))
end

"""
    hyperboloidal_slice_charge_density(U::PotentialState, C, X, normal)

Physical Killing energy and z-angular momentum per compact Euclidean volume.
Conformal invariance gives `energy = -ell*T^τ_τ` and
`Jz = ell*T^τ_i*phi^i`, with `phi=(-Y,X,0)`. No scalar-field rescaling is
applied to the potential. The equivalent Eulerian-field expression below
avoids assembling a four-dimensional stress tensor at every volume point.
"""
Base.@propagate_inbounds @inline function hyperboloidal_slice_charge_density(
        U::PotentialState,C::HyperboloidalCoefficients,X,normal)
    f = potential_layer_fields(U,C,normal)
    A = 2C.ell-C.omega^2
    sqrtA = sqrt(A)
    bn = sum(normal[i]*f.B[i] for i in 1:3)
    bnorm = sum(f.B[i]^2 for i in 1:3)+(A-1)*bn^2
    edotd = sum(f.E[i]*f.D[i] for i in 1:3)
    # sqrt(gamma)*S_i = [ijk]*D^j*Bdens^k.
    momentum = (f.D[2]*f.Bdens[3]-f.D[3]*f.Bdens[2],
                f.D[3]*f.Bdens[1]-f.D[1]*f.Bdens[3],
                f.D[1]*f.Bdens[2]-f.D[2]*f.Bdens[1])
    energy = C.ell*(edotd/sqrtA+bnorm)/2 +
             C.b*sum(normal[i]*momentum[i] for i in 1:3)
    jz = -X[2]*momentum[1]+X[1]*momentum[2]
    return energy,jz
end

"""Outgoing scri energy flux per compact area: `|F_{τi}^tangent|²`."""
@inline function maxwell_scri_flux_density(U::PotentialState,C::HyperboloidalCoefficients,n)
    F = potential_layer_faraday(U,C,n)
    fn = sum(n[i]*F[1,i+1] for i in 1:3)
    return sum(abs2(F[1,i+1]-n[i]*fn) for i in 1:3)
end

"""
    em_stress(F) -> T

`T_{μν} = F_{μα} F_ν^α - ¼ η_{μν} F_{αβ}F^{αβ}` (Minkowski, `η = diag(-1,1,1,1)`).
`T_tt = (E² + B²)/2`, and `-T_{it}` is the Poynting vector `(E × B)_i`.
"""
@inline function em_stress(F)
    η = FourTensor((α,β) -> α == β ? (α == 1 ? -one(eltype(F)) : one(eltype(F))) : zero(eltype(F)))
    F2 = @einsum F[α,β]*η[α,γ]*η[β,δ]*F[γ,δ]
    return FourTensor((μ,ν) -> sum(F[μ,α]*η[α,α]*F[ν,α] for α in 1:4) - η[μ,ν]*F2/4)
end

"""
    cauchy_slice_charge_density(U::PotentialState, x, mass=0) -> (energy, Jz)

Electromagnetic counterpart of the scalar density, in the same convention:
`energy = T_tt = (E²+B²)/2` and `Jz = -T_{tφ}`, `φ^μ = (0,-y,x,0)` -- the
scalar's `Ψ ∂_φψ` is exactly `-T_{tφ}` of its own stress tensor. With this
method every slice-charge diagnostic works for the 4-potential unchanged.
"""
Base.@propagate_inbounds @inline function cauchy_slice_charge_density(
        U::PotentialState,x,mass::Real=0)
    T = em_stress(faraday(U))
    return T[1,1], -(-x[2]*T[1,2] + x[1]*T[1,3])
end

# ---------------------------------------------------------------------------
# Specification, samples, history
# ---------------------------------------------------------------------------

"""
    MaxwellDiagnosticSpec(; every=1)

Electromagnetic diagnostics sampled every `every` completed steps (and at the
start and end):

- `energy`: physical time-translation charge over every block, by the
  slice-charge SBP rule. It is `∫ (E²+B²)/2` on a Cauchy slice and
  `-∫ ell*T^τ_τ d³X` in the hyperboloidal layer.
- `gauge_constraint_l2`: `(∫ C² sqrt(gamma) d³X)^{1/2}` for the conformal
  Lorenz constraint. The conformal spatial volume reduces to Euclidean
  volume in Cauchy blocks and stays finite at scri.
- `outer_flux`: Killing-energy flux through the last radial surface of the
  outermost shell, positive outward. It is `∮ (E×B)·dS` on a Cauchy boundary
  and `-∮ ell*T^i_τ dΣ_i` in layer coordinates.
  At scri it is the manifestly nonnegative radiation flux `∮|F_τ^tangent|²dS`.
  `radiated_energy` is its trapezoidal time integral.
- `charge[:, ri]`: Gauss's law `∮ D^i dΣ_i` through each shell-1 and,
  when allocated, shell-2 radial surface. `D^i=sqrt(gamma)*E^i` is conformally
  invariant on the same slice. The shared shell seam is listed twice.
  For an uncharged vacuum pulse it vanishes; in the 4-potential formulation
  `∇·E = -∂_t C - γ0 C` (flat blocks; `γ0 = 0` undamped), so a nonzero charge
  measures constraint violation *in the field strength*, which no gauge
  choice hides.

For a source-free, constraint-satisfying Maxwell solution with no inner
boundary flux, `energy + radiated_energy` is conserved. Gauge/reduction
constraint errors, damping, SATs, sources and inner boundaries can contribute
to the numerical balance; this diagnostic is not a discrete conservation
proof. Both aligned and embedded layers are supported. Four-potential state
only; no scalar radiation diagnostic is used.
"""
struct MaxwellDiagnosticSpec
    every::Int
end
function MaxwellDiagnosticSpec(; every::Integer=1)
    @smart_assert every > 0 "the Maxwell diagnostic cadence must be positive"
    return MaxwellDiagnosticSpec(Int(every))
end

struct MaxwellSample
    energy::Float64
    gauge_constraint_l2::Float64
    outer_flux::Float64
    charge::Vector{Float64}
end

"""Time series returned as `WaveResult.maxwell`; see [`MaxwellDiagnosticSpec`](@ref)."""
struct MaxwellDiagnostics
    times::Vector{Float64}
    energy::Vector{Float64}
    gauge_constraint_l2::Vector{Float64}
    outer_flux::Vector{Float64}
    radiated_energy::Vector{Float64}
    charge::Matrix{Float64}            # (sample, shell-1 then shell-2 radial index)
    surface_radius::Vector{Float64}    # mean radius of each radial surface
end

mutable struct MaxwellHistory
    count::Int
    times::Vector{Float64}
    energy::Vector{Float64}
    gauge_constraint_l2::Vector{Float64}
    outer_flux::Vector{Float64}
    charge::Matrix{Float64}
    surface_radius::Vector{Float64}
end

MaxwellHistory(nsamples::Integer,nr::Integer) =
    MaxwellHistory(0,zeros(nsamples),zeros(nsamples),zeros(nsamples),zeros(nsamples),
                   zeros(nsamples,nr),zeros(nr))

function record_maxwell_sample!(h::MaxwellHistory,t::Real,s::MaxwellSample)
    i = h.count+1
    @smart_assert i <= length(h.times) "too many Maxwell samples"
    h.count = i
    h.times[i] = t; h.energy[i] = s.energy
    h.gauge_constraint_l2[i] = s.gauge_constraint_l2
    h.outer_flux[i] = s.outer_flux
    h.charge[i,:] .= s.charge
    return i
end

function finalize_maxwell_history(h::MaxwellHistory)
    k = h.count
    t = h.times[1:k]; f = h.outer_flux[1:k]
    rad = zeros(k)
    for i in 2:k
        rad[i] = rad[i-1] + (t[i]-t[i-1])*(f[i]+f[i-1])/2
    end
    return MaxwellDiagnostics(t,h.energy[1:k],h.gauge_constraint_l2[1:k],f,rad,
                              h.charge[1:k,:],copy(h.surface_radius))
end

# ---------------------------------------------------------------------------
# Surface integrals on outer-shell radial surfaces
# ---------------------------------------------------------------------------

"""
    shell_surface_integrals(op, O, geometry, params, ri;
                            hyperboloidal=false, pointwise_coefficients=false,
                            compute_flux=true)

Energy and electric-charge flux integrals over a radial surface `ri`, with the scri
rule's weights `h² w_p w_q` and the OUTWARD area element `±X_p × X_q` (the
sign taken against the position, so each block's own orientation does not
matter).
With `compute_flux=false`, only charge is evaluated and the returned flux
is zero. The history retains flux only at the outermost surface; skipping
the other stress tensors leaves every recorded quantity unchanged.
"""
function shell_surface_integrals(op,O,geometry,params,ri::Integer;
                                 hyperboloidal::Bool=false,
                                 pointwise_coefficients::Bool=false,
                                 compute_flux::Bool=true)
    n = params.n
    opp = axis_op(op,Val(:p)); opq = axis_op(op,Val(:q))
    hp,hq = H_table(opp),H_table(opq)
    bp,bq = boundary_width(opp),boundary_width(opq)
    h = Float64(params.h)
    flux,flux_c,charge,charge_c = 0.0,0.0,0.0,0.0
    for qi in 1:n, pi in 1:n, block in 1:6
        B = geometry.Λ[block,ri,pi,qi]
        x = B.x; Xp = B.Xp; Xq = B.Xq
        c = (Xp[2]*Xq[3]-Xp[3]*Xq[2], Xp[3]*Xq[1]-Xp[1]*Xq[3], Xp[1]*Xq[2]-Xp[2]*Xq[1])
        orient = sign(c[1]*x[1]+c[2]*x[2]+c[3]*x[3])
        w = h^2*hp[stencil_id(pi,n,bp)]*hq[stencil_id(qi,n,bq)]*orient
        U = O[block,ri,pi,qi]
        dflux,dcharge = if hyperboloidal
            C = pointwise_coefficients ? geometry.Hyper[block,ri,pi,qi] :
                                         geometry.Hyper[ri]
            rho = sqrt(sum(abs2,x))
            normal = (x[1]/rho,x[2]/rho,x[3]/rho)
            fields = potential_layer_fields(U,C,normal)
            # D^i = ell*F^{tau i}; integrates physical charge even at scri.
            q = sum(fields.D[i]*c[i] for i in 1:3)
            f = if !compute_flux
                zero(Data.Number)
            elseif iszero(C.omega)
                # The outermost surface is a sphere even for an embedded
                # onset. Evaluate its radiation limit explicitly.
                maxwell_scri_flux_density(U,C,normal)*sum(normal[i]*c[i] for i in 1:3)
            else
                F = potential_layer_faraday(U,C,normal)
                # Keep this binding distinct from the Cauchy stress below:
                # a multiply assigned captured T would allocate a Core.Box
                # at every surface point.
                T_layer = em_mixed_stress(F,potential_layer_inverse_metric(C,normal))
                -C.ell*sum(T_layer[i+1,1]*c[i] for i in 1:3)
            end
            f,q
        else
            F = faraday(U)
            # Poynting -T_{it}; electric field E_i = F_{it}.
            f_cauchy = if compute_flux
                T = em_stress(F)
                -(T[2,1]*c[1]+T[3,1]*c[2]+T[4,1]*c[3])
            else
                zero(Data.Number)
            end
            f_cauchy,F[2,1]*c[1]+F[3,1]*c[2]+F[4,1]*c[3]
        end
        flux,flux_c = _slice_kahan_add(flux,flux_c,Float64(w*dflux))
        charge,charge_c = _slice_kahan_add(charge,charge_c,Float64(w*dcharge))
    end
    return flux, charge
end

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

# Gauge-constraint density in the slice-charge contract (two values, the
# second unused), so the slice-charge volume rule integrates it as is.
struct _ConstraintDensity{G}
    gauge::G
    t::Float64
end
@inline (d::_ConstraintDensity)(U,x,mass) =
    (abs2(gauge_constraint(U,gauge_value(d.gauge,FourVector(d.t,x[1],x[2],x[3])))), 0.0)

# Both volume quantities in a single shell traversal. Cauchy shells retain
# the existing density and SBP rule; layer shells use their stored conformal
# coefficients and compact Cartesian components.
function _shell_maxwell_integrals(op,O,geometry,params,nr,na,gauge,t;
                                  hyperboloidal::Bool=false,
                                  pointwise_coefficients::Bool=false)
    hr = H_table(axis_op(op,Val(:radial)))
    hp = H_table(axis_op(op,Val(:p)))
    hq = H_table(axis_op(op,Val(:q)))
    br = boundary_width(axis_op(op,Val(:radial)))
    bp = boundary_width(axis_op(op,Val(:p)))
    bq = boundary_width(axis_op(op,Val(:q)))
    energy,energy_c,c2,c2_c = 0.0,0.0,0.0,0.0
    for qi in 1:na, pi in 1:na, ri in 1:nr, block in 1:6
        inds = (block,ri,pi,qi)
        U = O[inds...]
        X = geometry.Λ[inds...].x
        H = gauge_value(gauge,FourVector(t,X[1],X[2],X[3]))
        e,c = if hyperboloidal
            C = pointwise_coefficients ? geometry.Hyper[inds...] : geometry.Hyper[ri]
            rho = sqrt(sum(abs2,X))
            normal = (X[1]/rho,X[2]/rho,X[3]/rho)
            ec,_ = hyperboloidal_slice_charge_density(U,C,X,normal)
            rho_coeff = iszero(C.omega) ? params.Rscri : rho
            residual = potential_layer_constraint(U,C,normal,rho_coeff,params,H)
            ec,sqrt(2C.ell-C.omega^2)*abs2(residual)
        else
            ec,_ = cauchy_slice_charge_density(U,X,params.m)
            ec,abs2(gauge_constraint(U,H))
        end
        weight = params.h^3*hr[stencil_id(ri,nr,br)]*
                 hp[stencil_id(pi,na,bp)]*hq[stencil_id(qi,na,bq)]*
                 geometry.SqrtDetMetric[inds...]
        energy,energy_c = _slice_kahan_add(energy,energy_c,Float64(weight*e))
        c2,c2_c = _slice_kahan_add(c2,c2_c,Float64(weight*c))
    end
    return energy,c2
end

"""
    extract_maxwell(wop, ic, inner, shell1, shell1_geometry, phi, params, t,
                    shell3=nothing, shell3_geometry=nothing,
                    shell2=nothing, shell2_geometry=nothing)

One [`MaxwellDiagnosticSpec`](@ref) sample from host arrays.
"""
function extract_maxwell(wop::WaveOperator,ic,inner,shell1,shell1_geometry,phi,params,t,
                         shell3=nothing,shell3_geometry=nothing,
                         shell2=nothing,shell2_geometry=nothing)
    gauge = gauge_source(ic)
    cd = _ConstraintDensity(gauge,Float64(t))
    energy = _cartesian_slice_contribution(wop.inner,inner,phi,params).energy
    c2 = _cartesian_slice_contribution(wop.inner,inner,phi,params;density=cd).energy
    e1,c1 = _shell_maxwell_integrals(wop.outer,shell1,shell1_geometry,params,
                                    params.nr,params.n,gauge,t;
                                    hyperboloidal=params.embedded_layer,
                                    pointwise_coefficients=params.embedded_layer)
    energy += e1
    c2 += c1
    if params.outer_layers
        @smart_assert shell2 !== nothing && shell2_geometry !== nothing "Maxwell diagnostics require the active outer shell"
        e2,c22 = _shell_maxwell_integrals(wop.outer,shell2,shell2_geometry,params,
                                         params.nr2,params.n,gauge,t;
                                         hyperboloidal=params.hyperboloidal_layer)
        energy += e2
        c2 += c22
    end
    if params.inner_shell && shell3 !== nothing
        e3,c3 = _shell_maxwell_integrals(wop.outer,shell3,shell3_geometry,params,
                                        params.nr3,params.na3,gauge,t)
        energy += e3
        c2 += c3
    end
    cl2 = sqrt(c2)
    charges = zeros(params.nr+(params.outer_layers ? params.nr2 : 0))
    flux = 0.0
    for ri in 1:params.nr
        f, q = shell_surface_integrals(wop.outer,shell1,shell1_geometry,params,ri;
                                       hyperboloidal=params.embedded_layer,
                                       pointwise_coefficients=params.embedded_layer,
                                       compute_flux=!params.outer_layers && ri == params.nr)
        charges[ri] = q
        ri == params.nr && (flux = f)
    end
    if params.outer_layers
        for ri in 1:params.nr2
            f,q = shell_surface_integrals(wop.outer,shell2,shell2_geometry,params,ri;
                                          hyperboloidal=params.hyperboloidal_layer,
                                          compute_flux=ri == params.nr2)
            charges[params.nr+ri] = q
            ri == params.nr2 && (flux = f)
        end
    end
    return MaxwellSample(energy,cl2,flux,charges)
end

"""
Mean compact radius of each extraction surface. Shell 1 is followed by
shell 2 when allocated; their shared seam occurs twice. No infinite physical
radius is substituted for scri.
"""
function maxwell_surface_radii(geometry,params,shell2_geometry=nothing)
    radii(g,nr) = [sum(sqrt(sum(abs2,g.Λ[b,ri,p,q].x))
                      for b in 1:6, p in 1:params.n, q in 1:params.n)/(6params.n^2)
                   for ri in 1:nr]
    r = radii(geometry,params.nr)
    if params.outer_layers
        @smart_assert shell2_geometry !== nothing "Maxwell radii require the outer-shell geometry"
        append!(r,radii(shell2_geometry,params.nr2))
    end
    return r
end

"""
    extract_current_maxwell(wop, ic, Us, Os, shell1_geometry, Phi, params, t,
                            host_buffers=nothing, Os3=nothing, shell3_geometry=nothing,
                            Os2=nothing, shell2_geometry=nothing)

Solver-facing wrapper, staged exactly as [`extract_current_slice_charge`](@ref).
"""
function extract_current_maxwell(wop::WaveOperator,ic,Us,Os,shell1_geometry,Phi,params,t,
                                 host_buffers=nothing,Os3=nothing,shell3_geometry=nothing,
                                 Os2=nothing,shell2_geometry=nothing)
    @static if USE_GPU
        @smart_assert host_buffers !== nothing "GPU Maxwell diagnostics require host staging buffers"
        copy!(host_buffers.inner.data,Us[1].data)
        copy!(host_buffers.shell1.data,Os[1].data)
        params.excise && copy!(host_buffers.phi.data,Phi.data)
        params.inner_shell && Os3 !== nothing && copy!(host_buffers.shell3.data,Os3[1].data)
        params.outer_layers && copy!(host_buffers.shell2.data,Os2[1].data)
        return extract_maxwell(wop,ic,host_buffers.inner,host_buffers.shell1,
                               host_buffers.shell1_geometry,
                               params.excise ? host_buffers.phi : nothing,params,t,
                               params.inner_shell ? host_buffers.shell3 : nothing,
                               host_buffers.shell3_geometry,
                               params.outer_layers ? host_buffers.shell2 : nothing,
                               params.outer_layers ? host_buffers.shell2_geometry : nothing)
    else
        return extract_maxwell(wop,ic,Us[1],Os[1],shell1_geometry,
                               params.excise ? Phi : nothing,params,t,
                               params.inner_shell && Os3 !== nothing ? Os3[1] : nothing,
                               shell3_geometry,
                               params.outer_layers ? Os2[1] : nothing,
                               shell2_geometry)
    end
end
