# ---------------------------------------------------------------------------
# Work done by a SHARP absorbing excision surface
# ---------------------------------------------------------------------------
#
# The volume model `Box psi = alpha K psi` transfers energy and angular
# momentum to the field at
#
#     P_E = int alpha Psi (K psi) d3x        P_J = int alpha (K psi) d_phi psi d3x
#
# and the helical combination obeys the exact sign identity
#
#     P_E - Omega P_J = - int alpha (K psi)^2 d3x <= 0.
#
# The sharp absorber replaces the volume coefficient with a boundary condition
# stated in the body's own frame (arXiv:2612.12985 Sec. "Absorbing bodies";
# `AbsorbingExcisionBC`, `RotatingMaxwellBC`): with the worldtube normal r^μ and
# the material velocity xi^μ, every surface point obeys
#
#     r^μ T_μν xi^ν = -(|xi|/2)(1 - kappa^2)(U^+_xi)^2 <= 0          (scalar)
#
# and the electromagnetic counterpart. For the corotating body xi = K is
# Killing, and this is the helical identity P_E - Omega P_J = -D_H <= 0, the
# surface version of the volume model's.
#
# THE POWERS ARE WORLDTUBE FLUXES, N r^μ T_μν xi^ν with xi = d_t, d_phi: the flux
# of the conserved current across the body's worldtube, which is the energy and
# angular momentum the body exchanges with the field, and the quantity the flux
# law above is stated for. A bare spatial flux on the moving surface differs
# from it by the surface sweeping through the field, v_n T_0ν xi^ν, which is
# not small at |v| ~ 0.5. (`s` is the DOMAIN's outward normal, into the body.)
#
# ⚠ TWO FORMS ARE COMPUTED, AND THE DIFFERENCE BETWEEN THEM IS THE POINT.
# The powers use only the numerical solution's own gradient. The dissipation
# D_H substitutes the condition (the right-hand side above). For the corotating
# body P_K + D_H vanishes only insofar as the SAT enforces the condition, so it
# is a direct check of that; `bc_residual` measures the condition itself.
#
# WHY THIS IS A STRUCTURED SUM AND NOT A CUT-CELL INTEGRAL. With the inner
# shell the absorbing surface is shell 3's inner radial boundary `ri = 1` -- a
# coordinate surface of a body-fitted cubed-sphere annulus, not the Cartesian
# cut surface, which carries the INTERFACE condition instead. So the quadrature
# is the same `h^2 H_p H_q |X_p x X_q|` rule `build_scri_quadrature` and
# `mortar_ring_points` already use, whose area error on a sphere is measured at
# ~3e-8. This is why `solve.jl`'s refusal of `interaction_diagnostics` under
# excision ("excision needs cut-cell weights and an inner-boundary flux") does
# not apply here: the absorber moved off the cut surface when the shell arrived.

"""
    AbsorberFluxDiagnosticSpec(; every=1, rotation_rate=0, normalization=1)

Record the energy and angular momentum that pass through absorbing excision surfaces. Pass
it to [`solve`](@ref) as `absorber_flux_diagnostics`; the result is an
[`AbsorberFluxDiagnostics`](@ref).

It needs body-fitted shells, `inner_shell=true`, whose inner boundary absorbs.

- `every`: time steps between samples. The start and the end are always sampled.
- `rotation_rate`: the angular velocity ``\\Omega`` in ``P_E - \\Omega P_J``. It must equal the
  angular velocity of the absorbing boundary condition.
- `normalization`: a factor for all powers and work. Use the same value in every diagnostic
  of an energy budget.
"""
struct AbsorberFluxDiagnosticSpec
    every::Int
    rotation_rate::Float64
    normalization::Float64
end

function AbsorberFluxDiagnosticSpec(; every::Integer=1,
                                      rotation_rate::Real=0.0,
                                      normalization::Real=1.0)
    @smart_assert every > 0 "the absorber-flux cadence must be positive"
    @smart_assert isfinite(rotation_rate) "rotation_rate must be finite"
    @smart_assert isfinite(normalization) && normalization > 0 "normalization must be finite and positive"
    return AbsorberFluxDiagnosticSpec(Int(every),Float64(rotation_rate),
                                      Float64(normalization))
end

"""
    AbsorberFluxSample

One sample of the exchange with absorbing surfaces, with the fields `energy_power`,
`angular_momentum_power`, `helical_dissipation_rate`, `bc_residual`, `surface_area`,
`incident_energy_power` and `incident_angular_momentum_power`. The time series is
[`AbsorberFluxDiagnostics`](@ref).
"""
struct AbsorberFluxSample
    energy_power::Float64
    angular_momentum_power::Float64
    helical_dissipation_rate::Float64
    bc_residual::Float64
    surface_area::Float64
    # Scattered-field formulation: the incident wave's OWN share of the two
    # powers (zero without one). The powers above are those of the total field.
    incident_energy_power::Float64
    incident_angular_momentum_power::Float64
end
AbsorberFluxSample(PE,PJ,DH,res,area) = AbsorberFluxSample(PE,PJ,DH,res,area,0.0,0.0)

"""
    AbsorberFluxDiagnostics

Exchange of energy and angular momentum with absorbing surfaces, from
[`AbsorberFluxDiagnosticSpec`](@ref). Powers are work done on the field, summed over all
bodies, so absorption makes them negative.

Time series, one entry per sample:

- `times`
- `energy_power`, `angular_momentum_power`, `helical_power`: computed from the evolved field.
  The helical combination is ``P_E - \\Omega P_J``.
- `helical_dissipation_rate`: the loss that the boundary condition prescribes, never
  negative. It equals `-helical_power` when the condition holds exactly.
- `bc_residual`: relative size of the error in the boundary condition.
- `energy_work`, `angular_momentum_work`, `helical_work`, `dissipated_helical_energy`: time
  integrals.
- `incident_energy_power`, `incident_angular_momentum_power`, `incident_energy_work`,
  `incident_angular_momentum_work`: the share of the incident wave alone, in the
  scattered-field formulation. Its net work over a complete pulse should vanish.

Constants: `surface_area`, `rotation_rate` and `normalization`.
"""
struct AbsorberFluxDiagnostics
    times::Vector{Float64}
    energy_power::Vector{Float64}
    angular_momentum_power::Vector{Float64}
    helical_power::Vector{Float64}
    helical_dissipation_rate::Vector{Float64}
    energy_work::Vector{Float64}
    angular_momentum_work::Vector{Float64}
    helical_work::Vector{Float64}
    dissipated_helical_energy::Vector{Float64}
    bc_residual::Vector{Float64}
    surface_area::Float64
    rotation_rate::Float64
    normalization::Float64
    # Scattered-field formulation (appended): the incident wave's own powers
    # and their time integrals. The incident is a free field regular inside
    # each body, so its net work over a complete passage vanishes; the
    # measured value checks the surface quadrature (arXiv:2612.12985 Eq. gain-measures).
    incident_energy_power::Vector{Float64}
    incident_angular_momentum_power::Vector{Float64}
    incident_energy_work::Vector{Float64}
    incident_angular_momentum_work::Vector{Float64}
end

mutable struct AbsorberFluxHistory
    times::Vector{Float64}
    energy_power::Vector{Float64}
    angular_momentum_power::Vector{Float64}
    helical_dissipation_rate::Vector{Float64}
    bc_residual::Vector{Float64}
    surface_area::Float64
    count::Int
    incident_energy_power::Vector{Float64}
    incident_angular_momentum_power::Vector{Float64}
end

AbsorberFluxHistory(nsamples::Integer) =
    AbsorberFluxHistory(zeros(Float64,nsamples),zeros(Float64,nsamples),
                        zeros(Float64,nsamples),zeros(Float64,nsamples),
                        zeros(Float64,nsamples),0.0,0,
                        zeros(Float64,nsamples),zeros(Float64,nsamples))

# ---------------------------------------------------------------------------
# The surface rule
# ---------------------------------------------------------------------------

"""
    absorber_ring_quadrature(op_shell, params, Λ3) -> Vector{NamedTuple}

Shell 3's INNER ring (`ri = 1`) with the surface weight
`h^2 H_p H_q |X_p x X_q|` and the DOMAIN-outward unit normal (pointing into
the body, `side = -1`), together with the setup-time position `x0`.

Built once: the shell is rigidly attached to its body, so the weights and the
normal are constants of the motion and only the base point translates. That is
the same fact `mortar_rebuild` uses to reuse its whole B side by identity.
"""
function absorber_ring_quadrature(op_shell, params, Λ3)
    @unpack na3, h = params
    bw = boundary_width(op_shell)
    pts = NamedTuple[]
    for block in 1:6, pii in 1:na3, qii in 1:na3
        Λ  = Λ3[block, 1, pii, qii]
        Xp, Xq = Λ.Xp, Λ.Xq
        cx = Xp[2]*Xq[3] - Xp[3]*Xq[2]
        cy = Xp[3]*Xq[1] - Xp[1]*Xq[3]
        cz = Xp[1]*Xq[2] - Xp[2]*Xq[1]
        J  = sqrt(cx^2 + cy^2 + cz^2)
        w  = h^2 * H_table(op_shell)[stencil_id(pii, na3, bw)] *
                   H_table(op_shell)[stencil_id(qii, na3, bw)] * J
        # side = -1: at ri = 1 the direction out of the DOMAIN is decreasing r.
        cov = interface_boundary_covector(Λ, Val(:radial), -1)
        nrm = sqrt(cov[1]^2 + cov[2]^2 + cov[3]^2)
        push!(pts, (block=block, pii=pii, qii=qii, w=Float64(w),
                    sx=Float64(cov[1]/nrm), sy=Float64(cov[2]/nrm),
                    sz=Float64(cov[3]/nrm),
                    x0=Float64(Λ.x[1]), y0=Float64(Λ.x[2]), z0=Float64(Λ.x[3])))
    end
    return pts
end

"""
    absorber_surface_work(rings, O3s, Z, Ω, t, params, normalization)

Scalar work done ON the field by the absorbing surfaces, through their
WORLDTUBES, as the electromagnetic method below does. With the scalar stress
tensor `T_μν = ∂_μψ ∂_νψ - ½ η_μν ∂^αψ ∂_αψ`, per unit coordinate time and
spatial area `dS`,

    P_ξ = ∮ N r^μ T_μν ξ^ν dS ,   N r^μ = (v_n, s⃗),  v_n = s·v_b ,

`s` out of the domain. This is MINUS the energy that crosses into the body,
i.e. the work done on the field: an absorbing body makes it negative. `energy_power`
is `P_{∂_t}` and `angular_momentum_power` is `-P_{∂_φ}` (about the origin), so
`P_E - Ω_b P_J = P_K`. At rest this is the familiar `∮ ∂_tψ s·∇ψ dS`.

`helical_dissipation_rate` is the condition's own flux law (Eq. Static-Flux,
`ξ_r = 0`) in the body frame `ξ = (1, v_b + Ω ẑ×(x - c))`:

    D = ∮ N (|ξ|/2)(1 - κ²)(U^+_ξ)² dS ≥ 0 ,   κ = (1-Z)/(1+Z).

For the corotating body (`Ω = Ω_b`) `ξ = K` and `P_K + D = 0` on an exact
solution of the condition; for the nonspinning body no such identity holds.
`bc_residual` is the relative size of `U^-_ξ + κU^+_ξ` on the surface.
"""
function absorber_surface_work(rings, O3s, Z::Real, Ω::Real, t::Real, params,
                               normalization::Real; incident::AbstractIncidentWave=NoIncident())
    PE, Pφ, DH, area = 0.0, 0.0, 0.0, 0.0
    PEi, Pφi = 0.0, 0.0
    resid2, scale2 = 0.0, 0.0
    κ = (1 - Float64(Z))/(1 + Float64(Z))
    η = (-1.0,1.0,1.0,1.0)
    for (body,(ring,O3)) in enumerate(zip(rings,O3s))
        # The stored position is the SETUP position; the body has since moved.
        c  = excision_center(Data.Number(t),params,body)
        c0 = excision_center(zero(Data.Number),params,body)
        vb = excision_velocity(Data.Number(t),params,body)
        ox, oy, oz = Float64(c[1]-c0[1]), Float64(c[2]-c0[2]), Float64(c[3]-c0[3])
        for p in ring
            x, y, z = p.x0 + ox, p.y0 + oy, p.z0 + oz
            Ui = _incident_at(incident, O3[p.block, 1, p.pii, p.qii], t, x, y, z)
            U = O3[p.block, 1, p.pii, p.qii] + Ui      # the TOTAL field
            ∂ψ = (-Float64(U.Ψ), Float64(U.ψx), Float64(U.ψy), Float64(U.ψz))   # ∂_μψ
            s = (p.sx, p.sy, p.sz)
            vn = s[1]*vb[1] + s[2]*vb[2] + s[3]*vb[3]
            Pdens(∂f,ξ) = (L = sum(η[α]*∂f[α]^2 for α in 1:4);                  # ∂^αf ∂_αf
                           T(μ,ν) = ∂f[μ]*∂f[ν] - (μ == ν ? 0.5*η[μ]*L : 0.0);
                           sum((vn*T(1,ν) + s[1]*T(2,ν) + s[2]*T(3,ν) + s[3]*T(4,ν))*ξ[ν] for ν in 1:4))
            PE += p.w * Pdens(∂ψ,(1.0,0.0,0.0,0.0))
            Pφ += p.w * Pdens(∂ψ,(0.0,-y,x,0.0))
            if !(incident isa NoIncident)
                ∂i = (-Float64(Ui.Ψ), Float64(Ui.ψx), Float64(Ui.ψy), Float64(Ui.ψz))
                PEi += p.w * Pdens(∂i,(1.0,0.0,0.0,0.0))
                Pφi += p.w * Pdens(∂i,(0.0,-y,x,0.0))
            end
            # The body frame and the condition's flux law there.
            s4   = @Vec [0.0, s[1], s[2], s[3]]
            xrel = @Vec [x - Float64(c[1]), y - Float64(c[2]), z - Float64(c[3])]
            _, _, ℓup, kup, _, _, _ = body_frame_basis(s4, vb, Float64(Ω), xrel)
            D  = @Vec [∂ψ[1], ∂ψ[2], ∂ψ[3], ∂ψ[4]]
            Up = @einsum kup[α]*D[α]
            Um = @einsum ℓup[α]*D[α]
            vrot = (vb[1] - Ω*xrel[2], vb[2] + Ω*xrel[1], vb[3])
            ξmag = sqrt(1 - (vrot[1]^2 + vrot[2]^2 + vrot[3]^2))
            N = sqrt(1 - vn^2)
            DH += p.w * N * (ξmag/2)*(1 - κ^2)*Up^2
            area += p.w
            resid2 += p.w * (Um + κ*Up)^2
            scale2 += p.w * (Um^2 + Up^2)
        end
    end
    sc = Float64(normalization)
    return AbsorberFluxSample(sc*PE, -sc*Pφ, sc*DH,
                              scale2 > 0 ? sqrt(resid2/scale2) : 0.0, area,
                              sc*PEi, -sc*Pφi)
end

# The incident wave's state at a surface point, or zero without one. The
# diagnostics add it to the evolved scattered field to form the total field.
@inline _incident_at(::NoIncident, U, t, x, y, z) = zero(U)
@inline _incident_at(inc::AbstractIncidentWave, U, t, x, y, z) =
    incident_fU(inc, SVector(Data.Number(t), Data.Number(x), Data.Number(y), Data.Number(z)))

function record_absorber_flux_sample!(history::AbsorberFluxHistory,time::Real,
                                      sample::AbsorberFluxSample)
    i = history.count+1
    @smart_assert i <= length(history.times) "too many absorber-flux samples"
    history.count = i
    history.times[i] = Float64(time)
    history.energy_power[i] = sample.energy_power
    history.angular_momentum_power[i] = sample.angular_momentum_power
    history.helical_dissipation_rate[i] = sample.helical_dissipation_rate
    history.bc_residual[i] = sample.bc_residual
    history.surface_area = sample.surface_area
    history.incident_energy_power[i] = sample.incident_energy_power
    history.incident_angular_momentum_power[i] = sample.incident_angular_momentum_power
    return i
end

function finalize_absorber_flux_history(history::AbsorberFluxHistory,
                                        spec::AbsorberFluxDiagnosticSpec)
    k = history.count
    times = history.times[1:k]
    PE = history.energy_power[1:k]
    PJ = history.angular_momentum_power[1:k]
    DH = history.helical_dissipation_rate[1:k]
    PH = PE .- spec.rotation_rate .* PJ
    PEi = history.incident_energy_power[1:k]
    PJi = history.incident_angular_momentum_power[1:k]
    return AbsorberFluxDiagnostics(
        times, PE, PJ, PH, DH,
        _cumulative_interpolatory_integral(times,PE),
        _cumulative_interpolatory_integral(times,PJ),
        _cumulative_interpolatory_integral(times,PH),
        _cumulative_interpolatory_integral(times,DH),
        history.bc_residual[1:k], history.surface_area,
        spec.rotation_rate, spec.normalization,
        PEi, PJi,
        _cumulative_interpolatory_integral(times,PEi),
        _cumulative_interpolatory_integral(times,PJi))
end

# ---------------------------------------------------------------------------
# Dispatch on the inner-shell condition; the electromagnetic surface
# ---------------------------------------------------------------------------

absorber_strength_label(bc::AbsorbingExcisionBC) = @sprintf("Z=%.15g",Float64(bc.Z))
absorber_strength_label(bc::RotatingMaxwellBC) =
    @sprintf("kappa=%.15g, theta=%.15g",Float64(bc.κ),Float64(bc.θ))

absorber_surface_work(rings,O3s,bc::AbsorbingExcisionBC,t::Real,params,normalization::Real) =
    absorber_surface_work(rings,O3s,bc.Z,bc.Ω,t,params,normalization; incident=bc.incident)

"""
    absorber_surface_work(rings, O3s, bc::RotatingMaxwellBC, t, params, normalization)

Electromagnetic work done ON the field by the absorbing surfaces, through their
WORLDTUBES (Heaviside-Lorentz, `T_μν = F_μα F_ν^α - g_μν F²/4`, as the scri and
slice diagnostics use). Per unit coordinate time and spatial area `dS`,

    P_ξ = ∮ N r^μ T_μν ξ^ν dS = ∮ [v_n T_0ν + s^i T_iν] ξ^ν dS,

`r_μ ∝ (-v_n, s⃗)` the worldtube normal (out of the domain), `v_n = s·v_body`,
`N = √(1-v_n²)`. This is MINUS the energy that crosses into the body (work done
on the field, negative for an absorber); the bare
spatial flux `∮ s^i T_iν ξ^ν dS` differs from it by the surface sweeping
through the field, `v_n T_0ν ξ^ν`, which a moving body at |v| ≈ 0.46 does not
make small. The scalar method above uses the same worldtube flux, because
that is what arXiv:2612.12985's flux law is stated for.

- `energy_power` = `P_{∂_t}`; `angular_momentum_power` = `-P_{∂_φ}`, so that
  `P_E - Ω P_J = P_K` with `K = ∂_t + Ω∂_φ`.
- `helical_dissipation_rate` is the BC-substituted form
  `-∮ N (|ξ|/4)(κ²-1)|W⁺|² dS ≥ 0` (the flux law in the body frame `ξ`, `ξ_r = 0`;
  `ξ = K` for the corotating body).
- `bc_residual` = `|P_K + D_H| / D_H`: how well the SAT imposes the condition.
"""
function absorber_surface_work(rings,O3s,bc::RotatingMaxwellBC,t::Real,params,normalization::Real)
    PE, Pφ, DH, area = 0.0, 0.0, 0.0, 0.0
    PEi, Pφi = 0.0, 0.0
    Ω = Float64(bc.Ω); κ = Float64(bc.κ)
    η = (-1.0,1.0,1.0,1.0)
    for (body,(ring,O3)) in enumerate(zip(rings,O3s))
        c  = excision_center(Data.Number(t),params,body)
        c0 = excision_center(zero(Data.Number),params,body)
        vb = excision_velocity(Data.Number(t),params,body)
        ox, oy, oz = Float64(c[1]-c0[1]), Float64(c[2]-c0[2]), Float64(c[3]-c0[3])
        for p in ring
            x, y, z = p.x0 + ox, p.y0 + oy, p.z0 + oz
            Ui = _incident_at(bc.incident, O3[p.block, 1, p.pii, p.qii], t, x, y, z)
            U = O3[p.block, 1, p.pii, p.qii] + Ui           # the TOTAL field
            D = potential_gradient(U)                       # D[β,μ] = ∂_β A_μ
            s = (p.sx, p.sy, p.sz)
            vn = s[1]*vb[1] + s[2]*vb[2] + s[3]*vb[3]
            function Pdens(Dg,ξ)
                F = ntuple(a -> ntuple(b -> Float64(Dg[a,b] - Dg[b,a]), 4), 4)
                F2 = sum(η[a]*η[b]*F[a][b]^2 for a in 1:4, b in 1:4)
                T(μ,ν) = sum(F[μ][α]*η[α]*F[ν][α] for α in 1:4) - (μ == ν ? 0.25*η[μ]*F2 : 0.0)
                return sum((vn*T(1,ν) + s[1]*T(2,ν) + s[2]*T(3,ν) + s[3]*T(4,ν))*ξ[ν] for ν in 1:4)
            end
            PE += p.w * Pdens(D,(1.0,0.0,0.0,0.0))
            Pφ += p.w * Pdens(D,(0.0,-y,x,0.0))
            if !(bc.incident isa NoIncident)
                Di = potential_gradient(Ui)
                PEi += p.w * Pdens(Di,(1.0,0.0,0.0,0.0))
                Pφi += p.w * Pdens(Di,(0.0,-y,x,0.0))
            end
            # The BC-substituted dissipation: (|K|/4)(1-κ²)|W⁺|² on the worldtube.
            N = sqrt(1 - vn^2)
            rup = @Vec [vn/N, s[1]/N, s[2]/N, s[3]/N]
            # The body frame ξ = (1, v_b + Ω ẑ×(x - c)) (Sec. "Absorbing bodies").
            xrel = @Vec [x - Float64(c[1]), y - Float64(c[2]), z - Float64(c[3])]
            vrot = (vb[1] - Ω*xrel[2], vb[2] + Ω*xrel[1], vb[3])
            ξup = @Vec [1.0, vrot[1], vrot[2], vrot[3]]
            _,_,_,kup,σ,_,_ = worldtube_null_basis(rup,ξup)
            Up = @einsum kup[β]*D[β,μ]
            U0 = @einsum σ[α,β]*D[β,μ]
            Y = (@einsum U0[α,ν]*kup[ν]) - (@einsum σ[α,μ]*Up[μ])
            W2 = 2*(-Y[1]^2 + Y[2]^2 + Y[3]^2 + Y[4]^2)
            ξmag = sqrt(1 - (vrot[1]^2 + vrot[2]^2 + vrot[3]^2))
            DH += p.w * N * (ξmag/4)*(1 - κ^2)*W2
            area += p.w
        end
    end
    sc = Float64(normalization)
    PK = PE + Ω*Pφ
    return AbsorberFluxSample(sc*PE, -sc*Pφ, sc*DH, DH > 0 ? abs(PK + DH)/DH : 0.0, area,
                              sc*PEi, -sc*Pφi)
end
