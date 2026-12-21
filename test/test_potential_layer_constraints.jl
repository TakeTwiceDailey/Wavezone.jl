# A private, initial-data-only wrapper. The magnetic reference itself stays
# unchanged, and no analytic error routine is allowed for these perturbed data.
struct _LayerConstraintPulseIC{I<:Wavezone.AbstractInitialCondition} <: Wavezone.AbstractInitialCondition
    base::I
    amplitude::Float64
    radius::Float64
end

Wavezone.state_type(::_LayerConstraintPulseIC) = Wavezone.PotentialState
Wavezone.gauge_source(ic::_LayerConstraintPulseIC) = Wavezone.gauge_source(ic.base)
# The perturbation IS the test: discrete_seed must keep it, not zero it.
Wavezone.seed_gauge_target(::_LayerConstraintPulseIC) = :keep
Wavezone.supports_hyperboloidal_layer(::_LayerConstraintPulseIC) = true

@inline function _add_cartesian_gauge_pulse(ic::_LayerConstraintPulseIC,U,x)
    q = (x[2]^2+x[3]^2+x[4]^2)/ic.radius^2
    q >= 1 && return U
    # C = P_0 in the flat interior. Changing only this momentum keeps the
    # initial derivative-reduction constraints unchanged. The bump and all
    # its derivatives vanish before any Cartesian face or layer point.
    perturbation = ic.amplitude*exp(-q/(1-q))
    z = zero(perturbation)
    return Wavezone.StateVector(U.ψ,U.ψx,U.ψy,U.ψz,
                              U.Ψ+Wavezone.FourVector(perturbation,z,z,z))
end

@inline Wavezone.seed_fU(ic::_LayerConstraintPulseIC,x) =
    _add_cartesian_gauge_pulse(ic,Wavezone.seed_fU(ic.base,x),x)
@inline Wavezone.hyperboloidal_seed_fU(ic::_LayerConstraintPulseIC,x,C) =
    _add_cartesian_gauge_pulse(ic,Wavezone.hyperboloidal_seed_fU(ic.base,x,C),x)

@testset "constraint-perturbed potential layer remains regular" begin
    W = Wavezone
    base = W.PotentialMagneticDipolePulseIC(
        r0=100.0,width=70.0,shape=4.0,direction=(1.0,-2.0,0.5))
    ic = _LayerConstraintPulseIC(base,0.01,35.0)
    @test !W.has_reference_solution(ic)
    @test !W.supports_hyperboloidal_reference(ic)
    @test W.gauge_source(ic).γ0 == W.DEFAULT_GAUGE_DAMPING
    origin = W.FourVector(0.0,0.0,0.0,0.0)
    face = W.FourVector(0.0,50.0,0.0,0.0)
    @test W.gauge_constraint(W.seed_fU(ic,origin),0.0) ≈ ic.amplitude
    @test W.seed_fU(ic,face) == W.seed_fU(base,face)

    layer = W.HyperboloidalLayerSpec(onset=90.0,scri=120.0,placement=W.EmbeddedLayer())
    result = W.solve(W.WaveProblem(ic;l=100.0,tmax=1.5),
                     W.Asymmetric(W.DP52()),W.RK53();
                     layer=layer,n=17,CFL=0.15,save=false,excise=false,
                     compute_error=false,return_state=true,
                     maxwell_diagnostics=W.MaxwellDiagnosticSpec(every=1))
    @test result.t_final ≈ 1.5 atol=1e-13
    @test result.final_L2_error === nothing
    @test result.final_Linf_error === nothing
    M = result.maxwell
    @test length(M.times) >= 3
    @test all(isfinite,M.energy)
    @test all(isfinite,M.gauge_constraint_l2)
    @test all(isfinite,M.charge)
    @test all(isfinite,M.outer_flux)
    @test all(isfinite,M.radiated_energy)
    C0 = M.gauge_constraint_l2[1]
    @test C0 > 0.1
    # These are short-run boundedness checks, not a monotonicity claim for
    # the full-state SBP energy or a proof of stability at scri.
    @test maximum(M.gauge_constraint_l2) < 2C0
    @test M.gauge_constraint_l2[end] < 1.1C0
    @info "potential-layer constraint perturbation" initial=C0 final=M.gauge_constraint_l2[end] ratio=M.gauge_constraint_l2[end]/C0

    # Inspect every evolved slot, including scri, independently of reference
    # error evaluation. Only the active cube and embedded shell are returned.
    for grid in (result.state.U,result.state.O)
        @test all(isfinite,(U[f][nu] for U in grid for f in 1:5 for nu in 1:4))
        @test maximum(abs(U[f][nu]) for U in grid for f in 1:5 for nu in 1:4) < 10*ic.amplitude
    end
end
