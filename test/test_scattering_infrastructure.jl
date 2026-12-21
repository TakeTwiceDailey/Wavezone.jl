# Focused tests for initial-data-only problems and Cartesian source
# models. These deliberately use a compact hyperboloidal run: there is no
# finite-radius boundary data and no analytic solution to fall back on.

struct CompactBumpIC <: Wavezone.AbstractInitialCondition
    radius::Float64
end

function compact_bump_state(ic::CompactBumpIC,xmu)
    _,x,y,z = xmu
    q = 1-(x^2+y^2+z^2)/ic.radius^2
    q <= 0 && return Wavezone.Zero
    psi = q^6
    dpsi = -12q^5/ic.radius^2
    return Wavezone.StateVector(psi,dpsi*x,dpsi*y,dpsi*z,0)
end

Wavezone.seed_fU(ic::CompactBumpIC,xmu) = compact_bump_state(ic,xmu)
Wavezone.hyperboloidal_seed_fU(ic::CompactBumpIC,xmu,coeff) =
    compact_bump_state(ic,xmu)
Wavezone.supports_hyperboloidal_layer(::CompactBumpIC) = true

struct CompactSource <: Wavezone.AbstractWaveModel
    amplitude::Float64
    radius::Float64
end

function Wavezone.cartesian_source(model::CompactSource,U,x,t,params)
    q = 1-(x[1]^2+x[2]^2+x[3]^2)/model.radius^2
    forcing = q > 0 ? model.amplitude*q^6*cos(t) : 0.0
    return Wavezone.StateVector(0,0,0,0,forcing)
end

@testset "scattering infrastructure" begin
    @testset "source hook preserves vacuum and adds the model RHS" begin
        op = Wavezone.Asymmetric(Wavezone.DP21())
        params = Wavezone.Params(n=9,nr=9,l=8.0,Rout=12.0,
                              m=0.3,tmax=0.1,excise=false)
        state = Wavezone.StateVector(0.8,-0.3,0.2,0.4,-0.6)
        stencil = ntuple(_ -> state,Wavezone.stencil_width(op))
        x = Wavezone.ThreeVector(0.1,-0.2,0.3)
        inds = (5,5,5)
        model = CompactSource(0.7,2.0)

        vacuum_rhs = Wavezone.∂tU_fast(
            op,Wavezone.VacuumWave(),Wavezone.LorenzGauge(),stencil,stencil,stencil,state,
            params,x,0.4,inds)
        source_rhs = Wavezone.∂tU_fast(
            op,model,Wavezone.LorenzGauge(),stencil,stencil,stencil,state,
            params,x,0.4,inds)

        expected_vacuum = Wavezone.StateVector(
            -state.Ψ,-Wavezone.DEFAULT_CON_DAMP*state.ψx,
            -Wavezone.DEFAULT_CON_DAMP*state.ψy,-Wavezone.DEFAULT_CON_DAMP*state.ψz,
            params.m^2*state.ψ)
        @test vacuum_rhs ≈ expected_vacuum rtol=2e-14 atol=2e-14
        @test source_rhs-vacuum_rhs ≈
              Wavezone.cartesian_source(model,state,x,0.4,params) rtol=2e-14 atol=2e-14
    end

    @testset "initial-data-only hyperboloidal solve" begin
        ic = CompactBumpIC(2.0)
        xmu = Wavezone.SVector{4,Float64}(0,0,0,0)
        @test !Wavezone.has_reference_solution(ic)
        @test !applicable(Wavezone.fU,ic,xmu)
        @test !applicable(Wavezone.∂tfU,ic,xmu)

        layer = Wavezone.HyperboloidalLayerSpec(
            onset=9.0,scri=12.0,placement=Wavezone.EmbeddedLayer())
        problem = Wavezone.WaveProblem(
            ic;model=CompactSource(0.2,2.0),l=10.0,tmax=0.02)
        op = Wavezone.Asymmetric(Wavezone.DP52())

        # One algorithm from each low-storage RK family is enough to catch a
        # missed model argument or an accidental exact-solution call.
        runs = ((Wavezone.RK53(),NamedTuple()),
                (Wavezone.RK33(),(compute_error=false,)))
        for (alg,error_options) in runs
            result = Wavezone.solve(
                problem,op,alg;n=17,nr=17,CFL=0.05,layer=layer,
                excise=false,save=false,error_options...)
            @test isnothing(result.final_L2_error)
            @test isnothing(result.final_Linf_error)
            @test result.t_final ≈ problem.tmax rtol=2e-15
        end
    end
end
