# The two 4-potential layer formulations (types.jl, AbstractPotentialLayerForm):
# CovectorPotential() (default) and InertialPotential(). They share every
# flux and SAT and differ only in the layer momentum source and in what the
# stored fields mean, so these checks pin the switch: which system an IC
# selects, that both sources coincide where Ω = 1 (the Cauchy region, where
# the two formulations are the same equations) and differ inside the layer,
# and that every diagnostic or IC paired with the wrong formulation is refused.

using Test, Random
using Wavezone
const WF = Wavezone

_rand4(rng) = WF.FourVector(randn(rng),randn(rng),randn(rng),randn(rng))
_rand_state(rng) = WF.StateVector(_rand4(rng),_rand4(rng),_rand4(rng),_rand4(rng),_rand4(rng))

function _refusal(f)
    try
        f(); ""
    catch err
        sprint(showerror,err)
    end
end

@testset "4-potential layer formulations" begin
    rng = MersenneTwister(7)

    @testset "the IC selects the layer system" begin
        cov = WF.PotentialMagneticDipolePulseIC()
        ine = WF.PotentialMagneticDipolePulseIC(layer=WF.InertialPotential())
        @test WF.potential_layer_form(cov) isa WF.CovectorPotential
        @test WF.layer_system(cov) isa WF.PotentialLayerSystem
        @test WF.layer_system(ine) isa WF.InertialPotentialLayerSystem
        @test WF.layer_system(WF.MagneticPulseIC()) isa WF.PotentialLayerSystem
        @test WF.layer_system(WF.MagneticPulseIC(layer=WF.InertialPotential())) isa WF.InertialPotentialLayerSystem
        # Scalars and FourScalarIC ignore the formulation entirely.
        @test WF.layer_system(WF.OutgoingDipolePulseIC()) isa WF.ScalarLayerSystem
        s = WF.OutgoingDipolePulseIC()
        @test WF.layer_system(WF.FourScalarIC(s,s,s,s)) isa WF.ScalarLayerSystem
        # The gauge travels into the system unchanged.
        @test WF.layer_system(ine).gauge === WF.gauge_source(ine)
    end

    @testset "sources coincide where Ω = 1 and differ in the layer" begin
        pp = WF.Params(n=17,nr=17,nr2=17,l=100.0,Rout=120.0,Rout2=120.0,Rlayer=90.0,
                       Rscri=120.0,CFL=0.05,tmax=0.2,outer_layers=false,
                       hyperboloidal_layer=true,embedded_layer=true,excise=false)
        for gauge in (WF.LorenzGauge(),WF.DampedGauge(WF.LorenzGauge(),0.8))
            cov = WF.PotentialLayerSystem(gauge)
            ine = WF.InertialPotentialLayerSystem(gauge)
            for _ in 1:20
                U = _rand_state(rng)
                v = randn(rng,3); n = Tuple(v/sqrt(sum(abs2,v)))
                # Cauchy region: identical equations, damping included.
                ρ = 40.0 + 45.0*rand(rng)
                C = WF.hyperboloidal_coefficients(pp,ρ)
                @test C.omega == 1
                Sc = WF.layer_momentum_source(cov,U,C,n,ρ,pp,0.0)
                Si = WF.layer_momentum_source(ine,U,C,n,ρ,pp,0.0)
                @test maximum(abs,Sc-Si) <= 1e-13*(1+maximum(abs,Sc))
                # Inside the layer the formulations are different equations;
                # a switch that did nothing would fail here.
                ρl = 95.0 + 20.0*rand(rng)
                Cl = WF.hyperboloidal_coefficients(pp,ρl)
                @test Cl.omega < 1
                d = maximum(abs,WF.layer_momentum_source(cov,U,Cl,n,ρl,pp,0.0) -
                                WF.layer_momentum_source(ine,U,Cl,n,ρl,pp,0.0))
                @test d > 1e-3
            end
        end
    end

    @testset "magnetic dipole data serve both formulations" begin
        # The data are shared because A_τ = 0 and n·A = 0 throughout the
        # layer (see the IC docstring); check that premise, with a control.
        ic = WF.PotentialMagneticDipolePulseIC(Amp=1.0e4,r0=100.0,width=70.0,shape=4.0,
                                               direction=(1.0,-2.0,0.5))
        pp = WF.Params(n=17,nr=17,nr2=17,l=100.0,Rout=120.0,Rout2=120.0,Rlayer=90.0,
                       Rscri=120.0,CFL=0.05,tmax=0.2,outer_layers=false,
                       hyperboloidal_layer=true,embedded_layer=true,excise=false)
        worst_t = 0.0; worst_r = 0.0; scale = 0.0
        for _ in 1:200
            v = randn(rng,3); n = v/sqrt(sum(abs2,v))
            ρ = 90.0 + 30.0*rand(rng)
            X = ρ*n
            U = WF.hyperboloidal_fU(ic,WF.SVector{4,Float64}(1.5,X...),
                                    WF.hyperboloidal_coefficients(pp,ρ))
            A = U.ψ
            worst_t = max(worst_t,abs(A[1]))
            worst_r = max(worst_r,abs(n[1]*A[2]+n[2]*A[3]+n[3]*A[4]))
            scale = max(scale,maximum(abs,A))
        end
        @test scale > 1e-3                     # the pulse is in the layer
        @test worst_t == 0
        @test worst_r <= 1e-12*scale
        # Control: the electric dipole's spatial potential is NOT tangential.
        e = WF.PotentialDipolePulseIC(layer=WF.InertialPotential(),Amp=1.0e4,r0=100.0,width=70.0,
                                      shape=4.0,direction=(1.0,-2.0,0.5))
        n = (0.6,0.0,0.8); ρ = 105.0
        Ue = WF.hyperboloidal_fU(e,WF.SVector{4,Float64}(1.5,(ρ.*n)...),
                                 WF.hyperboloidal_coefficients(pp,ρ))
        @test abs(n[1]*Ue.ψ[2]+n[2]*Ue.ψ[3]+n[3]*Ue.ψ[4]) > 1e-3*maximum(abs,Ue.ψ)
    end

    layer = WF.HyperboloidalLayerSpec(onset=90.0,scri=120.0,placement=WF.EmbeddedLayer())
    run(ic; kw...) = WF.solve(WF.WaveProblem(ic;l=100.0,tmax=0.2),WF.Asymmetric(WF.DP52()),
                              WF.RK53();n=17,nr=17,CFL=0.05,layer=layer,excise=false,
                              save=false,kw...)

    @testset "both formulations evolve the magnetic dipole" begin
        mk(form) = WF.PotentialMagneticDipolePulseIC(r0=100.0,width=70.0,shape=4.0,
                                                     direction=(1.0,-2.0,0.5),layer=form)
        rc = run(mk(WF.CovectorPotential()))
        ri = run(mk(WF.InertialPotential()))
        println("magnetic dipole, n=17 embedded: covector L2=",rc.final_L2_error,
                " inertial L2=",ri.final_L2_error)
        for r in (rc,ri)
            @test isfinite(r.final_L2_error) && 0 < r.final_L2_error < 1e-2
        end
        # Different equations in the layer, so not the same numbers.
        @test rc.final_L2_error != ri.final_L2_error
    end

    @testset "pairings that do not exist are refused" begin
        # The electric dipole has layer data only for InertialPotential().
        msg = _refusal(() -> run(WF.PotentialDipolePulseIC(r0=105.0,width=35.0,shape=4.0)))
        @test occursin("no regular hyperboloidal initial-data implementation",msg)
        @test occursin("CovectorPotential",msg)
        ine = WF.MagneticPulseIC(σ=12.0,layer=WF.InertialPotential())
        cov = WF.MagneticPulseIC(σ=12.0)
        msg = _refusal(() -> run(ine; maxwell_diagnostics=WF.MaxwellDiagnosticSpec(every=1)))
        @test occursin("reconstructs F from compact covector components",msg)
        msg = _refusal(() -> run(cov; maxwell_scri_diagnostics=WF.MaxwellScriDiagnosticSpec(every=1)))
        @test occursin("news of rescaled inertial components",msg)
        msg = _refusal(() -> run(cov; layer_energy_diagnostics=WF.LayerEnergyDiagnosticSpec(every=1)))
        @test occursin("four conformally coupled scalars",msg)
        # Controls: the matching pairings run.
        @test run(ine; maxwell_scri_diagnostics=WF.MaxwellScriDiagnosticSpec(every=1),
                  layer_energy_diagnostics=WF.LayerEnergyDiagnosticSpec(every=1)).maxwell_scri !== nothing
        @test run(cov; maxwell_diagnostics=WF.MaxwellDiagnosticSpec(every=1)).maxwell !== nothing
    end
end
