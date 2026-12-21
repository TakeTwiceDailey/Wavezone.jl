using Test
using Wavezone

# The 4-potential in the hyperboloidal layer: each Cartesian
# component rescaled like the scalar, A_μ = Ω u_μ, with the gauge damping
# weighted γ0 → γ0 Ω² so that it acts on the regular ĉ = C/Ω.

function _layer_params(n; onset=90.0, scri=120.0)
    Wavezone.Params(n=n,nr=n,nr2=n,l=100.0,Rout=scri,Rout2=scri,
                  Rlayer=onset,Rscri=scri,CFL=0.05,tmax=0.2,
                  outer_layers=false,hyperboloidal_layer=true,embedded_layer=true,
                  excise=false)
end

# Physical event of the layer point (τ, X): r = ρ/Ω, t - r = τ - ρ.
function _physical_event(x_tau,C)
    τ,X,Y,Z = x_tau[1],x_tau[2],x_tau[3],x_tau[4]; ρ = sqrt(X^2+Y^2+Z^2)
    return Wavezone.FourVector(τ+ρ/C.omega-ρ,X/C.omega,Y/C.omega,Z/C.omega)
end

function _exact_embedded(ic,n; S=Wavezone.ScalarState, tau=0.0)
    p = _layer_params(n)
    Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar = Wavezone.CPU_allocations(Wavezone.RK53(),p; S=S)
    for xi in 1:n, yi in 1:n, zi in 1:n
        x,y,z = Wavezone.coord((xi,yi,zi),p.h,p.l)
        Us[1][xi,yi,zi] = Wavezone.fU(ic,Wavezone.SVector{4,Float64}(tau,x,y,z))
    end
    for ri in 1:n, block in 1:6, pi in 1:n, qi in 1:n
        inds = (block,ri,pi,qi)
        x,y,z = Wavezone.cube_to_sphere_face_point(p,inds)
        rho = sqrt(x^2+y^2+z^2)
        C = Wavezone.hyperboloidal_coefficients(p,ri == n ? p.Rscri : rho)
        xmu = Wavezone.SVector{4,Float64}(tau,x,y,z)
        point = Wavezone.outer_Jacobian(p,xmu,inds)
        geom.Λ[inds...] = point
        geom.Λi[inds...],geom.SqrtDetMetric[inds...] = Wavezone.outer_geometry(point)
        geom.Hyper[inds...] = C
        geom.Normal[inds...] = Wavezone.SVector{3,Float64}(x/rho,y/rho,z/rho)
        Os[1][inds...] = Wavezone.hyperboloidal_fU(ic,xmu,C)
    end
    return p,Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar
end

_scale_t(U,c) = Wavezone.StateVector(map(f -> Wavezone.FourVector(c*f[1],f[2],f[3],f[4]),Tuple(U))...)

@testset "4-potential hyperboloidal layer" begin
    W = Wavezone
    p = _layer_params(17)
    ic = W.PotentialDipolePulseIC(layer=W.InertialPotential(),Amp=1.0e4,r0=105.0,width=35.0,direction=(1.0,-2.0,0.5),shape=4.0)
    dirs = ((0.6,-0.48,0.64),(-0.2,0.9,0.3),(0.7,0.1,-0.7))
    nrm(v) = v ./ sqrt(sum(abs2,v))

    @testset "layer data: Cauchy values inside the onset, rescaled outside" begin
        for d in dirs, (τ,ρ) in ((-30.0,60.0),(5.0,88.0))
            X = ρ .* nrm(d); xt = W.FourVector(τ,X...)
            C = W.hyperboloidal_coefficients(p,ρ)
            @test C.omega == 1 && C.a == 1 && C.b == 0
            Ul = W.hyperboloidal_fU(ic,xt,C); Uc = W.fU(ic,xt)
            @test maximum(abs,Uc.Ψ) > 1e-3          # inside the pulse's support
            @test maximum(f -> maximum(abs,Ul[f]-Uc[f]),1:5) < 1e-12*maximum(abs,Uc.Ψ)
        end
        δ = 1e-5
        for d in dirs, (τ,ρ) in ((0.0,100.0),(3.0,112.0),(1.0,119.0))
            n = nrm(d); X = ρ .* n; xt = W.FourVector(τ,X...)
            C = W.hyperboloidal_coefficients(p,ρ)
            @test 0 < C.omega < 1
            Ul = W.hyperboloidal_fU(ic,xt,C)
            u(y) = W.hyperboloidal_fU(ic,y,W.hyperboloidal_coefficients(p,sqrt(y[2]^2+y[3]^2+y[4]^2))).ψ
            # u_μ = A_μ / Ω at the physical event
            A = W.fU(ic,_physical_event(xt,C)).ψ
            @test maximum(abs,Ul.ψ - A/C.omega) < 1e-10*maximum(abs,Ul.ψ)
            # D_i = ∂_X u, and the momentum through ∂_τ u = -a P - b D_n
            e(i) = W.FourVector(ntuple(j -> j == i ? δ : 0.0,4)...)
            fd(i) = (u(xt+e(i)) - u(xt-e(i)))/(2δ)
            scale = maximum(abs,Ul.ψx)+maximum(abs,Ul.ψy)+maximum(abs,Ul.ψz)
            @test maximum(abs,Ul.ψx - fd(2)) < 1e-6*scale
            @test maximum(abs,Ul.ψy - fd(3)) < 1e-6*scale
            @test maximum(abs,Ul.ψz - fd(4)) < 1e-6*scale
            Dn = n[1]*Ul.ψx + n[2]*Ul.ψy + n[3]*Ul.ψz
            @test maximum(abs,fd(1) + C.a*Ul.Ψ + C.b*Dn) < 1e-6*maximum(abs,fd(1))
            # the τ derivative used by the residual test
            Ut = W.∂tau_hyperboloidal_fU(ic,xt,C)
            Ufd = (W.hyperboloidal_fU(ic,xt+e(1),C) - W.hyperboloidal_fU(ic,xt-e(1),C))/(2δ)
            @test maximum(f -> maximum(abs,Ut[f]-Ufd[f]),1:5) < 1e-6*maximum(f -> maximum(abs,Ut[f]),1:5)
        end
        # Regular at scri.
        Cs = W.hyperboloidal_coefficients(p,p.Rscri)
        Us = W.hyperboloidal_fU(ic,W.FourVector(4.0,(p.Rscri .* nrm(dirs[1]))...),Cs)
        @test Cs.omega == 0
        @test all(f -> all(isfinite,Us[f]),1:5)
        @test maximum(abs,Us.ψ) > 0
    end

    @testset "the rescaled gauge constraint ĉ = C/Ω" begin
        for d in dirs, (τ,ρ) in ((-25.0,60.0),(0.0,100.0),(3.0,112.0),(1.0,119.0),(2.0,119.99))
            n = nrm(d); xt = W.FourVector(τ,(ρ .* n)...)
            C = W.hyperboloidal_coefficients(p,ρ)
            Ul = W.hyperboloidal_fU(ic,xt,C)
            # the exact dipole is Lorenz
            @test abs(W.layer_gauge_constraint(Ul,C,n)) < 1e-11*maximum(abs,Ul.Ψ)
            # Scaling A_t by 1.3 breaks Lorenz: C' = -0.3 ∂_t A_t ≠ 0, and the
            # layer expression must equal C'/Ω of the physical field.
            Cphys = W.gauge_constraint(_scale_t(W.fU(ic,_physical_event(xt,C)),1.3),0.0)
            ĉ = W.layer_gauge_constraint(_scale_t(Ul,1.3),C,n)
            @test abs(Cphys) > 1e-6*maximum(abs,Ul.Ψ)*C.omega
            @test ĉ ≈ Cphys/C.omega rtol=1e-8
            # Control: the flat expression applied to layer variables is wrong
            # inside the layer.
            if C.omega < 0.99
                @test abs(W.gauge_constraint(_scale_t(Ul,1.3),0.0) - Cphys/C.omega) > 1e-3*abs(Cphys/C.omega)
            end
        end
    end

    @testset "layer damping term" begin
        n = nrm(dirs[2]); C = W.hyperboloidal_coefficients(p,110.0)
        Ul = _scale_t(W.hyperboloidal_fU(ic,W.FourVector(0.0,(110.0 .* n)...),C),1.3)
        Pt = zero(Ul.Ψ)
        @test W.add_layer_gauge_source(W.LorenzGauge(),Pt,Ul,C,n) == Pt
        g = W.DampedGauge(W.LorenzGauge(),0.7)
        Pd = W.add_layer_gauge_source(g,Pt,Ul,C,n)
        @test Pd[1] ≈ -C.ell*0.7*W.layer_gauge_constraint(Ul,C,n)
        @test iszero(Pd[2]) && iszero(Pd[3]) && iszero(Pd[4])
        @test W.gauge_vanishes_in_layer(g) && W.gauge_vanishes_in_layer(W.LorenzGauge())
        @test !W.gauge_vanishes_in_layer(W.PlaneWaveGauge())
        @test !W.gauge_vanishes_in_layer(W.DampedGauge(W.PlaneWaveGauge(),1.0))
    end

    @testset "semidiscrete RHS through scri" begin
        n = 17; op = W.Asymmetric(W.DP52())
        icsc = ic.dipole
        for γ0 in (0.0, 1.0)
            icp = W.PotentialDipolePulseIC(layer=W.InertialPotential(),Amp=1.0e4,r0=105.0,width=35.0,
                                           direction=(1.0,-2.0,0.5),shape=4.0,γ0=γ0)
            p,Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar = _exact_embedded(icp,n; S=W.PotentialState)
            W.total_rhs_update!(W.WaveOperator(op),icp,Us,Os,geom,Φ,p,0.0,Os2,geom2,Os3,geom3,Ubar)
            Hf = Os[end]
            @test all(U -> all(f -> all(isfinite,f),Tuple(U)),Hf)
            res2 = 0.0; ex2 = 0.0
            for inds in CartesianIndices(Hf)
                X = geom.Λ[inds].x
                exact = W.∂tau_hyperboloidal_fU(icp,W.SVector{4,Float64}(0.0,X.data...),geom.Hyper[inds])
                res2 += sum(f -> sum(abs2,Hf[inds][f]-exact[f]),1:5)
                ex2 += sum(f -> sum(abs2,exact[f]),1:5)
            end
            rel = sqrt(res2/ex2)
            println("4-potential layer, γ0=$γ0: n=17 exact-state relative RMS residual ",rel)
            @test rel < 0.75
            if iszero(γ0)
                # Undamped, the A_t component IS the scalar dipole: its rate
                # must equal the scalar layer's, point for point.
                ps,Uss,Oss,gs,Φs,Os2s,g2s,Os3s,g3s,Ubs = _exact_embedded(icsc,n)
                W.total_rhs_update!(W.WaveOperator(op),icsc,Uss,Oss,gs,Φs,ps,0.0,Os2s,g2s,Os3s,g3s,Ubs)
                d = maximum(inds -> maximum(f -> abs(Hf[inds][f][1]-Oss[end][inds][f]),1:5),CartesianIndices(Hf))
                sc = maximum(inds -> maximum(f -> abs(Oss[end][inds][f]),1:5),CartesianIndices(Hf))
                @test d < 1e-12*sc
            end
        end
    end

    @testset "damping reaches the layer kernel" begin
        # On gauge-violating data (A_t scaled by 1.3) the damped and undamped
        # rates differ by exactly -𝓛 γ0 ĉ in the P_t slot of shell 1, including
        # its Cauchy part, where it is the flat -γ0 C, and nowhere else.
        n = 17; op = W.Asymmetric(W.DP52()); γ0 = 0.8
        rates = map((0.0,γ0)) do g
            icg = W.PotentialDipolePulseIC(layer=W.InertialPotential(),Amp=1.0e4,r0=105.0,width=35.0,
                                           direction=(1.0,-2.0,0.5),shape=4.0,γ0=g)
            p,Us,Os,geom,Φ,Os2,geom2,Os3,geom3,Ubar = _exact_embedded(icg,n; S=W.PotentialState)
            for i in eachindex(Os[1]); Os[1][i] = _scale_t(Os[1][i],1.3); end
            for i in eachindex(Us[1]); Us[1][i] = _scale_t(Us[1][i],1.3); end
            W.total_rhs_update!(W.WaveOperator(op),icg,Us,Os,geom,Φ,p,0.0,Os2,geom2,Os3,geom3,Ubar)
            (copy(Os[end]),copy(Os[1]),geom)
        end
        (H0,O,geom),(H1,_,_) = rates
        worst = 0.0; worst_other = 0.0; scale = 0.0; inner_used = false
        for inds in CartesianIndices(H0)
            C = geom.Hyper[inds]; N = geom.Normal[inds]
            expected = -C.ell*γ0*W.layer_gauge_constraint(O[inds],C,N)
            d = H1[inds]-H0[inds]
            worst = max(worst,abs(d.Ψ[1]-expected))
            worst_other = max(worst_other,maximum(f -> maximum(abs,d[f]),1:4),maximum(abs,d.Ψ[2:4]))
            scale = max(scale,abs(expected))
            C.omega == 1 && abs(expected) > 0 && (inner_used = true)
        end
        @test scale > 0 && inner_used
        @test worst < 1e-12*scale
        @test worst_other < 1e-12*scale
    end

    @testset "scri electromagnetic fluxes from exact layer data" begin
        # On scri the Hertz dipole radiates P = (8π/3) f''(τ-S)^2, the far
        # limit of dipole_flux (Larmor for p = 4π p̂ f).
        for (n,τ) in ((17,-9.0),(33,-9.0),(33,6.0))
            p,Us,Os,geom = _exact_embedded(ic,n; S=W.PotentialState, tau=τ)
            q = W.build_scri_quadrature(geom.Λ,n,p,W.Asymmetric(W.DP52()),0)
            E,η,g = W.maxwell_scri_fluxes(q,Os[1],n)
            f2 = W.pulse_profile_derivatives(ic.dipole,τ-p.Rscri)[3]
            exact = 8π/3*f2^2
            println("scri flux n=$n τ=$τ: EM ",E," exact ",exact," rel ",abs(E-exact)/exact,
                    "  η-weighted rel ",abs(η-E)/E,"  gauge ",g/E)
            @test exact > 0
            @test abs(E-exact) < 2e-2*exact
            @test abs(η-E) < 1e-10*E          # Lorenz: η-sum = EM flux pointwise
            @test g < 1e-20*E
            # Control: a non-Lorenz field (A_t × 1.3) separates them.
            Ob = similar(Os[1]); for i in eachindex(Ob); Ob[i] = _scale_t(Os[1][i],1.3); end
            Eb,ηb,gb = W.maxwell_scri_fluxes(q,Ob,n)
            @test Eb ≈ E rtol=1e-12             # A_t does not radiate
            @test abs(ηb-Eb) > 1e-2*E
            @test gb > 1e-3*E
        end
    end

    @testset "short production solve in the embedded layer" begin
        layer = W.HyperboloidalLayerSpec(onset=90.0,scri=120.0,placement=W.EmbeddedLayer())
        r = W.solve(W.WaveProblem(ic;l=100.0,tmax=0.2),W.Asymmetric(W.DP52()),W.RK53();
                    n=17,nr=17,CFL=0.05,layer=layer,excise=false,save=false)
        println("4-potential embedded-layer smoke: L2=",r.final_L2_error," Linf=",r.final_Linf_error)
        @test isfinite(r.final_L2_error) && r.final_L2_error > 0
        @test r.final_L2_error < 1e-2
        # A gauge source that does not vanish in the layer is refused, for
        # that reason (the IC itself supports the layer).
        bad = W.PotentialDipolePulseIC(ic.dipole,ic.outer_bc,W.DampedGauge(W.PlaneWaveGauge(),1.0),W.InertialPotential())
        msg = try
            W.solve(W.WaveProblem(bad;l=100.0,tmax=0.2),W.Asymmetric(W.DP52()),W.RK53();
                    n=17,nr=17,CFL=0.05,layer=layer,excise=false,save=false); ""
        catch err
            sprint(showerror,err)
        end
        @test occursin("vanishes in the hyperboloidal layer",msg)
    end

    @testset "the layer potential has the sign the energy needs" begin
        # c_Ω ≤ 0 makes -½c_Ω u² ≥ 0, so the conserved energy is a seminorm.
        # Not a theorem of the construction: measured for the exponential
        # switch over this grid (max exactly 0, at the onset and at scri).
        for R in (40.0,90.0,300.0), D in (5.0,30.0,120.0,500.0)
            pp = W.Params(n=17,nr=17,nr2=17,l=40.0,Rout=R+D,Rout2=R+D,Rlayer=R,Rscri=R+D,
                          CFL=0.05,tmax=0.2,outer_layers=false,hyperboloidal_layer=true,
                          embedded_layer=true,excise=false)
            cs = [W.hyperboloidal_coefficients(pp,ρ).source for ρ in range(R,R+D,length=2001)]
            @test maximum(cs) <= 0
            @test minimum(cs) < 0
        end
    end

    @testset "layer energy budget" begin
        layer = W.HyperboloidalLayerSpec(onset=90.0,scri=120.0,placement=W.EmbeddedLayer())
        run(n) = W.solve(W.WaveProblem(ic;l=100.0,tmax=6.0),W.Asymmetric(W.DP52()),W.RK53();
                         n=n,nr=n,CFL=0.3,layer=layer,excise=false,save=false,
                         layer_energy_diagnostics=W.LayerEnergyDiagnosticSpec(every=1)).layer_energy
        E17,E25 = run(17),run(25)
        for E in (E17,E25)
            @test minimum(E.scri_power) > 0                 # outflow at every sample
            @test E.radiated_energy[end] > 1e-2*E.energy[1] # the pulse is crossing scri
            @test E.defect[1] == 0
        end
        # Measured: max|defect| 2.4e-3 (n=17), 4.3e-4 (n=25); the defect is
        # discretization error (SATs, damping, dissipation, time), so it falls.
        @test maximum(abs,E17.defect) < 5e-3
        @test maximum(abs,E25.defect) < 1e-3
        @test maximum(abs,E25.defect) < 0.3*maximum(abs,E17.defect)
        @test maximum(E25.derivative_constraint_l2) < maximum(E17.derivative_constraint_l2)
        @test all(isfinite,E25.gauge_constraint_scri)
    end

    @testset "gauge pulse through the layer: damping and the seed" begin
        layer = W.HyperboloidalLayerSpec(onset=90.0,scri=120.0,placement=W.EmbeddedLayer())
        run(γ0) = W.solve(W.WaveProblem(W.MagneticPulseIC(σ=12.0,violation=0.5,γ0=γ0,layer=W.InertialPotential());
                                        l=100.0,tmax=80.0),
                          W.Asymmetric(W.DP52()),W.RK53();
                          n=17,nr=17,CFL=0.3,layer=layer,excise=false,save=false,
                          layer_energy_diagnostics=W.LayerEnergyDiagnosticSpec(every=5)).layer_energy
        U,D = run(0.0),run(1.0)
        i = findfirst(>=(60.0),U.times)
        # Measured at t=60: undamped ĉ 5.0e-3 in shell 1 and 8.9e-3 on scri (a
        # gauge pulse leaving); damped 2.2e-6 and 3.1e-8.
        @test U.gauge_constraint_l2[i] > 1e-3
        @test D.gauge_constraint_l2[i] < 1e-2*U.gauge_constraint_l2[i]
        @test maximum(D.gauge_constraint_scri) < 1e-3*maximum(U.gauge_constraint_scri)
        # The damping removes the violation's energy in the interior, so the
        # budget attributes it to the damping term (defect ≈ -1), not to scri.
        @test D.radiated_energy[end] < 1e-2*U.radiated_energy[end]
        @test D.defect[end] < -0.9
        @test all(isfinite,U.norm) && all(isfinite,D.norm)
        # Control: a pulse that is not negligible beyond the onset cannot be
        # seeded as zero there, and is refused.
        msg = try
            W.solve(W.WaveProblem(W.MagneticPulseIC(σ=40.0);l=100.0,tmax=1.0),
                    W.Asymmetric(W.DP52()),W.RK53();n=17,nr=17,CFL=0.3,layer=layer,
                    excise=false,save=false); ""
        catch err
            sprint(showerror,err)
        end
        @test occursin("not negligible",msg)
    end
end
