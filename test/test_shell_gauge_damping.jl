using Test
using Wavezone

# Gauge-constraint damping γ0 n_ν C in the MOVING body shells (`∂tO_shift`).
# The shells co-move in their coordinates but keep inertial-basis components on
# slices t' = t, so n_ν = (-1,0,0,0) and C is the flat expression of the
# evolved state: the term must be exactly the cube's -γ0 C in the Ψ_t slot.
const WG = Wavezone

@testset "moving-shell gauge damping" begin
    @testset "∂tO_shift adds exactly -γ0 C to Ψ_t" begin
        n = 13
        params = WG.Params(n=n,nr=n,l=100.0,Rout=150.0,CFL=0.3,tmax=1.0,excise=false)
        op = WG.Asymmetric(WG.DP52())
        Us,Os,geom = WG.CPU_allocations(WG.RK53(),params; S=WG.PotentialState)
        O = Os[1]; Ws = similar(O)
        ic = WG.GaugeConstraintModeIC()                      # C ≠ 0 on purpose
        v = WG.SVector(0.3,-0.2,0.1)                         # the shell's velocity
        for inds in Iterators.product(1:6,1:n,1:n,1:n)
            x,y,z = WG.cube_to_sphere_face_point(params,inds)
            xμ = WG.SVector{4,Float64}(0.0,x,y,z)
            point = WG.outer_Jacobian(params,xμ,inds)
            geom.Λ[inds...] = point
            geom.Λi[inds...],geom.SqrtDetMetric[inds...] = WG.outer_geometry(point)
            O[inds...] = WG.fU(ic,xμ)
        end
        for i in eachindex(O); Ws[i] = WG.shell_shift_state(O[i],v); end
        rhs(gauge,inds) = WG.∂tO_shift(op,gauge,geom.Λ,
            WG.slice_outer_array(op,Ws,Ws[inds...],params,n,n,inds)...,
            WG.slice_outer_array(op,O,O[inds...],params,n,n,inds)...,
            O[inds...],Ws[inds...],geom.Λi,geom.Λi[inds...],geom.SqrtDetMetric,
            geom.SqrtDetMetric[inds...],params,n,n,0.0,inds)
        γ0 = 0.7
        damped, plain = WG.DampedGauge(WG.LorenzGauge(); γ0=γ0), WG.LorenzGauge()
        worst_other, worst_slot, maxC = 0.0, 0.0, 0.0
        for inds in Iterators.product(1:6,2:n-1,1:n,1:n)
            d = rhs(damped,inds) - rhs(plain,inds)
            C = WG.gauge_constraint(O[inds...],0.0)
            maxC = max(maxC,abs(C))
            worst_slot = max(worst_slot,abs(d.Ψ[1] + γ0*C))
            worst_other = max(worst_other,maximum(abs.(vcat(collect(d.ψ),collect(d.ψx),collect(d.ψy),
                                                         collect(d.ψz),collect(d.Ψ[2:4])))))
        end
        @test maxC > 1e-3                                      # the data violate C
        @test worst_slot < 1e-12*max(1.0,γ0*maxC)
        @test worst_other == 0
        # CONTROL: undamped minus undamped is zero, so the difference above is the hook
        @test all(iszero, rhs(plain,(1,5,5,5)) - rhs(plain,(1,5,5,5)))
        @test abs(rhs(damped,(1,5,5,5)).Ψ[1] - rhs(plain,(1,5,5,5)).Ψ[1]) > 0
    end

    @testset "solve() with moving overset shells, γ0 = 1" begin
        # Refused before 2026-10-25; damping alone is now allowed with the shells.
        # The shell refines with the cube: the collar is 8.1 cells (radial spacing
        # 0.9h at nr3=10), and na3-1 ∝ 1/h (9 at n=81, 11 at n=101). A fixed na3
        # left the shell's angular error unrefined, which the premise check below
        # then measured instead of the truncation error it is about.
        na3(n) = 1 + round(Int, 8*(n - 1)/80)
        run(γ0,n) = WG.solve(WG.WaveProblem(
                WG.BinaryChargeDipoleIC(q=1.0,μ=2.0,two_spheres=true,shell_interface=true,
                                        shell_interior=true,γ0=γ0);
                l=100.0,tmax=4.0,Rout=150.0),WG.Asymmetric(WG.DP52()),WG.RK53();
            n=n,CFL=0.3,excise=true,outer_layers=false,save=false,inner_shell=true,
            R3_in=4.0,R3_out=4.0+8.1*100/(n-1),nr3=10,na3=na3(n),max_cfl_penalty=99.0,
            shell_glue=:overlap,return_state=true)
        shellC(r) = maximum(abs(WG.gauge_constraint(u,0.0)) for O in (r.state.O3,r.state.O4) for u in O)
        r0, r1 = run(0.0,81), run(1.0,81)
        # The exact solution has C = 0, so damping leaves the error essentially unchanged...
        @test isfinite(r1.cartesian_L2_error) && isfinite(r1.shell3_L2_error)
        @test r1.cartesian_L2_error < 1.1*r0.cartesian_L2_error
        @test r1.shell3_L2_error < 1.1*r0.shell3_L2_error
        # ...and the shells' discrete gauge constraint is no larger with it on.
        @test shellC(r1) <= 1.05*shellC(r0)
        # Premise: undamped, the flat C in the moving shells is truncation error,
        # so it falls with resolution (a wrong basis would leave an O(v a) floor).
        r0f = run(0.0,101)
        println("moving shells, max|C|: n=81 γ0=0 ",shellC(r0),"  γ0=1 ",shellC(r1),"  n=101 γ0=0 ",shellC(r0f))
        @test shellC(r0f) < 0.8*shellC(r0)
    end
end
