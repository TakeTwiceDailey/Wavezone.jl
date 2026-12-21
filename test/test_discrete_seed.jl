using Test
using Wavezone

# `discrete_seed` (src/core/discrete_seed.jl): after seeding, the derivative
# constraint the RHS damps must be ZERO at every evolved point, measured with
# the RHS's own stencils, and a 4-potential's gauge constraint must keep its
# pointwise value. Each check has a control showing the pointwise seed fails
# it, so a no-op cannot pass.
const W = Wavezone

# max over evolved cube points of |D_iψ - ψ_i|, the fast/slow split of
# inner_rhs_update!
function cube_constraint(U,Φ,op,params)
    m = 0.0
    bw1 = W.max_boundary_width(op) + 1
    for zi in 1:params.n, yi in 1:params.n, xi in 1:params.n
        inds = (xi,yi,zi)
        φ = Φ === nothing ? Inf : Φ[inds...]
        φ <= 0 && continue
        Uc = U[inds...]
        g = if φ > bw1
            W.Grad(op,W.fψ,W.slice_inner_array(op,U,Uc,params,inds)...,params,inds...)
        else
            d = W.find_boundary(op,Φ,φ,inds,params)
            W.Grad(op,W.fψ,W.slice_inner_array(op,U,Uc,params,d,inds)...,params,d,xi,yi,zi)
        end
        m = max(m,maximum(abs.(collect(Iterators.flatten((g[1]-Uc.ψx,g[2]-Uc.ψy,g[3]-Uc.ψz))))))
    end
    return m
end

# max over shell nodes of |Λi·D_aψ - ψ_i|, as shell_gradient_rate / layer_gradient_rate
function shell_constraint(O,Λi,op,params,nr,na)
    m = 0.0
    for ri in 1:nr, block in 1:6, pi in 1:na, qi in 1:na
        inds = (block,ri,pi,qi)
        Oc = O[inds...]
        D = W.BGrad(op,W.fψ,W.slice_outer_array(op,O,Oc,params,nr,na,inds)...,params,nr,na,inds)
        g = W._seed_cartesian_gradient(W.ThreeTensor(Tuple(Λi[inds...])),D...)
        m = max(m,maximum(abs.(collect(Iterators.flatten((g[1]-Oc.ψx,g[2]-Oc.ψy,g[3]-Oc.ψz))))))
    end
    return m
end

function fill_cube!(U,ic,params)
    for xi in 1:params.n, yi in 1:params.n, zi in 1:params.n
        x,y,z = W.coord((xi,yi,zi),params.h,params.l)
        U[xi,yi,zi] = W.fU(ic,W.SVector{4,Float64}(0.0,x,y,z))
    end
end

function embedded_fixture(ic,n; S=W.ScalarState)
    params = W.Params(n=n,nr=n,nr2=n,l=100.0,Rout=120.0,Rout2=120.0,Rlayer=90.0,Rscri=120.0,
                      CFL=0.05,tmax=0.2,outer_layers=false,hyperboloidal_layer=true,
                      embedded_layer=true,excise=false)
    Us,Os,geom = W.CPU_allocations(W.RK53(),params; S=S)
    fill_cube!(Us[1],ic,params)
    for ri in 1:n, block in 1:6, pi in 1:n, qi in 1:n
        inds = (block,ri,pi,qi)
        x,y,z = W.cube_to_sphere_face_point(params,inds)
        rho = sqrt(x^2+y^2+z^2)
        C = W.hyperboloidal_coefficients(params,ri == n ? params.Rscri : rho)
        xmu = W.SVector{4,Float64}(0.0,x,y,z)
        point = W.outer_Jacobian(params,xmu,inds)
        geom.Λ[inds...] = point
        geom.Λi[inds...],geom.SqrtDetMetric[inds...] = W.outer_geometry(point)
        geom.Hyper[inds...] = C
        geom.Normal[inds...] = W.SVector{3,Float64}(x/rho,y/rho,z/rho)
        Os[1][inds...] = W.hyperboloidal_fU(ic,xmu,C)
    end
    return params,Us,Os,geom
end

@testset "discrete seed" begin
    op = W.Asymmetric(W.DP52())

    @testset "scalar: cube and embedded layer constraint zero" begin
        ic = W.OutgoingDipolePulseIC(Amp=1.0e4,r0=105.0,width=35.0,direction=(1,2,3))
        params,Us,Os,geom = embedded_fixture(ic,17)
        U,O = Us[1],Os[1]
        before_c, before_s = cube_constraint(U,nothing,op,params), shell_constraint(O,geom.Λi,op,params,17,17)
        ψ0 = [O[i].ψ for i in eachindex(O)]; P0 = [O[i].Ψ for i in eachindex(O)]
        W.discrete_seed_cube!(U,nothing,op,params,Val(:none),W.LorenzGauge(),0.0)
        W.discrete_seed_layer!(O,geom.Λi,inds->geom.Hyper[inds...],inds->geom.Normal[inds...],
                               op,params,17,17,Val(:none))
        @test before_c > 1e-6 && before_s > 1e-6          # control: the pointwise seed violates both
        @test cube_constraint(U,nothing,op,params) < 1e-13*max(1.0,before_c/1e-6)
        @test shell_constraint(O,geom.Λi,op,params,17,17) < 1e-12
        @test all(O[i].ψ == ψ0[i] && O[i].Ψ == P0[i] for i in eachindex(O))   # u and P untouched
    end

    @testset "scalar: cut cells use the embedded closures, excised points untouched" begin
        params = W.Params(n=33,nr=33,l=100.0,CFL=0.3,tmax=1.0,excise=true,r_exc=18.0,R_orbit=0.0)
        ic = W.PlaneWaveIC()
        Us,Os,geom,Φ = W.CPU_allocations(W.RK53(),params)
        for i in CartesianIndices(Φ)
            xs = W.ThreeVector(W.coord(Tuple(i),params.h,params.l))
            g = W.normalized_level_set(ic) ? max(W.level_set_grad_mag(ic,xs,0.0,params),1/8) : 1.0
            Φ[i] = W.φ_of(ic,xs,0.0,params)/(g*params.h)
        end
        U = Us[1]; fill_cube!(U,ic,params)
        nslow = count(φ -> 0 < φ <= W.max_boundary_width(op)+1, Φ)
        @test nslow > 100                                   # the cut band is exercised
        excised = [U[i] for i in CartesianIndices(Φ) if Φ[i] <= 0]
        before = cube_constraint(U,Φ,op,params)
        W.discrete_seed_cube!(U,Φ,op,params,Val(:none),W.LorenzGauge(),0.0)
        @test before > 1e-6
        @test cube_constraint(U,Φ,op,params) < 1e-12
        @test excised == [U[i] for i in CartesianIndices(Φ) if Φ[i] <= 0]
    end

    @testset "4-potential: gauge constraint set to zero, :keep opt-out" begin
        params = W.Params(n=21,nr=21,l=100.0,CFL=0.3,tmax=1.0,excise=false)
        C(U) = [W.gauge_constraint(U[i],0.0) for i in eachindex(U)]
        seeded(ic) = (U = W.CPU_allocations(W.RK53(),params; S=W.PotentialState)[1][1]; fill_cube!(U,ic,params); U)
        pw = W.PotentialPlaneWaveIC(Amp=1.0,kx=3/250,ky=-2/250,kz=1/250,polarization=(0.0,1.0,2.0,1.0))
        mode = W.GaugeConstraintModeIC()
        @test W.seed_gauge_target(pw) == :zero
        @test W.seed_gauge_target(mode) == :keep

        # Exact Lorenz data: gradient swap alone moves C (control); zero target removes it.
        U = seeded(pw); V = copy(U)
        W.discrete_seed_cube!(V,nothing,op,params,Val(:none),W.gauge_source(pw),0.0)
        W.discrete_seed_cube!(U,nothing,op,params,Val(:zero),W.gauge_source(pw),0.0)
        @test cube_constraint(U,nothing,op,params) < 1e-12
        @test maximum(abs.(C(V))) > 1e-8
        @test maximum(abs.(C(U))) < 1e-12
        @test all(U[i].Ψ[2:4] == V[i].Ψ[2:4] for i in eachindex(U))       # only Ψ_t moves

        # Approximate data: Ψ_t perturbed off the Lorenz condition; zero target repairs it.
        U = seeded(pw)
        for i in eachindex(U)
            u = U[i]; U[i] = W.StateVector(u.ψ,u.ψx,u.ψy,u.ψz,u.Ψ + W.FourVector(1e-3*sin(0.1i),0.0,0.0,0.0))
        end
        @test maximum(abs.(C(U))) > 1e-4
        W.discrete_seed_cube!(U,nothing,op,params,Val(:zero),W.gauge_source(pw),0.0)
        @test maximum(abs.(C(U))) < 1e-12

        # The damping test's deliberate violation survives under :keep, and :zero would erase it.
        U = seeded(mode); C0 = C(U); V = copy(U)
        @test maximum(abs.(C0)) > 1e-6
        W.discrete_seed_cube!(U,nothing,op,params,Val(:keep),W.gauge_source(mode),0.0)
        W.discrete_seed_cube!(V,nothing,op,params,Val(:zero),W.gauge_source(mode),0.0)
        @test maximum(abs.(C(U) .- C0)) < 1e-12
        @test maximum(abs.(C(V))) < 1e-12
    end

    @testset "4-potential: InertialPotential layer gauge zeroed (∂ĉ/∂P_t = a)" begin
        ic = W.BinaryChargeDipoleIC(q=1.0,μ=20.0,R=21.0,ω=0.5/21,γ0=0.0)
        params,Us,Os,geom = embedded_fixture(ic,13; S=W.PotentialState)
        O = Os[1]
        c(Os_) = [W.layer_gauge_constraint(Os_[inds...],geom.Hyper[inds...],geom.Normal[inds...])
                  for inds in Iterators.product(1:6,1:13,1:13,1:13)]
        c0 = c(O)
        V = copy(O)
        W.discrete_seed_layer!(V,geom.Λi,inds->geom.Hyper[inds...],inds->geom.Normal[inds...],
                               op,params,13,13,Val(:none))
        W.discrete_seed_layer!(O,geom.Λi,inds->geom.Hyper[inds...],inds->geom.Normal[inds...],
                               op,params,13,13,Val(:zero))
        @test shell_constraint(O,geom.Λi,op,params,13,13) < 1e-12
        @test maximum(abs.(c(V) .- c0)) > 1e-8                       # control: unrepaired moves ĉ
        @test maximum(abs.(c(O))) < 1e-12*max(1.0,maximum(abs.(c0)))
    end
end
