using Test
using Random
using Wavezone

# The discrete Killing-energy identity of the flux-form layer system (arXiv:2612.12985,
# Sec. "The layer as a stationary 3+1 background"). With the
# norm W = h^3 H_r H_p H_q sqrt(det) and the energy density
#
#   e = a P^2/2 + b P D_n + (ell |D_perp|^2 + a D_n^2)/2 - source u^2/2,
#
# the bulk RHS without reduction damping satisfies dE/dtau = sum of face terms
# v F_a exactly, for ANY state, because the gradient (D-) and divergence (D+)
# are a dual SBP pair. The angular seam SATs are dissipative, and the scri face
# term is non-positive. Random states, so nothing here relies on the data being
# a solution.

function _random_embedded_layer(n; onset=90.0, scri=120.0, seed=1, smooth_u::Bool=false)
    params = Wavezone.Params(
        n=n,nr=n,nr2=n,l=100.0,Rout=scri,Rout2=scri,
        Rlayer=onset,Rscri=scri,CFL=0.05,tmax=0.2,
        outer_layers=false,hyperboloidal_layer=true,embedded_layer=true,
        excise=false,
    )
    Us,Os,geom,_ = Wavezone.CPU_allocations(Wavezone.RK53(),params)
    rng = MersenneTwister(seed)
    for ri in 1:n, block in 1:6, pi in 1:n, qi in 1:n
        inds = (block,ri,pi,qi)
        x,y,z = Wavezone.cube_to_sphere_face_point(params,inds)
        rho = sqrt(x^2+y^2+z^2)
        rho_coeff = ri == n ? params.Rscri : rho
        point = Wavezone.outer_Jacobian(params,Wavezone.SVector{4,Float64}(0.0,x,y,z),inds)
        geom.Λ[inds...] = point
        geom.Λi[inds...],geom.SqrtDetMetric[inds...] = Wavezone.outer_geometry(point)
        geom.Hyper[inds...] = Wavezone.hyperboloidal_coefficients(params,rho_coeff)
        geom.Normal[inds...] = Wavezone.SVector{3,Float64}(x/rho,y/rho,z/rho)
        r = randn(rng,5)
        # u is the field itself; a seam penalty sees its jump through the
        # reduction-damping shift of the characteristic, so a smooth u isolates
        # the principal penalty.
        smooth_u && (r[1] = sin(0.031x+0.017y-0.023z)+cos(0.011x*y/rho))
        Os[1][inds...] = Wavezone.StateVector(r...)
    end
    return params,Os,geom
end

# Per-point pieces of the energy budget.
_dedP(U,C,N) = -Wavezone.hyperboloidal_v_normal(U,C,N)          # a P + b D_n
_dedD(U,C,N) = Wavezone.hyperboloidal_flux_normal(U,C,N)         # F^i

function _bulk_rate(op,Os,geom,p,inds; kappa_off::Bool)
    H = Os[1]
    Hxyz = H[inds...]; C = geom.Hyper; Cxyz = C[inds...]
    N = geom.Normal; Nxyz = N[inds...]
    Λi = geom.Λi; Λixyz = Λi[inds...]
    S = geom.SqrtDetMetric; Sxyz = S[inds...]
    Hr,Hp,Hq = Wavezone.slice_outer_array(op,H,Hxyz,p,p.nr,p.n,inds)
    kappa_off || return Wavezone.∂tH_pointwise(op,Hr,Hp,Hq,Hxyz,C,Cxyz,N,Nxyz,
                                             Λi,Λixyz,S,Sxyz,p,p.nr,p.n,0.0,inds)
    # The body of ∂tH_pointwise with the reduction damping switched off.
    v = Wavezone.hyperboloidal_v_normal(Hxyz,Cxyz,Nxyz)
    (Dav,divF) = Wavezone.PointwiseHyperboloidalDerivatives(
        op,Hr,Hp,Hq,C,Cxyz,N,Nxyz,Λi,Λixyz,S,Sxyz,p,p.nr,p.n,inds)
    Λc = Wavezone.ThreeTensor(Tuple(Λixyz))
    z = zero(Hxyz.ψ)
    Dt = Wavezone.layer_gradient_rate(Λc,Dav[1],Dav[2],Dav[3],z,z,z,
                                    Hxyz.ψx,Hxyz.ψy,Hxyz.ψz,0.0)
    return Wavezone.StateVector(v,Dt...,-divF-Cxyz.source*Hxyz.ψ)
end

function _energy_rate(U,Ut,C,N; drop_b::Bool=false)
    dP = _dedP(U,C,N); F = _dedD(U,C,N)
    if drop_b                                   # control: the wrong energy
        dP = C.a*U.Ψ
        nx,ny,nz = N
        F = F .- (C.b*U.Ψ) .* (nx,ny,nz)
    end
    return dP*Ut.Ψ + F[1]*Ut.ψx + F[2]*Ut.ψy + F[3]*Ut.ψz - C.source*U.ψ*Ut.ψ
end

_mapped_flux(U,C,N,Λi,J,col) =
    Wavezone.hyperboloidal_mapped_flux_normal(U,C,N,Wavezone._inverse_jacobian_column(Λi,col),J)

@testset "layer discrete energy identity" begin
    n = 17
    op = Wavezone.Asymmetric(Wavezone.DP52())
    p,Os,geom = _random_embedded_layer(n)
    Hw = Wavezone.H_table(op); bw = Wavezone.boundary_width(op)
    w(i) = Hw[Wavezone.stencil_id(i,n,bw)]
    h = p.h
    W(inds) = h^3*w(inds[2])*w(inds[3])*w(inds[4])*geom.SqrtDetMetric[inds...]

    rates = Dict{NTuple{4,Int},Any}()
    dE = 0.0; dE_wrong_energy = 0.0; dE_no_jacobian = 0.0; scale = 0.0
    for inds in Tuple.(CartesianIndices(Os[1]))
        U = Os[1][inds...]; C = geom.Hyper[inds...]; N = geom.Normal[inds...]
        Ut = _bulk_rate(op,Os,geom,p,inds; kappa_off=true)
        rates[inds] = Ut
        r = _energy_rate(U,Ut,C,N)
        dE += W(inds)*r
        dE_wrong_energy += W(inds)*_energy_rate(U,Ut,C,N; drop_b=true)
        dE_no_jacobian += W(inds)/geom.SqrtDetMetric[inds...]*r
        scale += W(inds)*abs(r)
    end

    # Face terms  sum_faces (+/-) h^2 H H v F_a  for every logical direction.
    faces = 0.0; scri = 0.0; scri_points_positive = 0
    for inds in Tuple.(CartesianIndices(Os[1]))
        block,ri,pi,qi = inds
        U = Os[1][inds...]; C = geom.Hyper[inds...]; N = geom.Normal[inds...]
        Λi = geom.Λi[inds...]; J = geom.SqrtDetMetric[inds...]
        v = Wavezone.hyperboloidal_v_normal(U,C,N)
        for (col,idx,a,b) in ((1,ri,pi,qi),(2,pi,ri,qi),(3,qi,ri,pi))
            side = idx == n ? 1 : idx == 1 ? -1 : 0
            side == 0 && continue
            term = side*h^2*w(a)*w(b)*v*_mapped_flux(U,C,N,Λi,J,col)
            faces += term
            if col == 1 && side == 1
                scri += term
                term > 1e-12*scale/n^2 && (scri_points_positive += 1)
            end
        end
    end
    rel = abs(dE-faces)/scale
    println("layer energy identity: |dE - faces|/scale = ",rel,
            "  (wrong energy ",abs(dE_wrong_energy-faces)/scale,
            ", no Jacobian ",abs(dE_no_jacobian-faces)/scale,")")
    @test rel < 1e-13
    # Controls: the identity is specific to this energy and this norm.
    @test abs(dE_wrong_energy-faces)/scale > 1e-3
    @test abs(dE_no_jacobian-faces)/scale > 1e-3
    # The scri row is a pure outflow term, point by point.
    @test scri < 0
    @test scri_points_positive == 0

    @testset "angular seam SATs are dissipative" begin
        # The penalty's characteristic carries the reduction-damping shift
        # -con_damp*G*u, so a jump in u itself adds a damping term of either
        # sign (measured: worst pair +10.5 with random u). The field u is
        # continuous across a seam for any real state; with that, every pair
        # is non-positive.
        p,Os,geom = _random_embedded_layer(n; smooth_u=true)
        worst = -Inf; total = 0.0; worst_control = -Inf
        for face_index in 1:12
            connection = Wavezone.OUTER_FACE_MAP[face_index]
            edge1 = connection.edge; edge2 = Wavezone.OUTER_FACE_EDGE2[face_index]
            col1,col2 = Wavezone.outer_edge_column(edge1),Wavezone.outer_edge_column(edge2)
            side1,side2 = Wavezone.outer_edge_sign(edge1),Wavezone.outer_edge_sign(edge2)
            for ri in 1:n, i1 in 1:n
                pi,qi = ((i1,n),(n,i1),(i1,1),(1,i1))[edge1]
                inds1,inds2 = Wavezone.map_face_indices(connection,ri,pi,qi,n)
                pair = 0.0; pair_control = 0.0
                for (ia,ib,col,side) in ((inds1,inds2,col1,side1),(inds2,inds1,col2,side2))
                    Ua,Ub = Os[1][ia...],Os[1][ib...]
                    Ca,Cb = geom.Hyper[ia...],geom.Hyper[ib...]
                    Na,Nb = geom.Normal[ia...],geom.Normal[ib...]
                    Λa = geom.Λi[ia...]; Ja = geom.SqrtDetMetric[ia...]
                    sat = Wavezone.SAT_hyperboloidal_interface_normal(
                        op,Ua,Ub,Ca,Cb,Na,Nb,Λa,col,side,p)
                    # this side's face term, with the other logical index's weight
                    other = col == 2 ? (ia[2],ia[4]) : (ia[2],ia[3])
                    face = side*h^2*w(other[1])*w(other[2])*
                           Wavezone.hyperboloidal_v_normal(Ua,Ca,Na)*_mapped_flux(Ua,Ca,Na,Λa,Ja,col)
                    e_sat = W(ia)*_energy_rate(Ua,sat,Ca,Na)
                    pair += face + e_sat
                    pair_control += face                 # control: no penalty
                end
                worst = max(worst,pair); worst_control = max(worst_control,pair_control)
                total += pair
            end
        end
        println("seam pairs: worst ",worst,"  total ",total,"  (no-penalty control worst ",worst_control,")")
        @test worst < 1e-12*scale/n^2
        @test total < 0
        @test worst_control > 1e-6*scale/n^2
    end
end
