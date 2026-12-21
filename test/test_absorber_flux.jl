# The sharp absorber's surface work (src/diagnostics/absorber_flux.jl).
#
# The quantities under test are two surface integrals over shell 3's INNER
# coordinate ring. Each check below is built so that it CAN fail: the area and
# the closed-surface normal identity both go wrong if the weights, the
# Jacobian tangents or the normal orientation are wrong, and the last two
# testsets are driven by states whose exact answers are known independently of
# the code that computes them.

using Test
using Wavezone
const W = Wavezone

"""Shell-3 inner-ring fixture: a spherical annulus of outer radius `R`."""
function absorber_fixture(; R=1.0, roh=10.0, ctr=(0.0,0.0,0.0), na3=11, opn=W.DP52())
    op  = W.Asymmetric(opn)
    h   = R/roh
    clearance = (2*W.max_boundary_width(op) + 4)*h + maximum(abs, ctr)
    n   = round(Int, (2R + 2*clearance)/h) + 1
    l   = h*(n-1)
    nr3 = 2*W.max_boundary_width(op)+1
    Rin = 0.474*R
    params = W.Params(n=n, l=l, tmax=1.0, excise=true, r_exc=R, R_orbit=0.0,
                      CFL=0.3, inner_shell=true,
                      R3_in=Rin, R3_out=R, nr3=nr3, na3=na3)
    Λ3 = Array{W.BoundaryPoint}(undef, 6, nr3, na3, na3)
    for b in 1:6, ri in 1:nr3, i in 1:na3, j in 1:na3
        inds = (b,ri,i,j)
        x,y,z = W.inner_shell_face_point(params,inds,ctr)
        Λ3[b,ri,i,j] = W.outer_Jacobian3(params, W.Tensorial.Vec(0.0,x,y,z), inds, ctr)
    end
    ring = W.absorber_ring_quadrature(op, params, Λ3)
    return (op=op, params=params, Λ3=Λ3, ring=ring, Rin=Rin, nr3=nr3, na3=na3, ctr=ctr)
end

"""A shell-3 state array holding one constant StateVector everywhere."""
function const_state(f, params)
    O = Array{W.ScalarState}(undef, 6, params.nr3, params.na3, params.na3)
    fill!(O, f)
    return O
end

@testset "sharp absorber surface work" begin

    @testset "the ring rule integrates the inner sphere" begin
        # The inner ring is a COORDINATE surface, so its area is known exactly.
        # This fails on a wrong H weight, a wrong |Xp x Xq|, or a ri index that
        # is not 1.
        for na3 in (11, 17, 25)
            f = absorber_fixture(na3=na3)
            area = sum(p.w for p in f.ring)
            @test isapprox(area, 4pi*f.Rin^2; rtol = 40.0/na3^2)
        end
        # ... and it CONVERGES, which a plausible-but-wrong weight need not.
        errs = [abs(sum(p.w for p in absorber_fixture(na3=k).ring) - 4pi*absorber_fixture(na3=k).Rin^2)
                for k in (11, 21, 41)]
        @test errs[1] > errs[2] > errs[3]
    end

    @testset "the normals close: sum w*s = 0 on a closed surface" begin
        # Sharper than the area, and independent of it: the weighted normals of
        # a closed surface must cancel. A flipped sign on one block, or p/q
        # transposed in the cross product, breaks this while leaving the area
        # untouched.
        for ctr in ((0.0,0.0,0.0), (0.17,-0.09,0.23))   # offset: symmetry hides index errors
            f = absorber_fixture(ctr=ctr, na3=21)
            sx = sum(p.w*p.sx for p in f.ring)
            sy = sum(p.w*p.sy for p in f.ring)
            sz = sum(p.w*p.sz for p in f.ring)
            area = sum(p.w for p in f.ring)
            @test max(abs(sx),abs(sy),abs(sz))/area < 1e-3
        end
    end

    @testset "the normal points INTO the body, not out of it" begin
        # `s` is the DOMAIN's outward normal at an inner boundary, so it points
        # toward the centre. Getting this backwards flips the sign of every
        # power the diagnostic reports -- i.e. it would turn absorption into
        # superradiance and pass every other check here.
        f = absorber_fixture(ctr=(0.0,0.0,0.0), na3=15)
        inward = [p.sx*p.x0 + p.sy*p.y0 + p.sz*p.z0 for p in f.ring]
        @test all(<(0), inward)
    end

    @testset "constant Psi with zero gradient: pure dissipation, no flux" begin
        # Psi = c, grad psi = 0, static body  =>  d_t psi = -c
        #   flux form   P_E = oint d_t psi (s.grad psi) dS = 0
        #   D_H = oint (|xi|/2)(1-kappa^2)(U^+)^2 dS with |xi| = 1, kappa = 0 (Z = 1),
        #         U^+ = k.d psi = d_t psi/sqrt2   =>   D_H = c^2/4 * area
        f = absorber_fixture(na3=15)
        c = 0.37
        O = const_state(W.StateVector(0.0,0.0,0.0,0.0,c), f.params)
        area = sum(p.w for p in f.ring)
        s = W.absorber_surface_work((f.ring,), (O,), 1.0, 0.0, 0.0, f.params, 1.0)
        @test abs(s.energy_power) < 1e-12*area*c^2
        @test isapprox(s.helical_dissipation_rate, c^2/4*area; rtol=1e-12)
        @test isapprox(s.surface_area, area; rtol=1e-12)
    end

    @testset "constant gradient: the closed-surface flux vanishes" begin
        # Psi = c, grad psi = g constant  =>  P_E = -c oint (s.g) dS
        #                                         = -c g . oint s dS = 0.
        # This is the normal-closure identity reaching the reported power, so
        # it exercises the whole path rather than the quadrature alone.
        f = absorber_fixture(ctr=(0.11,0.05,-0.07), na3=21)
        c = 0.5; g = (0.3,-0.7,0.2)
        O = const_state(W.StateVector(0.0,g[1],g[2],g[3],c), f.params)
        area = sum(p.w for p in f.ring)
        s = W.absorber_surface_work((f.ring,), (O,), 1.0, 0.0, 0.0, f.params, 1.0)
        scale = abs(c)*sqrt(sum(abs2,g))*area
        @test abs(s.energy_power)/scale < 1e-3
    end

    @testset "bc_residual sees a state that does NOT satisfy the condition" begin
        # The residual must be a real measurement, not a tautology. A state
        # built to satisfy s.grad psi = -Z K psi exactly gives ~0; one that
        # violates it gives O(1). Without the second half this check could
        # pass while measuring nothing.
        f = absorber_fixture(na3=15)
        Z = 1.0
        # Violating: Psi = c (so K = -c, -Z K = +Zc) against grad psi = 0.
        Ov = const_state(W.StateVector(0.0,0.0,0.0,0.0,0.4), f.params)
        sv = W.absorber_surface_work((f.ring,), (Ov,), Z, 0.0, 0.0, f.params, 1.0)
        @test sv.bc_residual > 0.5
        # Satisfying: grad psi = (Z*c) * s pointwise, so s.grad psi = Z*c = -Z*K.
        O = Array{W.ScalarState}(undef, 6, f.params.nr3, f.params.na3, f.params.na3)
        fill!(O, W.StateVector(0,0,0,0,0))
        c = 0.4
        for p in f.ring
            O[p.block,1,p.pii,p.qii] =
                W.StateVector(0.0, Z*c*p.sx, Z*c*p.sy, Z*c*p.sz, c)
        end
        ss = W.absorber_surface_work((f.ring,), (O,), Z, 0.0, 0.0, f.params, 1.0)
        @test ss.bc_residual < 1e-12
    end

    @testset "the helical identity holds for a state obeying the condition" begin
        # P_E - Omega P_J = -D_H is exact in the SUBSTITUTED form and therefore
        # vacuous there; in the FLUX form it holds only when the boundary
        # condition is actually satisfied. Impose it pointwise and check.
        f = absorber_fixture(ctr=(0.13,-0.06,0.09), na3=21)
        Z, Ω = 0.8, 0.0
        O = Array{W.ScalarState}(undef, 6, f.params.nr3, f.params.na3, f.params.na3)
        fill!(O, W.StateVector(0,0,0,0,0))
        for p in f.ring
            # Omega = 0 => K = -Psi, so the condition is s.grad psi = Z*Psi.
            Ψ = 0.2 + 0.5*p.x0 - 0.3*p.y0
            O[p.block,1,p.pii,p.qii] =
                W.StateVector(0.0, Z*Ψ*p.sx, Z*Ψ*p.sy, Z*Ψ*p.sz, Ψ)
        end
        s = W.absorber_surface_work((f.ring,), (O,), Z, Ω, 0.0, f.params, 1.0)
        PH = s.energy_power - Ω*s.angular_momentum_power
        @test s.helical_dissipation_rate > 0
        @test isapprox(PH, -s.helical_dissipation_rate; rtol=1e-10)
        # ... and it is a LOSS, which is the sign the estimate needs.
        @test PH < 0
    end

    @testset "an INGOING wave is absorbed: P_E < 0, defined without the code's normal" begin
        # Every check above builds its state from `p.s`, so each one is
        # self-consistent with whatever normal the quadrature chose -- flipping
        # the normal passes them all. This state is defined from the POSITION
        # alone, so it pins the sign the diagnostic reports to the physics.
        #
        # A spherical wave running INTO the body, psi = f(r+t) at a centred
        # body:  d_t psi = f', grad psi = f' rhat, so Psi = -f'. It carries
        # energy out of the domain, so a correct P_E is NEGATIVE:
        #     P_E = -oint Psi (s.grad psi) dS = -oint f'^2 dS < 0   (s = -rhat)
        f = absorber_fixture(ctr=(0.0,0.0,0.0), na3=21)
        O = Array{W.ScalarState}(undef, 6, f.params.nr3, f.params.na3, f.params.na3)
        fill!(O, W.StateVector(0,0,0,0,0))
        fp = 0.6
        for p in f.ring
            r = sqrt(p.x0^2+p.y0^2+p.z0^2)
            O[p.block,1,p.pii,p.qii] =
                W.StateVector(0.0, fp*p.x0/r, fp*p.y0/r, fp*p.z0/r, -fp)
        end
        s = W.absorber_surface_work((f.ring,), (O,), 1.0, 0.0, 0.0, f.params, 1.0)
        area = sum(q.w for q in f.ring)
        @test s.energy_power < 0
        @test isapprox(s.energy_power, -fp^2*area; rtol=1e-3)
        # ... and the OUTGOING wave, psi = f(r-t), is radiated: P_E > 0.
        for p in f.ring
            r = sqrt(p.x0^2+p.y0^2+p.z0^2)
            O[p.block,1,p.pii,p.qii] =
                W.StateVector(0.0, fp*p.x0/r, fp*p.y0/r, fp*p.z0/r, fp)
        end
        s2 = W.absorber_surface_work((f.ring,), (O,), 1.0, 0.0, 0.0, f.params, 1.0)
        @test s2.energy_power > 0
        @test isapprox(s2.energy_power, fp^2*area; rtol=1e-3)
    end

    @testset "normalization scales every power" begin
        f = absorber_fixture(na3=11)
        O = const_state(W.StateVector(0.0,0.1,-0.2,0.3,0.4), f.params)
        s1 = W.absorber_surface_work((f.ring,), (O,), 1.0, 0.03, 0.0, f.params, 1.0)
        s2 = W.absorber_surface_work((f.ring,), (O,), 1.0, 0.03, 0.0, f.params, 2.5)
        @test isapprox(s2.energy_power, 2.5*s1.energy_power; rtol=1e-12)
        @test isapprox(s2.helical_dissipation_rate, 2.5*s1.helical_dissipation_rate; rtol=1e-12)
        # The residual is dimensionless and must NOT scale.
        @test isapprox(s2.bc_residual, s1.bc_residual; rtol=1e-12)
    end

    @testset "two bodies add" begin
        f = absorber_fixture(na3=11)
        O = const_state(W.StateVector(0.0,0.0,0.0,0.0,0.3), f.params)
        s1 = W.absorber_surface_work((f.ring,), (O,), 1.0, 0.0, 0.0, f.params, 1.0)
        s2 = W.absorber_surface_work((f.ring,f.ring), (O,O), 1.0, 0.0, 0.0, f.params, 1.0)
        @test isapprox(s2.helical_dissipation_rate, 2*s1.helical_dissipation_rate; rtol=1e-12)
        @test isapprox(s2.surface_area, 2*s1.surface_area; rtol=1e-12)
    end
end
