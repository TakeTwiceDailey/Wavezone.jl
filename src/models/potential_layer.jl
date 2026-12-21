# Conformal-Lorenz four-potential equations in compact Cartesian coordinates.
# The existing hyperboloidal fluxes evolve (A_mu,D_i_mu,P_mu), with
# P_mu = sqrt(gamma)*Psi_mu.  These helpers add the connection and gauge
# sources of the vector wave equation, NOT the conformally coupled scalar
# source.  See docs/notes/maxwell_potential_hyperboloidal/.
#
# The layer is vacuum and uses the code's Heaviside-Lorentz convention.
# A_mu has conformal weight zero after its coordinate pullback.  All
# quantities below remain finite at scri, even off the constraint surface.

"""
    potential_layer_geometry(C, rho, params)
    potential_layer_geometry(rho, params)

Radial coefficients for the conformal metric and its connection sources.
`C` is the existing `HyperboloidalCoefficients` at `rho`.  Derivatives are
analytic; no coordinate differencing or inverse conformal factor is used.
The flat branch includes the origin and explicit limits are used at scri.
"""
@inline function potential_layer_geometry(C::HyperboloidalCoefficients,rho,params)
    R,S = hyperboloidal_radii(params)
    w = C.omega^2
    ell = C.ell
    A = 2ell-w
    c = ell-w
    eta = w/ell^2
    zeta = c/ell^2
    z = zero(rho)

    if rho <= R
        return (w=w,A=A,ell=ell,c=c,a=C.a,b=C.b,eta=eta,zeta=zeta,
                h=z,k=z,G0=z,Gr=z,G0p=z,Grp=z,rinv=z,
                omega_second=z,omega_third=z,ell_prime=z,ell_second=z)
    end

    delta = S-R
    rinv = inv(rho)
    if rho >= S
        # Endpoint values, including derivatives of the varying source
        # arrays.  They must not be confused with derivatives of constants.
        rinv = inv(S)
        omega_second = inv(delta^2)
        omega_third = -inv(delta^3)
        ell_prime = -S/delta^2
        ell_second = R/delta^3
        h = -inv(delta)
        return (w=w,A=A,ell=ell,c=c,a=C.a,b=C.b,eta=eta,zeta=zeta,
                h=h,k=z,G0=2rinv/ell,Gr=2rinv,
                G0p=-2rinv^2/ell,Grp=-4rinv^2,rinv=rinv,
                omega_second=omega_second,omega_third=omega_third,
                ell_prime=ell_prime,ell_second=ell_second)
    end

    chi = (rho-R)/delta
    # Reusing Omega' avoids evaluating exp() again in the RHS.  The exact
    # zero branch also avoids 0*Inf if the smooth switch underflows.
    if iszero(C.omega_prime)
        omega_second = z
        omega_third = z
    else
        omega_second = C.omega_prime*(1-2chi)/(delta*chi^2)
        omega_third = C.omega_prime*(1-6chi+6chi^2)/(delta^2*chi^4)
    end
    ell_prime = -rho*omega_second
    ell_second = -omega_second-rho*omega_third
    wp = 2C.omega*C.omega_prime
    wpp = 2(C.omega_prime^2+C.omega*omega_second)
    h = ell_prime/ell
    k = wp/ell^2
    Q = eta*h-k
    Qp = -wpp/ell^2 + 3wp*ell_prime/ell^3 +
         w*ell_second/ell^3 - 3w*ell_prime^2/ell^4
    etap = wp/ell^2-2w*ell_prime/ell^3
    zetap = -(ell_prime+wp)/ell^2+2w*ell_prime/ell^3
    G0 = Q+2zeta*rinv
    Gr = Q+2(1-eta)*rinv
    G0p = Qp+2zetap*rinv-2zeta*rinv^2
    Grp = Qp-2etap*rinv-2(1-eta)*rinv^2
    return (w=w,A=A,ell=ell,c=c,a=C.a,b=C.b,eta=eta,zeta=zeta,
            h=h,k=k,G0=G0,Gr=Gr,G0p=G0p,Grp=Grp,rinv=rinv,
            omega_second=omega_second,omega_third=omega_third,
            ell_prime=ell_prime,ell_second=ell_second)
end

@inline potential_layer_geometry(rho,params) =
    potential_layer_geometry(hyperboloidal_coefficients(params,rho),rho,params)

"""Algebraic conformal Lorenz residual `g^{ab} partial_a A_b - Gamma^b A_b - H`."""
@inline function potential_layer_constraint(U::PotentialState,C::HyperboloidalCoefficients,n,G,H=zero(Data.Number))
    Dn = n[1]*U.ψx+n[2]*U.ψy+n[3]*U.ψz
    Dnn = n[1]*Dn[2]+n[2]*Dn[3]+n[3]*Dn[4]
    Pn = n[1]*U.Ψ[2]+n[2]*U.Ψ[3]+n[3]*U.Ψ[4]
    An = n[1]*U.ψ[2]+n[2]*U.ψ[3]+n[3]*U.ψ[4]
    return (U.Ψ[1]+C.b*Pn)/C.ell + U.ψx[2]+U.ψy[3]+U.ψz[4] -
           Dnn+Dnn/G.A-G.G0*U.ψ[1]-G.Gr*An-H
end

@inline potential_layer_constraint(U::PotentialState,C::HyperboloidalCoefficients,n,rho::Number,params,H=zero(Data.Number)) =
    potential_layer_constraint(U,C,n,potential_layer_geometry(C,rho,params),H)

"""
    potential_layer_connection_source(U, C, n, G)

`S_mu = 2g^{ab} Gamma^lambda_{b mu} partial_a A_lambda +
(partial_mu Gamma^lambda) A_lambda`, before multiplication by `ell`.
`G = potential_layer_geometry(C,rho,params)`; the derivative slots are
used as independent state variables, including for constraint violations.
"""
@inline function potential_layer_connection_source(U::PotentialState,C::HyperboloidalCoefficients,n,G)
    N = ThreeVector(n[1],n[2],n[3])
    Dn = n[1]*U.ψx+n[2]*U.ψy+n[3]*U.ψz
    v = -C.a*U.Ψ-C.b*Dn
    vn = n[1]*v[2]+n[2]*v[3]+n[3]*v[4]
    Dnn = n[1]*Dn[2]+n[2]*Dn[3]+n[3]*Dn[4]
    An = n[1]*U.ψ[2]+n[2]*U.ψ[3]+n[3]*U.ψ[4]
    Z = -G.zeta*(v[1]+vn)+G.eta*(Dn[1]+Dnn)
    radial = 2G.h*Z-G.k*(v[1]+2Dn[1]+Dnn)+G.G0p*U.ψ[1]+G.Grp*An
    Axyz = ThreeVector(U.ψ[2],U.ψ[3],U.ψ[4])
    D0 = ThreeVector(U.ψx[1],U.ψy[1],U.ψz[1])
    Dfieldn = ThreeVector(n[1]*U.ψx[2]+n[2]*U.ψx[3]+n[3]*U.ψx[4],
                         n[1]*U.ψy[2]+n[2]*U.ψy[3]+n[3]*U.ψy[4],
                         n[1]*U.ψz[2]+n[2]*U.ψz[3]+n[3]*U.ψz[4])
    spatial = N*radial + (2G.zeta*G.rinv)*(D0-N*Dn[1]) +
              (2(1-G.eta)*G.rinv)*(Dfieldn-N*Dnn) +
              (G.Gr*G.rinv)*(Axyz-N*An)
    return FourVector(G.k*(Dn[1]-vn),spatial[1],spatial[2],spatial[3])
end

"""
    potential_layer_source(gauge, U, C, n, rho, params, t)

Densitized vacuum momentum source `ell*(S_mu + partial_mu H + kappa*T_mu*C)`.
The prescribed gauge is evaluated at `(tau,X^i)`, not at divergent inertial
coordinates.  `DampedGauge` uses `kappa = gamma0` and `T_mu=(-w,-c*n_i)`;
this equals the Cauchy gauge damping in the Cauchy region and is regular at scri.
"""
@inline function potential_layer_source(::LorenzGauge,U::PotentialState,C::HyperboloidalCoefficients,n,rho,params,t)
    G = potential_layer_geometry(C,rho,params)
    return C.ell*potential_layer_connection_source(U,C,n,G)
end

@inline function potential_layer_source(gauge::AbstractGaugeSource,U::PotentialState,C::HyperboloidalCoefficients,n,rho,params,t)
    G = potential_layer_geometry(C,rho,params)
    xmu = FourVector(t,rho*n[1],rho*n[2],rho*n[3])
    return C.ell*(potential_layer_connection_source(U,C,n,G)+gauge_gradient(gauge,xmu))
end

@inline function potential_layer_source(gauge::DampedGauge,U::PotentialState,C::HyperboloidalCoefficients,n,rho,params,t)
    G = potential_layer_geometry(C,rho,params)
    xmu = FourVector(t,rho*n[1],rho*n[2],rho*n[3])
    residual = potential_layer_constraint(U,C,n,G,gauge_value(gauge.source,xmu))
    Tdown = FourVector(-G.w,-G.c*n[1],-G.c*n[2],-G.c*n[3])
    return C.ell*(potential_layer_connection_source(U,C,n,G) +
                  gauge_gradient(gauge.source,xmu)+gauge.γ0*residual*Tdown)
end

"""Regular coordinate gradient reconstructed from the densitized potential state."""
@inline function potential_layer_gradient(U::PotentialState,C::HyperboloidalCoefficients,n)
    v = hyperboloidal_v_normal(U,C,n)
    return FourTensor((beta,mu) -> beta == 1 ? v[mu] :
                      beta == 2 ? U.ψx[mu] : beta == 3 ? U.ψy[mu] : U.ψz[mu])
end

"""Coordinate Faraday tensor `F_{ab}`; no division by Omega, even off constraint."""
@inline function potential_layer_faraday(U::PotentialState,C::HyperboloidalCoefficients,n)
    D = potential_layer_gradient(U,C,n)
    return FourTensor((alpha,beta) -> D[alpha,beta]-D[beta,alpha])
end

"""Inverse conformal spacetime metric, in compact Cartesian components."""
@inline function potential_layer_inverse_metric(C::HyperboloidalCoefficients,n)
    w = C.omega^2
    A = 2C.ell-w
    eta = w/C.ell^2
    zeta = (C.ell-w)/C.ell^2
    return FourTensor((alpha,beta) ->
        alpha == 1 ? (beta == 1 ? -A/C.ell^2 : -zeta*n[beta-1]) :
        beta == 1 ? -zeta*n[alpha-1] :
        (alpha == beta ? one(Data.Number) : zero(Data.Number)) +
            (eta-1)*n[alpha-1]*n[beta-1])
end

"""
    potential_layer_fields(U, C, n) -> (E, B, D, Bdens)

Eulerian electric covector `E_i`, magnetic vector `B^i`, and densities
`D^i=sqrt(gamma)*gamma^{ij}E_j`, `Bdens^i=sqrt(gamma)*B^i`.
These are conformal fields; their densitized versions equal the physical
densities on the same hyperboloidal slice.  All are finite at scri.
"""
@inline function potential_layer_fields(U::PotentialState,C::HyperboloidalCoefficients,n)
    N = ThreeVector(n[1],n[2],n[3])
    A = 2C.ell-C.omega^2
    sqrtA = sqrt(A)
    alpha = C.ell/sqrtA
    Pxyz = ThreeVector(U.Ψ[2],U.Ψ[3],U.Ψ[4])
    D0 = ThreeVector(U.ψx[1],U.ψy[1],U.ψz[1])
    Dfieldn = ThreeVector(n[1]*U.ψx[2]+n[2]*U.ψx[3]+n[3]*U.ψx[4],
                         n[1]*U.ψy[2]+n[2]*U.ψy[3]+n[3]*U.ψy[4],
                         n[1]*U.ψz[2]+n[2]*U.ψz[3]+n[3]*U.ψz[4])
    E = Pxyz/sqrtA+(D0+C.b*Dfieldn)/alpha
    Bdens = ThreeVector(U.ψy[4]-U.ψz[3],U.ψz[2]-U.ψx[4],U.ψx[3]-U.ψy[2])
    En = n[1]*E[1]+n[2]*E[2]+n[3]*E[3]
    D = sqrtA*(E+(inv(A)-1)*N*En)
    return (E=E,B=Bdens/sqrtA,D=D,Bdens=Bdens)
end
