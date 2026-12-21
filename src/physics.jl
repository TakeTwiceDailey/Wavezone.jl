# Wave-equation physics flux functions, shared by every spatial operator
# (independent of discretization order/family).

@inline ψu(U::StateVector) = -U.Ψ # Scalar gradient-flux

@inline vx(U::StateVector) = U.ψx # vector gradient-flux

@inline vy(U::StateVector) = U.ψy # vector gradient-flux

@inline vz(U::StateVector) = U.ψz # vector gradient-flux

# vs/vp/vq (unlike vx/vy/vz) need the local Jacobian-derived metric to compute
# the curvilinear flux -- formerly recomputed γ_=ΛᵀΛ, γ=inv(γ_), ψ_a=Λᵀψ_i,
# and sqrt(det(γ_)) from the raw Jacobian tensor on every call (once per
# stencil neighbor, since these are called via a broadcast over the whole
# stencil window -- src/operators/*.jl's div1d). Λ never changes after setup,
# so this is now precomputed once per point (outer_geometry(), src/types.jl)
# as Λi=Λ*inv(ΛᵀΛ) and sqrtdetmetric=sqrt(det(ΛᵀΛ)), and passed in directly.
# The original computation was sqrt(detγ)*(γ*(Λᵀψ_i))[row] = sqrt(detγ)*
# (γΛᵀ)[row,:]·ψ_i; since γ is symmetric, γΛᵀ=(Λγ)ᵀ=Λiᵀ, so (γΛᵀ)[row,:] is
# just column `row` of Λi -- no separate inverse-metric array is needed.
# Λi is passed in as a flat, column-major SVector{9} (its storage type in the
# precomputed CellArray -- see outer_geometry()/registers.jl), so columns
# 1/2/3 are elements 1:3/4:6/7:9; indexed directly here, no conversion to a
# 2-index tensor needed since only individual scalar components are used.

@inline function vs(U::StateVector, Λi::SVector{9,Data.Number}, sqrtdetmetric::Data.Number)

    sqrtdetmetric*(Λi[1]*U.ψx + Λi[2]*U.ψy + Λi[3]*U.ψz) # vector gradient-flux

end

@inline function vp(U::StateVector, Λi::SVector{9,Data.Number}, sqrtdetmetric::Data.Number)

    sqrtdetmetric*(Λi[4]*U.ψx + Λi[5]*U.ψy + Λi[6]*U.ψz) # vector gradient-flux

end

@inline function vq(U::StateVector, Λi::SVector{9,Data.Number}, sqrtdetmetric::Data.Number)

    sqrtdetmetric*(Λi[7]*U.ψx + Λi[8]*U.ψy + Λi[9]*U.ψz) # vector gradient-flux

end

# Stationary hyperboloidal-layer fluxes. The radial unit vector is the
# normalized radial column of the inverse Jacobian: shell 2's compact map is
# rho(s)*n(p,q), hence grad(s) is exactly radial. This avoids storing a second
# angular geometry array.
Base.@propagate_inbounds @inline function compact_radial_normal(Λi::SVector{9,Data.Number})
    mag = sqrt(Λi[1]^2+Λi[2]^2+Λi[3]^2)
    return (Λi[1]/mag,Λi[2]/mag,Λi[3]/mag)
end

Base.@propagate_inbounds @inline function compact_radial_normal(Λ::BoundaryPoint)
    x,y,z = Λ.x.data
    rho = sqrt(x^2+y^2+z^2)
    return (x/rho,y/rho,z/rho)
end

Base.@propagate_inbounds @inline function hyperboloidal_v_normal(U::StateVector,C::HyperboloidalCoefficients,n)
    nx,ny,nz = n
    Dn = nx*U.ψx+ny*U.ψy+nz*U.ψz
    return -C.a*U.Ψ-C.b*Dn
end

Base.@propagate_inbounds @inline function hyperboloidal_flux_normal(U::StateVector,C::HyperboloidalCoefficients,n)
    nx,ny,nz = n
    Dn = nx*U.ψx+ny*U.ψy+nz*U.ψz
    Fr = C.a*Dn+C.b*U.Ψ
    return (C.ell*(U.ψx-nx*Dn)+nx*Fr,
            C.ell*(U.ψy-ny*Dn)+ny*Fr,
            C.ell*(U.ψz-nz*Dn)+nz*Fr)
end

Base.@propagate_inbounds @inline hyperboloidal_v(
    U::StateVector,C::HyperboloidalCoefficients,Λi::SVector{9,Data.Number}) =
    hyperboloidal_v_normal(U,C,compact_radial_normal(Λi))

Base.@propagate_inbounds @inline hyperboloidal_flux(
    U::StateVector,C::HyperboloidalCoefficients,Λi::SVector{9,Data.Number}) =
    hyperboloidal_flux_normal(U,C,compact_radial_normal(Λi))

Base.@propagate_inbounds @inline function hyperboloidal_mapped_flux_normal(
        U::StateVector,C::HyperboloidalCoefficients,n,lambda,sqrtdetmetric)
    Fx,Fy,Fz = hyperboloidal_flux_normal(U,C,n)
    return sqrtdetmetric*(lambda[1]*Fx+lambda[2]*Fy+lambda[3]*Fz)
end

Base.@propagate_inbounds @inline function hyperboloidal_vs_normal(U,C,n,Λi,sqrtdetmetric)
    return hyperboloidal_mapped_flux_normal(
        U,C,n,(Λi[1],Λi[2],Λi[3]),sqrtdetmetric)
end


Base.@propagate_inbounds @inline function hyperboloidal_vp_normal(U,C,n,Λi,sqrtdetmetric)
    return hyperboloidal_mapped_flux_normal(
        U,C,n,(Λi[4],Λi[5],Λi[6]),sqrtdetmetric)
end


Base.@propagate_inbounds @inline function hyperboloidal_vq_normal(U,C,n,Λi,sqrtdetmetric)
    return hyperboloidal_mapped_flux_normal(
        U,C,n,(Λi[7],Λi[8],Λi[9]),sqrtdetmetric)
end

Base.@propagate_inbounds @inline function hyperboloidal_vs(U::StateVector,C::HyperboloidalCoefficients,Λi::SVector{9,Data.Number},sqrtdetmetric::Data.Number)
    Fx,Fy,Fz = hyperboloidal_flux(U,C,Λi)
    return sqrtdetmetric*(Λi[1]*Fx+Λi[2]*Fy+Λi[3]*Fz)
end

Base.@propagate_inbounds @inline function hyperboloidal_vp(U::StateVector,C::HyperboloidalCoefficients,Λi::SVector{9,Data.Number},sqrtdetmetric::Data.Number)
    Fx,Fy,Fz = hyperboloidal_flux(U,C,Λi)
    return sqrtdetmetric*(Λi[4]*Fx+Λi[5]*Fy+Λi[6]*Fz)
end

Base.@propagate_inbounds @inline function hyperboloidal_vq(U::StateVector,C::HyperboloidalCoefficients,Λi::SVector{9,Data.Number},sqrtdetmetric::Data.Number)
    Fx,Fy,Fz = hyperboloidal_flux(U,C,Λi)
    return sqrtdetmetric*(Λi[7]*Fx+Λi[8]*Fy+Λi[9]*Fz)
end
