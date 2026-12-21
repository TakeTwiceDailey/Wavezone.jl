module DP31Impl

using ..Wavezone: Data, stencil_id
using StaticArrays, LinearAlgebra, Parameters

const OPERATOR_NAME = "D_3-1"

const stencil_width = 5 # maximum width of the stencil in the interior
const boundary_width = 2 

# Spectral radius properties (arXiv:2607.14403, Table I/II --
# see src/operators/dp21.jl's comment for the full scheme-type/CFL
# explanation). Wavezone uses scheme type (3), asymmetric dissipative.
# D3-1 (this operator): rho_max^(1,2,3) = (1.21, 1.45, 1.92) -- roughly a
# factor of 3 better than D2-1 across all three scheme types (the paper
# notes this explicitly: "D3-1 shows an improvement of spectral radius of
# roughly a factor of 3... making it much more favorable... for time
# stepping efficiency"), for the same interior stencil width. Table II's
# observed max stable timestep: ht/h=2.4 with ERK(17,3), the LARGEST of
# the entire family (vs D2-1's 0.7). Reasonable default choice if D2-1's
# minimal stencil width is wanted but its CFL restriction is not.
const αmin =  Data.Number(-1//5)
const αmax =  Data.Number(4//5)

const τSAT = one(Data.Number)

const ϵdiss = one(Data.Number)


# ψu, vx, vy, vz, vs, vp, vq are defined once in src/physics.jl (shared by every operator).

@inline val(val) = @SVector Data.Number[val, 0, 0]  

const q11 = val(-1//12)
const q12 = @SVector Data.Number[3//4, 1//2, 0] 

const q21 = @SVector Data.Number[-5//12, -1//2, 0] 
const q22 = val(-5//12)

# Organized strangely, center point is first, followed by sequential neighbors
# exploiting the fact that the order of adding the stencil doesn't matter

const Qpα = @SMatrix [ 
    q11        q12     val(-1//6)  val(0)      val(0)      ;
    q22        q21     val(1)      val(-1//6)  val(0)      ;
    val(-1//2) val(0)  val(-1//3)  val(1)      val(-1//6)  ;
    q22        val(0)  val(0)      val(-1//3)  q12         ;
    q11        val(0)  val(0)      val(0)      q21
] 

const Qmα = -(@SMatrix [ 
    q11        q21        val(0)      val(0)      val(0)      ;
    q22        q12        val(-1//3)  val(0)      val(0)      ;
    val(-1//2) val(-1//6) val(1)      val(-1//3)  val(0)      ;
    q22        val(0)     val(-1//6)  val(1)      q21         ;
    q11        val(0)     val(0)      val(-1//6)  q12
])

const offsets = @SMatrix [
     1   2   3   4  ;
    -1   1   2   3  ;
    -2  -1   1   2  ;
    -3  -2  -1   1  ;
    -4  -3  -2  -1   
] 

const S_coeffs = (@SMatrix Data.Number[
    -1   2  -1   0   0   ;
    -5   2   4  -1   0   ;
    -6  -1   4   4  -1   ;
    -5   0  -1   4   2   ;
    -1   0   0  -1   2     
] )/12

const h11 = @SVector Data.Number[5//12, 1, 1//2] 
const h22 = @SVector Data.Number[13//12, 0, -1//2] 

const Hα = @SVector [h11,h22,val(1),h22,h11] 

const H = map(c->evalpoly(0,c),Hα)

const el1 = @SVector Data.Number[1, 1, 0]  
const el2 = @SVector Data.Number[0, -1, 0]   
 
const SAT_zero_range_l = 3:5
const SAT_zero_range_r = 1:3

const e_coeffs = @SMatrix [ 
     el1    el2    val(0) val(0) val(0)   ;
     el2    el1    val(0) val(0) val(0)   ;
     val(0) val(0) val(0) val(0) val(0)   ;
     el2    val(0) val(0) val(0)    el1   ;
     el1    val(0) val(0) val(0)    el2   
] 

const elext = @SVector Data.Number[0,1,0,0,0]
const erext = @SVector Data.Number[0,0,0,0,1]

const B11 = @SVector Data.Number[-1, -2, -1]
const B12 = @SVector Data.Number[0, 1, 1] 

const B22 = @SVector Data.Number[0, 0, -1]

const Bα = @SMatrix [ 
     B11    B12    val(0) val(0) val(0)  ;
     B22    B12    val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0)  ;
    -B22    val(0) val(0) val(0) -B12    ;
    -B11    val(0) val(0) val(0) -B12   
] 

const Qtpα = Qpα .+ Bα./2
const Qtmα = Qmα .+ Bα./2
const Qtcα = (Qtpα .+ Qtmα)./2

const Qtp = map(c -> evalpoly(zero(Data.Number), c), Qtpα)
const Qtm = map(c -> evalpoly(zero(Data.Number), c), Qtmα)

const Dp_coeffs = inv(Diagonal(H))*Qtp
const Dm_coeffs = inv(Diagonal(H))*Qtm

# Centered-scheme (Dc_xx) coefficients, used by Centered{DP31} (operators/abstract.jl).
const Dc_coeffs = (Dp_coeffs .+ Dm_coeffs)./2

# stencil_id (3-method overload set) is defined once in src/operators/shared.jl (shared by every operator).

Base.@propagate_inbounds @inline function Dp_3_1(f,Uslice,n,k) # Third order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dp_3_1(f,Uslice,intl::Tuple,intr::Tuple,k) # Third order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtpα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dp_3_1(f,Uslice,Λislice,Sslice,n::Int,k) # Third order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice,Λislice,Sslice))
end

Base.@propagate_inbounds @inline function Dm_3_1(f,Uslice,n,k) # Third order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dm_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dm_3_1(f,Uslice,intl::Tuple,intr::Tuple,k) # Third order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtmα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_3_1(f,Uslice,n,k) # Third order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dc_3_1(f,Uslice,intl::Tuple,intr::Tuple,k) # Third order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtcα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_3_1(f,Uslice,Λslice,n::Int,k) # Third order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice,Λslice))
end

Base.@propagate_inbounds @inline function Dc_3_1(f,Uslice,Λislice,Sslice,n::Int,k) # centered, Λ-aware (BDiv)
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice,Λislice,Sslice))
end


Base.@propagate_inbounds @inline function D_diss(Uslice,n,k) # Fourth derivative stencil for dissipation
    sid = stencil_id(k, n, boundary_width)
    sum(S_coeffs[sid,:] .* Uslice)/H[sid]
end


Base.@propagate_inbounds @inline function D_diss(Uslice,intl,intr,k) # Fourth derivative stencil for dissipation
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    Hii = evalpoly(α,Hα[sid])
    sum(S_coeffs[sid,:] .* Uslice)/Hii
end


Base.@propagate_inbounds @inline function Dpx(f,Ux,h,n,xi)  # x-derivative
    Dp_3_1(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dpx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dp_3_1(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,h,n,xi)  # x-derivative
    Dm_3_1(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dm_3_1(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,h,n,xi)  # x-derivative
    Dc_3_1(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,h,n,yi)  # y-derivative 
    Dc_3_1(f,Uy,n,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,h,n,zi)  # z-derivative
    Dc_3_1(f,Uz,n,zi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dc_3_1(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,intl,intr,h,yi)  # y-derivative
    Dc_3_1(f,Uy,intl,intr,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,intl,intr,h,zi)  # z-derivative
    Dc_3_1(f,Uz,intl,intr,zi)/h
end


Base.@propagate_inbounds @inline function BDpp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary
    return Dp_3_1(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λslice,h,n,pi)  # p-derivative on boundary
    return Dc_3_1(f,Bslice,Λslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary (centered)
    return Dc_3_1(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,Λslice,h,n,qi)  # q-derivative on boundary
    return Dc_3_1(f,Bslice,Λslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,h,n,pi)  # p-derivative on boundary
    return Dc_3_1(f,Bslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,h,n,qi)  # q-derivative on boundary
    return Dc_3_1(f,Bslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_3_1(f,Bslice,nr,ρi)/hρ
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,Λslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_3_1(f,Bslice,Λslice,nr,ρi)/hρ
end


Base.@propagate_inbounds @inline function zero_interpolation(ϕ,inds,dir)

    ϕ0 = ϕ[(inds)...]
    ϕ1 = ϕ[(inds.-dir)...]

    α = ϕ0 / (ϕ1 - ϕ0)

    return α

end

end # module DP31Impl

# --- AbstractSpatialOperator interface -------------------------------------

"""
    DP31()

Upwind SBP finite-difference operator: 3rd order accurate in the interior,
1st order at boundaries (arXiv:2607.14403, "D_3-1"). Same
interior stencil width as `DP21` but roughly 3x better-conditioned (see the
spectral-radius comment above) -- a reasonable default if `DP21`'s minimal
stencil width is wanted without its CFL restriction. Wrap in
`Asymmetric(DP31())` to use.
"""
struct DP31 <: SpatialOperatorKernel end

operator_name(::DP31)    = "DP_3-1"
stencil_width(::DP31)    = @table DP31Impl.stencil_width
boundary_width(::DP31)   = @table DP31Impl.boundary_width
alpha_range(::DP31)      = (DP31Impl.αmin, DP31Impl.αmax)
tau_sat(::DP31)          = @table DP31Impl.τSAT
eps_diss(::DP31)         = @table DP31Impl.ϵdiss
offsets_table(::DP31)    = @table DP31Impl.offsets
e_coeffs_table(::DP31)   = @table DP31Impl.e_coeffs
H_table(::DP31)          = @table DP31Impl.H
Halpha_table(::DP31)     = @table DP31Impl.Hα
B_table(::DP31)         = @table DP31Impl.Bα
sat_zero_range_l(::DP31) = @table DP31Impl.SAT_zero_range_l
sat_zero_range_r(::DP31) = @table DP31Impl.SAT_zero_range_r
elext_table(::DP31)      = @table DP31Impl.elext
erext_table(::DP31)      = @table DP31Impl.erext

Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP31}, f, Uslice, h, n, i) = DP31Impl.Dmx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP31}, f, Uslice, intl, intr, h, i) = DP31Impl.Dmx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP31}, v, Uslice, h, n, i) = DP31Impl.Dpx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP31}, v, Uslice, intl, intr, h, i) = DP31Impl.Dpx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline dissipation1d(::DP31, Uslice, n, i) = DP31Impl.D_diss(Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::DP31, Uslice, intl, intr, i) = DP31Impl.D_diss(Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::DP31, ϕ, inds, dir) = DP31Impl.zero_interpolation(ϕ, inds, dir)

# Λ-aware div1d overload for BDiv (outer-shell vs/vp/vq flux functions need
# the local Jacobian tensor, unlike vx/vy/vz's plain div1d used by Div).
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP31}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP31Impl.BDpp(v, Uslice, Λislice, Sslice, h, n, i)

# Centered{DP31}: same SBP tables (offsets/e_coeffs/H/Bα/...), forwarded
# generically in operators/abstract.jl; only grad1d/div1d differ, calling
# into DP31Impl's centered (Dc_3_1-based) stencil instead of Dmx/Dpx.
Base.@propagate_inbounds @inline grad1d(::Centered{DP31}, f, Uslice, h, n, i) = DP31Impl.Dcx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Centered{DP31}, f, Uslice, intl, intr, h, i) = DP31Impl.Dcx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP31}, v, Uslice, h, n, i) = DP31Impl.Dcx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP31}, v, Uslice, intl, intr, h, i) = DP31Impl.Dcx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP31}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP31Impl.BDcp(v, Uslice, Λislice, Sslice, h, n, i)
