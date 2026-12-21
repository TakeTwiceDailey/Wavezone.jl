module DP52DispImpl

using ..Wavezone: Data, stencil_id
using StaticArrays, LinearAlgebra, Parameters, RootSolvers


const OPERATOR_NAME = "D_5-2_disp"

const stencil_width = 9 # maximum width of the stencil in the interior
const boundary_width = 4

const τSAT = one(Data.Number)

# Spectral radius properties (arXiv:2607.14403, Table I/II,
# DRP block -- see src/operators/dp21.jl's comment for the full
# scheme-type/CFL explanation; this is the dispersion-relation-preserving
# variant of D5-2, using [16]'s wider, dispersion-optimized interior
# stencil rather than the minimal-width one). Wavezone uses scheme type (3),
# asymmetric dissipative. DRP-D5-2 (this operator): rho_max^(1,2,3) =
# (1.75, 2.69, 3.63) -- notably worse than plain D5-2's rho_max^(3)=1.59
# (which the paper singles out as the best in the entire non-DRP family)
# -- more than 2x worse here. Table II's observed max stable timestep:
# ht/h=0.6 with ERK(17,3), the SMALLEST of every operator in Table II
# except plain D2-1's 0.7 -- despite the wider/costlier stencil, this is
# among the most CFL-restrictive operators in the whole codebase. Do not
# assume this shares plain D5-2's favorable stability margin.
const αmin = -Data.Number(1//2)
const αmax =  Data.Number(1//2)

const ϵdiss = one(Data.Number)

# ψu, vx, vy, vz, vs, vp, vq are defined once in src/physics.jl (shared by every operator).

@inline val(val) = @SVector Data.Number[val, 0, 0, 0, 0]

const q11 = val(-(29//1400))
const q12 = @SVector Data.Number[35071//50400, 1, 7//12, 1//6, 1//48] 
const q13 = @SVector Data.Number[-(2311//12600), -(1//4), -(7//12), -(5//12), -(1//12)]
const q14 = @SVector Data.Number[227//16800, 0, 1//4, 1//4, 1//16]

const q21 = @SVector Data.Number[-(28543//50400), -1, -(7//12), -(1//6), -(1//48)] 
const q22 = val(-(341//1400))
const q23 = @SVector Data.Number[685//672, 0, 3//4, 5//6, 3//16]
const q24 = @SVector Data.Number[-(3701//12600), 0, -(2//3), -(2//3), -(1//6)]

const q31 = @SVector Data.Number[547//12600, 1//4, 7//12, 5//12, 1//12]
const q32 = @SVector Data.Number[-(1847//5600), 0, -(3//4), -(5//6), -(3//16)]
const q33 = val(-(929//1400))
const q34 = @SVector Data.Number[67679//50400, 0, 5//12, 5//12, 5//48]

const q41 = @SVector Data.Number[733//16800, 0, -(1//4), -(1//4), -(1//16)]
const q42 = @SVector Data.Number[-(53//360), 0, 2//3, 2//3, 1//6]
const q43 = @SVector Data.Number[-(4703//50400), 0, -(5//12), -(5//12), -(5//48)]
const q44 = val(-(1241//1400))

const Qpα = @SMatrix [
    q11        q12      q13      q14    val(-11//2100)  val(0)        val(0)        val(0)        val(0) ;
    q22        q21      q23      q24    val(47//525)    val(-11//2100) val(0)        val(0)        val(0) ;
    q33        q31      q32      q34    val(-167//350)  val(47//525)   val(-11//2100) val(0)        val(0) ;
    q44        q41      q42      q43    val(31//21)     val(-167//350) val(47//525)   val(-11//2100) val(0) ;
    val(-127//140) val(0) val(13//525) val(-109//1050) val(-17//175) val(31//21) val(-167//350) val(47//525) val(-11//2100) ; 
    q44      val(0)   val(0)  val(13//525)    val(-109//1050) val(-17//175)    q34        q24        q14     ;
    q33      val(0)   val(0)  val(0)         val(13//525)    val(-109//1050)  q43        q23        q13     ;  
    q22      val(0)   val(0)  val(0)         val(0)         val(13//525)     q42        q32        q12     ;
    q11      val(0)   val(0)  val(0)         val(0)         val(0)          q41        q31        q21
] 


const Qmα = -(@SMatrix [
    q11        q21        q31        q41        val(0)         val(0)         val(0)      val(0)  val(0);
    q22        q12        q32        q42        val(13//525)    val(0)         val(0)      val(0)  val(0);
    q33        q13        q23        q43       val(-109//1050)  val(13//525)    val(0)      val(0)  val(0);
    q44        q14        q24        q34       val(-17//175)    val(-109//1050) val(13//525) val(0)  val(0);
    val(-127//140) val(-11//2100) val(47//525) val(-167//350) val(31//21)  val(-17//175) val(-109//1050) val(13//525) val(0); 
    q44        val(0)   val(-11//2100) val(47//525)   val(-167//350) val(31//21)         q43        q42        q41     ;
    q33        val(0)   val(0)        val(-11//2100) val(47//525)   val(-167//350)      q34        q32        q31     ;  
    q22        val(0)   val(0)        val(0)        val(-11//2100) val(47//525)        q24        q23        q21     ;
    q11        val(0)   val(0)        val(0)        val(0)        val(-11//2100)      q14        q13        q12
])

const S_coeffs = (@SMatrix Data.Number[
-87 272 -294 120 -11 0 0 0 0;
-1023 272 1448 -926 240 -11 0 0 0;
-2787 -294 1448 2624 -1220 240 -11 0 0;
-3723 120 -926 2624 2896 -1220 240 -11 0;
-3810 -11 240 -1220 2896 2896 -1220 240 -11;
-3723 0 -11 240 -1220 2896 2624 -926 120;
-2787 0 0 -11 240 -1220 2624 1448 -294;
-1023 0 0 0 -11 240 -926 1448 272;
-87 0 0 0 0 -11 120 -294 272
] )/4200


const offsets = @SMatrix [
     1   2   3   4   5   6  7  8 ; 
    -1   1   2   3   4   5  6  7 ;
    -2  -1   1   2   3   4  5  6 ;
    -3  -2  -1   1   2   3  4  5 ;

    -4 -3  -2  -1   1   2   3  4 ;

    -5 -4 -3  -2  -1   1   2   3  ;
    -6 -5 -4  -3  -2  -1   1   2  ;
    -7 -6 -5  -4  -3  -2  -1   1  ; 
    -8 -7 -6  -5  -4  -3  -2  -1
]  
 
const h11 = @SVector Data.Number[251//720, 1, 11//12, 1//3, 1//24] 
const h22 = @SVector Data.Number[299//240, 0, -(3//2), -(5//6), -(1//8)] 
const h33 = @SVector Data.Number[211//240, 0, 3//4, 2//3, 1//8]
const h44 = @SVector Data.Number[739//720, 0, -(1//6), -(1//6), -(1//24)]

const Hα  = @SVector [h11,h22,h33,h44,val(1),h44,h33,h22,h11] 

const H = map(c->evalpoly(0,c),Hα)
 
const el1 = @SVector Data.Number[1, 3//2, 1//2, 0, 0]  
const el2 = @SVector Data.Number[0, -2, -1, 0, 0]   
const el3 = @SVector Data.Number[0, 1//2, 1//2, 0, 0]
 
const SAT_zero_range_l = boundary_width:(2*boundary_width+1)
const SAT_zero_range_r = 1:(boundary_width+1)

const e_coeffs = @SMatrix [ 
     el1    el2    el3    val(0) val(0) val(0) val(0) val(0) val(0)  ;
     el2    el1    el3    val(0) val(0) val(0) val(0) val(0) val(0)  ;
     el3    el1    el2    val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     el3    val(0) val(0) val(0) val(0) val(0) val(0)    el2  el1    ;
     el2    val(0) val(0) val(0) val(0) val(0) val(0)    el3  el1    ;
     el1    val(0) val(0) val(0) val(0) val(0) val(0)    el3  el2   
] 

const elext = @SVector Data.Number[0,2,-1,0,0,0,0,0,0]
const erext = @SVector Data.Number[0,0,0,0,0,0,0,-1,2]

const B11 = @SVector Data.Number[-1, -3, -13//4, -3//2, -1//4]
const B12 = @SVector Data.Number[0, 2, 4, (5//2), (1//2)] 
const B13 = @SVector Data.Number[0, -1//2, -5//4, -1, -1//4]

const B22 = @SVector Data.Number[0, 0, -4, -4, -1]
const B23 = @SVector Data.Number[0, 0, 1, (3//2), (1//2)]

const B33 = @SVector Data.Number[0, 0, -1//4, -1//2, -1//4]

const Bα = @SMatrix [ 
     B11    B12    B13    val(0) val(0) val(0) val(0) val(0) val(0)  ;
     B22    B12    B23    val(0) val(0) val(0) val(0) val(0) val(0)  ;
     B33    B13    B23    val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
    -B33    val(0) val(0) val(0) val(0) val(0) val(0)   -B23 -B13    ;
    -B22    val(0) val(0) val(0) val(0) val(0) val(0)   -B23 -B12    ;
    -B11    val(0) val(0) val(0) val(0) val(0) val(0)   -B13 -B12   
] 

const Qtpα = Qpα .+ Bα./2
const Qtmα = Qmα .+ Bα./2
const Qtcα = (Qtpα .+ Qtmα)./2

const Qtp = map(c -> evalpoly(zero(Data.Number), c), Qtpα)
const Qtm = map(c -> evalpoly(zero(Data.Number), c), Qtmα)

const Dp_coeffs = inv(Diagonal(H))*Qtp
const Dm_coeffs = inv(Diagonal(H))*Qtm

# Centered-scheme (Dc_xx) coefficients, used by Centered{DP52Dispersive} (operators/abstract.jl).
const Dc_coeffs = (Dp_coeffs .+ Dm_coeffs)./2

# stencil_id (3-method overload set) is defined once in src/operators/shared.jl (shared by every operator).



Base.@propagate_inbounds @inline function Dp_5_2(f,Uslice,n,k) # Fifth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dp_5_2(f,Uslice,intl::Tuple,intr::Tuple,k) # Fifth order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtpα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dp_5_2(f,Uslice,Λislice,Sslice,n::Int,k) # Fifth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice,Λislice,Sslice))
end

Base.@propagate_inbounds @inline function Dm_5_2(f,Uslice,n,k) # Fifth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dm_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dm_5_2(f,Uslice,intl::Tuple,intr::Tuple,k) # Fifth order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtmα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_5_2(f,Uslice,n,k) # Fifth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dc_5_2(f,Uslice,intl::Tuple,intr::Tuple,k) # Fifth order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtcα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_5_2(f,Uslice,Λslice,n::Int,k) # Fifth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice,Λslice))
end

Base.@propagate_inbounds @inline function Dc_5_2(f,Uslice,Λislice,Sslice,n::Int,k) # centered, Λ-aware (BDiv)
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
    Dp_5_2(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dpx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dp_5_2(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,h,n,xi)  # x-derivative
    Dm_5_2(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dm_5_2(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,h,n,xi)  # x-derivative
    Dc_5_2(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,h,n,yi)  # y-derivative 
    Dc_5_2(f,Uy,n,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,h,n,zi)  # z-derivative
    Dc_5_2(f,Uz,n,zi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dc_5_2(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,intl,intr,h,yi)  # y-derivative
    Dc_5_2(f,Uy,intl,intr,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,intl,intr,h,zi)  # z-derivative
    Dc_5_2(f,Uz,intl,intr,zi)/h
end



Base.@propagate_inbounds @inline function BDpp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary
    return Dp_5_2(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λslice,h,n,pi)  # p-derivative on boundary
    return Dc_5_2(f,Bslice,Λslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary (centered)
    return Dc_5_2(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,Λslice,h,n,qi)  # q-derivative on boundary
    return Dc_5_2(f,Bslice,Λslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,h,n,pi)  # p-derivative on boundary
    return Dc_5_2(f,Bslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,h,n,qi)  # q-derivative on boundary
    return Dc_5_2(f,Bslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_5_2(f,Bslice,nr,ρi)/hρ
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,Λslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_5_2(f,Bslice,Λslice,nr,ρi)/hρ
end




Base.@propagate_inbounds @inline function zero_interpolation(ϕ,inds,dir)

    ϕ0 = ϕ[(inds)...]
    ϕ1 = ϕ[(inds .- dir)...]
    ϕ2 = ϕ[(inds .- (2 .*dir))...]

    f(α) = ϕ0*((1+α)*(2+α))/2 - ϕ1*(α*(2+α)) + ϕ2*(α*(1+α))/2 # (, ϕ0*(3/2+α) - ϕ1*(2*(1+α)) + ϕ2*(1/2+α))

    #@assert sign(f(-1)) ≠ sign(f(0))

    sol = find_zero(f, BrentsMethod(-one(Data.Number), zero(Data.Number)), CompactSolution())

    return sol.root
    
end
end # module DP52DispImpl

# --- AbstractSpatialOperator interface -------------------------------------

"""
    DP52Dispersive()

Dispersion-relation-preserving variant of `DP52`: same 5th order interior /
2nd order boundary accuracy, but uses a wider, dispersion-optimized
interior stencil (arXiv:2607.14403's DRP block) at the cost
of a smaller stable CFL than the plain operator. Wrap in
`Asymmetric(DP52Dispersive())` to use.
"""
struct DP52Dispersive <: SpatialOperatorKernel end

operator_name(::DP52Dispersive)    = "DP_5-2_disp"
stencil_width(::DP52Dispersive)    = @table DP52DispImpl.stencil_width
boundary_width(::DP52Dispersive)   = @table DP52DispImpl.boundary_width
alpha_range(::DP52Dispersive)      = (DP52DispImpl.αmin, DP52DispImpl.αmax)
tau_sat(::DP52Dispersive)          = @table DP52DispImpl.τSAT
eps_diss(::DP52Dispersive)         = @table DP52DispImpl.ϵdiss
offsets_table(::DP52Dispersive)    = @table DP52DispImpl.offsets
e_coeffs_table(::DP52Dispersive)   = @table DP52DispImpl.e_coeffs
H_table(::DP52Dispersive)          = @table DP52DispImpl.H
Halpha_table(::DP52Dispersive)     = @table DP52DispImpl.Hα
B_table(::DP52Dispersive)         = @table DP52DispImpl.Bα
sat_zero_range_l(::DP52Dispersive) = @table DP52DispImpl.SAT_zero_range_l
sat_zero_range_r(::DP52Dispersive) = @table DP52DispImpl.SAT_zero_range_r
elext_table(::DP52Dispersive)      = @table DP52DispImpl.elext
erext_table(::DP52Dispersive)      = @table DP52DispImpl.erext

Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP52Dispersive}, f, Uslice, h, n, i) = DP52DispImpl.Dmx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP52Dispersive}, f, Uslice, intl, intr, h, i) = DP52DispImpl.Dmx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP52Dispersive}, v, Uslice, h, n, i) = DP52DispImpl.Dpx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP52Dispersive}, v, Uslice, intl, intr, h, i) = DP52DispImpl.Dpx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline dissipation1d(::DP52Dispersive, Uslice, n, i) = DP52DispImpl.D_diss(Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::DP52Dispersive, Uslice, intl, intr, i) = DP52DispImpl.D_diss(Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::DP52Dispersive, ϕ, inds, dir) = DP52DispImpl.zero_interpolation(ϕ, inds, dir)

# Λ-aware div1d overload for BDiv (outer-shell vs/vp/vq flux functions need
# the local Jacobian tensor, unlike vx/vy/vz's plain div1d used by Div).
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP52Dispersive}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP52DispImpl.BDpp(v, Uslice, Λislice, Sslice, h, n, i)

# Centered{DP52Dispersive}: same SBP tables (offsets/e_coeffs/H/Bα/...), forwarded
# generically in operators/abstract.jl; only grad1d/div1d differ, calling
# into DP52DispImpl's centered (Dc_5_2-based) stencil instead of Dmx/Dpx.
Base.@propagate_inbounds @inline grad1d(::Centered{DP52Dispersive}, f, Uslice, h, n, i) = DP52DispImpl.Dcx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Centered{DP52Dispersive}, f, Uslice, intl, intr, h, i) = DP52DispImpl.Dcx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP52Dispersive}, v, Uslice, h, n, i) = DP52DispImpl.Dcx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP52Dispersive}, v, Uslice, intl, intr, h, i) = DP52DispImpl.Dcx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP52Dispersive}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP52DispImpl.BDcp(v, Uslice, Λislice, Sslice, h, n, i)
