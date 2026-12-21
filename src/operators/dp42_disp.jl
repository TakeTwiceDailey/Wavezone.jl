module DP42DispImpl

using ..Wavezone: Data, stencil_id
using StaticArrays, LinearAlgebra, Parameters, RootSolvers


const OPERATOR_NAME = "D_4-2_disp"

const stencil_width = 9 # maximum width of the stencil in the interior
const boundary_width = 4

const τSAT = one(Data.Number)

# Spectral radius properties (arXiv:2607.14403, Table I/II,
# DRP block -- see src/operators/dp21.jl's comment for the full
# scheme-type/CFL explanation; this is the dispersion-relation-preserving
# variant of D4-2, using [16]'s wider, dispersion-optimized interior
# stencil rather than the minimal-width one). Wavezone uses scheme type (3),
# asymmetric dissipative. DRP-D4-2 (this operator): rho_max^(1,2,3) =
# (2.19, 2.63, 3.62) -- actually the BEST (smallest) rho_max^(3) within
# the DRP sub-family (DRP-D5-2/D6-3/D7-3 are 3.63/3.80/3.80), though every
# DRP operator's rho_max^(3) is worse than its own non-DRP counterpart
# (plain D4-2 is 4.92, an exception -- DRP-D4-2 is actually better there;
# see D5-2/D6-3/D7-3_disp.jl for the more typical DRP-worse-than-plain
# pattern). Table II's observed max stable timestep: ht/h=1.1 with
# ERK(17,3), smaller than plain D4-2's 1.3 despite this being the better-
# conditioned rho_max^(3) of the two -- RK stability-region shape, not
# just rho_max magnitude, determines the actual stable step.
const αmin = -Data.Number(1//2)
const αmax =  Data.Number(1//2)

const ϵdiss = one(Data.Number)

# ψu, vx, vy, vz, vs, vp, vq are defined once in src/physics.jl (shared by every operator).

@inline val(val) = @SVector Data.Number[val, 0, 0, 0, 0]

const q11 = val(-(593//17160))
const q12 = @SVector Data.Number[149731//205920, 1, 7//12, 1//6, 1//48] 
const q13 = @SVector Data.Number[-(1739//10296), -(1//4), -(7//12), -(5//12), -(1//12)]
const q14 = @SVector Data.Number[-(3209//68640), 0, 1//4, 1//4, 1//16]

const q21 = @SVector Data.Number[-(8599//15840), -1, -(7//12), -(1//6), -(1//48)] 
const q22 = val(-(97//312))
const q23 = @SVector Data.Number[4567//4576, 0, 3//4, 5//6, 3//16]
const q24 = @SVector Data.Number[-(7019//51480), 0, -(2//3), -(2//3), -(1//6)]

const q31 = @SVector Data.Number[317//10296, 1//4, 7//12, 5//12, 1//12]
const q32 = @SVector Data.Number[-(5979//22880), 0, -(3//4), -(5//6), -(3//16)]
const q33 = val(-(2489//3432))
const q34 = @SVector Data.Number[261299//205920, 0, 5//12, 5//12, 5//48]

const q41 = @SVector Data.Number[97//2080, 0, -(1//4), -(1//4), -(1//16)]
const q42 = @SVector Data.Number[-(869//4680), 0, 2//3, 2//3, 1//6]
const q43 = @SVector Data.Number[833//41184, 0, -(5//12), -(5//12), -(5//48)]
const q44 = val(-(5729//5720))

const Qpα = @SMatrix [
    q11        q12      q13      q14    val(3//130)       val(0)           val(0)          val(0)        val(0) ;
    q22        q21      q23      q24    val(-133//4290)   val(3//130)       val(0)          val(0)        val(0) ;
    q33        q31      q32      q34    val(-873//2860)   val(-133//4290)   val(3//130)      val(0)        val(0) ;
    q44        q41      q42      q43    val(205//143)     val(-873//2860)   val(-133//4290)  val(3//130)    val(0) ;
    val(-889//858) val(0) val(2//65) val(-443//2860) val(57//1430) val(205//143) val(-873//2860) val(-133//4290) val(3//130) ; 
    q44      val(0)   val(0)  val(2//65)      val(-443//2860) val(57//1430)    q34        q24        q14     ;
    q33      val(0)   val(0)  val(0)         val(2//65)      val(-443//2860)  q43        q23        q13     ;  
    q22      val(0)   val(0)  val(0)         val(0)         val(2//65)       q42        q32        q12     ;
    q11      val(0)   val(0)  val(0)         val(0)         val(0)          q41        q31        q21
] 


const Qmα = -(@SMatrix [
    q11        q21        q31        q41       val(0)          val(0)         val(0)      val(0)  val(0);
    q22        q12        q32        q42       val(2//65)       val(0)         val(0)      val(0)  val(0);
    q33        q13        q23        q43       val(-443//2860)  val(2//65)      val(0)      val(0)  val(0);
    q44        q14        q24        q34       val(57//1430)    val(-443//2860) val(2//65)   val(0)  val(0);
    val(-889//858) val(3//130) val(-133//4290) val(-873//2860) val(205//143)  val(57//1430) val(-443//2860) val(2//65) val(0); 
    q44        val(0)   val(3//130)    val(-133//4290)  val(-873//2860) val(205//143)      q43        q42        q41     ;
    q33        val(0)   val(0)        val(3//130)      val(-133//4290) val(-873//2860)    q34        q32        q31     ;  
    q22        val(0)   val(0)        val(0)          val(3//130)     val(-133//4290)    q24        q23        q21     ;
    q11        val(0)   val(0)        val(0)          val(0)         val(3//130)        q14        q13        q12
])

const S_coeffs = (@SMatrix Data.Number[
-593 1581 -1185 -1 198 0 0 0 0;
-5335 1581 6321 -2763 -2 198 0 0 0;
-12445 -1185 6321 11061 -3948 -2 198 0 0;
-17187 -1 -2763 11061 12642 -3948 -2 198 0;
-17780 198 -2 -3948 12642 12642 -3948 -2 198;
-17187 0 198 -2 -3948 12642 11061 -2763 -1;
-12445 0 0 198 -2 -3948 11061 6321 -1185;
-5335 0 0 0 198 -2 -2763 6321 1581;
-593 0 0 0 0 198 -1 -1185 1581
] )/17160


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
 
const h11 = @SVector Data.Number[35149//102960, 1, 11//12, 1//3, 1//24] 
const h22 = @SVector Data.Number[43501//34320, 0, -(3//2), -(5//6), -(1//8)] 
const h33 = @SVector Data.Number[29429//34320, 0, 3//4, 2//3, 1//8]
const h44 = @SVector Data.Number[106421//102960, 0, -(1//6), -(1//6), -(1//24)]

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

# Centered-scheme (Dc_xx) coefficients, used by Centered{DP42Dispersive} (operators/abstract.jl).
const Dc_coeffs = (Dp_coeffs .+ Dm_coeffs)./2

# stencil_id (3-method overload set) is defined once in src/operators/shared.jl (shared by every operator).



Base.@propagate_inbounds @inline function Dp_4_2(f,Uslice,n,k) # Fourth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dp_4_2(f,Uslice,intl::Tuple,intr::Tuple,k) # Fourth order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtpα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dp_4_2(f,Uslice,Λislice,Sslice,n::Int,k) # Fourth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice,Λislice,Sslice))
end

Base.@propagate_inbounds @inline function Dm_4_2(f,Uslice,n,k) # Fourth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dm_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dm_4_2(f,Uslice,intl::Tuple,intr::Tuple,k) # Fourth order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtmα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_4_2(f,Uslice,n,k) # Fourth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dc_4_2(f,Uslice,intl::Tuple,intr::Tuple,k) # Fourth order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtcα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_4_2(f,Uslice,Λslice,n::Int,k) # Fourth order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice,Λslice))
end

Base.@propagate_inbounds @inline function Dc_4_2(f,Uslice,Λislice,Sslice,n::Int,k) # centered, Λ-aware (BDiv)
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
    Dp_4_2(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dpx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dp_4_2(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,h,n,xi)  # x-derivative
    Dm_4_2(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dm_4_2(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,h,n,xi)  # x-derivative
    Dc_4_2(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,h,n,yi)  # y-derivative 
    Dc_4_2(f,Uy,n,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,h,n,zi)  # z-derivative
    Dc_4_2(f,Uz,n,zi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dc_4_2(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,intl,intr,h,yi)  # y-derivative
    Dc_4_2(f,Uy,intl,intr,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,intl,intr,h,zi)  # z-derivative
    Dc_4_2(f,Uz,intl,intr,zi)/h
end



Base.@propagate_inbounds @inline function BDpp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary
    return Dp_4_2(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λslice,h,n,pi)  # p-derivative on boundary
    return Dc_4_2(f,Bslice,Λslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary (centered)
    return Dc_4_2(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,Λslice,h,n,qi)  # q-derivative on boundary
    return Dc_4_2(f,Bslice,Λslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,h,n,pi)  # p-derivative on boundary
    return Dc_4_2(f,Bslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,h,n,qi)  # q-derivative on boundary
    return Dc_4_2(f,Bslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_4_2(f,Bslice,nr,ρi)/hρ
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,Λslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_4_2(f,Bslice,Λslice,nr,ρi)/hρ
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
end # module DP42DispImpl

# --- AbstractSpatialOperator interface -------------------------------------

"""
    DP42Dispersive()

Dispersion-relation-preserving variant of `DP42`: same 4th order interior /
2nd order boundary accuracy, but uses a wider, dispersion-optimized
interior stencil (arXiv:2607.14403's DRP block) at the cost
of a smaller stable CFL than the plain operator. Wrap in
`Asymmetric(DP42Dispersive())` to use.
"""
struct DP42Dispersive <: SpatialOperatorKernel end

operator_name(::DP42Dispersive)    = "DP_4-2_disp"
stencil_width(::DP42Dispersive)    = @table DP42DispImpl.stencil_width
boundary_width(::DP42Dispersive)   = @table DP42DispImpl.boundary_width
alpha_range(::DP42Dispersive)      = (DP42DispImpl.αmin, DP42DispImpl.αmax)
tau_sat(::DP42Dispersive)          = @table DP42DispImpl.τSAT
eps_diss(::DP42Dispersive)         = @table DP42DispImpl.ϵdiss
offsets_table(::DP42Dispersive)    = @table DP42DispImpl.offsets
e_coeffs_table(::DP42Dispersive)   = @table DP42DispImpl.e_coeffs
H_table(::DP42Dispersive)          = @table DP42DispImpl.H
Halpha_table(::DP42Dispersive)     = @table DP42DispImpl.Hα
B_table(::DP42Dispersive)         = @table DP42DispImpl.Bα
sat_zero_range_l(::DP42Dispersive) = @table DP42DispImpl.SAT_zero_range_l
sat_zero_range_r(::DP42Dispersive) = @table DP42DispImpl.SAT_zero_range_r
elext_table(::DP42Dispersive)      = @table DP42DispImpl.elext
erext_table(::DP42Dispersive)      = @table DP42DispImpl.erext

Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP42Dispersive}, f, Uslice, h, n, i) = DP42DispImpl.Dmx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP42Dispersive}, f, Uslice, intl, intr, h, i) = DP42DispImpl.Dmx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP42Dispersive}, v, Uslice, h, n, i) = DP42DispImpl.Dpx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP42Dispersive}, v, Uslice, intl, intr, h, i) = DP42DispImpl.Dpx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline dissipation1d(::DP42Dispersive, Uslice, n, i) = DP42DispImpl.D_diss(Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::DP42Dispersive, Uslice, intl, intr, i) = DP42DispImpl.D_diss(Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::DP42Dispersive, ϕ, inds, dir) = DP42DispImpl.zero_interpolation(ϕ, inds, dir)

# Λ-aware div1d overload for BDiv (outer-shell vs/vp/vq flux functions need
# the local Jacobian tensor, unlike vx/vy/vz's plain div1d used by Div).
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP42Dispersive}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP42DispImpl.BDpp(v, Uslice, Λislice, Sslice, h, n, i)

# Centered{DP42Dispersive}: same SBP tables (offsets/e_coeffs/H/Bα/...), forwarded
# generically in operators/abstract.jl; only grad1d/div1d differ, calling
# into DP42DispImpl's centered (Dc_4_2-based) stencil instead of Dmx/Dpx.
Base.@propagate_inbounds @inline grad1d(::Centered{DP42Dispersive}, f, Uslice, h, n, i) = DP42DispImpl.Dcx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Centered{DP42Dispersive}, f, Uslice, intl, intr, h, i) = DP42DispImpl.Dcx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP42Dispersive}, v, Uslice, h, n, i) = DP42DispImpl.Dcx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP42Dispersive}, v, Uslice, intl, intr, h, i) = DP42DispImpl.Dcx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP42Dispersive}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP42DispImpl.BDcp(v, Uslice, Λislice, Sslice, h, n, i)
