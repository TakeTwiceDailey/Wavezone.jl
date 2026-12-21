module DP42Impl

using ..Wavezone: Data, stencil_id
using StaticArrays, LinearAlgebra, Parameters, RootSolvers

const OPERATOR_NAME = "D_4-2"

const stencil_width = 7 # maximum width of the stencil in the interior
const boundary_width = 4

const τSAT = one(Data.Number)

# Spectral radius properties (arXiv:2607.14403, Table I/II --
# see src/operators/dp21.jl's comment for the full scheme-type/CFL
# explanation). Wavezone uses scheme type (3), asymmetric dissipative.
# D4-2 (this operator): rho_max^(1,2,3) = (5.04, 4.63, 4.92) -- the paper
# is explicit that this is "very bad spectral radius properties, some
# schemes are worse than the p=2 case" (rho_max^(1) here, 5.04, actually
# exceeds D2-1's 2.70) -- the SECOND-worst operator in the family for
# scheme type (3), well above D6-3/D7-3/D8-4/D9-4. Table II's observed max
# stable timestep: ht/h=1.3 with ERK(17,3). Do not assume this operator's
# CFL tolerance resembles its similarly-ordered neighbor D5-2 (rho_max^(3)
# 4.92 vs 1.59 -- over 3x worse) -- despite being adjacent in boundary
# order, D4-2 and D5-2 have very different stability margins.
const αmin = -Data.Number(1//2)
const αmax =  Data.Number(1//2)

const ϵdiss = one(Data.Number)


# ψu, vx, vy, vz, vs, vp, vq are defined once in src/physics.jl (shared by every operator).

@inline val(val) = @SVector Data.Number[val, 0, 0, 0, 0]

const q11 = val(-1//48)
const q12 = @SVector Data.Number[205//288, 1, 7//12, 1//6, 1//48] 
const q13 = @SVector Data.Number[-(29//144), -(1//4), -(7//12), -(5//12), -(1//12)]
const q14 = @SVector Data.Number[1//96, 0, 1//4, 1//4, 1//16]

const q21 = @SVector Data.Number[-(169//288), -1, -(7//12), -(1//6), -(1//48)] 
const q22 = val(-11//48)
const q23 = @SVector Data.Number[33//32, 0, 3//4, 5//6, 3//16]
const q24 = @SVector Data.Number[-(43//144), 0, -(2//3), -(2//3), -(1//6)]

const q31 = @SVector Data.Number[11//144, 1//4, 7//12, 5//12, 1//12]
const q32 = @SVector Data.Number[-(13//32), 0, -(3//4), -(5//6), -(3//16)]
const q33 = val(-29//48)
const q34 = @SVector Data.Number[389//288, 0, 5//12, 5//12, 5//48]

const q41 = @SVector Data.Number[1//32, 0, -(1//4), -(1//4), -(1//16)]
const q42 = @SVector Data.Number[-(11//144), 0, 2//3, 2//3, 1//6]
const q43 = @SVector Data.Number[-(65//288), 0, -(5//12), -(5//12), -(5//48)]
const q44 = val(-13//16)

const Qpα = @SMatrix [
    q11        q12      q13      q14    val(0)     val(0)     val(0)      ;
    q22        q21      q23      q24    val(1//12) val(0)     val(0)      ;
    q33        q31      q32      q34    val(-1//2) val(1//12) val(0)      ;
    q44        q41      q42      q43    val(3//2)  val(-1//2) val(1//12)  ;
    val(-5//6) val(0) val(0) val(-1//4) val(3//2)  val(-1//2) val(1//12)  ;
    q44        val(0) val(0) val(-1//4)  q34        q24        q14        ;
    q33        val(0) val(0) val(0)      q43        q23        q13        ;  
    q22        val(0) val(0) val(0)      q42        q32        q12        ;
    q11        val(0) val(0) val(0)      q41        q31        q21
] 


const Qmα = -(@SMatrix [
    q11        q21        q31        q41        val(0)     val(0)     val(0)   ;
    q22        q12        q32        q42        val(0)     val(0)     val(0)   ;
    q33        q13        q23        q43        val(0)     val(0)     val(0)   ;
    q44        q14        q24        q34       val(-1//4)  val(0)     val(0)   ;
    val(-5//6) val(1//12) val(-1//2) val(3//2) val(-1//4)  val(0)     val(0)   ;
    q44        val(1//12) val(-1//2) val(3//2)   q43        q42        q41     ;
    q33        val(0)     val(1//12) val(-1//2)  q34        q32        q31     ;  
    q22        val(0)     val(0)     val(1//12)  q24        q23        q21     ;
    q11        val(0)     val(0)     val(0)      q14        q13        q12
])



const S_coeffs = (@SMatrix Data.Number[
    -1   3  -3    1   0   0   0  ;
    -11  3  15   -9   2   0   0  ;
    -29 -3  15   27  -12  2   0  ;
    -39  1  -9   27  30  -12  2  ; 
    -40  2  -12  30  30  -12  2  ;
    -39  2  -12  30  27  -9   1  ;
    -29  0   2  -12  27  15  -3  ;
    -11  0   0    2  -9  15   3  ;
    -1   0   0    0   1  -3   3     
] )/48

const offsets = @SMatrix [
     1   2   3   4   5   6  ; 
    -1   1   2   3   4   5  ;
    -2  -1   1   2   3   4  ;
    -3  -2  -1   1   2   3  ;
    -3  -2  -1   1   2   3  ;
    -3  -2  -1   1   2   3  ;
    -4  -3  -2  -1   1   2  ;
    -5  -4  -3  -2  -1   1  ; 
    -6  -5  -4  -3  -2  -1
]

const h11 = @SVector Data.Number[49//144, 1, 11//12, 1//3, 1//24] 
const h22 = @SVector Data.Number[61//48, 0, -(3//2), -(5//6), -(1//8)] 
const h33 = @SVector Data.Number[41//48, 0, 3//4, 2//3, 1//8]
const h44 = @SVector Data.Number[149//144, 0, -(1//6), -(1//6), -(1//24)]

const Hα  = @SVector [h11,h22,h33,h44,val(1),h44,h33,h22,h11] 

const H = map(c->evalpoly(0,c),Hα)
 
const el1 = @SVector Data.Number[1, 3//2, 1//2, 0, 0]  
const el2 = @SVector Data.Number[0, -2, -1, 0, 0]   
const el3 = @SVector Data.Number[0, 1//2, 1//2, 0, 0]
 
const SAT_zero_range_l = boundary_width:(2*boundary_width+1)
const SAT_zero_range_r = 1:(boundary_width+1)

const e_coeffs = @SMatrix [ 
     el1    el2    el3    val(0) val(0) val(0) val(0)  ;
     el2    el1    el3    val(0) val(0) val(0) val(0)  ;
     el3    el1    el2    val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     el3    val(0) val(0) val(0) val(0)    el2  el1    ;
     el2    val(0) val(0) val(0) val(0)    el3  el1    ;
     el1    val(0) val(0) val(0) val(0)    el3  el2   
] 

const elext = @SVector Data.Number[0,2,-1,0,0,0,0]
const erext = @SVector Data.Number[0,0,0,0,0,-1,2]

const B11 = @SVector Data.Number[-1, -3, -13//4, -3//2, -1//4]
const B12 = @SVector Data.Number[0, 2, 4, (5//2), (1//2)] 
const B13 = @SVector Data.Number[0, -1//2, -5//4, -1, -1//4]

const B22 = @SVector Data.Number[0, 0, -4, -4, -1]
const B23 = @SVector Data.Number[0, 0, 1, (3//2), (1//2)]

const B33 = @SVector Data.Number[0, 0, -1//4, -1//2, -1//4]

const Bα = @SMatrix [ 
     B11    B12    B13    val(0) val(0) val(0) val(0)  ;
     B22    B12    B23    val(0) val(0) val(0) val(0)  ;
     B33    B13    B23    val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
     val(0) val(0) val(0) val(0) val(0) val(0) val(0)  ;
    -B33    val(0) val(0) val(0) val(0)   -B23 -B13    ;
    -B22    val(0) val(0) val(0) val(0)   -B23 -B12    ;
    -B11    val(0) val(0) val(0) val(0)   -B13 -B12   
] 

const Qtpα = Qpα .+ Bα./2
const Qtmα = Qmα .+ Bα./2
const Qtcα = (Qtpα .+ Qtmα)./2

const Qtp = map(c -> evalpoly(zero(Data.Number), c), Qtpα)
const Qtm = map(c -> evalpoly(zero(Data.Number), c), Qtmα)

const Dp_coeffs = inv(Diagonal(H))*Qtp
const Dm_coeffs = inv(Diagonal(H))*Qtm

# Centered-scheme (Dc_xx) coefficients, used by Centered{DP42} (operators/abstract.jl).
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
end # module DP42Impl

# --- AbstractSpatialOperator interface -------------------------------------

"""
    DP42()

Upwind SBP finite-difference operator: 4th order accurate in the interior,
2nd order at boundaries (arXiv:2607.14403, "D_4-2"). One of
the worse-conditioned operators in the family (see the spectral-radius
comment above); its CFL tolerance should not be assumed similar to
`DP52`'s despite being adjacent in boundary order. Wrap in
`Asymmetric(DP42())` to use; see `DP42Dispersive` for the
dispersion-preserving variant.
"""
struct DP42 <: SpatialOperatorKernel end

operator_name(::DP42)    = "DP_4-2"
stencil_width(::DP42)    = @table DP42Impl.stencil_width
boundary_width(::DP42)   = @table DP42Impl.boundary_width
alpha_range(::DP42)      = (DP42Impl.αmin, DP42Impl.αmax)
tau_sat(::DP42)          = @table DP42Impl.τSAT
eps_diss(::DP42)         = @table DP42Impl.ϵdiss
offsets_table(::DP42)    = @table DP42Impl.offsets
e_coeffs_table(::DP42)   = @table DP42Impl.e_coeffs
H_table(::DP42)          = @table DP42Impl.H
Halpha_table(::DP42)     = @table DP42Impl.Hα
B_table(::DP42)         = @table DP42Impl.Bα
sat_zero_range_l(::DP42) = @table DP42Impl.SAT_zero_range_l
sat_zero_range_r(::DP42) = @table DP42Impl.SAT_zero_range_r
elext_table(::DP42)      = @table DP42Impl.elext
erext_table(::DP42)      = @table DP42Impl.erext

Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP42}, f, Uslice, h, n, i) = DP42Impl.Dmx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP42}, f, Uslice, intl, intr, h, i) = DP42Impl.Dmx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP42}, v, Uslice, h, n, i) = DP42Impl.Dpx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP42}, v, Uslice, intl, intr, h, i) = DP42Impl.Dpx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline dissipation1d(::DP42, Uslice, n, i) = DP42Impl.D_diss(Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::DP42, Uslice, intl, intr, i) = DP42Impl.D_diss(Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::DP42, ϕ, inds, dir) = DP42Impl.zero_interpolation(ϕ, inds, dir)

# Λ-aware div1d overload for BDiv (outer-shell vs/vp/vq flux functions need
# the local Jacobian tensor, unlike vx/vy/vz's plain div1d used by Div).
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP42}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP42Impl.BDpp(v, Uslice, Λislice, Sslice, h, n, i)

# Centered{DP42}: same SBP tables (offsets/e_coeffs/H/Bα/...), forwarded
# generically in operators/abstract.jl; only grad1d/div1d differ, calling
# into DP42Impl's centered (Dc_4_2-based) stencil instead of Dmx/Dpx.
Base.@propagate_inbounds @inline grad1d(::Centered{DP42}, f, Uslice, h, n, i) = DP42Impl.Dcx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Centered{DP42}, f, Uslice, intl, intr, h, i) = DP42Impl.Dcx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP42}, v, Uslice, h, n, i) = DP42Impl.Dcx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP42}, v, Uslice, intl, intr, h, i) = DP42Impl.Dcx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP42}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP42Impl.BDcp(v, Uslice, Λislice, Sslice, h, n, i)
