module DP21Impl

using ..Wavezone: Data, stencil_id
using StaticArrays, LinearAlgebra, Parameters


const stencil_width = 5 # maximum width of the stencil in the interior
const boundary_width = 2 

const OPERATOR_NAME = "D_2-1"

const τSAT = one(Data.Number)

# Spectral radius properties (arXiv:2607.14403, "Upwind
# embedded boundary SBP operators", Table I/II): rho_max^(i) is the
# maximum spectral radius over the WHOLE [alpha_min,alpha_max) range for
# scheme type (i): (1) centered upwind, (2) asymmetric upwind, (3)
# asymmetric dissipative. Wavezone uses (3) -- D+ for Div, D- for Grad (see
# operators/abstract.jl), plus an explicit Dissipation operator (eps_diss)
# -- so rho_max^(3) is the relevant bound: a SMALLER rho_max allows a
# LARGER stable timestep for a given RK scheme. For D2-1 (this operator):
#   rho_max^(1,2,3) = (2.70, 3.86, 5.55) -- BY FAR the worst in the entire
#   Dp-b family (every other operator's rho_max^(3) is <=2.80; D2-1's is
#   1.98x the next-worst, D4-2 at 4.92). Table II's own observed maximum
#   stable timestep confirms this directly: ht/h=0.7 with a 17-stage
#   ERK(17,3) scheme, versus 1.3-2.4 for every other operator in the
#   family, even ones with a much stronger stability region than the
#   low-storage RK schemes this codebase actually uses.
# IMPORTANT for a moving/curved excision boundary specifically: rho_max is
# the WORST-CASE value over the full alpha range. A static boundary sits at
# one fixed alpha and may never probe the worst case; a moving or curved
# boundary sweeps alpha through its entire range every time it crosses a
# grid line, and WILL eventually visit it. A CFL only validated for a
# static configuration (or copied from another operator, e.g. DP52-tuned
# CFL=0.3) is not guaranteed safe here -- D2-1 at CFL=0.3 has produced
# sporadic, catastrophic blow-ups under a moving boundary. Use a substantially more
# conservative CFL than DP52/DP84's for D2-1 under boundary motion; this
# codebase has no per-combo tuned value for D2-1 today
# (test/test_convergence.jl's CONVERGENCE_COMBOS doesn't include it).
const αmin =  zero(Data.Number)
const αmax =  one(Data.Number)

const ϵdiss = one(Data.Number)


# ψu, vx, vy, vz, vs, vp, vq are defined once in src/physics.jl (shared by every operator).

@inline val(val) = @SVector Data.Number[val, 0, 0]  

const q11 = val(-1//4)
const q12 = @SVector Data.Number[5//4, 1//2, 0] 

const q21 = @SVector Data.Number[-1//4, -1//2, 0] 
const q22 = val(-5//4)

# Organized strangely, center point is first, followed by sequential neighbors
# exploiting the fact that the order of adding the stencil doesn't matter

const Qpα = @SMatrix [ 
    q11        q12     val(-1//2)  val(0)      val(0)      ;
    q22        q21     val(2)      val(-1//2)  val(0)      ;
    val(-3//2) val(0)  val(0)      val(2)      val(-1//2)  ;
    q22        val(0)  val(0)      val(0)      q12         ;
    q11        val(0)  val(0)      val(0)      q21
] 

const Qmα = -(@SMatrix [ 
    q11        q21        val(0)      val(0)      val(0)      ;
    q22        q12        val(0)      val(0)      val(0)      ;
    val(-3//2) val(-1//2) val(2)      val(0)      val(0)      ;
    q22        val(0)     val(-1//2)  val(2)      q21         ;
    q11        val(0)     val(0)      val(-1//2)  q12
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
] )/4

const h11 = @SVector Data.Number[1//4, 1, 1//2] 
const h22 = @SVector Data.Number[5//4, 0, -1//2] 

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

# Centered-scheme (Dc_xx) coefficients, used by Centered{DP21} (operators/abstract.jl).
const Dc_coeffs = (Dp_coeffs .+ Dm_coeffs)./2

# stencil_id (3-method overload set) is defined once in src/operators/shared.jl (shared by every operator).

Base.@propagate_inbounds @inline function Dp_2_1(f,Uslice,n,k) # Second order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dp_2_1(f,Uslice,intl::Tuple,intr::Tuple,k) # Second order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtpα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dp_2_1(f,Uslice,Λislice,Sslice,n::Int,k) # Second order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice,Λislice,Sslice))
end

Base.@propagate_inbounds @inline function Dm_2_1(f,Uslice,n,k) # Second order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dm_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dm_2_1(f,Uslice,intl::Tuple,intr::Tuple,k) # Second order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtmα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_2_1(f,Uslice,n,k) # Second order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dc_2_1(f,Uslice,intl::Tuple,intr::Tuple,k) # Second order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtcα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_2_1(f,Uslice,Λslice,n::Int,k) # Second order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice,Λslice))
end

Base.@propagate_inbounds @inline function Dc_2_1(f,Uslice,Λislice,Sslice,n::Int,k) # centered, Λ-aware (BDiv)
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
    Dp_2_1(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dpx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dp_2_1(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,h,n,xi)  # x-derivative
    Dm_2_1(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dm_2_1(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,h,n,xi)  # x-derivative
    Dc_2_1(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,h,n,yi)  # y-derivative 
    Dc_2_1(f,Uy,n,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,h,n,zi)  # z-derivative
    Dc_2_1(f,Uz,n,zi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dc_2_1(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,intl,intr,h,yi)  # y-derivative
    Dc_2_1(f,Uy,intl,intr,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,intl,intr,h,zi)  # z-derivative
    Dc_2_1(f,Uz,intl,intr,zi)/h
end




Base.@propagate_inbounds @inline function BDpp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary
    return Dp_2_1(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λslice,h,n,pi)  # p-derivative on boundary
    return Dc_2_1(f,Bslice,Λslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary (centered)
    return Dc_2_1(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,Λslice,h,n,qi)  # q-derivative on boundary
    return Dc_2_1(f,Bslice,Λslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,h,n,pi)  # p-derivative on boundary
    return Dc_2_1(f,Bslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,h,n,qi)  # q-derivative on boundary
    return Dc_2_1(f,Bslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_2_1(f,Bslice,nr,ρi)/hρ
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,Λslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_2_1(f,Bslice,Λslice,nr,ρi)/hρ
end


Base.@propagate_inbounds @inline function zero_interpolation(ϕ,inds,dir)

    ϕ0 = ϕ[(inds)...]
    ϕ1 = ϕ[(inds.-dir)...]

    α = ϕ0 / (ϕ1 - ϕ0)

    return α

end

end # module DP21Impl

# --- AbstractSpatialOperator interface -------------------------------------

"""
    DP21()

Upwind SBP finite-difference operator: 2nd order accurate in the interior,
1st order at boundaries (arXiv:2607.14403, "D_2-1"). The
worst-conditioned operator in the family (see the spectral-radius comment
above) -- prefer a higher-order operator unless the minimal stencil width
is specifically needed. Wrap in `Asymmetric(DP21())` to use.
"""
struct DP21 <: SpatialOperatorKernel end

operator_name(::DP21)    = "DP_2-1"
stencil_width(::DP21)    = @table DP21Impl.stencil_width
boundary_width(::DP21)   = @table DP21Impl.boundary_width
alpha_range(::DP21)      = (DP21Impl.αmin, DP21Impl.αmax)
tau_sat(::DP21)          = @table DP21Impl.τSAT
eps_diss(::DP21)         = @table DP21Impl.ϵdiss
offsets_table(::DP21)    = @table DP21Impl.offsets
e_coeffs_table(::DP21)   = @table DP21Impl.e_coeffs
H_table(::DP21)          = @table DP21Impl.H
Halpha_table(::DP21)     = @table DP21Impl.Hα
B_table(::DP21)         = @table DP21Impl.Bα
sat_zero_range_l(::DP21) = @table DP21Impl.SAT_zero_range_l
sat_zero_range_r(::DP21) = @table DP21Impl.SAT_zero_range_r
elext_table(::DP21)      = @table DP21Impl.elext
erext_table(::DP21)      = @table DP21Impl.erext

Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP21}, f, Uslice, h, n, i) = DP21Impl.Dmx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP21}, f, Uslice, intl, intr, h, i) = DP21Impl.Dmx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP21}, v, Uslice, h, n, i) = DP21Impl.Dpx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP21}, v, Uslice, intl, intr, h, i) = DP21Impl.Dpx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline dissipation1d(::DP21, Uslice, n, i) = DP21Impl.D_diss(Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::DP21, Uslice, intl, intr, i) = DP21Impl.D_diss(Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::DP21, ϕ, inds, dir) = DP21Impl.zero_interpolation(ϕ, inds, dir)

# Λ-aware div1d overload for BDiv (outer-shell vs/vp/vq flux functions need
# the local Jacobian tensor, unlike vx/vy/vz's plain div1d used by Div).
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP21}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP21Impl.BDpp(v, Uslice, Λislice, Sslice, h, n, i)

# Centered{DP21}: same SBP tables (offsets/e_coeffs/H/Bα/...), forwarded
# generically in operators/abstract.jl; only grad1d/div1d differ, calling
# into DP21Impl's centered (Dc_2_1-based) stencil instead of Dmx/Dpx.
Base.@propagate_inbounds @inline grad1d(::Centered{DP21}, f, Uslice, h, n, i) = DP21Impl.Dcx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Centered{DP21}, f, Uslice, intl, intr, h, i) = DP21Impl.Dcx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP21}, v, Uslice, h, n, i) = DP21Impl.Dcx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP21}, v, Uslice, intl, intr, h, i) = DP21Impl.Dcx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP21}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP21Impl.BDcp(v, Uslice, Λislice, Sslice, h, n, i)
