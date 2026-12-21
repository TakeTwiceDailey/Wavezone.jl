module DP52Impl

using ..Wavezone: Data, stencil_id
using StaticArrays, LinearAlgebra, Parameters, Tensorial, RootSolvers


const OPERATOR_NAME = "D_5-2"

const stencil_width = 7 # maximum width of the stencil in the interior
const boundary_width = 4

const τSAT = one(Data.Number)

# Spectral radius properties (arXiv:2607.14403, Table I/II --
# see src/operators/dp21.jl's comment for the full scheme-type/CFL
# explanation). Wavezone uses scheme type (3), asymmetric dissipative.
# D5-2 (this operator): rho_max^(1,2,3) = (1.48, 1.58, 1.59) -- the paper
# states explicitly this "has the lowest max value of all operators for
# the asymmetric dissipative scheme" -- the BEST-conditioned operator in
# the entire family by this metric, roughly 3x better than its neighbor
# D4-2 (4.92) despite similar interior order. Table II's observed max
# stable timestep: ht/h=1.7 with ERK(17,3). This codebase's own tuned combo
# (test/test_convergence.jl's CONVERGENCE_COMBOS) uses CFL=0.3 with RK53 --
# don't reuse that CFL for a different operator without checking its own
# rho_max^(3) first (D2-1/D4-2 are much worse-conditioned).
const αmin = -Data.Number(1//2)
const αmax =  Data.Number(1//2)

const ϵdiss = one(Data.Number)



# ψu, vx, vy, vz, vs, vp, vq are defined once in src/physics.jl (shared by every operator).

@inline val(val) = @SVector Data.Number[val, 0, 0, 0, 0]

const q11 = val(-1//120)
const q12 = @SVector Data.Number[941//1440, 1, 7//12, 1//6, 1//48]
const q13 = @SVector Data.Number[-(47//360), -(1//4), -(7//12), -(5//12), -(1//12)]
const q14 = @SVector Data.Number[-(7//480), 0, 1//4, 1//4, 1//16]

const q21 = @SVector Data.Number[-(869//1440), -1, -(7//12), -(1//6), -(1//48)]
const q22 = val(-11//120)
const q23 = @SVector Data.Number[25//32, 0, 3//4, 5//6, 3//16]
const q24 = @SVector Data.Number[-(43//360), 0, -(2//3), -(2//3), -(1//6)]

const q31 = @SVector Data.Number[29//360, 1//4, 7//12, 5//12, 1//12]
const q32 = @SVector Data.Number[-(17//32), 0, -(3//4), -(5//6), -(3//16)]
const q33 = val(-29//120)
const q34 = @SVector Data.Number[1309//1440, 0, 5//12, 5//12, 5//48]

const q41 = @SVector Data.Number[1//32, 0, -(1//4), -(1//4), -(1//16)]
const q42 = @SVector Data.Number[-(11//360), 0, 2//3, 2//3, 1//6]
const q43 = @SVector Data.Number[-(661//1440), 0, -(5//12), -(5//12), -(5//48)]
const q44 = val(-13//40)

const Qpα = @SMatrix [
    q11        q12      q13      q14    val(0)     val(0)     val(0)      ;
    q22        q21      q23      q24    val(1//30) val(0)     val(0)      ;
    q33        q31      q32      q34    val(-1//4) val(1//30) val(0)      ;
    q44        q41      q42      q43    val(1)     val(-1//4) val(1//30)  ;
    val(-1//3) val(0) val(1//20) val(-1//2) val(1) val(-1//4) val(1//30)  ;
    q44        val(0) val(1//20) val(-1//2)  q34        q24        q14        ;
    q33        val(0) val(0)     val(1//20)  q43        q23        q13        ;
    q22        val(0) val(0)     val(0)      q42        q32        q12        ;
    q11        val(0) val(0)     val(0)      q41        q31        q21
]


const Qmα = -(@SMatrix [
    q11        q21        q31        q41        val(0)     val(0)     val(0)   ;
    q22        q12        q32        q42        val(0)     val(0)     val(0)   ;
    q33        q13        q23        q43       val(1//20)  val(0)     val(0)   ;
    q44        q14        q24        q34       val(-1//2)  val(1//20) val(0)   ;
    val(-1//3) val(1//30) val(-1//4) val(1)    val(-1//2)  val(1//20) val(0)   ;
    q44        val(1//30) val(-1//4) val(1)      q43        q42        q41     ;
    q33        val(0)     val(1//30) val(-1//4)  q34        q32        q31     ;
    q22        val(0)     val(0)     val(1//30)  q24        q23        q21     ;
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
] )/120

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

# Centered-scheme (Dc_xx) coefficients, used by Centered{DP52} (operators/abstract.jl).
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

Base.@propagate_inbounds @inline function Dc_5_2(f,Uslice,Λislice,Sslice,n::Int,k) # Fifth order accurate stencil in interior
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

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary (centered)
    return Dc_5_2(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λslice,h,n,pi)  # p-derivative on boundary
    return Dc_5_2(f,Bslice,Λslice,n,pi)/h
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
end # module DP52Impl

# --- AbstractSpatialOperator interface -------------------------------------

"""
    DP52()

Upwind SBP finite-difference operator: 5th order accurate in the interior,
2nd order at boundaries (arXiv:2607.14403, "D_5-2"). The
best-conditioned operator in the family (see the spectral-radius comment
above); this codebase's tuned default combo pairs it with `RK53` at
CFL=0.3. Wrap in `Asymmetric(DP52())` to use; see `DP52Dispersive` for the
dispersion-preserving variant.
"""
struct DP52 <: SpatialOperatorKernel end

operator_name(::DP52)    = "DP_5-2"
stencil_width(::DP52)    = @table DP52Impl.stencil_width
boundary_width(::DP52)   = @table DP52Impl.boundary_width
alpha_range(::DP52)      = (DP52Impl.αmin, DP52Impl.αmax)
tau_sat(::DP52)          = @table DP52Impl.τSAT
eps_diss(::DP52)         = @table DP52Impl.ϵdiss
offsets_table(::DP52)    = @table DP52Impl.offsets
e_coeffs_table(::DP52)   = @table DP52Impl.e_coeffs
H_table(::DP52)          = @table DP52Impl.H
Halpha_table(::DP52)     = @table DP52Impl.Hα
B_table(::DP52)         = @table DP52Impl.Bα
sat_zero_range_l(::DP52) = @table DP52Impl.SAT_zero_range_l
sat_zero_range_r(::DP52) = @table DP52Impl.SAT_zero_range_r
elext_table(::DP52)      = @table DP52Impl.elext
erext_table(::DP52)      = @table DP52Impl.erext

Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP52}, f, Uslice, h, n, i) = DP52Impl.Dmx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP52}, f, Uslice, intl, intr, h, i) = DP52Impl.Dmx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP52}, v, Uslice, h, n, i) = DP52Impl.Dpx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP52}, v, Uslice, intl, intr, h, i) = DP52Impl.Dpx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline dissipation1d(::DP52, Uslice, n, i) = DP52Impl.D_diss(Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::DP52, Uslice, intl, intr, i) = DP52Impl.D_diss(Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::DP52, ϕ, inds, dir) = DP52Impl.zero_interpolation(ϕ, inds, dir)

# Λ-aware div1d overload for BDiv (outer-shell vs/vp/vq flux functions need
# the local Jacobian tensor, unlike vx/vy/vz's plain div1d used by Div).
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP52}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP52Impl.BDpp(v, Uslice, Λislice, Sslice, h, n, i)

# Centered{DP52}: same SBP tables (offsets/e_coeffs/H/Bα/...), forwarded
# generically in operators/abstract.jl; only grad1d/div1d differ, calling
# into DP52Impl's centered (Dc_5_2-based) stencil instead of Dmx/Dpx.
Base.@propagate_inbounds @inline grad1d(::Centered{DP52}, f, Uslice, h, n, i) = DP52Impl.Dcx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Centered{DP52}, f, Uslice, intl, intr, h, i) = DP52Impl.Dcx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP52}, v, Uslice, h, n, i) = DP52Impl.Dcx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP52}, v, Uslice, intl, intr, h, i) = DP52Impl.Dcx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP52}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP52Impl.BDcp(v, Uslice, Λislice, Sslice, h, n, i)
