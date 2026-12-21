module DP73Impl

using ..Wavezone: Data, stencil_id
using StaticArrays, LinearAlgebra, Parameters, RootSolvers

# ψu, vx, vy, vz, vs, vp, vq are defined once in src/physics.jl (shared by every operator).

const OPERATOR_NAME = "D_7-3"

# stencil_width is the width of the widest boundary-closure stencil row,
# used uniformly for interior points too (a narrower interior-only stencil
# was never implemented, since a variable-width slice would complicate GPU
# memory access patterns). Loading less data for interior points remains a
# potential future performance optimization.
const stencil_width = 10 # maximum width of the stencil
const boundary_width = 6
 
# Spectral radius properties (arXiv:2607.14403, Table I/II --
# see src/operators/dp21.jl's comment for the full scheme-type/CFL
# explanation). Wavezone uses scheme type (3), asymmetric dissipative.
# D7-3 (this operator): rho_max^(1,2,3) = (1.66, 1.69, 1.75) -- one of the
# better-conditioned operators in the family (2nd best rho_max^(3) after
# D5-2's 1.59), consistent with the paper's general note that odd interior
# order operators tend to cluster at better, more consistent values across
# scheme types than their even-order neighbors. Table II's own observed
# max stable timestep: ht/h=1.6 with ERK(17,3). This codebase's own
# tuned combo (test/test_convergence.jl's CONVERGENCE_COMBOS) pairs
# DP73 with RK184 at CFL<=0.8 -- a different RK scheme/CFL than the
# paper's ERK(17,3) number above, so prefer the codebase's own value for
# actual runs.
const αmin = -Data.Number(3//5)
const αmax =  Data.Number(2//5)

const τSAT = one(Data.Number)

const ϵdiss = one(Data.Number)


const offsets = @SMatrix [
     1   2   3   4   5   6   7   8   9  ; 
    -1   1   2   3   4   5   6   7   8  ;
    -2  -1   1   2   3   4   5   6   7  ;
    -3  -2  -1   1   2   3   4   5   6  ;
    -4  -3  -2  -1   1   2   3   4   5  ;
    -5  -4  -3  -2  -1   1   2   3   4  ;
    -4  -3  -2  -1   1   2   3   4   5  ;  
    -4  -3  -2  -1   1   2   3   4   5  ; 
    -5  -4  -3  -2  -1   1   2   3   4  ;
    -6  -5  -4  -3  -2  -1   1   2   3  ; 
    -7  -6  -5  -4  -3  -2  -1   1   2  ;
    -8  -7  -6  -5  -4  -3  -2  -1   1  ;
    -9  -8  -7  -6  -5  -4  -3  -2  -1  
] 

@inline val(val) = @SVector Data.Number[val, 0, 0, 0, 0, 0, 0]  

const q11 = val(-(7615//7909776))
const q12 = (@SVector Data.Number[4650031909//7118798400, 33607//22420, 15451651//9416400, 228092//211869, 247831//594720, 1208083//14124600, 86071//12106800])
const q13 = (@SVector Data.Number[-(1072488187//14237596800), -(16723//22420), -(21904609//9416400), -(8594933//3389904), -(1484983//1189440), -(8134499//28249200), -(615703//24213600)])
const q14 = (@SVector Data.Number[-(82087909//790977600), 2699//16815, 1075493//784700, 529981//282492, 70919//66080, 658793//2354100, 36829//1345200])
const q15 = (@SVector Data.Number[141630343//14237596800, 23//5605, -(482299//9416400), -(543911//3389904), -(192293//1189440), -(1778429//28249200), -(200933//24213600)])
const q16 = (@SVector Data.Number[8602921//508485600, -(23//22420), -(1262459//9416400), -(146977//847476), -(5933//74340), -(204377//14124600), -(4607//6053400)])

const q21 = (@SVector Data.Number[-(241826311//374673600), -(33607//22420), -(15451651//9416400), -(228092//211869), -(247831//594720), -(1208083//14124600), -(86071//12106800)])
const q22 = val(-(721331//39548880))
const q23 = (@SVector Data.Number[78227477//158195520, -(23//2242), 939327//313880, 297719//62776, 105611//39648, 40963//62776, 16013//269040])
const q24 = (@SVector Data.Number[591230257//2847519360, 23//1121, -(361189//117705), -(8221979//1694952), -(710195//237888), -(462689//564984), -(402713//4842720)])
const q25 = (@SVector Data.Number[311209//33899040, -(69//4484), 71531//627760, 280111//564984, 685//1239, 105757//470820, 1526//50445]) 
const q26 = (@SVector Data.Number[-(226084339//4745865600), 23//5605, 138479//392350, 248077//564984, 24523//132160, 128641//4708200, 4019//8071200]) 

const q31 = (@SVector Data.Number[903972187//14237596800, 16723//22420, 21904609//9416400, 8594933//3389904, 1484983//1189440, 8134499//28249200, 615703//24213600]) 
const q32 = (@SVector Data.Number[-(4496059//10546368), 23//2242, -(939327//313880), -(297719//62776), -(105611//39648), -(40963//62776), -(16013//269040)]) 
const q33 = val(-(1597021//19774440)) 
const q34 = (@SVector Data.Number[62284729//101697120, -(23//1121), 856231//470820, 5161649//1694952, 121897//59472, 1748461//2824920, 41231//605340]) 
const q35 = (@SVector Data.Number[-(214460053//949173120), 23//1121, -(29983//627760), -(587407//1129968), -(17603//26432), -(107053//376656), -(63241//1614240)]) 
const q36 = (@SVector Data.Number[152383073//2372932800, -(69//11210), -(163879//1569400), -(19309//282492), 6257//198240, 17567//588525, 20807//4035600])

const q41 = (@SVector Data.Number[9835101//87886400, -(2699//16815), -(1075493//784700), -(529981//282492), -(70919//66080), -(658793//2354100), -(36829//1345200)]) 
const q42 = (@SVector Data.Number[-(771804241//2847519360), -(23//1121), 361189//117705, 8221979//1694952, 710195//237888, 462689//564984, 402713//4842720]) 
const q43 = (@SVector Data.Number[-(8369477//20339424), 23//1121, -(856231//470820), -(5161649//1694952), -(121897//59472), -(1748461//2824920), -(41231//605340)]) 
const q44 = val(-(3355549//19774440)) 
const q45 = (@SVector Data.Number[1291060493//1423759680, -(23//2242), 133853//470820, 1038889//1694952, 60773//118944, 101869//564984, 54437//2421360]) 
const q46 = (@SVector Data.Number[-(3217716907//14237596800), 23//5605, -(243484//588525), -(1060579//1694952), -(444223//1189440), -(1418887//14124600), -(245773//24213600)]) 

const q51 = (@SVector Data.Number[-(173076343//14237596800), -(23//5605), 482299//9416400, 543911//3389904, 192293//1189440, 1778429//28249200, 200933//24213600]) 
const q52 = (@SVector Data.Number[136555//6779808, 69//4484, -(71531//627760), -(280111//564984), -(685//1239), -(105757//470820), -(1526//50445)]) 
const q53 = (@SVector Data.Number[83418997//949173120, -(23//1121), 29983//627760, 587407//1129968, 17603//26432, 107053//376656, 63241//1614240]) 
const q54 = (@SVector Data.Number[-(818716589//1423759680), 23//2242, -(133853//470820), -(1038889//1694952), -(60773//118944), -(101869//564984), -(54437//2421360)]) 
const q55 = val(-(9150209//39548880)) 
const q56 = (@SVector Data.Number[2256678343//2372932800, -(23//22420), 939327//3138800, 20171//47082, 46817//198240, 90637//1569400, 21217//4035600])

const q61 = (@SVector Data.Number[-(8566921//508485600), 23//22420, 1262459//9416400, 146977//847476, 5933//74340, 204377//14124600, 4607//6053400]) 
const q62 = (@SVector Data.Number[10553521//249782400, -(23//5605), -(138479//392350), -(248077//564984), -(24523//132160), -(128641//4708200), -(4019//8071200)]) 
const q63 = (@SVector Data.Number[-(35130113//2372932800), 69//11210, 163879//1569400, 19309//282492, -(6257//198240), -(17567//588525), -(20807//4035600)]) 
const q64 = (@SVector Data.Number[540326347//14237596800, -(23//5605), 243484//588525, 1060579//1694952, 444223//1189440, 1418887//14124600, 245773//24213600]) 
const q65 = (@SVector Data.Number[-(1326688423//2372932800), 23//22420, -(939327//3138800), -(20171//47082), -(46817//198240), -(90637//1569400), -(21217//4035600)]) 
const q66 = val(-(1969381//7909776)) 

const Qpα = @SMatrix [
  q11   q12  q13  q14  q15  q16   val(0)       val(0)       val(0)       val(0)         ; 
  q22   q21  q23  q24  q25  q26   val(0)       val(0)       val(0)       val(0)         ;
  q33   q31  q32  q34  q35  q36   val(-1//140) val(0)       val(0)       val(0)         ;
  q44   q41  q42  q43  q45  q46   val(1//15)   val(-1//140) val(0)       val(0)         ;
  q55   q51  q52  q53  q54  q56   val(-3//10)  val(1//15)   val(-1//140) val(0)         ;  
  q66   q61  q62  q63  q64  q65   val(1)       val(-3//10)  val(1//15)   val(-1//140)   ;
  val(-1//4) val(0) val(-1//105) val(1//10)  val(-3//5)  val(1)  val(-3//10)  val(1//15) val(-1//140) val(0)  ;
  q66   val(0)  val(-1//105) val(1//10)   val(-3//5)   q56  q46  q36  q26  q16          ;
  q55   val(0)  val(0)       val(-1//105) val(1//10)   q65  q45  q35  q25  q15          ;
  q44   val(0)  val(0)       val(0)       val(-1//105) q64  q54  q34  q24  q14          ;
  q33   val(0)  val(0)       val(0)       val(0)       q63  q53  q43  q23  q13          ;
  q22   val(0)  val(0)       val(0)       val(0)       q62  q52  q42  q32  q12          ;
  q11   val(0)  val(0)       val(0)       val(0)       q61  q51  q41  q31  q21
]   

const Qmα = -(@SMatrix [
  q11   q21  q31  q41  q51  q61   val(0)       val(0)       val(0)      val(0)      ;
  q22   q12  q32  q42  q52  q62   val(0)       val(0)       val(0)      val(0)      ;
  q33   q13  q23  q43  q53  q63   val(0)       val(0)       val(0)      val(0)      ;
  q44   q14  q24  q34  q54  q64   val(-1//105) val(0)       val(0)      val(0)      ;
  q55   q15  q25  q35  q45  q65   val(1//10)   val(-1//105) val(0)      val(0)      ;  
  q66   q16  q26  q36  q46  q56   val(-3//5)   val(1//10)   val(-1//105)   val(0)      ;
  val(-1//4) val(-1//140) val(1//15) val(-3//10)  val(1)  val(-3//5) val(1//10) val(-1//105) val(0) val(0) ;
  q66   val(-1//140) val(1//15)  val(-3//10)  val(1)   q65  q64  q63  q62  q61     ;
  q55   val(0)      val(-1//140) val(1//15)  val(-3//10)  q56  q54  q53  q52  q51     ;
  q44   val(0)      val(0)      val(-1//140) val(1//15)  q46  q45  q43  q42  q41     ;
  q33   val(0)      val(0)      val(0)      val(-1//140) q36  q35  q34  q32  q31     ;
  q22   val(0)      val(0)      val(0)      val(0)      q26  q25  q24  q23  q21     ;
  q11   val(0)      val(0)      val(0)      val(0)      q16  q15  q14  q13  q12
])   

const S_coeffs = (@SMatrix Data.Number[
-38075 153700 -234050 160700 -43675 1400 0 0 0 0;
-721331 153700 1348324 -1253986 579824 -106531 0 0 0 0;
-3194042 -234050 1348324 3973928 -2730022 977108 -141246 0 0 0;
-6711098 160700 -1253986 3973928 6560332 -3718598 1129968 -141246 0 0;
-9150209 -43675 579824 -2730022 6560332 7749916 -3954888 1129968 -141246 0;
-9846905 1400 -106531 977108 -3718598 7749916 7909776 -3954888 1129968 -141246;
-9887220 -141246 1129968 -3954888 7909776 7909776 -3954888 1129968 -141246 0;
-9846905 -141246 1129968 -3954888 7909776 7749916 -3718598 977108 -106531 1400;
-9150209 0 -141246 1129968 -3954888 7749916 6560332 -2730022 579824 -43675;
-6711098 0 0 -141246 1129968 -3718598 6560332 3973928 -1253986 160700;
-3194042 0 0 0 -141246 977108 -2730022 3973928 1348324 -234050;
-721331 0 0 0 0 -106531 579824 -1253986 1348324 153700;
-38075 0 0 0 0 1400 -43675 160700 -234050 153700
] )/39548880

const h11 = @SVector Data.Number[19087//60480, 1, 137//120, 5//8, 17//96, 1//40, 1//720] 
const h22 = @SVector Data.Number[84199//60480, 0, -(5//2), -(77//36), -(71//96), -(7//60), -(1//144)] 
const h33 = @SVector Data.Number[18869//30240, 0, 5//2, 107//36, 59//48, 13//60, 1//72]
const h44 = @SVector Data.Number[37621//30240, 0, -(5//3), -(13//6), -(49//48), -(1//5), -(1//72)]
const h55 = @SVector Data.Number[55031//60480, 0, 5//8, 61//72, 41//96, 11//120, 1//144]
const h66 = @SVector Data.Number[61343//60480, 0, -(1//10), -(5//36), -(7//96), -(1//60), -(1//720)]

const Hα  = @SVector [h11,h22,h33,h44,h55,h66,val(1),h66,h55,h44,h33,h22,h11] 

const H = map(c->evalpoly(0,c),Hα)

const el1 = @SVector Data.Number[1, 11//6, 1, 1//6, 0, 0, 0]   
const el2 = @SVector Data.Number[0, -3, -(5//2), -(1//2),0,0,0]    
const el3 = @SVector Data.Number[0, 3//2, 2, 1//2,0,0,0] 
const el4 = @SVector Data.Number[0, -(1//3), -(1//2), -(1//6),0,0,0]  

const SAT_zero_range_l = 5:13
const SAT_zero_range_r = 1:9

const e_coeffs = @SMatrix [ 
     el1     el2    el3      el4      val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     el2     el1    el3      el4      val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     el3     el1    el2      el4      val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     el4     el1    el2      el3      val(0)   val(0)     val(0)   val(0)     val(0)  val(0); 
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0); 
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0);  
     el4     val(0) val(0)   val(0)     val(0)     val(0)   val(0)     el3    el2      el1   ;
     el3     val(0) val(0)   val(0)     val(0)     val(0)   val(0)     el4    el2      el1   ;
     el2     val(0) val(0)   val(0)     val(0)     val(0)   val(0)     el4    el3      el1   ;
     el1     val(0) val(0)   val(0)     val(0)     val(0)   val(0)     el4    el3      el2   
] 

const elext = @SVector Data.Number[0,3,-3,1,0,0,0,0,0,0]
const erext = @SVector Data.Number[0,0,0,0,0,0,0,1,-3,3]

const B11 = @SVector Data.Number[-1, -(11//3), -(193//36), -4, -(29//18), -(1//3), -(1//36)]
const B12 = @SVector Data.Number[0, 3, 8, 97//12, 47//12, 11//12, 1//12] 
const B13 = @SVector Data.Number[0, -(3//2), -(19//4), -(17//3), -(19//6), -(5//6), -(1//12)]
const B14 = @SVector Data.Number[0, 1//3, 10//9, 17//12, 31//36, 1//4, 1//36]

const B22 = @SVector Data.Number[0, 0, -9, -15, -(37//4), -(5//2), -(1//4)]
const B23 = @SVector Data.Number[0, 0, 9//2, 39//4, 29//4, 9//4, 1//4]
const B24 = @SVector Data.Number[0, 0, -1, -(7//3), -(23//12), -(2//3), -(1//12)]

const B33 = @SVector Data.Number[0, 0, -(9//4), -6, -(11//2), -2, -(1//4)]
const B34 = @SVector Data.Number[0, 0, 1//2, 17//12, 17//12, 7//12, 1//12]

const B44 = @SVector Data.Number[0, 0, -(1//9), -(1//3), -(13//36), -(1//6), -(1//36)]

const Bα = @SMatrix [ 
     B11     B12    B13      B14      val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     B22     B12    B23      B24      val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     B33     B13    B23      B34      val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     B44     B14    B24      B34      val(0)   val(0)     val(0)   val(0)     val(0)  val(0); 
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0); 
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0);  
    -B44     val(0) val(0)   val(0)     val(0)     val(0)   val(0)     -B34    -B24      -B14   ;
    -B33     val(0) val(0)   val(0)     val(0)     val(0)   val(0)     -B34    -B23      -B13   ;
    -B22     val(0) val(0)   val(0)     val(0)     val(0)   val(0)     -B24    -B23      -B12   ;
    -B11     val(0) val(0)   val(0)     val(0)     val(0)   val(0)     -B14    -B13      -B12   
] 

const Qtpα = Qpα .+ Bα./2
const Qtmα = Qmα .+ Bα./2
const Qtcα = (Qtpα .+ Qtmα)./2

const Qtp = map(c -> evalpoly(zero(Data.Number), c), Qtpα)
const Qtm = map(c -> evalpoly(zero(Data.Number), c), Qtmα)

const Dp_coeffs = inv(Diagonal(H))*Qtp
const Dm_coeffs = inv(Diagonal(H))*Qtm

# Centered-scheme (Dc_xx) coefficients, used by Centered{DP73} (operators/abstract.jl).
const Dc_coeffs = (Dp_coeffs .+ Dm_coeffs)./2

# stencil_id (3-method overload set) is defined once in src/operators/shared.jl (shared by every operator).

Base.@propagate_inbounds @inline function Dp_7_3(f,Uslice,n,k) # Seventh order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dp_7_3(f,Uslice,intl::Tuple,intr::Tuple,k) # Seventh order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtpα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dp_7_3(f,Uslice,Λislice,Sslice,n::Int,k) # Seventh order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dp_coeffs[sid,:] .* f.(Uslice,Λislice,Sslice))
end

Base.@propagate_inbounds @inline function Dm_7_3(f,Uslice,n,k) # Seventh order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dm_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dm_7_3(f,Uslice,intl::Tuple,intr::Tuple,k) # Seventh order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtmα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_7_3(f,Uslice,n,k) # Seventh order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice))
end

Base.@propagate_inbounds @inline function Dc_7_3(f,Uslice,intl::Tuple,intr::Tuple,k) # Seventh order accurate stencil in interior
    sid, α = stencil_id(k, intl[2],intr[2], boundary_width, intl[1], intr[1]) 
    coeffs = map(c -> evalpoly(α, c), Qtcα[sid,:])
    Hii = evalpoly(α,Hα[sid])
    sum(coeffs .* f.(Uslice))/Hii
end

Base.@propagate_inbounds @inline function Dc_7_3(f,Uslice,Λslice,n::Int,k) # Seventh order accurate stencil in interior
    sid = stencil_id(k, n, boundary_width)
    sum(Dc_coeffs[sid,:] .* f.(Uslice,Λslice))
end

Base.@propagate_inbounds @inline function Dc_7_3(f,Uslice,Λislice,Sslice,n::Int,k) # centered, Λ-aware (BDiv)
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
    Dp_7_3(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dpx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dp_7_3(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,h,n,xi)  # x-derivative
    Dm_7_3(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dmx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dm_7_3(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,h,n,xi)  # x-derivative
    Dc_7_3(f,Ux,n,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,h,n,yi)  # y-derivative
    Dc_7_3(f,Uy,n,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,h,n,zi)  # z-derivative
    Dc_7_3(f,Uz,n,zi)/h
end

Base.@propagate_inbounds @inline function Dcx(f,Ux,intl,intr,h,xi)  # x-derivative
    Dc_7_3(f,Ux,intl,intr,xi)/h
end

Base.@propagate_inbounds @inline function Dcy(f,Uy,intl,intr,h,yi)  # y-derivative
    Dc_7_3(f,Uy,intl,intr,yi)/h
end

Base.@propagate_inbounds @inline function Dcz(f,Uz,intl,intr,h,zi)  # z-derivative
    Dc_7_3(f,Uz,intl,intr,zi)/h
end



Base.@propagate_inbounds @inline function BDpp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary
    return Dp_7_3(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λslice,h,n,pi)  # p-derivative on boundary
    return Dc_7_3(f,Bslice,Λslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,Λislice,Sslice,h,n,pi)  # p-derivative on boundary (centered)
    return Dc_7_3(f,Bslice,Λislice,Sslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,Λslice,h,n,qi)  # q-derivative on boundary
    return Dc_7_3(f,Bslice,Λslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcp(f,Bslice,h,n,pi)  # p-derivative on boundary
    return Dc_7_3(f,Bslice,n,pi)/h
end

Base.@propagate_inbounds @inline function BDcq(f,Bslice,h,n,qi)  # q-derivative on boundary
    return Dc_7_3(f,Bslice,n,qi)/h
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_7_3(f,Bslice,nr,ρi)/hρ
end

Base.@propagate_inbounds @inline function BDcs(f,Bslice,Λslice,hρ,nr,ρi)  # s-derivative on boundary
    return Dc_7_3(f,Bslice,Λslice,nr,ρi)/hρ
end


Base.@propagate_inbounds @inline function zero_interpolation(ϕ,inds,dir)

    ϕ0 = ϕ[(inds)...]
    ϕ1 = ϕ[(inds .- dir)...]
    ϕ2 = ϕ[(inds .- (2 .*dir))...]
    ϕ3 = ϕ[(inds .- (3 .*dir))...]

    f(α) = ϕ0*((1+α)*(2+α)*(3+α))/6 - ϕ1*(α*(2+α)*(3+α))/2 + ϕ2*(α*(1+α)*(3+α))/2 - ϕ3*(α*(1+α)*(2+α))/6 
            #ϕ0*(11/6+2α+α^2/2) - ϕ1*(3+5*α+3α^2/2) + ϕ2*(3+8α+3α^2)/2 - ϕ3*(2+6*α+3*α^2)/6)

    #@assert sign(f(-1)) ≠ sign(f(0))

    sol = find_zero(f, BrentsMethod(-one(Data.Number), zero(Data.Number)), CompactSolution())

    return sol.root
    
end

end # module DP73Impl

# --- AbstractSpatialOperator interface -------------------------------------

"""
    DP73()

Upwind SBP finite-difference operator: 7th order accurate in the interior,
3rd order at boundaries (arXiv:2607.14403, "D_7-3"). One of
the better-conditioned operators in the family (see the spectral-radius
comment above); this codebase's tuned combo pairs it with `RK184` at
CFL<=0.8. Wrap in `Asymmetric(DP73())` to use; see `DP73Dispersive` for the
dispersion-preserving variant.
"""
struct DP73 <: SpatialOperatorKernel end

operator_name(::DP73)    = "DP_7-3"
stencil_width(::DP73)    = @table DP73Impl.stencil_width
boundary_width(::DP73)   = @table DP73Impl.boundary_width
alpha_range(::DP73)      = (DP73Impl.αmin, DP73Impl.αmax)
tau_sat(::DP73)          = @table DP73Impl.τSAT
eps_diss(::DP73)         = @table DP73Impl.ϵdiss
offsets_table(::DP73)    = @table DP73Impl.offsets
e_coeffs_table(::DP73)   = @table DP73Impl.e_coeffs
H_table(::DP73)          = @table DP73Impl.H
Halpha_table(::DP73)     = @table DP73Impl.Hα
B_table(::DP73)         = @table DP73Impl.Bα
sat_zero_range_l(::DP73) = @table DP73Impl.SAT_zero_range_l
sat_zero_range_r(::DP73) = @table DP73Impl.SAT_zero_range_r
elext_table(::DP73)      = @table DP73Impl.elext
erext_table(::DP73)      = @table DP73Impl.erext

Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP73}, f, Uslice, h, n, i) = DP73Impl.Dmx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP73}, f, Uslice, intl, intr, h, i) = DP73Impl.Dmx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP73}, v, Uslice, h, n, i) = DP73Impl.Dpx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP73}, v, Uslice, intl, intr, h, i) = DP73Impl.Dpx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline dissipation1d(::DP73, Uslice, n, i) = DP73Impl.D_diss(Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::DP73, Uslice, intl, intr, i) = DP73Impl.D_diss(Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::DP73, ϕ, inds, dir) = DP73Impl.zero_interpolation(ϕ, inds, dir)

# Λ-aware div1d overload for BDiv (outer-shell vs/vp/vq flux functions need
# the local Jacobian tensor, unlike vx/vy/vz's plain div1d used by Div).
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP73}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP73Impl.BDpp(v, Uslice, Λislice, Sslice, h, n, i)

# Centered{DP73}: same SBP tables (offsets/e_coeffs/H/Bα/...), forwarded
# generically in operators/abstract.jl; only grad1d/div1d differ, calling
# into DP73Impl's centered (Dc_7_3-based) stencil instead of Dmx/Dpx.
Base.@propagate_inbounds @inline grad1d(::Centered{DP73}, f, Uslice, h, n, i) = DP73Impl.Dcx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Centered{DP73}, f, Uslice, intl, intr, h, i) = DP73Impl.Dcx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP73}, v, Uslice, h, n, i) = DP73Impl.Dcx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP73}, v, Uslice, intl, intr, h, i) = DP73Impl.Dcx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP73}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP73Impl.BDcp(v, Uslice, Λislice, Sslice, h, n, i)
