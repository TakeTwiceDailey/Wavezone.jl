module DP73DispImpl

using ..Wavezone: Data, stencil_id
using StaticArrays, LinearAlgebra, Parameters, RootSolvers

# ψu, vx, vy, vz, vs, vp, vq are defined once in src/physics.jl (shared by every operator).

const OPERATOR_NAME = "D_7-3_disp"

const stencil_width = 11 # maximum width of the stencil in the interior 
const boundary_width = 6 
 
# Spectral radius properties (arXiv:2607.14403, Table I/II,
# DRP block -- see src/operators/dp21.jl's comment for the full
# scheme-type/CFL explanation; this is the dispersion-relation-preserving
# variant of D7-3, using [16]'s wider, dispersion-optimized interior
# stencil rather than the minimal-width one). Wavezone uses scheme type (3),
# asymmetric dissipative. DRP-D7-3 (this operator): rho_max^(1,2,3) =
# (1.93, 2.80, 3.80) -- worse than plain D7-3's rho_max^(3)=1.75, over 2x
# worse. Table II's observed max stable timestep: ht/h=0.6 with
# ERK(17,3), tied with DRP-D5-2 as the most CFL-restrictive DRP operator
# and among the smallest in the whole codebase (only plain D2-1's 0.7 is
# comparable).
const αmin = -Data.Number(3//5)
const αmax =  Data.Number(2//5)

const τSAT = one(Data.Number)

const ϵdiss = one(Data.Number)


const offsets = @SMatrix [
     1   2   3   4   5   6   7   8   9  10 ; 
    -1   1   2   3   4   5   6   7   8  9  ;
    -2  -1   1   2   3   4   5   6   7  8  ;
    -3  -2  -1   1   2   3   4   5   6  7  ;
    -4  -3  -2  -1   1   2   3   4   5  6  ;
    -5  -4  -3  -2  -1   1   2   3   4  5  ;

    -5 -4  -3  -2  -1   1   2   3   4   5  ;  

    -5 -4  -3  -2  -1   1   2   3   4   5  ; 
    -6 -5  -4  -3  -2  -1   1   2   3   4  ;
    -7 -6  -5  -4  -3  -2  -1   1   2   3  ;
    -8 -7  -6  -5  -4  -3  -2  -1   1   2  ;
    -9 -8  -7  -6  -5  -4  -3  -2  -1   1  ;
    -10 -9  -8  -7  -6  -5  -4  -3  -2  -1  
] 

@inline val(val) = @SVector Data.Number[val, 0, 0, 0, 0, 0, 0]  

const q11 = val(-(4708363//1845614400))
const q12 = (@SVector Data.Number[16460427959//24915794400, 33607//22420, 15451651//9416400, 228092//211869, 247831//594720, 1208083//14124600, 86071//12106800])
const q13 = (@SVector Data.Number[-(8889451729//99663177600), -(16723//22420), -(21904609//9416400), -(8594933//3389904), -(1484983//1189440), -(8134499//28249200), -(615703//24213600)])
const q14 = (@SVector Data.Number[-(503418773//5536843200), 2699//16815, 1075493//784700, 529981//282492, 70919//66080, 658793//2354100, 36829//1345200]) 
const q15 = (@SVector Data.Number[400890991//99663177600, 23//5605, -(482299//9416400), -(543911//3389904), -(192293//1189440), -(1778429//28249200), -(200933//24213600)]) 
const q16 = (@SVector Data.Number[18308441//1016971200, -(23//22420), -(1262459//9416400), -(146977//847476), -(5933//74340), -(204377//14124600), -(4607//6053400)]) 

const q21 = (@SVector Data.Number[-(15921345437//24915794400), -(33607//22420), -(15451651//9416400), -(228092//211869), -(247831//594720), -(1208083//14124600), -(86071//12106800)]) 
const q22 = val(-(291764759//5536843200)) 
const q23 = (@SVector Data.Number[3156854639//5536843200, -(23//2242), 939327//313880, 297719//62776, 105611//39648, 40963//62776, 16013//269040]) 
const q24 = (@SVector Data.Number[12064542887//99663177600, 23//1121, -(361189//117705), -(8221979//1694952), -(710195//237888), -(462689//564984), -(402713//4842720)]) 
const q25 = (@SVector Data.Number[149855371//2372932800, -(69//4484), 71531//627760, 280111//564984, 685//1239, 105757//470820, 1526//50445]) 
const q26 = (@SVector Data.Number[-(430193411//6644211840), 23//5605, 138479//392350, 248077//564984, 24523//132160, 128641//4708200, 4019//8071200]) 

const q31 = (@SVector Data.Number[5349163417//99663177600, 16723//22420, 21904609//9416400, 8594933//3389904, 1484983//1189440, 8134499//28249200, 615703//24213600]) 
const q32 = (@SVector Data.Number[-(2009131249//5536843200), 23//2242, -(939327//313880), -(297719//62776), -(105611//39648), -(40963//62776), -(16013//269040)]) 
const q33 = val(-(173585357//692105400)) 
const q34 = (@SVector Data.Number[1524559651//1779699600, -(23//1121), 856231//470820, 5161649//1694952, 121897//59472, 1748461//2824920, 41231//605340]) 
const q35 = (@SVector Data.Number[-(14201969723//33221059200), 23//1121, -(29983//627760), -(587407//1129968), -(17603//26432), -(107053//376656), -(63241//1614240)]) 
const q36 = (@SVector Data.Number[2636445509//16610529600, -(69//11210), -(163879//1569400), -(19309//282492), 6257//198240, 17567//588525, 20807//4035600]) 

const q41 = (@SVector Data.Number[657191909//5536843200, -(2699//16815), -(1075493//784700), -(529981//282492), -(70919//66080), -(658793//2354100), -(36829//1345200)]) 
const q42 = (@SVector Data.Number[-(32791915487//99663177600), -(23//1121), 361189//117705, 8221979//1694952, 710195//237888, 462689//564984, 402713//4842720]) 
const q43 = (@SVector Data.Number[-(749330591//3559399200), 23//1121, -(856231//470820), -(5161649//1694952), -(121897//59472), -(1748461//2824920), -(41231//605340)]) 
const q44 = val(-(62743241//115350900))
const q45 = (@SVector Data.Number[13138299371//9966317760, -(23//2242), 133853//470820, 1038889//1694952, 60773//118944, 101869//564984, 54437//2421360]) 
const q46 = (@SVector Data.Number[-(49785081097//99663177600), 23//5605, -(243484//588525), -(1060579//1694952), -(444223//1189440), -(1418887//14124600), -(245773//24213600)]) 

const q51 = (@SVector Data.Number[-(73613857//5245430400), -(23//5605), 482299//9416400, 543911//3389904, 192293//1189440, 1778429//28249200, 200933//24213600])
const q52 = (@SVector Data.Number[15729347//338990400, 69//4484, -(71531//627760), -(280111//564984), -(685//1239), -(105757//470820), -(1526//50445)]) 
const q53 = (@SVector Data.Number[-(1438309261//33221059200), -(23//1121), 29983//627760, 587407//1129968, 17603//26432, 107053//376656, 63241//1614240]) 
const q54 = (@SVector Data.Number[-(11881989037//49831588800), 23//2242, -(133853//470820), -(1038889//1694952), -(60773//118944), -(101869//564984), -(54437//2421360)])
const q55 = val(-(819289537//1107368640)) 
const q56 = (@SVector Data.Number[5941550653//4152632400, -(23//22420), 939327//3138800, 20171//47082, 46817//198240, 90637//1569400, 21217//4035600]) 

const q61 = (@SVector Data.Number[-(119422139//7118798400), 23//22420, 1262459//9416400, 146977//847476, 5933//74340, 204377//14124600, 4607//6053400]) 
const q62 = (@SVector Data.Number[1247301259//33221059200, -(23//5605), -(138479//392350), -(248077//564984), -(24523//132160), -(128641//4708200), -(4019//8071200)]) 
const q63 = (@SVector Data.Number[494316961//16610529600, 69//11210, 163879//1569400, 19309//282492, -(6257//198240), -(17567//588525), -(20807//4035600)]) 
const q64 = (@SVector Data.Number[-(146470897//1049086080), -(23//5605), 243484//588525, 1060579//1694952, 444223//1189440, 1418887//14124600, 245773//24213600]) 
const q65 = (@SVector Data.Number[-(1378424783//8305264800), 23//22420, -(939327//3138800), -(20171//47082), -(46817//198240), -(90637//1569400), -(21217//4035600)]) 
const q66 = val(-(4378945747//5536843200)) 


const Qpα = @SMatrix [
  q11   q12  q13  q14  q15  q16   val(0)           val(0)           val(0)          val(0)           val(0)     ;
  q22   q21  q23  q24  q25  q26   val(737//352800)  val(0)           val(0)          val(0)           val(0)     ;
  q33   q31  q32  q34  q35  q36   val(-587//19600)  val(737//352800)  val(0)          val(0)           val(0)     ;
  q44   q41  q42  q43  q45  q46   val(5113//29400)  val(-587//19600)  val(737//352800) val(0)           val(0)     ;
  q55   q51  q52  q53  q54  q56   val(-617//1050)   val(5113//29400)  val(-587//19600) val(737//352800)  val(0)     ;  
  q66   q61  q62  q63  q64  q65   val(119//80)       val(-617//1050)   val(5113//29400) val(-587//19600) val(737//352800) ;
  val(-1111//1400) val(0) val(-43//7056) val(4859//117600)  val(-107//1225)  val(-841//4200) val(119//80) val(-617//1050) val(5113//29400) val(-587//19600) val(737//352800) ;
  q66   val(0)  val(-43//7056) val(4859//117600)  val(-107//1225)   val(-841//4200)   q56  q46  q36  q26  q16     ;
  q55   val(0)  val(0)        val(-43//7056)     val(4859//117600) val(-107//1225)   q65  q45  q35  q25  q15     ;
  q44   val(0)  val(0)        val(0)            val(-43//7056)    val(4859//117600) q64  q54  q34  q24  q14     ;
  q33   val(0)  val(0)        val(0)            val(0)           val(-43//7056)    q63  q53  q43  q23  q13     ;
  q22   val(0)  val(0)        val(0)            val(0)           val(0)           q62  q52  q42  q32  q12     ;
  q11   val(0)  val(0)        val(0)            val(0)           val(0)           q61  q51  q41  q31  q21
]

const Qmα = -(@SMatrix [
  q11   q21  q31  q41  q51  q61   val(0)           val(0)           val(0)           val(0)           val(0)     ;
  q22   q12  q32  q42  q52  q62   val(0)           val(0)           val(0)           val(0)           val(0)     ;
  q33   q13  q23  q43  q53  q63   val(-43//7056)    val(0)           val(0)           val(0)           val(0)     ;
  q44   q14  q24  q34  q54  q64   val(4859//117600) val(-43//7056)    val(0)           val(0)           val(0)     ;
  q55   q15  q25  q35  q45  q65   val(-107//1225)   val(4859//117600) val(-43//7056)    val(0)           val(0)     ;  
  q66   q16  q26  q36  q46  q56   val(-841//4200)   val(-107//1225)   val(4859//117600) val(-43//7056)    val(0)     ;
  val(-1111//1400) val(737//352800) val(-587//19600) val(5113//29400)  val(-617//1050)  val(119//80) val(-841//4200) val(-107//1225) val(4859//117600) val(-43//7056) val(0) ;
  q66  val(737//352800) val(-587//19600) val(5113//29400)  val(-617//1050)   val(119//80)      q65  q64  q63  q62  q61     ;
  q55  val(0)          val(737//352800) val(-587//19600)  val(5113//29400)  val(-617//1050)   q56  q54  q53  q52  q51     ;
  q44  val(0)          val(0)          val(737//352800)  val(-587//19600)  val(5113//29400)  q46  q45  q43  q42  q41     ;
  q33  val(0)          val(0)          val(0)           val(737//352800)  val(-587//19600)  q36  q35  q34  q32  q31     ;
  q22  val(0)          val(0)          val(0)           val(0)           val(737//352800)  q26  q25  q24  q23  q21     ;
  q11  val(0)          val(0)          val(0)           val(0)           val(0)           q16  q15  q14  q13  q12
])   

const S_coeffs = (@SMatrix Data.Number[
-14125089 59898058 -98341342 76886568 -27715897 3397702 0 0 0 0 0;
-291764759 59898058 573861695 -575760350 303287600 -75305483 5783239 0 0 0 0;
-1388682856 -98341342 573861695 1788724553 -1303356582 521793745 -99782452 5783239 0 0 0;
-3011675568 76886568 -575760350 1788724553 2989417101 -1769439342 595846251 -99782452 5783239 0 0;
-4096447685 -27715897 303287600 -1303356582 2989417101 3501558841 -1868590416 595846251 -99782452 5783239 0;
-4378945747 3397702 -75305483 521793745 -1769439342 3501558841 3563683662 -1868590416 595846251 -99782452 5783239;
-4393880568 5783239 -99782452 595846251 -1868590416 3563683662 3563683662 -1868590416 595846251 -99782452 5783239;
-4378945747 5783239 -99782452 595846251 -1868590416 3563683662 3501558841 -1769439342 521793745 -75305483 3397702;
-4096447685 0 5783239 -99782452 595846251 -1868590416 3501558841 2989417101 -1303356582 303287600 -27715897;
-3011675568 0 0 5783239 -99782452 595846251 -1769439342 2989417101 1788724553 -575760350 76886568;
-1388682856 0 0 0 5783239 -99782452 521793745 -1303356582 1788724553 573861695 -98341342;
-291764759 0 0 0 0 5783239 -75305483 303287600 -575760350 573861695 59898058;
-14125089 0 0 0 0 0 3397702 -27715897 76886568 -98341342 59898058
] )/5536843200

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
     el1     el2    el3      el4      val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     el2     el1    el3      el4      val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     el3     el1    el2      el4      val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     el4     el1    el2      el3      val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0); 
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0); 
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);  
     el4   val(0)  val(0) val(0)   val(0)     val(0)     val(0)   val(0)     el3    el2      el1   ;
     el3   val(0)  val(0) val(0)   val(0)     val(0)     val(0)   val(0)     el4    el2      el1   ;
     el2   val(0)  val(0) val(0)   val(0)     val(0)     val(0)   val(0)     el4    el3      el1   ;
     el1   val(0)  val(0) val(0)   val(0)     val(0)     val(0)   val(0)     el4    el3      el2   
] 

const elext = @SVector Data.Number[0,3,-3,1,0,0,0,0,0,0,0]
const erext = @SVector Data.Number[0,0,0,0,0,0,0,0,1,-3,3]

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
     B11     B12    B13      B14      val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     B22     B12    B23      B24      val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     B33     B13    B23      B34      val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     B44     B14    B24      B34      val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0); 
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0); 
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);
     val(0)    val(0)   val(0)     val(0)     val(0)   val(0)     val(0)   val(0)     val(0)  val(0) val(0);  
    -B44    val(0) val(0) val(0)   val(0)     val(0)     val(0)   val(0)     -B34    -B24      -B14   ;
    -B33    val(0) val(0) val(0)   val(0)     val(0)     val(0)   val(0)     -B34    -B23      -B13   ;
    -B22    val(0) val(0) val(0)   val(0)     val(0)     val(0)   val(0)     -B24    -B23      -B12   ;
    -B11    val(0) val(0) val(0)   val(0)     val(0)     val(0)   val(0)     -B14    -B13      -B12   
] 

const Qtpα = Qpα .+ Bα./2
const Qtmα = Qmα .+ Bα./2
const Qtcα = (Qtpα .+ Qtmα)./2

const Qtp = map(c -> evalpoly(zero(Data.Number), c), Qtpα)
const Qtm = map(c -> evalpoly(zero(Data.Number), c), Qtmα)

const Dp_coeffs = inv(Diagonal(H))*Qtp
const Dm_coeffs = inv(Diagonal(H))*Qtm

# Centered-scheme (Dc_xx) coefficients, used by Centered{DP73Dispersive} (operators/abstract.jl).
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

end # module DP73DispImpl

# --- AbstractSpatialOperator interface -------------------------------------

"""
    DP73Dispersive()

Dispersion-relation-preserving variant of `DP73`: same 7th order interior /
3rd order boundary accuracy, but uses a wider, dispersion-optimized
interior stencil (arXiv:2607.14403's DRP block) at the cost
of a smaller stable CFL than the plain operator. Wrap in
`Asymmetric(DP73Dispersive())` to use.
"""
struct DP73Dispersive <: SpatialOperatorKernel end

operator_name(::DP73Dispersive)    = "DP_7-3_disp"
stencil_width(::DP73Dispersive)    = @table DP73DispImpl.stencil_width
boundary_width(::DP73Dispersive)   = @table DP73DispImpl.boundary_width
alpha_range(::DP73Dispersive)      = (DP73DispImpl.αmin, DP73DispImpl.αmax)
tau_sat(::DP73Dispersive)          = @table DP73DispImpl.τSAT
eps_diss(::DP73Dispersive)         = @table DP73DispImpl.ϵdiss
offsets_table(::DP73Dispersive)    = @table DP73DispImpl.offsets
e_coeffs_table(::DP73Dispersive)   = @table DP73DispImpl.e_coeffs
H_table(::DP73Dispersive)          = @table DP73DispImpl.H
Halpha_table(::DP73Dispersive)     = @table DP73DispImpl.Hα
B_table(::DP73Dispersive)         = @table DP73DispImpl.Bα
sat_zero_range_l(::DP73Dispersive) = @table DP73DispImpl.SAT_zero_range_l
sat_zero_range_r(::DP73Dispersive) = @table DP73DispImpl.SAT_zero_range_r
elext_table(::DP73Dispersive)      = @table DP73DispImpl.elext
erext_table(::DP73Dispersive)      = @table DP73DispImpl.erext

Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP73Dispersive}, f, Uslice, h, n, i) = DP73DispImpl.Dmx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Asymmetric{DP73Dispersive}, f, Uslice, intl, intr, h, i) = DP73DispImpl.Dmx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP73Dispersive}, v, Uslice, h, n, i) = DP73DispImpl.Dpx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP73Dispersive}, v, Uslice, intl, intr, h, i) = DP73DispImpl.Dpx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline dissipation1d(::DP73Dispersive, Uslice, n, i) = DP73DispImpl.D_diss(Uslice, n, i)
Base.@propagate_inbounds @inline dissipation1d(::DP73Dispersive, Uslice, intl, intr, i) = DP73DispImpl.D_diss(Uslice, intl, intr, i)
Base.@propagate_inbounds @inline zero_interpolation(::DP73Dispersive, ϕ, inds, dir) = DP73DispImpl.zero_interpolation(ϕ, inds, dir)

# Λ-aware div1d overload for BDiv (outer-shell vs/vp/vq flux functions need
# the local Jacobian tensor, unlike vx/vy/vz's plain div1d used by Div).
Base.@propagate_inbounds @inline div1d(::Asymmetric{DP73Dispersive}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP73DispImpl.BDpp(v, Uslice, Λislice, Sslice, h, n, i)

# Centered{DP73Dispersive}: same SBP tables (offsets/e_coeffs/H/Bα/...), forwarded
# generically in operators/abstract.jl; only grad1d/div1d differ, calling
# into DP73DispImpl's centered (Dc_7_3-based) stencil instead of Dmx/Dpx.
Base.@propagate_inbounds @inline grad1d(::Centered{DP73Dispersive}, f, Uslice, h, n, i) = DP73DispImpl.Dcx(f, Uslice, h, n, i)
Base.@propagate_inbounds @inline grad1d(::Centered{DP73Dispersive}, f, Uslice, intl, intr, h, i) = DP73DispImpl.Dcx(f, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP73Dispersive}, v, Uslice, h, n, i) = DP73DispImpl.Dcx(v, Uslice, h, n, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP73Dispersive}, v, Uslice, intl, intr, h, i) = DP73DispImpl.Dcx(v, Uslice, intl, intr, h, i)
Base.@propagate_inbounds @inline div1d(::Centered{DP73Dispersive}, v, Uslice, Λislice::NTuple{N,SVector{9,Data.Number}} where N, Sslice::NTuple{N,Data.Number} where N, h, n, i) = DP73DispImpl.BDcp(v, Uslice, Λislice, Sslice, h, n, i)
