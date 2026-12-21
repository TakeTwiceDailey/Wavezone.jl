# 2S* (Williamson-recursion low-storage) tableaus, as data literals. Every
# stage of both schemes fits the affine form
# S1_new = γ1s[i]*S2 + γ2s[i]*S1 + βs[i]*ht*Sf, so unlike the 3S* family, no
# read/write-avoidance variants are needed here at all.

"""
    RK33()

3-stage, 3rd-order 2S* low-storage Runge-Kutta scheme.
"""
RK33() = TwoSStarRK(
    RKCoeffs2S(
        (1.0, 0.75, 1//3),
        (0.0, 0.25, 2//3),
        (1.0, 0.25, 2//3),
    ),
    (0.0, 1.0, 0.5),
    (2+3+4+4),
    "RK(3,3)",
    3,
)

"""
    RK54()

5-stage, 4th-order 2S* low-storage Runge-Kutta scheme.
"""
function RK54()
    β10 = 0.357534921136978
    γ22 = -3.666545952121251
    β21 = 2.364680399061355
    γ32 = 0.035802535958088
    β32 = 0.016239790859612
    γ42 = 4.398279365655791
    β43 = 0.498173799587251

    c1 = β10
    c2 = γ22*c1 + β21
    c3 = γ32*c2 + β32
    c4 = γ42*c3 + β43
    # c5 (= γ52*c4 + β54) would be the abscissa of the *end* of the step, but
    # it's never needed: no further RHS eval happens once the final stage
    # kernel is applied.

    TwoSStarRK(
        RKCoeffs2S(
            (1.0, 4.666545952121251, 0.964197464041912, -3.398279365655790, 0.229588412671583),
            (0.0, γ22,                γ32,                γ42,               0.770411587328417),
            (β10, β21,                β32,                β43,               0.433334235669763),
        ),
        (0.0, c1, c2, c3, c4),
        (2+3+4+4+4+4),
        "RK(5,4)",
        4,
    )
end
