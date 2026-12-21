"""
    AbstractRKAlgorithm

Supertype of the time integrators: explicit Runge-Kutta methods in low-storage form.
[`ThreeSStarRK`](@ref) methods keep four copies of the state and [`TwoSStarRK`](@ref)
methods three.
"""
abstract type AbstractRKAlgorithm end

# RKCoeffs3S/RKCoeffs2S are never passed into a @parallel_indices kernel:
# apply_stage! extracts a stage's coefficients into plain Data.Number scalars
# on the host and passes those, rather than the coefficient struct plus a
# stage index for the kernel to index into -- a runtime index into an NTuple
# field of a kernel-argument struct forces the GPU compiler to spill it to
# thread-local memory instead of keeping it in fast constant/register space
# (a module-level `const` tuple, unlike a struct field, has contents known at
# compile time and never needs that spill). `name`/`order` on the wrapping
# algorithm structs are host-only metadata (Strings aren't GPU-kernel-safe
# either).

struct RKCoeffs3S{N}
    γ1s::NTuple{N,Data.Number}
    γ2s::NTuple{N,Data.Number}
    γ3s::NTuple{N,Data.Number}
    δs::NTuple{N,Data.Number}
    βs::NTuple{N,Data.Number}
end
# Tableau literals (src/rk/three_s_star_tableaus.jl) are written as whatever
# mix of Int/Rational/Float64 literals is natural per coefficient (exact
# rationals as `//`, numerically-optimized Ketcheson values as decimals) --
# converting each element straight to Data.Number here (rather than requiring
# every tableau to pre-convert) gives a single correctly-rounded conversion
# per element regardless of Data.Number's width, and this constructor is only
# reached when the input isn't already NTuple{N,Data.Number} (Julia prefers
# the exact-match default constructor otherwise), so there's no recursion.
RKCoeffs3S(γ1s::Tuple, γ2s::Tuple, γ3s::Tuple, δs::Tuple, βs::Tuple) =
    RKCoeffs3S(Data.Number.(γ1s), Data.Number.(γ2s), Data.Number.(γ3s), Data.Number.(δs), Data.Number.(βs))

struct RKCoeffs2S{N}
    γ1s::NTuple{N,Data.Number}
    γ2s::NTuple{N,Data.Number}
    βs::NTuple{N,Data.Number}
end
RKCoeffs2S(γ1s::Tuple, γ2s::Tuple, βs::Tuple) =
    RKCoeffs2S(Data.Number.(γ1s), Data.Number.(γ2s), Data.Number.(βs))

"""
    ThreeSStarRK

An explicit Runge-Kutta method in low-storage 3S* form, which keeps four copies
of the state. Constructors: [`RK32`](@ref), [`RK53`](@ref), [`RK94`](@ref),
[`RK105`](@ref), [`RK173`](@ref), [`RK184`](@ref) and [`RK205`](@ref).
"""
struct ThreeSStarRK{N} <: AbstractRKAlgorithm
    coeffs::RKCoeffs3S{N}
    cs::NTuple{N,Data.Number}      # cs[i] = fractional time (in units of ht) of the RHS eval feeding stage i
    reads_and_writes::Int
    name::String
    order::Int
end
ThreeSStarRK(coeffs::RKCoeffs3S{N}, cs::Tuple, reads_and_writes::Int, name::String, order::Int) where N =
    ThreeSStarRK(coeffs, Data.Number.(cs), reads_and_writes, name, order)

"""
    TwoSStarRK

An explicit Runge-Kutta method in low-storage 2S* form, which keeps three copies
of the state. Constructors: [`RK33`](@ref) and [`RK54`](@ref).
"""
struct TwoSStarRK{N} <: AbstractRKAlgorithm
    coeffs::RKCoeffs2S{N}
    cs::NTuple{N,Data.Number}
    reads_and_writes::Int
    name::String
    order::Int
end
TwoSStarRK(coeffs::RKCoeffs2S{N}, cs::Tuple, reads_and_writes::Int, name::String, order::Int) where N =
    TwoSStarRK(coeffs, Data.Number.(cs), reads_and_writes, name, order)

register_count(::ThreeSStarRK) = 4
register_count(::TwoSStarRK)   = 3

rhs_evals(::Union{ThreeSStarRK{N},TwoSStarRK{N}}) where N = N

rk_name(alg::AbstractRKAlgorithm)  = alg.name
rk_order(alg::AbstractRKAlgorithm) = alg.order
reads_and_writes(alg::AbstractRKAlgorithm) = alg.reads_and_writes

######################################################################
# 3S* kernels
######################################################################
# Every stage after the first reads S1 and Sf; whether S3 must also be read
# and whether S2 must be written back is entirely determined by that stage's
# own (γ3s[i], δs[i]) coefficients being structurally zero or not — this is
# what lets the read/write-avoidance optimization (present in the original
# hand-unrolled per-scheme files) generalize across every tableau's actual
# zero pattern instead of assuming a fixed "stages 1-3 / final stage" shape.
# Stage 1 is additionally special: the S2 register has never been written
# yet (only S3 has, by rk3s_init!), so its pre-stage-1 contents are garbage
# and must not be read — S2's first value is computed from S1 alone.

@parallel_indices (idx) function rk3s_init!(Ss)
    S1,S2,S3,Sf = Ss
    S3[idx] = S1[idx]
    return
end

@parallel_indices (idx) function rk3s_stage_cold!(Ss, ht, γ1, γ2, δ, β)
    S1,S2,S3,Sf = Ss
    S1t = S1[idx]
    Sft = Sf[idx]
    S2new = δ*S1t
    S2[idx] = S2new
    S1[idx] = γ1*S1t + γ2*S2new + β*ht*Sft
    return
end

@parallel_indices (idx) function rk3s_stage_noS3!(Ss, ht, γ1, γ2, δ, β)
    S1,S2,S3,Sf = Ss
    S1t = S1[idx]; S2t = S2[idx]; Sft = Sf[idx]
    S2new = S2t + δ*S1t
    S2[idx] = S2new
    S1[idx] = γ1*S1t + γ2*S2new + β*ht*Sft
    return
end

@parallel_indices (idx) function rk3s_stage_full!(Ss, ht, γ1, γ2, γ3, δ, β)
    S1,S2,S3,Sf = Ss
    S1t = S1[idx]; S2t = S2[idx]; S3t = S3[idx]; Sft = Sf[idx]
    S2new = S2t + δ*S1t
    S2[idx] = S2new
    S1[idx] = γ1*S1t + γ2*S2new + β*ht*Sft + γ3*S3t
    return
end

@parallel_indices (idx) function rk3s_stage_noS2write!(Ss, ht, γ1, γ2, γ3, β)
    S1,S2,S3,Sf = Ss
    S1t = S1[idx]; S2t = S2[idx]; S3t = S3[idx]; Sft = Sf[idx]
    S1[idx] = γ1*S1t + γ2*S2t + β*ht*Sft + γ3*S3t
    return
end

@parallel_indices (idx) function rk3s_stage_noS3_noS2write!(Ss, ht, γ1, γ2, β)
    S1,S2,S3,Sf = Ss
    S1t = S1[idx]; S2t = S2[idx]; Sft = Sf[idx]
    S1[idx] = γ1*S1t + γ2*S2t + β*ht*Sft
    return
end

"""
    apply_stage!(alg::ThreeSStarRK, Ss, ht, i::Int)

Advance the 3S* registers `Ss` through stage `i` of `alg`. Host-side
dispatch picks which specialized kernel this stage needs (whether S3 must
be read and S2 written back) from that stage's own coefficients being
structurally zero or not, letting the read/write-avoidance optimization
generalize across every tableau's actual zero pattern rather than assuming
a fixed stage shape.
"""
Base.@propagate_inbounds @inline function apply_stage!(alg::ThreeSStarRK, Ss, ht, i::Int)
    c = alg.coeffs
    γ1, γ2, γ3, δ, β = c.γ1s[i], c.γ2s[i], c.γ3s[i], c.δs[i], c.βs[i]
    if i == 1
        @parallel (1:length(Ss[1])) rk3s_stage_cold!(Ss, ht, γ1, γ2, δ, β)
    elseif iszero(γ3) && iszero(δ)
        @parallel (1:length(Ss[1])) rk3s_stage_noS3_noS2write!(Ss, ht, γ1, γ2, β)
    elseif iszero(γ3)
        @parallel (1:length(Ss[1])) rk3s_stage_noS3!(Ss, ht, γ1, γ2, δ, β)
    elseif iszero(δ)
        @parallel (1:length(Ss[1])) rk3s_stage_noS2write!(Ss, ht, γ1, γ2, γ3, β)
    else
        @parallel (1:length(Ss[1])) rk3s_stage_full!(Ss, ht, γ1, γ2, γ3, δ, β)
    end
    return
end

"""
    time_step!(alg::ThreeSStarRK, Us, shells, Φ, params, t, op, model, ic)

Advance the inner-cube (`Us`), shell-1 (`Os`), and shell-2 (`Os2`) state by
one full timestep of `alg`, running `total_rhs_update!` once per RK stage.
"""
function time_step!(alg::ThreeSStarRK{N}, Us, shells, Φ, params, t, op, model, ic) where N

    Os,  Λgeom  = shells.s1.O, shells.s1.g
    Os2, Λgeom2 = shells.s2.O, shells.s2.g
    Os3, Λgeom3 = shells.s3.O, shells.s3.g

    @unpack n, ht, excise = params

    # Run once per timestep at the true physical start-of-step time t, not
    # every stage -- see excise_state_reset!'s own comment (src/core/rhs.jl).
    # Φ is refreshed to time t first since stage 1's total_rhs_update! hasn't
    # run yet this timestep (it would otherwise hold stale geometry from the
    # previous timestep's last stage).
    if excise
        @parallel (1:length(Φ)) Φ_update!(Φ,ic,params,t)
        @parallel (1:n,1:n,1:n) excise_state_reset!(op.inner,Us,Φ,ic,params,t,
                                                     (Os3[1],shells.s4.O[1]),
                                                     (excision_center(t,params,1),
                                                      excision_center(t,params,2)))
    end

    @overlap begin
        @parallel (1:length(Us[1])) rk3s_init!(Us)
        @parallel (1:length(Os[1])) rk3s_init!(Os)
    end
    @parallel (1:length(Os2[1])) rk3s_init!(Os2)
    @parallel (1:length(Os3[1])) rk3s_init!(Os3)
    # Shell 4 is integrated only when it EXISTS. Guarded rather than launched
    # unconditionally so the one-body path emits exactly the launches it always
    # did (the registers are 1-deep placeholders there, and writing them would
    # make the state-hash gate nondeterministic).
    #
    # ⚠ Computing a shell's RATE is not evolving it. Omitting these two lines
    # left `Os4`'s rate assembled every stage and then discarded, so shell 4
    # fed the cube its t=0 initial data forever -- measured as a FLAT 5.8e-3
    # cube error at n=61 and n=81 while body 1 tracked the reference to 0.08%.
    # A constant, non-converging defect is the signature; nothing errored.
    params.n_shells >= 2 && @parallel (1:length(shells.s4.O[1])) rk3s_init!(shells.s4.O)

    for i in 1:N

        t_stage = t + alg.cs[i]*ht

        # MOVING MORTAR, `:stage` cadence. The excision's own geometry already
        # moves per stage -- `total_rhs_update!` calls `Φ_update!(Φ,ic,params,
        # t_stage)` -- so a mortar held fixed across the step is the COARSER
        # cadence and contributes an O(ht) = O(h) donor error that caps the
        # coupled scheme at FIRST order. Measured: fresh transfer order 2.96,
        # one-step-stale 1.00. `solve()` installs this callback only for
        # `mortar_cadence = :stage` on a run whose bodies actually move, so for
        # every other configuration the field is `nothing`, the branch folds,
        # and the emitted launches are unchanged.
        #
        # Only the mortar is swapped; `Os`, `Os2`, `Os3` and `shells.s4.O` are
        # the same arrays throughout, so the `apply_stage!` calls below still
        # act on what the destructuring above named.
        shells.rebuild === nothing || (shells = shells.rebuild(shells, t_stage))

        total_rhs_update!(op, model, ic, Us, shells, Φ, params, t_stage)

        apply_stage!(alg, Us, ht, i)
        apply_stage!(alg, Os, ht, i)
        apply_stage!(alg, Os2, ht, i)
        apply_stage!(alg, Os3, ht, i)
        params.n_shells >= 2 && apply_stage!(alg, shells.s4.O, ht, i)

    end

    # Leave the geometry synchronized with the completed solution. Besides
    # making frame/error diagnostics exact in time, this gives the next
    # step's reset a correct level set even before its defensive refresh.
    if excise
        @parallel (1:length(Φ)) Φ_update!(Φ,ic,params,t+ht)
    end

    return
end

# Generic RHS-injectable driver, identical in shape to time_step! above but
# taking an arbitrary rhs_fn(t, U) in place of total_rhs_update! -- lets the
# RK order-of-accuracy tests (test/test_rk_algorithms.jl) drive the real
# stage kernels against a manufactured ODE, decoupled from the wave PDE's
# spatial discretization. Kept here rather than in the test file since
# @parallel/@parallel_indices are scoped to the module that ran
# @init_parallel_stencil (src/backend.jl, inside Wavezone).
#
# rhs_fn is applied via a real @parallel_indices kernel, not a host-side loop,
# since scalar getindex/setindex! on GPU-resident CellArrays is disallowed.
@parallel_indices (idx) function apply_rhs!(Sf, S1, t, rhs_fn)
    Sf[idx] = rhs_fn(t, S1[idx])
    return
end

function time_step_with_rhs!(alg::ThreeSStarRK{N}, Ss, ht, t, rhs_fn) where N

    @parallel (1:length(Ss[1])) rk3s_init!(Ss)

    S1 = Ss[1]
    Sf = Ss[end]

    for i in 1:N

        t_stage = t + alg.cs[i]*ht

        @parallel (1:length(S1)) apply_rhs!(Sf, S1, t_stage, rhs_fn)

        apply_stage!(alg, Ss, ht, i)

    end

    return
end

######################################################################
# 2S* kernels
######################################################################
# This family's affine stage form (S1_new = γ1*S2 + γ2*S1 + β*ht*Sf) never
# needs to skip a read or write — S2 is set once at init and never rewritten —
# so unlike the 3S* family, no read/write-avoidance logic is needed here at
# all; every stage of every 2S* scheme fits this one formula exactly.

@parallel_indices (idx) function rk2s_init!(Ss)
    S1,S2,Sf = Ss
    S2[idx] = S1[idx]
    return
end

@parallel_indices (idx) function rk2s_stage!(Ss, ht, γ1, γ2, β)
    S1,S2,Sf = Ss
    S1[idx] = γ1*S2[idx] + γ2*S1[idx] + β*ht*Sf[idx]
    return
end

function time_step!(alg::TwoSStarRK{N}, Us, shells, Φ, params, t, op, model, ic) where N

    Os,  Λgeom  = shells.s1.O, shells.s1.g
    Os2, Λgeom2 = shells.s2.O, shells.s2.g
    Os3, Λgeom3 = shells.s3.O, shells.s3.g

    @unpack n, ht, excise = params

    # See ThreeSStarRK's time_step! above for why this runs once here, at
    # the true physical start-of-step time, rather than every stage.

    if excise
        @parallel (1:length(Φ)) Φ_update!(Φ,ic,params,t)
        @parallel (1:n,1:n,1:n) excise_state_reset!(op.inner,Us,Φ,ic,params,t,
                                                     (Os3[1],shells.s4.O[1]),
                                                     (excision_center(t,params,1),
                                                      excision_center(t,params,2)))
    end

    @overlap begin
        @parallel (1:length(Us[1])) rk2s_init!(Us)
        @parallel (1:length(Os[1])) rk2s_init!(Os)
    end
    @parallel (1:length(Os2[1])) rk2s_init!(Os2)
    @parallel (1:length(Os3[1])) rk2s_init!(Os3)
    # Shell 4 is integrated only when it EXISTS. Guarded rather than launched
    # unconditionally so the one-body path emits exactly the launches it always
    # did (the registers are 1-deep placeholders there, and writing them would
    # make the state-hash gate nondeterministic).
    #
    # ⚠ Computing a shell's RATE is not evolving it. Omitting these two lines
    # left `Os4`'s rate assembled every stage and then discarded, so shell 4
    # fed the cube its t=0 initial data forever -- measured as a FLAT 5.8e-3
    # cube error at n=61 and n=81 while body 1 tracked the reference to 0.08%.
    # A constant, non-converging defect is the signature; nothing errored.
    params.n_shells >= 2 && @parallel (1:length(shells.s4.O[1])) rk2s_init!(shells.s4.O)

    for i in 1:N

        t_stage = t + alg.cs[i]*ht

        # MOVING MORTAR, `:stage` cadence. The excision's own geometry already
        # moves per stage -- `total_rhs_update!` calls `Φ_update!(Φ,ic,params,
        # t_stage)` -- so a mortar held fixed across the step is the COARSER
        # cadence and contributes an O(ht) = O(h) donor error that caps the
        # coupled scheme at FIRST order. Measured: fresh transfer order 2.96,
        # one-step-stale 1.00. `solve()` installs this callback only for
        # `mortar_cadence = :stage` on a run whose bodies actually move, so for
        # every other configuration the field is `nothing`, the branch folds,
        # and the emitted launches are unchanged.
        #
        # Only the mortar is swapped; `Os`, `Os2`, `Os3` and `shells.s4.O` are
        # the same arrays throughout, so the `apply_stage!` calls below still
        # act on what the destructuring above named.
        shells.rebuild === nothing || (shells = shells.rebuild(shells, t_stage))

        total_rhs_update!(op, model, ic, Us, shells, Φ, params, t_stage)

        γ1, γ2, β = alg.coeffs.γ1s[i], alg.coeffs.γ2s[i], alg.coeffs.βs[i]
        @overlap begin
            @parallel (1:length(Us[1])) rk2s_stage!(Us, ht, γ1, γ2, β)
            @parallel (1:length(Os[1])) rk2s_stage!(Os, ht, γ1, γ2, β)
        end
        @parallel (1:length(Os2[1])) rk2s_stage!(Os2, ht, γ1, γ2, β)
        @parallel (1:length(Os3[1])) rk2s_stage!(Os3, ht, γ1, γ2, β)
        params.n_shells >= 2 && @parallel (1:length(shells.s4.O[1])) rk2s_stage!(shells.s4.O, ht, γ1, γ2, β)

    end

    if excise
        @parallel (1:length(Φ)) Φ_update!(Φ,ic,params,t+ht)
    end

    return
end

# Flat-signature forwarders: repack the two shells into the host-only bundle
# `(s1=(O=,g=), s2=(O=,g=))`. Kept so external callers need no change, and so a
# third shell appends to the bundle instead of growing every signature (this
# would otherwise have reached 14 arguments).
#
# `mortar=nothing`: the interface bundle is host-only and sized from a cut
# set that only exists once `Phi` is realized, so it cannot be a flat argument
# here. `solve.jl` builds the bundle itself and calls the bundle form directly;
# every caller of THESE methods runs with `inner_shell=false`, where the field
# is never read.
#
# `s4` ALIASES `s3` here, and that is safe for exactly the same reason: these
# forwarders serve callers with one body (`n_shells == 1`), where the shell
# loop runs once and `fill_shell` returns entry 1 without comparing distances,
# so the second entry is never read. It is a real array rather than `nothing`
# so the bundle's TYPE does not depend on the body count.
time_step!(alg::ThreeSStarRK,Us,Os,Λgeom,Φ,params,t,op,model,ic,Os2,Λgeom2,Os3,Λgeom3,Ubar) =
    time_step!(alg,Us,(s1=(O=Os,g=Λgeom),s2=(O=Os2,g=Λgeom2),s3=(O=Os3,g=Λgeom3,donor=Ubar,mortar=nothing),
                       s4=(O=Os3,g=Λgeom3,donor=Ubar,mortar=nothing),rebuild=nothing),Φ,params,t,op,model,ic)
time_step!(alg::TwoSStarRK,Us,Os,Λgeom,Φ,params,t,op,model,ic,Os2,Λgeom2,Os3,Λgeom3,Ubar) =
    time_step!(alg,Us,(s1=(O=Os,g=Λgeom),s2=(O=Os2,g=Λgeom2),s3=(O=Os3,g=Λgeom3,donor=Ubar,mortar=nothing),
                       s4=(O=Os3,g=Λgeom3,donor=Ubar,mortar=nothing),rebuild=nothing),Φ,params,t,op,model,ic)

# Compatibility methods for external callers of the pre-model stepping API.
time_step!(alg::ThreeSStarRK,Us,Os,Λgeom,Φ,params,t,op,ic,Os2,Λgeom2,Os3,Λgeom3,Ubar) =
    time_step!(alg,Us,Os,Λgeom,Φ,params,t,op,VacuumWave(),ic,Os2,Λgeom2,Os3,Λgeom3,Ubar)
time_step!(alg::TwoSStarRK,Us,Os,Λgeom,Φ,params,t,op,ic,Os2,Λgeom2,Os3,Λgeom3,Ubar) =
    time_step!(alg,Us,Os,Λgeom,Φ,params,t,op,VacuumWave(),ic,Os2,Λgeom2,Os3,Λgeom3,Ubar)

# See ThreeSStarRK's time_step_with_rhs! above for why this exists.
function time_step_with_rhs!(alg::TwoSStarRK{N}, Ss, ht, t, rhs_fn) where N

    @parallel (1:length(Ss[1])) rk2s_init!(Ss)

    S1 = Ss[1]
    Sf = Ss[end]

    for i in 1:N

        t_stage = t + alg.cs[i]*ht

        @parallel (1:length(S1)) apply_rhs!(Sf, S1, t_stage, rhs_fn)

        γ1, γ2, β = alg.coeffs.γ1s[i], alg.coeffs.γ2s[i], alg.coeffs.βs[i]
        @parallel (1:length(Ss[1])) rk2s_stage!(Ss, ht, γ1, γ2, β)

    end

    return
end
