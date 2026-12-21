# Register allocation for the solver state, parameterized on register_count(alg)
# (4 for ThreeSStarRK, 3 for TwoSStarRK) so one implementation covers every
# RK algorithm.
#
# *** FIELD-ORDER INVARIANT: APPEND, NEVER INSERT. ***
# Both allocators return NamedTuples, and every call site destructures them
# POSITIONALLY (`Us,Os,Λgeom,Φ,Os2,Λgeom2 = CPU_allocations(...)`) -- Julia
# iterates a NamedTuple in field order, so positional destructuring keeps
# working and the names are available to call sites that want them. That
# equivalence holds only while the existing fields stay in their existing
# order. A new shell's registers go on the END; inserting one silently
# reassigns every positional call site in src/ and test/ to the wrong array.

"""
    CPU_allocations(alg::AbstractRKAlgorithm, params)

Allocate the CPU-resident solver state (register count from
`register_count(alg)`): inner-cube state `Us`, outer-shell state `Os`, the
outer shell's precomputed geometry `Λgeom`, the excision level-set field
`Φ`, the second shell layer's counterparts (`Os2`, `Λgeom2`, sized to a
1-deep placeholder when `params.outer_layers` is disabled), and the inner
body-fitted shell's (`Os3`, `Λgeom3`, likewise placeholder-sized when
`params.inner_shell` is disabled). Returns a NamedTuple
`(; Us, Os, Λgeom, Φ, Os2, Λgeom2, Os3, Λgeom3)` -- see the field-order
invariant at the top of this file.
"""
@inline function CPU_allocations(alg::AbstractRKAlgorithm, params; S::Type{<:StateVector}=ScalarState)

    @unpack n, nr, nr2, embedded_layer = params
    rc = register_count(alg)

    # Holds main memory in the center bulk of the domain
    Us = ntuple(_ -> CPUCellArray{S}(undef, n, n, n), rc)

    # Holds the outer blocks of the domain
    Os = ntuple(_ -> CPUCellArray{S}(undef, 6, nr, n, n), rc)

    # Holds Jacobians for the outer domain blocks, plus the static geometry
    # derived from them (Λi=Λ*inv(ΛᵀΛ), stored as a flat SVector{9} since
    # CellArray requires Number/FieldArray/SArray elements, not a bare
    # Tensorial.Tensor; SqrtDetMetric=sqrt(det(ΛᵀΛ)) -- see outer_geometry(),
    # src/types.jl) -- precomputed once instead of recomputed on every RHS
    # evaluation. Bundled as one NamedTuple so it threads through
    # solve()/time_step!/total_rhs_update! as a single argument instead of
    # three.
    Λ             = CPUCellArray{BoundaryPoint}(undef, 6, nr, n, n)
    Λi            = CPUCellArray{SVector{9,Data.Number}}(undef, 6, nr, n, n)
    SqrtDetMetric = CPUCellArray{Data.Number}(undef, 6, nr, n, n)
    # Embedded placement needs the radial profile at every shell-1 point
    # because rho=|X(s,p,q)| is not constant on a logical radial plane.
    # Keep a four-dimensional 1-cell placeholder in every other mode so the
    # geometry bundle has one stable field layout.
    neh = embedded_layer ? (6,nr,n,n) : (1,1,1,1)
    Hyper = CPUCellArray{HyperboloidalCoefficients}(undef,neh...)
    Normal = CPUCellArray{SVector{3,Data.Number}}(undef,neh...)
    Λgeom = (Λ=Λ, Λi=Λi, SqrtDetMetric=SqrtDetMetric,
             Hyper=Hyper, Normal=Normal)

    # Second outer block layer (params.outer_layers)
    # -- same angular shape/type as Os/Λgeom above, with its independent
    # radial extent `nr2`; sized down to a
    # 1-deep placeholder when disabled so the common (flag=false) path pays
    # no real memory cost, while keeping the tuple's *type* identical either
    # way (no Union/Nothing branch downstream in total_rhs_update!/time_step!).
    nr2_alloc      = params.outer_layers ? nr2 : 1
    Os2 = ntuple(_ -> CPUCellArray{S}(undef, 6, nr2_alloc, n, n), rc)
    Λ2             = CPUCellArray{BoundaryPoint}(undef, 6, nr2_alloc, n, n)
    Λi2            = CPUCellArray{SVector{9,Data.Number}}(undef, 6, nr2_alloc, n, n)
    SqrtDetMetric2 = CPUCellArray{Data.Number}(undef, 6, nr2_alloc, n, n)
    nrh            = params.hyperboloidal_layer && !embedded_layer ? nr2 : 1
    Hyper2         = CPUCellArray{HyperboloidalCoefficients}(undef, nrh)
    Λgeom2 = (Λ=Λ2, Λi=Λi2, SqrtDetMetric=SqrtDetMetric2, Hyper=Hyper2)

    # Holds the excision boundary's level-set value in the central domain --
    # just the scalar φ, not a full StateVector (its gradient and one other
    # field were never read anywhere in the codebase).
    Φ = CPUCellArray{Data.Number}(undef, n, n, n)

    # Shell 3: the body-fitted inner shell (src/domain/inner_shell.jl).
    # APPENDED, never inserted -- see the invariant at the top of this file.
    # Same 1-deep placeholder idiom as Os2/Λgeom2, for the same reason: the
    # returned tuple's TYPE must not depend on the flag.
    #
    # Angular extent is `na3`, NOT `n`: the shell is deliberately far coarser
    # angularly than the cube (a few hundred points per face against n^3),
    # which is exactly what the `angular_extent` threading exists to
    # allow. Its geometry bundle is the 3-field flat shape -- no `Hyper`, no
    # `Normal`, since shell 3 is never hyperboloidal.
    nr3_alloc = params.inner_shell ? params.nr3 : 1
    na3_alloc = params.inner_shell ? params.na3 : 1
    Os3 = ntuple(_ -> CPUCellArray{S}(undef, 6, nr3_alloc, na3_alloc, na3_alloc), rc)
    # Shell 3's SHIFTED-FLUX state, W = (psi, psi_i - v_i*Pi, Pi - v.psi).
    # The co-moving grid velocity is a SHIFT (Dailey IBVP Eqs 1-3), so it
    # belongs inside the divergence flux rather than added afterwards as
    # +v.grad(U). Evaluating the STOCK flux selectors on W reproduces the
    # shifted fluxes exactly (verified to 1.1e-15), so no selector, signature
    # or kernel-argument type changes -- only this one extra register.
    # APPENDED, never inserted: see the invariant at the top of this file.
    Ws3 = CPUCellArray{S}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    Λ3             = CPUCellArray{BoundaryPoint}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    Λi3            = CPUCellArray{SVector{9,Data.Number}}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    SqrtDetMetric3 = CPUCellArray{Data.Number}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    Λgeom3 = (Λ=Λ3, Λi=Λi3, SqrtDetMetric=SqrtDetMetric3)

    # Donor states at the Cartesian cut points, for the non-conforming
    # interface (InterfaceExcisionBC). Three arrays, one per axis family,
    # indexed (crossing, transverse, transverse).
    #
    # Allocated FULL SIZE even when unused, unlike the shell registers'
    # 1-deep placeholder idiom, and deliberately: SAT_in reads
    # `Dx[1..2, yi, zi]` unconditionally on every band point, so a 1-deep
    # placeholder would be indexed out of bounds. Reading a zeroed full-size
    # array instead keeps the footprint uniform and branch-free -- the GPU
    # rule in src/backend.jl -- and costs ~6 MB at n=160 against the run's
    # ~1.2 GB.
    #
    # `n_crossings` is a parameter, NOT the literal 2: a line meets the
    # two-sphere geometry up to 4 times.
    #
    # `tau` rides alongside in the SAME shape and is read with the SAME index
    # arithmetic: the per-crossing penalty rescaling the moment fit requires
    # (`w_fit/w_nat`) is per-crossing, and the two crossings on a line have
    # DIFFERENT ratios -- so unlike the shell side, it cannot be applied as one
    # scalar outside the penalty. Ones, so an unfitted or shell-less run is
    # bit-identically unaffected.
    ncr = params.n_crossings
    Ubar = (U   = ntuple(_ -> CPUCellArray{S}(undef, ncr, n, n), 3),
            tau = ntuple(_ -> CPUCellArray{Data.Number}(undef, ncr, n, n), 3))
    for D in Ubar.U, i in eachindex(D); D[i] = zero(S); end
    for R in Ubar.tau, i in eachindex(R); R[i] = one(Data.Number); end

    # Shell 4 -- the SECOND body-fitted shell, for the two-sphere geometry.
    # Same shape, same extents, same placeholder idiom; the two shells are the
    # SAME geometry at different centres, which is why everything downstream
    # loops over them instead of branching. Sized to 1 unless the geometry
    # actually has two bodies, so the one-sphere path allocates nothing extra.
    # APPENDED, never inserted.
    nr4_alloc = params.inner_shell && params.n_shells >= 2 ? params.nr3 : 1
    na4_alloc = params.inner_shell && params.n_shells >= 2 ? params.na3 : 1
    Os4 = ntuple(_ -> CPUCellArray{S}(undef, 6, nr4_alloc, na4_alloc, na4_alloc), rc)
    Ws4 = CPUCellArray{S}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    Λ4             = CPUCellArray{BoundaryPoint}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    Λi4            = CPUCellArray{SVector{9,Data.Number}}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    SqrtDetMetric4 = CPUCellArray{Data.Number}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    Λgeom4 = (Λ=Λ4, Λi=Λi4, SqrtDetMetric=SqrtDetMetric4)

    return (Us=Us, Os=Os, Λgeom=Λgeom, Φ=Φ, Os2=Os2, Λgeom2=Λgeom2,
            Os3=Os3, Λgeom3=Λgeom3, Ubar=Ubar, Ws3=Ws3,
            Os4=Os4, Λgeom4=Λgeom4, Ws4=Ws4)

end

"""
    GPU_allocations(alg::AbstractRKAlgorithm, params)

GPU counterpart of `CPU_allocations`: allocates the same GPU-resident
register set, plus matching CPU staging buffers (`*_CPU`) used to avoid
scalar indexing into GPU-resident arrays during setup. Returns a NamedTuple
`(; Us, Os, Λgeom, Φ, U_CPU, O_CPU, Λgeom_CPU, Φ_CPU, Os2, Λgeom2, O2_CPU,
Λgeom2_CPU, Os3, Λgeom3, O3_CPU, Λgeom3_CPU)` -- see the field-order
invariant at the top of this file.
"""
@inline function GPU_allocations(alg::AbstractRKAlgorithm, params; S::Type{<:StateVector}=ScalarState)

    @unpack n, nr, nr2, embedded_layer = params
    rc = register_count(alg)

    # Holds main memory in the center bulk of the domain
    Us = ntuple(_ -> CuCellArray{S}(undef, n, n, n), rc)

    # Holds the outer blocks of the domain
    Os = ntuple(_ -> CuCellArray{S}(undef, 6, nr, n, n), rc)

    # CPU scratch memory to avoid scalar indexing on GPU
    U_CPU = CPUCellArray{S}(undef, n, n, n)
    O_CPU = CPUCellArray{S}(undef, 6, nr, n, n)

    # Holds Jacobians for the outer domain blocks, plus the static geometry
    # derived from them -- see the CPU_allocations comment above and
    # outer_geometry() (src/types.jl). Bundled into one NamedTuple (GPU-
    # resident and CPU-staging versions) for the same reason as above.
    Λ                 = CuCellArray{BoundaryPoint}(undef, 6, nr, n, n)
    Λ_CPU             = CPUCellArray{BoundaryPoint}(undef, 6, nr, n, n)
    Λi                = CuCellArray{SVector{9,Data.Number}}(undef, 6, nr, n, n)
    Λi_CPU            = CPUCellArray{SVector{9,Data.Number}}(undef, 6, nr, n, n)
    SqrtDetMetric     = CuCellArray{Data.Number}(undef, 6, nr, n, n)
    SqrtDetMetric_CPU = CPUCellArray{Data.Number}(undef, 6, nr, n, n)
    neh = embedded_layer ? (6,nr,n,n) : (1,1,1,1)
    Hyper         = CuCellArray{HyperboloidalCoefficients}(undef,neh...)
    Hyper_CPU     = CPUCellArray{HyperboloidalCoefficients}(undef,neh...)
    Normal         = CuCellArray{SVector{3,Data.Number}}(undef,neh...)
    Normal_CPU     = CPUCellArray{SVector{3,Data.Number}}(undef,neh...)
    Λgeom     = (Λ=Λ,     Λi=Λi,     SqrtDetMetric=SqrtDetMetric,
                 Hyper=Hyper, Normal=Normal)
    Λgeom_CPU = (Λ=Λ_CPU, Λi=Λi_CPU, SqrtDetMetric=SqrtDetMetric_CPU,
                 Hyper=Hyper_CPU, Normal=Normal_CPU)

    # Second outer block layer -- see the CPU_allocations comment above for
    # the full rationale (same 1-deep-when-disabled sizing).
    nr2_alloc = params.outer_layers ? nr2 : 1
    Os2 = ntuple(_ -> CuCellArray{S}(undef, 6, nr2_alloc, n, n), rc)
    O2_CPU = CPUCellArray{S}(undef, 6, nr2_alloc, n, n)
    Λ2                 = CuCellArray{BoundaryPoint}(undef, 6, nr2_alloc, n, n)
    Λ2_CPU             = CPUCellArray{BoundaryPoint}(undef, 6, nr2_alloc, n, n)
    Λi2                = CuCellArray{SVector{9,Data.Number}}(undef, 6, nr2_alloc, n, n)
    Λi2_CPU            = CPUCellArray{SVector{9,Data.Number}}(undef, 6, nr2_alloc, n, n)
    SqrtDetMetric2     = CuCellArray{Data.Number}(undef, 6, nr2_alloc, n, n)
    SqrtDetMetric2_CPU = CPUCellArray{Data.Number}(undef, 6, nr2_alloc, n, n)
    nrh            = params.hyperboloidal_layer && !embedded_layer ? nr2 : 1
    Hyper2         = CuCellArray{HyperboloidalCoefficients}(undef, nrh)
    Hyper2_CPU     = CPUCellArray{HyperboloidalCoefficients}(undef, nrh)
    Λgeom2     = (Λ=Λ2,     Λi=Λi2,     SqrtDetMetric=SqrtDetMetric2,     Hyper=Hyper2)
    Λgeom2_CPU = (Λ=Λ2_CPU, Λi=Λi2_CPU, SqrtDetMetric=SqrtDetMetric2_CPU, Hyper=Hyper2_CPU)

    # Holds the excision boundary's level-set value in the central domain --
    # just the scalar φ, not a full StateVector (its gradient and one other
    # field were never read anywhere in the codebase).
    Φ = CuCellArray{Data.Number}(undef, n, n, n)
    Φ_CPU = CPUCellArray{Data.Number}(undef, n, n, n)

    # Shell 3 -- see the CPU_allocations comment above for the full rationale
    # (1-deep-when-disabled sizing, `na3` angular extent, 3-field bundle).
    # APPENDED, never inserted.
    nr3_alloc = params.inner_shell ? params.nr3 : 1
    na3_alloc = params.inner_shell ? params.na3 : 1
    Os3 = ntuple(_ -> CuCellArray{S}(undef, 6, nr3_alloc, na3_alloc, na3_alloc), rc)
    # See the CPU allocator for why this exists. APPENDED, never inserted.
    Ws3 = CuCellArray{S}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    O3_CPU = CPUCellArray{S}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    Λ3                 = CuCellArray{BoundaryPoint}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    Λ3_CPU             = CPUCellArray{BoundaryPoint}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    Λi3                = CuCellArray{SVector{9,Data.Number}}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    Λi3_CPU            = CPUCellArray{SVector{9,Data.Number}}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    SqrtDetMetric3     = CuCellArray{Data.Number}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    SqrtDetMetric3_CPU = CPUCellArray{Data.Number}(undef, 6, nr3_alloc, na3_alloc, na3_alloc)
    Λgeom3     = (Λ=Λ3,     Λi=Λi3,     SqrtDetMetric=SqrtDetMetric3)
    Λgeom3_CPU = (Λ=Λ3_CPU, Λi=Λi3_CPU, SqrtDetMetric=SqrtDetMetric3_CPU)

    # Donor states at the Cartesian cut points, for the non-conforming
    # interface (InterfaceExcisionBC). Three arrays, one per axis family,
    # indexed (crossing, transverse, transverse).
    #
    # Allocated FULL SIZE even when unused, unlike the shell registers'
    # 1-deep placeholder idiom, and deliberately: SAT_in reads
    # `Dx[1..2, yi, zi]` unconditionally on every band point, so a 1-deep
    # placeholder would be indexed out of bounds. Reading a zeroed full-size
    # array instead keeps the footprint uniform and branch-free -- the GPU
    # rule in src/backend.jl -- and costs ~6 MB at n=160 against the run's
    # ~1.2 GB.
    #
    # `n_crossings` is a parameter, NOT the literal 2: a line meets the
    # two-sphere geometry up to 4 times.
    # See CPU_allocations for why `tau` rides alongside in the same shape.
    ncr = params.n_crossings
    Ubar     = (U   = ntuple(_ -> CuCellArray{S}(undef, ncr, n, n), 3),
                tau = ntuple(_ -> CuCellArray{Data.Number}(undef, ncr, n, n), 3))
    Ubar_CPU = (U   = ntuple(_ -> CPUCellArray{S}(undef, ncr, n, n), 3),
                tau = ntuple(_ -> CPUCellArray{Data.Number}(undef, ncr, n, n), 3))
    for D in Ubar_CPU.U,   i in eachindex(D); D[i] = zero(S); end
    for R in Ubar_CPU.tau, i in eachindex(R); R[i] = one(Data.Number); end
    for k in 1:3
        copy!(Ubar.U[k].data,   Ubar_CPU.U[k].data)
        copy!(Ubar.tau[k].data, Ubar_CPU.tau[k].data)
    end

    # Shell 4 -- the SECOND body-fitted shell. See the CPU allocator.
    # APPENDED, never inserted.
    nr4_alloc = params.inner_shell && params.n_shells >= 2 ? params.nr3 : 1
    na4_alloc = params.inner_shell && params.n_shells >= 2 ? params.na3 : 1
    Os4 = ntuple(_ -> CuCellArray{S}(undef, 6, nr4_alloc, na4_alloc, na4_alloc), rc)
    Ws4 = CuCellArray{S}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    O4_CPU = CPUCellArray{S}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    Λ4                 = CuCellArray{BoundaryPoint}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    Λ4_CPU             = CPUCellArray{BoundaryPoint}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    Λi4                = CuCellArray{SVector{9,Data.Number}}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    Λi4_CPU            = CPUCellArray{SVector{9,Data.Number}}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    SqrtDetMetric4     = CuCellArray{Data.Number}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    SqrtDetMetric4_CPU = CPUCellArray{Data.Number}(undef, 6, nr4_alloc, na4_alloc, na4_alloc)
    Λgeom4     = (Λ=Λ4,     Λi=Λi4,     SqrtDetMetric=SqrtDetMetric4)
    Λgeom4_CPU = (Λ=Λ4_CPU, Λi=Λi4_CPU, SqrtDetMetric=SqrtDetMetric4_CPU)

    return (Us=Us, Os=Os, Λgeom=Λgeom, Φ=Φ,
            U_CPU=U_CPU, O_CPU=O_CPU, Λgeom_CPU=Λgeom_CPU, Φ_CPU=Φ_CPU,
            Os2=Os2, Λgeom2=Λgeom2, O2_CPU=O2_CPU, Λgeom2_CPU=Λgeom2_CPU,
            Os3=Os3, Λgeom3=Λgeom3, O3_CPU=O3_CPU, Λgeom3_CPU=Λgeom3_CPU,
            Ubar=Ubar, Ubar_CPU=Ubar_CPU, Ws3=Ws3,
            Os4=Os4, Λgeom4=Λgeom4, O4_CPU=O4_CPU, Λgeom4_CPU=Λgeom4_CPU, Ws4=Ws4)

end
