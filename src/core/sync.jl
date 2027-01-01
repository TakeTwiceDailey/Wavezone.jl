# Face-to-face stitching kernels (inner cube <-> outer shell, and outer
# shell block <-> block). Neither depends on the analytic solution, so no
# `ic` threading is needed here.

@inline _inner_axis_of((sx,sy,sz)) = sx != 0 ? Val(:x) : sy != 0 ? Val(:y) : Val(:z)

@inline function _outer_interface_covector(point,edge)
    if edge == 1
        return interface_boundary_covector(point,Val(:q),1)
    elseif edge == 2
        return interface_boundary_covector(point,Val(:p),1)
    elseif edge == 3
        return interface_boundary_covector(point,Val(:q),-1)
    else
        return interface_boundary_covector(point,Val(:p),-1)
    end
end

"""
    inner_face_sync!(op_inner, op_outer, Os, Us, Φ, Λ, params, face_index)

SAT interface stitching across one of the 6 inner-cube/outer-shell seams
(`face_index`), applying the two-sided `SAT_interface` correction to both
the inner cube's boundary face and the outer shell's inner ring. `Φ` is the
excision level set: a grid line from the face to a nearby excised surface can
take a narrower operator, whose norm the penalty then uses.
"""
@parallel_indices (i1,i2) function inner_face_sync!(op_inner,op_outer,Os,Us,Φ,Λ,params,face_index)

    @unpack n,h,l = params

    U  = Us[1]
    Uf = Us[end]

    O  = Os[1]
    Of = Os[end]

    connection = INNER_FACE_MAP[face_index]

    xi,yi,zi = ((n,i1,i2),(i1,n,i2),(i1,i2,n),(i1,i2,1),(i1,1,i2),(1,i1,i2))[face_index]

    s = ((1,0,0),(0,1,0),(0,0,1),(0,0,-1),(0,-1,0),(-1,0,0))[face_index]

    inds1,inds2 = map_face_indices(connection,face_index,xi,yi,zi,n)

    U1 = U[inds1...]
    O2 = O[inds2...]

    # U1's Cartesian coordinate covector is the unit face normal. On the
    # shell side the blended map is nonorthogonal away from face centers, so
    # the outward boundary covector is -grad(s), not -Xs/|Xs| and not a
    # vector of magnitude 1/|Xs|.
    cube_covector = ThreeVector(s)
    shell_covector = interface_boundary_covector(Λ[inds2...],Val(:radial),-1)
    ratio = s[1] != 0 ? face_norm_ratio(op_inner,Φ,inds1,Val(1),params) :
            s[2] != 0 ? face_norm_ratio(op_inner,Φ,inds1,Val(2),params) :
                        face_norm_ratio(op_inner,Φ,inds1,Val(3),params)
    Uf[inds1...] += ratio .* SAT_interface(axis_op(op_inner,_inner_axis_of(s)),U1,O2,
                                           cube_covector,params)
    Of[inds2...] += SAT_interface(axis_op(op_outer,Val(:radial)),O2,U1,
                                  shell_covector,params)


    return
end


"""
    outer_face_sync_kernel!(op1, op2, Os, Λ, params, face_index)

SAT interface stitching across one of the 12 block-to-block seams between
adjacent outer cubed-sphere blocks (`face_index`), along the transverse
(p/q) direction. `op1`/`op2` are each side's already-resolved p or q
operator -- resolved by the launcher, on the host, never here (see
`outer_edge_axis`, src/domain/connections.jl).
"""
@parallel_indices (ri,i1) function outer_face_sync_kernel!(
        op1,op2,Os,Λ,params,angular_extent,face_index,vb)

    O  = Os[1]
    Of = Os[end]

    connection = OUTER_FACE_MAP[face_index]

    pi,qi = ((i1,angular_extent),(angular_extent,i1),(i1,1),(1,i1))[connection.edge]

    inds1,inds2 = map_face_indices(connection,ri,pi,qi,angular_extent)

    O1 = O[inds1...]
    O2 = O[inds2...]

    # Both sides are outer-shell, stitched along their actual transverse
    # coordinate boundaries. Their reciprocal-basis covectors give both the
    # physical normals and the side-specific SBP lifting magnitudes. Resolve
    # the actual p/q operator independently on each side; this also supports
    # OuterDirectionalOperator configurations with distinct p and q schemes.
    P1 = Λ[inds1...]
    covector1 = _outer_interface_covector(P1,connection.edge)
    covector2 = _outer_interface_covector(Λ[inds2...],OUTER_FACE_EDGE2[face_index])
    # Local γ2 at the seam point (setup position: both patches of a body shell
    # co-move, and the outer shells are static). Both sides share the point.
    γ2 = params.con_damp*damp_scale_shell(params.damp_peak,params,P1.x)
    # ⚠ `vb` IS THE PATCH'S OWN SHIFT, NOT THE SEAM'S MOTION, and the
    # distinction is the whole reason this argument exists. The two patches do
    # not move relative to ONE ANOTHER, which is why this seam was left alone --
    # but that is the wrong test. What decides whether a family needs a
    # condition is whether the PDE's characteristic speeds are shifted, and in a
    # co-moving patch they are: c⊥ = -s_seam·β is nonzero for any seam whose
    # normal is not perpendicular to v, however stationary the seam itself is.
    #
    # Being an INTERNAL interface, the data for every incoming family is the
    # neighbour patch's own state -- numerical, already in hand, no transfer.
    # `vb` is zero for the static outer shells, so they are untouched.
    Of[inds1...] += SAT_interface(op1,O1,O2,covector1,params,vb,γ2)
    Of[inds2...] += SAT_interface(op2,O2,O1,covector2,params,vb,γ2)


    return
end

"""Launch one ordinary Cauchy-shell angular SAT with resolved p/q axes."""
@inline function launch_outer_face_sync!(
        op_outer,Os,Λ,params,radial_extent,angular_extent,face_index,
        vb=ThreeVector(zero(Data.Number),zero(Data.Number),zero(Data.Number)))
    edge1 = OUTER_FACE_MAP[face_index].edge
    edge2 = OUTER_FACE_EDGE2[face_index]
    # Resolved here, on the host, so the kernel's argument types do not depend
    # on the run-time edge -- see outer_edge_axis (src/domain/connections.jl).
    op1,op2 = axis_op(op_outer,outer_edge_axis(edge1)),
              axis_op(op_outer,outer_edge_axis(edge2))
    @parallel (1:radial_extent,1:angular_extent) outer_face_sync_kernel!(
        op1,op2,Os,Λ,params,angular_extent,face_index,vb)
    return
end

"""
    hyperboloidal_outer_face_sync_kernel!(...)

Two-sided characteristic SAT across one angular patch seam of the
hyperboloidal layer. Unlike the flat path, each side uses its actual
p/q edge and the corresponding inverse-Jacobian normal.
"""
@parallel_indices (ri,i1) function hyperboloidal_outer_face_sync_kernel!(op1,op2,Os,Λi,C,
        params,angular_extent,face_index,col1,side1,col2,side2)
    H = Os[1]
    Hf = Os[end]
    connection = OUTER_FACE_MAP[face_index]
    pi,qi = ((i1,angular_extent),(angular_extent,i1),(i1,1),(1,i1))[connection.edge]
    inds1,inds2 = map_face_indices(connection,ri,pi,qi,angular_extent)

    U1 = H[inds1...]
    U2 = H[inds2...]
    Λi1 = Λi[inds1...]
    Λi2 = Λi[inds2...]
    Cxyz = C[ri]

    Hf[inds1...] += SAT_hyperboloidal_interface(op1,U1,U2,Cxyz,Cxyz,Λi1,Λi2,col1,side1,params)
    Hf[inds2...] += SAT_hyperboloidal_interface(op2,U2,U1,Cxyz,Cxyz,Λi2,Λi1,col2,side2,params)
    return
end

"""Host launcher resolving both sides' p/q edge metadata before the kernel."""
@inline function launch_hyperboloidal_outer_face_sync!(op_outer,Os,Λi,C,params,face_index)
    @unpack n,nr2 = params
    edge1 = OUTER_FACE_MAP[face_index].edge
    edge2 = OUTER_FACE_EDGE2[face_index]
    # Operators resolved on the host, columns passed as values: both keep the
    # kernel's signature independent of the run-time edge. See
    # outer_edge_axis (src/domain/connections.jl).
    op1,op2 = axis_op(op_outer,outer_edge_axis(edge1)),
              axis_op(op_outer,outer_edge_axis(edge2))
    col1,col2 = outer_edge_column(edge1),outer_edge_column(edge2)
    side1,side2 = outer_edge_sign(edge1),outer_edge_sign(edge2)
    @parallel (1:nr2,1:n) hyperboloidal_outer_face_sync_kernel!(op1,op2,Os,Λi,C,params,n,face_index,col1,side1,col2,side2)
    return
end

"""
    embedded_hyperboloidal_outer_face_sync_kernel!(...)

Angular patch SAT for an embedded layer in shell 1. Both the stationary
coefficients and the physical compact-radial normal are pointwise fields,
because `rho=|X(s,p,q)|` is not constant on a logical radial plane of the
cube-to-sphere transition map.
"""
@parallel_indices (ri,i1) function embedded_hyperboloidal_outer_face_sync_kernel!(
        op1,op2,Os,Λi,C,N,params,angular_extent,face_index,col1,side1,col2,side2)
    H = Os[1]
    Hf = Os[end]
    connection = OUTER_FACE_MAP[face_index]
    pi,qi = ((i1,angular_extent),(angular_extent,i1),(i1,1),(1,i1))[connection.edge]
    inds1,inds2 = map_face_indices(connection,ri,pi,qi,angular_extent)

    U1,U2 = H[inds1...],H[inds2...]
    C1,C2 = C[inds1...],C[inds2...]
    N1,N2 = N[inds1...],N[inds2...]
    Λi1,Λi2 = Λi[inds1...],Λi[inds2...]

    Hf[inds1...] += SAT_hyperboloidal_interface_normal(
        op1,U1,U2,C1,C2,N1,N2,Λi1,col1,side1,
        params)
    Hf[inds2...] += SAT_hyperboloidal_interface_normal(
        op2,U2,U1,C2,C1,N2,N1,Λi2,col2,side2,
        params)
    return
end

"""Launch one embedded-layer angular patch SAT with resolved edge metadata."""
@inline function launch_embedded_hyperboloidal_outer_face_sync!(
        op_outer,Os,Λi,C,N,params,face_index)
    @unpack n,nr = params
    edge1 = OUTER_FACE_MAP[face_index].edge
    edge2 = OUTER_FACE_EDGE2[face_index]
    # Operators resolved on the host, columns passed as values: both keep the
    # kernel's signature independent of the run-time edge. See
    # outer_edge_axis (src/domain/connections.jl).
    op1,op2 = axis_op(op_outer,outer_edge_axis(edge1)),
              axis_op(op_outer,outer_edge_axis(edge2))
    col1,col2 = outer_edge_column(edge1),outer_edge_column(edge2)
    side1,side2 = outer_edge_sign(edge1),outer_edge_sign(edge2)
    @parallel (1:nr,1:n) embedded_hyperboloidal_outer_face_sync_kernel!(
        op1,op2,Os,Λi,C,N,params,n,face_index,col1,side1,col2,side2)
    return
end

# Shell 1 (Os1, r∈[l/2,Rout]) <-> shell 2 (Os2, r∈[Rout,Rout2]) radial seam,
# gated behind params.outer_layers.
# Simpler than inner_face_sync!'s cube-to-sphere seam -- both sides already
# share the identical (block,ri,pi,qi) angular tiling (same 6 cube faces,
# same p,q logical range), so there's no index reprojection to do: shell 1's
# outer ring (ri=nr) sits directly across from shell 2's inner ring (ri=1)
# at the same (block,pi,qi). Each side supplies its own outward-oriented
# reciprocal radial basis vector: +grad(s) for shell 1 and -grad(s) for shell
# 2. This gives the same radial directions used previously while retaining
# the correct side-specific grid lifting factors.
"""
    outer_shell_sync!(op1, op2, Os1, Os2, Λ1, Λ2, params, block)

SAT interface stitching across the shell-1/shell-2 radial seam (shell 1's
outer ring against shell 2's inner ring), when `params.outer_layers` is
enabled.
"""
@parallel_indices (pi,qi) function outer_shell_sync!(op1,op2,Os1,Os2,Λ1,Λ2,params,block)

    @unpack nr = params

    O1  = Os1[1]; Of1 = Os1[end]
    O2  = Os2[1]; Of2 = Os2[end]

    inds1 = (block, nr, pi, qi)
    inds2 = (block, 1,  pi, qi)

    U1 = O1[inds1...]
    U2 = O2[inds2...]

    Λ1xyz = Λ1[inds1...]
    Λ2xyz = Λ2[inds2...]

    covector1 = interface_boundary_covector(Λ1xyz,Val(:radial),1)
    covector2 = interface_boundary_covector(Λ2xyz,Val(:radial),-1)

    Of1[inds1...] += SAT_interface(axis_op(op1,Val(:radial)),U1,U2,covector1,params)
    Of2[inds2...] += SAT_interface(axis_op(op2,Val(:radial)),U2,U1,covector2,params)

    return
end
