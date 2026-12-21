# Cubed-sphere face/edge/corner connectivity: describes how the 6 outer
# cubed-sphere blocks connect to each other and to the inner cube's 6 faces,
# so the sync kernels (src/core/sync.jl) know which index on one side
# corresponds to which index on the other.

# ------------------------------------------------------------
# Edge numbering convention
#
#   1 = top
#   2 = right
#   3 = bottom
#   4 = left
# ------------------------------------------------------------

# ------------------------------------------------------------
# Coordinate transforms
#
# We encode:
#
#   p' = ap*pi + bp*qi + cp0 + cpn*n
#   q' = aq*pi + bq*qi + cq0 + cqn*n
#
# ------------------------------------------------------------

struct InnerFaceConnection

    px::Int8
    py::Int8
    pz::Int8
    pflip::Int8

    qx::Int8
    qy::Int8
    qz::Int8
    qflip::Int8

end

struct OuterFaceConnection
    block1::Int8
    edge::Int8

    block2::Int8

    ap::Int8
    bp::Int8
    cp0::Int8
    cpn::Int8

    aq::Int8
    bq::Int8
    cq0::Int8
    cqn::Int8
end

struct InnerEdgeConnection
    block::Int8

    pi1::Int8
    p0::Int8
    pn::Int8

    qi1::Int8
    q0::Int8
    qn::Int8
end

"""
    map_face_indices(c::OuterFaceConnection, ρi, pi, qi, n)

Maps a transverse `(pi,qi)` index on one outer block's face to the
corresponding index on the connected block, per `c`'s affine transform.
"""
@inline function map_face_indices(c::OuterFaceConnection, ρi, pi, qi, n)

    p2 = c.ap*pi + c.bp*qi + c.cp0 + c.cpn*n

    q2 = c.aq*pi + c.bq*qi + c.cq0 + c.cqn*n

    return (c.block1, ρi, pi, qi), (c.block2, ρi, p2, q2)
end

const OUTER_FACE_MAP = (

    OuterFaceConnection(1, 1, 4, 1,0,0,0, 0,0,1,0),     #  1 → 4
    OuterFaceConnection(1, 2, 5, 0,1,0,0, 0,0,0,1),     #  1 → 5
    OuterFaceConnection(1, 3, 3, 1,0,0,0, 0,0,0,1),     #  1 → 3
    OuterFaceConnection(1, 4, 2, 0,-1,1,1, 0,0,0,1),    #  1 → 2

    OuterFaceConnection(2, 2,  3, 0,0,1,0, 0,1,0,0),    #  2 → 3
    OuterFaceConnection(2, 3,  6, 0,0,1,0, 1,0,0,0),    #  2 → 6
    OuterFaceConnection(2, 4,  4, 0,0,1,0, 0,-1,1,1),   #  2 → 4

    OuterFaceConnection(3, 2,  5, 0,0,1,0, 0,1,0,0),    #  3 → 5
    OuterFaceConnection(3, 3,  6, 1,0,0,0, 0,0,0,1),    #  3 → 6

    OuterFaceConnection(4, 1,  6, 1,0,0,0, 0,0,1,0),    #  4 → 6
    OuterFaceConnection(4, 2,  5, 0,0,0,1, 0,-1,1,1),   #  4 → 5

    OuterFaceConnection(5, 3,  6, 0,0,0,1, -1,0,1,1)    #  5 → 6

)

# Edge number on block 2 for each OUTER_FACE_MAP entry. The original
# connection record only stored block 1's edge because the flat sync path
# treated every transverse edge as :p. Hyperboloidal characteristic SATs
# need the actual p/q-normal coordinate on both sides.
const OUTER_FACE_EDGE2 = (3,1,1,1,4,4,4,4,1,3,2,2)

# HOST ONLY. `edge` is a runtime value, so this returns Union{Val{:p},Val{:q}}
# -- a *type*, chosen at run time. Feeding that union into a @parallel call
# makes inference union-split the launch site into one specialization per
# combination; on the CPU backend @parallel is an ordinary loop and the split
# costs nothing, but on the GPU backend every branch drags in a complete
# cufunction/pack_arguments pipeline. Twelve seams times two sides across
# several launchers put enough of those into one inlined host function to
# segfault Julia's own JIT (LLVM LazyCallGraph) before a single kernel ran.
#
# So: resolve this on the host, immediately, into something concrete --
# `axis_op(op, outer_edge_axis(edge))` collapses back to one type whenever the
# p and q operators coincide -- and hand kernels `outer_edge_column` instead.
# Never pass the Val itself across a @parallel boundary.
#
# Residual case: an OuterDirectionalOperator whose p and q schemes are
# genuinely different types does not collapse, and its seam launchers still
# specialize four ways. That is no worse than before, and far below the count
# that broke the JIT, but it is the configuration to suspect first if this
# ever resurfaces. Resolving per column inside the kernel instead would make
# it one launch unconditionally, at the cost of duplicating the SAT body per
# branch -- rejected here because that raises GPU register pressure, which is
# its own launch-failure mode.
@inline outer_edge_axis(edge) = edge == 1 || edge == 3 ? Val(:q) : Val(:p)

# GPU-safe counterpart of outer_edge_axis: the same p/q choice as a plain
# integer column index into the flattened 9-component inverse Jacobian
# (1=radial, 2=p, 3=q), so it crosses into a kernel as a value rather than a
# type. See _inverse_jacobian_column (src/core/boundary.jl).
@inline outer_edge_column(edge) = edge == 1 || edge == 3 ? 3 : 2

@inline outer_edge_sign(edge) = edge == 1 || edge == 2 ? 1 : -1

const OUTER_FACE_NORMALS = (

    ( -1,  0,  -1),   #  1 → 4   x + z = 0
    ( -1, -1,   0),   #  1 → 5   x + y = 0
    ( -1,  0,   1),   #  1 → 3   x - z = 0
    ( -1,  1,   0),   #  1 → 2   x - y = 0

    ( 0,  -1,   1),   #  2 → 3   y - z = 0
    ( -1, -1,  0),    #  2 → 6   x + y = 0
    ( 0,  -1,  -1),   #  2 → 4   y + z = 0

    ( 0,  -1,  -1),   #  3 → 5   y + z = 0
    ( -1,  0,  -1),   #  3 → 6   x + z = 0

    ( -1,  0,  1),    #  4 → 6   x - z = 0
    ( 0,  -1,  1),    #  4 → 5   y - z = 0

    ( -1, 1,  0)      #  5 → 6   x - y = 0

)

"""
    map_face_indices(c::InnerFaceConnection, face, xi, yi, zi, n)

Maps an inner-cube boundary index `(xi,yi,zi)` to the corresponding
transverse `(pi,qi)` index on the connected outer block's inner ring.
"""
@inline function map_face_indices(c::InnerFaceConnection, face, xi, yi, zi,n)

    pi = c.px*xi + c.py*yi + c.pz*zi + c.pflip*(n+1)

    qi = c.qx*xi + c.qy*yi + c.qz*zi + c.qflip*(n+1)

    return (xi, yi, zi), (face, 1, pi, qi)
end

const INNER_FACE_MAP = (

    InnerFaceConnection(0,-1,0,1,  0,0,-1,1),    #  face 1 → block 1
    InnerFaceConnection(0,0,1,0,    1,0,0,0),    #  face 2 → block 2
    InnerFaceConnection(0,-1,0,1,   1,0,0,0),    #  face 3 → block 3
    InnerFaceConnection(0,-1,0,1,  -1,0,0,1),    #  face 4 → block 4
    InnerFaceConnection(0,0,-1,1,   1,0,0,0),    #  face 5 → block 5
    InnerFaceConnection(0,-1,0,1,   0,0,1,0)     #  face 6 → block 6
)

# Edge/corner connectivity below (OUTER_EDGE_MAP/INNER_EDGE_MAP/
# map_edge_indices/map_corner_indices) is not currently called from any sync
# kernel -- face-to-face stitching (above) is what's live; kept here as
# ready-made geometry data for edge/corner-aware treatment if that's needed.

const OUTER_EDGE_MAP = (

((1,0,1),(2,0,1),(4,0,0)),
((1,1,1),(5,1,1),(4,1,0)),
((1,1,0),(3,1,1),(5,0,1)),
((1,0,0),(2,1,1),(3,0,1)),
((6,0,1),(3,0,0),(2,1,0)),
((6,1,1),(3,1,0),(5,0,0)),
((6,1,0),(4,1,1),(5,1,0)),
((6,0,0),(4,0,1),(2,0,0))

)

@inline function map_edge_indices(c, ρi, n)

    c1,c2,c3 = c

    inds1 = (c1[1], ρi, 1 + c1[2]*(n-1), 1 + c1[3]*(n-1))
    inds2 = (c2[1], ρi, 1 + c2[2]*(n-1), 1 + c2[3]*(n-1))
    inds3 = (c3[1], ρi, 1 + c3[2]*(n-1), 1 + c3[3]*(n-1))

    return (inds1, inds2, inds3)
end


const INNER_EDGE_MAP = (

(InnerEdgeConnection(1, -1,1,1,  0,0,1), InnerEdgeConnection(4, -1,1,1,  0,1,0)),
(InnerEdgeConnection(1,  0,0,1, -1,1,1), InnerEdgeConnection(5, -1,1,1,  0,0,1)),
(InnerEdgeConnection(1, -1,1,1,  0,1,0), InnerEdgeConnection(3, -1,1,1,  0,0,1)),
(InnerEdgeConnection(1,  0,1,0, -1,1,1), InnerEdgeConnection(2,  1,0,0,  0,0,1)),

(InnerEdgeConnection(2,  0,1,0, 1,0,0), InnerEdgeConnection(4,  0,1,0, -1,1,1)),
(InnerEdgeConnection(2,  0,0,1, 1,0,0), InnerEdgeConnection(3,  0,1,0,  1,0,0)),
(InnerEdgeConnection(3,  0,0,1, 1,0,0), InnerEdgeConnection(5,  0,1,0,  1,0,0)),
(InnerEdgeConnection(5,  0,0,1, 1,0,0), InnerEdgeConnection(4,  0,0,1, -1,1,1)),

(InnerEdgeConnection(6, -1,1,1, 0,0,1), InnerEdgeConnection(3, -1,1,1, 0,1,0)),
(InnerEdgeConnection(6,  0,0,1, 1,0,0), InnerEdgeConnection(5, -1,1,1, 0,1,0)),
(InnerEdgeConnection(6, -1,1,1, 0,1,0), InnerEdgeConnection(4, -1,1,1, 0,0,1)),
(InnerEdgeConnection(6,  0,1,0, 1,0,0), InnerEdgeConnection(2,  1,0,0, 0,1,0))

)

@inline function map_edge_indices(c1::InnerEdgeConnection,c2::InnerEdgeConnection,i1,n)

    inds2 = (c1.block, 1, i1*c1.pi1 + c1.p0 + c1.pn*n, i1*c1.qi1 + c1.q0 + c1.qn*n)
    inds3 = (c2.block, 1, i1*c2.pi1 + c2.p0 + c2.pn*n, i1*c2.qi1 + c2.q0 + c2.qn*n)

    return (inds2, inds3)
end

@inline function map_corner_indices(corner_index,n)

    inds = (
        ((n,n,1),(1,1,1,n),(2,1,1,n),(4,1,1,1)),
        ((n,1,1),(1,1,n,n),(5,1,n,n),(4,1,n,1)),
        ((n,1,n),(1,1,n,1),(5,1,1,n),(3,1,n,n)),
        ((n,n,n),(1,1,1,1),(2,1,n,n),(3,1,1,n)),

        ((1,n,n),(6,1,1,n),(2,1,n,1),(3,1,1,1)),
        ((1,1,n),(6,1,n,n),(3,1,n,1),(5,1,1,1)),
        ((1,1,1),(6,1,n,1),(4,1,n,n),(5,1,n,1)),
        ((1,n,1),(6,1,1,1),(4,1,1,n),(2,1,1,1))

    )[corner_index]

    return inds
end
