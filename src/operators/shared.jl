# Index arithmetic shared by every spatial operator: which row of an
# operator's coefficient tables applies at grid index i, given how close i
# is to a boundary (plain or embedded). Depends only on grid indices and the
# operator's boundary_width, not on any operator-specific coefficients.
#
# `zero_interpolation` (defined per-operator, used by find_boundary in
# src/domain/cubed_sphere.jl) is a related but distinct piece of index
# arithmetic that is NOT shared here: its interpolation order scales with
# boundary_width, so it differs across operators.

"""
    stencil_id(i, n, b)

Which row of an operator's coefficient tables applies at grid index `i`
(`1:n`), given boundary width `b`: a boundary row near either edge, the
interior row otherwise. Overloads below handle an embedded (`nl:nr`) range
and a fractional embedded-boundary offset `(αl, αr)`.
"""
@inline function stencil_id(i, n, b)
    left  = (b - i + 1) * (i <= b)
    right = (i - (n - b)) * (i > n - b)
    return (b + 1) + right - left
end

@inline function stencil_id(i, nl, nr, b)
    @assert nl <= i <= nr
    left  = (b - (i - nl)) * (i < nl + b)
    right = (i - (nr - b)) * (i > nr - b)
    return (b + 1) + right - left
end

@inline function stencil_id(i, nl, nr, b, αl, αr)
    @assert nl <= i <= nr
    lcond = (i < b + nl)
    rcond = (i > nr - b)
    left  = (b + nl - i)*lcond
    right = (i - (nr - b))*rcond
    α = αl*lcond + αr*rcond
    return ((b + 1) + right - left, α) # returns 0 if middle, αl if left, αr if right
end
