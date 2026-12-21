# CairoMakie frame rendering: builds the inner-cube and outer-shell 2D slices
# (make_inner_block/make_outer_block) and composes them into one figure
# (make_frame). `ic` is threaded through wherever the analytic solution
# (fU, dispatched generically -- not PlaneWaveIC's own internal ψ_init) is
# subtracted out for display. BinaryScalarChargeIC's retarded massless field
# is an exact homogeneous solution throughout the active domain because the
# two prescribed sources lie inside the moving excision regions. Its new
# compact-domain visualization below deliberately shows the field amplitude
# itself rather than this error diagnostic.

# Mathematica 10's default density gradient, exactly: ColorData["M10DefaultDensityGradient"]
# is piecewise linear in RGB with these control points (extracted with wolframscript,
# 2026-10-27; slope breaks only at 0.1, 0.5 and 0.9). Shared by every frame below.
const M10_GRADIENT = cgrad(
    [RGB(0.148,0.33,0.54),
     RGB(0.274,0.4,0.658),
     RGB(0.9,0.62,0.29),
     RGB(1.0,0.87,0.6),
     RGB(1.0,0.95,0.75)],
    [0.0,0.1,0.5,0.9,1.0])

"""
    shell_slice_value(params, O34, centers, x, y, z) -> value or NaN

The body-fitted shells' OWN solution at a Cartesian slice point, or `NaN` where
no shell covers it.

The shells live in the region the Cartesian grid has EXCISED, so on a slice
that region is otherwise a hole -- and it is the part of the domain this whole
design exists to solve on. Sampling it means interpolating from the shell's
logical grid, which is exactly what `inner_shell_interp` already does for the
band fill (transfer iii); reusing it means the picture shows the same
reconstruction the scheme itself uses, not a second, prettier one.

Returns `NaN` inside `R3_in` (the body, which is not part of the domain) and in
the gap between the two shells if any, so those stay blank rather than being
filled with an extrapolation.
"""
function shell_slice_value(params, O34, centers, x, y, z)
    (O34 === nothing || centers === nothing) && return NaN
    for si in 1:params.n_shells
        c = centers[si]
        r = sqrt((x-c[1])^2 + (y-c[2])^2 + (z-c[3])^2)
        if params.R3_in <= r <= params.R3_out
            # A DISPLAY choice, deliberately independent of `fill_degree(op)`:
            # this path has no numerical consequence and no `op` in scope, and
            # threading one through the frame renderer to pick a plotting
            # interpolant would be dead generality. 3 is ample for a raster.
            return fψ(inner_shell_interp(O34[si], params, x, y, z, c, Val(3)))
        end
    end
    return NaN
end

# ⚠ KEYWORDS, not positional defaults. `make_inner_block(U,ic,params,t)` --
# the error variant below -- already occupies the 4-argument signature, so
# positional defaults here generate a colliding method and precompilation
# refuses the module outright.
function make_inner_block(U,params; Φ=nothing, O34=nothing, centers=nothing)

    @unpack h, l, n = params

    X = zeros(n, n)
    Y = zeros(n, n)
    plot_values = zeros(n, n)
    zc = Int(ceil(n/2))

    for xi in 1:n, yi in 1:n
        x,y,z = coord((xi,yi,zc),h,l)
        X[xi,yi] = x
        Y[xi,yi] = y
        if Φ !== nothing && Φ[xi,yi,zc] <= 0
            # Excised on the Cartesian grid: show the SHELL's solution there if
            # a shell covers it, otherwise leave it blank. The alternative --
            # plotting whatever the fill left in the excised cells -- shows the
            # deep interior as `Zero`, which is not a solution value.
            plot_values[xi,yi] = shell_slice_value(params,O34,centers,x,y,z)
        else
            plot_values[xi,yi] = fψ(U[xi,yi,zc])
        end
    end

    return X, Y, plot_values
end


function make_inner_block(U,ic,params,t,Φ=nothing)

    @unpack h, l, n = params

    X = zeros(n, n)
    Y = zeros(n, n)
    plot_values = zeros(n, n)

    for xi in 1:n, yi in 1:n
        x,y,z = coord((xi,yi,Int(ceil(n/2))),h,l)
        xμ = @Vec [t,x,y,z]
        X[xi,yi] = x
        Y[xi,yi] = y
        # ⚠ EXCISED CELLS ARE BLANKED, not plotted. Below `fill_floor` the fill
        # returns exactly `Zero`, so "numerical minus exact" there is the whole
        # exact solution -- the largest value anywhere on the slice, saturating
        # the colour scale and drawing the eye to the one region that is not
        # part of the solution and appears in no norm. `final_L2_error`
        # excludes those points; so should the picture.
        #
        # `Φ === nothing` keeps every existing caller's frame identical.
        if Φ !== nothing && Φ[xi,yi,Int(ceil(n/2))] <= 0
            plot_values[xi,yi] = NaN
        else
            plot_values[xi,yi] = fψ(U[xi,yi,Int(ceil(n/2))]) - fψ(fU(ic,xμ))
        end
    end

    return X, Y, plot_values
end

function make_outer_block(O,ic,block,params,t)

    @unpack h, l, n, nr = params

    X = zeros(nr, n)
    Y = zeros(nr, n)
    plot_values = zeros(nr, n)

    for ri in 1:nr, ind in 1:n

        porq = ((-l/2):h:(l/2))[ind]

        if block == 1      # +X
            pq = (porq,0)
            pqi = (ind,Int(ceil(n/2)))
        elseif block == 2  # +Y
            pq = (0,porq)
            pqi = (Int(ceil(n/2)),ind)
        elseif block == 3  # +Z
            #pq = (p,q)
        elseif block == 4  # -Z
            #pq = (p,q)
        elseif block == 5  # -Y
            pq = (0,porq)
            pqi = (Int(ceil(n/2)),ind)
        elseif block == 6  # -X
            pq = (porq,0)
            pqi = (ind,Int(ceil(n/2)))
        end

        inds = (block,ri,pqi...)

        x,y,z = cube_to_sphere_face_point(params,inds)
        xμ = @Vec [t,x,y,z]
        X[ri,ind] = x
        Y[ri,ind] = y
        if params.embedded_layer
            rho = sqrt(x^2+y^2+z^2)
            rho_coeff = ri == nr ? params.Rscri : rho
            C = hyperboloidal_coefficients(params,rho_coeff)
            plot_values[ri,ind] = fψ(O[inds...])-
                                  fψ(hyperboloidal_fU(ic,xμ,C))
        else
            plot_values[ri,ind] = fψ(O[inds...])-fψ(fU(ic,xμ))
        end

    end

    return X, Y, plot_values
end

# Actual evolved scalar on a shell-1 equatorial slice. This overload is used
# by initial conditions without an analytic reference solution, so it must
# not call fU/hyperboloidal_fU. In an embedded hyperboloidal shell the stored
# scalar is u outside the layer onset and ψ=u in the Cauchy interior.
function make_outer_block(O,block,params)

    @unpack n, nr = params

    X = zeros(nr, n)
    Y = zeros(nr, n)
    plot_values = zeros(nr, n)

    for ri in 1:nr, ind in 1:n

        if block == 1 || block == 6
            pqi = (ind,Int(ceil(n/2)))
        else
            pqi = (Int(ceil(n/2)),ind)
        end

        inds = (block,ri,pqi...)
        x,y,_ = cube_to_sphere_face_point(params,inds)
        X[ri,ind] = x
        Y[ri,ind] = y
        plot_values[ri,ind] = fψ(O[inds...])

    end

    return X, Y, plot_values
end

function make_outer_block2(O2,ic,block,params,t)

    @unpack n, nr2, hyperboloidal_layer = params

    X = zeros(nr2, n)
    Y = zeros(nr2, n)
    plot_values = zeros(nr2, n)

    for ri in 1:nr2, ind in 1:n

        if block == 1      # +X
            pqi = (ind,Int(ceil(n/2)))
        elseif block == 2  # +Y
            pqi = (Int(ceil(n/2)),ind)
        elseif block == 3  # +Z
            #pqi = ...
        elseif block == 4  # -Z
            #pqi = ...
        elseif block == 5  # -Y
            pqi = (Int(ceil(n/2)),ind)
        elseif block == 6  # -X
            pqi = (ind,Int(ceil(n/2)))
        end

        inds = (block,ri,pqi...)

        x,y,z = hyperboloidal_layer ? hyperboloidal_layer_face_point(params,inds) : cube_to_sphere_face_point2(params,inds)
        xμ = @Vec [t,x,y,z]
        X[ri,ind] = x
        Y[ri,ind] = y
        if hyperboloidal_layer
            C = hyperboloidal_coefficients(params,hyperboloidal_layer_radius(params,ri))
            plot_values[ri,ind] = fψ(O2[inds...])-fψ(hyperboloidal_fU(ic,xμ,C))
        else
            plot_values[ri,ind] = fψ(O2[inds...])-fψ(fU(ic,xμ))
        end

    end

    return X, Y, plot_values
end

# Actual evolved scalar on a shell-2 equatorial slice. For a hyperboloidal
# layer this is the regular conformal field u; for the legacy Cauchy buffer it
# is the physical field ψ. No reference solution is evaluated here.
function make_outer_block2(O2,block,params)

    @unpack n, nr2, hyperboloidal_layer = params

    X = zeros(nr2, n)
    Y = zeros(nr2, n)
    plot_values = zeros(nr2, n)

    for ri in 1:nr2, ind in 1:n

        if block == 1 || block == 6
            pqi = (ind,Int(ceil(n/2)))
        else
            pqi = (Int(ceil(n/2)),ind)
        end

        inds = (block,ri,pqi...)
        x,y,_ = hyperboloidal_layer ?
            hyperboloidal_layer_face_point(params,inds) :
            cube_to_sphere_face_point2(params,inds)
        X[ri,ind] = x
        Y[ri,ind] = y
        plot_values[ri,ind] = fψ(O2[inds...])

    end

    return X, Y, plot_values
end

# Actual radiation amplitude on the compact equatorial domain. In the Cauchy
# regions U.ψ is the physical field and rho=r; in the hyperboloidal layer it
# is the conformal field u and rho is compact. Thus rho*U.ψ is finite and
# continuous across the matching sphere and remains informative at scri.
function make_compact_inner_amplitude(U,params)
    @unpack h,l,n = params
    X = zeros(n,n)
    Y = zeros(n,n)
    plot_values = zeros(n,n)
    zi = Int(ceil(n/2))
    for xi in 1:n, yi in 1:n
        x,y,z = coord((xi,yi,zi),h,l)
        X[xi,yi] = x
        Y[xi,yi] = y
        plot_values[xi,yi] = sqrt(x^2+y^2+z^2)*fψ(U[xi,yi,zi])
    end
    return X,Y,plot_values
end

function make_compact_outer_amplitude(O,block,params; layer=false)
    @unpack n,nr,nr2 = params
    radial_extent = layer ? nr2 : nr
    X = zeros(radial_extent,n)
    Y = zeros(radial_extent,n)
    plot_values = zeros(radial_extent,n)

    for ri in 1:radial_extent, ind in 1:n
        if block == 1 || block == 6
            pqi = (ind,Int(ceil(n/2)))
        else
            pqi = (Int(ceil(n/2)),ind)
        end
        inds = (block,ri,pqi...)
        x,y,z = layer ? hyperboloidal_layer_face_point(params,inds) :
                        cube_to_sphere_face_point(params,inds)
        ρ = sqrt(x^2+y^2+z^2)
        X[ri,ind] = x
        Y[ri,ind] = y
        plot_values[ri,ind] = ρ*fψ(O[inds...])
    end
    return X,Y,plot_values
end

"""
    make_binary_hyperboloidal_frame(O,U,Phi,ic,params,t,O2)

Single-view visualization of the actual compact radiation amplitude `rho*u`
for the massless binary problem. Unlike the legacy two-panel diagnostic,
this shows the entire small compact domain at useful scale and does not
subtract the exact solution.
"""
function make_binary_hyperboloidal_frame(O,U,Φ,ic::BinaryScalarChargeIC,
                                          params,t,O2)
    @unpack l,Rout,Rlayer,Rscri,excise,embedded_layer = params

    plotcolors = M10_GRADIENT
    amp = max(5*abs(ic.q),eps(Data.Number))
    plotrange = ic.q >= 0 ? (0.0,amp) : (-amp,0.0)

    shell1 = [make_compact_outer_amplitude(O,b,params) for b in (1,2,5,6)]
    layer = embedded_layer ? nothing :
        [make_compact_outer_amplitude(O2,b,params;layer=true)
         for b in (1,2,5,6)]

    fig = Figure(size=(1080,1080))
    time = round(t;digits=1)
    Label(fig[0,1],L"\rho u(\tau,\rho,\varphi)\,\,\mathrm{at}\,\,\tau = %$time",
          fontsize=36,tellwidth=false)
    ax = Axis(fig[1,1],aspect=DataAspect(),
        limits=(-1.04Rscri,1.04Rscri,-1.04Rscri,1.04Rscri),
        xticks=([-Rscri,0,Rscri],[L"-\rho_{\mathscr I}",L"0",L"\rho_{\mathscr I}"]),
        yticks=([-Rscri,0,Rscri],[L"-\rho_{\mathscr I}",L"0",L"\rho_{\mathscr I}"]),
        xticklabelsize=27,yticklabelsize=27)

    for block in shell1
        CairoMakie.surface!(ax,block...;shading=false,colormap=plotcolors,
                            colorrange=plotrange,interpolate=false)
    end
    if !embedded_layer
        for block in layer
            CairoMakie.surface!(ax,block...;shading=false,colormap=plotcolors,
                                colorrange=plotrange,interpolate=false)
        end
    end
    CairoMakie.surface!(ax,make_compact_inner_amplitude(U,params)...;
                        shading=false,colormap=plotcolors,
                        colorrange=plotrange,interpolate=false)

    θ = range(0,2π,length=200)
    ff = sqrt(2)/2
    lines!(ax,Rlayer*cos.(θ),Rlayer*sin.(θ),linewidth=0.9,
           linestyle=embedded_layer ? :dash : :solid,
           color=:grey10,overdraw=true)
    lines!(ax,Rscri*cos.(θ),Rscri*sin.(θ),linewidth=1.1,
           color=:grey10,overdraw=true)

    # Shell-1 cube/sphere seams and the four layer patch seams.
    xline1 = [-Rout*ff,-l/2,l/2,Rout*ff,l/2,l/2,
               Rout*ff,l/2,-l/2,-Rout*ff,-l/2,-l/2]
    yline1 = [ Rout*ff, l/2,l/2,Rout*ff,l/2,-l/2,
              -Rout*ff,-l/2,-l/2,-Rout*ff,-l/2,l/2]
    lines!(ax,xline1,yline1,linewidth=0.5,color=:grey10,overdraw=true)
    if !embedded_layer
        xline2 = [-Rout*ff,-Rscri*ff,NaN,Rout*ff,Rscri*ff,NaN,
                   Rout*ff,Rscri*ff,NaN,-Rout*ff,-Rscri*ff]
        yline2 = [ Rout*ff, Rscri*ff,NaN,Rout*ff,Rscri*ff,NaN,
                  -Rout*ff,-Rscri*ff,NaN,-Rout*ff,-Rscri*ff]
        lines!(ax,xline2,yline2,linewidth=0.5,color=:grey10,overdraw=true)
    end

    if excise
        CairoMakie.contour!(ax,make_inner_block(Φ,params)...;levels=[0.0],
                            color=:grey10,linewidth=1.0,overdraw=true)
    end
    z1 = charge_position(ic,t,0.0)
    z2 = charge_position(ic,t,1.0)
    scatter!(ax,[z1[1],z2[1]],[z1[2],z2[2]];
             markersize=8,color=:grey10,overdraw=true)
    return fig
end

# Host-only helpers for annotating scattering frames. The model remains a
# compact isbits tree in evolution kernels; visualization flattens just the
# components whose spatial support is useful to display.
_visual_absorbers(::AbstractWaveModel) = ()
_visual_absorbers(model::OrbitingBinaryAbsorber) = (model,)
_visual_absorbers(model::CompositeWaveModel) =
    (_visual_absorbers(model.first)...,_visual_absorbers(model.second)...)

_visual_injectors(::AbstractWaveModel) = ()
_visual_injectors(model::IncomingMultipoleInjector) = (model,)
_visual_injectors(model::CompositeWaveModel) =
    (_visual_injectors(model.first)...,_visual_injectors(model.second)...)

function annotate_scattering_supports!(axes,model,t)
    θ = range(0,2π,length=200)
    for injector in _visual_injectors(model), ax in axes
        for radius in (injector.inner_radius,injector.outer_radius)
            lines!(ax,radius*cos.(θ),radius*sin.(θ);
                   linewidth=1.0,linestyle=:dash,color=:grey15,
                   overdraw=true)
        end
    end
    for absorber in _visual_absorbers(model)
        centers = absorber_centers(absorber,t)
        for ax in axes, center in centers
            cx,cy = center[1],center[2]
            lines!(ax,cx .+ absorber.outer_radius*cos.(θ),
                   cy .+ absorber.outer_radius*sin.(θ);
                   linewidth=1.5,color=:grey5,overdraw=true)
            lines!(ax,cx .+ absorber.core_radius*cos.(θ),
                   cy .+ absorber.core_radius*sin.(θ);
                   linewidth=0.8,linestyle=:dot,color=:grey5,
                   overdraw=true)
            scatter!(ax,[cx],[cy];markersize=6,color=:grey5,
                     overdraw=true)
        end
    end
    return nothing
end

"""
    annotate_shells!(axes, params, t)

Draw each body-fitted inner shell's equatorial footprint: its INNER surface at
`R3_in` (the body -- an absorber, or the transparent exact condition) dashed,
and its OUTER surface at `R3_out` (the non-conforming seam to the Cartesian
grid) solid, centred on that body at time `t`.

`R3_out` coincides with the excision level set's zero contour, which the caller
already draws from `Φ` -- deliberately not deduplicated. The two are computed by
completely different routes (an analytic radius here, the evolved level-set
array there), so drawing both means a disagreement between the geometry the
shell was built with and the surface the cube actually cut is VISIBLE in the
animation rather than silently averaged away. They should sit exactly on top of
each other; if they ever do not, that is the picture worth having.

A no-op without a shell, so every existing frame is unchanged.
"""
function annotate_shells!(axes, params, t)
    params.inner_shell || return nothing
    θ = range(0, 2π, length = 200)
    for si in 1:params.n_shells
        c = excision_center(t, params, si)
        for ax in axes
            lines!(ax, c[1] .+ params.R3_out*cos.(θ), c[2] .+ params.R3_out*sin.(θ);
                   linewidth = 1.2, color = :firebrick, overdraw = true)
            lines!(ax, c[1] .+ params.R3_in*cos.(θ), c[2] .+ params.R3_in*sin.(θ);
                   linewidth = 1.2, color = :firebrick, linestyle = :dash,
                   overdraw = true)
        end
    end
    return nothing
end

"""
    make_frame(O, U, Φ, model, ic, params, t, O2=nothing) -> Figure

Renders one frame: an equatorial slice through the outer cubed-sphere shell
(`O`, plus `O2` when the second shell layer is enabled) and the inner cube
(`U`). Model/initial-data pairs with a reference solution show the numerical
error; those without one show the actual evolved scalar (`psi` in Cauchy
regions and `u` in a hyperboloidal layer). An enabled embedded excision
boundary (`Phi`'s zero level set) is overlaid. Called by `solve()` when
`visualize=true`.
"""
@inline function make_frame(O,U,Φ,model::AbstractWaveModel,
                            ic::AbstractInitialCondition,params,t,O2=nothing;
                            show_error::Bool=has_reference_solution(model,ic,params.m),
                            O34=nothing, centers=nothing)

    @unpack l, Rout, Rout2, outer_layers, hyperboloidal_layer = params

    if hyperboloidal_layer && ic isa BinaryScalarChargeIC
        return make_binary_hyperboloidal_frame(O,U,Φ,ic,params,t,O2)
    end

    show_error = show_error && has_reference_solution(model,ic,params.m) &&
                 (!params.hyperboloidal_layer || supports_hyperboloidal_reference(ic))

    plotcolors = M10_GRADIENT

    # build 4 blocks (quadrants)
    blocks = show_error ? [
        make_outer_block(O,ic,1,params,t),
        make_outer_block(O,ic,2,params,t),
        make_outer_block(O,ic,5,params,t),
        make_outer_block(O,ic,6,params,t)] : [
        make_outer_block(O,1,params),
        make_outer_block(O,2,params),
        make_outer_block(O,5,params),
        make_outer_block(O,6,params)]

    have_shell2 = outer_layers && !isnothing(O2)

    blocks2 = have_shell2 ? (show_error ? [
        make_outer_block2(O2,ic,1,params,t),
        make_outer_block2(O2,ic,2,params,t),
        make_outer_block2(O2,ic,5,params,t),
        make_outer_block2(O2,ic,6,params,t)] : [
        make_outer_block2(O2,1,params),
        make_outer_block2(O2,2,params),
        make_outer_block2(O2,5,params),
        make_outer_block2(O2,6,params)]) : NTuple{3,Matrix{Float64}}[]

    inner_block = show_error ?
        make_inner_block(U,ic,params,t,params.excise ? Φ : nothing) :
        make_inner_block(U,params; Φ = params.excise ? Φ : nothing,
                         O34=O34, centers=centers)

    # Retain the established narrow color range for exact-error views. An
    # actual-field frame has no problem-independent natural scale, so choose
    # a symmetric range from the data in that frame.
    if show_error
        # Scale to the ACTIVE data rather than a fixed window. The historical
        # (-0.001, 0.001) suits the plane-wave tests and is two orders too wide
        # for a sourced binary, where it renders the whole domain one flat
        # colour. NaNs (the excised cells blanked above) are skipped, so the
        # range is set by the solution and not by the fill.
        amp = 0.0
        for block in blocks, v in block[3]; isfinite(v) && (amp = max(amp,abs(v))); end
        for block in blocks2, v in block[3]; isfinite(v) && (amp = max(amp,abs(v))); end
        for v in inner_block[3]; isfinite(v) && (amp = max(amp,abs(v))); end
        plotrange = amp > 0 ? (-amp,amp) : (-0.001,0.001)
    else
        # ⚠ SCALE TO THE WAVE ZONE, NOT THE GLOBAL MAX. For a SOURCED problem
        # (an orbiting charge) the global maximum is the near-field 1/r peak at
        # the source, which is orders above the radiation the figure is about.
        # Scaling to it renders the entire domain one flat colour -- measured
        # on the binary, where the whole frame came out uniform orange with
        # only a small halo at each body.
        #
        # The outer shell IS the wave zone, so its own maximum is the right
        # scale; the near field then saturates, which is the intended reading
        # of a radiation plot rather than a loss. Falls back to the global max
        # when there is no outer shell (or it is identically zero), so the
        # plane-wave and pulse cases -- where the two maxima coincide anyway --
        # are unchanged.
        wave = 0.0
        for block in blocks, v in block[3]
            isfinite(v) && (wave = max(wave,abs(v)))
        end
        for block in blocks2, v in block[3]
            isfinite(v) && (wave = max(wave,abs(v)))
        end
        amplitude = wave
        if amplitude <= eps(Data.Number)
            for v in inner_block[3]
                isfinite(v) && (amplitude = max(amplitude,abs(v)))
            end
        end
        amplitude = max(amplitude,eps(Data.Number))
        plotrange = (-amplitude,amplitude)
    end

    R_edge = have_shell2 ? Rout2 : Rout

    # plotting
    fig = Figure(size=(1920, 1080))

    time = round(t; digits=1)

    title = if show_error
        L"\psi(x,y)\,\,\mathrm{at}\,\,t = %$time"
    elseif hyperboloidal_layer
        L"\mathrm{evolved\ scalar}\ (\psi\ \mathrm{inside},\,u\ \mathrm{in\ the\ layer})\,\,\mathrm{at}\,\,\tau = %$time"
    else
        L"\psi(x,y)\,\,\mathrm{at}\,\,t = %$time"
    end
    Label(fig[0,1:2],title,fontsize=40,tellwidth=false)

    ax1 = Axis(fig[1,1], aspect=DataAspect(),
    xticks = (
        [-R_edge, 0, R_edge],
        [L"-R", L"0", L"R"]
    ),
    yticks = (
        [-R_edge, 0, R_edge],
        [L"-R", L"0", L"R"]
    ),
    xticklabelsize = 36,
    yticklabelsize = 36
    )
    ax2 = Axis(fig[1,2], aspect=DataAspect(),
    xticks = (
        [-l/2, 0, l/2],
        [L"-l/2", L"0", L"l/2"]
    ),
    yticks = (
        [-l/2, 0, l/2],
        [L"-l/2", L"0", L"l/2"]
    ),
    xticklabelsize = 36,
    yticklabelsize = 36

    )

    for (X,Y,plot_values) in blocks
        CairoMakie.surface!(ax1, X, Y, plot_values;
        shading=false,colormap=plotcolors,colorrange = plotrange, interpolate = false)  # heatmap on curvilinear grid
    end

    for (X,Y,plot_values) in blocks2
        CairoMakie.surface!(ax1, X, Y, plot_values;
        shading=false,colormap=plotcolors,colorrange = plotrange, interpolate = false)  # heatmap on curvilinear grid
    end

    CairoMakie.surface!(ax1, inner_block...;
    shading=false,colormap=plotcolors,colorrange = plotrange, interpolate = false)  # heatmap on curvilinear grid

    CairoMakie.surface!(ax2, inner_block...;
    shading=false,colormap=plotcolors,colorrange = plotrange, interpolate = false)  # heatmap on curvilinear grid

    θ = range(0, 2π, length=100)

    xline2 = Rout*cos.(θ)
    yline2 = Rout*sin.(θ)

    ff = sqrt(2)/2

    xline3 = [-Rout*ff,-l/2,l/2,Rout*ff,l/2, l/2, Rout*ff, l/2,-l/2,-Rout*ff,-l/2,-l/2]
    yline3 = [ Rout*ff, l/2,l/2,Rout*ff,l/2,-l/2,-Rout*ff,-l/2,-l/2,-Rout*ff,-l/2, l/2]

    lines!(ax1, xline2, yline2, linewidth = 0.5, color = :grey10, overdraw = true)
    lines!(ax1, xline3, yline3, linewidth = 0.5, color = :grey10, overdraw = true)

    if have_shell2
        xline4 = Rout2*cos.(θ)
        yline4 = Rout2*sin.(θ)
        lines!(ax1, xline4, yline4, linewidth = 0.5, color = :grey10, overdraw = true)

        # Shell 2's own 4 equatorial-block seams -- same diagonal directions
        # as shell 1's xline3 above (same cubed-sphere block topology, one
        # layer further out), but as 4 independent radial segments from the
        # Rout circle (the shell1/shell2 seam) out to the Rout2 circle,
        # rather than xline3's connect-through-the-cube-edges construction
        # (shell 2 has no flat inner edge to connect through). NaN-separated
        # so all 4 segments draw in a single lines! call.
        xline5 = [-Rout*ff,-Rout2*ff,NaN, Rout*ff, Rout2*ff,NaN, Rout*ff, Rout2*ff,NaN,-Rout*ff,-Rout2*ff]
        yline5 = [ Rout*ff, Rout2*ff,NaN, Rout*ff, Rout2*ff,NaN,-Rout*ff,-Rout2*ff,NaN,-Rout*ff,-Rout2*ff]

        lines!(ax1, xline5, yline5, linewidth = 0.5, color = :grey10, overdraw = true)
    end

    if params.excise
        CairoMakie.contour!(ax1, make_inner_block(Φ,params)...; levels = [0.0], color = :grey10, linewidth = 0.5, overdraw = true)
        CairoMakie.contour!(ax2, make_inner_block(Φ,params)...; levels = [0.0], color = :grey10, linewidth = 0.5, overdraw = true)
    end

    annotate_shells!((ax1,ax2),params,t)

    annotate_scattering_supports!((ax1,ax2),model,t)

    return fig
end

# Preserve the internal/public helper's historical vacuum signature.
@inline make_frame(O,U,Φ,ic::AbstractInitialCondition,params,t,O2=nothing) =
    make_frame(O,U,Φ,VacuumWave(),ic,params,t,O2)
