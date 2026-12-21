#!/usr/bin/env julia

"""Render a low-cost movie of the driven binary-scattering example."""

using Wavezone

function option(name,default,convert)
    prefix = "--$name="
    matches = filter(arg -> startswith(arg,prefix),ARGS)
    length(matches) <= 1 || error("--$name was supplied more than once")
    return isempty(matches) ? default : convert(only(matches)[length(prefix)+1:end])
end

n = option("n",21,x -> parse(Int,x))
nr = option("nr",15,x -> parse(Int,x))
tfinal = option("tfinal",260.0,x -> parse(Float64,x))
cfl = option("cfl",0.8,x -> parse(Float64,x))
frame_every = option("frame-every",30,x -> parse(Int,x))
framedir = abspath(option("framedir",
    "run_output/binary_scattering_movie_frames",identity))

pulse = IncomingMultipolePulseIC(
    amplitude=1.0,center=80.0,width=30.0,frequency=0.15,
    phase=0.0,ell=1,m=1)
injector = IncomingMultipoleInjector(
    pulse;inner_radius=28.0,outer_radius=46.0)
absorber = OrbitingBinaryAbsorber(
    alpha0=0.05,orbit_radius=12.0,core_radius=2.0,
    outer_radius=8.0,omega=0.04)
model = CompositeWaveModel(injector,absorber)
layer = HyperboloidalLayerSpec(
    onset=90.0,scri=120.0,placement=EmbeddedLayer())
problem = WaveProblem(ZeroInitialData();model=model,l=100.0,tmax=tfinal)

println("Rendering driven binary scattering to $framedir")
solve(problem,Asymmetric(DP52()),RK53();
    n=n,nr=nr,CFL=cfl,layer=layer,excise=false,
    save=false,compute_error=false,visualize=true,
    frame_every=frame_every,framedir=framedir)

gif = joinpath(framedir,"wave_animation.gif")
println(isfile(gif) ? "Animation: $gif" : "Frames: $framedir")
