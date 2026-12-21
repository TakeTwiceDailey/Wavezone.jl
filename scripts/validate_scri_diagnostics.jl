#!/usr/bin/env julia

"""
End-to-end validation of Wavezone's future-null-infinity diagnostics using the
exact outgoing dipole. The pulse begins at finite radius, crosses the
Cartesian/cubed-sphere and hyperboloidal regions, and is compared with its
analytic radiation field, news, flux, modes, and total radiated energy at
scri.

The defaults are a cheap smoke test. Production resolutions and run time
must be requested explicitly; use `--help` for examples.
"""

using Wavezone
using FastGaussQuadrature
using Printf

const OPTIONS = Set([
    "placement","n","nr","nr2","tfinal","cfl","onset","scri",
    "r0","width","amplitude","shape","lmax","output","plot",
    "operator","rk",
])

# Operator/integrator selection. DP5-2/RK53 remains the default, so every
# existing invocation is unchanged; the flags exist so the same convergence
# family can be re-measured with a higher-order closure. The label follows the
# paper's "DP5-2" spelling, derived from the name rather than tabulated.
const OPERATOR_KERNELS = Dict{String,Any}(
    "DP21"=>DP21(),"DP31"=>DP31(),"DP42"=>DP42(),"DP52"=>DP52(),
    "DP63"=>DP63(),"DP73"=>DP73(),"DP84"=>DP84(),"DP94"=>DP94())
const TIME_INTEGRATORS = Dict{String,Any}(
    "RK53"=>RK53(),"RK105"=>RK105(),"RK173"=>RK173(),"RK184"=>RK184())
operator_label(name) = string(name[1:3],"-",name[4:end])

function usage(io=stdout)
    println(io,"""
Usage:
  julia --threads=auto --project=. scripts/validate_scri_diagnostics.jl [OPTIONS]

Options use --name=value syntax:
  --placement=embedded     embedded or aligned
  --n=17                   Cartesian/angular resolutions
  --nr=N[,N...]            shell-1 radial counts; defaults to n
  --nr2=N[,N...]           aligned layer radial counts; defaults to n
  --tfinal=130             final time; default includes a 12-unit tail buffer
  --cfl=0.2                CFL factor
  --onset=90               layer onset (aligned default: 125)
  --scri=120               scri radius (aligned default: 150)
  --r0=44                  initial outgoing-pulse radius
  --width=42               pulse half-width; support remains below the layer
  --amplitude=10000        bump amplitude
  --shape=4                positive C-infinity bump-shape parameter
  --lmax=4                 highest extracted scalar harmonic
  --operator=DP52          spatial kernel: DP21,DP31,DP42,DP52,DP63,DP73,DP84,DP94
  --rk=RK53                time integrator: RK53,RK105,RK173,RK184
  --output=PATH            summary TSV
  --plot=PATH              validation PDF or PNG
  --help                   show this message

Suggested high-accuracy embedded run:
  --n=49,61,73 --nr=33,41,49 --tfinal=130 --cfl=0.3 \
  --output=run_output/scri_validation.tsv \
  --plot=run_output/scri_validation.pdf

Sampling is performed every completed timestep so the fourth-order
time-integrated diagnostic cannot limit the expected third-order DP5-2/RK53
evolution convergence. The TSV retains pairwise and fitted orders for the
full-domain analytic field norm, the analytic scri field and news modes, the
direct flux waveform and integrated energy, and direct/modal agreement.
""")
end

function parse_options(args)
    parsed = Dict{String,String}()
    for argument in args
        argument in ("--help","-h") && (usage(); exit())
        startswith(argument,"--") || error("expected --name=value: $argument")
        pair = split(argument[3:end],'=';limit=2)
        length(pair) == 2 || error("expected --name=value: $argument")
        pair[1] in OPTIONS || error("unknown option --$(pair[1])")
        parsed[pair[1]] = pair[2]
    end
    return parsed
end

parse_ints(value) = parse.(Int,split(value,','))

function expand_counts(options,name,resolutions)
    values = haskey(options,name) ? parse_ints(options[name]) : copy(resolutions)
    length(values) == 1 && length(resolutions) > 1 &&
        (values = fill(only(values),length(resolutions)))
    length(values) == length(resolutions) ||
        error("--$name needs one value or $(length(resolutions)) values")
    return values
end

function require_constant_map_ratio(counts,resolutions,name)
    length(resolutions) < 2 && return
    ratios = (counts .- 1)./(resolutions .- 1)
    scale = max(1.0,maximum(abs,ratios))
    maximum(abs.(ratios.-first(ratios))) <= 64eps(Float64)*scale ||
        error("--$name must keep ($name-1)/(n-1) constant across a convergence family")
end

function fitted_order(h,error)
    all(isfinite,error) && all(>(0),error) || return NaN
    x,y = log.(h),log.(error)
    xmean,ymean = sum(x)/length(x),sum(y)/length(y)
    return sum((x.-xmean).*(y.-ymean))/sum(abs2,x.-xmean)
end

function pairwise_order(previous,current,field)
    coarse,fine = getproperty(previous,field),getproperty(current,field)
    isfinite(coarse) && isfinite(fine) && coarse > 0 && fine > 0 || return NaN
    return log(coarse/fine)/log(previous.h/current.h)
end

const CONVERGENCE_FIELDS = (
    :domain_l2_rms_relative,
    :domain_l2_max_relative,
    :final_tail_fraction,
    :field_error,
    :news_error,
    :flux_error,
    :total_energy_error,
    :direct_modal_error,
    :parseval_error,
)

const SUMMARY_FIELDS = (
    :n,:nr,:nr2,:grid_points,:wall_seconds,:h,:dt,:area_error,
    :domain_l2_rms,:domain_l2_max,:final_tail_l2,
    :domain_l2_rms_relative,:domain_l2_max_relative,:final_tail_fraction,
    :exact_domain_l2_rms,:exact_domain_l2_peak,
    :field_error,:news_error,:flux_error,:total_energy_error,
    :direct_modal_error,:parseval_error,:mode_leakage,:angular_noise,
    :tail_energy_fraction,:endpoint_flux_fraction,
    :emitted_energy,:modal_energy,:exact_energy,
)

function dipole_mode_amplitudes(ic,derivative)
    amplitude = -derivative
    return ComplexF64[
        amplitude*sqrt(2pi/3)*(ic.px+im*ic.py),
        amplitude*sqrt(4pi/3)*ic.pz,
        -amplitude*sqrt(2pi/3)*(ic.px-im*ic.py),
    ]
end

function exact_total_energy(ic)
    nodes,weights = gausslegendre(512)
    integral = 0.0
    for (node,weight) in zip(nodes,weights)
        q = -ic.r0+ic.width*node
        _,_,f2,_ = Wavezone.pulse_profile_derivatives(ic,q)
        integral += weight*f2^2
    end
    return 4pi*ic.width*integral/3
end

"""Continuum compact-volume norms matching the solver's scalar error norm."""
function exact_domain_norms(ic,onset,scri,tfinal;order=512)
    nodes,weights = gausslegendre(order)
    norm2 = Vector{Float64}(undef,order)
    half_scri = scri/2
    for (time_index,time_node) in pairs(nodes)
        tau = tfinal*(time_node+1)/2
        radial_integral = 0.0
        for (radial_node,weight) in zip(nodes,weights)
            rho = half_scri*(radial_node+1)
            omega = if rho <= onset
                1.0
            elseif rho >= scri
                0.0
            else
                chi = (rho-onset)/(scri-onset)
                -expm1(1-1/chi)
            end
            f0,f1,_,_ = Wavezone.pulse_profile_derivatives(ic,tau-rho)
            # rho^2*Q^2, evaluated in a form without large reciprocal powers.
            radial_integral += weight*(f1+omega*f0/rho)^2
        end
        norm2[time_index] = 4pi/3*half_scri*radial_integral
    end
    # Mapping the time Gauss rule contributes tfinal/2, which cancels the
    # 1/tfinal in the time-RMS definition.
    return (rms=sqrt(sum(weights.*norm2)/2),peak=sqrt(maximum(norm2)))
end

function git_provenance()
    commit = try
        readchomp(`git rev-parse --short=12 HEAD`)
    catch
        "unavailable"
    end
    dirty = try
        !isempty(strip(read(`git status --porcelain`,String)))
    catch
        true
    end
    return commit,dirty
end

function read_error_checkpoint(path)
    times = Float64[]
    l2_errors = Float64[]
    for line in eachline(path)
        isempty(line) && continue
        isdigit(first(line)) || continue
        fields = split(line,'\t')
        length(fields) >= 5 || error("malformed error checkpoint row: $line")   # 8 since the shell columns
        push!(times,parse(Float64,fields[2]))
        push!(l2_errors,parse(Float64,fields[3]))
    end
    isempty(times) && error("error checkpoint contains no samples: $path")
    all(isfinite,times) && all(isfinite,l2_errors) ||
        error("error checkpoint contains nonfinite samples: $path")
    return (times=times,l2=l2_errors)
end

function domain_error_measures(history,tfinal,reference)
    # Initial data are seeded from the exact solution, so include the exact
    # zero error at tau=0 before integrating the after-step checkpoints.
    times = vcat(0.0,history.times)
    l2_errors = vcat(0.0,history.l2)
    integral = Wavezone._cumulative_interpolatory_integral(
        times,abs2.(l2_errors))[end]
    return (
        rms=sqrt(abs(integral/tfinal)),
        maximum=maximum(l2_errors),
        final=last(l2_errors),
        rms_relative=sqrt(abs(integral/tfinal))/reference.rms,
        maximum_relative=maximum(l2_errors)/reference.peak,
        final_fraction=last(l2_errors)/reference.peak,
    )
end

function relative_integrated_error(times,numerical,exact)
    numerator = Wavezone._cumulative_interpolatory_integral(
        times,abs2.(numerical.-exact))[end]
    denominator = Wavezone._cumulative_interpolatory_integral(
        times,abs2.(exact))[end]
    return sqrt(abs(numerator/denominator))
end

function relative_integrated_mode_error(times,numerical,exact)
    numerator_density = vec(sum(abs2,numerical.-exact;dims=2))
    denominator_density = vec(sum(abs2,exact;dims=2))
    numerator = Wavezone._cumulative_interpolatory_integral(
        times,numerator_density)[end]
    denominator = Wavezone._cumulative_interpolatory_integral(
        times,denominator_density)[end]
    return sqrt(abs(numerator/denominator))
end

function write_summary(path,rows,metadata)
    path = abspath(path)
    mkpath(dirname(path))
    open(path,"w") do io
        println(io,"# Wavezone future-null-infinity diagnostic validation")
        println(io,"# "*join(("$key=$value" for (key,value) in pairs(metadata)),"\t"))
        headers = vcat(collect(String.(SUMMARY_FIELDS)),
                       ["p_"*String(field) for field in CONVERGENCE_FIELDS])
        println(io,join(headers,'\t'))
        for (index,r) in pairs(rows)
            orders = index == 1 ? fill(NaN,length(CONVERGENCE_FIELDS)) :
                     [pairwise_order(rows[index-1],r,field)
                      for field in CONVERGENCE_FIELDS]
            values = vcat([getproperty(r,field) for field in SUMMARY_FIELDS],
                          orders)
            println(io,join(values,'\t'))
        end
        if length(rows) >= 2
            hs = getproperty.(rows,:h)
            for field in CONVERGENCE_FIELDS
                @printf(io,"# fitted_order_%s=%.17g\n",String(field),
                        fitted_order(hs,getproperty.(rows,field)))
            end
        end
    end
    return path
end

options = parse_options(ARGS)
if haskey(options,"plot")
    @eval using CairoMakie
end
placement = Symbol(get(options,"placement","embedded"))
placement in (:embedded,:aligned) || error("--placement must be embedded or aligned")
resolutions = parse_ints(get(options,"n","17"))
issorted(resolutions) || error("--n must be increasing")
nr_values = expand_counts(options,"nr",resolutions)
nr2_values = expand_counts(options,"nr2",resolutions)
require_constant_map_ratio(nr_values,resolutions,"nr")
placement == :aligned &&
    require_constant_map_ratio(nr2_values,resolutions,"nr2")

defaults = placement == :embedded ?
    (onset=90.0,scri=120.0,r0=44.0,width=42.0) :
    (onset=125.0,scri=150.0,r0=44.0,width=42.0)
onset = parse(Float64,get(options,"onset",string(defaults.onset)))
scri = parse(Float64,get(options,"scri",string(defaults.scri)))
r0 = parse(Float64,get(options,"r0",string(defaults.r0)))
width = parse(Float64,get(options,"width",string(defaults.width)))
amplitude = parse(Float64,get(options,"amplitude","10000"))
shape = parse(Float64,get(options,"shape","4"))
tfinal = parse(Float64,get(options,"tfinal",string(scri-r0+width+12)))
cfl = parse(Float64,get(options,"cfl","0.2"))
lmax = parse(Int,get(options,"lmax","4"))
lmax >= 1 || error("--lmax must be at least 1 for the dipole validation")
clear_time = scri-r0+width
tfinal >= clear_time || error("--tfinal must be at least $clear_time to include the complete exact pulse")

layer = HyperboloidalLayerSpec(
    onset=onset,scri=scri,
    placement=placement == :embedded ? EmbeddedLayer() : AlignedLayer())
operator_name = uppercase(get(options,"operator","DP52"))
rk_name = uppercase(get(options,"rk","RK53"))
haskey(OPERATOR_KERNELS,operator_name) ||
    error("unknown --operator=$operator_name; choose one of $(sort(collect(keys(OPERATOR_KERNELS))))")
haskey(TIME_INTEGRATORS,rk_name) ||
    error("unknown --rk=$rk_name; choose one of $(sort(collect(keys(TIME_INTEGRATORS))))")
operator = Asymmetric(OPERATOR_KERNELS[operator_name])
algorithm = TIME_INTEGRATORS[rk_name]
git_commit,git_dirty = git_provenance()
metadata = (
    placement=placement,onset=onset,scri=scri,r0=r0,width=width,
    amplitude=amplitude,shape=shape,tfinal=tfinal,cfl=cfl,lmax=lmax,
    spatial_operator=operator_label(operator_name),time_integrator=rk_name,
    flux_normalization="canonical",julia_version=VERSION,
    threads=Threads.nthreads(),backend=Wavezone.USE_GPU ? "GPU" : "CPU",
    precision=Wavezone.PRECISION,git_commit=git_commit,git_dirty=git_dirty)
rows = NamedTuple[]
highest = nothing
reference_ic = OutgoingDipolePulseIC(
    Amp=amplitude,r0=r0,width=width,shape=shape,direction=(1,2,3))
exact_domain = exact_domain_norms(reference_ic,onset,scri,tfinal)
@printf("Exact compact-domain scalar norms: time-RMS=%.12e peak=%.12e\n",
        exact_domain.rms,exact_domain.peak)

for (index,n) in pairs(resolutions)
    nr,nr2 = nr_values[index],nr2_values[index]
    ic = OutgoingDipolePulseIC(
        Amp=amplitude,r0=r0,width=width,shape=shape,direction=(1,2,3))
    problem = WaveProblem(ic;l=100.0,tmax=tfinal)
    grid_options = placement == :embedded ? (n=n,nr=nr) :
                   (n=n,nr=nr,nr2=nr2)
    @printf("\nScri validation %s: n=%d nr=%d%s\n",placement,n,nr,
            placement == :aligned ? " nr2=$nr2" : "")
    result,error_history,wall_seconds = mktempdir() do directory
        checkpoint = joinpath(directory,"domain_error_n$(n).tsv")
        start_time = time()
        solution = solve(
            problem,operator,algorithm;
            grid_options...,CFL=cfl,layer=layer,excise=false,save=false,
            compute_error=true,error_every=1,checkpoint_file=checkpoint,
            scri_diagnostics=ScriDiagnosticSpec(lmax=lmax,every=1))
        elapsed = time()-start_time
        return solution,read_error_checkpoint(checkpoint),elapsed
    end
    domain_error = domain_error_measures(error_history,tfinal,exact_domain)
    isapprox(domain_error.final,result.final_L2_error;rtol=5e-14,atol=0) ||
        error("checkpoint and WaveResult final L2 errors disagree")
    radiation = result.radiation
    times = radiation.times
    exact_flux = similar(times)
    exact_field = zeros(ComplexF64,length(times),3)
    exact_news = zeros(ComplexF64,length(times),3)
    for i in eachindex(times)
        _,f1,f2,_ = Wavezone.pulse_profile_derivatives(ic,times[i]-scri)
        exact_flux[i] = 4pi*f2^2/3
        exact_field[i,:] .= dipole_mode_amplitudes(ic,f1)
        exact_news[i,:] .= dipole_mode_amplitudes(ic,f2)
    end
    numerical_field = hcat([
        radiation.field_modes[:,Wavezone.scri_mode_index(1,m)]
        for m in -1:1]...)
    numerical_news = hcat([
        radiation.news_modes[:,Wavezone.scri_mode_index(1,m)]
        for m in -1:1]...)
    field_error = relative_integrated_mode_error(
        times,numerical_field,exact_field)
    news_error = relative_integrated_mode_error(
        times,numerical_news,exact_news)
    flux_error = relative_integrated_error(
        times,radiation.energy_flux,exact_flux)
    total_exact = exact_total_energy(ic)
    total_error = abs(radiation.radiated_energy[end]-total_exact)/total_exact
    mode_energy = vec(sum(abs2,radiation.news_modes;dims=2))
    modal_energy_history = Wavezone._cumulative_interpolatory_integral(
        times,mode_energy)
    modal_energy = modal_energy_history[end]
    direct_modal_error = abs(modal_energy-radiation.radiated_energy[end]) /
                         total_exact
    parseval_error = relative_integrated_error(
        times,mode_energy,radiation.energy_flux)
    other_modes = findall(!=(1),radiation.mode_l)
    leakage = maximum(sum(abs2,radiation.news_modes[:,other_modes];dims=2)) /
              maximum(exact_flux)
    angular_noise = maximum(abs,radiation.angular_momentum_flux) /
                    (width*maximum(exact_flux))
    peak_flux = maximum(exact_flux)
    clear_index = searchsortedfirst(times,clear_time)
    tail_energy_fraction = abs(radiation.radiated_energy[end]-
                               radiation.radiated_energy[clear_index])/total_exact
    endpoint_flux_fraction = abs(radiation.energy_flux[end])/peak_flux
    row = (
        n=n,nr=nr,nr2=placement == :aligned ? nr2 : 0,
        grid_points=n^3+6n^2*(nr+(placement == :aligned ? nr2 : 0)),
        wall_seconds=wall_seconds,
        h=100.0/(n-1),dt=length(times)>1 ? times[2]-times[1] : NaN,
        area_error=abs(radiation.quadrature_area-4pi),
        domain_l2_rms=domain_error.rms,domain_l2_max=domain_error.maximum,
        final_tail_l2=domain_error.final,
        domain_l2_rms_relative=domain_error.rms_relative,
        domain_l2_max_relative=domain_error.maximum_relative,
        final_tail_fraction=domain_error.final_fraction,
        exact_domain_l2_rms=exact_domain.rms,
        exact_domain_l2_peak=exact_domain.peak,
        field_error=field_error,news_error=news_error,flux_error=flux_error,
        total_energy_error=total_error,direct_modal_error=direct_modal_error,
        parseval_error=parseval_error,
        mode_leakage=leakage,angular_noise=angular_noise,
        tail_energy_fraction=tail_energy_fraction,
        endpoint_flux_fraction=endpoint_flux_fraction,
        emitted_energy=radiation.radiated_energy[end],
        modal_energy=modal_energy,
        exact_energy=total_exact)
    push!(rows,row)
    haskey(options,"output") &&
        write_summary(options["output"],rows,metadata)
    global highest = (
        times=times,numerical=radiation.energy_flux,exact=exact_flux,n=n)
    @printf("  points=%d wall=%.1fs area=%.3e domain-L2-rms=%.3e (rel %.3e) domain-L2-max=%.3e (rel %.3e) final-tail-L2=%.3e (frac %.3e) field=%.3e news=%.3e flux-L2=%.3e integrated-E=%.3e direct/modal-E=%.3e direct/modal-L2=%.3e leakage=%.3e Jnoise=%.3e tail-E=%.3e endpoint=%.3e\n",
            row.grid_points,row.wall_seconds,row.area_error,row.domain_l2_rms,
            row.domain_l2_rms_relative,row.domain_l2_max,
            row.domain_l2_max_relative,row.final_tail_l2,
            row.final_tail_fraction,row.field_error,row.news_error,
            row.flux_error,
            row.total_energy_error,row.direct_modal_error,row.parseval_error,
            row.mode_leakage,row.angular_noise,row.tail_energy_fraction,
            row.endpoint_flux_fraction)
    if length(rows) >= 2
        previous = rows[end-1]
        for field in CONVERGENCE_FIELDS
            rate = pairwise_order(previous,row,field)
            @printf("  checkpoint %-18s order %.6f\n",String(field),rate)
        end
    end
    flush(stdout)
end

if length(rows) >= 2
    hs = getproperty.(rows,:h)
    for field in CONVERGENCE_FIELDS
        errors = getproperty.(rows,field)
        pairwise = [pairwise_order(rows[i],rows[i+1],field)
                    for i in 1:length(errors)-1]
        @printf("%s pairwise=%s fitted=%.6f\n",field,string(pairwise),
                fitted_order(hs,errors))
    end
end

if haskey(options,"output")
    println("Wrote "*abspath(options["output"]))
end

if haskey(options,"plot")
    path = abspath(options["plot"])
    mkpath(dirname(path))
    figure = Figure(size=(1000,430))
    ax1 = Axis(figure[1,1],xlabel="τ",ylabel="outward energy flux at scri+",
               title="Highest-resolution scri flux (n=$(highest.n))")
    lines!(ax1,highest.times,highest.exact;color=:black,linewidth=2,label="exact")
    lines!(ax1,highest.times,highest.numerical;color=:dodgerblue,linestyle=:dash,
           linewidth=2,label="numerical")
    axislegend(ax1;position=:rt)
    ax2 = Axis(figure[1,2],xscale=log10,yscale=log10,
               xlabel="h",ylabel="error measure",title="Diagnostic convergence")
    hs = getproperty.(rows,:h)
    field_errors = getproperty.(rows,:field_error)
    news_errors = getproperty.(rows,:news_error)
    scatterlines!(ax2,hs,getproperty.(rows,:domain_l2_rms_relative);
                  label="full-domain L2")
    scatterlines!(ax2,hs,field_errors;label="field modes")
    scatterlines!(ax2,hs,news_errors;label="news modes")
    scatterlines!(ax2,hs,getproperty.(rows,:total_energy_error);
                  label="integrated flux")
    scatterlines!(ax2,hs,getproperty.(rows,:direct_modal_error);
                  label="direct/modal")
    if length(rows) >= 2
        reference = field_errors[end].*(hs./hs[end]).^3
        lines!(ax2,hs,reference;color=:black,linestyle=:dot,
               linewidth=2,label="O(h³)")
    end
    axislegend(ax2;position=:rb)
    save(path,figure)
    println("Wrote $path")
end
