function exact_scri_data(n; placement=:embedded, tau=25.5,
                         ic=Wavezone.OutgoingDipolePulseIC(
                             Amp=2.0,r0=105.0,width=35.0,
                             direction=(1,2,3)))
    if placement == :embedded
        params = Wavezone.Params(
            n=n,nr=n,nr2=n,l=100.0,Rout=120.0,Rout2=120.0,
            Rlayer=90.0,Rscri=120.0,CFL=0.05,tmax=0.2,
            outer_layers=false,hyperboloidal_layer=true,
            embedded_layer=true,excise=false)
        _,Os,geom,_,_,_ = Wavezone.CPU_allocations(Wavezone.RK53(),params)
        ri = params.nr
        C = Wavezone.hyperboloidal_coefficients(params,params.Rscri)
        for block in 1:6,pi in 1:n,qi in 1:n
            inds = (block,ri,pi,qi)
            X = Wavezone.cube_to_sphere_face_point(params,inds)
            xmu = Wavezone.SVector{4,Float64}(tau,X...)
            point = Wavezone.outer_Jacobian(params,xmu,inds)
            geom.Λ[inds...] = point
            Os[1][inds...] = Wavezone.hyperboloidal_fU(ic,xmu,C)
        end
        return params,Os[1],geom.Λ,ri,ic
    elseif placement == :aligned
        params = Wavezone.Params(
            n=n,nr=9,nr2=9,l=100.0,Rout=110.0,Rout2=120.0,
            Rlayer=110.0,Rscri=120.0,CFL=0.05,tmax=0.2,
            outer_layers=true,hyperboloidal_layer=true,
            embedded_layer=false,excise=false)
        _,_,_,_,Os2,geom2 = Wavezone.CPU_allocations(Wavezone.RK53(),params)
        ri = params.nr2
        C = Wavezone.hyperboloidal_coefficients(params,params.Rscri)
        for block in 1:6,pi in 1:n,qi in 1:n
            inds = (block,ri,pi,qi)
            X = Wavezone.hyperboloidal_layer_face_point(params,inds)
            xmu = Wavezone.SVector{4,Float64}(tau,X...)
            point = Wavezone.hyperboloidal_layer_Jacobian(params,xmu,inds)
            geom2.Λ[inds...] = point
            Os2[1][inds...] = Wavezone.hyperboloidal_fU(ic,xmu,C)
        end
        return params,Os2[1],geom2.Λ,ri,ic
    end
    error("unknown placement")
end

@testset "radiation diagnostics" begin
    @testset "outgoing bump shape and compatibility" begin
        shaped = Wavezone.OutgoingDipolePulseIC(
            Amp=2.0,r0=10.0,width=5.0,shape=4.0,direction=(1,0,0))
        f0,f1,f2,f3 = Wavezone.pulse_profile_derivatives(shaped,-10.0)
        @test f0 == 2.0
        @test f1 == 0.0
        @test f2 ≈ -2*shaped.shape*shaped.Amp/shaped.width^2 rtol=2eps()
        @test f3 == 0.0
        @test Wavezone.pulse_profile_derivatives(shaped,-4.9) ==
              (0.0,0.0,0.0,0.0)
        @test_throws Exception Wavezone.OutgoingDipolePulseIC(
            r0=10.0,width=5.0,shape=0.0)

        legacy = Wavezone.OutgoingDipolePulseIC(
            2.0,10.0,5.0,1.0,0.0,0.0)
        @test legacy.shape == 1.0
        @test Wavezone.pulse_profile_derivatives(legacy,-10.0)[3] ≈
              -2*legacy.Amp/legacy.width^2 rtol=2eps()
    end

    @testset "spherical-harmonic convention" begin
        @test Wavezone.scalar_spherical_harmonic(0,0,0.3,-0.4,sqrt(0.75)) ≈
              inv(sqrt(4pi)) rtol=2e-15
        @test Wavezone.scalar_spherical_harmonic(1,0,0.0,0.0,1.0) ≈
              sqrt(3/(4pi)) rtol=2e-15
        @test Wavezone.scalar_spherical_harmonic(1,1,1.0,0.0,0.0) ≈
              -sqrt(3/(8pi)) rtol=2e-15
        for ell in 0:5,m in 1:ell
            Y = Wavezone.scalar_spherical_harmonic(
                ell,m,0.3,-0.4,sqrt(0.75))
            Ym = Wavezone.scalar_spherical_harmonic(
                ell,-m,0.3,-0.4,sqrt(0.75))
            @test Ym ≈ (-1)^m*conj(Y) rtol=5e-14 atol=5e-14
        end
    end

    @testset "cubed-sphere SBP surface rule" begin
        area_errors = Float64[]
        for n in (17,25)
            params,_,geometry,ri,_ = exact_scri_data(n)
            op = Wavezone.Asymmetric(Wavezone.DP52())
            grid = Wavezone.build_scri_quadrature(
                geometry,ri,params,op,3)
            push!(area_errors,abs(grid.area-4pi))
            @test all(>(0),grid.weights)
            for axis in 1:3
                @test abs(sum(grid.weights.*grid.directions[:,axis])) < 2e-13
                second = sum(grid.weights.*grid.directions[:,axis].^2)
                @test abs(second-4pi/3) < 8e-5
            end

            nmodes = length(grid.mode_l)
            gram_error = 0.0
            for a in 1:nmodes,b in 1:nmodes
                integral = 0.0+0.0im
                for point in eachindex(grid.weights)
                    nx,ny,nz = grid.directions[point,:]
                    Ya = Wavezone.scalar_spherical_harmonic(
                        grid.mode_l[a],grid.mode_m[a],nx,ny,nz)
                    Yb = Wavezone.scalar_spherical_harmonic(
                        grid.mode_l[b],grid.mode_m[b],nx,ny,nz)
                    integral += grid.weights[point]*conj(Ya)*Yb
                end
                target = a == b ? 1.0 : 0.0
                gram_error = max(gram_error,abs(integral-target))
            end
            @test gram_error < 8e-5
        end
        @test area_errors[2] < area_errors[1]/5

        # The same spherical endpoint map must give the same rule in both
        # supported layer placements.
        pe,se,ge,re,_ = exact_scri_data(17;placement=:embedded)
        pa,sa,ga,ra,_ = exact_scri_data(17;placement=:aligned)
        op = Wavezone.Asymmetric(Wavezone.DP52())
        qe = Wavezone.build_scri_quadrature(ge,re,pe,op,2)
        qa = Wavezone.build_scri_quadrature(ga,ra,pa,op,2)
        @test qa.weights ≈ qe.weights rtol=2e-13 atol=2e-15
        @test qa.directions ≈ qe.directions rtol=2e-15 atol=2e-15
    end

    @testset "exact outgoing dipole at scri" begin
        tau = 25.5
        params,state,geometry,ri,ic = exact_scri_data(25;tau=tau)
        spec = Wavezone.ScriDiagnosticSpec(lmax=3,every=1)
        grid = Wavezone.build_scri_quadrature(
            geometry,ri,params,Wavezone.Asymmetric(Wavezone.DP52()),spec.lmax)
        sample = Wavezone.extract_scri!(Wavezone.ScriExtractor(spec,grid),state,ri)
        _,f1,f2,_ = Wavezone.pulse_profile_derivatives(ic,tau-params.Rscri)
        exact_energy = 4pi*f2^2/3
        @test sample.energy_flux ≈ exact_energy rtol=2e-5
        @test maximum(abs,sample.angular_momentum_flux) <
              2e-12*max(exact_energy,1.0)

        ampF,ampN = -f1,-f2
        expected_F = Dict(
            (1,-1) => ampF*sqrt(2pi/3)*(ic.px+im*ic.py),
            (1,0)  => ampF*sqrt(4pi/3)*ic.pz,
            (1,1)  => -ampF*sqrt(2pi/3)*(ic.px-im*ic.py))
        expected_N = Dict(
            (1,-1) => ampN*sqrt(2pi/3)*(ic.px+im*ic.py),
            (1,0)  => ampN*sqrt(4pi/3)*ic.pz,
            (1,1)  => -ampN*sqrt(2pi/3)*(ic.px-im*ic.py))
        for (mode,value) in expected_F
            k = Wavezone.scri_mode_index(mode...)
            @test sample.field_modes[k] ≈ value rtol=2e-5 atol=2e-12
            @test sample.news_modes[k] ≈ expected_N[mode] rtol=2e-5 atol=2e-12
        end
        leakage = maximum(abs,sample.news_modes[k] for k in eachindex(sample.news_modes)
                          if grid.mode_l[k] != 1)
        @test leakage < 1e-5*maximum(abs,sample.news_modes)
        @test sum(abs2,sample.news_modes) ≈ sample.energy_flux rtol=3e-5
    end

    @testset "rotating dipole fixes the Jz sign" begin
        params,_,geometry,ri,_ = exact_scri_data(25)
        omega,q = 0.7,0.4
        spec = Wavezone.ScriDiagnosticSpec(
            lmax=2,every=1,rotation_rate=0.2)
        grid = Wavezone.build_scri_quadrature(
            geometry,ri,params,Wavezone.Asymmetric(Wavezone.DP52()),spec.lmax)
        slice = Array{Wavezone.ScalarState}(undef,6,params.n,params.n)
        point = 0
        c,s = cos(omega*q),sin(omega*q)
        for qi in 1:params.n,pi in 1:params.n,block in 1:6
            point += 1
            nx,ny,nz = grid.directions[point,:]
            F = nx*c+ny*s
            N = omega*(-nx*s+ny*c)
            dx,dy,dz = c/grid.radius^2,s/grid.radius^2,0.0
            dn = nx*dx+ny*dy+nz*dz
            P = -2N/grid.radius-dn
            slice[block,pi,qi] = Wavezone.StateVector(
                F/grid.radius,dx,dy,dz,P)
        end
        sample = Wavezone.extract_scri!(Wavezone.ScriExtractor(spec,grid),slice,nothing)
        exact_energy = 4pi*omega^2/3
        @test sample.energy_flux ≈ exact_energy rtol=2e-5
        @test sample.angular_momentum_flux[3] ≈ exact_energy/omega rtol=2e-5
        @test abs(sample.angular_momentum_flux[1]) < 2e-12
        @test abs(sample.angular_momentum_flux[2]) < 2e-12
        @test sample.helical_flux ≈
              exact_energy*(1-spec.rotation_rate/omega) rtol=2e-5
    end

    @testset "time integration and portable HDF output" begin
        times = collect(range(0.0,1.0,length=11))
        values = times.^3
        cumulative = Wavezone._cumulative_interpolatory_integral(times,values)
        @test cumulative[end] ≈ 0.25 rtol=2e-14 atol=2e-14

        # A forced-final cut can be much closer than the regular diagnostic
        # cadence. Its positive flux contribution must remain positive rather
        # than using an unstable nonuniform quadratic rule.
        tail_times = [0.0,10.0,11.0]
        tail_values = [1.0,2.0,4.0]
        tail = Wavezone._cumulative_interpolatory_integral(
            tail_times,tail_values)
        @test tail == [0.0,15.0,18.0]
        @test all(diff(tail) .>= 0)

        params,state,geometry,ri,_ = exact_scri_data(17)
        spec = Wavezone.ScriDiagnosticSpec(lmax=1,every=2)
        extractor = Wavezone.ScriExtractor(
            spec,Wavezone.build_scri_quadrature(
                geometry,ri,params,Wavezone.Asymmetric(Wavezone.DP52()),1))
        sample = Wavezone.extract_scri!(extractor,state,ri)
        history = Wavezone.ScriHistory(2,4)
        Wavezone.record_scri_sample!(history,0.0,sample)
        Wavezone.record_scri_sample!(history,0.1,sample)
        result = Wavezone.finalize_scri_history(history,extractor)

        mktempdir() do directory
            path = joinpath(directory,"diagnostics.h5")
            Wavezone.HDF5.h5open(path,"w") do file
                outer = Wavezone.OuterDirectionalOperator(
                    radial=Wavezone.Asymmetric(Wavezone.DP42()),
                    transverse=Wavezone.Asymmetric(Wavezone.DP52()))
                output = Wavezone.create_scri_datasets(
                    file,2,extractor,"embedded",outer)
                Wavezone.write_scri_sample!(output,1,0.0,sample)
                Wavezone.write_scri_sample!(output,2,0.1,sample)
                Wavezone.write_scri_integrals!(output,result)
            end
            Wavezone.HDF5.h5open(path,"r") do file
                @test size(file["scri/field_modes_real"]) == (4,2)
                @test read(file["scri/mode_l"]) == Int32[0,1,1,1]
                @test read(file["scri/samples_written"])[1] == 2
                @test read(file["scri/integrals_finalized"])[1] == 1
                @test read(file["scri/radiated_energy"])[end] ≈
                      result.radiated_energy[end]
            end
        end
    end

    @testset "solve wiring and finalized HDF diagnostics" begin
        mktempdir() do directory
            ic = Wavezone.OutgoingDipolePulseIC(
                Amp=1.0,r0=35.0,width=10.0,direction=(1,2,3))
            problem = Wavezone.WaveProblem(ic;l=100.0,tmax=0.01)
            layer = Wavezone.HyperboloidalLayerSpec(
                onset=90.0,scri=120.0,
                placement=Wavezone.EmbeddedLayer())
            result = Wavezone.solve(
                problem,Wavezone.Asymmetric(Wavezone.DP52()),Wavezone.RK53();
                n=13,nr=10,CFL=0.2,layer=layer,excise=false,
                save=true,compute_error=false,outdir=directory,
                scri_diagnostics=Wavezone.ScriDiagnosticSpec(lmax=1,every=2))

            @test result.radiation isa Wavezone.RadiationDiagnostics
            @test result.radiation.times == [0.0,problem.tmax]
            files = filter(path -> endswith(path,".h5"),readdir(directory;join=true))
            @test length(files) == 1
            Wavezone.HDF5.h5open(only(files),"r") do file
                @test read(file["scri/samples_written"])[1] == 2
                @test read(file["scri/integrals_finalized"])[1] == 1
                @test read(file["scri/times"]) == result.radiation.times
            end
        end
    end
end
