using Test
using Wavezone

# Independent flux integral of the exact real field on a finite sphere.
# This deliberately evaluates the evolved first-order state and performs the
# angular integral rather than reusing the one-dimensional reduction under
# test.  No numerical-worldtube interpolation is involved.
function exact_worldtube_incident_energy(profile,r;
                                         time_order=80,
                                         angular_order=8,
                                         azimuthal_order=16)
    time_nodes,time_weights = Wavezone.gausslegendre(time_order)
    mu_nodes,mu_weights = Wavezone.gausslegendre(angular_order)
    breakpoints = Wavezone._incoming_energy_breakpoints(profile)
    total_outward_energy = 0.0

    for interval in 1:(length(breakpoints)-1)
        left,right = breakpoints[interval],breakpoints[interval+1]
        midpoint = (left+right)/2
        half_width = (right-left)/2
        for it in eachindex(time_nodes)
            v = midpoint+half_width*time_nodes[it]
            t = v-r
            outward_power = 0.0
            for imu in eachindex(mu_nodes)
                mu = mu_nodes[imu]
                sintheta = sqrt(max(0.0,1-mu^2))
                for iphi in 1:azimuthal_order
                    phi = 2pi*(iphi-0.5)/azimuthal_order
                    x = r*sintheta*cos(phi)
                    y = r*sintheta*sin(phi)
                    z = r*mu
                    U = Wavezone.seed_fU(
                        profile,Wavezone.SVector{4,Float64}(t,x,y,z))
                    radial_derivative =
                        (x*U.ψx+y*U.ψy+z*U.ψz)/r
                    angular_weight = mu_weights[imu]*2pi/azimuthal_order
                    outward_power += angular_weight*r^2*U.Ψ*radial_derivative
                end
            end
            total_outward_energy +=
                half_width*time_weights[it]*outward_power
        end
    end
    return -total_outward_energy
end

@testset "analytic incoming-profile energy" begin
    # With zero carrier and unit ramp width the C7 tone integrals are exact
    # rationals.  They separately exercise f', f'', and f''' and make the
    # normalization test independent of a second numerical flux quadrature.
    zero_carrier_oracles = (
        (0,0,981552//215441),
        (1,1,528528//7429),
        (2,2,46702656//7429),
    )
    for (ell,m,expected) in zero_carrier_oracles
        oracle = IncomingMultipoleToneBurstIC(
            amplitude=1.0,center=10.0,plateau_width=2.0,
            ramp_width=1.0,frequency=0.0,phase=0.0,ell=ell,m=m)
        @test incoming_profile_energy(oracle;quadrature_order=16) ≈
              Float64(expected) rtol=5e-14
    end

    tone = IncomingMultipoleToneBurstIC(
        amplitude=0.7,center=80.0,plateau_width=20.0,
        ramp_width=10.0,frequency=0.25,phase=0.37,ell=1,m=1)
    energy = incoming_profile_energy(tone;quadrature_order=64)
    @test energy > 0
    @test energy ≈ incoming_profile_energy(
        tone;quadrature_order=128) rtol=2e-13

    # A normalized rotating harmonic makes the real-field energy independent
    # of m sign and carrier phase, and it scales quadratically with amplitude.
    opposite_m = IncomingMultipoleToneBurstIC(
        amplitude=0.7,center=80.0,plateau_width=20.0,
        ramp_width=10.0,frequency=0.25,phase=-1.1,ell=1,m=-1)
    doubled = IncomingMultipoleToneBurstIC(
        amplitude=1.4,center=95.0,plateau_width=20.0,
        ramp_width=10.0,frequency=0.25,phase=1.7,ell=1,m=1)
    @test incoming_profile_energy(opposite_m;quadrature_order=64) ≈
          energy rtol=3e-14
    @test incoming_profile_energy(doubled;quadrature_order=64) ≈
          4energy rtol=3e-14

    # The finite-radius flux includes all near-zone radial terms.  Their time
    # integrals cancel, leaving the radius-independent profile formula.
    for radius in (17.0,31.0)
        direct = exact_worldtube_incident_energy(tone,radius)
        @test direct ≈ energy rtol=2e-12 atol=2e-14
    end

    # The m=0 profile uses a real spherical harmonic, so its physical energy
    # is integral(real(f')^2), rather than half the complex-profile norm.
    monopole = IncomingMultipolePulseIC(
        amplitude=0.6,center=38.0,width=8.0,
        frequency=0.4,phase=0.23,ell=0,m=0)
    monopole_energy = incoming_profile_energy(
        monopole;quadrature_order=192)
    @test monopole_energy > 0
    @test exact_worldtube_incident_energy(
        monopole,19.0;time_order=128) ≈ monopole_energy rtol=2e-10

    @test_throws ArgumentError incoming_profile_energy(
        tone;quadrature_order=0)
end
