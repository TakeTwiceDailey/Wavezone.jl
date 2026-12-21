# Wavezone: a 3D scalar-wave-equation solver on a cube-in-sphere domain, built
# on ParallelStencil.jl for CPU/GPU dispatch. High-order upwind
# summation-by-parts finite-difference operators in space, low-storage
# explicit Runge-Kutta schemes in time. See README.md for usage.
module Wavezone

const ASSERTS = true

using ParallelStencil
using CellArrays, StaticArrays

import Base: -,*,+,/, intersect,isnan,abs

using HDF5
using FileIO

using Printf, ForwardDiff

using Tensorial, LinearAlgebra, LaTeXStrings

using Parameters, SmartAsserts, ProgressBars

using CairoMakie
using Colors

using RootSolvers

using SpecialFunctions, FastGaussQuadrature

SmartAsserts.set_enabled(ASSERTS)

# User-editable simulation defaults (WaveConfig.toml) -- no dependency on
# anything else, so this can load first.
include("config.jl")

# Backend selection (USE_GPU, @init_parallel_stencil) -- must come before
# anything using CellArray/@parallel_indices.
include("backend.jl")

# Core types (Params, StateVector, BoundaryPoint, tensor aliases) -- must
# come before physics.jl/operators/*, both of which reference these types
# at parse time.
include("types.jl")

# Physical model attached to a WaveProblem. The default VacuumWave leaves the
# existing source-free equations unchanged; compact Cartesian source models
# specialize the pointwise hook without modifying shell/layer equations.
include("models/abstract.jl")

# Physics flux functions and index arithmetic shared by every spatial
# operator.
include("physics.jl")
include("operators/shared.jl")

# Dispatchable spatial-operator hierarchy: each finite-difference scheme is
# a singleton type, selected via ordinary dispatch rather than a config flag.
include("operators/abstract.jl")
include("operators/directional.jl")
include("operators/dp21.jl")
include("operators/dp31.jl")
include("operators/dp42.jl")
include("operators/dp52.jl")
include("operators/dp63.jl")
include("operators/dp73.jl")
include("operators/dp84.jl")
include("operators/dp94.jl")
include("operators/dp42_disp.jl")
include("operators/dp52_disp.jl")
include("operators/dp63_disp.jl")
include("operators/dp73_disp.jl")

# Dispatchable initial-condition hierarchy.
include("ic/abstract.jl")
include("ic/plane_wave.jl")
include("ic/outgoing_dipole_pulse.jl")
include("ic/binary_orbiting_charge.jl")
include("ic/incoming_multipole_pulse.jl")
include("ic/scattering_incident.jl")
include("ic/polynomial_pulse.jl")
include("ic/four_scalar.jl")
# Generalized-Lorenz gauge source of the 4-potential system, and the
# electromagnetic initial data that use it.
include("models/gauge.jl")
include("ic/potential_plane_wave.jl")
include("ic/gauge_constraint_mode.jl")
include("ic/em_test_fields.jl")
include("ic/potential_dipole_pulse.jl")
include("ic/potential_magnetic_dipole.jl")
include("ic/binary_charge_dipole.jl")
include("ic/binary_absorber_potential.jl")
include("ic/binary_scattering.jl")

# Prescribed incident-wave generation is implemented as a lower-order source
# confined to the Cartesian block.  It follows the IC include because the
# injector reuses the same exact advanced-time multipole profile.
include("models/incoming_wave_injection.jl")
include("models/orbiting_binary_absorber.jl")
include("models/incoming_potential_dipole.jl")

# Cubed-sphere domain geometry and block/face connectivity.
include("domain/cubed_sphere.jl")
include("domain/inner_shell.jl")
include("domain/mortar.jl")
include("domain/overlap.jl")
include("domain/connections.jl")

# Regular covector sources and reconstruction for the conformal-Lorenz
# Maxwell layer. Its principal fluxes are the existing wave fluxes.
include("models/potential_layer.jl")

# Host-side future-null-infinity quadrature, waveform/mode extraction, and
# stress-tensor flux diagnostics. This is deliberately separate from the
# evolution kernels and their device-side Params object.
include("diagnostics/scri.jl")
include("diagnostics/interaction.jl")
include("diagnostics/slice_charges.jl")
include("diagnostics/absorber_flux.jl")
include("diagnostics/incident_energy.jl")
include("diagnostics/maxwell.jl")
include("diagnostics/maxwell_scri.jl")
include("diagnostics/layer_energy.jl")
include("diagnostics/scri_error.jl")
include("diagnostics/live_history.jl")

# Per-timestep core kernels (SAT boundary terms, RHS, face sync, error/
# extrapolation), each taking the active operator/initial-condition as
# explicit arguments rather than closing over module-level constants.
include("core/boundary.jl")
include("core/components.jl")
include("core/maxwell_boundary.jl")
include("core/rhs.jl")
include("core/discrete_seed.jl")
include("core/sync.jl")
include("core/error.jl")

# Dispatchable RK-algorithm hierarchy.
include("rk/abstract.jl")
include("rk/three_s_star_tableaus.jl")
include("rk/two_s_star_tableaus.jl")
include("rk/registers.jl")

# Visualization (CairoMakie).
include("visualization/makie.jl")

# Performance/memory estimate helpers.
include("perf.jl")

# Top-level solve() API.
include("solve.jl")

export solve, run_simulation, WaveProblem, WaveResult
export ScriDiagnosticSpec, ScriSample, RadiationDiagnostics
export InteractionDiagnosticSpec, InteractionSample, InteractionDiagnostics
export SliceChargeDiagnosticSpec, SliceChargeSample, SliceChargeDiagnostics
export AbsorberFluxDiagnosticSpec, AbsorberFluxSample, AbsorberFluxDiagnostics
export read_live_history, cumulative_time_integral
export MaxwellDiagnosticSpec, MaxwellDiagnostics, MaxwellScriDiagnosticSpec, MaxwellScriDiagnostics, ScriErrorDiagnosticSpec, ScriErrorDiagnostics
export LayerEnergyDiagnosticSpec, LayerEnergyDiagnostics
export incoming_profile_energy
export scalar_spherical_harmonic, scri_mode_index
export AbstractWaveModel, VacuumWave, CompositeWaveModel
export IncomingMultipoleInjector, injection_time_window, IncomingPotentialDipoleInjector, ZeroPotentialIC
export OrbitingBinaryAbsorber, absorber_centers, absorber_coefficient
export helical_derivative, helical_dissipation_density
export AbstractHyperboloidalPlacement, HyperboloidalLayerSpec, AlignedLayer, EmbeddedLayer
export AbstractPotentialLayerForm, CovectorPotential, InertialPotential
export AbstractInitialCondition, PlaneWaveIC, OutgoingDipolePulseIC, BinaryScalarChargeIC, BinaryChargeDipoleIC, BinaryAbsorberPotentialIC
export PotentialMagneticDipolePulseIC
export ZeroInitialData, IncomingMultipolePulseIC, IncomingMultipoleToneBurstIC, PolynomialPulseIC
export AbstractSpatialOperator, CenteredOperator, AsymmetricOperator, SpatialOperatorKernel
export DP21, DP31, DP42, DP52, DP63, DP73, DP84, DP94
export DP42Dispersive, DP52Dispersive, DP63Dispersive, DP73Dispersive
export Centered, Asymmetric
export WaveOperator, DirectionalOperator, OuterDirectionalOperator
export AbstractRKAlgorithm, ThreeSStarRK, TwoSStarRK
export RK32, RK53, RK94, RK105, RK173, RK184, RK205, RK33, RK54

end
