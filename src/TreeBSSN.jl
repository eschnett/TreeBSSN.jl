module TreeBSSN

using TreeAMR
import SpacetimeMetrics
using SpacetimeMetrics: AbstractMetric, KerrSchild, Minkowski, dmetric
using ApparentHorizonFinder: ADMVars, find_horizon, horizon_grid, horizon_points
using KorzynskiSpin: horizon_spin
import KernelAbstractions
using KernelAbstractions: @Const, @index, @kernel
using KernelAbstractions: Backend, CPU, allocate, get_backend
using LinearAlgebra: det
using Dates: Dates, DateTime
using TOML: TOML
import IMEXRungeKutta as IRK
using StaticArrays: SArray, SMatrix, SVector
using SIMD: Vec, vifelse
using Base.Cartesian: @nexprs, @ntuple

# Devices
export hostcopy

# Pointwise algebra
export NV, VARIABLE_NAMES, sym_index, BSSNGauge, BSSNCaps
export Formulation, BSSN, Z4c, nvars, variable_names
export bssn_rhs_point, bssn_constraints_point, bssn_from_metric, adm_from_bssn
export z4c_rhs_point, z4c_constraints_point, z4c_from_metric, adm_from_state
export state_rhs_point, state_constraints_point, state_from_metric
export bssn_enforce, state_enforce

# Stencils
export derivative_weights, dissipation_weights, dissipation_rank, upwind_weights
export apply_stencil, apply_mixed_stencil

# Backgrounds, cases and initial data
export SmoothedKerrSchild, smoothed_radius, horizon_radius, bssn_state, exact_state
export PunctureData, KerrPunctureData, kerr_puncture_state, horizon_seed_radius
export BSSNCase, minkowski_case, kerr_schild_box_case, hole_case, puncture_case
export bssn_forest, hole_forest, state_callback, fill_exact!, add_noise!

# Boundaries
export dirichlet, has_outer_face, state_parity, even_parity, state_rotation,
       identity_rotation

# Evolution and time integration
export BSSNProblem, bssn_rhs!, bssn_dt, convergence_rate, default_simd_width
export state_partition, bssn_limiter!, bssn_integrator, bssn_solve

# Constraints, errors and norms
export AllPoints, ExcludedSphere, ShellMask, case_mask
export bssn_constraints!, bssn_error!, counted_volume, masked_norms
export constraint_norms, level_constraint_norms, error_norms

# The horizon
export Horizon, BSSNADMProvider, bssn_interpolate, find_bssn_horizon, horizon_radii

# The driver
export evolve!, forest_levels, state_extrema, variable_shells

# SimWatch status files
export SimWatchWriter, simwatch_update!, simwatch_finish!, simwatch_document
export write_simwatch

include("precision.jl")
include("device.jl")
include("pointwise.jl")
include("stencils.jl")
include("initialdata.jl")
include("boundaries.jl")
include("lanes.jl")
include("evolution.jl")
include("stepping.jl")
include("constraints.jl")
include("horizon.jl")
include("driver.jl")
include("simwatch.jl")

end
