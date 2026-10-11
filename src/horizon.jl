# The apparent horizon: TreeAMR's interpolation, the ADM provider
# ApparentHorizonFinder and KorzynskiSpin consume, and the find.
#
# TreeGeneralizedHarmonic's `horizon.jl` with the GH extraction replaced by
# BSSN's, which is simpler: `γ_ij`, `∂_kγ_ij` and `K_ij` follow algebraically
# from `φ`, `γ̃_ij`, `K`, `Ã_ij` and the first derivatives of `φ` and `γ̃_ij`. On
# a forest with mirrors or a rotating seam TreeAMR folds each query point into
# the domain and turns the variables with the field set's parities and
# rotation, so the finder sees the whole surface.

"""
    Horizon(T = Float64; every = 1, N = 16, r_seed = 0, spin = true,
            unif_tol = 1e-8, atol = 0, maxiters = 1000, verbosity = 0)

The horizon analysis a case asks for: the cadence `every` (a find at record
`0, every, 2every, …`; `0` is never), the angular resolution `N` of
`EquiangularGrid(N − 1)`, the first seed sphere's radius `r_seed` (`0`: the
mean of the hole's analytic smallest and largest coordinate radii), whether to
compute the Korzyński spin, its uniformization tolerance, and the finder's own
`atol`, `maxiters` and `verbosity`. TreeGeneralizedHarmonic's `Horizon`.
"""
struct Horizon{T}
    every::Int
    N::Int
    r_seed::T
    spin::Bool
    unif_tol::Float64
    atol::Float64
    maxiters::Int
    verbosity::Int
end

function Horizon(::Type{T}=Float64; every::Integer=1, N::Integer=16, r_seed=zero(T),
                 spin::Bool=true, unif_tol=1.0e-8, atol=0.0, maxiters::Integer=1000,
                 verbosity::Integer=0) where {T}
    every ≥ 0 || throw(ArgumentError(
        "the horizon cadence is a number of records and cannot be negative, got " *
        "every = $every; 0 means never."))
    N > 1 || throw(ArgumentError(
        "the finder's angular resolution must be at least 2, got N = $N."))
    T(r_seed) ≥ 0 || throw(ArgumentError(
        "the seed radius must be non-negative, got $r_seed; zero derives it from " *
        "the hole's analytic horizon."))
    maxiters ≥ 0 || throw(ArgumentError("maxiters must be non-negative, got $maxiters."))
    unif_tol > 0 || throw(ArgumentError(
        "the uniformization tolerance must be positive, got $unif_tol."))
    0 ≤ verbosity ≤ 2 || throw(ArgumentError(
        "ApparentHorizonFinder's verbosity is 0, 1 or 2, got $verbosity."))
    return Horizon{T}(Int(every), Int(N), T(r_seed), spin, Float64(unif_tol),
                      Float64(atol), Int(maxiters), Int(verbosity))
end

const INTERP_VALUE = ((0, 0, 0),)
const INTERP_VALUE_GRAD = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))

# The variables the ADM extraction reads: `φ` (or `χ`), `γ̃_ij`, `K` (or `K̂`)
# and `Ã_ij`, and for Z4c `Θ`.
adm_vars(::BSSN) = collect(1:(OAT + 6))
adm_vars(::Z4c) = [collect(1:(OAT + 6)); ITHETA]

"""
    bssn_interpolate(fs, xs; q, vars = 1:fs.nvars, derivs = ((0, 0, 0),))

`vars` of `fs` at each point of `xs` by TreeAMR's tensor-product `Lagrange(q +
2)` interpolation over the containing block's stored points, which converges
one order faster than the scheme; the host array `vals[iv, k, j]` of variable
`vars[iv]`, derivative `derivs[k]` and point `j`. Ghosts must be filled first.
"""
function bssn_interpolate(fs::FieldSet{T,3}, xs::AbstractArray; q::Integer,
                          vars=1:fs.nvars, derivs=INTERP_VALUE) where {T}
    q ≥ 2 && iseven(q) || throw(ArgumentError(
        "the interpolation order follows the scheme's q, which is even and at " *
        "least 2, but q=$q"))
    pts = to_backend(get_backend(fs.work),
                     [SVector{3,T}(T(x[1]), T(x[2]), T(x[3])) for x in vec(xs)])
    res = TreeAMR.interpolate(fs, pts, Lagrange(Int(q) + 2); derivs=derivs, vars=vars)
    return res.values isa Array ? res.values : Array(res.values)
end

"""
    BSSNADMProvider(fs, q, formulation = BSSN())

The batched ADM provider `ApparentHorizonFinder` and `KorzynskiSpin` consume:
called with an array of points it returns an array of `ADMVars(γ, ∂γ, K)` of
the same shape, in `Float64`, from

    γ_ij = ψ γ̃_ij,   ∂_kγ_ij = ψ (∂_kγ̃_ij + γ̃_ij ∂_k ln ψ),   K_ij = ψ Ã_ij + ⅓ γ_ij K,

with `ψ = e^{4φ}` for BSSN and `ψ = 1/χ`, `K = K̂ + 2Θ` for Z4c.

It keeps a one-entry cache keyed on the identity of the query array, because
`KorzynskiSpin` asks for `γ` and `K` of the same points in two calls.
"""
mutable struct BSSNADMProvider{F,P}
    const fs::F
    const q::Int
    const formulation::P
    lastxs::Any
    lastvals::Any
end

BSSNADMProvider(fs::FieldSet, q::Integer, formulation::Formulation=BSSN()) =
    BSSNADMProvider{typeof(fs),typeof(formulation)}(fs, Int(q), formulation, nothing,
                                                    nothing)

# `ψ` and `∂_k ln ψ` from the interpolated slot 1 and its gradient, and the
# trace `K`.
_conformal(::BSSN, v, dv) = (exp(4 * v), 4 .* dv)
_conformal(::Z4c, v, dv) = (1 / v, -dv ./ v)

function (p::BSSNADMProvider)(xs::AbstractArray)
    p.lastxs === xs && return p.lastvals
    f = p.formulation
    vars = adm_vars(f)
    vals = bssn_interpolate(p.fs, xs; q=p.q, vars=vars, derivs=INTERP_VALUE_GRAD)
    R = Float64
    out = similar(xs, ADMVars{Float64})
    for (j, i) in enumerate(eachindex(xs))
        # variable `v`'s value (`k = 1`) or `∂_{k−1}`; the variables are `vars`,
        # in order, so `v ≤ 14` is its own row and Θ the last
        val(v, k=1) = tofloat64(vals[v == ITHETA ? length(vars) : v, k, j])
        ψ, dlnψ = _conformal(f, val(1), SVector{3,R}(val(1, 2), val(1, 3), val(1, 4)))
        third = 1 / 3
        gt(a, b) = val(OGT + sym_index(a, b))
        γ = SMatrix{3,3,R}(ψ * gt(a, b) for a in 1:3, b in 1:3)
        trK = f isa Z4c ? val(ITRK) + 2 * val(ITHETA) : val(ITRK)
        K = SMatrix{3,3,R}(ψ * val(OAT + sym_index(a, b)) + third * γ[a, b] * trK
                           for a in 1:3, b in 1:3)
        ∂γ = SArray{Tuple{3,3,3},R}(ψ * (val(OGT + sym_index(a, b), c + 1) +
                                         dlnψ[c] * gt(a, b))
                                    for a in 1:3, b in 1:3, c in 1:3)
        out[i] = ADMVars(γ, ∂γ, K)
    end
    p.lastxs = xs
    p.lastvals = out
    return out
end

"""
    horizon_radii(points, θs, center) -> (r_min, r_mean, r_max)

The coordinate radii of a found surface about `center`: the extremes over the
collocation points, and their `sin θ`-weighted mean.
"""
function horizon_radii(points::AbstractMatrix{<:SVector{3}}, θs,
                       center::SVector{3,Float64})
    rs = [sqrt(sum(abs2, p - center)) for p in points]
    wsum = 0.0
    rsum = 0.0
    for ij in CartesianIndices(rs)
        w = sin(θs[ij[1]])
        wsum += w
        rsum += w * rs[ij]
    end
    return minimum(rs), rsum / wsum, maximum(rs)
end

"""
    find_bssn_horizon(p::BSSNProblem, u, t; N = 16, r_seed = nothing,
                      origin = the case's center, hlm = nothing, spin = true,
                      unif_tol = 1e-8, atol = 0, maxiters = 1000, verbosity = 0)

Find the apparent horizon of the state `u` at time `t`:

    (; success, iters, origin, r_min, r_mean, r_max, area, M_irr, J, spin_axis,
       M_ch, hlm, H_norm, spin_success)

`ApparentHorizonFinder`'s fast flow over [`BSSNADMProvider`](@ref), seeded with
the sphere `(origin, r_seed)` or, given `hlm`, with that shape; the Korzyński
spin `J` on the same grid; and `M_irr = √(A/16π)`, `M_ch = √(M_irr² +
J²/(4 M_irr²))`. For Kerr, `A = 8π M r₊`, `J = M a` and `M_ch = M`. The radii
are about the case's center. A failed spin leaves `J = NaN` without failing the
find. The state is scattered and the ghosts filled first.
"""
function find_bssn_horizon(p::BSSNProblem{T,G,q}, u, t; N::Integer=16, r_seed=nothing,
                           origin=nothing, hlm=nothing, spin::Bool=true,
                           unif_tol=1.0e-8, atol=0.0, maxiters::Integer=1000,
                           verbosity::Integer=0) where {T,G,q}
    case = p.case
    prepare!(p, u, T(t))
    c64 = SVector{3,Float64}(tofloat64.(case.center))
    x0 = origin === nothing ? c64 : SVector{3,Float64}(Float64.(Tuple(origin)))
    provider = BSSNADMProvider(p.U, q, case.formulation)
    result = if hlm !== nothing
        find_horizon(provider, x0, Vector{ComplexF64}(hlm), Float64(atol), Int(maxiters);
                     verbosity=Int(verbosity))
    else
        M, a = tofloat64(case.mass), tofloat64(case.spin)
        r0 = r_seed !== nothing ? Float64(r_seed) :
             M > 0 ? (horizon_radius(M, a) + sqrt(horizon_radius(M, a)^2 + a^2)) / 2 : 0.0
        r0 > 0 || throw(ArgumentError(
            "the seed sphere needs a positive radius: pass r_seed, or give the " *
            "case a hole (a positive mass)."))
        find_horizon(provider, x0, Int(N), r0, Float64(atol), Int(maxiters);
                     verbosity=Int(verbosity))
    end
    points = horizon_points(result)
    θs, _ = horizon_grid(result.grid)
    r_min, r_mean, r_max = horizon_radii(points, θs, c64)
    area = result.area
    M_irr = sqrt(area / (16π))
    J, axis, spin_success = spin ? _horizon_spin(result, provider, Float64(unif_tol)) :
                            (NaN, SVector{3,Float64}(NaN, NaN, NaN), false)
    M_ch = isnan(J) ? NaN : sqrt(M_irr^2 + J^2 / (4 * M_irr^2))
    return (success=result.success, iters=result.iters, origin=result.origin,
            r_min=r_min, r_mean=r_mean, r_max=r_max, area=area, M_irr=M_irr, J=J,
            spin_axis=axis, M_ch=M_ch, hlm=result.hlm, H_norm=result.H_norm,
            spin_success=spin_success)
end

# The Korzyński spin on the converged surface, with its failure contained.
function _horizon_spin(result, provider, unif_tol::Float64)
    metric3(xs::AbstractArray) = map(v -> v.γ, provider(xs))
    excurv3(xs::AbstractArray) = map(v -> v.K, provider(xs))
    try
        s = horizon_spin(result, metric3, excurv3; unif_tol=unif_tol)
        return s.J, s.axis_embedding, s.success
    catch e
        e isa InterruptException && rethrow()
        return NaN, SVector{3,Float64}(NaN, NaN, NaN), false
    end
end
