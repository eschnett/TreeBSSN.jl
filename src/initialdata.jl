# Backgrounds, cases and initial data.
#
# A case is data: the analytic background its initial and boundary data come
# from, its box and faces, the gauge and the caps, and the Kreiss–Oliger
# amplitude. Everything a kernel reads from it is `isbits`.

# --- the smoothed Kerr-Schild hole --------------------------------------------------

"""
    SmoothedKerrSchild(M, a; ε)
    SmoothedKerrSchild{T}(M, a; ε)

A Kerr black hole of mass `M` and spin parameter `a` (`|a| < M`, along `+z`)
in Kerr-Schild coordinates, with the singularity smoothed away inside the
spheroidal radius `r < ε` — Cactus's `Exact` thorn's `Kerr/Kerr-Schild` model
with `parabolic = yes`, `power = 8`, which is what `ks-mclachlan.par` evolves
(`Exact/src/metrics/Kerr_KerrSchild.F`).

The Kerr-Schild radius `r`, `r⁴ − r²(ρ² − a²) − a²z² = 0`, is replaced where
`r < ε` by the even polynomial

    r_s = ε (35/128 + 35/32 s − 35/64 s² + 7/32 s³ − 5/128 s⁴),   s = r²/ε²,

which joins `r` at `r = ε` with the same value and slope and vanishing second to
fourth derivatives (`C⁴`), and is `35ε/128` at the ring. Everything else is
evaluated with `r_s`: `H = M r³/(r⁴ + a²z²)` and the one-form
`l = (1, (r x + a y)/(r² + a²), (r y − a x)/(r² + a²), z/r)`.

**The metric is built from its 3+1 parts**, as the `Exact` thorn's lapse and
shift are:

    γ_ij = δ_ij + 2H l_i l_j,   α = 1/√(1 + 2H),   β^i = 2H l_i/(1 + 2H).

Outside `r < ε`, where `l` is null, this is Kerr-Schild's `g = η + 2H l ⊗ l`
exactly. Inside, `l` is not null and `η + 2H l ⊗ l` is not even Lorentzian at
the center — its `g_tt` is positive there — so the thorn takes `α` and `β` from
`η − 2H l ⊗ l` instead of from the inverse of the metric it evolves. Building
the 4-metric from `(α, β^i, γ_ij)` gives the thorn's initial data exactly, from
a metric that is a metric everywhere: the slice is spacelike, `α > 0`, and every
derivative `SpacetimeMetrics` takes of it is consistent. It is not vacuum where
`r < ε`, which lies inside the inner horizon for `ε` below `r₋`, and inside the
outer horizon for `ε < r₊` (`ks-mclachlan.par`: `M = 1`, `a = 0.8`, `ε = 1`,
`r₋ = 0.4`, `r₊ = 1.6`).
"""
struct SmoothedKerrSchild{T} <: AbstractMetric
    mass::T
    spin::T
    ε::T
    SmoothedKerrSchild{T}(mass::T, spin::T, ε::T) where {T} = new{T}(mass, spin, ε)
end

function SmoothedKerrSchild{T}(mass, spin=zero(T); ε) where {T}
    T(mass) > 0 || throw(ArgumentError("the mass must be positive, got $mass"))
    abs(T(spin)) < T(mass) || throw(ArgumentError(
        "the spin parameter must satisfy |a| < M, got a = $spin and M = $mass"))
    T(ε) > 0 || throw(ArgumentError(
        "the smoothing radius ε must be positive (use SpacetimeMetrics.KerrSchild " *
        "for the unsmoothed hole), got $ε"))
    return SmoothedKerrSchild{T}(T(mass), T(spin), T(ε))
end

function SmoothedKerrSchild(mass, spin=0; ε)
    T = float(promote_type(typeof(mass), typeof(spin), typeof(ε)))
    return SmoothedKerrSchild{T}(mass, spin; ε=ε)
end

Base.nameof(ks::SmoothedKerrSchild) =
    "smoothed Kerr-Schild metric (M=$(ks.mass), a=$(ks.spin), ε=$(ks.ε))"

"""
    smoothed_radius(r², ε) -> r_s

The Kerr-Schild radius from its square, replaced inside `ε` by
[`SmoothedKerrSchild`](@ref)'s polynomial in `r²` — so that no square root is
taken there, and the result is smooth through the ring, where `r² = 0`.
"""
@inline function smoothed_radius(r2, ε)
    T = typeof(r2)
    r2 ≥ ε * ε && return sqrt(r2)
    s = r2 / (ε * ε)
    return ε * (T(35) / T(128) +
                s * (T(35) / T(32) +
                     s * (-T(35) / T(64) + s * (T(7) / T(32) - s * (T(5) / T(128))))))
end

function SpacetimeMetrics.metric(ks::SmoothedKerrSchild, p::AbstractVector)
    @assert length(p) == 4
    _, x, y, z = p
    M = ks.mass
    a = ks.spin
    D = typeof(x)
    ρ2 = x * x + y * y + z * z
    # `r²`, with the square root of a square avoided at `a = 0`, where it would
    # be a `NaN` derivative at the origin.
    r2 = iszero(a) ? ρ2 :
         (ρ2 - a * a) / 2 + sqrt((ρ2 - a * a) * (ρ2 - a * a) / 4 + a * a * z * z)
    r = smoothed_radius(r2, D(ks.ε))
    H = M * r * r * r / (r * r * r * r + a * a * z * z)
    l = SVector{3,D}((r * x + a * y) / (r * r + a * a), (r * y - a * x) / (r * r + a * a),
                     z / r)
    o = one(D)
    γ = SMatrix{3,3,D}((i == j ? o : zero(o)) + 2 * H * l[i] * l[j] for i in 1:3, j in 1:3)
    βu = (2 * H / (1 + 2 * H)) * l
    α2 = 1 / (1 + 2 * H)
    βl = γ * βu
    gtt = -α2 + βl[1] * βu[1] + βl[2] * βu[2] + βl[3] * βu[3]
    return SMatrix{4,4,D}(gtt, βl[1], βl[2], βl[3],
                          βl[1], γ[1, 1], γ[2, 1], γ[3, 1],
                          βl[2], γ[1, 2], γ[2, 2], γ[3, 2],
                          βl[3], γ[1, 3], γ[2, 3], γ[3, 3])
end

"""
    horizon_radius(M, a) -> r₊

The outer horizon's Kerr-Schild radius `r₊ = M + √(M² − a²)`; its smallest
coordinate radius, at the poles.
"""
horizon_radius(M, a) = M + sqrt(M * M - a * a)

# --- the puncture -------------------------------------------------------------------

"""
    PunctureData(M; precollapsed = true)
    PunctureData{T}(M; precollapsed = true)

A single non-spinning puncture of mass `M` at the origin (Brill–Lindquist):
the Schwarzschild slice in isotropic coordinates,

    γ_ij = ψ⁴ δ_ij,   ψ = 1 + M/(2r),   K_ij = 0,   β^i = 0,

with the pre-collapsed lapse `α = ψ⁻²` (Brügmann et al., PRD 77, 024027
(2008), which Hilditch et al. evolve), or `α = 1` with `precollapsed = false`.
The horizon starts at `r = M/2`, and the moving-puncture gauge carries it out
to about `r ≈ M` as the slice becomes a trumpet.

These are initial data, not a solution in the evolved gauge: the case's
Dirichlet ghosts and its error reference are these data at every `t`. The
state is written directly, not through the 4-metric, which is singular at the
puncture ([`exact_state`](@ref)):
- Z4c's `χ = ψ⁻⁴ = (2r/(2r + M))⁴` and the lapse are finite at the origin,
  where both vanish;
- BSSN's `φ = ln ψ` is not, and is written as `−ln(max(χ, 10⁻¹⁰))/4`, the
  floor of Z4c's `χ_min`;
- the `A` and `B^i` slots are zero, under either reading. As `A` and `B` they
  satisfy the gauge conditions `𝒞_A = A − K = 0` and `𝒞_B = 0`; as the frozen
  sources of `evolve_A = evolve_B = false` they leave Hilditch et al.'s gauge
  without a source (`BSSNGauge`, `CODE.md`, "The gauge, derived").
"""
struct PunctureData{T}
    mass::T
    precollapsed::Bool
end

function PunctureData{T}(mass; precollapsed::Bool=true) where {T}
    T(mass) > 0 || throw(ArgumentError("the puncture's mass must be positive, got $mass"))
    return PunctureData{T}(T(mass), precollapsed)
end

PunctureData(mass; kwargs...) = PunctureData{float(typeof(mass))}(mass; kwargs...)

Base.nameof(pd::PunctureData) =
    "puncture (M=$(pd.mass), $(pd.precollapsed ? "pre-collapsed" : "unit") lapse)"

# The puncture's state, slot 1 by the formulation (`PunctureData`).
@inline function _puncture_state(f::Formulation, bg::PunctureData, x)
    D = typeof(x[1])
    o, z = one(D), zero(D)
    r = sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3])
    iψ = 2 * r / (2 * r + bg.mass)              # ψ⁻¹, zero at the puncture
    χ = (iψ * iψ) * (iψ * iψ)
    α = bg.precollapsed ? iψ * iψ : o
    rest = (o, z, z, o, z, o, z, z, z, z, z, z, z, z, z, z, α, z, z, z, z, z, z, z)
    return f isa Z4c ? SVector{NV + 1,D}(χ, rest..., z) :
           SVector{NV,D}(-log(max(χ, D(1) / D(10_000_000_000))) / 4, rest...)
end

"""
    KerrPunctureData(M, a; precollapsed = true)
    KerrPunctureData{T}(M, a; precollapsed = true)

A spinning puncture of mass `M` and spin parameter `a` (`|a| < M`, along `+z`)
at the origin: the maximal Boyer–Lindquist slice of Kerr in quasi-isotropic
coordinates, from ThreePunctures (`kerr_psiK`, `kerr_gammatilde`,
`kerr_extrinsic`):

    γ_ij = ψ_K⁴ γ̃^K_ij,   γ̃^K = δ + C m⊗m,   m = (−y, x, 0),   K = 0,

with the closed-form `K_ij`, `β = 0`, and the pre-collapsed lapse `α = ψ_K⁻²`
(`α = 1` with `precollapsed = false`). The horizon is the throat
`r̄₊ = √(M² − a²)/2`; at `a = 0` this is [`PunctureData`](@ref) exactly.

The state is the BSSN or Z4c one of that slice:
- `γ̃ = γ̃^K/(det γ̃^K)^{1/3}`, which has unit determinant;
- `χ = ψ_K⁻⁴ (det γ̃^K)^{−1/3}`, BSSN's `φ = −ln(max(χ, 10⁻¹⁰))/4`;
- `Ã_ij = χ K_ij`, and `Γ̃^i` from `γ̃`'s derivatives by `ForwardDiff`;
- at the origin, where the throat's far end is compactified, the limits:
  `χ = α = 0`, `γ̃ = δ`, and everything else zero.

`A` and `B` are zero, as for [`PunctureData`](@ref). It needs ThreePunctures
loaded (`using ThreePunctures`), which brings in this package's extension
`TreeBSSNThreePuncturesExt`.
"""
struct KerrPunctureData{T}
    mass::T
    spin::T
    precollapsed::Bool
end

function KerrPunctureData{T}(mass, spin; precollapsed::Bool=true) where {T}
    T(mass) > 0 || throw(ArgumentError("the puncture's mass must be positive, got $mass"))
    abs(T(spin)) < T(mass) || throw(ArgumentError(
        "the spin parameter must satisfy |a| < M, got a = $spin and M = $mass"))
    Base.get_extension(@__MODULE__, :TreeBSSNThreePuncturesExt) === nothing &&
        throw(ArgumentError(
            "KerrPunctureData evaluates ThreePunctures' quasi-isotropic Kerr slice: " *
            "load it first (`using ThreePunctures`)"))
    return KerrPunctureData{T}(T(mass), T(spin), precollapsed)
end

KerrPunctureData(mass, spin; kwargs...) =
    KerrPunctureData{float(promote_type(typeof(mass), typeof(spin)))}(mass, spin; kwargs...)

Base.nameof(pd::KerrPunctureData) =
    "spinning puncture (M=$(pd.mass), a=$(pd.spin), " *
    "$(pd.precollapsed ? "pre-collapsed" : "unit") lapse)"

"""
    kerr_puncture_state(formulation, data::KerrPunctureData, gauge, x) -> SVector

[`KerrPunctureData`](@ref)'s state at `x`; its method is in the extension
`TreeBSSNThreePuncturesExt`.
"""
function kerr_puncture_state end

"""
    horizon_seed_radius(background, M, a) -> r

The radius of the sphere the horizon finder starts from when it has no earlier
surface: midway between the Kerr-Schild horizon's polar and equatorial radii,
or `M/2` for a puncture ([`PunctureData`](@ref)).
"""
horizon_seed_radius(bg, M, a) = (horizon_radius(M, a) + sqrt(horizon_radius(M, a)^2 + a^2)) / 2
horizon_seed_radius(::PunctureData, M, a) = M / 2
horizon_seed_radius(pd::KerrPunctureData, M, a) =
    sqrt(pd.mass * pd.mass - pd.spin * pd.spin) / 2

# --- the analytic state -------------------------------------------------------------

"""
    bssn_state(background, gauge, t, x) -> SVector{NV}

The BSSN state of an analytic background at `(t, x)`: `dmetric` and
[`bssn_from_metric`](@ref). Generic in the element types of `t` and `x`,
`ForwardDiff` duals included, so that a test may differentiate it; and `isbits` all the way
down, so that it is a kernel's body.
"""
@inline bssn_state(bg, gauge::BSSNGauge, t, x) = exact_state(BSSN(), bg, gauge, t, x)

"""
    exact_state(formulation, background, gauge, t, x) -> SVector

[`bssn_state`](@ref) for either formulation: the BSSN or the Z4c state
([`state_from_metric`](@ref)) of an analytic background at `(t, x)`. A
[`PunctureData`](@ref) background writes its state directly, the same at every
`t`.
"""
@inline function exact_state(f::Formulation, bg, gauge::BSSNGauge, t, x)
    D = promote_type(typeof(t), typeof(x[1]))
    p = SVector{4,D}(t, x[1], x[2], x[3])
    g, dg = dmetric(bg, p)
    return state_from_metric(f, g, dg, _gauge_in(D, gauge))
end

@inline exact_state(f::Formulation, bg::PunctureData, gauge::BSSNGauge, t, x) =
    _puncture_state(f, bg, x)
@inline function exact_state(f::Formulation, bg::KerrPunctureData, gauge::BSSNGauge, t, x)
    D = promote_type(typeof(t), typeof(x[1]))
    return kerr_puncture_state(f, bg, _gauge_in(D, gauge), x)
end

# --- cases ------------------------------------------------------------------------------

"""
    BSSNCase(T, background; box, periodic, reflecting = none, rotating = nothing,
             ε_KO, gauge = BSSNGauge{T}(), caps = BSSNCaps{T}(),
             center = (0, 0, 0), mass = 0, spin = 0, excision_radius = 0,
             refinement = nothing, horizon = nothing, chunk = 0,
             formulation = BSSN())

Everything a run is about, as data: the `formulation` it evolves
([`BSSN`](@ref) or [`Z4c`](@ref)), the analytic `background` its initial data
and its Dirichlet data come from, the box `((xlo, xhi), (ylo, yhi), (zlo, zhi))`
with its periodic, reflecting (`(lo, hi)` per dimension) and rotating
(`(d1, d2)`, TreeAMR's quarter-turn seam) faces, the Kreiss–Oliger amplitude
`ε_KO`, the gauge coefficients ([`BSSNGauge`](@ref)) and the caps
([`BSSNCaps`](@ref)).

A hole is described by its `center`, `mass` and `spin` (zero for none), which
the diagnostics read: `excision_radius` is the radius about the center inside
which no norm counts a point (`0`, the default, counts every point; it is a
mask for the analysis and never touches the evolution). `refinement` and
`horizon` are the parameters of the refinement indicator and of the horizon
finder, or `nothing`; `chunk` is the analysis and regrid cadence.
"""
struct BSSNCase{T,B,R,H,F}
    formulation::F
    background::B
    box::NTuple{3,Tuple{T,T}}
    periodic::NTuple{3,Bool}
    reflecting::NTuple{3,Tuple{Bool,Bool}}
    rotating::NTuple{2,Int}      # the seam's (d1, d2), (0, 0) for none
    ε_KO::T
    gauge::BSSNGauge{T}
    caps::BSSNCaps{T}
    center::NTuple{3,T}
    mass::T
    spin::T
    excision_radius::T
    refinement::R
    horizon::H
    chunk::T
end

function BSSNCase(::Type{T}, background; box, periodic,
                  reflecting=ntuple(_ -> (false, false), Val(3)), rotating=nothing,
                  ε_KO, gauge=BSSNGauge{T}(), caps=BSSNCaps{T}(),
                  center=(zero(T), zero(T), zero(T)), mass=zero(T), spin=zero(T),
                  excision_radius=zero(T), refinement=nothing, horizon=nothing,
                  chunk=zero(T), formulation::Formulation=BSSN()) where {T}
    all(d -> box[d][2] > box[d][1], 1:3) || throw(ArgumentError(
        "every dimension of the box needs hi > lo, but box = $box"))
    refl = ntuple(d -> (Bool(reflecting[d][1]), Bool(reflecting[d][2])), Val(3))
    for d in 1:3
        periodic[d] && any(refl[d]) && throw(ArgumentError(
            "dimension $d is both periodic and reflecting, got reflecting[$d] " *
            "= $(refl[d]): a periodic dimension has no faces to mirror across."))
    end
    rot = case_rotating(rotating, box, periodic, refl)
    T(ε_KO) ≥ 0 || throw(ArgumentError(
        "the Kreiss–Oliger amplitude must be non-negative, got $ε_KO"))
    T(chunk) ≥ 0 || throw(ArgumentError(
        "the chunk length is a cadence and cannot be negative, got $chunk"))
    T(excision_radius) ≥ 0 || throw(ArgumentError(
        "the excision radius of the norms cannot be negative, got $excision_radius"))
    form = formulation isa Z4c ? Z4c{T}(T(formulation.κ1), T(formulation.κ2)) : formulation
    return BSSNCase{T,typeof(background),typeof(refinement),typeof(horizon),typeof(form)}(
        form, background, ntuple(d -> (T(box[d][1]), T(box[d][2])), Val(3)),
        ntuple(d -> Bool(periodic[d]), Val(3)), refl, rot, T(ε_KO), gauge, caps,
        ntuple(d -> T(center[d]), Val(3)), T(mass), T(spin), T(excision_radius),
        refinement, horizon, T(chunk))
end

# The `rotating` keyword as the case stores it: `(0, 0)` for none, so that the
# case stays `isbits`, and otherwise the seam `(d1, d2)` after the refusals
# TreeAMR's forest would make later.
function case_rotating(rotating, box, periodic, refl)
    rotating === nothing && return (0, 0)
    (length(rotating) == 2 && all(d -> d isa Integer && 1 ≤ d ≤ 3, rotating) &&
     rotating[1] != rotating[2]) || throw(ArgumentError(
        "rotating is nothing or a pair (d1, d2) of two different dimensions in " *
        "1:3, the plane of the quarter turn, got $(repr(rotating))."))
    d1, d2 = Int(rotating[1]), Int(rotating[2])
    for d in (d1, d2)
        (periodic[d] || any(refl[d])) && throw(ArgumentError(
            "rotating = $((d1, d2)), but dimension $d is " *
            (periodic[d] ? "periodic" : "reflecting at $(refl[d])") * ": its low " *
            "face is the rotating seam, glued to the other dimension's low face, " *
            "and its high face is an outer one. Mirror the third dimension " *
            "instead, as a rotating octant does."))
    end
    w1, w2 = box[d1][2] - box[d1][1], box[d2][2] - box[d2][1]
    w1 == w2 || throw(ArgumentError(
        "rotating = $((d1, d2)) turns dimension $d1 into dimension $d2 about the " *
        "line where their low faces meet, so the two need one width, but they " *
        "are $w1 and $w2."))
    return (d1, d2)
end

# The seam as TreeAMR's `Forest` keyword takes it, `nothing` for none, from a
# case or from a forest (which holds it as `Int8`s, `(0, 0)` for none).
seam_dims(case::BSSNCase) = case.rotating[1] == 0 ? nothing : case.rotating
seam_dims(forest::Forest) =
    forest.rotating[1] == 0 ? nothing : (Int(forest.rotating[1]), Int(forest.rotating[2]))

"""
    minkowski_case(T = Float64; L = 1, ε_KO = 0, periodic = true)

Flat space on `[0, L]³`, in the trivial gauge: every right-hand side is
exactly zero. Periodic, or with `periodic = false` Dirichlet on every face.
"""
minkowski_case(::Type{T}=Float64; L=one(T), ε_KO=zero(T), periodic::Bool=true,
               kwargs...) where {T} =
    BSSNCase(T, Minkowski(); box=ntuple(_ -> (zero(T), T(L)), Val(3)),
             periodic=ntuple(_ -> periodic, Val(3)), ε_KO=ε_KO, kwargs...)

"""
    kerr_schild_box_case(T = Float64; M = 1, a = 0, box, ε_KO = 0, kwargs...)

An **unsmoothed** Kerr-Schild hole (`SpacetimeMetrics.KerrSchild`) seen
through a Dirichlet box that does not contain it — the exterior, where the
solution is smooth and, in this gauge, stationary. It is the convergence case:
the evolution should stay at the exact solution up to the truncation error.
"""
function kerr_schild_box_case(::Type{T}=Float64; M=one(T), a=zero(T), box, ε_KO=zero(T),
                              kwargs...) where {T}
    return BSSNCase(T, KerrSchild(T(M), T(a)); box=box, periodic=(false, false, false),
                    ε_KO=ε_KO, mass=M, spin=a, kwargs...)
end

"""
    hole_case(T = Float64; M = 1, a = 0, ε = M, halfwidth, octant = false,
              ε_KO = 1//5, gauge, caps, excision_radius, refinement = nothing,
              horizon = nothing, chunk)

A [`SmoothedKerrSchild`](@ref) hole at the origin, at rest, spinning about `z`,
in a Dirichlet box: `[−halfwidth, halfwidth]³`, or with `octant = :rotating`
the rotating octant `[0, halfwidth]³` — reflecting at `z = 0`, and with
TreeAMR's seam gluing `x = 0` to `y = 0` by a quarter turn about `z` —
which is `ks-mclachlan.par`'s domain (`RotatingSymmetry90` and
`ReflectionSymmetry::reflection_z`). `octant = :reflecting` mirrors all three
planes and needs `a = 0`.

The defaults are `ks-mclachlan.par`'s: `ε = 1` at `M = 1` and the
Dissipation thorn's `ε_KO = 0.2` — except the lapse's floor, which is
`α_min = 10⁻³` and not McLachlan's `10⁻⁸`. The fully advected gauge's `A`
equation divides by `f αⁿ` (`BSSNGauge`), and a spinning hole's lapse
collapses exponentially at the center (`a = 4/5`: by `e` every `0.4 M`);
below about `10⁻⁴` that division turns the round-off of `β·∂α` into a blow-up at
the origin (measured 2026-10-09, `CODE.md`, "The lapse's floor"). The norms skip the ball `r < excision_radius`,
by default `r₊/2`: deep inside the horizon, where the smoothing and the
gauge's collapse make the constraints large by construction.
"""
function hole_case(::Type{T}=Float64; M=one(T), a=zero(T), ε=M, halfwidth,
                   octant=false, ε_KO=T(1) / T(5), excision_radius=nothing,
                   caps=BSSNCaps{T}(; α_min=T(1) / T(1000)), chunk, kwargs...) where {T}
    kind = octant === false ? :none : octant === true ? :reflecting : octant
    kind in (:none, :reflecting, :rotating) || throw(ArgumentError(
        "octant is false, true (the same as :reflecting) or :rotating, got " *
        "$(repr(octant))."))
    kind === :reflecting && !iszero(a) && throw(ArgumentError(
        "an octant mirrored in all three planes needs a hole without spin — a " *
        "hole spinning about z is not its own mirror image across x = 0 or " *
        "y = 0 — but a = $a. Use octant = :rotating."))
    bg = SmoothedKerrSchild{T}(M, a; ε=ε)
    rx = excision_radius === nothing ? horizon_radius(T(M), T(a)) / 2 : T(excision_radius)
    return BSSNCase(T, bg;
                    box=ntuple(_ -> (kind === :none ? -T(halfwidth) : zero(T),
                                     T(halfwidth)), Val(3)),
                    periodic=(false, false, false),
                    reflecting=ntuple(d -> (kind === :reflecting ||
                                            (kind === :rotating && d == 3), false),
                                      Val(3)),
                    rotating=kind === :rotating ? (1, 2) : nothing, ε_KO=ε_KO,
                    caps=caps, mass=M, spin=a, excision_radius=rx, chunk=chunk, kwargs...)
end

"""
    puncture_case(T = Float64; M = 1, a = 0, halfwidth, octant, ε_KO = 1//5,
                  gauge, caps, formulation = Z4c(), excision_radius,
                  precollapsed = true, horizon = nothing, chunk)

A single puncture at the origin in a Dirichlet box: [`PunctureData`](@ref) at
`a = 0`, or with a spin `a` along `+z` [`KerrPunctureData`](@ref), which needs
ThreePunctures loaded. The box is the octant `[0, halfwidth]³`, or with
`octant = false` the box `[−halfwidth, halfwidth]³`. The octant is mirrored in
all three planes (`:reflecting`, the default without spin) or is the rotating
octant (`:rotating`, the default with spin, as for [`hole_case`](@ref)).

The gauge defaults to Hilditch et al.'s (arXiv:1212.2901, eqs. 11–12, with
their `μ_L = 2/α`, `μ_S = 1/α²`, `η = 2/M`): `∂ₜα = −2αK + β·∂α`,
`∂ₜβ^i = Γ̃^i − (2/M) β^i + β·∂β^i`, which is `BSSNGauge` with `f = 2`,
`n = 1`, `C = 1`, `η = 2/M` and no `A` or `B` equation. The data's zero
sources make it exactly that gauge. Nothing divides by the lapse, so its floor
is McLachlan's `α_min = 10⁻⁸`. Z4c's `χ` is floored at `χ_min = 10⁻⁴`, not
`BSSNCaps`' `10⁻¹⁰`: with `10⁻¹⁰` the spinning puncture's `Γ̃` runs away at the
puncture and the run fails by `t ≈ 9` (`CODE.md`, "The puncture"). The norms
skip the ball `r < excision_radius`, by default the initial horizon,
`√(M² − a²)/2`.

The outer boundary holds the initial data, which the gauge does not keep: its
drift there is small for a distant boundary, and a radiative condition is
future work (`PLAN.md`).
"""
function puncture_case(::Type{T}=Float64; M=one(T), a=zero(T), halfwidth,
                       octant=iszero(a) ? :reflecting : :rotating, ε_KO=T(1) / T(5),
                       gauge=BSSNGauge{T}(; f=2, n=1, C=1, η=2 / T(M), evolve_A=false,
                                          evolve_B=false),
                       caps=BSSNCaps{T}(; α_min=T(1) / T(100_000_000),
                                        χ_min=T(1) / T(10_000)),
                       formulation::Formulation=Z4c(),
                       excision_radius=sqrt(T(M)^2 - T(a)^2) / 2,
                       precollapsed::Bool=true, chunk, kwargs...) where {T}
    kind = octant === false ? :none : octant === true ? :reflecting : octant
    kind in (:none, :reflecting, :rotating) || throw(ArgumentError(
        "octant is false, true (the same as :reflecting) or :rotating, got " *
        "$(repr(octant))."))
    kind === :reflecting && !iszero(a) && throw(ArgumentError(
        "an octant mirrored in all three planes needs a puncture without spin, but " *
        "a = $a. Use octant = :rotating."))
    bg = iszero(a) ? PunctureData{T}(M; precollapsed=precollapsed) :
         KerrPunctureData{T}(M, a; precollapsed=precollapsed)
    return BSSNCase(T, bg;
                    box=ntuple(_ -> (kind === :none ? -T(halfwidth) : zero(T),
                                     T(halfwidth)), Val(3)),
                    periodic=(false, false, false),
                    reflecting=ntuple(d -> (kind === :reflecting ||
                                            (kind === :rotating && d == 3), false),
                                      Val(3)),
                    rotating=kind === :rotating ? (1, 2) : nothing, ε_KO=ε_KO,
                    gauge=gauge, caps=caps, mass=M, spin=a,
                    excision_radius=excision_radius, chunk=chunk, formulation=formulation,
                    kwargs...)
end

# --- forests ----------------------------------------------------------------------------

"""
    bssn_forest(T = Float64, case; N, roots, refined = false)

A forest of `roots³` root blocks of `N³` points over the case's box, with the
case's periodic, reflecting and rotating faces; `refined = true` refines the
one root block holding the point three eighths along each axis, for the
coarse–fine interface tests (TreeGeneralizedHarmonic's `gh_forest`).
"""
function bssn_forest(::Type{T}, case::BSSNCase; N, roots, refined=false) where {T}
    widths = ntuple(d -> case.box[d][2] - case.box[d][1], Val(3))
    all(w -> w ≈ widths[1], widths) || throw(ArgumentError(
        "TreeAMR's blocks are cubes with a single spacing per level, so a " *
        "uniform forest over this box would have anisotropic cells: the " *
        "widths are $widths"))
    forest = Forest{T}(ntuple(_ -> roots, Val(3)); N=N, periodic=case.periodic,
                       reflecting=case.reflecting, rotating=seam_dims(case),
                       extents=case.box)
    refined || return forest
    xref = ntuple(d -> case.box[d][1] + 3 * widths[d] / 8, Val(3))
    targets = filter(forest.leaves) do k
        ext = block_extent(forest, k)
        all(d -> ext[d][1] ≤ xref[d] < ext[d][2], 1:3)
    end
    length(targets) == 1 || throw(ArgumentError(
        "the two-level mesh refines exactly the one root block holding $xref, " *
        "but $(length(targets)) blocks claim it"))
    refine!(forest, targets)
    balance!(forest)
    return forest
end

bssn_forest(case::BSSNCase; kwargs...) = bssn_forest(Float64, case; kwargs...)

"""
    hole_forest(T = Float64, case; N, roots, radii, center = the case's,
                shape = :cube)

A fixed nested hierarchy around `center`: the uniform forest of
[`bssn_forest`](@ref), then for each level `ℓ` every leaf of level `ℓ − 1`
that meets the cube `|x − center|_∞ < radii[ℓ]` (or the ball, `shape =
:ball`) refined, and the forest balanced. With the center on the corner of an
octant the shells are the boxes `[0, R]³` — `ks-mclachlan.par`'s
`CarpetRegrid2` boxes. Doubling `N` leaves the layout alone and halves every
spacing, which is what a convergence study needs.
"""
function hole_forest(::Type{T}, case::BSSNCase; N, roots, radii,
                     center=case.center, shape::Symbol=:cube) where {T}
    shape in (:ball, :cube) || throw(ArgumentError(
        "a shell is a :ball (|x − c| ≤ R) or a :cube (|x − c|_∞ < R), got :$shape"))
    all(R -> R > 0, radii) || throw(ArgumentError(
        "every shell radius must be positive, got radii = $radii"))
    all(ℓ -> radii[ℓ] ≤ radii[ℓ - 1], 2:length(radii)) || throw(ArgumentError(
        "the shells must nest, so the radii must not increase with the level, " *
        "but radii = $radii"))
    forest = bssn_forest(T, case; N=N, roots=roots)
    c = ntuple(d -> T(center[d]), Val(3))
    for ℓ in eachindex(radii)
        R = T(radii[ℓ])
        targets = filter(forest.leaves) do k
            level(k) == ℓ - 1 &&
                (shape === :ball ? _box_meets_ball(block_extent(T, forest, k), c, R) :
                 _box_meets_cube(block_extent(T, forest, k), c, R))
        end
        isempty(targets) && throw(ArgumentError(
            "no leaf of level $(ℓ - 1) comes within radii[$ℓ] = $R of $c, so " *
            "shell $ℓ would refine nothing."))
        refine!(forest, targets)
        balance!(forest)
    end
    return forest
end

hole_forest(case::BSSNCase; kwargs...) = hole_forest(Float64, case; kwargs...)

# Whether the extent `ext` overlaps the open cube `|x − c|_∞ < R`, or the closed
# ball `|x − c| ≤ R`.
_box_meets_cube(ext, c, R) =
    all(d -> ext[d][1] < c[d] + R && ext[d][2] > c[d] - R, 1:3)

function _box_meets_ball(ext, c, R)
    d2 = zero(R)
    for d in 1:3
        δ = max(ext[d][1] - c[d], zero(R), c[d] - ext[d][2])
        d2 += δ * δ
    end
    return d2 ≤ R * R
end

# --- filling ----------------------------------------------------------------------------

"""
    state_callback(case, t) -> AllVariables

The case's exact state at time `t` as the coordinate callback
`fill_by_coordinates!` and `adapt_to_initial_data!` take: `x ↦ (u₁, …, u₂₅)`.
It closes over `isbits` values only, so it runs wherever the field set lives.
"""
function state_callback(case::BSSNCase{T}, t) where {T}
    bg = case.background
    gauge = case.gauge
    tt = T(t)
    f = case.formulation
    return AllVariables(x -> Tuple(exact_state(f, bg, gauge, tt, x)))
end

"""
    fill_exact!(fs, case, t)

Fill `fs` with the case's exact state at time `t`: the initial data, and the
reference an error is taken against.
"""
fill_exact!(fs::FieldSet, case::BSSNCase, t) =
    fill_by_coordinates!(state_callback(case, t), fs)

"""
    add_noise!(U, rng; amplitude) -> U

Independent uniform noise in `[−amplitude, amplitude]` added to every variable
at every own point, each a function of the seed, the point's position and the
variable alone (a hash, as TreeGeneralizedHarmonic's `add_noise!` draws it), so
that the copies of a point on a block face, an own point of every block holding
it (TreeAMR 0.3), get one value, and the data depend on the seed and the mesh
only. On a mirror plane the odd
variables are set back to zero, and the owned planes of a rotating seam are
left alone, so that the perturbed data have the symmetry the mesh imposes
(TreeGeneralizedHarmonic's `add_noise!`).
"""
function add_noise!(U::FieldSet{T,3}, rng; amplitude) where {T}
    A = T(amplitude)
    A ≥ 0 || throw(ArgumentError("the noise amplitude must be ≥ 0, got $amplitude"))
    host = hostcopy(U)
    forest = U.forest
    seam = seam_dims(forest)
    base = rand(rng, UInt64)
    for b in 1:nleaves(forest)
        k = forest.leaves[b]
        lo = block_origin(T, forest, k)
        onseam = ntuple(d -> seam !== nothing && d in seam &&
                             lo[d] == forest.extents[d][1], Val(3))
        xs = map(I -> coordinates(host, b, Tuple(I) .+ host.G),
                 CartesianIndices(interiorview(host, b, 1)))
        for v in 1:U.nvars
            w = interiorview(host, b, v)
            for I in CartesianIndices(w)
                δ = A * T(2 * point_draw(base, xs[I], v) - 1)
                any(d -> onseam[d] && I[d] == 1, 1:3) && continue
                w[I] += δ
            end
            U.parity === nothing && continue
            for d in 1:3
                (forest.reflecting[d][1] && U.parity[v][d] === OddParity &&
                 lo[d] == forest.extents[d][1]) || continue
                selectdim(w, d, 1) .= zero(T)
            end
        end
    end
    host === U || hostcopy!(U, host)
    return U
end

# A number in `[0, 1)` that is a function of `base`, the position `x` and
# the variable `v` alone: SplitMix64's finalizer over the positions' bits.
function point_draw(base::UInt64, x, v::Integer)
    z = base
    for c in (map(xd -> reinterpret(UInt64, Float64(xd)), Tuple(x))..., UInt64(v))
        z = (z ⊻ c) + 0x9e3779b97f4a7c15
        z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
        z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
        z ⊻= z >> 31
    end
    return (z >> 11) * 0x1.0p-53
end
