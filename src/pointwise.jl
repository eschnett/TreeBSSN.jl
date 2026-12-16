# The node-local BSSN algebra: the variables and their packing, the
# right-hand side at one point from the point's values and derivatives, the
# constraints, the conversions to and from ADM, and the enforcement of the
# algebraic constraints.
#
# The equations are McLachlan's `ML_BSSN`, φ method, without matter, read off
# `McLachlan_BSSN.m` (`EverythingFromBSSNCalc`, `ADMBaseToBSSNCalc`,
# `BSSNToBSSNCalc`); `CODE.md`, "The equations", lists them. Every function
# here is generic in its number type — a hardware float, a software float, a
# `ForwardDiff` dual, or SIMD.jl's `Vec{W,T}` lanes — which is why it is
# written with the index macros below and with no arithmetic on `SArray`s:
# a `Vec` is not a `Number`, so `StaticArrays`' scalar–array products do not
# apply to it, and a closure would be a real call on a device.

# --- variables ------------------------------------------------------------------

"""
    NV

The number of evolved variables, 25, packed as

| index | variable |
|---|---|
| 1 | `φ = ln(γ)/12` |
| 2:7 | `γ̃_ij` |
| 8 | `K` |
| 9:14 | `Ã_ij` |
| 15:17 | `Γ̃^i` |
| 18 | `α` |
| 19 | `A` |
| 20:22 | `β^i` |
| 23:25 | `B^i` |

A symmetric tensor is packed `xx xy xz yy yz zz` ([`sym_index`](@ref)).
"""
const NV = 25

const IPHI = 1
const OGT = 1                   # γ̃_s at OGT + s
const ITRK = 8
const OAT = 8                   # Ã_s at OAT + s
const OXT = 14                  # Γ̃^i at OXT + i
const IALPHA = 18
const IA = 19
const OBETA = 19                # β^i at OBETA + i
const OB = 22                   # B^i at OB + i

"""
    VARIABLE_NAMES

The 25 variables' names, in the packing order of [`NV`](@ref).
"""
const VARIABLE_NAMES = ("phi", "gt11", "gt12", "gt13", "gt22", "gt23", "gt33",
                        "trK", "At11", "At12", "At13", "At22", "At23", "At33",
                        "Xt1", "Xt2", "Xt3", "alpha", "A", "beta1", "beta2", "beta3",
                        "B1", "B2", "B3")

# --- formulations ---------------------------------------------------------------

"""
    Formulation

Which system of equations a case evolves: [`BSSN`](@ref) or [`Z4c`](@ref).
Both use the same 25-variable layout of [`NV`](@ref), reinterpreting two slots,
and Z4c appends `Θ`:

| slot | `BSSN()` | `Z4c()` |
|---|---|---|
| 1 | `φ = ln(γ)/12` | `χ = γ^{−1/3}` |
| 8 | `K` | `K̂ = K − 2Θ` |
| 26 | — | `Θ` |

so that every other offset (`OGT`, `OAT`, `OXT`, `IALPHA`, …) means the same in
both. The formulation is an `isbits` kernel argument; the kernels dispatch on it.
"""
abstract type Formulation end

"""
    BSSN()

McLachlan's `ML_BSSN`, φ method ([`bssn_rhs_point`](@ref)).
"""
struct BSSN <: Formulation end

"""
    Z4c(; κ1 = 1//50, κ2 = 0)
    Z4c{T}(; κ1, κ2)

The Z4c formulation of Hilditch et al., PRD 88, 084057 (2013), arXiv:1212.2901,
eqs. (1)–(16), as SpacetimeX's `Z4c` thorn implements it, with the constraint
damping parameters `κ₁` and `κ₂` (the paper's `0.02` and `0`)
([`z4c_rhs_point`](@ref)).
"""
struct Z4c{T} <: Formulation
    κ1::T
    κ2::T
end

function Z4c{T}(; κ1=T(1) / T(50), κ2=zero(T)) where {T}
    T(κ1) ≥ 0 || throw(ArgumentError(
        "the damping parameter κ1 must be non-negative, got $κ1"))
    T(κ2) > -1 || throw(ArgumentError(
        "the damping parameter κ2 must be greater than −1, got $κ2"))
    return Z4c{T}(T(κ1), T(κ2))
end

Z4c(; kwargs...) = Z4c{Float64}(; kwargs...)

"""
    nvars(formulation) -> Int

The number of evolved variables: 25 for [`BSSN`](@ref), 26 for [`Z4c`](@ref).
"""
nvars(::BSSN) = NV
nvars(::Z4c) = NV + 1
nvars(::Type{BSSN}) = NV
nvars(::Type{<:Z4c}) = NV + 1

const ICHI = 1                  # χ, Z4c's slot 1
const ITHETA = 26               # Θ, Z4c only

"""
    variable_names(formulation) -> Tuple

The evolved variables' names in packing order.
"""
variable_names(::BSSN) = VARIABLE_NAMES
variable_names(::Z4c) = ("chi", VARIABLE_NAMES[2:7]..., "Khat", VARIABLE_NAMES[9:NV]...,
                         "Theta")

# A formulation in another number type, for the lanes.
@inline _form_in(::Type{V}, f::BSSN) where {V} = f
@inline _form_in(::Type{V}, f::Z4c) where {V} = Z4c{V}(V(f.κ1), V(f.κ2))

"""
    sym_index(i, j) -> Int

The packed position of component `(i, j)` of a symmetric 3×3 tensor, `xx xy xz
yy yz zz` → `1 … 6`.
"""
@inline function sym_index(i::Integer, j::Integer)
    a, b = min(i, j), max(i, j)
    return a == 1 ? b : a == 2 ? b + 2 : 6
end

# --- index macros -----------------------------------------------------------------
#
# `@t3 i body`, `@s3 i j body` and `@Σ3 i body` write out a 3-tuple, the
# 6-tuple of a symmetric pair and a sum of three terms, with the index
# replaced by a literal in each copy, and with every `sym_index(a, b)` whose
# arguments are then literals folded to its value — so `T[sym_index(i, k)]`
# becomes `T[5]` at parse time. No closure is formed, so nothing is a call on
# a device, and the arithmetic is the expression that is written.

_substitute(ex, sym::Symbol, val) =
    ex === sym ? val :
    ex isa Expr ? _fold_sym(Expr(ex.head, (_substitute(a, sym, val) for a in ex.args)...)) :
    ex

function _fold_sym(ex::Expr)
    if ex.head === :call && ex.args[1] === :sym_index && length(ex.args) == 3 &&
       all(a -> a isa Integer, ex.args[2:3])
        return sym_index(ex.args[2], ex.args[3])
    end
    return ex
end

macro t3(i, body)
    return esc(Expr(:tuple, (_substitute(body, i, k) for k in 1:3)...))
end

macro s3(i, j, body)
    pairs = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))
    return esc(Expr(:tuple, (_substitute(_substitute(body, i, a), j, b)
                             for (a, b) in pairs)...))
end

macro Σ3(i, body)
    t = [_substitute(body, i, k) for k in 1:3]
    return esc(:(($(t[1]) + $(t[2])) + $(t[3])))
end

# --- small helpers ------------------------------------------------------------------

# A damping rate or a coefficient is nonzero in any lane (`lanes.jl` adds the
# `Vec` methods), and a choice made lane by lane.
@inline _anynonzero(x::Number) = !iszero(x)
@inline _select(c::Bool, x, y) = ifelse(c, x, y)

# `exp` and `abs` as the right-hand side's kernel calls them: `lanes.jl` adds
# the `Vec` methods, which take them lane by lane.
@inline _exp(x::Number) = exp(x)
@inline _abs(x::Number) = abs(x)

# `x^n` for a small non-negative integer `n`, by repeated multiplication, for
# every number type (SIMD.jl's `Vec` has no general `^`).
@inline function _ipow(x, n::Int)
    p = one(x)
    for _ in 1:n
        p *= x
    end
    return p
end

"""
    sym_inverse(g::NTuple{6}) -> (gu::NTuple{6}, det)

The inverse of a symmetric 3×3 matrix packed as [`sym_index`](@ref) does, by
the adjugate, and its determinant.
"""
@inline function sym_inverse(g::NTuple{6,T}) where {T}
    g11, g12, g13, g22, g23, g33 = g
    a11 = g22 * g33 - g23 * g23
    a12 = g13 * g23 - g12 * g33
    a13 = g12 * g23 - g13 * g22
    a22 = g11 * g33 - g13 * g13
    a23 = g12 * g13 - g11 * g23
    a33 = g11 * g22 - g12 * g12
    det = g11 * a11 + g12 * a12 + g13 * a13
    idet = one(det) / det
    return (a11 * idet, a12 * idet, a13 * idet, a22 * idet, a23 * idet, a33 * idet), det
end

@inline sym_det(g::NTuple{6}) =
    g[1] * (g[4] * g[6] - g[5] * g[5]) - g[2] * (g[2] * g[6] - g[5] * g[3]) +
    g[3] * (g[2] * g[5] - g[4] * g[3])

# The parts of the state, as tuples.
@inline _gt(u) = @t3 s u[OGT + s]
@inline _gt6(u) = (u[OGT + 1], u[OGT + 2], u[OGT + 3], u[OGT + 4], u[OGT + 5], u[OGT + 6])
@inline _At6(u) = (u[OAT + 1], u[OAT + 2], u[OAT + 3], u[OAT + 4], u[OAT + 5], u[OAT + 6])

# --- the gauge --------------------------------------------------------------------

"""
    BSSNGauge{T}(; f = 2, n = 1, α_driver = 1, C = 3//4, η = 1,
                 advect_lapse = true, advect_shift = true, fix = true)

The coefficients of the one gauge this package evolves: 1+log slicing and
the Γ-driver shift, each with its time derivative evolved (`A` and `B^i`),
both fully advected, and with McLachlan's `fixAdvectionTerms`, which makes a
stationary solution — Kerr-Schild — a stationary solution of the gauge
equations too:

    ∂ₜα   = −f αⁿ A + β·∂α
    ∂ₜA   = (∂ₜK)_{no advection} + β·∂K − α_driver (A − β·∂α / (f αⁿ))
    ∂ₜβ^i = C B^i + β·∂β^i
    ∂ₜB^i = (∂ₜΓ̃^i)_{no advection} + β·∂Γ̃^i − η (B^i + β·∂β^i / C)

so that `A = (β·∂α − ∂ₜα)/(f αⁿ)` and `B^i = (∂ₜβ^i − β·∂β^i)/C`. The defaults
are `ks-mclachlan.par`'s: `harmonicF = 2`, `harmonicN = 1`, `AlphaDriver = 1`,
`ShiftGammaCoeff = 3/4`, `BetaDriver = 1`.

`advect_lapse`, `advect_shift` and `fix` are McLachlan's `advectLapse`,
`advectShift` and `fixAdvectionTerms` ([`gauge_rhs`](@ref)). The defaults, all
on, are the gauge above. All off is `ks-mclachlan.par`'s own (added 2026-10-10
to locate the growing mode): `∂ₜα = −fαⁿA`, `∂ₜA = dotK − α_driver A`,
`∂ₜβ^i = C B^i`, `∂ₜB^i = dotΓ̃^i − η B^i`, under which Kerr-Schild is not
stationary.

`evolve_A = false` and `evolve_B = false` (added 2026-10-11) replace the `A`
and `B^i` equations by the gauge of Hilditch et al. (arXiv:1212.2901, eqs.
11–12) with a source frozen at `t = 0`. The slots then hold the sources
`a = A₀ − K` and `b^i = B₀^i − Γ̃^i + (η/C) β^i` of the background, which do not
evolve:

    ∂ₜα   = −f αⁿ (K + a) + aL β·∂α
    ∂ₜβ^i = C (Γ̃^i + b^i) − η β^i + aS β·∂β^i

This is the default gauge integrated once, at `α_driver = 0` (`CODE.md`, "The
gauge, derived"). `α_driver` and `fix` act only on an evolved `A` or `B`.
"""
struct BSSNGauge{T}
    f::T
    n::Int
    α_driver::T
    C::T
    η::T
    advect_lapse::T              # McLachlan's advectLapse, 0 or 1
    advect_shift::T              # advectShift, 0 or 1
    fix::T                       # fixAdvectionTerms, 0 or 1
    evolve_A::T                  # evolveA, 0 or 1; 0: the slot is the frozen source a
    evolve_B::T                  # evolveB, 0 or 1; 0: the slots are the frozen source b^i
end

function BSSNGauge{T}(; f=2, n::Integer=1, α_driver=1, C=3 // 4, η=1,
                      advect_lapse=true, advect_shift=true, fix=true, evolve_A=true,
                      evolve_B=true) where {T}
    T(f) > 0 || throw(ArgumentError("the lapse coefficient f must be positive, got $f"))
    n ≥ 0 || throw(ArgumentError("the lapse power n must be non-negative, got $n"))
    T(C) > 0 || throw(ArgumentError("the shift coefficient C must be positive, got $C"))
    b(x) = x ? one(T) : zero(T)
    return BSSNGauge{T}(T(f), Int(n), T(α_driver), T(C), T(η), b(Bool(advect_lapse)),
                        b(Bool(advect_shift)), b(Bool(fix)), b(Bool(evolve_A)),
                        b(Bool(evolve_B)))
end

BSSNGauge(; kwargs...) = BSSNGauge{Float64}(; kwargs...)

# The gauge in another number type, for the lanes (a `Vec` coefficient).
@inline _gauge_in(::Type{V}, g::BSSNGauge) where {V} =
    BSSNGauge{V}(V(g.f), g.n, V(g.α_driver), V(g.C), V(g.η), V(g.advect_lapse),
                 V(g.advect_shift), V(g.fix), V(g.evolve_A), V(g.evolve_B))

"""
    gauge_rhs(gauge, u, adv, dotK, dotXt) -> (rhs_α, rhs_A, rhs_β, rhs_B)

The gauge's right-hand side, McLachlan's `ML_BSSN` with the switches of
[`BSSNGauge`](@ref) (`aL = advect_lapse`, `aS = advect_shift`, `x = fix`,
`eA = evolve_A`, `eB = evolve_B`, each 0 or 1): `dotK` and `dotXt` are `∂ₜK`
(Z4c: `∂ₜK̂`) and `∂ₜΓ̃^i` without advection, and `adv` the advection of every
variable.

    ∂ₜα   = −f αⁿ (A + (1 − eA) K) + aL Adv[α]
    ∂ₜA   = eA (dotK + x Adv[K] − α_driver (A − x aL Adv[α]/(f αⁿ)) + (1 − x) aL Adv[A])
    ∂ₜβ^i = C (B^i + (1 − eB) Γ̃^i) − (1 − eB) η β^i + aS Adv[β^i]
    ∂ₜB^i = eB (dotΓ̃^i + x Adv[Γ̃^i] − η (B^i + x aS Adv[β^i]/C) + (1 − x) aS Adv[B^i])
"""
@inline function gauge_rhs(gauge::BSSNGauge, u, adv, dotK, dotXt)
    aL, aS, x = gauge.advect_lapse, gauge.advect_shift, gauge.fix
    eA, eB = gauge.evolve_A, gauge.evolve_B
    α = u[IALPHA]
    A = u[IA]
    fαn = gauge.f * _ipow(α, gauge.n)
    rhs_α = -fαn * (A + (1 - eA) * u[ITRK]) + aL * adv[IALPHA]
    # A frozen source's right-hand side is zero, and exactly so: a branch on the
    # switch, uniform over the lanes, not `0 ×` an expression that may not be
    # finite (`α_min = 0` lets `f αⁿ` vanish).
    rhs_A = _anynonzero(eA) ?
            dotK + x * adv[ITRK] - gauge.α_driver * (A - x * aL * adv[IALPHA] / fαn) +
            (1 - x) * aL * adv[IA] : zero(A)
    rhs_β = @t3 a (gauge.C * (u[OB + a] + (1 - eB) * u[OXT + a]) -
                   (1 - eB) * gauge.η * u[OBETA + a] + aS * adv[OBETA + a])
    rhs_B = _anynonzero(eB) ?
            (@t3 a (dotXt[a] + x * adv[OXT + a] -
                    gauge.η * (u[OB + a] + x * aS * adv[OBETA + a] / gauge.C) +
                    (1 - x) * aS * adv[OB + a])) : (zero(A), zero(A), zero(A))
    return rhs_α, rhs_A, rhs_β, rhs_B
end

# --- geometry -----------------------------------------------------------------------

"""
    bssn_geometry(T, u, d1) -> NamedTuple

What both the right-hand side and the constraints read off the state and its
first derivatives: `γ̃^{ij}` (the true inverse), `e^{±4φ}`, the conformal
connection with its first index lowered (`Gtl[a][bc]`), raised (`Gt[a][bc]`)
and with its last index raised (`Gtlu[a][b][c]`), and `Γ̃n^i = γ̃^{jk} Γ̃^i_jk`,
McLachlan's `Xtn`, which is used wherever `Γ̃^i` is not differentiated.
"""
@inline function bssn_geometry(::Type{T}, u, d1) where {T}
    geo = conformal_geometry(T, u, d1)
    return (; geo..., em4phi=_exp(-4 * u[IPHI]))
end

"""
    conformal_geometry(T, u, d1) -> NamedTuple

The part of [`bssn_geometry`](@ref) that does not depend on the conformal
factor, shared by BSSN and Z4c: `γ̃_ij`, `γ̃^{ij}`, `Γ̃_abc`, `Γ̃^a_bc`,
`Γ̃_ab^c` and `Γ̃n^i` (Z4c's `Γ̃_d^i`).
"""
@inline function conformal_geometry(::Type{T}, u, d1) where {T}
    half = T(1) / T(2)
    gt = _gt6(u)
    gtu, _ = sym_inverse(gt)
    # ∂_c γ̃_ab
    dgt = @t3 c (@s3 a b d1[c][OGT + sym_index(a, b)])
    # Γ̃_abc = ½ (∂_c γ̃_ab + ∂_b γ̃_ac − ∂_a γ̃_bc)
    Gtl = @t3 a (@s3 b c half * (dgt[c][sym_index(a, b)] + dgt[b][sym_index(a, c)] -
                                 dgt[a][sym_index(b, c)]))
    # Γ̃^a_bc = γ̃^{ad} Γ̃_dbc
    Gt = @t3 a (@s3 b c (@Σ3 d gtu[sym_index(a, d)] * Gtl[d][sym_index(b, c)]))
    # Γ̃_ab^c = γ̃^{cd} Γ̃_abd
    Gtlu = @t3 a (@t3 b (@t3 c (@Σ3 d gtu[sym_index(c, d)] * Gtl[a][sym_index(b, d)])))
    Xtn = @t3 a (@Σ3 b (@Σ3 c gtu[sym_index(b, c)] * Gt[a][sym_index(b, c)]))
    return (; gt, gtu, Gtl, Gt, Gtlu, Xtn)
end

"""
    bssn_ricci(T, u, d1, d2, geo) -> NTuple{6}

The physical Ricci tensor `R_ij = R̃_ij + R^φ_ij`, `McLachlan_BSSN.m`'s `Rt`
and `Rphi`: the conformal part differentiates the **evolved** `Γ̃^i` and uses
`Γ̃n^i` elsewhere.
"""
@inline function bssn_ricci(::Type{T}, u, d1, d2, geo) where {T}
    (; gt, gtu, Gt) = geo
    Rt = conformal_ricci(T, d1, d2, geo)
    # D̃_a D̃_b φ and ∂_a φ
    dphi = @t3 a d1[a][IPHI]
    cdphi2 = @s3 a b (d2[sym_index(a, b)][IPHI] -
                      (@Σ3 c Gt[c][sym_index(a, b)] * dphi[c]))
    tr_cdphi2 = @Σ3 c (@Σ3 d gtu[sym_index(c, d)] * cdphi2[sym_index(c, d)])
    dphi2 = @Σ3 c (@Σ3 d gtu[sym_index(c, d)] * dphi[c] * dphi[d])
    Rphi = @s3 a b (-2 * cdphi2[sym_index(a, b)] - 2 * gt[sym_index(a, b)] * tr_cdphi2 +
                    4 * dphi[a] * dphi[b] - 4 * gt[sym_index(a, b)] * dphi2)
    return @s3 a b Rt[sym_index(a, b)] + Rphi[sym_index(a, b)]
end

"""
    conformal_ricci(T, d1, d2, geo) -> NTuple{6}

`R̃_ij`, the conformal metric's part of the Ricci tensor, shared by BSSN and Z4c
(McLachlan's `Rt`, Hilditch et al.'s eq. 9): it differentiates the **evolved**
`Γ̃^i` and uses `Γ̃n^i` elsewhere.
"""
@inline function conformal_ricci(::Type{T}, d1, d2, geo) where {T}
    half = T(1) / T(2)
    (; gt, gtu, Gtl, Gt, Gtlu, Xtn) = geo
    return @s3 a b (-half * (@Σ3 c (@Σ3 d gtu[sym_index(c, d)] *
                                           d2[sym_index(c, d)][OGT + sym_index(a, b)])) +
                    half * (@Σ3 c gt[sym_index(c, a)] * d1[b][OXT + c] +
                                  gt[sym_index(c, b)] * d1[a][OXT + c]) +
                    half * (@Σ3 c Xtn[c] * (Gtl[a][sym_index(b, c)] +
                                            Gtl[b][sym_index(a, c)])) +
                    (@Σ3 c (@Σ3 d Gt[c][sym_index(a, d)] * Gtlu[b][c][d] +
                                  Gt[c][sym_index(b, d)] * Gtlu[a][c][d] +
                                  Gt[c][sym_index(a, d)] * Gtlu[c][b][d])))
end

# `Ã^a_b = γ̃^{ac} Ã_cb`, all nine.
@inline _Atm(gtu, At) = @t3 a (@t3 b (@Σ3 c gtu[sym_index(a, c)] * At[sym_index(c, b)]))

"""
    bssn_rhs_point(T, u, d1, d2, adv, gauge) -> SVector{NV,T}

The right-hand side `∂ₜu` at one point, without dissipation: `u` is the state
there (`NV` values), `d1[k][v]` the centered `∂_k u_v`, `d2[sym_index(k, l)][v]`
the centered `∂_k∂_l u_v`, and `adv[v]` the upwinded advection `β^k ∂_k u_v`.
Only the derivatives the equations read are read: `∂` of `φ, γ̃, K, Γ̃, α, β`
and `∂∂` of `φ, γ̃, α, β`.

`McLachlan_BSSN.m`, `EverythingFromBSSNCalc`, with the gauge of
[`BSSNGauge`](@ref); `CODE.md`, "The equations".
"""
@inline function bssn_rhs_point(::Type{T}, u, d1, d2, adv, gauge::BSSNGauge) where {T}
    third = T(1) / T(3)
    twothirds = T(2) / T(3)
    sixth = T(1) / T(6)
    geo = bssn_geometry(T, u, d1)
    (; gt, gtu, em4phi, Gt, Xtn) = geo
    At = _At6(u)
    φ = u[IPHI]
    trK = u[ITRK]
    α = u[IALPHA]
    A = u[IA]
    β = @t3 a u[OBETA + a]
    B = @t3 a u[OB + a]
    dφ = @t3 a d1[a][IPHI]
    dα = @t3 a d1[a][IALPHA]
    dK = @t3 a d1[a][ITRK]
    dβ = @t3 a (@t3 b d1[b][OBETA + a])        # dβ[a][b] = ∂_b β^a
    divβ = @Σ3 a dβ[a][a]

    R = bssn_ricci(T, u, d1, d2, geo)
    Atm = _Atm(gtu, At)
    Atu = @s3 a b (@Σ3 c Atm[a][c] * gtu[sym_index(c, b)])
    AtAt = @Σ3 a (@Σ3 b Atm[a][b] * Atm[b][a])

    # φ
    rhs_φ = -sixth * (α * trK - divβ) + adv[IPHI]

    # γ̃_ab
    rhs_gt = @s3 a b (-2 * α * At[sym_index(a, b)] +
                      (@Σ3 c gt[sym_index(a, c)] * dβ[c][b] + gt[sym_index(b, c)] * dβ[c][a]) -
                      twothirds * gt[sym_index(a, b)] * divβ + adv[OGT + sym_index(a, b)])

    # Γ̃^a, without advection
    dotXt = @t3 a (-2 * (@Σ3 b Atu[sym_index(a, b)] * dα[b]) +
                   2 * α * ((@Σ3 b (@Σ3 c Gt[a][sym_index(b, c)] * Atu[sym_index(b, c)])) -
                            twothirds * (@Σ3 b gtu[sym_index(a, b)] * dK[b]) +
                            6 * (@Σ3 b Atu[sym_index(a, b)] * dφ[b])) +
                   (@Σ3 b (@Σ3 c gtu[sym_index(b, c)] *
                                 d2[sym_index(b, c)][OBETA + a])) +
                   third * (@Σ3 b (@Σ3 c gtu[sym_index(a, b)] *
                                         d2[sym_index(b, c)][OBETA + c])) -
                   (@Σ3 b Xtn[b] * dβ[a][b]) + twothirds * Xtn[a] * divβ)
    rhs_Xt = @t3 a dotXt[a] + adv[OXT + a]

    # K, without advection
    dottrK = -em4phi * ((@Σ3 a (@Σ3 b gtu[sym_index(a, b)] *
                                      (d2[sym_index(a, b)][IALPHA] + 2 * dφ[a] * dα[b]))) -
                        (@Σ3 a Xtn[a] * dα[a])) +
             α * (AtAt + third * trK * trK)
    rhs_K = dottrK + adv[ITRK]

    # Ã_ab
    Ats = @s3 a b (-(d2[sym_index(a, b)][IALPHA] - (@Σ3 c Gt[c][sym_index(a, b)] * dα[c])) +
                   2 * (dα[a] * dφ[b] + dα[b] * dφ[a]) + α * R[sym_index(a, b)])
    trAts = em4phi * (@Σ3 a (@Σ3 b gtu[sym_index(a, b)] * Ats[sym_index(a, b)]))
    rhs_At = @s3 a b (em4phi * Ats[sym_index(a, b)] - third * gt[sym_index(a, b)] * trAts +
                      α * (trK * At[sym_index(a, b)] -
                           2 * (@Σ3 c At[sym_index(a, c)] * Atm[c][b])) +
                      (@Σ3 c At[sym_index(a, c)] * dβ[c][b] + At[sym_index(b, c)] * dβ[c][a]) -
                      twothirds * At[sym_index(a, b)] * divβ + adv[OAT + sym_index(a, b)])

    # the gauge
    rhs_α, rhs_A, rhs_β, rhs_B = gauge_rhs(gauge, u, adv, dottrK, dotXt)

    return SVector{NV,T}(rhs_φ, rhs_gt..., rhs_K, rhs_At..., rhs_Xt..., rhs_α, rhs_A,
                         rhs_β..., rhs_B...)
end

"""
    bssn_constraints_point(T, u, d1, d2) -> (; H, M, cXt, trAt, detgt)

The constraints at one point, `McLachlan_BSSN.m`'s `ML_BSSN_Constraints` (no
matter): the Hamiltonian constraint `H = γ^{ij}R_ij − Ã^i_jÃ^j_i + ⅔K²`, the
momentum constraint `M_i = γ̃^{jk}(D̃_k Ã_ij + 6 Ã_ij ∂_kφ) − ⅔ ∂_i K`, the
Γ̃ constraint `Γ̃n^i − Γ̃^i`, the trace `γ̃^{ij}Ã_ij` and `det γ̃ − 1`. It reads
`∂Ã` besides what the right-hand side reads.
"""
@inline function bssn_constraints_point(::Type{T}, u, d1, d2) where {T}
    twothirds = T(2) / T(3)
    geo = bssn_geometry(T, u, d1)
    (; gt, gtu, em4phi, Gt, Xtn) = geo
    At = _At6(u)
    trK = u[ITRK]
    R = bssn_ricci(T, u, d1, d2, geo)
    Atm = _Atm(gtu, At)
    AtAt = @Σ3 a (@Σ3 b Atm[a][b] * Atm[b][a])
    trR = em4phi * (@Σ3 a (@Σ3 b gtu[sym_index(a, b)] * R[sym_index(a, b)]))
    H = trR - AtAt + twothirds * trK * trK
    # D̃_c Ã_ab = ∂_c Ã_ab − Γ̃^d_ca Ã_db − Γ̃^d_cb Ã_ad
    M = @t3 a ((@Σ3 b (@Σ3 c gtu[sym_index(b, c)] *
                             (d1[c][OAT + sym_index(a, b)] -
                              (@Σ3 d Gt[d][sym_index(c, a)] * At[sym_index(d, b)] +
                                     Gt[d][sym_index(c, b)] * At[sym_index(a, d)]) +
                              6 * At[sym_index(a, b)] * d1[c][IPHI]))) -
               twothirds * d1[a][ITRK])
    cXt = @t3 a Xtn[a] - u[OXT + a]
    trAt = @Σ3 a Atm[a][a]
    detgt = sym_det(gt) - one(trK)
    return (; H, M, cXt, trAt, detgt)
end

# --- Z4c ----------------------------------------------------------------------------

# The Z4c pieces both the right-hand side and the constraints need: the
# physical Ricci tensor `R_ij = R̃_ij + R^χ_ij` (Hilditch et al. eqs. 7–9) and
# `D_iD_jα` with the physical Christoffels
# `Γ^k_ij = Γ̃^k_ij − (1/2χ)(δ^k_i ∂_jχ + δ^k_j ∂_iχ − γ̃_ij γ̃^{kl}∂_lχ)`.
@inline function _z4c_curvature(::Type{T}, u, d1, d2, geo) where {T}
    half = T(1) / T(2)
    quarter = T(1) / T(4)
    threequarters = T(3) / T(4)
    (; gt, gtu, Gt) = geo
    χ = u[ICHI]
    iχ = one(χ) / χ
    dχ = @t3 a d1[a][ICHI]
    dα = @t3 a d1[a][IALPHA]
    # D̃_aD̃_bχ
    ddχ = @s3 a b (d2[sym_index(a, b)][ICHI] - (@Σ3 c Gt[c][sym_index(a, b)] * dχ[c]))
    tr_ddχ = @Σ3 a (@Σ3 b gtu[sym_index(a, b)] * ddχ[sym_index(a, b)])
    dχ2 = @Σ3 a (@Σ3 b gtu[sym_index(a, b)] * dχ[a] * dχ[b])
    Rt = conformal_ricci(T, d1, d2, geo)
    R = @s3 a b (Rt[sym_index(a, b)] + half * iχ * ddχ[sym_index(a, b)] +
                 half * iχ * gt[sym_index(a, b)] * tr_ddχ -
                 quarter * iχ * iχ * dχ[a] * dχ[b] -
                 threequarters * iχ * iχ * gt[sym_index(a, b)] * dχ2)
    trR = χ * (@Σ3 a (@Σ3 b gtu[sym_index(a, b)] * R[sym_index(a, b)]))
    dχdα = @Σ3 a (@Σ3 b gtu[sym_index(a, b)] * dχ[a] * dα[b])
    DDα = @s3 a b (d2[sym_index(a, b)][IALPHA] - (@Σ3 c Gt[c][sym_index(a, b)] * dα[c]) +
                   half * iχ * (dα[a] * dχ[b] + dα[b] * dχ[a] - gt[sym_index(a, b)] * dχdα))
    trDDα = χ * (@Σ3 a (@Σ3 b gtu[sym_index(a, b)] * DDα[sym_index(a, b)]))
    return (; R, trR, DDα, trDDα, iχ, dχ, dα)
end

"""
    z4c_rhs_point(T, u, d1, d2, adv, gauge, z4c::Z4c) -> SVector{26,T}

The Z4c right-hand side at one point, without dissipation, in the layout and
with the arguments of [`bssn_rhs_point`](@ref): Hilditch et al., PRD 88,
084057 (2013), eqs. (1)–(6), as SpacetimeX's `Z4c` thorn writes them
(`z4c_vars.hxx`), with `K = K̂ + 2Θ` and `Γ̃_d^i = γ̃^{jk}Γ̃^i_jk`:

    ∂ₜχ    = ⅔ χ (α K − ∂_kβ^k)
    ∂ₜγ̃_ij = −2α Ã_ij + γ̃_ik ∂_jβ^k + γ̃_jk ∂_iβ^k − ⅔ γ̃_ij ∂_kβ^k
    ∂ₜK̂    = −D^iD_iα + α (Ã_ijÃ^ij + ⅓K²) + α κ₁ (1 − κ₂) Θ
    ∂ₜÃ_ij = χ [−D_iD_jα + α R_ij]^TF + α (K Ã_ij − 2 Ã_ikÃ^k_j)
             + Ã_ik ∂_jβ^k + Ã_jk ∂_iβ^k − ⅔ Ã_ij ∂_kβ^k
    ∂ₜΓ̃^i  = −2Ã^ij∂_jα + 2α (Γ̃^i_jkÃ^jk − (3/2χ) Ã^ij∂_jχ − ⅓ γ̃^ij ∂_j(2K̂ + Θ))
             + γ̃^jk∂_j∂_kβ^i + ⅓ γ̃^ij∂_j∂_kβ^k − Γ̃_d^j ∂_jβ^i + ⅔ Γ̃_d^i ∂_jβ^j
             − 2α κ₁ (Γ̃^i − Γ̃_d^i)
    ∂ₜΘ    = ½ α (R − Ã_ijÃ^ij + ⅔ K²) − α κ₁ (2 + κ₂) Θ

each plus its upwinded advection `β·∂u`, as SpacetimeX's `apply_upwind_diss`
adds it. The gauge is [`BSSNGauge`](@ref)'s, with `A` following `K̂`:
`∂ₜA = ∂ₜK̂ − α_driver (A − β·∂α/(f αⁿ))`, so that a stationary solution with
`Θ = 0` is a fixed point of all 26 equations.
"""
@inline function z4c_rhs_point(::Type{T}, u, d1, d2, adv, gauge::BSSNGauge,
                               z4c::Z4c) where {T}
    half = T(1) / T(2)
    third = T(1) / T(3)
    twothirds = T(2) / T(3)
    threehalves = T(3) / T(2)
    geo = conformal_geometry(T, u, d1)
    (; gt, gtu, Gt, Xtn) = geo
    At = _At6(u)
    χ = u[ICHI]
    Kh = u[ITRK]
    Θ = u[ITHETA]
    K = Kh + 2 * Θ
    α = u[IALPHA]
    A = u[IA]
    B = @t3 a u[OB + a]
    dKh = @t3 a d1[a][ITRK]
    dΘ = @t3 a d1[a][ITHETA]
    dβ = @t3 a (@t3 b d1[b][OBETA + a])        # dβ[a][b] = ∂_b β^a
    divβ = @Σ3 a dβ[a][a]
    κ1, κ2 = z4c.κ1, z4c.κ2

    (; R, trR, DDα, trDDα, iχ, dχ, dα) = _z4c_curvature(T, u, d1, d2, geo)
    Atm = _Atm(gtu, At)
    Atu = @s3 a b (@Σ3 c Atm[a][c] * gtu[sym_index(c, b)])
    AtAt = @Σ3 a (@Σ3 b Atm[a][b] * Atm[b][a])

    rhs_χ = twothirds * χ * (α * K - divβ) + adv[ICHI]

    rhs_gt = @s3 a b (-2 * α * At[sym_index(a, b)] +
                      (@Σ3 c gt[sym_index(a, c)] * dβ[c][b] + gt[sym_index(b, c)] * dβ[c][a]) -
                      twothirds * gt[sym_index(a, b)] * divβ + adv[OGT + sym_index(a, b)])

    dotXt = @t3 a (-2 * (@Σ3 b Atu[sym_index(a, b)] * dα[b]) +
                   2 * α * ((@Σ3 b (@Σ3 c Gt[a][sym_index(b, c)] * Atu[sym_index(b, c)])) -
                            threehalves * iχ * (@Σ3 b Atu[sym_index(a, b)] * dχ[b]) -
                            third * (@Σ3 b gtu[sym_index(a, b)] * (2 * dKh[b] + dΘ[b]))) +
                   (@Σ3 b (@Σ3 c gtu[sym_index(b, c)] *
                                 d2[sym_index(b, c)][OBETA + a])) +
                   third * (@Σ3 b (@Σ3 c gtu[sym_index(a, b)] *
                                         d2[sym_index(b, c)][OBETA + c])) -
                   (@Σ3 b Xtn[b] * dβ[a][b]) + twothirds * Xtn[a] * divβ -
                   2 * α * κ1 * (u[OXT + a] - Xtn[a]))
    rhs_Xt = @t3 a dotXt[a] + adv[OXT + a]

    dotKh = -trDDα + α * (AtAt + third * K * K) + α * κ1 * (1 - κ2) * Θ
    rhs_Kh = dotKh + adv[ITRK]

    S = @s3 a b (-DDα[sym_index(a, b)] + α * R[sym_index(a, b)])
    trS = @Σ3 a (@Σ3 b gtu[sym_index(a, b)] * S[sym_index(a, b)])
    rhs_At = @s3 a b (χ * (S[sym_index(a, b)] - third * gt[sym_index(a, b)] * trS) +
                      α * (K * At[sym_index(a, b)] -
                           2 * (@Σ3 c At[sym_index(a, c)] * Atm[c][b])) +
                      (@Σ3 c At[sym_index(a, c)] * dβ[c][b] + At[sym_index(b, c)] * dβ[c][a]) -
                      twothirds * At[sym_index(a, b)] * divβ + adv[OAT + sym_index(a, b)])

    rhs_Θ = half * α * (trR - AtAt + twothirds * K * K) - α * κ1 * (2 + κ2) * Θ +
            adv[ITHETA]

    rhs_α, rhs_A, rhs_β, rhs_B = gauge_rhs(gauge, u, adv, dotKh, dotXt)

    return SVector{NV + 1,T}(rhs_χ, rhs_gt..., rhs_Kh, rhs_At..., rhs_Xt..., rhs_α, rhs_A,
                             rhs_β..., rhs_B..., rhs_Θ)
end

"""
    z4c_constraints_point(T, u, d1, d2) -> (; H, M, cXt, trAt, detgt, Θ)

The Z4c constraints, normalized as [`bssn_constraints_point`](@ref)'s — which
are the ADM ones, so that a norm means the same in BSSN, Z4c and
TreeGeneralizedHarmonic: `H = R − Ã_ijÃ^ij + ⅔K²`,
`M_i = γ̃^{jk}(D̃_kÃ_ij − (3/2χ) Ã_ij ∂_kχ) − ⅔ ∂_i K` (Hilditch et al.'s
`M̃^i` is `γ̃^{ij}M_j`), `Γ̃_d^i − Γ̃^i` (twice their `Z̃^i`), the trace of `Ã`,
`det γ̃ − 1`, and `Θ`.
"""
@inline function z4c_constraints_point(::Type{T}, u, d1, d2) where {T}
    twothirds = T(2) / T(3)
    threehalves = T(3) / T(2)
    geo = conformal_geometry(T, u, d1)
    (; gt, gtu, Gt, Xtn) = geo
    At = _At6(u)
    Θ = u[ITHETA]
    K = u[ITRK] + 2 * Θ
    (; trR, iχ, dχ) = _z4c_curvature(T, u, d1, d2, geo)
    Atm = _Atm(gtu, At)
    AtAt = @Σ3 a (@Σ3 b Atm[a][b] * Atm[b][a])
    H = trR - AtAt + twothirds * K * K
    M = @t3 a ((@Σ3 b (@Σ3 c gtu[sym_index(b, c)] *
                             (d1[c][OAT + sym_index(a, b)] -
                              (@Σ3 d Gt[d][sym_index(c, a)] * At[sym_index(d, b)] +
                                     Gt[d][sym_index(c, b)] * At[sym_index(a, d)]) -
                              threehalves * iχ * At[sym_index(a, b)] * dχ[c]))) -
               twothirds * (d1[a][ITRK] + 2 * d1[a][ITHETA]))
    cXt = @t3 a Xtn[a] - u[OXT + a]
    trAt = @Σ3 a Atm[a][a]
    detgt = sym_det(gt) - one(Θ)
    return (; H, M, cXt, trAt, detgt, Θ)
end

# --- the formulation's names for one thing --------------------------------------------

"""
    state_rhs_point(formulation, T, u, d1, d2, adv, gauge)
    state_constraints_point(formulation, T, u, d1, d2)
    state_from_metric(formulation, g, dg, gauge)

[`bssn_rhs_point`](@ref) or [`z4c_rhs_point`](@ref), and so on, by the
formulation: what the kernels call. The constraints are a `NamedTuple` with
`Θ`, which is zero for BSSN.
"""
@inline state_rhs_point(::BSSN, ::Type{T}, u, d1, d2, adv, gauge) where {T} =
    bssn_rhs_point(T, u, d1, d2, adv, gauge)
@inline state_rhs_point(f::Z4c, ::Type{T}, u, d1, d2, adv, gauge) where {T} =
    z4c_rhs_point(T, u, d1, d2, adv, gauge, f)

@inline state_constraints_point(::BSSN, ::Type{T}, u, d1, d2) where {T} =
    (; bssn_constraints_point(T, u, d1, d2)..., Θ=zero(T))
@inline state_constraints_point(::Z4c, ::Type{T}, u, d1, d2) where {T} =
    z4c_constraints_point(T, u, d1, d2)

# --- ADM ↔ BSSN --------------------------------------------------------------------

"""
    bssn_from_metric(g, dg, gauge) -> SVector{NV}

The BSSN state of a 4-metric at one point, from `g_ab` and its first
derivatives `dg[a, b, c] = ∂_c g_ab` (`SpacetimeMetrics.dmetric`'s layout,
`c = 1` being `t`): `McLachlan_BSSN.m`'s `ADMBaseToBSSNCalc` with `Γ̃^i`
computed analytically rather than by finite differences, and with `A` and
`B^i` from the analytic `∂ₜα`, `∂ₜβ^i` and their spatial gradients —

    A   = (β·∂α − ∂ₜα) / (f αⁿ)
    B^i = (∂ₜβ^i − β·∂β^i) / C

— which is what makes a stationary metric stationary under
[`BSSNGauge`](@ref). Without the `A` or the `B` equation (`evolve_A`,
`evolve_B`) the slot holds the frozen source instead: `a = A − K` and
`b^i = B^i − Γ̃^i + (η/C) β^i`.

The lapse and shift are those of the 4-metric, from its inverse:
`α = 1/√(−g^{tt})`, `β^i = −g^{ti}/g^{tt}`, and their derivatives from
`∂g^{ab} = −g^{ac} ∂g_cd g^{db}`. Not for `Vec` lanes: it inverts a 4×4.
"""
@inline function bssn_from_metric(g::SMatrix{4,4,T}, dg::SArray{Tuple{4,4,4},T},
                                  gauge::BSSNGauge) where {T}
    third = T(1) / T(3)
    half = T(1) / T(2)
    gu4 = inv(g)
    # ∂_c g^{ab}, for the time row only: (c, a) ↦ ∂_c g^{ta}
    dgu_t = SMatrix{4,4,T}(-sum(gu4[1, e] * dg[e, f, c] * gu4[f, a] for e in 1:4, f in 1:4)
                           for c in 1:4, a in 1:4)
    gtt = gu4[1, 1]
    α = one(T) / sqrt(-gtt)
    β = SVector{3,T}(-gu4[1, i + 1] / gtt for i in 1:3)
    # ∂_c α = ½ α³ ∂_c g^{tt},  ∂_c β^i = −(∂_c g^{ti} g^{tt} − g^{ti} ∂_c g^{tt}) / (g^{tt})²
    dα = SVector{4,T}(half * α^3 * dgu_t[c, 1] for c in 1:4)
    dβ = SMatrix{3,4,T}(-(dgu_t[c, i + 1] * gtt - gu4[1, i + 1] * dgu_t[c, 1]) / (gtt * gtt)
                        for i in 1:3, c in 1:4)

    γ = SMatrix{3,3,T}(g[i + 1, j + 1] for i in 1:3, j in 1:3)
    dγ = SArray{Tuple{3,3,4},T}(dg[i + 1, j + 1, c] for i in 1:3, j in 1:3, c in 1:4)
    γu = inv(γ)
    detγ = det(γ)
    # K_ij = −(1/(2α)) (∂ₜγ_ij − β^k ∂_k γ_ij − γ_kj ∂_i β^k − γ_ik ∂_j β^k)
    K = SMatrix{3,3,T}(-(dγ[i, j, 1] -
                         sum(β[k] * dγ[i, j, k + 1] + γ[k, j] * dβ[k, i + 1] +
                             γ[i, k] * dβ[k, j + 1] for k in 1:3)) / (2 * α)
                       for i in 1:3, j in 1:3)
    trK = sum(γu[i, j] * K[i, j] for i in 1:3, j in 1:3)

    φ = log(detγ) / 12
    em4φ = exp(-4 * φ)
    gt = em4φ * γ
    At = em4φ * (K - third * trK * γ)
    # ∂_k γ̃_ij = e^{−4φ} (∂_k γ_ij − ⅓ γ_ij γ^{lm} ∂_k γ_lm)
    dlnγ = SVector{3,T}(sum(γu[l, m] * dγ[l, m, k + 1] for l in 1:3, m in 1:3) for k in 1:3)
    dgt = SArray{Tuple{3,3,3},T}(em4φ * (dγ[i, j, k + 1] - third * γ[i, j] * dlnγ[k])
                                 for i in 1:3, j in 1:3, k in 1:3)
    gtu = inv(gt)
    # Γ̃^i = γ̃^{jk} Γ̃^i_jk = γ̃^{il} γ̃^{jk} (∂_k γ̃_jl − ½ ∂_l γ̃_jk)
    Xt = SVector{3,T}(sum(gtu[i, l] * gtu[j, k] * (dgt[j, l, k] - half * dgt[j, k, l])
                          for j in 1:3, k in 1:3, l in 1:3) for i in 1:3)

    fαn = gauge.f * _ipow(α, gauge.n)
    A0 = (gauge.advect_lapse * sum(β[k] * dα[k + 1] for k in 1:3) - dα[1]) / fαn
    B0 = SVector{3,T}((dβ[i, 1] - gauge.advect_shift * sum(β[k] * dβ[i, k + 1] for k in 1:3)) /
                      gauge.C
                      for i in 1:3)
    # Without the A and B equations, the slots are the frozen sources
    # a = A − K and b^i = B^i − Γ̃^i + (η/C) β^i (`BSSNGauge`). New names, not
    # reassignments: a variable a generator captures and that is assigned
    # again is boxed, and its type is lost — which a GPU kernel cannot compile.
    A = A0 - (1 - gauge.evolve_A) * trK
    B = SVector{3,T}(B0[i] - (1 - gauge.evolve_B) * (Xt[i] - gauge.η * β[i] / gauge.C)
                     for i in 1:3)

    p6(M) = (M[1, 1], M[1, 2], M[1, 3], M[2, 2], M[2, 3], M[3, 3])
    return SVector{NV,T}(φ, p6(gt)..., trK, p6(At)..., Xt..., α, A, β..., B...)
end

@inline state_from_metric(::BSSN, g, dg, gauge) = bssn_from_metric(g, dg, gauge)

"""
    z4c_from_metric(g, dg, gauge) -> SVector{26}

The Z4c state of a 4-metric at one point: [`bssn_from_metric`](@ref)'s, with
`χ = γ^{−1/3} = e^{−4φ}`, `K̂ = K` and `Θ = 0`.
"""
@inline function z4c_from_metric(g::SMatrix{4,4,T}, dg, gauge::BSSNGauge) where {T}
    u = bssn_from_metric(g, dg, gauge)
    return SVector{NV + 1,T}(exp(-4 * u[IPHI]), Tuple(u)[2:NV]..., zero(T))
end

@inline state_from_metric(::Z4c, g, dg, gauge) = z4c_from_metric(g, dg, gauge)

"""
    adm_from_state(formulation, u) -> (; γ, K, α, β)

[`adm_from_bssn`](@ref) for either formulation: for Z4c, `γ_ij = γ̃_ij/χ` and
`K_ij = (Ã_ij + ⅓ γ̃_ij (K̂ + 2Θ))/χ`.
"""
@inline adm_from_state(::BSSN, u) = adm_from_bssn(u)

@inline function adm_from_state(::Z4c, u)
    T = eltype(u)
    iχ = one(T) / u[ICHI]
    third = T(1) / T(3)
    K = u[ITRK] + 2 * u[ITHETA]
    γ = SMatrix{3,3,T}(iχ * u[OGT + sym_index(i, j)] for i in 1:3, j in 1:3)
    Kij = SMatrix{3,3,T}(iχ * u[OAT + sym_index(i, j)] + third * γ[i, j] * K
                         for i in 1:3, j in 1:3)
    β = SVector{3,T}(u[OBETA + 1], u[OBETA + 2], u[OBETA + 3])
    return (; γ, K=Kij, α=u[IALPHA], β)
end

"""
    adm_from_bssn(u) -> (; γ, K, α, β)

The ADM variables of a BSSN state at one point: `γ_ij = e^{4φ}γ̃_ij`,
`K_ij = e^{4φ}Ã_ij + ⅓γ_ij K`, the lapse and the shift, as `SMatrix` and
`SVector` (for the horizon finder, host-side or in a kernel).
"""
@inline function adm_from_bssn(u)
    T = eltype(u)
    e4φ = exp(4 * u[IPHI])
    third = T(1) / T(3)
    γ = SMatrix{3,3,T}(e4φ * u[OGT + sym_index(i, j)] for i in 1:3, j in 1:3)
    K = SMatrix{3,3,T}(e4φ * u[OAT + sym_index(i, j)] + third * γ[i, j] * u[ITRK]
                       for i in 1:3, j in 1:3)
    β = SVector{3,T}(u[OBETA + 1], u[OBETA + 2], u[OBETA + 3])
    return (; γ, K, α=u[IALPHA], β)
end

# --- enforcement and caps ---------------------------------------------------------

"""
    BSSNCaps{T}(; α_min = 1e-8, α_max, φ_max, K_max, At_max, Xt_max, A_max,
                β_max, B_max, χ_min = 1e-10, Θ_max)

The bounds the limiter holds the state to, after it has enforced the algebraic
constraints `det γ̃ = 1` and `tr Ã = 0` ([`state_enforce`](@ref)): `α` is
clamped to `[α_min, α_max]` (McLachlan's `MinimumLapse` is `α_min`), and `|K|`
(Z4c: `|K̂|`), every `|Ã_ij|`, `|Γ̃^i|`, `|A|`, `|β^i|` and `|B^i|` to the
corresponding maximum. BSSN's `|φ|` is capped at `φ_max`; Z4c's `χ` is floored
at `χ_min` (SpacetimeX's `chi_floor`) and its `|Θ|` capped at `Θ_max`. These
exist for the moving puncture: near the smoothed singularity the variables
grow, and capping them keeps the state valid and the stencils that read it
finite while dissipation does the rest. Every bound but `α_min` and `χ_min`
defaults to `Inf`, which is no cap.
"""
struct BSSNCaps{T}
    α_min::T
    α_max::T
    φ_max::T
    K_max::T
    At_max::T
    Xt_max::T
    A_max::T
    β_max::T
    B_max::T
    χ_min::T
    Θ_max::T
end

function BSSNCaps{T}(; α_min=T(1) / T(100_000_000), α_max=T(Inf), φ_max=T(Inf),
                     K_max=T(Inf), At_max=T(Inf), Xt_max=T(Inf), A_max=T(Inf),
                     β_max=T(Inf), B_max=T(Inf), χ_min=T(1) / T(10_000_000_000),
                     Θ_max=T(Inf)) where {T}
    bounds = (α_max, φ_max, K_max, At_max, Xt_max, A_max, β_max, B_max, Θ_max)
    all(b -> T(b) > 0, bounds) || throw(ArgumentError(
        "every cap is a positive bound (Inf for none), got $bounds"))
    0 ≤ T(α_min) < T(α_max) || throw(ArgumentError(
        "the lapse is clamped to [α_min, α_max] with 0 ≤ α_min < α_max, got " *
        "[$α_min, $α_max]"))
    T(χ_min) > 0 || throw(ArgumentError(
        "χ is the conformal factor γ^{−1/3} and its floor must be positive, got $χ_min"))
    return BSSNCaps{T}(T(α_min), T(α_max), T(φ_max), T(K_max), T(At_max), T(Xt_max),
                       T(A_max), T(β_max), T(B_max), T(χ_min), T(Θ_max))
end

BSSNCaps(; kwargs...) = BSSNCaps{Float64}(; kwargs...)

@inline _cap(x, m) = clamp(x, -m, m)

"""
    state_enforce(formulation, u, caps) -> (u′, flags)
    bssn_enforce(u, caps) = state_enforce(BSSN(), u, caps)

The limited state at one point, scalar only:

1. `γ̃_ij` rescaled to `det γ̃ = 1`. Where `γ̃` is not positive definite (by its
   leading principal minors) or not finite it is reset to `δ_ij`, which is the
   one repair that keeps the metric a metric;
2. the trace of `Ã_ij` removed, `Ã_ij ← Ã_ij − ⅓ γ̃_ij γ̃^{kl}Ã_kl`;
3. the caps of [`BSSNCaps`](@ref).

`flags` counts what happened: `(reset, capped)`, `reset` being `1` where `γ̃`
was replaced and `capped` the number of variables a cap changed.
"""
@inline function state_enforce(f::Formulation, u::SVector{N,T}, caps::BSSNCaps) where {N,T}
    third = T(1) / T(3)
    gt = _gt6(u)
    g11, g12, _, g22, _, _ = gt
    det = sym_det(gt)
    valid = isfinite(det) && g11 > 0 && g11 * g22 - g12 * g12 > 0 && det > 0
    gt = valid ? _scale6(gt, one(T) / _cbrt(det)) :
         (one(T), zero(T), zero(T), one(T), zero(T), one(T))
    gtu, _ = sym_inverse(gt)
    At = _At6(u)
    trAt = (gtu[1] * At[1] + gtu[4] * At[4] + gtu[6] * At[6]) +
           2 * (gtu[2] * At[2] + gtu[3] * At[3] + gtu[5] * At[5])
    At = (At[1] - third * gt[1] * trAt, At[2] - third * gt[2] * trAt,
          At[3] - third * gt[3] * trAt, At[4] - third * gt[4] * trAt,
          At[5] - third * gt[5] * trAt, At[6] - third * gt[6] * trAt)
    # The 24 shared slots 2…25, enforced and then capped; slot 1 and Z4c's Θ by
    # the formulation.
    shared = (gt..., u[ITRK], At..., u[OXT + 1], u[OXT + 2], u[OXT + 3], u[IALPHA], u[IA],
              u[OBETA + 1], u[OBETA + 2], u[OBETA + 3], u[OB + 1], u[OB + 2], u[OB + 3])
    capped = (gt..., _cap(u[ITRK], caps.K_max),
              _cap(At[1], caps.At_max), _cap(At[2], caps.At_max), _cap(At[3], caps.At_max),
              _cap(At[4], caps.At_max), _cap(At[5], caps.At_max), _cap(At[6], caps.At_max),
              _cap(u[OXT + 1], caps.Xt_max), _cap(u[OXT + 2], caps.Xt_max),
              _cap(u[OXT + 3], caps.Xt_max),
              clamp(u[IALPHA], caps.α_min, caps.α_max), _cap(u[IA], caps.A_max),
              _cap(u[OBETA + 1], caps.β_max), _cap(u[OBETA + 2], caps.β_max),
              _cap(u[OBETA + 3], caps.β_max),
              _cap(u[OB + 1], caps.B_max), _cap(u[OB + 2], caps.B_max),
              _cap(u[OB + 3], caps.B_max))
    ncapped = 0
    for i in 1:length(shared)
        ncapped += capped[i] != shared[i]
    end
    first, last = _enforce_ends(f, u, caps)
    ncapped += (first != u[1]) + (last !== nothing && last != u[N])
    w = last === nothing ? SVector{N,T}(first, capped...) :
        SVector{N,T}(first, capped..., last)
    return w, (reset=valid ? 0 : 1, capped=ncapped)
end

@inline _enforce_ends(::BSSN, u, caps) = (_cap(u[IPHI], caps.φ_max), nothing)
@inline _enforce_ends(::Z4c, u, caps) =
    (max(u[ICHI], caps.χ_min), _cap(u[ITHETA], caps.Θ_max))

@inline bssn_enforce(u::SVector, caps::BSSNCaps) = state_enforce(BSSN(), u, caps)

# `cbrt` for every type: MultiFloats.jl has no `cbrt` of its own.
@inline _cbrt(x::Base.IEEEFloat) = cbrt(x)
@inline _cbrt(x) = exp(log(x) / 3)

@inline _scale6(g, s) = (g[1] * s, g[2] * s, g[3] * s, g[4] * s, g[5] * s, g[6] * s)
