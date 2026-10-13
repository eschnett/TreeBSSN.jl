# ThreePunctures' quasi-isotropic Kerr slice as initial data (added
# 2026-10-13): the method of `kerr_puncture_state` behind `KerrPunctureData`.
#
# The static slice `(α, β = 0, γ = ψ_K⁴ γ̃^K)` is made a 4-metric and goes
# through `bssn_from_metric`, as an analytic background does: that gives
# `φ` (or `χ`), the unit-determinant `γ̃`, `Γ̃` from `γ̃`'s derivatives and the
# lapse. The extrinsic curvature is not that metric's — a static 4-metric has
# `K = 0` — but Kerr's, ThreePunctures' closed-form `kerr_extrinsic`, and `A`
# and `B` are zero (`PunctureData`'s convention). Everything is `isbits`, so it
# runs inside a kernel, as the Dirichlet ghosts and the error reference need.

module TreeBSSNThreePuncturesExt

using StaticArrays: SMatrix, SVector
using SpacetimeMetrics: SpacetimeMetrics, AbstractMetric, dmetric
using ThreePunctures: ThreePunctures
using TreeBSSN: TreeBSSN, BSSNGauge, Formulation, IALPHA, KerrPunctureData, NV, OGT, OXT,
                PunctureData, Z4c, sym_inverse

# The static 4-metric of the slice: `g_tt = −α²`, `g_ti = 0`, `g_ij = γ_ij`.
struct QuasiIsotropicSlice{T} <: AbstractMetric
    mass::T
    spin::T
    precollapsed::Bool
end

function SpacetimeMetrics.metric(s::QuasiIsotropicSlice, p::AbstractVector)
    x = SVector(p[2], p[3], p[4])
    ψ = ThreePunctures.kerr_psiK(s.mass, s.spin, x)
    γ = (ψ * ψ) * (ψ * ψ) * ThreePunctures.kerr_gammatilde(s.mass, s.spin, x)
    α = s.precollapsed ? 1 / (ψ * ψ) : one(ψ)
    z = zero(ψ)
    return SMatrix{4,4}(-α * α, z, z, z,
                        z, γ[1, 1], γ[2, 1], γ[3, 1],
                        z, γ[1, 2], γ[2, 2], γ[3, 2],
                        z, γ[1, 3], γ[2, 3], γ[3, 3])
end

@inline function TreeBSSN.kerr_puncture_state(f::Formulation, bg::KerrPunctureData,
                                              gauge::BSSNGauge, x)
    D = typeof(x[1])
    r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3]
    # the throat's far end, compactified to the origin: the limits, which are
    # the non-spinning puncture's there (χ = α = 0, γ̃ = δ, the rest zero)
    iszero(r2) && return TreeBSSN._puncture_state(
        f, PunctureData{typeof(bg.mass)}(bg.mass, bg.precollapsed), x)
    slice = QuasiIsotropicSlice(bg.mass, bg.spin, bg.precollapsed)
    g, dg = dmetric(slice, SVector{4,D}(zero(D), x[1], x[2], x[3]))
    u = TreeBSSN.bssn_from_metric(g, dg, gauge)
    # Kerr's extrinsic curvature, trace-free (maximal) up to round-off
    xs = SVector{3,D}(x[1], x[2], x[3])
    K = ThreePunctures.kerr_extrinsic(bg.mass, bg.spin, xs)
    em4φ = exp(-4 * u[1])
    gt = ntuple(s -> u[OGT + s], 6)
    gtu, _ = sym_inverse(gt)
    pairs = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))
    trK = em4φ * sum(ntuple(s -> (pairs[s][1] == pairs[s][2] ? 1 : 2) * gtu[s] *
                                 K[pairs[s][1], pairs[s][2]], 6))
    At = ntuple(s -> em4φ * K[pairs[s][1], pairs[s][2]] - gt[s] * trK / 3, 6)
    z = zero(D)
    # γ̃, K, Ã, Γ̃, α, A = 0, β = 0, B = 0
    rest = (gt..., trK, At..., u[OXT + 1], u[OXT + 2], u[OXT + 3], u[IALPHA], z,
            z, z, z, z, z, z)
    return f isa Z4c ? SVector{NV + 1,D}(em4φ, rest..., z) : SVector{NV,D}(u[1], rest...)
end

end
