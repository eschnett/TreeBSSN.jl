# The node-local algebra against analytic spacetimes. The derivatives come from
# `ForwardDiff` through the exact BSSN state, so every claim here is about the
# equations and nothing about the grid:
#
#   * a stationary vacuum solution is a fixed point of the whole system,
#     gauge included, and satisfies every constraint — Kerr-Schild, plain and
#     smoothed, outside the smoothing radius;
#   * on a time-dependent solution, a boosted and rotated spinning hole, the
#     field equations reproduce `∂ₜ` of the exact state — a check that does not
#     depend on the gauge at all, so it is independent of the first;
#   * the smoothing is C⁴ and finite through the ring.

using ForwardDiff
using LinearAlgebra: det, inv
using SIMD: Vec
using SpacetimeMetrics: KerrSchild, Minkowski, boost, rotate, metric
using StaticArrays: SMatrix, SVector, setindex
using TreeBSSN: OB, OBETA, OGT, OAT, IA, IALPHA, IPHI, ITRK, sym_det

const GAUGE = BSSNGauge()
const PAIRS = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))

# The state at `x` and its exact first and second derivatives and advection,
# in the layout `bssn_rhs_point` reads.
function exact_derivatives(bg, t, x; gauge=GAUGE)
    F(y) = bssn_state(bg, gauge, t, y)
    u = F(x)
    J = ForwardDiff.jacobian(F, x)
    d1 = ntuple(k -> SVector{NV}(J[:, k]), 3)
    H = ForwardDiff.jacobian(y -> ForwardDiff.jacobian(F, y), x)
    d2 = ntuple(p -> SVector{NV}(H[(PAIRS[p][1] - 1) * NV + v, PAIRS[p][2]] for v in 1:NV),
                6)
    β = (u[OBETA + 1], u[OBETA + 2], u[OBETA + 3])
    adv = SVector{NV}(sum(β[k] * d1[k][v] for k in 1:3) for v in 1:NV)
    return u, d1, d2, adv
end

@testset "Flat space is a fixed point" begin
    u, d1, d2, adv = exact_derivatives(Minkowski(), 0.0, SVector(0.3, -0.2, 0.7))
    @test u == SVector{NV}(v in (OGT + 1, OGT + 4, OGT + 6, IALPHA) ? 1.0 : 0.0
                           for v in 1:NV)
    @test bssn_rhs_point(Float64, u, d1, d2, adv, GAUGE) == zeros(NV)
end

@testset "Stationary Kerr-Schild is a fixed point of the whole system" begin
    points = (SVector(3.0, 1.0, 2.0), SVector(0.7, 0.9, 1.3), SVector(10.0, -3.0, 0.5),
              SVector(-1.1, 0.4, -1.6))
    for bg in (KerrSchild(1.0, 0.6), SmoothedKerrSchild(1.0, 0.8; ε=1.0),
               SmoothedKerrSchild(1.0, 0.0; ε=0.5))
        for x in points
            u, d1, d2, adv = exact_derivatives(bg, 0.0, x)
            rhs = bssn_rhs_point(Float64, u, d1, d2, adv, GAUGE)
            # `A` and `B` are what make the gauge stationary; the stationary
            # Kerr-Schild data have β·∂α ≠ 0 and β·∂β ≠ 0, so they are not zero.
            @test abs(u[IA]) > 1e-4 && maximum(abs, u[(OB + 1):(OB + 3)]) > 1e-4
            @test maximum(abs, rhs) < 1e-14 * max(1, maximum(abs, u))
            c = bssn_constraints_point(Float64, u, d1, d2)
            @test abs(c.H) < 1e-14
            @test maximum(abs, c.M) < 1e-14
            @test maximum(abs, c.cXt) < 1e-14
            @test abs(c.trAt) < 1e-14
            @test abs(c.detgt) < 1e-14
        end
    end
end

@testset "The field equations are ∂ₜ of a time-dependent solution" begin
    # A boosted, rotated spinning hole: every field variable changes in time,
    # and the right-hand side of φ, γ̃, K, Ã and Γ̃ must be its time derivative,
    # whatever the gauge — this hole's lapse and shift are not ours. The gauge
    # equations of α and β^i hold too, by the construction of A and B^i.
    bg = rotate(boost(KerrSchild(1.0, 0.7), SVector(0.3, -0.2, 0.1)), 0.3, 0.5, 0.7)
    for (t, x) in ((0.3, SVector(3.0, 1.0, 2.0)), (1.1, SVector(-2.0, 2.5, -1.0)))
        u, d1, d2, adv = exact_derivatives(bg, t, x)
        rhs = bssn_rhs_point(Float64, u, d1, d2, adv, GAUGE)
        ∂ₜu = ForwardDiff.derivative(s -> bssn_state(bg, GAUGE, s, x), t)
        @test maximum(abs, ∂ₜu[1:17]) > 1e-2
        @test maximum(abs, (rhs - ∂ₜu)[1:17]) < 1e-14
        @test abs(rhs[IALPHA] - ∂ₜu[IALPHA]) < 1e-14
        @test maximum(abs, (rhs - ∂ₜu)[(OBETA + 1):(OBETA + 3)]) < 1e-14
    end
end

@testset "The smoothing is C⁴ at r = ε and finite inside" begin
    # The polynomial branch at r = ε (a threshold one ulp above it) against the
    # identity: the value and the slope agree, the second to fourth
    # derivatives vanish, the fifth does not.
    ε = 1.0
    poly(r) = smoothed_radius(r * r, nextfloat(ε))
    deriv(f, k) = k == 0 ? f : (r -> ForwardDiff.derivative(deriv(f, k - 1), r))
    @test poly(ε) ≈ ε rtol = 1e-14
    @test deriv(poly, 1)(ε) ≈ 1 rtol = 1e-13
    for k in 2:4
        @test abs(deriv(poly, k)(ε)) < 1e-11
    end
    @test abs(deriv(poly, 5)(ε)) > 1
    @test smoothed_radius(0.0, ε) == 35ε / 128
    # The data are finite and the slice spacelike at the center, inside the
    # ring's disk and around it, where the plain Kerr-Schild metric is
    # singular. (On the ring itself `r²`, and with it the data, has a cone-like
    # kink — the polynomial is in `r²` — so derivatives are not taken there.)
    bg = SmoothedKerrSchild(1.0, 0.8; ε=1.0)
    for x in (SVector(0.0, 0.0, 0.0), SVector(0.5, 0.3, 0.0), SVector(0.4, 0.3, 0.1),
              SVector(0.8, 0.0, 0.2))
        u, d1, d2, adv = exact_derivatives(bg, 0.0, x)
        @test all(isfinite, u) && all(isfinite, adv)
        @test all(all.(isfinite, d1)) && all(all.(isfinite, d2))
        @test u[IALPHA] > 0
        rhs = bssn_rhs_point(Float64, u, d1, d2, adv, GAUGE)
        @test all(isfinite, rhs)
        # not vacuum: the smoothed region is a source, so its RHS is not zero
        @test maximum(abs, rhs) > 1e-2
    end
    # Outside ε it is Kerr-Schild exactly.
    p = SVector(0.0, 2.0, -1.0, 1.5)
    @test metric(bg, p) ≈ metric(KerrSchild(1.0, 0.8), p) rtol = 1e-14
end

@testset "The enforcement makes det γ̃ = 1 and Ã trace-free, and caps" begin
    u0 = SVector{NV}(0.1, 1.1, 0.05, 0.02, 0.9, 0.03, 1.0, 0.3, 0.1, 0.02, 0.03, -0.05,
                     0.01, 0.04, 0.1, 0.2, 0.3, 0.8, 0.1, 0.1, 0.2, 0.3, 0.01, 0.02, 0.03)
    w, flags = bssn_enforce(u0, BSSNCaps())
    gt = ntuple(s -> w[OGT + s], 6)
    @test sym_det(gt) ≈ 1 atol = 1e-14
    gtu, _ = TreeBSSN.sym_inverse(gt)
    trAt = sum(gtu[sym_index(i, j)] * w[OAT + sym_index(i, j)] for i in 1:3, j in 1:3)
    @test abs(trAt) < 1e-15
    @test flags == (reset=0, capped=0)
    # applied twice it changes nothing more than roundoff
    w2, _ = bssn_enforce(w, BSSNCaps())
    @test w2 ≈ w rtol = 1e-14
    # the caps
    caps = BSSNCaps(; α_min=0.5, K_max=0.1, B_max=0.015)
    w, flags = bssn_enforce(u0, caps)
    @test w[IALPHA] == 0.8 && w[ITRK] == 0.1 && w[OB + 3] == 0.015 && w[OB + 2] == 0.015
    @test flags.capped == 3
    w, _ = bssn_enforce(setindex(u0, 0.1, IALPHA), caps)
    @test w[IALPHA] == 0.5
    # a γ̃ that is not a metric is replaced by δ
    bad = setindex(setindex(u0, -1.0, OGT + 1), NaN, OGT + 2)
    w, flags = bssn_enforce(bad, BSSNCaps())
    @test flags.reset == 1
    @test ntuple(s -> w[OGT + s], 6) == (1.0, 0.0, 0.0, 1.0, 0.0, 1.0)
end

@testset "SIMD lanes evaluate the scalar right-hand side lane by lane" begin
    bg = SmoothedKerrSchild(1.0, 0.8; ε=1.0)
    xs = (SVector(0.4, 0.3, 0.1), SVector(1.5, -0.5, 0.7), SVector(3.0, 1.0, 2.0),
          SVector(-0.2, 0.9, -1.3))
    data = [exact_derivatives(bg, 0.0, x) for x in xs]
    W = length(xs)
    V = Vec{W,Float64}
    lane(f) = V(ntuple(l -> f(data[l]), W))
    u = SVector{NV}(lane(d -> d[1][v]) for v in 1:NV)
    d1 = ntuple(k -> SVector{NV}(lane(d -> d[2][k][v]) for v in 1:NV), 3)
    d2 = ntuple(p -> SVector{NV}(lane(d -> d[3][p][v]) for v in 1:NV), 6)
    adv = SVector{NV}(lane(d -> d[4][v]) for v in 1:NV)
    rhs = bssn_rhs_point(V, u, d1, d2, adv, TreeBSSN._gauge_in(V, GAUGE))
    for l in 1:W
        ref = bssn_rhs_point(Float64, data[l]..., GAUGE)
        @test SVector{NV}(rhs[v][l] for v in 1:NV) ≈ ref rtol = 1e-13 atol = 1e-13
    end
end
