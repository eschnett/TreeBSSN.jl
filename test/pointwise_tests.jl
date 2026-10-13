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
using Random: Xoshiro
using SIMD: Vec
using SpacetimeMetrics: KerrSchild, Minkowski, boost, rotate, metric
using StaticArrays: SMatrix, SVector, setindex
using TreeBSSN: OB, OBETA, OGT, OAT, OXT, IA, IALPHA, IPHI, ITRK, sym_det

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

# --- Z4c ------------------------------------------------------------------------
#
# The same claims for Z4c (Hilditch et al. 2013, SpacetimeX's Z4c), and one of its
# own: with Θ = 0 and no damping its equations are BSSN's, slot for slot, with
# χ = e^{−4φ} — which ties the 26 Z4c equations to the 25 BSSN ones validated
# above, term by term, independently of any analytic solution.

const Z4C = Z4c()

function exact_derivatives_z4c(bg, t, x; z4c=Z4C, gauge=GAUGE)
    F(y) = exact_state(z4c, bg, gauge, t, y)
    u = F(x)
    N = length(u)
    J = ForwardDiff.jacobian(F, x)
    d1 = ntuple(k -> SVector{N}(J[:, k]), 3)
    H = ForwardDiff.jacobian(y -> ForwardDiff.jacobian(F, y), x)
    d2 = ntuple(p -> SVector{N}(H[(PAIRS[p][1] - 1) * N + v, PAIRS[p][2]] for v in 1:N), 6)
    β = (u[OBETA + 1], u[OBETA + 2], u[OBETA + 3])
    adv = SVector{N}(sum(β[k] * d1[k][v] for k in 1:3) for v in 1:N)
    return u, d1, d2, adv
end

@testset "Stationary Kerr-Schild is a fixed point of Z4c, Θ included" begin
    for bg in (KerrSchild(1.0, 0.6), SmoothedKerrSchild(1.0, 0.8; ε=1.0),
               SmoothedKerrSchild(1.0, 0.0; ε=0.5))
        for x in (SVector(3.0, 1.0, 2.0), SVector(0.7, 0.9, 1.3), SVector(10.0, -3.0, 0.5))
            u, d1, d2, adv = exact_derivatives_z4c(bg, 0.0, x)
            @test length(u) == 26 && u[TreeBSSN.ITHETA] == 0
            rhs = z4c_rhs_point(Float64, u, d1, d2, adv, GAUGE, Z4C)
            @test maximum(abs, rhs) < 1e-14 * max(1, maximum(abs, u))
            c = z4c_constraints_point(Float64, u, d1, d2)
            @test abs(c.H) < 1e-14 && maximum(abs, c.M) < 1e-14 &&
                  maximum(abs, c.cXt) < 1e-14 && c.Θ == 0
        end
    end
end

@testset "Z4c's field equations are ∂ₜ of a time-dependent solution" begin
    bg = rotate(boost(KerrSchild(1.0, 0.7), SVector(0.3, -0.2, 0.1)), 0.3, 0.5, 0.7)
    field = [1:17; 26]
    for (t, x) in ((0.3, SVector(3.0, 1.0, 2.0)), (1.1, SVector(-2.0, 2.5, -1.0)))
        u, d1, d2, adv = exact_derivatives_z4c(bg, t, x)
        rhs = z4c_rhs_point(Float64, u, d1, d2, adv, GAUGE, Z4C)
        ∂ₜu = ForwardDiff.derivative(s -> exact_state(Z4C, bg, GAUGE, s, x), t)
        @test maximum(abs, ∂ₜu[1:17]) > 1e-2
        @test maximum(abs, (rhs - ∂ₜu)[field]) < 1e-14
        @test maximum(abs, (rhs - ∂ₜu)[[IALPHA, (OBETA + 1):(OBETA + 3)...]]) < 1e-14
    end
end

@testset "With Θ = 0 and κ₁ = 0, Z4c is BSSN with χ = e^{−4φ}" begin
    rng = Xoshiro(3)
    z0 = Z4c(; κ1=0.0)
    flat = SVector{NV}(v in (OGT + 1, OGT + 4, OGT + 6, IALPHA) ? 1.0 : 0.0 for v in 1:NV)
    for _ in 1:4
        ub = flat + SVector{NV}(0.1 .* randn(rng, NV))
        d1b = ntuple(_ -> SVector{NV}(0.1 .* randn(rng, NV)), 3)
        d2b = ntuple(_ -> SVector{NV}(0.1 .* randn(rng, NV)), 6)
        advb = SVector{NV}(0.1 .* randn(rng, NV))
        rb = bssn_rhs_point(Float64, ub, d1b, d2b, advb, GAUGE)
        # χ = e^{−4φ}: ∂χ = −4χ ∂φ, ∂∂χ = χ (16 ∂φ ∂φ − 4 ∂∂φ)
        χ = exp(-4 * ub[IPHI])
        dφ = ntuple(k -> d1b[k][IPHI], 3)
        uz = SVector{26}(χ, ub[2:NV]..., 0.0)
        d1z = ntuple(k -> SVector{26}(-4χ * dφ[k], d1b[k][2:NV]..., 0.0), 3)
        d2z = ntuple(p -> SVector{26}(χ * (16 * dφ[PAIRS[p][1]] * dφ[PAIRS[p][2]] -
                                            4 * d2b[p][IPHI]), d2b[p][2:NV]..., 0.0), 6)
        advz = SVector{26}(-4χ * advb[IPHI], advb[2:NV]..., 0.0)
        rz = z4c_rhs_point(Float64, uz, d1z, d2z, advz, GAUGE, z0)
        @test maximum(abs, rz[2:NV] - rb[2:NV]) < 1e-14 * maximum(abs, rb)
        @test abs(rz[1] + 4χ * rb[IPHI]) < 1e-14 * maximum(abs, rb)
        # and the constraints agree too
        cb = bssn_constraints_point(Float64, ub, d1b, d2b)
        cz = z4c_constraints_point(Float64, uz, d1z, d2z)
        @test cz.H ≈ cb.H rtol = 1e-12
        @test all(cz.M .≈ cb.M)
    end
end

@testset "Z4c's enforcement floors χ and caps Θ" begin
    u = SVector{26}(1e-12, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.3, zeros(6)..., zeros(3)..., 0.8,
                    0.0, zeros(6)..., 0.5)
    w, flags = state_enforce(Z4C, u, BSSNCaps(; Θ_max=0.1))
    @test w[1] == 1e-10 && w[TreeBSSN.ITHETA] == 0.1 && flags.capped == 2
    @test state_enforce(Z4C, setindex(u, 0.5, 1), BSSNCaps(; Θ_max=0.1))[2].capped == 1
    @test state_enforce(Z4C, setindex(u, 0.5, 1), BSSNCaps())[2].capped == 0
end

@testset "SIMD lanes evaluate Z4c's right-hand side lane by lane" begin
    bg = SmoothedKerrSchild(1.0, 0.8; ε=1.0)
    xs = (SVector(0.4, 0.3, 0.1), SVector(1.5, -0.5, 0.7), SVector(3.0, 1.0, 2.0),
          SVector(-0.2, 0.9, -1.3))
    data = [exact_derivatives_z4c(bg, 0.0, x) for x in xs]
    W = length(xs)
    V = Vec{W,Float64}
    lane(f) = V(ntuple(l -> f(data[l]), W))
    u = SVector{26}(lane(d -> d[1][v]) for v in 1:26)
    d1 = ntuple(k -> SVector{26}(lane(d -> d[2][k][v]) for v in 1:26), 3)
    d2 = ntuple(p -> SVector{26}(lane(d -> d[3][p][v]) for v in 1:26), 6)
    adv = SVector{26}(lane(d -> d[4][v]) for v in 1:26)
    rhs = z4c_rhs_point(V, u, d1, d2, adv, TreeBSSN._gauge_in(V, GAUGE),
                        TreeBSSN._form_in(V, Z4C))
    for l in 1:W
        ref = z4c_rhs_point(Float64, data[l]..., GAUGE, Z4C)
        @test SVector{26}(rhs[v][l] for v in 1:26) ≈ ref rtol = 1e-13 atol = 1e-13
    end
end

@testset "Without advection the gauge is ks-mclachlan.par's, and Kerr-Schild drifts" begin
    # advect_lapse = advect_shift = fix = false is McLachlan's ML_BSSN as
    # ks-mclachlan.par runs it: ∂ₜα = −fαⁿA, ∂ₜA = dotK − α_driver A,
    # ∂ₜβ = C B, ∂ₜB = dotΓ̃ − η B. On Kerr-Schild A = B = 0 initially (it is
    # static), so α and β start at rest, but A and B do not (∂ₜA = −β·∂K).
    g0 = BSSNGauge(; advect_lapse=false, advect_shift=false, fix=false)
    bg = KerrSchild(1.0, 0.6)
    x = SVector(3.0, 1.0, 2.0)
    for (form, ex) in ((BSSN(), exact_derivatives), (Z4C, exact_derivatives_z4c))
        F(y) = exact_state(form, bg, g0, 0.0, y)
        u = F(x)
        @test u[IA] == 0 && all(iszero, u[(OB + 1):(OB + 3)])
        _, d1, d2, adv = ex(bg, 0.0, x)
        rhs = state_rhs_point(form, Float64, u, d1, d2, adv, g0)
        ref = state_rhs_point(form, Float64, u, d1, d2, adv, GAUGE)
        # the field equations do not see the gauge's switches
        @test rhs[1:17] ≈ ref[1:17] atol = 1e-14
        @test abs(rhs[IALPHA]) < 1e-14 && maximum(abs, rhs[(OBETA + 1):(OBETA + 3)]) < 1e-14
        @test rhs[IA] ≈ -adv[TreeBSSN.ITRK] rtol = 1e-12
        @test abs(rhs[IA]) > 1e-4
        @test SVector(rhs[OB + 1], rhs[OB + 2], rhs[OB + 3]) ≈
              -SVector(adv[OXT + 1], adv[OXT + 2], adv[OXT + 3]) rtol = 1e-12
    end
end

# --- the gauge, derived (`CODE.md`, "The gauge, derived") --------------------------
#
# The A and B equations are the time derivative of Hilditch et al.'s gauge:
# they conserve 𝒞_A = A − K (up to the friction α_driver ∂ₜα/(fαⁿ)) and
# 𝒞_B = B − Γ̃ + (η/C)β exactly, on any state. The frozen-source gauge is that
# gauge integrated once, with the source written into the slots.

# A random state near flat space, with its derivatives and advection.
function random_point(rng, N)
    flat = SVector{N}(v in (OGT + 1, OGT + 4, OGT + 6, IALPHA) ? 1.0 : 0.0 for v in 1:N)
    u = flat + SVector{N}(0.1 .* randn(rng, N))
    d1 = ntuple(_ -> SVector{N}(0.1 .* randn(rng, N)), 3)
    d2 = ntuple(_ -> SVector{N}(0.1 .* randn(rng, N)), 6)
    adv = SVector{N}(0.1 .* randn(rng, N))
    return u, d1, d2, adv
end

const FORMS = ((BSSN(), NV), (Z4C, NV + 1))

@testset "The A and B equations conserve 𝒞_A and 𝒞_B on any state" begin
    rng = Xoshiro(5)
    g = BSSNGauge(; f=3 // 2, n=2, α_driver=7 // 10, C=4 // 5, η=13 // 10)
    for (form, N) in FORMS, _ in 1:4
        u, d1, d2, adv = random_point(rng, N)
        r = state_rhs_point(form, Float64, u, d1, d2, adv, g)
        fαn = g.f * u[IALPHA]^g.n
        # ∂ₜ(A − K) = α_driver ∂ₜα / (f αⁿ)   (Z4c: K̂)
        @test abs(r[IA] - r[ITRK] - g.α_driver * r[IALPHA] / fαn) < 1e-14
        # ∂ₜ(B − Γ̃ + (η/C) β) = 0
        for i in 1:3
            @test abs(r[OB + i] - r[OXT + i] + g.η / g.C * r[OBETA + i]) < 1e-14
        end
    end
end

@testset "The frozen-source gauge is the A and B gauge integrated, at α_driver = 0" begin
    rng = Xoshiro(6)
    gAB = BSSNGauge(; f=3 // 2, n=2, α_driver=0, C=4 // 5, η=13 // 10)
    g0 = BSSNGauge(; f=3 // 2, n=2, α_driver=0, C=4 // 5, η=13 // 10, evolve_A=false,
                   evolve_B=false)
    for (form, N) in FORMS, _ in 1:4
        u, d1, d2, adv = random_point(rng, N)
        # the same state with the slots holding 𝒞_A and 𝒞_B instead of A and B
        w = setindex(u, u[IA] - u[ITRK], IA)
        for i in 1:3
            w = setindex(w, u[OB + i] - u[OXT + i] + gAB.η / gAB.C * u[OBETA + i], OB + i)
        end
        rAB = state_rhs_point(form, Float64, u, d1, d2, adv, gAB)
        r0 = state_rhs_point(form, Float64, w, d1, d2, adv, g0)
        others = [v for v in 1:N if v != IA && !(OB < v ≤ OB + 3)]
        @test r0[others] ≈ rAB[others] rtol = 1e-14 atol = 1e-15
        @test r0[IA] === 0.0 && all(r0[(OB + 1):(OB + 3)] .=== 0.0)
    end
end

@testset "Stationary Kerr-Schild is a fixed point of the frozen-source gauge" begin
    g0 = BSSNGauge(; evolve_A=false, evolve_B=false)
    for bg in (KerrSchild(1.0, 0.6), SmoothedKerrSchild(1.0, 0.8; ε=1.0),
               SmoothedKerrSchild(1.0, 0.0; ε=0.5))
        for x in (SVector(3.0, 1.0, 2.0), SVector(0.7, 0.9, 1.3), SVector(10.0, -3.0, 0.5))
            for (form, ex) in ((BSSN(), exact_derivatives), (Z4C, exact_derivatives_z4c))
                u, d1, d2, adv = ex(bg, 0.0, x; gauge=g0)
                # the sources a = A − K and b = B − Γ̃ + (η/C)β are not zero
                @test abs(u[IA]) > 1e-4 && maximum(abs, u[(OB + 1):(OB + 3)]) > 1e-4
                uAB = exact_state(form, bg, GAUGE, 0.0, x)
                @test u[IA] ≈ uAB[IA] - uAB[ITRK] rtol = 1e-14
                rhs = state_rhs_point(form, Float64, u, d1, d2, adv, g0)
                @test maximum(abs, rhs) < 1e-14 * max(1, maximum(abs, u))
            end
        end
    end
end

# --- the puncture -----------------------------------------------------------------

@testset "Puncture data satisfy the constraints, and are finite at the puncture" begin
    bg = PunctureData(1.0)
    for x in (SVector(0.3, 0.1, -0.2), SVector(0.5, 0.0, 0.0), SVector(2.0, 1.0, 3.0))
        for (form, ex) in ((BSSN(), exact_derivatives), (Z4C, exact_derivatives_z4c))
            u, d1, d2, adv = ex(bg, 0.0, x)
            c = state_constraints_point(form, Float64, u, d1, d2)
            @test abs(c.H) < 1e-12 && maximum(abs, c.M) < 1e-12 &&
                  maximum(abs, c.cXt) < 1e-14
            # Hilditch et al.'s gauge starts at rest: K = 0, β = 0, Γ̃ = 0
            g = BSSNGauge(; C=1, η=2, evolve_A=false, evolve_B=false)
            rhs = state_rhs_point(form, Float64, u, d1, d2, adv, g)
            @test rhs[IALPHA] == 0 && all(iszero, rhs[(OBETA + 1):(OBETA + 3)])
            @test u[IA] == 0 && all(iszero, u[(OB + 1):(OB + 3)])
        end
    end
    # ψ = 2 at r = M/2: χ = 1/16, φ = ln 2, and the pre-collapsed lapse 1/4
    x = SVector(0.3, 0.4, 0.0)
    @test exact_state(Z4C, bg, GAUGE, 0.0, x)[1] ≈ 1 / 16
    @test exact_state(BSSN(), bg, GAUGE, 0.0, x)[1] ≈ log(2)
    @test exact_state(Z4C, bg, GAUGE, 0.0, x)[IALPHA] ≈ 1 / 4
    @test exact_state(BSSN(), PunctureData(1.0; precollapsed=false), GAUGE, 0.0, x)[IALPHA] == 1
    # at the puncture χ and α vanish, and BSSN's φ is held finite
    u0 = exact_state(Z4C, bg, GAUGE, 0.0, SVector(0.0, 0.0, 0.0))
    @test u0[1] == 0 && u0[IALPHA] == 0
    @test isfinite(exact_state(BSSN(), bg, GAUGE, 0.0, SVector(0.0, 0.0, 0.0))[1])
    @test horizon_seed_radius(bg, 1.0, 0.0) == 0.5
end

# A GPU kernel evaluates the exact state (initial data, Dirichlet ghosts, the
# error reference): it must be inferred and must not allocate. A captured
# variable that is assigned again is boxed and breaks both; that once happened
# in `bssn_from_metric`, invisibly on the CPU (2026-10-13).
function exact_state_allocations(f, bg, gauge, x)
    exact_state(f, bg, gauge, 0.0, x)
    return @allocated exact_state(f, bg, gauge, 0.0, x)
end

@testset "The exact state is inferred and does not allocate: $(nameof(typeof(bg)))" for bg in
        (SmoothedKerrSchild(1.0, 0.8; ε=1.0), PunctureData(1.0))
    x = SVector(0.3, 0.2, 0.1)
    for f in (BSSN(), Z4C), g in (GAUGE, BSSNGauge(; evolve_A=false, evolve_B=false))
        @inferred exact_state(f, bg, g, 0.0, x)
        @test exact_state_allocations(f, bg, g, x) == 0
    end
end
