# The spinning puncture's data (`KerrPunctureData`, ThreePunctures'
# quasi-isotropic Kerr slice through `TreeBSSNThreePuncturesExt`): the failure
# guarded against is a slice that is not Kerr's — a wrong conformal
# decomposition, a wrong Γ̃, or K with the wrong sign or normalization, any of
# which shows up as nonzero constraints or as the wrong horizon spin. Included
# by `runtests.jl` only where ThreePunctures is in the environment.

using ThreePunctures

@testset "The quasi-isotropic Kerr slice satisfies the constraints: a = $a" for a in
                                                                               (0.6, 0.9)
    bg = KerrPunctureData(1.0, a)
    # inside the throat (r̄₊ = 0.4, 0.22), near the puncture, and far out
    for x in (SVector(0.3, 0.1, -0.2), SVector(0.1, 0.05, 0.02), SVector(0.5, 0.4, 0.3),
              SVector(2.0, 1.0, 3.0))
        for (form, ex) in ((BSSN(), exact_derivatives), (Z4C, exact_derivatives_z4c))
            u, d1, d2, adv = ex(bg, 0.0, x)
            c = state_constraints_point(form, Float64, u, d1, d2)
            @test abs(c.H) < 1e-13 && maximum(abs, c.M) < 1e-13 &&
                  maximum(abs, c.cXt) < 1e-13 && abs(c.detgt) < 1e-14
            # maximal, spinning, and with the paper's gauge at rest
            @test abs(u[ITRK]) < 1e-15 && maximum(abs, u[(OAT + 1):(OAT + 6)]) > 1e-3
            @test u[IA] == 0 && all(iszero, u[(OB + 1):(OB + 3)]) &&
                  all(iszero, u[(OBETA + 1):(OBETA + 3)])
        end
    end
end

@testset "Without spin the Kerr slice is the non-spinning puncture" begin
    x = SVector(0.3, 0.2, 0.1)
    for form in (BSSN(), Z4C)
        @test exact_state(form, KerrPunctureData(1.0, 1e-12), GAUGE, 0.0, x) ≈
              exact_state(form, PunctureData(1.0), GAUGE, 0.0, x) rtol = 1e-12
    end
    # at the puncture itself, the limits
    u0 = exact_state(Z4C, KerrPunctureData(1.0, 0.6), GAUGE, 0.0, SVector(0.0, 0.0, 0.0))
    @test u0[1] == 0 && u0[IALPHA] == 0 && all(isfinite, u0)
    @test horizon_seed_radius(KerrPunctureData(1.0, 0.6), 1.0, 0.6) ≈ 0.4
end

@testset "The spinning puncture's initial horizon is Kerr's" begin
    T = Float64
    a = 3 / 5
    case = puncture_case(T; M=1, a=a, halfwidth=2, chunk=1)
    @test case.rotating == (1, 2)
    forest = hole_forest(T, case; N=8, roots=1, radii=[1, 1 // 2])
    _, p, u = bssn_setup(T, case, forest)
    h = find_bssn_horizon(p, u, zero(T); N=12)
    r₊ = horizon_radius(1.0, a)
    @test h.success
    @test h.M_irr ≈ sqrt(r₊ / 2) rtol = 1e-2
    @test h.J ≈ a rtol = 3e-2
    @test h.r_min ≈ sqrt(1 - a^2) / 2 rtol = 5e-2
end

@testset "The spinning puncture's state is inferred and does not allocate" begin
    bg = KerrPunctureData(1.0, 0.6)
    x = SVector(0.3, 0.2, 0.1)
    for f in (BSSN(), Z4C)
        @inferred exact_state(f, bg, GAUGE, 0.0, x)
        @test exact_state_allocations(f, bg, GAUGE, x) == 0
    end
end
