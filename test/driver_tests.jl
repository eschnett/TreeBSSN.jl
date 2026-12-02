# `evolve!` end to end: a small spinning hole on the rotating octant, the one
# configuration the driver exists for, through a few M — the puncture's
# collapse, the limiter and the record — and the apparent horizon of the
# initial data, which is Kerr's. And a puncture, whose finest level is
# coarsened away mid-run without losing the run.

@testset "A spinning hole on the rotating octant evolves, and its horizon is Kerr's" begin
    T = Float64
    a = T(4) / T(5)
    case = hole_case(T; M=1, a=a, halfwidth=8, octant=:rotating, chunk=1,
                     horizon=Horizon(T; every=2, N=12))
    forest = hole_forest(T, case; N=8, roots=2, radii=[4, 2])
    out = evolve!(T, case; forest=forest, q=Q, ops=OPS, t_end=2)
    rec = out.records
    @test length(rec) == 3
    @test all(r -> r.finite, rec)
    # every recorded state is unified: no copy of a shared point has drifted
    @test all(r -> r.unif_dev == 0, rec)
    # the lapse collapses at the puncture
    @test rec[end].α_min < rec[1].α_min / 2
    # the constraints outside r₊/2 stay at the level of the initial data's
    @test rec[end].ham_l2 < 2 * rec[1].ham_l2
    # the horizon of the initial data: Kerr's area and spin to the
    # interpolation's accuracy on this coarse mesh (h = 1/8)
    r₊ = horizon_radius(1.0, Float64(a))
    @test rec[1].horizon_success
    @test rec[1].M_irr ≈ sqrt(r₊ / 2) rtol = 1e-2
    @test rec[1].J ≈ a rtol = 3e-2
    @test rec[3].horizon_success
end

@testset "A Z4c hole evolves, and its horizon is Kerr's" begin
    T = Float64
    a = T(4) / T(5)
    case = hole_case(T; M=1, a=a, halfwidth=8, octant=:rotating, chunk=1,
                     horizon=Horizon(T; every=2, N=12), formulation=Z4c())
    forest = hole_forest(T, case; N=8, roots=2, radii=[4, 2])
    out = evolve!(T, case; forest=forest, q=Q, ops=OPS, t_end=2)
    rec = out.records
    @test out.U.nvars == 26
    @test all(r -> r.finite, rec)
    @test rec[1].theta_l2 == 0 && rec[end].theta_l2 > 0
    @test rec[end].χ_min > 0 && rec[end].φ_max === nothing
    @test rec[end].ham_l2 < rec[1].ham_l2
    r₊ = horizon_radius(1.0, Float64(a))
    @test rec[1].M_irr ≈ sqrt(r₊ / 2) rtol = 1e-2
    @test rec[3].horizon_success
    @test rec[3].J ≈ a rtol = 3e-2
end

@testset "A puncture evolves, and coarsening its finest level mid-run keeps it going" begin
    T = Float64
    case = puncture_case(T; M=1, halfwidth=4, chunk=1 // 4,
                         horizon=Horizon(T; every=1, N=12))
    forest = hole_forest(T, case; N=8, roots=1, radii=[2, 1])
    @test length(forest_levels(forest)) == 3      # blocks per level, h = 1/2 … 1/8
    out = evolve!(T, case; forest=forest, q=Q, ops=OPS, t_end=1 // 2, coarsen_at=[1 // 4])
    rec = out.records
    @test all(r -> r.finite, rec)
    # the finest level went after the first chunk, and the step follows the new
    # spacing: dt ≤ 0.4 h, trimmed to fill the chunk (5 steps of 1/20, then 3 of 1/12)
    @test rec[1].h == 1 / 8 && rec[2].h == 1 / 4 && rec[3].h == 1 / 4
    @test rec[2].steps == 5 && rec[3].steps == 3 && rec[3].dt ≈ 1 / 12
    @test length(out.levels) == 2
    # the regrid's fill and gather leave the state unified, and it stays so
    @test all(r -> r.unif_dev == 0, rec)
    @test isunified(out.u, out.U, out.problem.schedule)
    # the horizon of Schwarzschild's isotropic slice, at r = M/2 with M_irr = M,
    # found from the seed M/2
    @test rec[1].horizon_success
    @test rec[1].M_irr ≈ 1 rtol = 1e-2
    @test rec[1].r_mean ≈ 1 / 2 rtol = 2e-2
    @test rec[3].horizon_success
end

@testset "coarsen_horizon drops the finest level once the horizon is clear of it" begin
    T = Float64
    case = puncture_case(T; M=1, halfwidth=2, chunk=1 // 4,
                         horizon=Horizon(T; every=1, N=12))
    # roots of width 1 (h = 1/8), then h = 1/16 on [0, 1] and h = 1/32 on [0, 1/2]:
    # each cube is one parent block's children, so the finest level reaches
    # exactly 1/2. The horizon starts at 1/2 and grows, so with ρ = 1 that level
    # goes at the first record after t = 0, and [0, 1] stays.
    forest = hole_forest(T, case; N=8, roots=2, radii=[1 // 2, 1 // 4])
    @test TreeBSSN.finest_extent(T, forest, case.center) == 1 / 2
    # below 1 it would remove the level holding the horizon
    @test_throws ArgumentError evolve!(T, case; forest=forest, q=Q, ops=OPS,
                                       t_end=1 // 4, coarsen_horizon=1 // 2)
    out = evolve!(T, case; forest=forest, q=Q, ops=OPS, t_end=1 // 2, coarsen_horizon=1)
    rec = out.records
    @test all(r -> r.finite && r.horizon_success, rec)
    @test rec[1].r_min ≈ 1 / 2 rtol = 1e-4
    @test 1 / 2 < rec[2].r_min < 1
    @test rec[1].h == 1 / 32 && rec[2].h == 1 / 32 && rec[3].h == 1 / 16
    @test length(out.levels) == 2
end
