# `evolve!` end to end: a small spinning hole on the rotating octant, the one
# configuration the driver exists for, through a few M — the puncture's
# collapse, the limiter and the record — and the apparent horizon of the
# initial data, which is Kerr's.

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
