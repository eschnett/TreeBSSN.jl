# The right-hand side on a mesh: it is the pointwise reference's operator, it
# vanishes where it must, and the SIMD lanes and the scalar kernel agree.

using Random: Xoshiro

@testset "Flat space has a zero right-hand side to roundoff" begin
    T = Float64
    case = minkowski_case(T; L=1, ε_KO=T(1) / T(5))
    U, p, u = bssn_setup(T, case, bssn_forest(T, case; N=8, roots=2))
    du = similar(u)
    bssn_rhs!(du, u, p, zero(T))
    # The constants γ̃_ii = α = 1 are differenced by rounded weights.
    @test maximum(abs, du) < 1e-12
end

@testset "On exact Kerr-Schild data the right-hand side is truncation error" begin
    T = Float64
    case = ks_box_case(T)
    norms = map((8, 16)) do N
        U, p, u = bssn_setup(T, case, bssn_forest(T, case; N=N, roots=1))
        du = similar(u)
        bssn_rhs!(du, u, p, zero(T))
        maximum(abs, du)
    end
    @test norms[1] < 1e-6
    # fourth order, and the dissipation's fifth: a factor near 16
    @test 10 < norms[1] / norms[2] < 40
end

@testset "SIMD lanes compute the scalar kernel's right-hand side" begin
    T = Float64
    case = hole_case(T; M=1, a=T(4) / T(5), halfwidth=4, octant=:rotating, chunk=1)
    forest = bssn_forest(T, case; N=8, roots=1)
    U, p1, u = bssn_setup(T, case, forest; simd_width=1)
    add_noise!(U, Xoshiro(1); amplitude=1e-3)
    gather!(u, U)
    unify!(u, U, p1.schedule)
    _, pW, _ = bssn_setup(T, case, forest; simd_width=4)
    du1 = similar(u)
    duW = similar(u)
    bssn_rhs!(du1, u, p1, zero(T))
    bssn_rhs!(duW, u, pW, zero(T))
    @test maximum(abs, du1 - duW) ≤ 1e-12 * maximum(abs, du1)
end

@testset "The limiter enforces det γ̃ = 1 and tr Ã = 0 on the whole state" begin
    T = Float64
    case = hole_case(T; M=1, a=T(4) / T(5), halfwidth=4, octant=:rotating, chunk=1)
    U, p, u = bssn_setup(T, case, bssn_forest(T, case; N=8, roots=1))
    add_noise!(U, Xoshiro(2); amplitude=1e-2)
    gather!(u, U)
    unify!(u, U, p.schedule)
    bssn_limiter!(u, nothing, p, zero(T))
    bssn_constraints!(p, u, zero(T); mask=AllPoints())
    @test masked_norms(p, TreeBSSN.DIAG_DETGT).linf < 1e-14
    @test masked_norms(p, TreeBSSN.DIAG_TRAT).linf < 1e-14
    r = TreeBSSN.clear_limiter_counts!(p)
    @test r.resets == 0 && r.capped == 0
end

@testset "A frozen gauge source takes no dissipation and stays as it started" begin
    T = Float64
    g0 = BSSNGauge{T}(; evolve_A=false, evolve_B=false)
    frozen = [TreeBSSN.IA, (TreeBSSN.OB + 1):(TreeBSSN.OB + 3)...]
    for form in (BSSN(), Z4c{T}())
        rhs_of(gauge) = begin
            case = hole_case(T; M=1, a=T(4) / T(5), halfwidth=4, octant=:rotating, chunk=1,
                             gauge=gauge, formulation=form)
            U, p, u = bssn_setup(T, case, bssn_forest(T, case; N=8, roots=1))
            add_noise!(U, Xoshiro(3); amplitude=1e-3)
            gather!(u, U)
            unify!(u, U, p.schedule)
            du = similar(u)
            bssn_rhs!(du, u, p, zero(T))
            (p, u, statearray(du, U)[:, :, :, frozen, :])
        end
        # with the A and B equations these slots evolve; frozen, they get neither a
        # right-hand side nor dissipation, noise and all
        _, _, dAB = rhs_of(BSSNGauge{T}())
        @test maximum(abs, dAB) > 1e-3
        p, u, d0 = rhs_of(g0)
        @test all(iszero, d0)
        u1 = bssn_solve(p, copy(u), (zero(T), T(1) / T(2)); dt=T(1) / T(8))
        # `u` was unified after the noise (its mirror planes projected, the
        # seam's copies made one number), and the right-hand side is zero
        # in these slots at every copy.
        @test statearray(u1, p.U)[:, :, :, frozen, :] == statearray(u, p.U)[:, :, :, frozen, :]
    end
end
