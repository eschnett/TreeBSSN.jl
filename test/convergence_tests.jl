# The scheme converges at its order: the Kerr-Schild exterior, a stationary
# solution of the whole system in this gauge, stays at the exact solution up to
# an error that falls as h⁴ — on a uniform mesh and across a coarse–fine
# interface, which is where an interpolation of the wrong order would cost an
# order (prolongation q + 2).

@testset "The Kerr-Schild exterior converges at fourth order" begin
    T = Float64
    case = ks_box_case(T)
    for refined in (false, true)
        rs = [bssn_errors(T, case; N=N, roots=2, refined=refined, t_end=T(1) / T(4))
              for N in (8, 12, 16)]
        rate = convergence_rate([r.h for r in rs], [r.err for r in rs])
        @test 3.7 < rate < 4.4
        @test rs[end].err < 2e-9
    end
end

@testset "The constraints of exact data converge at fourth order" begin
    # After an evolution the Hamiltonian constraint is dominated by the layer
    # at the Dirichlet faces, where exact ghosts meet evolved points (it
    # converges at about 2.7); on the exact data it is the stencils' order.
    T = Float64
    case = ks_box_case(T)
    rs = map((8, 16)) do N
        U, p, u = bssn_setup(T, case, bssn_forest(T, case; N=N, roots=2))
        bssn_constraints!(p, u, zero(T))
        c = constraint_norms(p)
        (h=minimum_spacing(T, U.forest), ham=c.ham_l2, mom=maximum(c.mom_l2))
    end
    @test 3.7 < log2(rs[1].ham / rs[2].ham) < 4.4
    @test 3.7 < log2(rs[1].mom / rs[2].mom) < 4.4
end
