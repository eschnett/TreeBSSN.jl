# The scheme converges at its order: the Kerr-Schild exterior, a stationary
# solution of the whole system in this gauge, stays at the exact solution up to
# an error that falls as h⁴ — on a uniform mesh and across a coarse–fine
# interface, which is where an interpolation of the wrong order would cost an
# order (prolongation q + 2). The quick tier keeps the refined mesh, which has
# uniform regions as well as the interface; the uniform mesh is the gate's.

@tier_each (refined ? :quick : :gate) @testset "The Kerr-Schild exterior converges at fourth order: refined = $refined" for refined in (false, true)
    T = Float64
    case = ks_box_case(T)
    rs = [bssn_errors(T, case; N=N, roots=2, refined=refined, t_end=T(1) / T(4))
          for N in (8, 12, 16)]
    rate = convergence_rate([r.h for r in rs], [r.err for r in rs])
    @test 3.7 < rate < 4.4
    @test rs[end].err < 2e-9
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

@testset "Z4c on the Kerr-Schild exterior converges at fourth order, with less H" begin
    # The same exterior box, evolved with Z4c: the error converges at the
    # scheme's order, and the Hamiltonian constraint — which BSSN leaves where
    # the Dirichlet faces put it (order 2.7, above) — is damped by Θ: smaller
    # than BSSN's, and converging faster.
    T = Float64
    case = ks_box_case(T; formulation=Z4c())
    rs = [bssn_errors(T, case; N=N, roots=2, t_end=T(1) / T(4)) for N in (8, 12, 16)]
    @test 3.7 < convergence_rate([r.h for r in rs], [r.err for r in rs]) < 4.4
    rb = bssn_errors(T, ks_box_case(T); N=8, roots=2, t_end=T(1) / T(4))
    @test rs[1].ham < rb.ham / 2
end

@testset "Θ decays at the damping rate" begin
    # A bump of Θ on exact Kerr-Schild data, with K̂ lowered by 2Θ so that the
    # physical K = K̂ + 2Θ — and with it H — is unchanged: a pure Θ mode. With
    # κ₁ the term −ακ₁(2 + κ₂)Θ removes it at the rate 2ακ₁; without it Θ only
    # propagates and leaves through the Dirichlet faces. At t = 1/2 and κ₁ = 2
    # the ratio of the two norms is about exp(−2 · 0.88 · 2 · 1/2) ≈ 0.17
    # (α ≈ 0.88 at r ≈ 7).
    T = Float64
    θnorm(κ1) = begin
        case = ks_box_case(T; formulation=Z4c(; κ1=κ1))
        forest = bssn_forest(T, case; N=12, roots=1)
        U, p, u = bssn_setup(T, case, forest)
        for b in 1:nleaves(forest)
            w = interiorview(U, b, TreeBSSN.ITHETA)
            k = interiorview(U, b, TreeBSSN.ITRK)
            for I in CartesianIndices(w)
                x = coordinates(U, b, Tuple(I) .+ U.G)
                w[I] = 1e-4 * exp(-sum(abs2, x .- 4) / (2 * T(1) / T(10)))
                k[I] -= 2 * w[I]
            end
        end
        gather!(u, U)
        unify!(u, U, p.schedule)
        u1 = bssn_solve(p, u, (zero(T), T(1) / T(2)); dt=T(1) / T(80))
        bssn_constraints!(p, u1, T(1) / T(2))
        constraint_norms(p).theta_l2
    end
    θ0, θ2 = θnorm(0.0), θnorm(2.0)
    @test θ0 > 1e-6
    @test 0.1 < θ2 / θ0 < 0.35
end
