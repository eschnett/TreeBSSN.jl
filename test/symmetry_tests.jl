# The octants are the box: on the rotating octant (a quarter turn about z and a
# mirror at z = 0) and on the reflecting one, the right-hand side at every
# shared point — the origin, the axes and the seam included — is the full
# box's.

function rhs_by_position(::Type{T}, case; N, roots) where {T}
    forest = bssn_forest(T, case; N=N, roots=roots)
    U, p, u = bssn_setup(T, case, forest; simd_width=1)
    du = similar(u)
    bssn_rhs!(du, u, p, zero(T))
    A = statearray(du, U)
    D = Dict{NTuple{3,T},Vector{T}}()
    for b in 1:nleaves(forest), k in 1:N, j in 1:N, i in 1:N
        x = coordinates(U, b, (i, j, k) .+ U.G)
        D[x] = A[i, j, k, :, b]
    end
    return D
end

@testset "The rotating and the reflecting octant are the full box" begin
    T = Float64
    for (a, octant) in ((T(4) / T(5), :rotating), (zero(T), :reflecting))
        full = rhs_by_position(T, hole_case(T; M=1, a=a, halfwidth=4, chunk=1);
                               N=8, roots=2)
        oct = rhs_by_position(T, hole_case(T; M=1, a=a, halfwidth=4, octant=octant,
                                           chunk=1); N=8, roots=1)
        scale = maximum(v -> maximum(abs, v), values(full))
        δ = maximum(x -> maximum(abs, oct[x] - full[x]), keys(oct))
        @test δ < 1e-12 * scale
        @test haskey(oct, (zero(T), zero(T), zero(T)))
    end
    # The parities and the turn are the tensor types'.
    forest = bssn_forest(T, hole_case(T; M=1, a=T(1) / T(2), halfwidth=4,
                                      octant=:rotating, chunk=1); N=8, roots=1)
    r = state_rotation(forest)
    @test r[TreeBSSN.OBETA + 1] == -(TreeBSSN.OBETA + 2)
    @test r[TreeBSSN.OBETA + 2] == TreeBSSN.OBETA + 1
    @test r[TreeBSSN.OGT + sym_index(1, 1)] == TreeBSSN.OGT + sym_index(2, 2)
    @test r[TreeBSSN.OGT + sym_index(1, 2)] == -(TreeBSSN.OGT + sym_index(1, 2))
    @test r[TreeBSSN.OAT + sym_index(1, 3)] == -(TreeBSSN.OAT + sym_index(2, 3))
    @test r[TreeBSSN.IALPHA] == TreeBSSN.IALPHA
    par = state_parity(forest)
    @test par[TreeBSSN.OXT + 3][3] === OddParity
    @test par[TreeBSSN.OGT + sym_index(1, 3)][3] === OddParity
    @test par[TreeBSSN.OGT + sym_index(3, 3)][3] === EvenParity
end

@testset "Z4c's rotating octant is the full box" begin
    T = Float64
    full = rhs_by_position(T, hole_case(T; M=1, a=T(4) / T(5), halfwidth=4, chunk=1,
                                        formulation=Z4c()); N=8, roots=2)
    oct = rhs_by_position(T, hole_case(T; M=1, a=T(4) / T(5), halfwidth=4,
                                       octant=:rotating, chunk=1, formulation=Z4c());
                          N=8, roots=1)
    @test length(first(values(oct))) == 26
    scale = maximum(v -> maximum(abs, v), values(full))
    @test maximum(x -> maximum(abs, oct[x] - full[x]), keys(oct)) < 1e-12 * scale
end
