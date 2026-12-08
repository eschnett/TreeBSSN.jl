# Nothing depends on a hardware Float64: a short run at Float32 computes the
# Float64 run's numbers to its own precision, and the algebra at MultiFloats'
# Float32x2 — a type with no `cbrt`, no `Int` conversion and no SIMD lanes —
# computes them to its own. (The mesh run at Float32x2 works too, but compiling
# the kernel for a software float costs six minutes, so the suite stops at the
# algebra.) The mesh run at Float32 compiles the whole scheme for a second
# type, so it is the gate's; the algebra at Float32x2 is cheap and stays quick.

using MultiFloats: Float32x2

@tier :gate @testset "The scheme runs at Float32" begin
    ref = bssn_errors(Float64, ks_box_case(Float64); N=8, roots=1, t_end=1 // 8)
    r = bssn_errors(Float32, ks_box_case(Float32); N=8, roots=1, t_end=Float32(1) / 8)
    @test r.u isa Vector{Float32}
    @test isapprox(Float64.(r.u), ref.u; rtol=1e-4)
end

@testset "The algebra runs at Float32x2" begin
    T = Float32x2
    bg64 = SmoothedKerrSchild(1.0, 0.8; ε=1.0)
    bg = SmoothedKerrSchild{T}(1, T(4) / T(5); ε=1)
    x = SVector{3,T}(T(3) / T(4), T(-1) / T(2), T(1) / T(3))
    u = bssn_state(bg, BSSNGauge{T}(), zero(T), x)
    u64 = bssn_state(bg64, BSSNGauge(), 0.0, SVector(0.75, -0.5, 1 / 3))
    @test u isa SVector{NV,T}
    @test Float64.(BigFloat.(u)) ≈ u64 rtol = 1e-12
    d1 = ntuple(_ -> u, 3)
    d2 = ntuple(_ -> u, 6)
    rhs = bssn_rhs_point(T, u, d1, d2, u, BSSNGauge{T}())
    rhs64 = bssn_rhs_point(Float64, u64, ntuple(_ -> u64, 3), ntuple(_ -> u64, 6), u64,
                           BSSNGauge())
    @test Float64.(BigFloat.(rhs)) ≈ rhs64 rtol = 1e-10
    w, _ = bssn_enforce(u, BSSNCaps{T}())
    @test all(isfinite, w)
end

@testset "Chunks are counted without a sliver: T=$T" for T in (Float64, Float32, Float32x2)
    # A run meant to be a whole number of chunks, where the quotient rounds an
    # ulp off the integer (`0.33/0.03` is `11.000000000000002` at Float64,
    # `0.15f0/0.005f0` is `30.000002f0`): `ceilint` gave one chunk more. A
    # genuine remainder still adds one, and the last chunk ends at `t_end`.
    @test TreeBSSN.chunk_count(T(33//100), T(3//100)) == 11
    @test TreeBSSN.chunk_count(T(7//100), T(1//100)) == 7
    @test TreeBSSN.chunk_count(T(3//20), T(1//200)) == 30
    @test TreeBSSN.chunk_count(T(1//5), T(1//200)) == 40
    @test TreeBSSN.chunk_count(T(1//5), T(1//5)) == 1
    @test TreeBSSN.chunk_count(T(1//5), T(3//40)) == 3
    @test TreeBSSN.chunk_count(T(1//10), T(1//3)) == 1
    for (te, ch, n) in ((T(1//5), T(1//200), 40), (T(33//100), T(3//100), 11))
        @test TreeBSSN.chunk_bounds(n, n, te, ch)[2] === te
        @test all(c -> TreeBSSN.chunk_bounds(c, n, te, ch)[2] >
                       TreeBSSN.chunk_bounds(c, n, te, ch)[1], 1:n)
    end
end
