# What `src/stencils.jl` adds to TreeGeneralizedHarmonic's weights: the upwind
# split. A plausible upwind stencil — the mirror image, a sign flipped, a
# point off — still advects, at a lower order or as an anti-diffusion, so the
# claims are made in exact rationals.

using StaticArrays: SVector
using TreeBSSN: rational_upwind_weights, rational_derivative_weights,
                rational_dissipation_weights, lagrange_derivative_weights

@testset "The upwind split is McLachlan's at q = 4" begin
    # `Differencing.h`'s PDupwindNth for β > 0 and the split `PDua`, `PDus`.
    D⁰, Dˢ = rational_upwind_weights(4)
    @test D⁰ == [1, -6, 21, 0, -21, 6, -1] .// -24
    @test Dˢ == [1, -6, 15, -20, 15, -6, 1] .// 24
    @test D⁰ .+ Dˢ == [0, 0, -3, -10, 18, -6, 1] .// 12
end

@testset "The lopsided stencils are exact to degree q, and lean upwind" begin
    for q in (2, 4, 6, 8)
        D⁰, Dˢ = rational_upwind_weights(q)
        r = q ÷ 2 + 1
        @test length(D⁰) == 2r + 1
        js = (-r):r
        for (sgn, w) in ((1, D⁰ .+ Dˢ), (-1, D⁰ .- Dˢ))
            # u = x^k has u′(0) = 1 for k = 1 and 0 otherwise, up to k = q.
            for k in 0:q
                @test sum(w[i] * big(js[i])^k for i in eachindex(w)) == (k == 1 ? 1 : 0)
            end
            @test sum(w[i] * big(js[i])^(q + 1) for i in eachindex(w)) != 0
            # β > 0 reads one point more on the + side than on the − side.
            nz = findall(!iszero, w)
            @test (sgn > 0 ? js[last(nz)] : -js[first(nz)]) == q ÷ 2 + 1
        end
        # The symmetric half annihilates every polynomial the stencils are
        # exact on, and damps: its Fourier symbol is ≤ 0.
        for k in 0:q
            @test sum(Dˢ[i] * big(js[i])^k for i in eachindex(Dˢ)) == 0
        end
        for θ in range(0.1, π; length=7)
            @test sum(Float64(Dˢ[i]) * cos(js[i] * θ) for i in eachindex(Dˢ)) ≤ 1e-14
        end
        @test D⁰ == -reverse(D⁰)
        @test Dˢ == reverse(Dˢ)
    end
end

@testset "The weights are rounded once into T" begin
    for q in (2, 4, 6)
        D⁰, Dˢ = upwind_weights(Float64, Val(q))
        R⁰, Rˢ = rational_upwind_weights(q)
        @test D⁰ == SVector{length(R⁰)}(Float64.(R⁰))
        @test Dˢ == SVector{length(Rˢ)}(Float64.(Rˢ))
    end
    # The dissipation at q = 4 is the Dissipation thorn's order-5 operator.
    @test rational_dissipation_weights(3) == [1, -6, 15, -20, 15, -6, 1] .// 64
end
