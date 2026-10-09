using Test
using TreeAMR
using TreeBSSN

# The suite passes, with identical numbers, at any thread count; `Pkg.test`
# does not inherit `-t`, so pass it as `julia_args = ["--threads=4"]`.
@info "Running the tests on $(Threads.nthreads()) thread(s)"

@testset verbose = true "TreeBSSN.jl" begin
    include("stencils_tests.jl")
    include("pointwise_tests.jl")
    # A helper, not a test file: the fixtures the mesh tests share.
    include("evolution_cases.jl")
    include("evolution_tests.jl")
    include("convergence_tests.jl")
    include("symmetry_tests.jl")
    include("driver_tests.jl")
    include("type_tests.jl")
    include("threading_tests.jl")
end
