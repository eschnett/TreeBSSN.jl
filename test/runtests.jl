using Test
using TreeAMR
using TreeBSSN

# The helpers: the packages every test file uses, and what more than one
# builds on. Every test file runs on its own after them.
include("helpers/common.jl")
include("helpers/evolution_cases.jl")
include("helpers/exact_derivatives.jl")

# The suite passes, with identical numbers, at any thread count; `Pkg.test`
# does not inherit `-t`, so pass it as `julia_args = ["--threads=4"]`.
@info "Running the tests on $(Threads.nthreads()) thread(s)"

@testset verbose = true "TreeBSSN.jl" begin
    include("stencils_tests.jl")
    include("pointwise_tests.jl")
    include("evolution_tests.jl")
    include("unified_tests.jl")
    include("convergence_tests.jl")
    include("symmetry_tests.jl")
    include("driver_tests.jl")
    # ThreePunctures is not a test dependency (it is unregistered and has no
    # remote); with it in the environment, the spinning puncture is tested too
    if Base.find_package("ThreePunctures") === nothing
        @info "ThreePunctures is not in the environment: skipping kerr_puncture_tests.jl"
    else
        include("kerr_puncture_tests.jl")
    end
    include("type_tests.jl")
    include("threading_tests.jl")
end
