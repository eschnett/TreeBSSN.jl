# A run is bit-identical across thread counts: the same few steps of a hole at
# this thread count and in a subprocess at another print the same digests.
# BSSN in every tier; Z4c, the second formulation through the same kernels, in
# the gate.

const WORKLOAD_HEAD = raw"""
using TreeAMR, TreeBSSN
T = Float64
"""

const BSSN_WORKLOAD = WORKLOAD_HEAD * raw"""
case = hole_case(T; M=1, a=4 // 5, halfwidth=4, octant=:rotating, chunk=1 // 8)
forest = hole_forest(T, case; N=8, roots=1, radii=[2])
out = evolve!(T, case; forest=forest, q=4,
              ops=Operators(prolongation=6, restriction=6), t_end=1 // 4)
println(hash(out.u))
for r in out.records
    println(r.ham_l2, " ", r.err_l2, " ", r.α_min, " ", r.capped)
end
"""

const Z4C_WORKLOAD = WORKLOAD_HEAD * raw"""
zcase = hole_case(T; M=1, a=4 // 5, halfwidth=4, octant=:rotating, chunk=1 // 8,
                  formulation=Z4c())
zout = evolve!(T, zcase; forest=hole_forest(T, zcase; N=8, roots=1, radii=[2]), q=4,
               ops=Operators(prolongation=6, restriction=6), t_end=1 // 4)
println(hash(zout.u))
for r in zout.records
    println(r.ham_l2, " ", r.theta_l2, " ", r.χ_min, " ", r.capped)
end
"""

# The workload at `n` threads, in a subprocess; and the other count, within
# the run's core budget (`SPAWNING_CORES` in `test_groups.jl`).
function run_at(workload, n)
    project = Base.active_project()
    return read(`$(Base.julia_cmd()) --threads=$n --project=$project -e $workload`, String)
end
other_threads() = Threads.nthreads() == 1 ? max(2, min(4, core_budget(), Sys.CPU_THREADS)) : 1

@testset "A run is bit-identical across thread counts" begin
    @test run_at(BSSN_WORKLOAD, Threads.nthreads()) == run_at(BSSN_WORKLOAD, other_threads())
end

@tier :gate @testset "A Z4c run is bit-identical across thread counts" begin
    @test run_at(Z4C_WORKLOAD, Threads.nthreads()) == run_at(Z4C_WORKLOAD, other_threads())
end
