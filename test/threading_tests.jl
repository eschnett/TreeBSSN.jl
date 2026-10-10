# A run is bit-identical across thread counts: the same few steps of a hole —
# BSSN, then Z4c — at this thread count and in a subprocess at another print the
# same digests.

const WORKLOAD = raw"""
using TreeAMR, TreeBSSN
T = Float64
case = hole_case(T; M=1, a=4 // 5, halfwidth=4, octant=:rotating, chunk=1 // 8)
forest = hole_forest(T, case; N=8, roots=1, radii=[2])
out = evolve!(T, case; forest=forest, q=4,
              ops=Operators(prolongation=6, restriction=6), t_end=1 // 4)
println(hash(out.u))
for r in out.records
    println(r.ham_l2, " ", r.err_l2, " ", r.α_min, " ", r.capped)
end
zcase = hole_case(T; M=1, a=4 // 5, halfwidth=4, octant=:rotating, chunk=1 // 8,
                  formulation=Z4c())
zout = evolve!(T, zcase; forest=hole_forest(T, zcase; N=8, roots=1, radii=[2]), q=4,
               ops=Operators(prolongation=6, restriction=6), t_end=1 // 4)
println(hash(zout.u))
for r in zout.records
    println(r.ham_l2, " ", r.theta_l2, " ", r.χ_min, " ", r.capped)
end
"""

@testset "A run is bit-identical across thread counts" begin
    project = Base.active_project()
    run_at(n) = read(`$(Base.julia_cmd()) --threads=$n --project=$project -e $WORKLOAD`,
                     String)
    other = Threads.nthreads() == 1 ? max(2, min(4, Sys.CPU_THREADS)) : 1
    @test run_at(Threads.nthreads()) == run_at(other)
end
