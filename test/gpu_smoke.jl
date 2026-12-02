# TreeBSSN on a GPU, outside the suite: does every kernel compile for the
# device, does the device compute the CPU's numbers, and what does a point cost?
#
#     julia --project=<an environment with TreeBSSN, TreeAMR and CUDA> test/gpu_smoke.jl [z4c]
#
# With the argument `z4c` every step runs the Z4c formulation instead of BSSN.
# 1. One right-hand side of noisy hole data (a = 4/5, rotating octant, two
#    levels) on the CPU (scalar kernel) and on the device, compared point by
#    point.
# 2. `evolve!` of the same hole for 1/2 M on both, with constraints, errors and
#    a horizon find: the records and the final states compared.
# 3. The kernel and the whole right-hand side timed on a larger mesh, in
#    nanoseconds per owned point.

using CUDA
using Printf
using Random: Xoshiro
using TreeAMR
using TreeBSSN
using TreeBSSN: bssn_rhs_kernel!

const T = Float64
const OPS = Operators(prolongation=6, restriction=6)
const FORM = "z4c" in ARGS ? Z4c() : BSSN()
const NVARS = nvars(FORM)
gpu = CUDA.CUDABackend()
println("device: ", CUDA.name(CUDA.device()), ", ", Threads.nthreads(), " host threads, ",
        nameof(typeof(FORM)))

case = hole_case(T; M=1, a=4 // 5, halfwidth=4, octant=:rotating, chunk=1 // 4,
                 horizon=Horizon(T; every=2, N=12), formulation=FORM)
forest = hole_forest(T, case; N=16, roots=1, radii=[2])

function setup(backend; simd_width=nothing)
    U = FieldSet{T}(forest, NVARS; G=3, centering=vertexcentered(3),
                    parity=state_parity(forest, NVARS),
                    rotation=state_rotation(forest, NVARS),
                    backend=backend)
    p = BSSNProblem(U, GhostSchedule(U, OPS), case; q=4, simd_width=simd_width)
    return U, p
end

# --- 1. one right-hand side --------------------------------------------------------
Uc, pc = setup(TreeBSSN.CPU(); simd_width=1)
fill_exact!(Uc, case, zero(T))
add_noise!(Uc, Xoshiro(1); amplitude=1e-4)
uc = statevector(Uc)
gather!(uc, Uc)
unify!(uc, Uc, pc.schedule)
duc = similar(uc)
bssn_rhs!(duc, uc, pc, zero(T))

Ug, pg = setup(gpu)
ug = CuArray(uc)
dug = similar(ug)
t1 = @elapsed (bssn_rhs!(dug, ug, pg, zero(T)); CUDA.synchronize())
δ = maximum(abs, Array(dug) - duc) / maximum(abs, duc)
@printf("1. rhs on the device (first call %.1f s, compilation included): max|Δ|/max|rhs| = %.2e\n",
        t1, δ)

# the limiter and the monitors
bssn_limiter!(uc, nothing, pc, zero(T))
bssn_limiter!(ug, nothing, pg, zero(T))
@printf("   limiter: max|Δu| = %.2e\n", maximum(abs, Array(ug) - uc))
bssn_constraints!(pc, uc, zero(T)); cc = constraint_norms(pc)
bssn_constraints!(pg, ug, zero(T)); cg = constraint_norms(pg)
@printf("   H l2: cpu %.10e  gpu %.10e\n", cc.ham_l2, cg.ham_l2)
bssn_error!(pc, uc, zero(T)); ec = error_norms(pc)
bssn_error!(pg, ug, zero(T)); eg = error_norms(pg)
@printf("   err l2: cpu %.10e  gpu %.10e\n", ec.err_l2, eg.err_l2)

# --- 2. a short run ----------------------------------------------------------------
oc = evolve!(T, case; forest=forest, q=4, ops=OPS, t_end=1 // 2, simd_width=1)
tg = @elapsed og = evolve!(T, case; forest=forest, q=4, ops=OPS, t_end=1 // 2, backend=gpu)
@printf("2. evolve! to t = 1/2 on the device in %.1f s; max|Δu|/max|u| = %.2e\n", tg,
        maximum(abs, Array(og.u) - oc.u) / maximum(abs, oc.u))
for (rc, rg) in zip(oc.records, og.records)
    @printf("   t = %.2f  H %.6e / %.6e  α_min %.6e / %.6e  M_irr %s / %s\n", rc.t,
            rc.ham_l2, rg.ham_l2, rc.α_min, rg.α_min,
            rc.M_irr === nothing ? "-" : @sprintf("%.8f", rc.M_irr),
            rg.M_irr === nothing ? "-" : @sprintf("%.8f", rg.M_irr))
end

# --- 3. the cost of a point ----------------------------------------------------------
big = hole_case(T; M=1, a=4 // 5, halfwidth=16, octant=:rotating, chunk=1, formulation=FORM)
bforest = hole_forest(T, big; N=32, roots=2, radii=[8, 4, 2])
U = FieldSet{T}(bforest, NVARS; G=3, centering=vertexcentered(3),
                parity=state_parity(bforest, NVARS), rotation=state_rotation(bforest, NVARS),
                backend=gpu)
p = BSSNProblem(U, GhostSchedule(U, OPS), big; q=4)
fill_exact!(U, big, zero(T))
u = statevector(U)
gather!(u, U)
unify!(u, U, p.schedule)
du = similar(u)
npts = nleaves(bforest) * 32^3
args = (statearray(du, U), U.work, p.spacings, big.gauge, big.formulation, big.ε_KO,
        p.valG, p.valq, p.valdiss, p.valsimd, p.valN)
bssn_rhs!(du, u, p, zero(T)); CUDA.synchronize()
tk = minimum(CUDA.@elapsed(map_blocks!(bssn_rhs_kernel!, U, args...)) for _ in 1:5)
tr = minimum(CUDA.@elapsed(bssn_rhs!(du, u, p, zero(T))) for _ in 1:5)
integ = bssn_integrator(p, u, (zero(T), one(T)); dt=bssn_dt(p))
TreeBSSN.IRK.step!(integ); CUDA.synchronize()
ts = minimum(CUDA.@elapsed(TreeBSSN.IRK.step!(integ)) for _ in 1:3)
@printf("3. %d blocks of 32³ (%.1f M points): kernel %.2f ns/pt, bssn_rhs! %.2f ns/pt, RK4 step %.2f ns/pt\n",
        nleaves(bforest), npts / 1e6, tk / npts * 1e9, tr / npts * 1e9, ts / npts * 1e9)
