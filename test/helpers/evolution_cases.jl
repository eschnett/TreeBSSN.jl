# Fixtures the mesh tests share: a case on a mesh with its problem, and the
# shortest run that turns a problem into an error norm. A helper, not a test
# file.

using KernelAbstractions: CPU
using TreeBSSN: ceilint

const Q = 4
const OPS = Operators(prolongation=Q + 2, restriction=Q + 2)

# The field set, the problem and the exact data at `t = 0` for `case` on
# `forest`, the way `evolve!` builds them: unified, as every stored state is
# (TreeAMR 0.3.3). A test that writes the state again unifies it again.
function bssn_setup(::Type{T}, case, forest; q=Q, ops=Operators(prolongation=q + 2,
                                                                 restriction=q + 2),
                    simd_width=nothing) where {T}
    N = nvars(case.formulation)
    U = FieldSet{T}(forest, N; G=q ÷ 2 + 1, centering=vertexcentered(3),
                    parity=state_parity(forest, N), rotation=state_rotation(forest, N))
    p = BSSNProblem(U, GhostSchedule(U, ops), case; q=q, simd_width=simd_width)
    fill_exact!(U, case, zero(T))
    u = statevector(U)
    gather!(u, U)
    unify!(u, U, p.schedule)
    return U, p, u
end

# Evolve `case` to `t_end` at `dt = cfl h` and return the L2 error against the
# exact state, the Hamiltonian constraint's L2 norm, and the spacing.
function bssn_errors(::Type{T}, case; N, roots, t_end, refined=false, cfl=T(2) / T(5),
                     q=Q) where {T}
    forest = bssn_forest(T, case; N=N, roots=roots, refined=refined)
    U, p, u = bssn_setup(T, case, forest; q=q)
    h = minimum_spacing(T, forest)
    n = max(1, ceilint(T(t_end) / (cfl * h)))
    u1 = bssn_solve(p, u, (zero(T), T(t_end)); dt=T(t_end) / n)
    bssn_constraints!(p, u1, T(t_end))
    c = constraint_norms(p)
    bssn_error!(p, u1, T(t_end))
    e = error_norms(p)
    return (h=h, err=e.err_l2, ham=c.ham_l2, u=u1, p=p)
end

# The Kerr-Schild exterior box the convergence tests run on: smooth,
# stationary, and Dirichlet on every face.
ks_box_case(::Type{T}=Float64; ε_KO=T(1) / T(5), formulation=BSSN()) where {T} =
    kerr_schild_box_case(T; M=1, a=T(3) / T(5),
                         box=((T(3), T(5)), (T(3), T(5)), (T(3), T(5))), ε_KO=ε_KO,
                         formulation=formulation)
