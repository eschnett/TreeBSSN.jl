# The exact state at a point with its exact derivatives, through `ForwardDiff`,
# in the layout `bssn_rhs_point` reads: what the pointwise tests and the
# spinning puncture's tests check the algebra with. A helper, not a test file.

using ForwardDiff
using StaticArrays: SVector
using TreeBSSN: OBETA

const GAUGE = BSSNGauge()
const PAIRS = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))

# The state at `x` and its exact first and second derivatives and advection,
# in the layout `bssn_rhs_point` reads.
function exact_derivatives(bg, t, x; gauge=GAUGE)
    F(y) = bssn_state(bg, gauge, t, y)
    u = F(x)
    J = ForwardDiff.jacobian(F, x)
    d1 = ntuple(k -> SVector{NV}(J[:, k]), 3)
    H = ForwardDiff.jacobian(y -> ForwardDiff.jacobian(F, y), x)
    d2 = ntuple(p -> SVector{NV}(H[(PAIRS[p][1] - 1) * NV + v, PAIRS[p][2]] for v in 1:NV),
                6)
    β = (u[OBETA + 1], u[OBETA + 2], u[OBETA + 3])
    adv = SVector{NV}(sum(β[k] * d1[k][v] for k in 1:3) for v in 1:NV)
    return u, d1, d2, adv
end

const Z4C = Z4c()

# The same for Z4c's 26 variables.
function exact_derivatives_z4c(bg, t, x; z4c=Z4C, gauge=GAUGE)
    F(y) = exact_state(z4c, bg, gauge, t, y)
    u = F(x)
    N = length(u)
    J = ForwardDiff.jacobian(F, x)
    d1 = ntuple(k -> SVector{N}(J[:, k]), 3)
    H = ForwardDiff.jacobian(y -> ForwardDiff.jacobian(F, y), x)
    d2 = ntuple(p -> SVector{N}(H[(PAIRS[p][1] - 1) * N + v, PAIRS[p][2]] for v in 1:N), 6)
    β = (u[OBETA + 1], u[OBETA + 2], u[OBETA + 3])
    adv = SVector{N}(sum(β[k] * d1[k][v] for k in 1:3) for v in 1:N)
    return u, d1, d2, adv
end

# A GPU kernel evaluates the exact state (initial data, Dirichlet ghosts, the
# error reference): it must be inferred and must not allocate. A captured
# variable that is assigned again is boxed and breaks both; that once happened
# in `bssn_from_metric`, invisibly on the CPU (2026-10-13).
function exact_state_allocations(f, bg, gauge, x)
    exact_state(f, bg, gauge, 0.0, x)
    return @allocated exact_state(f, bg, gauge, 0.0, x)
end
