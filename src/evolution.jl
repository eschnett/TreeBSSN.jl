# One right-hand-side evaluation: the kernel, the problem it reads, and the
# time step.
#
# TreeAMR's contract is four steps and nothing between them,
#
#     scatter!(U, u)                                         # state → working array
#     fill_ghosts!(U, schedule; boundary = dirichlet(case, t))
#     map_blocks!(bssn_rhs_kernel!, U, statearray(du, U), …)
#     unify!(du, U, schedule)                                # one value per point
#
# the last of which keeps every stored state unified (TreeAMR 0.3.3's rule,
# `docs/src/unified.md`): the copies of a point on a block face each get their
# own block's right-hand side, and without it they drift apart in `u` by the
# coarse grid's truncation error at a coarse-fine face. The kernel is block-local: it reads its own block's stored points and
# nothing else, so it runs on every backend unchanged.
#
# **The kernel loads before it computes** (`CODE.md`, "The right-hand side"):
# it forms the state at the point, every first and second derivative the
# equations read and the advection terms, and then evaluates
# [`bssn_rhs_point`](@ref) on them — the same function the tests validate on
# analytic data. That is the simple order, and on a GPU it is the one that
# spills: about 160 values are live before the algebra starts. TreeGeneralizedHarmonic's
# streaming order is the remedy and is future work (`PLAN.md`).

"""
    convergence_rate(hs, errs)

Least-squares slope of `log(err)` against `log(h)`: the observed order of a
scheme over a sequence of resolutions.
"""
function convergence_rate(hs, errs)
    x = log.(hs)
    y = log.(errs)
    n = length(x)
    x̄, ȳ = sum(x) / n, sum(y) / n
    return sum((x .- x̄) .* (y .- ȳ)) / sum((x .- x̄) .^ 2)
end

# The variable slots of the `diag` field set. `DIAG_MOM` and `DIAG_GAM` are
# the first of a contiguous run of three, because `block_mapreduce` reduces a
# contiguous range of variables.
const DIAG_HAM = 1            # the Hamiltonian constraint H
const DIAG_MOM = 2            # the momentum constraint M_i            (2:4)
const DIAG_GAM = 5            # the Γ̃ constraint Γ̃n^i − Γ̃^i            (5:7)
const DIAG_TRAT = 8           # γ̃^{ij} Ã_ij
const DIAG_DETGT = 9          # det γ̃ − 1
const DIAG_MASK = 10          # 1 where the norms count the point, else 0
const DIAG_ERR = 11           # |u − u_exact| over the evolved variables
const DIAG_ERR_ALPHA = 12     # |α − α_exact|
const DIAG_RESET = 13         # how often the limiter reset γ̃ here
const DIAG_CAPPED = 14        # how many caps the limiter applied here
const DIAG_TAU = 15           # the refinement indicator
const DIAG_THETA = 16         # Z4c's Θ (zero for BSSN)
const NDIAG = 16

# The position of an own point (`1:N+1`), formed exactly as TreeAMR forms it
# (`nodeposition`), so that a mask or an exact solution evaluated here lands
# on the value `coordinates(fs, b, idx)` gives, and the copies of a point on
# a block face (TreeAMR 0.3, closed blocks) sit at one position bit for bit.
# `origins[b]` is the block's patch low corner and integer corner, from
# `block_corners`. Every field set here is vertex-centered.
@inline function point_position(origins, spacings, b::Int, I)
    h = spacings[b]
    lo, B = origins[b]
    return (TreeAMR.nodeposition(lo[1], h, B[1], I[1], 1, nothing),
            TreeAMR.nodeposition(lo[2], h, B[2], I[2], 1, nothing),
            TreeAMR.nodeposition(lo[3], h, B[3], I[3], 1, nothing))
end

# Per block its patch's low corner and its integer corner, what
# `point_position` takes.
block_corners(forest, ::Type{T}) where {T} =
    collect(zip(block_lows(forest, T), block_bases(forest)))

# The working array's strides: `(per axis), per variable, per block`.
@inline function work_strides(work)
    n1, n2, n3 = size(work, 1), size(work, 2), size(work, 3)
    sv = n1 * n2 * n3
    return (1, n1, n1 * n2), sv, sv * size(work, 4)
end

# The linear index of point `I = (i1, i2, i3, block)`'s first variable in a
# **state-layout** array `(N, N, N, nvars, nblocks)`, and the stride between
# its variables.
@inline function state_offset(du, I)
    n1, n2, n3 = size(du, 1), size(du, 2), size(du, 3)
    sd = n1 * n2 * n3
    return I[1] + n1 * (I[2] - 1) + n1 * n2 * (I[3] - 1) + sd * size(du, 4) * (I[4] - 1), sd
end

# The linear index of owned point `I`'s first variable in the ghosted working
# array.
@inline function work_offset(work, I, ::Val{G}) where {G}
    st, sv, sb = work_strides(work)
    return 1 + (I[4] - 1) * sb + (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
           (I[3] + G[3] - 1) * st[3]
end

# `∑_k w[k] u[base + (k − 1 − r)·stride]`, written out term by term from the
# lowest offset to the highest, with an explicit `:inline` (a generated method
# is not inlined because its generator is marked so).
@generated function axis_stencil(w::SVector{n,T}, work, base::Int,
                                 stride::Int) where {n,T}
    r = (n - 1) ÷ 2
    ex = :(w[1] * work[base + $(-r) * stride])
    for k in 2:n
        ex = :($ex + w[$k] * work[base + $(k - 1 - r) * stride])
    end
    return Expr(:block, Expr(:meta, :inline), :(@inbounds $ex))
end

# The mixed derivative: the tensor product of two first-derivative vectors,
# outer sum along the first axis, inner along the second.
@generated function mixed_stencil(w::SVector{n,T}, work, base::Int, s1::Int,
                                  s2::Int) where {n,T}
    r = (n - 1) ÷ 2
    outer = :(nothing)
    for a in 1:n
        inner = :(w[1] * work[base + $(a - 1 - r) * s1 + $(-r) * s2])
        for e in 2:n
            inner = :($inner + w[$e] * work[base + $(a - 1 - r) * s1 + $(e - 1 - r) * s2])
        end
        outer = a == 1 ? :(w[1] * $inner) : :($outer + w[$a] * $inner)
    end
    return Expr(:block, Expr(:meta, :inline), :(@inbounds $outer))
end

# The state's `N` variables at one point as an `SVector{N}`, each formed by the
# same expression: the variable-count-generic spelling of `@ntuple N v -> …`
# (whose `N` must be a literal), written out by a generator so that a device
# sees straight-line code and no closure. `N` is 25 for BSSN and 26 for Z4c.
@generated function _vars_load(::Type{T}, ::Val{N}, work, var::Int, sv::Int) where {T,N}
    ex = [:(@inbounds work[var + $(v - 1) * sv]) for v in 1:N]
    return Expr(:block, Expr(:meta, :inline), :(SVector{$N,T}($(ex...))))
end

@generated function _vars_axis(::Type{T}, ::Val{N}, w, work, var::Int, sv::Int, s::Int,
                               scale) where {T,N}
    ex = [:(scale * axis_stencil(w, work, var + $(v - 1) * sv, s)) for v in 1:N]
    return Expr(:block, Expr(:meta, :inline), :(SVector{$N,T}($(ex...))))
end

@generated function _vars_mixed(::Type{T}, ::Val{N}, w, work, var::Int, sv::Int, s1::Int,
                                s2::Int, scale) where {T,N}
    ex = [:(scale * mixed_stencil(w, work, var + $(v - 1) * sv, s1, s2)) for v in 1:N]
    return Expr(:block, Expr(:meta, :inline), :(SVector{$N,T}($(ex...))))
end

@generated function _vars_advection(::Type{T}, ::Val{N}, Da, Ds, work, var::Int, sv::Int,
                                    st, β, aβ, inv_h) where {T,N}
    ex = [:(inv_h *
            ((β[1] * axis_stencil(Da, work, var + $(v - 1) * sv, st[1]) +
              aβ[1] * axis_stencil(Ds, work, var + $(v - 1) * sv, st[1])) +
             (β[2] * axis_stencil(Da, work, var + $(v - 1) * sv, st[2]) +
              aβ[2] * axis_stencil(Ds, work, var + $(v - 1) * sv, st[2])) +
             (β[3] * axis_stencil(Da, work, var + $(v - 1) * sv, st[3]) +
              aβ[3] * axis_stencil(Ds, work, var + $(v - 1) * sv, st[3]))))
          for v in 1:N]
    return Expr(:block, Expr(:meta, :inline), :(SVector{$N,T}($(ex...))))
end

# Store the `N` components of `rhs` at `du[o + (v − 1) sd]`, each with its
# Kreiss–Oliger term when `DISS` — except where the gauge freezes `A` or `B^i`
# as a source (`BSSNGauge`, `evolve_A`, `evolve_B`), which must not be smoothed.
@generated function _store_rhs!(du, o::Int, sd::Int, rhs, work, var::Int, sv::Int, st,
                                εh, wD, gauge, ::Val{N}, ::Val{DISS}) where {N,DISS}
    sw(v) = v == IA ? :(gauge.evolve_A) : OB < v ≤ OB + 3 ? :(gauge.evolve_B) : nothing
    dissipated(v) = :(rhs[$v] + _dissipation(work, var + $(v - 1) * sv, st, εh, wD))
    value(v) = !DISS ? :(rhs[$v]) : sw(v) === nothing ? dissipated(v) :
               :(_anynonzero($(sw(v))) ? $(dissipated(v)) : rhs[$v])
    body = [:(@inbounds du[o + $(v - 1) * sd] = $(value(v))) for v in 1:N]
    return Expr(:block, Expr(:meta, :inline), body..., :(nothing))
end

"""
    load_point(T, work, var, st, sv, inv_h, ::Val{q}, ::Val{N}) -> (u, d1, d2)

The state at one point and its centered first and second derivatives, in the
layout [`bssn_rhs_point`](@ref) reads: `u` the `N` values (25 for BSSN, 26 for
Z4c), `d1[k]` the `N` `∂_k u`, `d2[sym_index(k, l)]` the `N` `∂_k∂_l u`. Every
derivative of every variable is written; the ones the caller does not read are
dead code the compiler removes (measured: restricting them by hand to the 11
variables BSSN's right-hand side differentiates twice made the kernel no
faster, and the scalar one slower).
"""
@inline function load_point(::Type{T}, work, var::Int, st, sv::Int, inv_h, ::Val{q},
                            ::Val{N}) where {T,q,N}
    w1 = derivative_weights(T, Val(q), Val(1))
    w2 = derivative_weights(T, Val(q), Val(2))
    inv_h2 = inv_h * inv_h
    u = _vars_load(T, Val(N), work, var, sv)
    d1 = (_vars_axis(T, Val(N), w1, work, var, sv, st[1], inv_h),
          _vars_axis(T, Val(N), w1, work, var, sv, st[2], inv_h),
          _vars_axis(T, Val(N), w1, work, var, sv, st[3], inv_h))
    d2 = (_vars_axis(T, Val(N), w2, work, var, sv, st[1], inv_h2),
          _vars_mixed(T, Val(N), w1, work, var, sv, st[1], st[2], inv_h2),
          _vars_mixed(T, Val(N), w1, work, var, sv, st[1], st[3], inv_h2),
          _vars_axis(T, Val(N), w2, work, var, sv, st[2], inv_h2),
          _vars_mixed(T, Val(N), w1, work, var, sv, st[2], st[3], inv_h2),
          _vars_axis(T, Val(N), w2, work, var, sv, st[3], inv_h2))
    return u, d1, d2
end

# The upwinded advection `β^k ∂_k u_v` of every variable: `β D⁰u + |β| Dˢu` per
# axis (`stencils.jl`, `upwind_weights`).
@inline function load_advection(::Type{T}, work, var::Int, st, sv::Int, inv_h, β,
                                ::Val{q}, ::Val{N}) where {T,q,N}
    Da, Ds = upwind_weights(T, Val(q))
    aβ = (_abs(β[1]), _abs(β[2]), _abs(β[3]))
    return _vars_advection(T, Val(N), Da, Ds, work, var, sv, st, β, aβ, inv_h)
end

# The Kreiss–Oliger term of variable `v`, `(ε/h) Σ_d apply_stencil(wD, u)`.
@inline function _dissipation(work, b::Int, st, εh, wD)
    return εh * (axis_stencil(wD, work, b, st[1]) + axis_stencil(wD, work, b, st[2]) +
                 axis_stencil(wD, work, b, st[3]))
end

"""
    bssn_rhs_store!(du, o, sd, T, work, var, st, sv, inv_h, εh, gauge, formulation,
                    ::Val{q}, ::Val{DISS}, ::Val{N})

`∂ₜu` at one owned point written into `du`, variable `v` at `du[o + (v−1) sd]`:
[`load_point`](@ref), the advection, the formulation's right-hand side
([`state_rhs_point`](@ref)), and — with `DISS` — the Kreiss–Oliger term of
every variable. `T` is the number type, a `Vec` on SIMD lanes.
"""
@inline function bssn_rhs_store!(du, o::Int, sd::Int, ::Type{T}, work, var::Int, st,
                                 sv::Int, inv_h, εh, gauge, form, ::Val{q}, ::Val{DISS},
                                 ::Val{N}) where {T,q,DISS,N}
    u, d1, d2 = load_point(T, work, var, st, sv, inv_h, Val(q), Val(N))
    β = (u[OBETA + 1], u[OBETA + 2], u[OBETA + 3])
    adv = load_advection(T, work, var, st, sv, inv_h, β, Val(q), Val(N))
    rhs = state_rhs_point(form, T, u, d1, d2, adv, gauge)
    wD = dissipation_weights(T, dissipation_rank(Val(q)))
    _store_rhs!(du, o, sd, rhs, work, var, sv, st, εh, wD, gauge, Val(N), Val(DISS))
    return nothing
end

"""
    bssn_rhs_kernel!(du, work, spacings, gauge, formulation, ε_KO, ::Val{G}, ::Val{q},
                     ::Val{DISS}, ::Val{W}, ::Val{N})

The right-hand side at the owned points: one point per work item (`W = 1`, every
device), or on the CPU `W` neighbouring points along the first axis evaluated
as one `Vec{W,T}` by the item that leads them ([`is_lane_leader`](@ref)); a row
whose length `W` does not divide ends in an overlapping group, which computes
and stores the shared points again with the same bits.
"""
@kernel function bssn_rhs_kernel!(du, @Const(work), @Const(spacings), gauge, form, ε_KO,
                                  ::Val{G}, ::Val{q}, ::Val{DISS}, ::Val{W},
                                  ::Val{N}) where {G,q,DISS,W,N}
    I = @index(Global, NTuple)                    # (i1, i2, i3, block)
    T = eltype(du)
    b = I[4]
    inv_h = inv(spacings[b])
    εh = ε_KO * inv_h
    st, sv, _ = work_strides(work)
    var = work_offset(work, I, Val(G))
    o, sd = state_offset(du, I)
    if W == 1
        bssn_rhs_store!(du, o, sd, T, work, var, st, sv, inv_h, εh, gauge, form, Val(q),
                        Val(DISS), Val(N))
    elseif is_lane_leader(I[1], size(du, 1), W)
        V = Vec{W,T}
        bssn_rhs_store!(lanes(Val(W), du), o, sd, V, lanes(Val(W), work), var, st, sv,
                        inv_h, V(εh), _gauge_in(V, gauge), _form_in(V, form), Val(q),
                        Val(DISS), Val(N))
    end
end

"""
    BSSNProblem(U::FieldSet, schedule, case::BSSNCase; q, simd_width = nothing)

Everything one right-hand-side evaluation needs, built once per chunk and
after every regrid: the state's field set and its ghost schedule, the `diag`
field set the analysis kernels write into, the per-block geometry on the
backend the state lives on, the case, and the `Val`s the kernel specialises
on — the ghost width, the difference order `q`, whether there is dissipation,
and the SIMD width.

`q` has no default: it fixes the ghost width `G = q/2 + 1` the field set was
built with and the prolongation order `p = q + 2` the schedule's `Operators`
must carry (TreeGeneralizedHarmonic's interface-order rule, which BSSN, a
system with second derivatives, obeys for the same reason).
"""
struct BSSNProblem{T,G,q,DISS,W,N,F,S,D,O,V,C}
    U::F
    schedule::S
    diag::D
    origins::O
    spacings::V
    case::C
    hasdirichlet::Bool
    valG::Val{G}
    valq::Val{q}
    valdiss::Val{DISS}
    valsimd::Val{W}
    valN::Val{N}                 # the number of variables: 25 BSSN, 26 Z4c
end

function BSSNProblem(U::FieldSet{T,3}, schedule, case::BSSNCase{T}; q::Integer,
                     simd_width=nothing) where {T}
    q ≥ 2 && iseven(q) || throw(ArgumentError(
        "the finite-difference order must be even and at least 2, but q=$q"))
    N = nvars(case.formulation)
    U.nvars == N || throw(ArgumentError(
        "the evolved state of $(nameof(typeof(case.formulation))) has $N variables, " *
        "but this field set has $(U.nvars)"))
    all(g -> g == q ÷ 2 + 1, U.G) || throw(ArgumentError(
        "the ghost width is G = q/2 + 1 = $(q ÷ 2 + 1) for q=$q — the upwinded " *
        "advection and the Kreiss–Oliger operator reach one point further than " *
        "the centered derivatives — but this field set has G = $(U.G)."))
    all(c -> c === :vertex, U.centering) || throw(ArgumentError(
        "the field sets here are vertex-centered, but this one is $(U.centering)."))
    U.forest.reflecting == case.reflecting || throw(ArgumentError(
        "the mesh reflects at $(U.forest.reflecting) and the case at " *
        "$(case.reflecting): build the forest from the case (bssn_forest, " *
        "hole_forest), which passes the case's faces."))
    seam_dims(U.forest) == seam_dims(case) || throw(ArgumentError(
        "the mesh has the rotating seam $(something(seam_dims(U.forest), "none")) " *
        "and the case $(something(seam_dims(case), "none")): build the forest " *
        "from the case."))
    backend = get_backend(U.work)
    diag = FieldSet{T}(U.forest, NDIAG; G=0, centering=U.centering,
                       parity=even_parity(U.forest, NDIAG),
                       rotation=identity_rotation(U.forest, NDIAG), backend=backend)
    origins = to_backend(backend, block_corners(U.forest, T))
    spacings = to_backend(backend, block_spacings(U.forest, T))
    DISS = !iszero(case.ε_KO)
    W = simd_width === nothing ? default_simd_width(T, backend, U.forest.N) :
        check_simd_width(simd_width, T, backend, U.forest.N)
    return BSSNProblem{T,U.G,Int(q),DISS,W,N,typeof(U),typeof(schedule),typeof(diag),
                       typeof(origins),typeof(spacings),typeof(case)}(
        U, schedule, diag, origins, spacings, case, has_outer_face(case), Val(U.G),
        Val(Int(q)), Val(DISS), Val(W), Val(N))
end

# Scatter the state and fill the ghosts, with this `t`'s Dirichlet hook: the
# preamble of the right-hand side and of every monitor.
function prepare!(p::BSSNProblem, u, t)
    scatter!(p.U, u)
    if p.hasdirichlet
        fill_ghosts!(p.U, p.schedule; boundary=dirichlet(p.case, t))
    else
        fill_ghosts!(p.U, p.schedule)
    end
    return nothing
end

"""
    bssn_rhs!(du, u, p::BSSNProblem, t)

One right-hand-side evaluation, in SciML's `f!(du, u, p, t)` signature: scatter
the state into the working array, fill the ghosts (with the Dirichlet hook of
this `t`), launch [`bssn_rhs_kernel!`](@ref), and unify `du` (TreeAMR's
`unify!`), so that every copy of a shared point gets its primary's right-hand
side and a unified state stays unified, bit for bit, through the integrator's
linear combinations. `u` is never mutated. The outer walls are evolved
(`wall = :evolved`), so there is no prescribed wall to write into `du` first.
"""
function bssn_rhs!(du, u, p::BSSNProblem{T}, t) where {T}
    prepare!(p, u, t)
    map_blocks!(bssn_rhs_kernel!, p.U, statearray(du, p.U), p.U.work, p.spacings,
                p.case.gauge, p.case.formulation, p.case.ε_KO, p.valG, p.valq, p.valdiss,
                p.valsimd, p.valN)
    unify!(du, p.U, p.schedule)
    return nothing
end

"""
    bssn_dt(p::BSSNProblem; cfl = 2//5) -> T

The time step, `cfl · minimum_spacing(forest)`: Cactus's `dtfac` rule, with its
`ks-mclachlan.par` value `0.4` as the default. The fastest characteristic of
1+log slicing travels at `α√(2 γ^{ii})` (√2 in flat space), against which RK4's
stability bound leaves room. There is no subcycling: the finest spacing sets the
step for the whole hierarchy.
"""
bssn_dt(p::BSSNProblem{T}; cfl=T(2) / T(5)) where {T} =
    T(cfl) * minimum_spacing(T, p.U.forest)
