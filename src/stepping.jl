# The time integrator — IMEXRungeKutta's classical RK4, its stage arithmetic
# run by block owner — and the limiter it applies to every state it forms.

"""
    state_partition(U::FieldSet, u) -> Vector{UnitRange{Int}} or nothing

The block-ownership partition of the state vector `u` of `U`, as
IMEXRungeKutta's `partition` keyword takes it: element `c` holds the entries of
the blocks in chunk `c` of TreeAMR's `threadchunks(nblocks(U))`, one element per
thread, padded with empty ranges. `nothing` for a state that is not a CPU
`Array` (a device array is combined by one broadcast on the device).
"""
function state_partition(U::FieldSet{T,D}, u) where {T,D}
    u isa Array || return nothing
    L = prod(U.forest.N .+ staggers(U)) * U.nvars
    length(u) == L * nblocks(U) || throw(DimensionMismatch(
        "the state vector has $(length(u)) entries but the field set's blocks " *
        "hold $(L * nblocks(U))."))
    parts = UnitRange{Int}[(first(r) - 1) * L + 1:last(r) * L
                           for r in TreeAMR.threadchunks(nblocks(U))]
    while length(parts) < Threads.nthreads()
        push!(parts, 1:0)
    end
    return parts
end

"""
    bssn_enforce_kernel!(u, diag, formulation, caps, ::Val{N})

[`state_enforce`](@ref) at every owned point of the state array `u`, in place,
adding what it did to the `diag` slots `DIAG_RESET` and `DIAG_CAPPED`.
"""
@kernel function bssn_enforce_kernel!(u, diag, form, caps, ::Val{N}) where {N}
    I = @index(Global, NTuple)
    b = I[4]
    T = eltype(u)
    v0 = _point_load(T, Val(N), u, I)
    w, flags = state_enforce(form, v0, caps)
    _point_store!(u, I, w, Val(N))
    @inbounds diag[I[1], I[2], I[3], DIAG_RESET, b] += T(flags.reset)
    @inbounds diag[I[1], I[2], I[3], DIAG_CAPPED, b] += T(flags.capped)
end

# The `N` variables of state-layout point `I = (i, j, k, b)`, read and written:
# `@ntuple N` for a type-parameter `N`.
@generated function _point_load(::Type{T}, ::Val{N}, u, I) where {T,N}
    ex = [:(@inbounds u[I[1], I[2], I[3], $v, I[4]]) for v in 1:N]
    return Expr(:block, Expr(:meta, :inline), :(SVector{$N,T}($(ex...))))
end

@generated function _point_store!(u, I, w, ::Val{N}) where {N}
    body = [:(@inbounds u[I[1], I[2], I[3], $v, I[4]] = w[$v]) for v in 1:N]
    return Expr(:block, Expr(:meta, :inline), body..., :(nothing))
end

"""
    bssn_limiter!(u, integrator, p, t)

The limiter IMEXRungeKutta applies as both the stage and the step limiter, so
that every state the integrator forms — the three stage values of a step the
right-hand side reads, and the step's result — has `det γ̃ = 1`, `tr Ã = 0`
and its variables within the case's caps ([`bssn_enforce`](@ref); McLachlan's
`ML_BSSN_Enforce` runs in `MoL_PostStepModify`, after every substep, which is
the same set of states). It is the only place the state is written outside the
integrator's own arithmetic.
"""
function bssn_limiter!(u, integrator, p, t)
    map_blocks!(bssn_enforce_kernel!, p.U, statearray(u, p.U), p.diag.work,
                p.case.formulation, p.case.caps, p.valN)
    return nothing
end

"""
    clear_limiter_counts!(p) -> (resets, capped)

The limiter's totals since they were last cleared, summed over the mesh (each
point once, at its primary copy), and the two slots zeroed.
"""
function clear_limiter_counts!(p::BSSNProblem{T}) where {T}
    r = mesh_mapreduce(identity, +, zero(T), p.diag; vars=DIAG_RESET, weight=k -> one(T),
                       primaries=true)
    c = mesh_mapreduce(identity, +, zero(T), p.diag; vars=DIAG_CAPPED, weight=k -> one(T),
                       primaries=true)
    for b in 1:nblocks(p.diag)
        interiorview(p.diag, b, DIAG_RESET) .= zero(T)
        interiorview(p.diag, b, DIAG_CAPPED) .= zero(T)
    end
    return (resets=r, capped=c)
end

"""
    bssn_integrator(p::BSSNProblem, u, tspan; dt, alias_u0 = false, reuse = nothing)

A fixed-step RK4 integrator for `p` from `u` over `tspan`, in steps of at most
`dt`, with [`bssn_limiter!`](@ref) as its stage and step limiter and the
ownership partition of [`state_partition`](@ref). Advance it with
IMEXRungeKutta's `step!` or `solve!`. `alias_u0 = true` steps `u` in place;
`reuse` takes over an earlier integrator's scratch on the same mesh.
"""
function bssn_integrator(p::BSSNProblem{T}, u, tspan; dt, alias_u0::Bool=false,
                         reuse=nothing) where {T}
    t0, t1 = T(tspan[1]), T(tspan[2])
    return IRK.init(IRK.IMEXProblem(bssn_rhs!, nothing, u, (t0, t1), p), IRK.RK4();
                    dt=T(dt), stage_limiter=bssn_limiter!, step_limiter=bssn_limiter!,
                    partition=state_partition(p.U, u), alias_u0=alias_u0, reuse=reuse)
end

"""
    bssn_solve(p::BSSNProblem, u, tspan; dt, alias_u0 = false) -> u′

Integrate `p` from `u` over `tspan` and return the state at `tspan[2]`,
settled ([`settle!`](@ref)).
"""
function bssn_solve(p::BSSNProblem, u, tspan; dt, alias_u0::Bool=false)
    integ = bssn_integrator(p, u, tspan; dt=dt, alias_u0=alias_u0)
    IRK.solve!(integ)
    return settle!(p, integ.u, tspan[2])
end

"""
    settle!(p::BSSNProblem, u, t) -> u

The state `u` at time `t` as the mesh sees it: scattered, filled with this
`t`'s hook and gathered back. A block holds both face planes (TreeAMR 0.3,
closed blocks), so a point on a block face has a copy on every block
holding it; the integrator carries each copy with its own right-hand side,
and only a fill makes them one number again (and writes a prescribed outer
wall from the hook). Whatever reads a state — an error, a norm, a regrid, a
checkpoint — reads it settled.
"""
function settle!(p::BSSNProblem{T}, u, t) where {T}
    prepare!(p, u, T(t))
    gather!(u, p.U)
    return u
end
