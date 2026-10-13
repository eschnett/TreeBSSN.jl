# The driver: one chunked evolution loop, and the analysis record a run is
# judged by.
#
# TreeGeneralizedHarmonic's `evolve!` without its interior: no relaxation rate,
# no tracked geometry, no fitted target, no hand-over. What is left is the loop
# — chunks of fixed-step RK4 on one problem, a record row after each — and the
# record: the constraint norms over the points the case's mask counts, the
# error against the background, the lapse's minimum, what the limiter did, and
# at the horizon cadence the apparent horizon's area, mass and spin. The mesh
# is the caller's and stays fixed (`hole_forest`); adaptive regridding and
# checkpointing are TreeGeneralizedHarmonic's and not yet carried over
# (`PLAN.md`). When they are, they go through TreeIOHDF5.

"""
    forest_levels(forest) -> Vector{Int}

How many leaves sit at each level, `0` first.
"""
function forest_levels(forest::Forest)
    counts = zeros(Int, maxlevel(forest) + 1)
    for k in forest.leaves
        counts[level(k) + 1] += 1
    end
    return counts
end

"""
    state_extrema(p::BSSNProblem, u) -> (; α_min, φ_max, χ_min, K_max, finite)

The lapse's minimum, BSSN's largest `|φ|` or Z4c's smallest `χ` (the other
`nothing`), the largest `|K|` (Z4c: `|K̂|`) over every owned point, and
whether every value of `u` is finite — the puncture's health at a glance,
reduced by TreeAMR's `mesh_mapreduce` so that it does not depend on the thread
count.
"""
function state_extrema(p::BSSNProblem{T}, u) where {T}
    big = T(Inf)
    α_min = mesh_mapreduce(identity, min, big, p.U, u; vars=IALPHA)
    z4c = p.case.formulation isa Z4c
    φ_max = z4c ? nothing : mesh_mapreduce(abs, max, zero(T), p.U, u; vars=IPHI)
    χ_min = z4c ? mesh_mapreduce(identity, min, big, p.U, u; vars=ICHI) : nothing
    K_max = mesh_mapreduce(abs, max, zero(T), p.U, u; vars=ITRK)
    nonfinite = mesh_mapreduce(x -> isfinite(x) ? zero(T) : one(T), +, zero(T), p.U, u;
                               weight=k -> one(T))
    return (; α_min, φ_max, χ_min, K_max, finite=iszero(nonfinite))
end

# The observer with the chunk's record row if it takes one.
call_observer(f, p, t, u, row) =
    applicable(f, p, t, u, row) ? f(p, t, u, row) : f(p, t, u)

"""
    evolve!(T = Float64, case; forest, q, ops, t_end, chunk = case.chunk,
            cfl = 2//5, backend = CPU(), observer = nothing, perturb = nothing,
            simd_width = nothing, horizon_every = nothing)
        -> (; records, nsteps, U, u, problem, forest, …)

Evolve `case` on `forest` from its exact data at `t = 0` to `t_end`, in chunks
of `chunk`, with RK4 at `dt = cfl · h_min` (trimmed so that every chunk is a
whole number of steps), and return the record: one row at `t = 0` and one after
every chunk, each a `NamedTuple` of `Float64`s and counts —

- `t`, `dt`, `steps`;
- `ham_l2`, `ham_linf`, `mom_l2`, `mom_linf`, `gam_l2`, `gam_linf` (the largest
  component), over the points [`case_mask`](@ref) counts;
- `err_l2`, `err_linf`, `alpha_l2`, `alpha_linf`, the error against the
  background (the gauge is not the background's inside the horizon, nor, after
  the gauge transient passes, outside it: the lapse drifts);
- `α_min`, `φ_max` (BSSN) or `χ_min` (Z4c), `K_max`, `finite`, `theta_l2` and
  `theta_linf` (Z4c's `Θ`, zero for BSSN), and the limiter's `resets` and `capped`
  over the chunk;
- at the horizon cadence (the case's [`Horizon`](@ref), or `horizon_every`
  records), `horizon_success`, `area`, `M_irr`, `J`, `M_ch`, `r_min`, `r_mean`,
  `r_max` — `nothing` otherwise;
- `nblocks`, `levels`, `h`, `wall`.

`ops` carries the prolongation order, which must be `q + 2`. `perturb(U)` may
modify the initial data on the field set before the run starts; `observer(p, t,
u[, row])` is called after every row.

`coarsen_at` lists times (added 2026-10-11, for the puncture, whose horizon
starts at `M/2` and grows to about `M`): at the end of the first chunk that
reaches each, the finest level is coarsened away (TreeAMR's `regrid!`, the
data restricted onto the parents), the problem rebuilt, and `dt` follows the
new finest spacing. The record row after that chunk is already on the new mesh.
"""
function evolve!(::Type{T}, case::BSSNCase{T}; forest, q::Integer, ops, t_end,
                 chunk=case.chunk, cfl=T(2) / T(5), backend=CPU(), observer=nothing,
                 perturb=nothing, simd_width=nothing, coarsen_at=()) where {T}
    t0_wall = time()
    t_end, chunk, cfl = T(t_end), T(chunk), T(cfl)
    t_end > 0 || throw(ArgumentError("t_end must be positive, got $t_end."))
    chunk > 0 || throw(ArgumentError(
        "chunk must be positive, got $chunk: it is the cadence the record is " *
        "written at. The case carries one; pass it here if the case does not."))
    G = q ÷ 2 + 1
    N = nvars(case.formulation)
    U = FieldSet{T}(forest, N; G=G, centering=vertexcentered(3),
                    parity=state_parity(forest, N), rotation=state_rotation(forest, N),
                    backend=backend)
    schedule = GhostSchedule(U, ops)
    fill_exact!(U, case, zero(T))
    perturb === nothing || perturb(U)
    u = statevector(U)
    gather!(u, U)
    all(isfinite, u) || throw(ArgumentError(
        "the initial data is not finite: $(count(!isfinite, u)) of $(length(u)) " *
        "values are NaN or Inf. A smoothed hole is finite everywhere; an " *
        "unsmoothed one must not be on the mesh."))
    p = BSSNProblem(U, schedule, case; q=q, simd_width=simd_width)
    # The initial data go through the limiter like every later state.
    bssn_limiter!(u, nothing, p, zero(T))

    hz = case.horizon
    hlm_seed = nothing
    R = tofloat64
    records = NamedTuple[]
    nsteps = 0

    function record!(t, dt, steps)
        bssn_constraints!(p, u, t)
        c = constraint_norms(p)
        bssn_error!(p, u, t)
        e = error_norms(p)
        ex = state_extrema(p, u)
        lc = clear_limiter_counts!(p)
        hrow = (horizon_success=nothing, area=nothing, M_irr=nothing, J=nothing,
                M_ch=nothing, r_min=nothing, r_mean=nothing, r_max=nothing)
        if hz !== nothing && hz.every > 0 && iszero(mod(length(records), hz.every)) &&
           ex.finite
            h = try
                find_bssn_horizon(p, u, t; N=hz.N,
                                  r_seed=iszero(hz.r_seed) ? nothing : hz.r_seed,
                                  hlm=hlm_seed, spin=hz.spin, unif_tol=hz.unif_tol,
                                  atol=hz.atol, maxiters=hz.maxiters,
                                  verbosity=hz.verbosity)
            catch err
                err isa InterruptException && rethrow()
                @warn "the horizon find at t = $(R(t)) threw" exception = err
                nothing
            end
            if h !== nothing
                h.success && (hlm_seed = h.hlm)
                hrow = (horizon_success=h.success, area=h.area, M_irr=h.M_irr, J=h.J,
                        M_ch=h.M_ch, r_min=h.r_min, r_mean=h.r_mean, r_max=h.r_max)
            end
        end
        row = (t=R(t), dt=R(dt), steps=steps,
               ham_l2=R(c.ham_l2), ham_linf=R(c.ham_linf),
               mom_l2=R(maximum(c.mom_l2)), mom_linf=R(maximum(c.mom_linf)),
               gam_l2=R(maximum(c.gam_l2)), gam_linf=R(maximum(c.gam_linf)),
               err_l2=R(e.err_l2), err_linf=R(e.err_linf), alpha_l2=R(e.alpha_l2),
               alpha_linf=R(e.alpha_linf), α_min=R(ex.α_min),
               φ_max=ex.φ_max === nothing ? nothing : R(ex.φ_max),
               χ_min=ex.χ_min === nothing ? nothing : R(ex.χ_min),
               theta_l2=R(c.theta_l2), theta_linf=R(c.theta_linf),
               K_max=R(ex.K_max), finite=ex.finite, resets=R(lc.resets),
               capped=R(lc.capped), hrow..., nblocks=nleaves(forest),
               levels=forest_levels(forest), h=R(minimum_spacing(T, forest)),
               wall=time() - t0_wall)
        push!(records, row)
        observer === nothing || call_observer(observer, p, t, u, row)
        return row
    end

    record!(zero(T), zero(T), 0)
    drops = sort!(T[T(t) for t in coarsen_at])
    all(t -> 0 < t, drops) || throw(ArgumentError(
        "coarsen_at lists the positive times at which the finest level goes, got " *
        "$(collect(coarsen_at))"))
    next_coarsen = 1
    nchunks = chunk_count(t_end, chunk)
    dt_max = bssn_dt(p; cfl=cfl)
    integ_prev = nothing
    for c in 1:nchunks
        tstart, stop = chunk_bounds(c, nchunks, t_end, chunk)
        stop > tstart || break
        steps = max(1, ceilint((stop - tstart) / dt_max))
        dt = (stop - tstart) / steps
        integ = bssn_integrator(p, u, (tstart, stop); dt=dt, alias_u0=true,
                                reuse=integ_prev)
        integ_prev = integ
        integ.nsteps == steps || error(
            "internal error: the integrator counts $(integ.nsteps) steps over this " *
            "chunk where the driver sized $steps.")
        for _ in 1:steps
            IRK.step!(integ)
        end
        u = integ.u
        nsteps += steps
        # one level per listed time this chunk reached
        while next_coarsen ≤ length(drops) && stop ≥ drops[next_coarsen] * (1 - eps(T))
            next_coarsen += 1
            U, schedule, u = coarsen_finest!(forest, U, schedule, u, case, ops, stop)
            p = BSSNProblem(U, schedule, case; q=q, simd_width=simd_width)
            dt_max = bssn_dt(p; cfl=cfl)
            integ_prev = nothing
        end
        row = record!(stop, dt, steps)
        row.finite || break
    end
    return (records=records, nsteps=nsteps, nchunks=length(records) - 1, U=U, u=u,
            problem=p, forest=forest, h=R(minimum_spacing(T, forest)),
            nblocks=nleaves(forest), levels=forest_levels(forest))
end

evolve!(case::BSSNCase{T}; kwargs...) where {T} = evolve!(T, case; kwargs...)

# Coarsen every leaf of the finest level onto its parent, moving the state
# with it: the state is scattered into `U` first, `regrid!` restricts it, and
# the schedule and the state vector are rebuilt for the new mesh.
function coarsen_finest!(forest, U, schedule, u, case, ops, t)
    lmax = maximum(level, forest.leaves)
    lmax > 0 || throw(ArgumentError(
        "coarsen_at asks for the finest level to go, but the forest has only its roots"))
    scatter!(U, u)
    flags = flag_blocks((b, k) -> level(k) == lmax ? Coarsen : Keep, forest)
    regrid!(forest, U => schedule; flags=flags, boundary=dirichlet(case, t)) || error(
        "internal error: coarsening level $lmax left the mesh as it was")
    schedule = GhostSchedule(U, ops)
    u = statevector(U)
    gather!(u, U)
    return U, schedule, u
end
