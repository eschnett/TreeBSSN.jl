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
    # Every copy of a shared point (TreeAMR 0.3): an extremum is the same
    # over the copies as over the primaries, and a non-finite copy is one.
    α_min = mesh_mapreduce(identity, min, big, p.U, u; vars=IALPHA, primaries=false)
    z4c = p.case.formulation isa Z4c
    φ_max = z4c ? nothing :
            mesh_mapreduce(abs, max, zero(T), p.U, u; vars=IPHI, primaries=false)
    χ_min = z4c ? mesh_mapreduce(identity, min, big, p.U, u; vars=ICHI, primaries=false) :
            nothing
    K_max = mesh_mapreduce(abs, max, zero(T), p.U, u; vars=ITRK, primaries=false)
    nonfinite = mesh_mapreduce(x -> isfinite(x) ? zero(T) : one(T), +, zero(T), p.U, u;
                               weight=k -> one(T), primaries=false)
    return (; α_min, φ_max, χ_min, K_max, finite=iszero(nonfinite))
end

# The observer with the chunk's record row if it takes one.
call_observer(f, p, t, u, row) =
    applicable(f, p, t, u, row) ? f(p, t, u, row) : f(p, t, u)

"""
    variable_shells(p::BSSNProblem, u; edges) -> (; edges, umax, rough, rough_r)

Where each evolved variable is large and where it is rough, per spherical shell
`edges[s] ≤ r < edges[s + 1]` about the case's center (added 2026-10-13, to see
which variable of a failing run goes bad first, and where):

- `umax[s, v]`, the largest `|u_v|`;
- `rough[s, v]`, the largest undivided sixth difference of `u_v` along any
  axis — the Kreiss–Oliger operator of `q = 4` (`dissipation_weights`) without
  its `ε/h`. Smooth data give `O(h⁶)`, so this is the grid-scale part, the
  noise the dissipation exists to remove. It is taken where a block holds the
  whole stencil (three points from its faces), which is enough to see noise;
- `rough_r[s, v]`, the radius at which that roughness is largest.

A non-finite value counts as `Inf`. Computed on the host from a copy of the
state, threaded over blocks; for a record, not for every step.
"""
function variable_shells(p::BSSNProblem{T}, u; edges) where {T}
    A = Array(statearray(u, p.U))
    n1, n2, n3, nv, nb = size(A)
    origins = Array(p.origins)
    spacings = Array(p.spacings)
    c = p.case.center
    w = Float64.(dissipation_weights(Float64, Val(3)))
    e = Float64.(collect(edges))
    ns = length(e) - 1
    nt = Threads.maxthreadid()
    um = zeros(ns, nv, nt)
    rg = zeros(ns, nv, nt)
    rr = fill(NaN, ns, nv, nt)
    mag(x) = isfinite(x) ? abs(Float64(x)) : Inf
    Threads.@threads :static for b in 1:nb
        tid = Threads.threadid()
        for i3 in 1:n3, i2 in 1:n2, i1 in 1:n1
            x = point_position(origins, spacings, b, (i1, i2, i3))
            r = sqrt(Float64((x[1] - c[1])^2 + (x[2] - c[2])^2 + (x[3] - c[3])^2))
            sh = searchsortedlast(e, r)
            1 ≤ sh ≤ ns || continue
            in1, in2, in3 = 4 ≤ i1 ≤ n1 - 3, 4 ≤ i2 ≤ n2 - 3, 4 ≤ i3 ≤ n3 - 3
            for v in 1:nv
                a = mag(A[i1, i2, i3, v, b])
                a > um[sh, v, tid] && (um[sh, v, tid] = a)
                d = 0.0
                in1 && (d = max(d, mag(sum(w[k + 4] * A[i1 + k, i2, i3, v, b] for k in -3:3))))
                in2 && (d = max(d, mag(sum(w[k + 4] * A[i1, i2 + k, i3, v, b] for k in -3:3))))
                in3 && (d = max(d, mag(sum(w[k + 4] * A[i1, i2, i3 + k, v, b] for k in -3:3))))
                if d > rg[sh, v, tid]
                    rg[sh, v, tid] = d
                    rr[sh, v, tid] = r
                end
            end
        end
    end
    umax = dropdims(maximum(um; dims=3); dims=3)
    rough = zeros(ns, nv)
    rough_r = fill(NaN, ns, nv)
    for sh in 1:ns, v in 1:nv, t in 1:nt
        if rg[sh, v, t] > rough[sh, v]
            rough[sh, v] = rg[sh, v, t]
            rough_r[sh, v] = rr[sh, v, t]
        end
    end
    return (; edges=e, umax, rough, rough_r)
end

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
- `unif_dev`, TreeAMR's `unified_deviation` of the state: the largest
  difference between a copy of a shared point and the value `unify!` gives it,
  zero as long as every write of the state is unified;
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

`coarsen_horizon = ρ` (added 2026-10-13, for spinning punctures, whose horizons
start smaller and grow by amounts not known in advance) does the same whenever
a record's horizon is found with its smallest radius beyond `ρ` times the
finest level's extent about the case's center (the cube radius of a nested
hierarchy). With `ρ ≥ 1` the level that holds the horizon is never the one
removed, so the horizon keeps its resolution and only the interior near the
puncture loses some. The record row is on the old mesh, the next chunk on the
new one.
"""
function evolve!(::Type{T}, case::BSSNCase{T}; forest, q::Integer, ops, t_end,
                 chunk=case.chunk, cfl=T(2) / T(5), backend=CPU(), observer=nothing,
                 perturb=nothing, simd_width=nothing, coarsen_at=(),
                 coarsen_horizon=nothing) where {T}
    t0_wall = time()
    t_end, chunk, cfl = T(t_end), T(chunk), T(cfl)
    t_end > 0 || throw(ArgumentError("t_end must be positive, got $t_end."))
    chunk > 0 || throw(ArgumentError(
        "chunk must be positive, got $chunk: it is the cadence the record is " *
        "written at. The case carries one; pass it here if the case does not."))
    coarsen_horizon === nothing || T(coarsen_horizon) ≥ 1 || throw(ArgumentError(
        "coarsen_horizon is the ratio of the horizon's radius to the finest level's " *
        "extent beyond which that level goes; below 1 it would remove the level " *
        "holding the horizon, but it is $coarsen_horizon"))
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
    # Every stored state is unified (TreeAMR 0.3.3): data written from positions
    # disagree across a periodic wrap, and a perturbation may differ per copy.
    unify!(u, U, schedule)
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
        dev = unified_deviation(u, p.U, p.schedule)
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
               capped=R(lc.capped), unif_dev=R(dev), hrow..., nblocks=nleaves(forest),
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
        if coarsen_horizon !== nothing && row.horizon_success === true &&
           row.r_min > T(coarsen_horizon) * finest_extent(T, forest, case.center)
            U, schedule, u = coarsen_finest!(forest, U, schedule, u, case, ops, stop)
            p = BSSNProblem(U, schedule, case; q=q, simd_width=simd_width)
            dt_max = bssn_dt(p; cfl=cfl)
            integ_prev = nothing
        end
    end
    return (records=records, nsteps=nsteps, nchunks=length(records) - 1, U=U, u=u,
            problem=p, forest=forest, h=R(minimum_spacing(T, forest)),
            nblocks=nleaves(forest), levels=forest_levels(forest))
end

evolve!(case::BSSNCase{T}; kwargs...) where {T} = evolve!(T, case; kwargs...)

# How far the finest level reaches from `center`, in the maximum norm: the
# cube radius of a nested hierarchy, and `Inf` for a forest of roots only.
function finest_extent(::Type{T}, forest, center) where {T}
    lmax = maximum(level, forest.leaves)
    lmax > 0 || return T(Inf)
    R = zero(T)
    for k in forest.leaves
        level(k) == lmax || continue
        ext = block_extent(T, forest, k)
        for d in 1:3
            R = max(R, abs(ext[d][1] - T(center[d])), abs(ext[d][2] - T(center[d])))
        end
    end
    return R
end

# Coarsen every leaf of the finest level onto its parent, moving the state
# with it: the state is scattered into `U` first, `regrid!` restricts it, the
# schedule is rebuilt for the new mesh, and a fill with the hook before the
# gather gives a unified state (TreeAMR's recipe: `regrid!` does not unify by
# itself).
function coarsen_finest!(forest, U, schedule, u, case, ops, t)
    lmax = maximum(level, forest.leaves)
    lmax > 0 || throw(ArgumentError(
        "coarsen_at asks for the finest level to go, but the forest has only its roots"))
    scatter!(U, u)
    flags = flag_blocks((b, k) -> level(k) == lmax ? Coarsen : Keep, forest)
    regrid!(forest, U => schedule; flags=flags, boundary=dirichlet(case, t)) || error(
        "internal error: coarsening level $lmax left the mesh as it was")
    schedule = GhostSchedule(U, ops)
    if has_outer_face(case)
        fill_ghosts!(U, schedule; boundary=dirichlet(case, t))
    else
        fill_ghosts!(U, schedule)
    end
    u = statevector(U)
    gather!(u, U)
    return U, schedule, u
end
