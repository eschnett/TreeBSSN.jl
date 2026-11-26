# The constraint and error monitors, and the masked norms the analysis record
# holds.
#
# The monitors run once per chunk, not once per stage, so they are written for
# clarity rather than for registers: [`load_point`](@ref) and the pointwise
# constraints of [`bssn_constraints_point`](@ref). Every one takes a mask, writes
# zero where the mask excludes a point, and the norms divide by the volume of
# the points the mask counted — so that a BSSN norm and a
# TreeGeneralizedHarmonic norm over the same region are the same functional.

"""
    AllPoints()

The trivial mask: every point counts.
"""
struct AllPoints end

"""
    ExcludedSphere(center, radius)

The mask of a hole's interior: a point counts where its distance to `center`
is at least `radius`. It is a mask for the analysis only — the evolution runs
everywhere — and it is how a norm leaves out the smoothed singularity and the
gauge's collapse deep inside the horizon.
"""
struct ExcludedSphere{T}
    center::NTuple{3,T}
    radius::T
end

"""
    ShellMask(center, r_lo, r_hi)

The mask of a shell: a point counts where its distance `r` to `center` has
`r_lo ≤ r < r_hi` (`r_hi` may be `Inf`). The shells of a comparison with
TreeGeneralizedHarmonic, whose `octant_runs.jl` reports its norms in the same
shells.
"""
struct ShellMask{T}
    center::NTuple{3,T}
    r_lo::T
    r_hi::T
end

@inline is_counted(::AllPoints, x) = true
@inline function is_counted(m::ShellMask, x)
    c = m.center
    r2 = (x[1] - c[1])^2 + (x[2] - c[2])^2 + (x[3] - c[3])^2
    return m.r_lo * m.r_lo ≤ r2 && (isinf(m.r_hi) || r2 < m.r_hi * m.r_hi)
end
@inline function is_counted(m::ExcludedSphere, x)
    c = m.center
    r2 = (x[1] - c[1])^2 + (x[2] - c[2])^2 + (x[3] - c[3])^2
    return r2 ≥ m.radius * m.radius
end

"""
    case_mask(case) -> AllPoints or ExcludedSphere

The mask of a case: its `excision_radius` about its center, or every point.
"""
case_mask(case::BSSNCase{T}) where {T} =
    iszero(case.excision_radius) ? AllPoints() :
    ExcludedSphere{T}(case.center, case.excision_radius)

"""
    bssn_constraint_kernel!(diag, work, origins, spacings, formulation, mask, ::Val{G},
                            ::Val{q}, ::Val{N})

The formulation's constraints ([`state_constraints_point`](@ref)) at every owned
point into `diag` (`DIAG_HAM`, `DIAG_MOM`, `DIAG_GAM`, `DIAG_TRAT`, `DIAG_DETGT`,
and Z4c's `Θ` into `DIAG_THETA`), with `DIAG_MASK` set to `1` where the mask
counts the point; zeros elsewhere.
"""
@kernel function bssn_constraint_kernel!(diag, @Const(work), @Const(origins),
                                         @Const(spacings), form, mask, ::Val{G},
                                         ::Val{q}, ::Val{N}) where {G,q,N}
    I = @index(Global, NTuple)
    b = I[4]
    T = eltype(diag)
    i1, i2, i3 = I[1], I[2], I[3]
    if is_counted(mask, point_position(origins, spacings, b, I))
        st, sv, _ = work_strides(work)
        var = work_offset(work, I, Val(G))
        u, d1, d2 = load_point(T, work, var, st, sv, inv(spacings[b]), Val(q), Val(N))
        c = state_constraints_point(form, T, u, d1, d2)
        diag[i1, i2, i3, DIAG_HAM, b] = c.H
        diag[i1, i2, i3, DIAG_MOM, b] = c.M[1]
        diag[i1, i2, i3, DIAG_MOM + 1, b] = c.M[2]
        diag[i1, i2, i3, DIAG_MOM + 2, b] = c.M[3]
        diag[i1, i2, i3, DIAG_GAM, b] = c.cXt[1]
        diag[i1, i2, i3, DIAG_GAM + 1, b] = c.cXt[2]
        diag[i1, i2, i3, DIAG_GAM + 2, b] = c.cXt[3]
        diag[i1, i2, i3, DIAG_TRAT, b] = c.trAt
        diag[i1, i2, i3, DIAG_DETGT, b] = c.detgt
        diag[i1, i2, i3, DIAG_THETA, b] = c.Θ
        diag[i1, i2, i3, DIAG_MASK, b] = one(T)
    else
        for v in DIAG_HAM:DIAG_MASK
            diag[i1, i2, i3, v, b] = zero(T)
        end
        diag[i1, i2, i3, DIAG_THETA, b] = zero(T)
    end
end

"""
    bssn_error_kernel!(diag, work, origins, spacings, formulation, bg, gauge, t, mask,
                       ::Val{G}, ::Val{N})

The error against the background's exact state at time `t`, at every owned
point the mask counts: `DIAG_ERR` the Euclidean magnitude over the `N`
variables, `DIAG_ERR_ALPHA` that of the lapse alone. Zero elsewhere.
"""
@kernel function bssn_error_kernel!(diag, @Const(work), @Const(origins), @Const(spacings),
                                    form, bg, gauge, t, mask, ::Val{G},
                                    ::Val{N}) where {G,N}
    I = @index(Global, NTuple)
    b = I[4]
    T = eltype(diag)
    i1, i2, i3 = I[1], I[2], I[3]
    x = point_position(origins, spacings, b, I)
    if is_counted(mask, x)
        ue = exact_state(form, bg, gauge, t, x)
        s = zero(T)
        for v in 1:N
            δ = work[i1 + G[1], i2 + G[2], i3 + G[3], v, b] - ue[v]
            s += δ * δ
        end
        diag[i1, i2, i3, DIAG_ERR, b] = sqrt(s)
        diag[i1, i2, i3, DIAG_ERR_ALPHA, b] =
            abs(work[i1 + G[1], i2 + G[2], i3 + G[3], IALPHA, b] - ue[IALPHA])
    else
        diag[i1, i2, i3, DIAG_ERR, b] = zero(T)
        diag[i1, i2, i3, DIAG_ERR_ALPHA, b] = zero(T)
    end
end

"""
    bssn_constraints!(p::BSSNProblem, u, t; mask = case_mask(p.case))

Evaluate the constraints of the state `u` at time `t` into `p.diag`: scatter,
fill the ghosts with this `t`'s hook, launch [`bssn_constraint_kernel!`](@ref).
[`constraint_norms`](@ref) turns the field into numbers.
"""
function bssn_constraints!(p::BSSNProblem{T}, u, t; mask=case_mask(p.case)) where {T}
    prepare!(p, u, T(t))
    map_blocks!(bssn_constraint_kernel!, p.U, p.diag.work, p.U.work, p.origins,
                p.spacings, p.case.formulation, mask, p.valG, p.valq, p.valN)
    return p
end

"""
    bssn_error!(p::BSSNProblem, u, t; mask = case_mask(p.case))

Evaluate the error of `u` against the case's exact state at time `t` into
`p.diag` (it reads the working array, so it scatters `u` and fills it, which
gives every copy of a shared point its primary's value and a prescribed wall
the hook's: TreeAMR 0.3's closed blocks). [`error_norms`](@ref) turns it into
numbers.
"""
function bssn_error!(p::BSSNProblem{T}, u, t; mask=case_mask(p.case)) where {T}
    prepare!(p, u, T(t))
    map_blocks!(bssn_error_kernel!, p.U, p.diag.work, p.U.work, p.origins, p.spacings,
                p.case.formulation, p.case.background, p.case.gauge, T(t), mask, p.valG,
                p.valN)
    return p
end

# The per-block weight of a norm: the cell volume `h³` (`:volume`), or one per
# point (`:points`); `at_level` keeps the blocks of that level only.
function _norm_weight(::Type{T}, forest, weighting::Symbol, lev) where {T}
    weighting in (:volume, :points) || throw(ArgumentError(
        "a norm is weighted by :volume (each point by its cell volume h³) or " *
        "by :points (each point by one), got :$weighting"))
    keep(k) = lev === nothing || level(k) == lev
    return weighting === :volume ?
           (k -> keep(k) ? spacing(T, forest, k)^3 : zero(T)) :
           (k -> keep(k) ? one(T) : zero(T))
end

"""
    counted_volume(p::BSSNProblem; weighting = :volume, at_level = nothing) -> T

The volume (or the number, `weighting = :points`) of the points the last
monitor's mask counted, from `DIAG_MASK`: the denominator of every masked norm.
The mask slot is written by [`bssn_constraints!`](@ref).
"""
counted_volume(p::BSSNProblem{T}; weighting::Symbol=:volume, at_level=nothing) where {T} =
    mesh_mapreduce(identity, +, zero(T), p.diag; vars=DIAG_MASK,
                   weight=_norm_weight(T, p.U.forest, weighting, at_level), primaries=true)

"""
    masked_norms(p::BSSNProblem, v; weighting = :volume, at_level = nothing,
                 volume) -> (l2, linf)

The L2 (normalized by the counted volume) and L∞ norms of `diag` variable `v`
over the points the mask counted — TreeAMR's `mesh_mapreduce`, so they do not
depend on the thread count. A `NaN` propagates.
"""
function masked_norms(p::BSSNProblem{T}, v::Integer; weighting::Symbol=:volume,
                      at_level=nothing,
                      volume=counted_volume(p; weighting=weighting,
                                            at_level=at_level)) where {T}
    weight = _norm_weight(T, p.U.forest, weighting, at_level)
    # Each point once in the sum, at its primary copy (TreeAMR 0.3); the
    # maximum over every copy, which is the same.
    num = mesh_mapreduce(x -> x * x, +, zero(T), p.diag; vars=v, weight=weight,
                         primaries=true)
    linf = at_level === nothing ?
           mesh_mapreduce(abs, max, zero(T), p.diag; vars=v, primaries=false) :
           mesh_mapreduce(abs, max, zero(T), p.diag; vars=v,
                          weight=_norm_weight(T, p.U.forest, :points, at_level),
                          primaries=false)
    l2 = iszero(volume) ? zero(T) : sqrt(num / volume)
    return (l2=l2, linf=linf)
end

"""
    constraint_norms(p::BSSNProblem; weighting = :volume, at_level = nothing)

The norms of the constraints currently in `p.diag`: `ham_l2`, `ham_linf`,
`theta_l2`, `theta_linf` (Z4c's `Θ`; zero for BSSN), and per component
`mom_l2`, `mom_linf`, `gam_l2`, `gam_linf`.
"""
function constraint_norms(p::BSSNProblem{T}; weighting::Symbol=:volume,
                          at_level=nothing) where {T}
    volume = counted_volume(p; weighting=weighting, at_level=at_level)
    nrm(v) = masked_norms(p, v; weighting=weighting, at_level=at_level, volume=volume)
    ham = nrm(DIAG_HAM)
    mom = ntuple(i -> nrm(DIAG_MOM + i - 1), Val(3))
    gam = ntuple(i -> nrm(DIAG_GAM + i - 1), Val(3))
    θ = nrm(DIAG_THETA)
    return (ham_l2=ham.l2, ham_linf=ham.linf, theta_l2=θ.l2, theta_linf=θ.linf,
            mom_l2=SVector{3,T}(ntuple(i -> mom[i].l2, Val(3))),
            mom_linf=SVector{3,T}(ntuple(i -> mom[i].linf, Val(3))),
            gam_l2=SVector{3,T}(ntuple(i -> gam[i].l2, Val(3))),
            gam_linf=SVector{3,T}(ntuple(i -> gam[i].linf, Val(3))))
end

"""
    level_constraint_norms(p::BSSNProblem; weighting = :points) -> Vector

[`constraint_norms`](@ref) once per refinement level, coarsest first, each with
its `level` and its counted `points`.
"""
function level_constraint_norms(p::BSSNProblem{T}; weighting::Symbol=:points) where {T}
    levels = sort!(unique(level.(p.U.forest.leaves)))
    return map(levels) do ℓ
        n = counted_volume(p; weighting=:points, at_level=ℓ)
        (; level=ℓ, points=n, constraint_norms(p; weighting=weighting, at_level=ℓ)...)
    end
end

"""
    error_norms(p::BSSNProblem; volume) -> (; err_l2, err_linf, alpha_l2, alpha_linf)

The norms of the error currently in `p.diag`, over the points the mask counted.
The counted volume is the error mask's: [`bssn_error!`](@ref) and
[`bssn_constraints!`](@ref) must have been given the same mask, which their
defaults are.
"""
function error_norms(p::BSSNProblem{T}; volume=counted_volume(p)) where {T}
    e = masked_norms(p, DIAG_ERR; volume=volume)
    a = masked_norms(p, DIAG_ERR_ALPHA; volume=volume)
    return (err_l2=e.l2, err_linf=e.linf, alpha_l2=a.l2, alpha_linf=a.linf)
end
