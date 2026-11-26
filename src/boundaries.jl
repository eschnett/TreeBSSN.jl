# The outer boundary, and how the variables behave at a mirror and across a
# rotating seam.
#
# The outer boundary is Dirichlet: the ghosts outside an outer face are the
# background's exact state at the current time. That is exact for every case
# here as long as the evolved solution *is* the background near the boundary —
# true for the stationary exterior of a Kerr-Schild hole in this gauge, up to
# the gauge transient the smoothed interior sends out at the lapse's speed
# `√(2α)`. A radiative condition is future work (`PLAN.md`).

"""
    dirichlet(case, t) -> CellBoundary or nothing

The physical-boundary hook at time `t`: the background's BSSN state at every
outward ghost point, or `nothing` when every face is periodic, reflecting or
a seam. The outer wall plane is an own point of its blocks (TreeAMR 0.3,
closed blocks) and is evolved, on both sides of the box (TreeAMR's default
`wall = :evolved`), as the low wall was before 0.3, where the high one was a
ghost plane the hook wrote. Prescribing it too (`wall = :prescribed`) gave
smaller errors on the Kerr-Schild box but a convergence rate of 3.52 against
the asserted 3.7 at `N = 8, 12, 16`, the exact plane moving the boundary
layer one point in; evolved, the rate is 3.70 (`HISTORY.md`). Built at each call with that call's `t`, inside the right-hand side, at a
regrid and at the initial-data cycle.
"""
function dirichlet(case::BSSNCase{T}, t) where {T}
    has_outer_face(case) || return nothing
    bg = case.background
    gauge = case.gauge
    tt = T(t)
    f = case.formulation
    return CellBoundary(AllVariables((x, δ) -> Tuple(exact_state(f, bg, gauge, tt, x))))
end

"""
    has_outer_face(case) -> Bool

Whether any face of the case's box is an outer face — neither periodic nor
reflecting nor on a seam — and so needs [`dirichlet`](@ref)'s hook. A seam's
two low faces are glued to each other, and its high faces are outer.
"""
has_outer_face(case::BSSNCase) =
    any(d -> !case.periodic[d] && !all(case.reflecting[d]), 1:3)

# --- the variables' tensor types ------------------------------------------------------
#
# What a variable is under a reflection or a rotation: a scalar (`φ` or `χ`,
# `K` or `K̂`, `α`, `A`, Z4c's `Θ`), a component `i` of a vector (`Γ̃^i`, `β^i`, `B^i`), or a component
# `(i, j)` of a symmetric tensor (`γ̃_ij`, `Ã_ij`). Under an orthogonal map a
# contravariant and a covariant index transform alike, so that is all there is
# to know.

function _variable_indices(v::Integer)
    1 ≤ v ≤ NV + 1 || throw(ArgumentError("there is no variable $v of $(NV + 1)"))
    (v == IPHI || v == ITRK || v == IALPHA || v == IA || v == ITHETA) && return ()
    for (o, n) in ((OGT, 6), (OAT, 6))
        if o < v ≤ o + n
            s = v - o
            for i in 1:3, j in i:3
                sym_index(i, j) == s && return (i, j)
            end
        end
    end
    for o in (OXT, OBETA, OB)
        o < v ≤ o + 3 && return (v - o,)
    end
    error("unreachable")
end

# The variable with the indices `idx` in the block whose first component is
# that of variable `v`.
function _variable_with(v::Integer, idx::Tuple)
    isempty(idx) && return Int(v)
    if length(idx) == 2
        o = OGT < v ≤ OGT + 6 ? OGT : OAT
        return o + sym_index(idx...)
    end
    o = OXT < v ≤ OXT + 3 ? OXT : OBETA < v ≤ OBETA + 3 ? OBETA : OB
    return o + idx[1]
end

_reflects(forest) = any(r -> r[1] || r[2], forest.reflecting)

"""
    state_parity(forest, nvars = 25) -> Vector or nothing

The parities of the `nvars` variables (25 for BSSN, 26 for Z4c) under TreeAMR's mirrors, the `parity` keyword
of a `FieldSet` over `forest`: a component is `OddParity` across the plane
`x^d = 0` exactly when the index `d` occurs an odd number of times in it, so
`β^x` and `γ̃_xy` are odd in `x`, and the scalars and `γ̃_xx` even everywhere.
`nothing` over a forest without a reflecting face.
"""
function state_parity(forest, nvars::Integer=NV)
    _reflects(forest) || return nothing
    return [ntuple(d -> isodd(count(==(d), _variable_indices(v))) ? OddParity :
                        EvenParity, Val(3)) for v in 1:nvars]
end

"""
    even_parity(forest, nvars) -> Vector or nothing

`EvenParity` for every variable, or `nothing` over a forest without a
reflecting face: the declaration TreeAMR requires of a `G = 0` field set,
which is never mirrored.
"""
even_parity(forest, nvars::Integer) =
    _reflects(forest) ? fill(ntuple(_ -> EvenParity, Val(3)), Int(nvars)) : nothing

"""
    state_rotation(forest, nvars = 25) -> Vector{Int} or nothing

How the `nvars` variables turn under the quarter turn of TreeAMR's rotating seam,
the `rotation` keyword of a `FieldSet` over `forest`: variable `v` at `Rp` is
`sign(r[v])` times variable `abs(r[v])` at `p`. The turn `R` takes `e_{d1}` to
`e_{d2}` and `e_{d2}` to `−e_{d1}`, and a tensor turns index by index: the
index `d1` of the turned tensor is minus the index `d2` of the original, `d2`
is plus `d1`. With the seam `(1, 2)`, `β^x` turns into `−β^y`, `β^y` into
`β^x`, `γ̃_xx` and `γ̃_yy` into each other and `γ̃_xy` into `−γ̃_xy`. `nothing`
over a forest without a seam.
"""
function state_rotation(forest, nvars::Integer=NV)
    seam = seam_dims(forest)
    seam === nothing && return nothing
    d1, d2 = seam
    turn(a) = a == d1 ? (d2, -1) : a == d2 ? (d1, 1) : (a, 1)
    return map(1:nvars) do v
        idx = _variable_indices(v)
        turned = map(turn, idx)
        sgn = prod(last, turned; init=1)
        return sgn * _variable_with(v, map(first, turned))
    end
end

"""
    identity_rotation(forest, nvars) -> Vector{Int} or nothing

Every variable turning into itself, or `nothing` over a forest without a seam:
what TreeAMR requires of a `G = 0` field set over a rotating forest.
"""
identity_rotation(forest, nvars::Integer) =
    seam_dims(forest) === nothing ? nothing : collect(1:Int(nvars))
