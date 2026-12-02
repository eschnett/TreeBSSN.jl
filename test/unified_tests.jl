# Every stored state is unified (TreeAMR 0.3.3, `docs/src/unified.md`): every
# copy of a shared point holds the value `unify!` gives it, bit for bit. The
# failure this guards is a copy that drifts: the integrator moves each copy
# with its own block's right-hand side, and without `unify!` at the end of the
# right-hand side and of the limiter the copies part — by the coarse grid's
# truncation error at a coarse-fine face, and in the last bit across the
# rotating seam — which every read of `u` (a norm, an output, a limiter) sees.

using Random: Xoshiro

# Noisy data on `forest`, unified, and an integrator stepped `nsteps` times:
# whether the state was unified after every step.
function unified_steps(::Type{T}, case, forest; nsteps=3) where {T}
    U, p, u = bssn_setup(T, case, forest)
    add_noise!(U, Xoshiro(7); amplitude=1e-4)
    gather!(u, U)
    unify!(u, U, p.schedule)
    bssn_limiter!(u, nothing, p, zero(T))
    ok = isunified(u, U, p.schedule)
    integ = bssn_integrator(p, u, (zero(T), nsteps * bssn_dt(p)); dt=bssn_dt(p))
    for _ in 1:nsteps
        TreeBSSN.IRK.step!(integ)
        ok &= isunified(integ.u, U, p.schedule)
    end
    return ok, U, p, integ.u
end

@testset "Every state the integrator forms is unified, on every kind of face" begin
    T = Float64
    meshes = (
        # same-level faces and the periodic wrap, where a point's copies sit at
        # different positions and the noise drawn from them differs
        "periodic" => (minkowski_case(T; L=1, ε_KO=T(1) / T(5)), c -> bssn_forest(T, c; N=8, roots=2)),
        # coarse-fine faces and the evolved Dirichlet walls
        "refined box" => (ks_box_case(T), c -> bssn_forest(T, c; N=8, roots=2, refined=true)),
        # the rotating seam, the mirror at z = 0 and nested levels
        "rotating octant" => (hole_case(T; M=1, a=T(4) / T(5), halfwidth=4, octant=:rotating, chunk=1),
                              c -> hole_forest(T, c; N=8, roots=2, radii=[2])),
        # three mirrors
        "reflecting octant" => (hole_case(T; M=1, halfwidth=4, octant=:reflecting, chunk=1),
                                c -> bssn_forest(T, c; N=8, roots=2)),
        # Z4c's 26 variables on the rotating octant
        "Z4c rotating octant" => (hole_case(T; M=1, a=T(4) / T(5), halfwidth=4, octant=:rotating,
                                            chunk=1, formulation=Z4c()),
                                  c -> hole_forest(T, c; N=8, roots=2, radii=[2])),
    )
    for (name, (case, mkforest)) in meshes
        ok, _, _, _ = unified_steps(T, case, mkforest(case))
        @test ok
    end
end

@testset "Without unify! a right-hand side parts the copies at a coarse-fine face" begin
    # The check above is not vacuous: the kernel alone gives a shared point's
    # copies different right-hand sides on this mesh.
    T = Float64
    case = ks_box_case(T)
    U, p, u = bssn_setup(T, case, bssn_forest(T, case; N=8, roots=2, refined=true))
    du = similar(u)
    TreeBSSN.prepare!(p, u, zero(T))
    map_blocks!(TreeBSSN.bssn_rhs_kernel!, p.U, statearray(du, p.U), p.U.work, p.spacings,
                p.case.gauge, p.case.formulation, p.case.ε_KO, p.valG, p.valq, p.valdiss,
                p.valsimd, p.valN)
    @test unified_deviation(du, U, p.schedule) > 0
    @test !isunified(du, U, p.schedule)
    unify!(du, U, p.schedule)
    @test isunified(du, U, p.schedule)
end
