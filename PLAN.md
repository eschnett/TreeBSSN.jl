# TreeBSSN: the plan

**Contents**

- [Goal](#goal)
- [Decisions](#decisions)
- [Steps](#steps)
- [Future work](#future-work)

## Goal

BSSN with moving punctures on TreeAMR, for quantitative comparison with
TreeGeneralizedHarmonic (TreeGH) on the same mesh, the same data and the same
diagnostics. The puncture approach replaces TreeGH's singularity treatment
(damping layer, range projection, tracked geometry, fitted target) with three
things:
- smoothed initial data inside the hole;
- caps on the evolved variables;
- Kreiss–Oliger dissipation.

## Decisions

Made with Erik, 2026-10-09:

- **One gauge.** McLachlan's `evolveA = evolveB = 1`,
  `advectLapse = advectShift = 1`, `fixAdvectionTerms = 1`: the variant under
  which Kerr-Schild is stationary in the continuum. Only the coefficients
  `f, n, α_driver, C, η` were parameters.
  - Since then, to locate the growing mode: the advection switches (2026-10-10),
    and `evolve_A = evolve_B = false` (2026-10-11), Hilditch et al.'s gauge
    with an explicit, frozen Kerr-Schild source (`CODE.md`, "The gauge,
    derived").
  - Next measurement: the comparison run with `evolve_A=0 evolve_B=0`, in
    both formulations. In the continuum it is the `α_driver = 0` run; only
    the discrete drift of the hidden source differs.
- **The smoothed hole lives here.** It is the `Exact` thorn's
  `Kerr/Kerr-Schild`, `parabolic = yes`, `power = 8`.
- **Dirichlet outer boundaries** from the analytic background. Radiative
  boundaries are future work.
- **The comparison run.** The rotating octant `[0, 128]³` with nested cubes of
  radii 128/64/32/16/8/4, `h = 1` on the outermost and `h = 1/32` on `[0, 4]³`,
  evolved to `t = 128 M`.
- **What not to expect:**
  - BSSN does not damp the Hamiltonian constraint;
  - the gauge's speeds are superluminal, so the lapse drifts outside the
    horizon too.

## Steps

1. **Scaffold** — done 2026-10-09. The project, the module, the
   infrastructure copied from TreeGH, and CI.
2. **Stencils** — done. The upwind split, McLachlan's at `q = 4`, exact in
   rationals for `q ∈ {2, 4, 6, 8}`.
3. **Pointwise algebra and data** — done. `SmoothedKerrSchild`, ADM→BSSN, the
   right-hand side, the constraints and the enforcement, validated against
   automatic differentiation (`pointwise_tests.jl`).
4. **Mesh kernel and driver** — done:
   - `BSSNProblem`, the kernel on SIMD lanes, Dirichlet ghosts, the limiter
     and `evolve!`;
   - the horizon finder;
   - convergence at order 4, the octants equal to the box, Float32 and
     Float32x2, and thread independence.
5. **The hole** — under way:
   - the small hole (`h = 1/16`) is stable once the lapse has a floor
     (`CODE.md`, "The lapse's floor");
   - still to do: the comparison run above, and TreeGH on the same mesh.
     It needs a cluster: about `1.3·10⁷` points at the finest step, `10⁴`
     steps (`CODE.md`, "Cost").
6. **Polish** — README and the measured numbers.

## Future work

- **Z4c — done 2026-10-10** (`CODE.md`, "Z4c"). It was added because the
  comparison run found BSSN's growing mode (`CODE.md`, "The comparison with
  TreeGH"). Its own comparison run is the next measurement.
- **Radiative (NewRad) boundaries.**
  - TreeAMR's `CellBoundary` cannot read the interior.
  - A right-hand-side condition at the outer owned points (McLachlan's
    `NewRad`, `radpower = 2`) is the likely route.
- **Time subcycling.** McLachlan's Carpet steps each level at its own `dt`;
  TreeAMR advances the whole hierarchy at the finest. On the comparison
  mesh that is about 3× the work of a subcycled run.
- **The kernel on a GPU.** It runs, and computes the CPU's numbers to
  roundoff (`CODE.md`, "On a GPU"), at 6 ns a point on an H200. It loads
  every derivative before it computes, about 160 live values, which spills;
  TreeGH's streaming order (1.1 ns a point for GH) is the remedy.
- **The CPU kernel's cost under PoCL.** KernelAbstractions 0.10 (TreeAMR
  0.4) compiles the CPU kernel through PoCL. A smoke check on a loaded
  laptop gave the SIMD lanes 1.3× over the scalar kernel, against 1.8×
  under 0.9 (`CODE.md`, "The right-hand side"). Measure both kernels on
  one Symmetry node under 0.9 and 0.10, and drop the lanes if PoCL's own
  vectorization of the scalar kernel makes them redundant.
- **A device test in the suite.** `test/gpu_smoke.jl` prints the device's
  numbers beside the CPU's but asserts nothing, so no tier runs it, and the
  gate has no `jobs/gate-gpu.toml` (`CODE.md`, "Tests"). Its first two parts
  as a test file, on the CPU by default and on CUDA in `Float64` and
  `Float32` in the gate, would check every kernel on a device before a
  merge.
- **Adaptive regridding and checkpointing.** TreeGH's Löhner indicator,
  regrid branch and checkpoint/restart were not carried over; the comparison
  runs use fixed hierarchies.
- **The W conformal method**, and moving holes.
