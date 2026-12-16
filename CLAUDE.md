# Working notes for Claude in TreeBSSN.jl

Read `CODE.md` first: it is the design document and holds every measured
number. This file is only about mechanics.

**Contents**

- [What this package is](#what-this-package-is)
- [Commands](#commands)
- [Things that will bite](#things-that-will-bite)
- [Conventions](#conventions)
- [Repository facts](#repository-facts)

## What this package is

BSSN with moving punctures on TreeAMR, for quantitative comparison with
TreeGeneralizedHarmonic (`../TreeGeneralizedHarmonic`, "TreeGH").

It started as a slimmed-down copy of TreeGH (`origin/main` 9ab2178). Several
pieces came over unchanged or nearly so:
- the precision and device helpers;
- the SIMD lanes;
- the stencils;
- the kernel's addressing (`work_strides`, `axis_stencil`,
  `mixed_stencil`);
- the forests;
- the parities and the rotating seam;
- the integrator's partition;
- the masked norms;
- the horizon finder;
- SimWatch.

Everything about TreeGH's interior was left behind: the damping layer, the
range projection, the tracked geometry and the fitted target. **Do not
bring any of it back.** Here the singularity is handled the moving-puncture
way: smoothed initial data, the limiter's caps and Kreiss–Oliger
dissipation.

There are two formulations, `BSSN()` and `Z4c()`, selected per case. They
share the variable layout: Z4c reinterprets slot 1 as `χ` and slot 8 as `K̂`,
and appends `Θ` as slot 26. The kernels take the variable count as a
`Val{N}`, so a new per-point loop over the variables must use the generated
helpers in `evolution.jl` and `stepping.jl`, not `@ntuple 25`. Z4c's source of
truth is `~/Cactus/arrangements/SpacetimeX/Z4c/src/z4c_vars.hxx` and Hilditch
et al., PRD 88, 084057 (2013), eqs. (1)–(16).

The source of truth for the BSSN equations is McLachlan:
- `~/Cactus/repos/mclachlan/m/McLachlan_BSSN.m`, the generator;
- `~/Cactus/arrangements/McLachlan/ML_BSSN/src`, the generated code;
- `~/Cactus/arrangements/EinsteinInitialData/Exact/src/metrics/Kerr_KerrSchild.F`,
  the smoothed hole.

## Commands

The tests run in tiers, each within a budget, by the rules of TreeAMR's
[`TESTING.md`](https://github.com/eschnett/TreeAMR.jl/blob/main/TESTING.md)
(`~/src/jl/TreeAMR/TESTING.md`), which hold for every Tree* repository;
`CODE.md`, "Tests", says what is in which tier here and how long each run
takes.
- The tier variable is `TREEBSSN_TEST_TIER`: `quick` unless set, `gate`,
  `full`.
- A run sizes itself by its core budget (`TREE_TEST_CORES`, three unless
  set), never by the machine.
- It takes the machine-wide test lock (`~/.julia/tree-tests.lock`), and
  waits for it while another run holds it.
- The layout over processes, the tiers and the lock are TreeAMR's shared
  test code, `test/shared/TreeTests.jl`, which `runtests.jl` includes from
  the TreeAMR it tests against (`test/Project.toml` requires 0.4).

**Before opening a pull request, run the local run**: the quick tier, in
processes of one thread, then the thread-independence test, whose
subprocess counts against the budget (budget 5 min):

```bash
JULIA_NUM_PRECOMPILE_TASKS=3 julia --project=. -e 'using Pkg; Pkg.test()'
```

One file or several, after the helpers (`test/helpers/`), in one process:

```bash
julia --project=test test/runtests.jl evolution_tests
```

A tier other than the quick one, or the suite on threads:

```bash
TREEBSSN_TEST_TIER=gate julia --project=. -e 'using Pkg; Pkg.test(; julia_args = ["--threads=4"])'
```

`Pkg.test` does not inherit `-t`; the thread-independence test spawns its
own subprocess at another count either way.

`kerr_puncture_tests.jl` needs ThreePunctures, which is unregistered and
cannot be a test dependency: the runner skips it, by name, where
ThreePunctures is not in the environment (`OPTIONAL_PACKAGES` in
`test/test_groups.jl`).

**Before a merge, the gate**: the gate tier on a cluster, on the pull
request's head commit, as `jobs/gate.toml` (one CPU node: bounds-checked at
one thread, and on four threads). There is no MPI test and no device test
in the suite, so there is no MPI run and no `jobs/gate-gpu.toml`.
`ci/gate.sh` finds TreeAMR's script in the test environment, which must be
instantiated, and runs it on this repository: it snapshots the commit,
submits the spec and reports. With `--post` it sets the commit status
`gate`, which a session may do on the head commit of a pull request it
opened and nowhere else. `TESTING.md` is the standing answer for these
jobs:

```bash
ci/gate.sh submit --site trillium --post
```

```bash
ci/gate.sh collect --site trillium --post
```

To cancel a gate job use `simlaunch cancel`, never `scancel`.

**CI** (`.github/workflows/CI.yml`): a pull request and a push to `main` run
the quick tier on Linux, bounds checks forced, in two jobs (`--plain`, the
files that start no subprocess, and `--subprocesses`, the
thread-independence test), each within ten minutes. The gate tier runs on a
schedule, daily at 08:00 UTC when `main` changed and every Monday: Linux at
one and four threads, macOS, and coverage on a Linux cell without forced
bounds checks. Markdown-only changes and tags run nothing.

```bash
julia --project=test -t 8 test/hole_runs.jl key=value ...
```

`test/hole_runs.jl` is the long-run script (see its header for the keys).
It writes `record.csv` and `simwatch.toml` into `output/<name>/`, which is
gitignored. **Every long run uses SimWatch** (Erik's request, 2026-10-09):
run it through `hole_runs.jl` or give it a `SimWatchWriter` of its own.

## Things that will bite

- **The pointwise algebra must stay generic over `SIMD.Vec`.**
  - `Vec` is not a `Number`. No `StaticArrays` arithmetic between a scalar
    and an array, no rationals (`T(1)/T(3)`, never `1//3 * x`), no `cbrt`
    (`_cbrt`), and no value branches (`_select`).
  - The index macros `@t3`, `@s3` and `@Σ3` (`pointwise.jl`) write the
    tensor algebra out with literal indices and fold `sym_index` at parse
    time. Use them, not closures.
- **`bssn_from_metric` inverts a 4×4.** It runs for initial data, Dirichlet
  ghosts and the error reference, never on lanes.
- **The smoothed Kerr-Schild data have a kink on the ring.**
  - The polynomial is in `r²`, and `r²` is Lipschitz but not differentiable
    on the ring `x² + y² = a², z = 0`.
  - AD derivatives there are NaN; a test must not sample exactly on the
    ring.
  - This is the `Exact` thorn's model, kept for comparability.
- **The lapse floor matters.** The gauge's `A` equation divides by `f αⁿ`,
  and a spinning hole's lapse collapses exponentially at the center.
  - With McLachlan's floor of `10⁻⁸` the run blows up at the origin near
    `t ≈ 7.7 M` (h = 1/16).
  - `hole_case` defaults to `α_min = 10⁻³`; `CODE.md`, "The lapse's floor",
    has the measurements.
- **The Hamiltonian constraint converges at about 2.7 after an evolution
  in a Dirichlet box.** Exact ghosts next to evolved points make a layer.
  On exact data it converges at 4. Do not "fix" the order test by
  loosening it.
- **Every stored state is unified** (TreeAMR's rule, Erik, 2026-12-01;
  `~/src/jl/TreeAMR/docs/src/unified.md`). Every copy of a shared point
  holds the value `unify!` gives it, bit for bit.
  - `bssn_rhs!` and `bssn_limiter!` end with `unify!`; a new writer of the
    state (initial data after `gather!`, noise, a regrid) unifies after it.
  - Do not settle a state before reading it: there is no `settle!` any
    more. `isunified` checks the rule with zero tolerance
    (`unified_tests.jl`), and the record's `unif_dev` must stay 0.
- **Every hook depends on time.** `dirichlet(case, t)` is built at each call
  with that call's `t`.
- **Every kernel is device code, on the CPU too** (KernelAbstractions
  0.10's CPU backend is PoCL; TreeAMR's `docs/src/migration04.md`). Every
  function a kernel calls, the coordinate callbacks and the Dirichlet hook
  included, must compile for a device:
  - no reduction over a range (`sum(f, 1:3)`), no capture of a non-bits
    value (an array, a `Symbol`, a type held in a variable), no
    allocation, no C library, no `Threads.threadid()`;
  - on SIMD lanes, no math function of a whole `Vec` that LLVM lowers to an
    OpenCL builtin: PoCL resolves `exp(double)` but not `exp(double4)`.
    Take it lane by lane, as `_exp` and `_abs` do (`lanes.jl`). Load and
    store a `Vec` whole (`_vload`, `_vstore`): element by element, the
    lanes' kernel took 35–90 s to compile;
  - a kernel's `exp` is PoCL's, not Julia's, so a kernel and the same
    expression on the host agree to rounding, not bit for bit.
- **Kernel rules (TreeGH's):**
  - no `return` in a kernel body;
  - `isbits` arguments only;
  - `Val`s built once per problem;
  - threading only through TreeAMR's `map_blocks!` and `mesh_mapreduce`;
  - results bit-identical across thread counts (`threading_tests.jl`).

## Conventions

- `T` is the leading positional argument and `backend` a keyword. There are
  no decimal literals where `T` is in play; write `T(1) / T(5)`.
- The tests:
  - each testset name is a claim;
  - each file opens with a comment naming the failure it guards;
  - comparisons between two spellings are to roundoff, never `isequal`.
- `CODE.md` holds the design and every measured number, beside its
  prediction. `PLAN.md` holds what is next. Both open with a table of
  contents.
- Commits follow TreeAMR's style: an imperative subject, and a prose body
  with the measured numbers. Work on a `claude/<slug>` branch; never push,
  open a PR or merge without being asked.
- `TODO.md` is Erik's: gitignored, never modified.

## Repository facts

- Julia ≥ 1.13, the only version tested (Erik, 2026-10-16: supporting
  older versions slows development and is not useful at the moment).
  TreeAMR 0.4 from General, with KernelAbstractions 0.10 (0.4: the CPU
  runs a kernel as device code, through PoCL; 0.3: closed blocks; 0.3.3:
  `isunified` and the unified-state rule) — before it 0.2
  (the rotating seam came in 0.1.7; 0.2 moved the checkpoints
  out into the companion package TreeIOHDF5, which this package will need
  only once it checkpoints; the HDF5 dependency that loaded TreeAMR's old
  extension is gone). SpacetimeMetrics, IMEXRungeKutta,
  ApparentHorizonFinder and KorzynskiSpin come from GitHub `main` through
  `[sources]`.
- No `Manifest.toml` is tracked.
- CI runs TreeAMR's `TESTING.md` runs (2026-12): the quick tier on a pull
  request and on `main`, the gate tier on a daily schedule, Julia `"1.13"`
  ("Commands").
