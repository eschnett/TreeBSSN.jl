# TreeBSSN.jl

`TreeBSSN` solves the vacuum Einstein equations in the **BSSN** formulation
with **moving-puncture** gauge conditions on
[TreeAMR](https://github.com/eschnett/TreeAMR.jl)'s octree of uniform
blocks. It exists to compare, quantitatively, with
[TreeGeneralizedHarmonic](https://github.com/eschnett/TreeGeneralizedHarmonic.jl)
("TreeGH"): the same mesh, the same initial data, the same diagnostics, and a
different way of living with the singularity.

- **The equations** are McLachlan's `ML_BSSN` (φ method), read off
  `McLachlan_BSSN.m`, or Z4c (Hilditch et al. 2013, as SpacetimeX's `Z4c`
  thorn writes it), whose `Θ` damps the constraints. A case chooses with
  `formulation = BSSN()` or `Z4c()`.
- **The gauge** is the variant in which a Kerr-Schild hole is stationary:
  - 1+log slicing with its time derivative `A` evolved;
  - the Γ-driver shift with `B^i`;
  - both fully advected, with McLachlan's `fixAdvectionTerms`.
- **Discretization:**
  - fourth-order centered finite differences, with upwinded advection;
  - Kreiss–Oliger dissipation of order six;
  - RK4 at `dt = 0.4 h`;
  - prolongation of order `q + 2`.
- **The singularity** is handled as moving punctures handle it:
  - the initial data are smoothed inside the hole (Cactus's `Exact`
    thorn's "parabolic" Kerr-Schild);
  - the limiter enforces `det γ̃ = 1` and `tr Ã = 0` and caps the
    variables, with a lapse floor of `10⁻³`;
  - dissipation does the rest.

  There is no excision and no interior treatment.

Every driver takes the floating-point type as a leading positional argument
and the KernelAbstractions `backend` as a keyword. `Float32` and MultiFloats'
`Float32x2` are tested.

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

```bash
TREEBSSN_TEST_TIER=gate julia --project=. -e 'using Pkg; Pkg.test(; julia_args = ["--threads=4"])'
```

The first runs the quick tier on three cores; the second the gate tier on
four threads (TreeAMR's `TESTING.md` has the tiers, `CODE.md` "Tests" what is
in each).

```bash
julia --project=test -t 8 test/hole_runs.jl a=4/5 t_end=128
```

The last command is `ks-mclachlan.par`'s spinning hole (`M = 1`, `a = 0.8`)
on the rotating octant `[0, 128]³`:
- six nested cubes from `h = 1` down to `h = 1/32` on `[0, 4]³`;
- a CSV of the record and a SimWatch status file in `output/<name>/`.

**Status (2026-10-09).** The system is implemented and validated:
- **Pointwise:** stationary Kerr-Schild, plain or smoothed, is a fixed point
  of all 25 equations to roundoff. The field equations reproduce `∂ₜ` of a
  boosted, rotated spinning hole to roundoff.
- **On the mesh:** the Kerr-Schild exterior converges at **3.96** (uniform)
  and **3.97** (across a coarse–fine face). The octants are the full box
  to roundoff. Runs are bit-identical across thread counts.
- **A spinning hole** (`a = 0.8`) on the rotating octant runs to `t = 40 M`
  at `h = 1/16` with the constraints decreasing, and its horizon's mass and
  spin stay at Kerr's to `10⁻³`.

See [CODE.md](CODE.md) for the design and the measured numbers,
[PLAN.md](PLAN.md) for what is next, and [CLAUDE.md](CLAUDE.md) for the
mechanics.
