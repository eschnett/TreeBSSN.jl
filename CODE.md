# TreeBSSN: design and measured results

**Contents**

- [What this is](#what-this-is)
- [The equations](#the-equations)
- [The gauge, derived](#the-gauge-derived)
- [Z4c](#z4c)
- [The smoothed hole](#the-smoothed-hole)
- [The puncture](#the-puncture)
- [Discretization](#discretization)
- [The limiter and the caps](#the-limiter-and-the-caps)
- [Boundaries and symmetries](#boundaries-and-symmetries)
- [The right-hand side](#the-right-hand-side)
- [Analysis](#analysis)
- [Measured results](#measured-results)
- [The lapse's floor](#the-lapses-floor)
- [Cost](#cost)
- [On a GPU](#on-a-gpu)
- [The comparison with TreeGH](#the-comparison-with-treegh)
- [Differences from McLachlan](#differences-from-mclachlan)
- [Tests](#tests)

## What this is

BSSN with moving punctures on TreeAMR, written to compare with
TreeGeneralizedHarmonic (TreeGH) on the same mesh, the same initial data and
the same diagnostics. The mesh side is TreeGH's, slimmed down:
- the vertex-centered field sets with `G = q/2 + 1`;
- the fixed nested hierarchies;
- the mirrors and the rotating seam;
- RK4 by block owner;
- the masked norms;
- the horizon finder.

The physics follows McLachlan's `ML_BSSN` as `ks-mclachlan.par` configures
it, read off `~/Cactus/repos/mclachlan/m/McLachlan_BSSN.m`.

## The equations

There are 25 variables (`pointwise.jl`, `NV`):

    φ = ln(γ)/12,  γ̃_ij = e^{−4φ}γ_ij,  K,  Ã_ij = e^{−4φ}(K_ij − ⅓γ_ij K),
    Γ̃^i,  α,  A,  β^i,  B^i.

`Adv[u] = β^k ∂_k u` (upwinded), and `Γ̃n^i = γ̃^{jk}Γ̃^i_jk` (McLachlan's
`Xtn`) is used wherever `Γ̃^i` is not differentiated. Without matter
(`EverythingFromBSSNCalc`):

    ∂ₜφ    = −⅙(αK − ∂_kβ^k) + Adv[φ]
    ∂ₜγ̃_ij = −2αÃ_ij + γ̃_ik∂_jβ^k + γ̃_jk∂_iβ^k − ⅔γ̃_ij∂_kβ^k + Adv[γ̃_ij]
    ∂ₜK    = dotK + Adv[K],
             dotK = −e^{−4φ}(γ̃^{ij}(∂_i∂_jα + 2∂_iφ∂_jα) − Γ̃n^i∂_iα) + α(Ã^i_jÃ^j_i + ⅓K²)
    ∂ₜÃ_ij = e^{−4φ}(S_ij − ⅓γ̃_ij γ̃^{kl}S_kl) + α(KÃ_ij − 2Ã_ikÃ^k_j)
             + Ã_ik∂_jβ^k + Ã_jk∂_iβ^k − ⅔Ã_ij∂_kβ^k + Adv[Ã_ij],
             S_ij = −(∂_i∂_jα − Γ̃^k_ij∂_kα) + 2(∂_iα∂_jφ + ∂_jα∂_iφ) + αR_ij
    ∂ₜΓ̃^i  = dotΓ̃^i + Adv[Γ̃^i],
             dotΓ̃^i = −2Ã^{ij}∂_jα + 2α(Γ̃^i_jkÃ^{jk} − ⅔γ̃^{ij}∂_jK + 6Ã^{ij}∂_jφ)
                      + γ̃^{jk}∂_j∂_kβ^i + ⅓γ̃^{ij}∂_j∂_kβ^k − Γ̃n^j∂_jβ^i + ⅔Γ̃n^i∂_jβ^j

`R_ij = R̃_ij + R^φ_ij` is McLachlan's `Rt` (which differentiates the evolved
`Γ̃^i`) plus `Rphi`.

**The gauge** is McLachlan's `evolveA = evolveB = 1`,
`advectLapse = advectShift = 1`, `fixAdvectionTerms = 1`, with
`f = 2, n = 1, α_driver = 1, C = 3/4, η = 1` (`BSSNGauge`):

    ∂ₜα   = −f αⁿ A + Adv[α]
    ∂ₜA   = dotK + Adv[K] − α_driver (A − Adv[α]/(f αⁿ))
    ∂ₜβ^i = C B^i + Adv[β^i]
    ∂ₜB^i = dotΓ̃^i + Adv[Γ̃^i] − η (B^i + Adv[β^i]/C)

The initial data are

    A   = (β·∂α − ∂ₜα)/(f αⁿ)
    B^i = (∂ₜβ^i − β·∂β^i)/C

(`bssn_from_metric`, all derivatives analytic). For a stationary solution
every right-hand side then vanishes: `dotK + Adv[K] = ∂ₜK = 0`, `A` equals
the value the damping drives it to, and `∂ₜα = 0`. This is why this gauge was
chosen. With McLachlan's `ks-mclachlan.par` as written (no advection,
`fixAdvectionTerms = 0`), `∂ₜA = dotK − A = −β·∂K − A ≠ 0`, and Kerr-Schild
drifts from the first step.

Stationarity holds in the continuum and outside the smoothed region only.
- **Inside `r < ε`** the data are not vacuum, so they evolve.
- **The gauge's characteristic speeds are superluminal** (`√(2α)` for the
  lapse), so that evolution reaches outside the horizon too. Lapse drift
  outside the horizon is expected.
- **BSSN does not damp the Hamiltonian constraint.**

**The constraints** (`bssn_constraints_point`, `ML_BSSN_Constraints`):

    H   = γ^{ij}R_ij − Ã^i_jÃ^j_i + ⅔K²
    M_i = γ̃^{jk}(D̃_kÃ_ij + 6Ã_ij∂_kφ) − ⅔∂_iK
    Γ̃n^i − Γ̃^i,  tr Ã,  det γ̃ − 1

`H` is the ADM Hamiltonian constraint `R + K² − K_ijK^ij`, the same functional
TreeGH's ADM monitor computes.

## The gauge, derived

Derived from scratch on 2026-10-11, because the literature on `A` and `B` is
thin and each code has its own variant. With `∂₀ = ∂ₜ − β^k∂_k`, the
gauge of Hilditch et al. (arXiv:1212.2901, eqs. 11–12) is

    ∂₀α   = −f αⁿ K            (f αⁿ = μ_L α²; Z4c: K → K̂)
    ∂₀β^i = C Γ̃^i − η β^i      (C = μ_S)

It is the standard moving-puncture gauge, and it drives `K → 0` and
`Γ̃ → (η/C)β`, which is why it suits punctures and does not keep Kerr-Schild
stationary.

**The paper's gauge as two algebraic conditions.** `A` and `B` are defined
as the lapse's and the shift's normalized time derivatives:

    ∂ₜα   = −f αⁿ A + β·∂α     ⇔  A   ≡ −∂₀α / (f αⁿ)
    ∂ₜβ^i =  C B^i  + β·∂β^i   ⇔  B^i ≡  ∂₀β^i / C

These are definitions, not gauge conditions. The paper's gauge is then

    𝒞_A   ≡ A − K                  = 0
    𝒞_B^i ≡ B^i − Γ̃^i + (η/C) β^i  = 0

**Differentiate in time.** Instead of imposing `𝒞 = 0`, `A` and `B` are
evolved so that `𝒞` is constant. Four choices come up:

- **(a) Which derivative.** It must be `∂ₜ`: Kerr-Schild has `∂ₜK = 0` but
  `∂₀K = −β·∂K ≠ 0`. `∂₀𝒞_A = 0` is McLachlan's `fixAdvectionTerms = 0`, under
  which Kerr-Schild drifts from the first step.
- **(b) Which form of the lapse condition.** The paper's equation is
  `f αⁿ 𝒞_A = 0`, not `𝒞_A = 0`, and the two differentiate differently:

      (b1)  ∂ₜ𝒞_A = 0         ⇒  ∂ₜA = ∂ₜK
      (b2)  ∂ₜ(f αⁿ 𝒞_A) = 0  ⇒  ∂ₜA = ∂ₜK + n (K − A) ∂ₜα / α

  (b2) is the paper's equation differentiated literally. Both keep
  Kerr-Schild stationary. The shift has no such choice while `C` is a
  constant; it would if `μ_S` carried a power of `α`.
- **(c) Damping.** A term `−κ𝒞` relaxes the system back to the paper's
  gauge, so Kerr-Schild is no longer stationary. A friction term
  proportional to `∂ₜα` or `∂ₜβ` vanishes on every stationary solution:

      ∂ₜA   = (b1 or b2) + λ ∂ₜα / (f αⁿ)
      ∂ₜB^i = ∂ₜΓ̃^i − (η/C) ∂ₜβ^i

  The shift's friction comes free: it is the paper's own `−ηβ`,
  differentiated. The paper's lapse has no damping term, so `λ` is an
  addition (McLachlan's `α_driver`).
- **(d) The initial data** are the definitions' values,
  `A₀ = −∂₀α/(f αⁿ)` and `B₀ = ∂₀β/C`; for Kerr-Schild `β·∂α/(f αⁿ)` and
  `−β·∂β/C` (`bssn_from_metric`).

**What `gauge_rhs` implements.** With `∂ₜK = dotK + β·∂K`,
`∂ₜΓ̃ = dotΓ̃ + β·∂Γ̃`, and the definitions turning `A − β·∂α/(f αⁿ)` into
`−∂ₜα/(f αⁿ)`, the default gauge (`evolve_A = evolve_B = true`, all
advection switches on) is exactly

    ∂ₜA   = ∂ₜK   + α_driver ∂ₜα / (f αⁿ)      (b1), λ = α_driver
    ∂ₜB^i = ∂ₜΓ̃^i − (η/C) ∂ₜβ^i

It is a correct member of the family: (b1), not the literal (b2), with a
lapse friction the paper does not have.

**Differentiating is a hidden source term.** The differentiated system
conserves `𝒞`, so integrating once gives back the paper's gauge plus `𝒞`'s
initial value:

    (b1):  ∂₀α   = −f αⁿ (K + 𝒞_A(0, x))   [ − λ α ln(α/α₀) for n = 1 ]
    (b2):  ∂₀α   = −f αⁿ K + (f αⁿ 𝒞_A)(0, x)
           ∂₀β^i = C Γ̃^i − η β^i + C 𝒞_B^i(0, x)

For Kerr-Schild `𝒞(0) ≠ 0`, for example `𝒞_A(0) = β·∂α/(f αⁿ) − K`. So
"driving `K̇ → 0`" is, in the continuum, the paper's gauge with a Kerr-Schild
source term, stored in the initial `A` and `B` rather than written down.
(b1)'s lapse source scales with `αⁿ` and vanishes where the lapse collapses;
(b2)'s does not.

On the grid `𝒞` is not exactly conserved:
- `A` and `K` are dissipated separately; the `A` equation reads `K`'s
  right-hand side without `K`'s Kreiss–Oliger term;
- the limiter clamps `α`, `K`, `A`, `Γ̃` and `B` independently.

So the effective source drifts, most where the lapse floor acts. Reading
`K`'s full right-hand side would remove the first cause, not the second.

**The explicit form** (`evolve_A = evolve_B = false`, added 2026-10-11) is
the paper's gauge with the source written down. The `A` and `B` slots then
hold the frozen sources `a ≡ 𝒞_A(0, x)` and `b^i ≡ 𝒞_B^i(0, x)`, evaluated
analytically from the background (`bssn_from_metric`, and so also in the
Dirichlet ghosts):

    ∂ₜα   = −f αⁿ (K + a) + β·∂α                ∂ₜa   = 0
    ∂ₜβ^i = C (Γ̃^i + b^i) − η β^i + β·∂β^i      ∂ₜb^i = 0

The frozen slots take no dissipation, and the limiter leaves them alone
unless `A_max` or `B_max` is finite, so they stay exactly as they started.
- In the continuum this is the default gauge with `α_driver = 0`: form (b1).
- The sources are frozen at `t = 0`, which is right for a stationary
  background only.
- `α_driver` and `fix` act on the `A` and `B` equations and are ignored
  where those are not evolved; `advect_lapse` and `advect_shift` still
  apply, to the gauge and to the sources alike.

**Measured** (2026-10-11, BSSN): a small hole, `a = 0.8`, on `[0, 16]³`, with
cubes of radii 8/4/2 and `h = 1/16`, to `t = 12`. Explicit form against the
default gauge at `α_driver = 0`, its continuum twin:

| `t = 12` | explicit | `A`, `B` evolved |
|---|---|---|
| `H` in [2.25, 3) | 2.89e-4 | 2.88e-4 |
| `M` in [2.25, 3) | 3.20e-4 | 3.18e-4 |
| `H` in [3, 5) | 1.50e-4 | 1.49e-4 |
| `M` in [1.34, 1.79) | 1.03e-3 | 4.42e-3 |
| `H` over `r > r₊/2`, L2 / L∞ | 5.6e-2 / 92 | 3.8e-3 / 3.3 |
| `max\|K\|` | 13.6 | 9.7 |
| caps per chunk | 822 | 3520 |
| `M_irr` − Kerr, `J − Ma` | −1.21e-4, +1.20e-4 | −1.17e-4, +1.20e-4 |

- **Outside the horizon the two agree to two or three digits,** at `t = 4`
  as at `t = 12`, as the derivation predicts.
- **Inside they differ.** That is where the hidden source drifts.
- **The explicit form's overall `H` is flat from `t = 2`,** at L2 5.6e-2 and
  L∞ 92. It is the ring `x² + y² = a², z = 0`, at distance `a = 0.8` from the
  center, exactly the mask's edge `r₊/2 = 0.8`. At `t = 3`, L∞ of `H`
  (`ring_check.jl`, a scratch script, not kept):

  | `t = 3` | frozen | `A`, `B` evolved | frozen, source dissipated |
  |---|---|---|---|
  | within `4h` of the ring (349 points) | 81 | 9.6 | 9.6 |
  | the rest of `r < ε` | 0.83 | 1.99 | 1.99 |
  | vacuum, `r ≥ ε` | 0.22 | 0.60 | 0.60 |

  Both start at 291 on the ring at `t = 0`, from the data's kink. Every one
  of the eight largest `|H|` is at `z = 0`, within a quarter cell of the ring.
- **The sources are discontinuous on the ring,** not just kinked. `K`, `A₀`
  and `B₀` contain first derivatives of data that are only Lipschitz there.
  At `ϖ − a = ∓10⁻⁶`, `z = 0`, on the diagonal:
  - `α` is continuous at 0.3468;
  - `K` jumps from 12.06 to 12.78;
  - `a` jumps from −12.06 to −12.41;
  - each component of `b` jumps by about 4.6.

  A frozen source keeps forcing `∂ₜα` and `∂ₜβ` with that jump.
- **Dissipating the source is the whole discrete difference.** With
  Kreiss–Oliger allowed on the source slots, the explicit form gives the
  `A`, `B` gauge's numbers to every printed digit. The operator is linear,
  so `∂ₜ(A − K) = Q(A) − Q(K) = Q(A − K)`: at `α_driver = 0` the `A`, `B`
  gauge is the explicit form with a source dissipated as `∂ₜa = Q(a)`, up to
  the limiter.
- **Outside the ring the frozen source is better,** by 2–3× in the smoothed
  shell and in the vacuum at `t = 3`.

  So the explicit form needs a source smooth in its own right, by one of:
  - smoothing it once at `t = 0`;
  - tapering it to zero inside the horizon;
  - data without the kink.

## Z4c

Z4c is the second formulation (`Z4c()`, `formulation = Z4c()` on a case, added
2026-10-10). It is Hilditch et al., "Compact binary evolutions with the Z4c
formulation", PRD 88, 084057 (2013), arXiv:1212.2901, eqs. (1)–(16), in the
form SpacetimeX's `Z4c` thorn implements it
(`~/Cactus/arrangements/SpacetimeX/Z4c/src/z4c_vars.hxx`; the two agree term
by term). It was added because BSSN does not damp the constraints, and the
comparison run found a growing mode (below).

**Variables.** The BSSN layout, two slots reinterpreted and one appended:

| slot | BSSN | Z4c |
|---|---|---|
| 1 | `φ` | `χ = γ^{−1/3}` |
| 8 | `K` | `K̂ = K − 2Θ` |
| 26 | — | `Θ` |

Every other offset is shared, so the stencils, the gauge, the limiter, the
boundaries, the horizon finder, the driver and the GPU path are the same code.
The kernels take the variable count `N` (25 or 26) as a `Val` and write the
loads and stores out with generated functions, so that no closure reaches a
device.

**The equations.** With `K = K̂ + 2Θ` and `Γ̃_d^i = γ̃^{jk}Γ̃^i_jk`
(`z4c_rhs_point`), each plus `Adv[u]`:

    ∂ₜχ    = ⅔ χ (αK − ∂_kβ^k)
    ∂ₜγ̃_ij = as BSSN
    dotK̂   = −D^iD_iα + α(Ã_ijÃ^ij + ⅓K²) + α κ₁(1 − κ₂) Θ
    ∂ₜÃ_ij = χ [−D_iD_jα + α R_ij]^TF + α(K Ã_ij − 2Ã_ikÃ^k_j) + (β terms as BSSN)
    dotΓ̃^i = −2Ã^ij∂_jα + 2α(Γ̃^i_jkÃ^jk − (3/2χ) Ã^ij∂_jχ − ⅓ γ̃^ij ∂_j(2K̂ + Θ))
             + (β terms as BSSN, with Γ̃_d) − 2α κ₁ (Γ̃^i − Γ̃_d^i)
    ∂ₜΘ    = ½ α (R − Ã_ijÃ^ij + ⅔K²) − α κ₁(2 + κ₂) Θ

- **Curvature.** `R_ij = R̃_ij + R^χ_ij`: `R̃_ij` is BSSN's (`conformal_ricci`)
  and `R^χ_ij` is the paper's eq. (8).
- **The gauge.** It is BSSN's (`BSSNGauge`), with `A` following `K̂`:
  `∂ₜA = dotK̂ + Adv[K̂] − α_driver (A − Adv[α]/(fαⁿ))`.
  - So exact Kerr-Schild data (`Θ = 0`, `Γ̃ = Γ̃_d`) are a fixed point of all
    26 equations.
  - The paper's own gauge is the integrated Γ-driver without `B^i`, which
    does not keep Kerr-Schild stationary.
  - The damping parameters default to the paper's `κ₁ = 0.02`, `κ₂ = 0`.
- **The constraints** are normalized as BSSN's, which are the ADM ones:
  - `H = R − ÃÃ + ⅔K²`;
  - `M_i = γ̃^{jk}(D̃_kÃ_ij − (3/2χ) Ã_ij ∂_kχ) − ⅔∂_i K`;
  - `Θ` in `DIAG_THETA`.

  The paper's `M̃^i` is `γ̃^{ij}M_j`.
- **The limiter.** It floors `χ` at `χ_min = 10⁻¹⁰` (SpacetimeX's
  `chi_floor`) and caps `|Θ|` at `Θ_max`.

**Validated** (`pointwise_tests.jl`, `convergence_tests.jl`), all with the
derivatives from automatic differentiation:
- **Fixed point:** Kerr-Schild (plain `a = 0.6`; smoothed `a = 0.8` and `0`
  outside `ε`) is a fixed point of all 26 equations to `2·10⁻¹⁵`, and every
  constraint vanishes.
- **Boosted hole:** for the boosted, rotated `a = 0.7` hole, the field
  equations, `Θ`'s included, equal `∂ₜ` to `2·10⁻¹⁶`.
- **The BSSN limit.** With `Θ = 0` and `κ₁ = 0`, Z4c's right-hand side is
  BSSN's on random states, slot for slot, to `7·10⁻¹⁶`, with
  `∂ₜχ = −4χ ∂ₜφ`, and so are `H` and `M_i`. This ties the 26 equations to the
  25 validated ones independently of any solution.
- **On the mesh.** The Kerr-Schild exterior converges at **3.95**. After the
  same `t = 1/2` its `H` is 6× lower than BSSN's (2.1e-7 against 1.4e-6 at
  `h = 1/8`), converging at 3.64 against BSSN's 2.67. `Θ` damps the layer the
  Dirichlet faces make.
- **Damping.** A pure `Θ` bump (`K̂` lowered by `2Θ`, so that `H` is
  unchanged) at `κ₁ = 2` is 0.21 of its `κ₁ = 0` evolution at `t = 1/2`. The
  rate `2ακ₁` predicts 0.17. `H` is damped too: 1.3e-5 against 9.0e-5.
- **Other checks:** the octant equals the box, the lanes equal the scalar
  kernel, and a `t = 2` hole on the rotating octant evolves with its horizon
  at Kerr's. Runs are bit-identical across thread counts.

## The smoothed hole

`SmoothedKerrSchild(M, a; ε)` reproduces the `Exact` thorn's
`Kerr/Kerr-Schild` with `parabolic = yes`, `power = 8`
(`Exact/src/metrics/Kerr_KerrSchild.F:85-104`):
- **The radius.** Where `r < ε`, the Kerr-Schild radius is replaced by
  `ε(35/128 + 35/32 s − 35/64 s² + 7/32 s³ − 5/128 s⁴)`, with `s = r²/ε²`.
  This is `C⁴` at `r = ε` and `35ε/128` at the ring.
- **The 3+1 parts.** It is built from them, as the thorn's lapse and shift
  are: `γ_ij = δ_ij + 2H l_i l_j`, `α = (1 + 2H)^{−1/2}`,
  `β^i = 2H l_i/(1 + 2H)`.
- **Why not `η + 2H l⊗l`.** That metric is not even Lorentzian at the
  center: there `l` is not null, and `g_tt = −1 + 2H > 0`. The thorn
  therefore takes `α` and `β` from `η − 2H l⊗l`, which is not the inverse of
  what it evolves. Building the 4-metric from `(α, β, γ)` gives exactly the
  thorn's initial data from a metric that is consistent everywhere.
- **The kink on the ring.** The polynomial is in `r²`, and `r²` is
  Lipschitz but not differentiable on the ring `x² + y² = a², z = 0`. The
  "smoothed" data therefore have a cone-like kink there: finite, with
  bounded but discontinuous first derivatives. This is the thorn's model,
  kept for comparability. A smoother one would need a polynomial in `r⁴`
  or a different radius.

## The puncture

Added 2026-10-11, after Kerr-Schild's growing mode and its gauge source
(above), to see moving punctures as they are used: a single non-spinning
puncture, Hilditch et al.'s gauge, no `A` or `B`.

**The data** (`PunctureData`, `puncture_case`) are Brill–Lindquist:
- `γ_ij = ψ⁴δ_ij` with `ψ = 1 + M/(2r)`, and `K_ij = 0`, `β = 0`;
- the pre-collapsed lapse `α = ψ⁻²` (Brügmann et al. 2008);
- the horizon at `r = M/2`, with `M_irr = M`.

They are written into the state directly:
- Z4c's `χ = (2r/(2r + M))⁴` and `α` are finite at the origin, where both
  vanish. So the puncture sits on a vertex of the octant's grid, held by the
  floors `χ_min` and `α_min = 10⁻⁸`. `puncture_case`'s `χ_min` is `10⁻⁴`
  since 2026-10-13; the non-spinning run below used `10⁻¹⁰`, and the spinning
  ones need `10⁻⁴` (below).
- BSSN's `φ = ln ψ` is infinite there, and is written as
  `−ln(max(χ, 10⁻¹⁰))/4`.
- The `A` and `B` slots are zero: as frozen sources this is the paper's gauge
  without a source, and as `A`, `B` it satisfies `𝒞 = 0`.

**The gauge** is Hilditch et al.'s eqs. (11)–(12) with their `μ_L = 2/α`,
`μ_S = 1/α²`, `η = 2/M`: `f = 2`, `n = 1`, `C = 1`, `η = 2/M`,
`evolve_A = evolve_B = false`. Nothing divides by the lapse.

**The mesh.** The horizon starts at `M/2` and moves out to about `M` as the
slice becomes a trumpet. So the run starts with one or two levels more than
it ends with, and `evolve!`'s `coarsen_at` drops the finest level at the
given times. TreeAMR's `regrid!` restricts the data onto the parents, and
`dt` doubles with the finest spacing.

**The outer boundary** holds the initial data, which the gauge does not keep.
For a boundary at `L` the gauge's drift arrives after about `L/√2`.

**The spinning puncture** (`KerrPunctureData`, `puncture_case(; a)`, added
2026-10-13) is ThreePunctures' quasi-isotropic Kerr slice: the maximal
Boyer–Lindquist slice with `γ = ψ_K⁴ γ̃^K`, `γ̃^K = δ + C m⊗m`, and its
closed-form `K_ij`. The horizon is the throat `r̄₊ = √(M² − a²)/2` (0.4 at
`a = 0.6`, 0.22 at `a = 0.9`). `β = 0` and `α = ψ_K⁻²`, as for the
non-spinning puncture.

- **Why an extension.** ThreePunctures is unregistered and has no remote, so
  it is a weak dependency with an extension, `TreeBSSNThreePuncturesExt`.
  `kerr_puncture_tests.jl` runs only where it is in the environment; the
  default suite skips it.
- **How the state is built.** The static 4-metric `(α, β = 0, γ)` goes through
  `bssn_from_metric`, which gives `φ`/`χ`, the unit-determinant `γ̃`, `Γ̃` and
  `α`. `K` and `Ã` are then Kerr's. At the origin the state is the limit,
  which is the non-spinning puncture's.
- **Checked against automatic differentiation** at `a = 0.6` and `0.9`,
  inside the throat, near the puncture and far out: `H`, `M_i`, `Γ̃` and
  `det γ̃ − 1` vanish to `10⁻¹⁵`, and `tr K` to `10⁻¹⁷`. `a → 0` gives
  `PunctureData` to `3·10⁻¹³`.
- **On the mesh.** The initial horizon has Kerr's `M_irr` to `8·10⁻¹¹` and
  `J = Ma` to `10⁻⁹` (rotating octant, `h = 1/128`).
- **The outer boundary is worse than without spin.** `K_ij ≠ 0` with
  `β = 0` changes `γ` at once, and the Dirichlet ghosts hold it. In an
  `[0, 8]³` box this put `H ≈ 10⁻⁴` on the outermost level within `0.25 M`;
  at `L = 128`, `|K| ~ J/r³` is about `10⁻⁶`.

**Measured, spinning** (2026-10-13, Symmetry, one H200 each). The setup is
the non-spinning run's, except:
- the rotating octant `[0, 128]³`, cubes 64…1/2 with 64 cells per radius
  (`a = 0.9`: also 1/4, so `h = 1/256`);
- `coarsen_horizon = 5/4`.

The failures came first; `χ_min` decides:

| job | `a` | `χ_min` | level drops | result |
|---|---|---|---|---|
| 574238 | 0.6 | `10⁻¹⁰` | `ρ = 5/4` (at `t = 5`) | NaN at `t = 7` |
| 574244 | 0.6 | `10⁻¹⁰` | none | `α` at its floor at `t = 7`, NaN at `t = 9` |
| 574245 | 0.6 | `10⁻¹⁰` | `ρ = 2` (never reached) | as 574244 |
| 574246 | 0.6 | `10⁻⁴` | `ρ = 5/4` (at `t = 5`) | `t = 100` |
| 574252 | 0.9 | `10⁻⁴` | `ρ = 5/4` (`[0, 1/4]` at `t ≈ 6`) | `t = 100` |

- **The level drop is not the cause; the floor `χ_min = 10⁻¹⁰` is.** Without a
  drop the run fails two M later. The non-spinning puncture ran with
  `10⁻¹⁰`.
- **What goes bad first is `Γ̃` at the puncture** (574250, a rerun of 574238
  with records every `M/4` and `variables.csv`). Within `r < 1/8`, between
  `t = 4.5` and `5`, right after the drop:
  - `max|Γ̃|` goes from 0.12 to 7.9, and its roughness from `2·10⁻⁵` to 2.5,
    at `r ≈ 0.047`: three points from the origin at the new `h = 1/64`;
  - `Θ` follows there, from `2·10⁻³` to 0.55, and `γ̃` and `β` turn rough;
  - `α` reaches its floor about an M later.
- **The early constraint pulse is truncation error** (574243, `[0, 16]³` to
  `t = 2`). `H` in `[1, 1.5)` at `t = 1` is `1.4·10⁻³`, `3.4·10⁻⁴` and
  `5.3·10⁻⁵` at `N = 16, 32, 64`, an order of 2–2.7. `a = 0` on the same
  rotating octant gives `1.5·10⁻⁷`, so the seam is not involved. The spinning
  slice has `|Γ̃|` up to 1.2 near the puncture, where the non-spinning one has
  none.
- **The coarsening is exact.** Coarsened initial data equal the exact data on
  the coarser mesh bit for bit, on both octants, with and without spin.

The two runs that reached `t = 100`:

| | `a = 0.6` | `a = 0.9` |
|---|---|---|
| horizon `r̄`, `t = 0 → 10 → 100` | `0.40 → 0.83–0.88 → 0.89–0.95` | `0.22 → 0.36–0.48 → 0.41–0.54` |
| `M_irr` − Kerr, largest to `t = 100` | `−2.9·10⁻⁶` (drifting) | `−1.8·10⁻⁶` |
| `J − Ma` at `t = 100` | `+1.7·10⁻⁶` | `−1.2·10⁻⁵` |
| `H` in `[1, 1.5)`, `t = 25 → 100` | `5.7·10⁻⁶ → 3.6·10⁻⁶` | `1.9·10⁻⁵ → 1.7·10⁻⁶` |
| values the floors held per chunk | `~10⁵` while the trumpet forms, 640 from `t = 20` | `1.9·10⁵` at `t = 6`, 3840 from `t = 40` |
| wall time | 44 min | 91 min |

In both, the constraints near the hole stop decaying after `t ≈ 50` and
stay put. There is no growing mode.

**`variables.csv`** (`variable_shells`, `hole_runs.jl`'s `var_shells`, added
2026-10-13) records, per record, shell and evolved variable:
- the largest `|u|`;
- the largest undivided sixth difference along an axis (the `q = 4`
  Kreiss–Oliger operator without `ε/h`): grid-scale roughness, `O(h⁶)` on
  smooth data;
- the radius of that roughness.

It is computed on the host from a copy of the state. The log prints each
group's roughest shell after every record, and `plots/roughness.png` draws it
against `t`.

**`bssn_from_metric` was not type-stable** from 2efd222 to c587ea5. A
variable a generator captured was assigned again and so boxed. Every exact
state failed to compile for a GPU (job 574160); the CPU only ran slower.
`pointwise_tests.jl` now requires the exact state to be inferred and to
allocate nothing.

**`coarsen_horizon = ρ`.** The spinning horizons start smaller and grow by
amounts not known in advance, so `evolve!` can also drop the finest level
whenever the horizon's smallest radius exceeds `ρ` times that level's extent
about the center. `ρ ≥ 1` is enforced, so the level holding the horizon is
never the one removed.

**Measured** (2026-10-11, Symmetry job 572887, one H200, 21 min to `t = 100`).
The run: Z4c with `κ₁ = 0.02`, the reflecting octant `[0, 128]³`, `N = 32`, and
cubes of radii 64…1/2 with 64 cells per radius, so `h = 1/128` on `[0, 1/2]`.
The finest level went at `t = 5`, the next at `t = 20`, leaving `h = 1/32` on
`[0, 2]`.

- **The horizon grows** from `r = 0.50`:

  | `t` | 2 | 5 | 10 | 20 | 50 | 100 |
  |---|---|---|---|---|---|---|
  | `r` | 0.63 | 0.87 | 1.11 | 1.095 | 1.18 | 1.23 |

  So both level drops came with it well outside the coarsened cube. It still
  creeps outward at `t = 100`.
- **`M_irr − M`:**
  - within `4·10⁻⁸` to `t = 20`;
  - then a steady drift, `−1.2·10⁻⁶` at `t = 40` and `−7.7·10⁻⁶` at
    `t = 100`.
- **The slice becomes a trumpet.** At `t = 100` along the `x` axis, `α` and
  `χ` rise from zero at the puncture, `α` linearly and `χ` like `r²`. `βˣ`
  peaks at 0.21 near `r = 1`. `α_min` settles at `6·10⁻³`, and the caps stop
  acting after `t = 10`.
- **The constraints near the hole are stationary from `t ≈ 25`.** `H` (L2) is
  `1.4·10⁻⁶` in `[1, 1.5)`, `9·10⁻⁷` in `[1.5, 2.25)` and `2.2·10⁻⁷` in
  `[2.25, 3)`, unchanged to two digits to `t = 100`. **There is no growing
  mode.**
- **Only `[8, ∞)` grows:** `5·10⁻⁸` at `t = 25`, `10⁻⁶` at `t = 60`,
  `2.8·10⁻⁶` at `t = 100`. That is the outgoing gauge pulse crossing the
  refinement boundaries (16, 32, 64) and meeting the Dirichlet face at 128.
  It is what makes the overall `H` rise.

## Discretization

- **Derivatives.** Centered order `q` (default 4) for every derivative but
  advection. Mixed second derivatives are the tensor product of two first
  derivatives.
- **Advection.** McLachlan's upwind split
  `Adv = Σ_k (β^k D⁰_k u + |β^k| Dˢ_k u)` (`stencils.jl`,
  `upwind_weights`):
  - `D⁰ ± Dˢ` is the stencil lopsided by one point towards `±β`, exact to
    degree `q`;
  - at `q = 4` it is `(−3, −10, 18, −6, 1)/12` on the offsets `−1 … 3`.
- **Dissipation.** Kreiss–Oliger of order `q + 2`, `(ε/h)(−1)^{r+1}2^{−2r}(D₊D₋)^r`.
  At `q = 4` this is exactly Cactus's Dissipation thorn at `order = 5`, so
  `ε_KO = 0.2` is `ks-mclachlan.par`'s.
- **Ghosts and prolongation.** Ghost width `G = q/2 + 1` (both the upwind
  and the dissipation stencils reach `q/2 + 1`). Prolongation order
  `q + 2`, TreeGH's interface rule for a system with second derivatives.
- **Time.** RK4 with `dt = 0.4 h_min` (Cactus's `dtfac`), the same step on
  every level.

## The limiter and the caps

`bssn_limiter!` is IMEXRungeKutta's stage and step limiter, so it reaches
every state the right-hand side reads (McLachlan's `ML_BSSN_Enforce` runs in
`MoL_PostStepModify`, after every substep). At every point (`bssn_enforce`)
it does three things:

1. It rescales `γ̃_ij` to `det γ̃ = 1`. Where `γ̃` is not positive definite
   or not finite, it resets `γ̃` to `δ_ij`.
2. It removes the trace of `Ã_ij`.
3. It clamps `α` to `[α_min, α_max]` and every `|φ|`, `|K|`, `|Ã_ij|`,
   `|Γ̃^i|`, `|A|`, `|β^i|`, `|B^i|` to its cap (`BSSNCaps`).

All caps except `α_min` default to `∞`. The limiter adds what it did to two
`diag` slots, and the record reports the totals per chunk (`resets`,
`capped`). It ends with `unify!` (see "Copies of a point"): it writes every
point, so TreeAMR's "only when it wrote" is always.

## Boundaries and symmetries

- **Outer faces.** Dirichlet from the background's exact BSSN state at the
  current time (`dirichlet`), in the ghosts beyond the face. The wall plane
  itself is an own point of its blocks since TreeAMR 0.3 (closed blocks)
  and is evolved, on both sides of the box (`wall = :evolved`, TreeAMR's
  default); before 0.3 the low wall was evolved and the high one a ghost
  plane the hook wrote. Prescribing both (`wall = :prescribed`) was
  measured on the Kerr-Schild box at `N = 8, 12, 16`: errors smaller
  (1.12e-8, 2.78e-9, 9.66e-10 against 1.43e-8, 3.29e-9, 1.10e-9 evolved
  and 1.54e-8, 3.45e-9, 1.14e-9 before 0.3) but a rate of 3.52 (3.57
  refined) against the asserted 3.7, the exact plane moving the boundary
  layer one point in; evolved, 3.70 (3.72), where 0.2.12 gave 3.75
  (3.81). The hole tests on the rotating octant pass either way (with
  TreeAMR's fix that prescribes outer faces only, not the mirror plane).
- **Copies of a point.** A point on a block face has a copy on every block
  holding it (TreeAMR 0.3). Every stored state is unified (TreeAMR 0.3.3's
  rule, Erik, 2026-12-01): every copy holds the value `unify!` gives it,
  bit for bit. `bssn_rhs!` ends with `unify!(du)`, so the integrator's
  linear combinations keep a unified state unified; the limiter ends with
  `unify!(u)`, since it writes every point and is not equivariant bit for
  bit under the seam's quarter turn; the initial data are unified after
  the gather, and `coarsen_finest!` fills with the hook before it gathers.
  Before the rule, a state was settled before it was read (`settle!`:
  scatter, fill, gather), and the copies in between drifted. `isunified`
  checks the rule with zero tolerance after every step on every kind of
  face (`unified_tests.jl`); the record's `unif_dev` is
  `unified_deviation` per chunk. Sums over the mesh take
  `primaries = true`.
  - Cost (4 threads, measured 2026-12-01): `unify!(du)` is 1.93 ms
    against 96.0 ms for a right-hand side on the rotating octant with
    `N = 16` and radii 4, 2 (22 blocks, 2.0 %), and 0.70 ms against
    66.1 ms on the refined Kerr-Schild box at `N = 16` (15 blocks, 1.1 %).
  - The errors are read from the filled working array, so the rule moved
    them by rounding only: the Kerr-Schild box still converges at 3.70
    (1.43e-8, 3.29e-9, 1.10e-9 at `N = 8, 12, 16`) and at 3.72 refined
    (1.03e-8, 2.34e-9, 7.78e-10). All 597 tests pass at 4 threads. Positions go through
  TreeAMR's `nodeposition` (`point_position`, `block_corners`), so the
  copies sit at one position, and `add_noise!` draws from a hash of the
  position, so they get one value.
- **Mirrors and the rotating seam.** These are TreeAMR's (M10, M12),
  configured by the variables' tensor types (`boundaries.jl`):
  - a component is odd across `x^d = 0` when `d` occurs an odd number of
    times in it;
  - under the quarter turn, the index `d1` becomes minus `d2` and `d2`
    becomes `d1`.

## The right-hand side

`bssn_rhs_kernel!` works per point:
1. it loads the state and every centered first and second derivative and
   the 25 advection terms (`load_point`, `load_advection`);
2. it evaluates `bssn_rhs_point`, the function the pointwise tests validate;
3. it adds the dissipation and stores.

On the CPU it runs on SIMD lanes, `W` points along the first axis as one
`Vec{W,T}` (TreeGH's `lanes.jl`).

**The lanes as device code (TreeAMR 0.4, 2026-12-16).** KernelAbstractions
0.10 runs a CPU kernel through PoCL, as device code, where 0.9 ran it as
plain Julia. The scalar kernel compiled there unchanged; the lanes did not,
in two places:
- `Lanes` loaded and stored through SIMD.jl's `vload`/`vstore` of
  `pointer(a, i)`, which in a PoCL kernel is an `LLVMPtr`, not a `Ptr`.
  `_vload` and `_vstore` now load and store `<W x T>` through the `LLVMPtr`
  by `llvmcall`. Gathering the `W` elements one by one instead gave the
  same bits, but the lanes' kernel then took 35–90 s to compile, against
  7 s now and 5 s for the scalar kernel: the quick tier took 916 s, and
  the gate's bounds-checked run 1203 s.
- `exp` and `abs` of a whole `Vec` lower to `llvm.exp.v4f64` and
  `llvm.fabs.v4f64`, which become the OpenCL builtins `exp(double4)` and
  `fabs(double4)`, and PoCL's library does not resolve those
  (`_Z3expDv4_d`, `_Z4fabsDv4_d`). The algebra calls `_exp` (`e^{−4φ}`) and
  `_abs` (the upwinding's `|β|`), whose `Vec` methods take them lane by
  lane.

The lanes give the scalar kernel's right-hand side bit for bit, BSSN and
Z4c at `Float64` (`W = 4`) and `Float32` (`W = 8`), on the Kerr-Schild box
at `N = 16`. Their gain is smaller under PoCL: a right-hand side on 8
blocks of `16³` took 35 ms with lanes against 47 ms scalar (1.3×; laptop,
one thread, under a load of 5–8, so a smoke check), where the table in
"Measured results" has 1.8× for the kernel under KernelAbstractions 0.9.
The kernel's cost under 0.10 is still to be measured on Symmetry
(`PLAN.md`).

It loads before it computes, about 160 live values, so on a GPU it will
spill. TreeGH's streaming order is the remedy and is future work. The
compiler removes the stencils of derivatives the algebra does not read.
Spelling that restriction out by hand made no difference to the lanes and
cost the scalar kernel 25 %.

## Analysis

`evolve!` writes a record row at `t = 0` and after every chunk:
- the constraint norms (L2 normalized by the counted volume, and L∞) over the
  points the case's mask counts;
- the error against the background, in total and for the lapse;
- `α_min`, `max|φ|`, `max|K|`;
- the limiter's counts;
- at the horizon cadence, the apparent horizon (ApparentHorizonFinder's fast
  flow, Korzyński spin): `area`, `M_irr = √(A/16π)`, `J`,
  `M_ch = √(M_irr² + J²/(4M_irr²))`.

The mask is `ExcludedSphere(center, r₊/2)` for a hole (`hole_case`'s
`excision_radius`), so the norms leave out the deep interior and nothing else.
TreeGH's norms leave out its layer and core, which are larger; a comparison
should read both codes' norms over a common shell (`level_constraint_norms`,
`masked_norms` with a mask of the caller's).

**SimWatch's thumbnails** (`hole_runs.jl`, `test/simwatch_plots.jl`, added
2026-10-11). Each is a 400×300 PNG on a dark background in `<out>/plots/`,
written by way of a rename and listed under `[[images]]`:
- the horizon's coordinate radius and `M_irr − M`;
- `H` per shell;
- `α`, `χ` and `βˣ` along the `x` axis.

CairoMakie comes from the stacked environment `test/plots`, so the test
suite does not load it. A figure that fails is warned about and never stops
the run.

## Measured results

All on an Apple M-series laptop (12 threads, aarch64, Julia 1.13.1),
2026-10-09.

**Pointwise** (`pointwise_tests.jl`):
- Kerr-Schild, `a = 0.6` plain and `a = 0.8`, `0` smoothed (outside `ε`), is
  a fixed point of all 25 equations to `≤ 2·10⁻¹⁵`, with
  `H, M_i, Γ̃n − Γ̃, tr Ã, det γ̃ − 1` at the same level.
- A boosted (`v = (0.3, −0.2, 0.1)`), rotated `a = 0.7` hole has field
  equations that equal AD's `∂ₜ` to `2·10⁻¹⁶` against `|∂ₜu| ≈ 0.04–0.06`.
- `α` and `β^i` do too, by the construction of `A` and `B^i`.

**Convergence**: the Kerr-Schild exterior (`a = 0.6`, box `[3, 5]³`,
Dirichlet), `ε_KO = 0.2`, `t = 0.5`, `N = 8, 12, 16`:

| mesh | `h` | L2 error | rate | `H` (L2) | rate |
|---|---|---|---|---|---|
| uniform, `2³` roots | 1/8 … 1/16 | 2.5e-8 → 1.6e-9 | **3.96** | 1.4e-6 → 2.1e-7 | 2.67 |
| one refined block | 1/16 … 1/32 | 1.8e-8 → 1.2e-9 | **3.97** | 1.1e-6 → 1.6e-7 | 2.76 |

The constraint's lower rate is the Dirichlet faces: exact ghosts next to
evolved points make a layer with `H = O(h²)` over a width `h`. On the exact
data it converges at 4 (`convergence_tests.jl`).

**Symmetry**: the rotating octant's right-hand side equals the full box's at
every shared point to `8·10⁻¹⁴` against `|rhs| ≈ 28` (origin and axes
included). The same holds for the reflecting octant at `a = 0`.

**Kernel cost** (`h = 1/4`, 8 blocks of `32³`, one thread):

| | ns per point |
|---|---|
| scalar kernel | 766 |
| SIMD kernel (`W = 4`) | 420 |
| the whole right-hand side (scatter, ghost fill with Dirichlet data, kernel) | 734 |

These are KernelAbstractions 0.9's numbers; under 0.10 the CPU kernel is
PoCL's ("The right-hand side").

## The lapse's floor

The small hole (`M = 1`, `a = 0.8`, `ε = 1`) runs on the rotating octant
`[0, 16]³`: `2³` roots of `16³`, cubes of radii 8, 4, 2, `h = 1/16` on
`[0, 2]³`, `ε_KO = 0.2`, `t_end = 20`.

| variant | outcome |
|---|---|
| `α_min = 10⁻⁸` (McLachlan's) | `α_min` falls by `e` every `≈ 0.9 M` (0.048, 0.028, 0.010, 0.0044, 0.0024, 0.0019, 0.0009 at `t = 1 … 7`); NaN at the origin at `t = 7.67` |
| same, `ε_KO = 0.5` | NaN at `t ≈ 6.5`: more dissipation does not help |
| same, one more level (`h = 1/32`) | not followed past `t = 4` (`α_min` 0.0049 there, on the same course) |
| `a = 0`, reflecting octant | stable to `t ≥ 9`, `α_min` settles at `≈ 0.02` (a trumpet), `H_l2 ≈ 8·10⁻⁶` |
| `α_driver = 0` | stable to `t = 20`; `α` collapses to the floor `10⁻⁸` at `t ≈ 6`; `H_l2 = 2.6·10⁻³` at `t = 20`, falling |
| **`α_min = 10⁻³`** | stable to `t = 20`; the floor is reached at `t ≈ 7`, about 5000 caps per chunk after; `H_l2 = 2.6·10⁻³` at `t = 20`, falling |

**The diagnosis.** The `A` equation's damping term
`α_driver Adv[α]/(f αⁿ)` divides by the lapse. A spinning hole's lapse
collapses exponentially at the center, and once it falls below about `10⁻⁴`
the term amplifies the round-off of `β·∂α` there into a NaN at the origin
within a fraction of an `M`.
- **Without the term** (`α_driver = 0`) the run is stable.
- **With a floor of `10⁻³`** the term is bounded and the run is stable.

**The choice.** `hole_case` defaults to `α_min = 10⁻³`. It keeps the gauge
Erik chose unchanged where `α > 10⁻³`, which is everywhere outside a small
region deep inside the horizon. The `a = 0` hole does not collapse that far:
its trumpet forms at `α ≈ 0.02`.

The symmetry is not the cause: the octant's right-hand side is the box's to
roundoff (above).

**The same hole to `t = 40 M` with the floor** (`hole_runs.jl L=16 N=16 roots=2
radii=8,4,2 t_end=40 finder=4`, 10 threads, 13 minutes) has the horizon every
`4 M`. Kerr's values are `M_irr = 0.894427`, `J = M a = 0.8`.

| `t` | `H` (L2 / L∞) | `M_irr` − Kerr | `J − Ma` | `α_min` | caps per chunk |
|---|---|---|---|---|---|
| 0 | 2.4e-1 / 291 | +2.8e-7 | −1.2e-8 | 0.347 | 0 |
| 4 | 5.3e-3 / 3.4 | +2.2e-4 | +4.7e-5 | 0.0044 | 0 |
| 8 | 4.9e-3 / 4.5 | −6.1e-5 | +5.0e-5 | 0.001 | 3586 |
| 20 | 2.6e-3 / 2.0 | −6.4e-4 | +7.5e-4 | 0.001 | 5158 |
| 28 | 2.0e-3 / 1.4 | −8.2e-4 | +1.1e-3 | 0.001 | 5920 |
| 40 | 1.6e-3 / 0.95 | −6.5e-4 | +1.3e-4 | 0.001 | 6720 |

- **The constraints.** The large initial `H` is the smoothed region between
  `r₊/2 = 0.8` and `ε = 1`, which is not vacuum. It is radiated away or
  swallowed within `4 M`, and `H` falls steadily after that.
- **The horizon.** The mass and the spin stay at Kerr's to `10⁻³` at
  `h = 1/16`, with the finest cube `[0, 2]³` barely containing the horizon
  (its equatorial radius is `√(r₊² + a²) = 1.79`).
- **The lapse.** The record's `alpha_linf = 0.27` is the worst point over
  `r > r₊/2 = 0.8`, which on the equator reaches inside the horizon at
  `√(r₊² + a²) = 1.79`. The profile along `x` (`test/lapse_profile.jl`)
  splits it. Inside the horizon the lapse collapses: `α = 10⁻³ … 0.04` for
  `x < 0.5` against Kerr-Schild's 0.35, rejoining it near `x ≈ 1.5`.
  Outside the horizon (`x ≥ 1.79`) it is Kerr-Schild's to `≤ 3·10⁻⁵` at
  `t = 1, 2`, `2.7·10⁻³` at `t = 5` (the gauge pulse leaving the collapsing
  interior), and `2–4·10⁻⁴` at `t = 10, 20, 40`. The gauge drift outside
  the horizon is small, and the record's lapse norm should be read over a
  mask outside the horizon rather than outside `r₊/2`.

## Cost

The comparison run has 64 blocks of `32³` on `[0, 128]³` (`h = 1`), and each
refined cube `[0, R]³` at `h = R/64` adds `128³` points:
- six levels of about `2.1·10⁶` points, `1.3·10⁷` in all;
- at `dt = 0.4/32`, `t = 128 M` is `10 240` steps of four right-hand sides.

At the measured `≈ 0.7 μs` per point per thread for a whole right-hand side,
that is
`1.3·10⁷ × 4 × 10 240 × 0.7 μs ≈ 3.7·10⁵` thread-seconds, about 100
thread-hours: 4 hours on a 32-core node, 9 hours on this laptop at full use.
Carpet's time subcycling would cut it by about 3 (`PLAN.md`).

## On a GPU

TreeBSSN's first device run was `test/gpu_smoke.jl` on one H200 (Symmetry
cn113, job 572497, CUDA.jl 6.4.2, 2026-10-09). Every kernel compiled for the
device with no change to `src/`: the right-hand side, the limiter, the
constraint and error monitors, the Dirichlet hook (which evaluates
`bssn_from_metric`'s 4×4 inverse per ghost point), and the horizon finder's
interpolation. The device computes the CPU's numbers:

- one right-hand side of noisy hole data agrees with the scalar CPU kernel
  to `7.8·10⁻¹⁶` of its maximum;
- the limiter agrees to `3.6·10⁻¹⁵`;
- `H` and the error norm agree in all eleven printed digits;
- `evolve!` to `t = 1/2` (records, a horizon find) agrees in every printed
  digit, and its final state to `5.6·10⁻¹⁵` of `max|u|`.

The cost, on a 29-block mesh of `32³` (1.0 M points, four levels):

| | ns per point |
|---|---|
| the kernel | 5.99 |
| `bssn_rhs!` | 16.9 |
| an RK4 step | 69.3 |

The kernel spills, as expected for a load-first body, and is still about 70
times one Zen 3 core. On this small mesh the ghost fill is two thirds of a
right-hand side: TreeAMR's fill has a cost per transfer group, not per
point. The comparison run on one H200 is the next measurement (`PLAN.md`).

## The comparison with TreeGH

The comparison run (2026-10-09) is the same hole in both codes: Kerr-Schild
`M = 1`, `a = 0.8`, on the rotating octant `[0, 128]³` with cubes
128/64/32/16/8/4, `h = 1 … 1/32`, about 11.3 M points, to `t = 128 M`, each on
one H200 on Symmetry.

| | TreeBSSN | TreeGH |
|---|---|---|
| job | 572498 (and 572524 with shells) | 572496 |
| interior | smoothing `ε = 1`, `α_min = 10⁻³` | `:damped`, `r_0 = 0.95`, `r_1 = 1.34` |
| `ε_KO`, step | `0.2`, `dt = 0.4 h` (10 240 steps) | `0.5`, `dt = 0.5 h/√3` (14 208) |
| wall time | 70 min (32 s/M) | 100 min (45–52 s/M) |

On 64 Zen 3 cores the two ran at 430 and 495 s/M, so the GPU is about 13×
and 10×. Each GPU run agrees with its CPU run in every printed digit
where both exist (BSSN to `t = 4`, TreeGH at `t = 1, 2`).

**The constraints, point-weighted, in TreeGH's shells** (`shells.csv` beside
`octant.csv`), `ℋ` L2:

| `t` | | [1.34, 1.79) | [1.79, 2.25) | [2.25, 3) | [3, 5) | [5, 8) | [8, ∞) |
|---|---|---|---|---|---|---|---|
| 8 | GH | 4.0e-3 | 7.5e-5 | 9.6e-7 | 2.1e-8 | 5.5e-9 | 6.8e-10 |
| 8 | BSSN | 1.9e-5 | 1.5e-6 | 7.1e-7 | 1.0e-5 | 7.1e-8 | 1.0e-8 |
| 32 | GH | 4.0e-3 | 7.6e-5 | 4.4e-7 | 2.7e-8 | 6.1e-9 | 1.0e-9 |
| 32 | BSSN | 8.2e-5 | 1.2e-6 | 2.4e-7 | 1.4e-7 | 7.0e-8 | 1.0e-8 |
| 64 | GH | 4.0e-3 | 7.6e-5 | 4.5e-7 | 3.6e-8 | 7.2e-9 | 7.4e-10 |
| 64 | BSSN | 1.0e-4 | 3.9e-6 | 1.7e-6 | 4.8e-7 | 1.2e-7 | 1.4e-8 |
| 96 | GH | 4.0e-3 | 7.6e-5 | 4.5e-7 | 3.7e-8 | 7.4e-9 | 7.7e-10 |
| 96 | BSSN | 2.6e-4 | 8.7e-5 | 3.6e-5 | 1.0e-5 | 2.0e-6 | 1.5e-7 |
| 128 | GH | 3.9e-3 | 7.6e-5 | 4.5e-7 | 3.7e-8 | 7.5e-9 | 7.9e-10 |
| 128 | BSSN | 1.5e-2 | 4.8e-3 | 1.7e-3 | 4.0e-4 | 7.3e-5 | 4.4e-6 |

and `ℳ` (the largest component) L2:

| `t` | | [1.34, 1.79) | [1.79, 2.25) | [2.25, 3) | [3, 5) | [5, 8) | [8, ∞) |
|---|---|---|---|---|---|---|---|
| 32 | GH | 1.9e-3 | 4.5e-5 | 1.9e-7 | 9.6e-9 | 1.6e-9 | 4.9e-10 |
| 32 | BSSN | 2.1e-4 | 8.3e-6 | 3.7e-6 | 1.3e-6 | 4.2e-7 | 4.1e-8 |
| 64 | GH | 1.9e-3 | 4.5e-5 | 2.0e-7 | 1.2e-8 | 1.7e-9 | 1.6e-10 |
| 64 | BSSN | 4.7e-4 | 1.9e-4 | 8.9e-5 | 3.2e-5 | 9.9e-6 | 1.3e-6 |
| 96 | BSSN | 1.5e-2 | 6.0e-3 | 2.7e-3 | 9.8e-4 | 2.7e-4 | 3.7e-5 |
| 128 | BSSN | 5.6e-1 | 2.2e-1 | 1.0e-1 | 3.5e-2 | 1.1e-2 | 1.2e-3 |

(GH's `ℳ` is the same at 96 and 128 as at 64.)

**The horizon** (Kerr's `M_irr = 0.894427`, `J = 0.8`):

| `t` | GH `M_irr` − Kerr | GH `J − Ma` | BSSN `M_irr` − Kerr | BSSN `J − Ma` |
|---|---|---|---|---|
| 0 | +5e-9 | +6e-7 | +5e-9 | −2e-9 |
| 32 | −2e-8 | +1.8e-5 | −1.4e-6 | +1.0e-6 |
| 64 | −5.5e-7 | +2.1e-5 | +8.1e-6 | −2.1e-5 |
| 96 | −1.3e-6 | +2.4e-5 | −2.3e-5 | +1.3e-5 |
| 112 | −1.6e-6 | +2.5e-5 | −2.7e-4 | +3.6e-4 |
| 128 | −2.0e-6 | +2.7e-5 | −8.6e-3 | +1.1e-2 |

**What the numbers say.**

- **Until `t ≈ 60` the two are comparable, with different strengths.**
  - BSSN is far better next to and just outside the horizon: about 50×
    lower in [1.34, 1.79) and 60× lower in [1.79, 2.25). GH pays for its
    damping layer there.
  - GH is better farther out: 5–60× lower beyond `r = 2.25`. BSSN carries
    its gauge dynamics outward, including the transient at `t ≈ 8` visible
    in [3, 5).
  - Both horizons are at Kerr's to `10⁻⁵`.
- **GH is stationary from `t ≈ 8` to the end, to three digits in every
  shell.**
- **BSSN has a growing mode.**
  - It is visible in `ℳ` from `t ≈ 30`, outside the horizon too, with an
    e-folding time of about 10 M after `t ≈ 60` and 19 M before.
  - It is largest at the hole and falls off outward with the same growth
    rate in every shell and on every level (`levels.csv`), so it is not the
    outer boundary.
  - It reaches the horizon's mass and spin at `t ≈ 100` and makes them
    1 % wrong by `t = 128`.
  - The caps applied per chunk rise with it, from 1.1·10⁴ at `t = 80` to
    3.6·10⁴ at `t = 128`.
  - The small hole (`h = 1/16`, `[0, 16]³`) did not show it to `t = 40`; the
    comparison run's `ℳ` was still falling at `t = 40` too.
- **The cause is open** (`PLAN.md`). The candidates are:
  - the `A` equation's `Adv[α]/(fα)` term at the lapse floor;
  - the floor and caps themselves, which change the equations wherever they
    act;
  - the dissipation (`0.2` against GH's `0.5`);
  - the gauge's damping parameters `α_driver`, `η`.

### Z4c on the same hole (added 2026-10-10)

Job 572659 is Z4c (`κ₁ = 0.02`, `κ₂ = 0`) with exactly `bssn-a08-shells`'
parameters, on one H200 at about 34 s/M. **It does not remove BSSN's growing
mode, and it ends in a NaN at `t = 109`.**

`M` (largest component, L2) per shell:

| `t` | | [1.34, 1.79) | [1.79, 2.25) | [2.25, 3) | [3, 5) | [5, 8) | [8, ∞) |
|---|---|---|---|---|---|---|---|
| 32 | BSSN | 2.1e-4 | 8.3e-6 | 3.7e-6 | 1.3e-6 | 4.2e-7 | 4.1e-8 |
| 32 | Z4c | 1.1e-4 | 8.0e-6 | 3.5e-6 | 1.2e-6 | 4.2e-7 | 5.7e-8 |
| 64 | BSSN | 4.7e-4 | 1.9e-4 | 8.9e-5 | 3.2e-5 | 9.9e-6 | 1.3e-6 |
| 64 | Z4c | 3.6e-4 | 1.2e-4 | 5.5e-5 | 1.9e-5 | 5.4e-6 | 7.6e-7 |
| 96 | BSSN | 1.5e-2 | 6.0e-3 | 2.7e-3 | 9.8e-4 | 2.7e-4 | 3.7e-5 |
| 96 | Z4c | 6.2e-3 | 2.5e-3 | 1.1e-3 | 3.9e-4 | 1.1e-4 | 1.3e-5 |

and `ℋ` per shell:

| `t` | | [1.34, 1.79) | [1.79, 2.25) | [2.25, 3) | [3, 5) | [5, 8) | [8, ∞) |
|---|---|---|---|---|---|---|---|
| 32 | BSSN | 8.2e-5 | 1.2e-6 | 2.4e-7 | 1.4e-7 | 7.0e-8 | 1.0e-8 |
| 32 | Z4c | 3.6e-4 | 6.9e-6 | 2.4e-6 | 1.2e-6 | 6.4e-7 | 8.0e-8 |
| 96 | BSSN | 2.6e-4 | 8.7e-5 | 3.6e-5 | 1.0e-5 | 2.0e-6 | 1.5e-7 |
| 96 | Z4c | 1.9e-3 | 5.8e-4 | 2.4e-4 | 8.0e-5 | 2.2e-5 | 3.1e-6 |

The horizon (`M_irr` − Kerr, `J − Ma`):

| `t` | BSSN `M_irr` | BSSN `J` | Z4c `M_irr` | Z4c `J` |
|---|---|---|---|---|
| 64 | +8.1e-6 | −2.1e-5 | −1.4e-5 | +1.3e-5 |
| 96 | −2.3e-5 | +1.3e-5 | −5.0e-5 | +3.6e-5 |
| 108 | — | — | −6.1e-5 | +5.1e-5 |

- **The same mode.** It appears in every shell with nearly BSSN's growth.
  `M` in [2.25, 3) grows ×20 from `t = 64` to `t = 96`, where BSSN's grows
  ×30. It is about 2.5× lower than BSSN's throughout.
- **`Θ` does not damp it.** `ℋ` outside the horizon is 5–10× *higher* than
  BSSN's from `t ≈ 30` on. `κ₁ = 0.02` is far too weak against an e-folding
  time of about 10 M: it gives `ακ₁ ≈ 0.02/M`.
- **The blow-up.** At `t = 108` the horizon was still Kerr's to `6·10⁻⁵`.
  At `t = 109` everything was NaN; `max|K̂|` had jumped from 28 to 34 in the
  last M, with `χ_min ≈ 7·10⁻³` and `α` at its floor (54 000 caps per chunk).
  So it began deep inside the horizon.

Neither formulation is the cause, then. The mode is common to both, and the
remaining candidates are the ones listed for BSSN: the lapse floor with the
`A` equation's `Adv[α]/(fα)`, the caps, the dissipation, `α_driver` and `η`.

### The growing mode under five changes (added 2026-10-10)

Ten runs (Symmetry jobs 572688–572697, one H200 each) use the comparison
hole and mesh, with one change each, in both formulations (`output/`,
`variants_table.py`). The table gives `M` (L2, largest component) in
[2.25, 3) at `t = 32`, its growth factor from `t = 64` to `t = 96`, how long
the run lasted, and the last horizon (`M_irr` − Kerr, `J − Ma`):

| run | `M`, t = 32 | ×, 64 → 96 | end | horizon at end |
|---|---|---|---|---|
| BSSN, base | 3.7e-6 | 31 | 128 | −8.6e-3, +1.1e-2 |
| Z4c, base | 3.5e-6 | 20 | NaN at 109 | −6.1e-5, +5.1e-5 (t = 108) |
| BSSN, `α_driver = 0` | 1.1e-5 | 24 | 128 | −1.2e-2, +1.5e-2 |
| Z4c, `α_driver = 0` | 1.1e-5 | 15 | 128 | −5.8e-4, +9.1e-4 |
| BSSN, `ε_KO = 0.5` | 3.8e-6 | 31 | NaN at 115 | −2.1e-4, +2.1e-4 (t = 112) |
| Z4c, `ε_KO = 0.5` | 3.7e-6 | — | NaN at 93 | −8.1e-5, +7.3e-5 (t = 92) |
| BSSN, `η = 2` | 1.6e-6 | 24 | NaN at 128 | −2.7e-4, +4.1e-4 (t = 124) |
| Z4c, `η = 2` | 1.5e-6 | 16 | NaN at 102 | −6.8e-5, +5.6e-5 (t = 100) |
| BSSN, `α_min = 10⁻²` | — | — | NaN at 16 | — |
| Z4c, `α_min = 10⁻²` | — | — | NaN at 5 | — |
| BSSN, `h = 1/16` | 5.8e-5 | 19 | NaN at 109 | −1.2e-2, +1.7e-2 (t = 108) |
| Z4c, `h = 1/16` | 6.4e-5 | — | NaN at 86 | −6.7e-3, +5.6e-3 (t = 84) |

- **No change removes the mode.** Every run that lasts shows it, with an
  e-folding time of 9–12 M.
- **What changes its amplitude or rate:**
  - `η = 2` lowers its amplitude about 2.5× and its rate a little;
  - `α_driver = 0` slows it most, ×15 in Z4c, and only that Z4c run
    reaches `t = 128`;
  - more dissipation changes nothing but the crash time;
  - a higher lapse floor is much worse.
- **It is a continuum mode, seeded by truncation error.** Halving the
  spacing lowers its amplitude at `t = 32` by 16 (5.8e-5 → 3.7e-6, order 4)
  and leaves its rate as it was (×19 against ×31 over the same interval, the
  coarser run already near its crash).
- **It lives in the constraints, not in the state.** In [2.25, 3) the lapse's
  error stays at 2.4e-5 and the state's at about 2e-3 from `t = 32` to
  `t = 96`, while `M` grows by 700.

**Where it starts** (`levels.csv` of the base runs). Each refinement level
here is a cube shell: L0 is `[64, 128]`, next to the outer boundary, and L5
is `[0, 4]`. The momentum constraint first exceeds 10× its minimum at:

| level | BSSN | Z4c |
|---|---|---|
| L3, [8, 16] | t ≈ 15 | t ≈ 16 |
| L2, [16, 32] | t ≈ 27 | t ≈ 28 |
| L1, [32, 64] | t ≈ 46 | t ≈ 48 |
| L0, [64, 128] | t ≈ 85 | t ≈ 87 |

- **The source is near the hole.** The onset is a front moving outward at
  1–1.5, approaching the lapse's gauge speed `√(fα) → √2`. The region at
  the outer boundary is flat at its truncation level (2e-12) until the front
  arrives at `t ≈ 80`, so the boundary is not the source within these runs:
  anything it sends back reaches the horizon only after `t ≈ 170`.
- **Behind the front every level grows at the same rate,** ×2.3 per 8 M from
  `t ≈ 56`, largest nearest the hole.

The open question is what in this system admits a growing
constraint-violating mode that TreeGH's does not. The candidates:
- the fully advected, `fixAdvectionTerms` gauge;
- the lapse floor's region deep inside;
- the smoothed interior's source, which is not vacuum.

The next tests that would separate them:
- the same hole with McLachlan's un-advected gauge (as
  `~/Cactus/par/ks-mclachlan.par` is written);
- a larger smoothing radius;
- a run whose exterior box excludes the hole altogether.

### The gauge is the cause (added 2026-10-11)

Six more runs (jobs 572771–572776) use the comparison hole and mesh again, in
the layout of the table above:

| run | `M`, t = 32 | ×, 64 → 96 | end | horizon at end |
|---|---|---|---|---|
| BSSN, `ε = 1.4` | 4.7e-6 | 25 | 128 | −6.8e-3, +9.2e-3 |
| Z4c, `ε = 1.4` | 4.1e-6 | 18 | 128 | −4.0e-4, +5.6e-4 |
| **BSSN, un-advected gauge** | 7.6e-5 | **1.0** | 128 | −7.9e-3, +1.9e-2 |
| **Z4c, un-advected gauge** | 8.9e-5 | **0.6** | 128 | −7.9e-4, +8.4e-4 |
| Z4c, `κ₁ = 0.1` | 1.1e-6 | 3.0 | NaN at 109 | −2.0e-5, +2.4e-5 (t = 108) |
| Z4c, `κ₁ = 0.5` | 2.1e-7 | 1.3 | NaN at 109 | +1.2e-6, +7.2e-6 (t = 108) |

- **The growing mode is the fully advected gauge's.** With McLachlan's
  un-advected gauge (`advect_lapse = advect_shift = fix = 0`,
  `ks-mclachlan.par`'s own) it is gone in both formulations:
  - `M` in [2.25, 3) stays at about 1e-5 from `t = 64` to `128`;
  - `H` stays at about 1e-6 everywhere;
  - the lapse leaves its floor (`α_min` rises from `10⁻³` to 0.04–0.05):
    a trumpet forms.

  The price is the usual Γ-driver one. The horizon shrinks in coordinates
  from `r ≈ 1.6–1.8` to `0.2–0.4`, under 10 cells across at `h = 1/32`, and
  its mass and spin degrade with it: Z4c's to 8e-4 by `t = 128`, BSSN's `J` to
  2 %. It needs a finer innermost level, not a different scheme.
- **Strong damping suppresses the mode too.**
  - With the advected gauge, Z4c at `κ₁ = 0.1` grows ×3 instead of ×20.
  - At `κ₁ = 0.5` it grows ×1.3, with the lowest constraints of any run
    (`M` 2e-7) and the horizon Kerr's to 1e-6 and 7e-6 at `t = 108`.
- **The smoothing radius is irrelevant**: `ε = 1.4` grows as `ε = 1` does.
- **A separate failure.** Every Z4c run with the advected gauge, `ε = 1`
  and `α_driver = 1` stops at the same moment, `108 < t ≤ 109`, whatever
  `κ₁` is and however small its constraints are: `max|K̂|` rises toward 28
  with the lapse at its floor. The Z4c runs that did not stop are
  `α_driver = 0`, `ε = 1.4` and the un-advected gauge. This is the `A`
  equation's `Adv[α]/(fα)` at the lapse floor again — the term behind the
  first BSSN blow-up (`CODE.md`, "The lapse's floor") — and not the
  constraints.

## Differences from McLachlan

- **The gauge.** Fully advected with `fixAdvectionTerms` (see above), and
  `α_min = 10⁻³` in `hole_case`.
- **The conformal metric.**
  - `γ̃^{ij}` is the true inverse, where McLachlan uses the adjugate
    (`detgt → 1`, "TODO COMPATIBILITY");
  - `det γ̃ = 1` is actually enforced (McLachlan's `ML_BSSN_Enforce`
    multiplies by `1^{−1/3}`);
  - the two agree once `det γ̃ = 1`.
- **The initial data.**
  - `Γ̃^i` is analytic, not finite differences of `γ̃_ij`;
  - `A`, `B^i` are analytic;
  - there is no `extrapolate-gammas` at the boundary: the Dirichlet ghosts
    are exact.
- **Outer boundary.** Dirichlet, not NewRad.
- **Time.** No subcycling, and prolongation of order `q + 2 = 6` rather than
  5.

## Tests

The suite follows TreeAMR's `TESTING.md` (2026-12-08): three tiers, `quick ⊆
gate ⊆ full`, chosen by `TREEBSSN_TEST_TIER`, and five runs (`CLAUDE.md`,
"Commands", has the commands). The runner is TreeAMR's shared `TreeTests`,
on a budget of three cores (`TREE_TEST_CORES`) under the machine-wide test
lock. TreeBSSN needs two tiers: the gate tier is the whole suite, and the
full tier is the same set, since every file runs in under three minutes and
there is no long evolution, no MPI and no device test.

**Every file runs on its own** after the helpers in `test/helpers/`
(`julia --project=test test/runtests.jl <file>`), so that the suite splits
over processes. Before, the files ran in one process in a fixed order, and
two took definitions from earlier ones:
- `evolution_cases.jl` (`bssn_setup`, `bssn_errors`, `ks_box_case`, `Q`,
  `OPS`), which `runtests.jl` included as a helper between the files, moved
  to `test/helpers/`;
- `kerr_puncture_tests.jl` used `exact_derivatives`,
  `exact_derivatives_z4c`, `GAUGE`, `Z4C` and `exact_state_allocations`
  from `pointwise_tests.jl`, and `type_tests.jl` its import of `SVector`:
  they moved to `test/helpers/exact_derivatives.jl` and
  `test/helpers/common.jl`.

Each file alone passed, in the full tier, before the tiers were assigned.

**The files**, each one's seconds alone on the laptop at one thread, no
forced bounds checks, three at a time (load about 11, 2026-12-08), in the
quick tier and, where it differs, the gate tier:

| File | Quick | Gate | Left to the gate |
|---|---|---|---|
| `stencils_tests` | 6 | | |
| `pointwise_tests` | 93 | 150 | Z4c's field equations as `∂ₜ` of a time-dependent solution |
| `evolution_tests` | 70 | | |
| `unified_tests` | 54 | | |
| `convergence_tests` | 76 | 111 | the Kerr-Schild exterior's convergence on the uniform mesh |
| `symmetry_tests` | 29 | | |
| `driver_tests` | 115 | | |
| `kerr_puncture_tests` | 5 | | (skipped without ThreePunctures) |
| `type_tests` | 16 | 57 | the mesh run at `Float32` |
| `threading_tests` | 57 | 135 | the Z4c run's thread independence |

**What left the quick tier, and why.** The suite is compilation-bound: the
whole suite as the quick tier took 4m45 under `Pkg.test` on three cores
(tests 254 s: groups of 166, 151 and 106 s, then the thread-independence
test, 86 s), inside the five minutes but with no margin, and GitHub's
bounds-checked job is slower. Four second instances moved to the gate, each
of a claim whose first instance stays quick:
- **Z4c's thread independence.** Each of the test's two subprocesses
  compiled and ran BSSN and then Z4c; the quick tier keeps BSSN, the gate
  both (two testsets).
- **The uniform mesh's fourth order.** The refined mesh stays quick: it has
  uniform regions as well as the coarse–fine interface the claim is about.
- **The mesh run at `Float32`.** `TESTING.md` puts the second float type in
  the gate; it compiles the whole scheme again. The algebra at `Float32x2`
  (8 s) stays quick.
- **Z4c's field equations as `∂ₜ`** of the boosted, rotated hole, the
  costliest ForwardDiff compilation after BSSN's. The quick tier still ties
  Z4c's equations to BSSN's term by term (`Θ = 0`, `κ₁ = 0`), and checks
  Kerr-Schild as Z4c's fixed point.

The thread-independence test's subprocess now runs at the run's core budget
(at most four threads, three on the laptop), and `SPAWNING_CORES` is four.

**ThreePunctures.** `kerr_puncture_tests.jl` needs ThreePunctures, which is
unregistered and has no remote, so it cannot be in `test/Project.toml`.
`OPTIONAL_PACKAGES` in `test/test_groups.jl` names it: where ThreePunctures
is not in the environment, the runner replaces the file by a testset holding
one skipped test, named for the file, so that a green tick does not claim
it. It is in the quick tier, and runs wherever ThreePunctures is (a test
environment it was added to by hand, or the default environment in the load
path); on GitHub and in the gate it is skipped.

**Files in `test/` outside the suite.** None is named `*_tests.jl`, so the
check that every test file is in a tier does not count them:
- `gpu_smoke.jl` is a script for a CUDA environment: one right-hand side,
  the limiter and the monitors, and a short `evolve!`, on the CPU and the
  device, printed side by side, then the cost per point ("On a GPU"). It
  has no assertions and needs CUDA, so it is in no tier; and since the
  suite has no device test, the gate has no `jobs/gate-gpu.toml` and the
  local run no Metal half. A device test with assertions, run on CUDA by the
  gate, is future work.
- `hole_runs.jl` is the long-run script (minutes to days, SimWatch), and
  `lapse_profile.jl` a study of the lapse along the axis built on it;
  `simwatch_plots.jl` is `hole_runs.jl`'s helper for SimWatch's thumbnails,
  loaded from the stacked environment `test/plots`.

**The runs**, and their times:

| Run | Where | Time |
|---|---|---|
| local, quick tier | laptop, `Pkg.test()`, 3 cores, load about 11 | 3m22 (tests 196 s: groups of 103, 129 and 87 s, then the thread-independence test, 66 s) |

Before the tiers, every pull request ran the whole suite in one process on
GitHub, at one and four threads and on macOS: 13–15 minutes a job.
