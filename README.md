# Project 73 — Intrinsic Geometric Set-Inversion & Gauss–Codazzi Global Spectral Disambiguation

`GC-Global` is a **certified set-inversion solver** for tensor-field observations. Input is a grid of
symmetric 2×2 tensors `Y ∈ R^{2×2}` (with `Y12 ≠ 0` allowed, i.e. the principal axes are obliquely
oriented); output is a **certified interval for one global constant `C`**, per-node magnitude
intervals, and certified bounds on downstream quantities (total normal force `F`, contact centroid
`(x_c, y_c)`). When the observation cannot support a certificate, the solver **abstains** instead of
guessing.

The pipeline is four modules: **M1** exact-rational non-diagonal tensor gate → **M2** component-level
Codazzi difference graph with Bellman–Ford/SPFA → **M3** global-constant interval intersection with
back-substitution → **M4** kernel-spectrum enclosure LP (OE-LP) for force and Charnes–Cooper centroid
certification.

The solver and its benchmarks are **frozen**: `pytest` → **103 passed**; `run_acceptance.py` → **5/5 PASS**.
(V2.0 upgrade added exact rational dual certificates, the joint outer-envelope LP and the physical
safety threshold rule; every previously frozen benchmark CSV is byte-identical to the release
commit — see [V2.0 additions](#v20-additions-formal-certificate-joint-lp-and-safety-threshold).)

> **Honest scope.** GC achieves 100 % coverage on both independent nonlinear FEM ranges, but its
> abstention rate is often also 100 %. Its strongest result — a non-trivial certificate with
> `F_LB > 0` — holds **only** on the composite electronic-skin regimes A/B (30/30), not on the bare
> shell and not under non-isometric deformation. Full negative results are listed in
> [`docs/P73_ALGO_EXPERIMENTS_HANDOFF_FOR_WRITING.md`](docs/P73_ALGO_EXPERIMENTS_HANDOFF_FOR_WRITING.md) §4.
> This is computational mechanics and formal certification work; no physical bench test and no public
> real-world dataset were used.

---

## Repository layout

```
gcglobal/                     solver package (v1.2.0)
├── tensors.py                 M1  TensorField, exact rational gate, λ(T) enclosure
├── dcs.py                    M1' dual-branch certificate (∧ merge rule)
├── codazzi.py                M2  component-level Codazzi differences, edge graph, Bellman–Ford/SPFA
├── intervals.py              M3  interval arithmetic, global-C intersection
├── globalc.py                M3' back-substitution C → per-node magnitude intervals
├── downstream.py             M4  OE-LP force + centroid, exact rational dual certificates,
│                                 three-valued physical safety threshold
├── jointlp.py                M4' joint LP over (q, p): graph arcs + spectral box + kernel
├── solver.py                 pipeline orchestration, SolveOptions, verdict state machine
├── synthetic.py              synthetic analytic fields for verification
├── verify.py                 independent cross-checks (numpy front end vs Fraction back end)
├── acceptance.py             5 acceptance scenarios
└── __init__.py               public API

benchmarks/                   two independent nonlinear FEM ranges + control studies + V2 diagnostics
├── shell_fem.py              range 1 — bare single-layer shell (Q1 membrane + BFS C1 bending)
├── fem_generator.py          range 1 calibration pool, sample generator, regime definitions
├── run_benchmarks.py         range 1 seven-method table  → raw_results.csv / results_summary.csv
├── composite_skin_fem.py     range 2 — composite electronic skin (nonlinear plate + soft layer)
├── composite_generator.py    range 2 calibration / domain gap / sample generator
├── run_composite.py          range 2 seven-method table  → composite_*.csv
├── gauge_ablation.py         scalarization ablation, v1 box LP  and  --v2 OE-LP
├── run_prop2_sweep.py        Proposition 2, 6 ε × 7 K_max closed-loop comparison
├── joint_lp_diagnostic.py    V2: layered vs joint LP vs +1 anchor vs bilayer  → joint_lp_diagnostic*.csv
├── safety_threshold_curve.py V2: physical F_safe sweep on composite A/B → safety_threshold_curve.csv
└── diagnostics/              read-only root-cause scripts (missing-truth, A/B scan, matrix printer)

tests/                        103 tests (89 release + 14 V2: certificates + joint LP)
docs/                         paper-writing handoff (see below)
run_acceptance.py             end-to-end acceptance runner (5 scenarios)
demo.py                       minimal usage example
```

### Frozen result tables (`benchmarks/*.csv`)

| File | Content |
|---|---|
| `raw_results.csv` | bare-shell seven-method per-sample records |
| `results_summary.csv` | bare-shell per-regime summary |
| `noniso_phase_sweep.csv` | non-isometric phase sweep (bare shell) |
| `gauge_ablation.csv` | scalarization ablation, v1 box LP |
| `gauge_ablation_v2.csv` | same ablation with kernel-spectrum enclosure (OE-LP) |
| `noniso_prop2_comparison.csv` | Proposition 2, 42-point naive vs robust budget |
| `composite_raw_results.csv` | composite electronic-skin per-sample records |
| `composite_results_summary.csv` | composite electronic-skin per-regime summary |
| `joint_lp_diagnostic.csv` | **V2** per-frame, per-scheme (layered / joint / anchor / bilayer) records |
| `joint_lp_diagnostic_summary.csv` | **V2** per-regime aggregates of the four schemes |
| `safety_threshold_curve.csv` | **V2** physical `F_safe/F_true` sweep, three-valued decisions |

The first eight files are **byte-frozen inputs to the paper**. Do not regenerate them; verify them
instead (see *Integrity* below). The three V2 files are additive diagnostics produced by new
scripts and never overwrite a frozen table.

---

## Quick start

```bash
# 1) full test suite (expected: 103 passed)
python -m pytest tests -q

# 2) end-to-end acceptance (expected: 5/5 PASS), prints only, writes no CSV
python run_acceptance.py

# 3) minimal API demo
python demo.py
```

Recorded environment for the frozen results: Python 3.13.14, NumPy 2.5.4, SciPy 1.18.1, Windows,
HiGHS via `scipy.optimize.linprog`.

Benchmark tables are reproduced with (these **overwrite** the frozen CSVs — only run them if you
intend to regenerate, e.g. into a separate working copy):

```bash
python -m benchmarks.run_benchmarks      # range 1
python -m benchmarks.run_composite       # range 2
python -m benchmarks.run_prop2_sweep     # Proposition 2, 42 points
python -m benchmarks.gauge_ablation      # v1  -> gauge_ablation.csv
python -m benchmarks.gauge_ablation --v2 # v2  -> gauge_ablation_v2.csv
```

---

## V2.0 additions (formal certificate, joint LP and safety threshold)

Three upgrades close the referee points on the formal chain, the 6–9× composite band and the
confused safety criterion. **No frozen CSV was modified.**

1. **Exact rational dual certificates** (`gcglobal/downstream.py`).  Every reported force and
   centroid bound is backed by a `DualCertificate`: the HiGHS dual multipliers (`-marginals`) are
   converted to `fractions.Fraction`, invalid negative components are clipped, the candidate is
   repaired by the exact scaling factor chosen in the feasible `λ` interval (and, for zero-cost
   variables, by the rigorous per-variable upper-bound identity `min_{lb<=z<=ub} gᵀz = Σ min(g_j lb_j, g_j ub_j)`),
   and the resulting weak-duality bound `bound` is exact.  The float exposed (`f_lb`/`f_ub`) is its
   outward rounding; the gap to the float LP optimum is reported as `gap` / `rel_gap`.  The four
   Charnes–Cooper centroid optima carry the same certificate (`rational_ok` is True only when all
   six certificates of a frame are closed).
   Typical measured gap: layered force LP `rel_gap` median `7.9e-5` (max `3.6e-3`); joint LP
   `rel_gap` median `7.2e-3` (max `3.4e-2`, because the 64 zero-cost `q` variables pay the
   upper-bound correction); centroid certificates `≤ 1e-15`.
2. **Joint LP and the minimal-extra-information hierarchy** (`gcglobal/jointlp.py`,
   `benchmarks/joint_lp_diagnostic.py`).  On composite A/B (30 test frames each) the four schemes
   give median `F_UB/F_LB` (`layered / joint / anchor / bilayer`):
   **A 9.14 / 9.28 / 7.53 (80 % certified) / 6.68**, **B 6.03 / 6.07 / 5.16 (83 % certified) / 4.85**.
   The joint LP optimum equals the layered box optimum to `1e-13`: on this specimen the graph
   budgets (`w_e ≈ 4 δ_tot`, envelope width ≈ `28 × 2δ_tot`) are inactive, so the 6–9× band is
   *not* a layering-loss artifact but the information-theoretic limit of a single-layer static
   observation with `δ_tot/q_max = 0.36` (A) / `0.27` (B).  A literal hard anchor `q(u_ref)=0`
   is infeasible on 60/60 frames (strictly positive spreading kernel, `min G0 = 0.046`).
3. **Physical safety threshold decoupled from interval width** (`certify_safety_threshold`).
   `r_safe` now only labels the separation band; the physical decision is the three-valued
   `CERTIFIED_SAFE / CERTIFIED_UNSAFE / ABSTAIN` at `F_safe`.  Sweeping `F_safe/F_true` over
   `{0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0}` (`benchmarks/safety_threshold_curve.csv`): 0 false-safe
   accepts wherever any accept occurs (rate `N/A` when nothing is accepted), accept rate rises from
   0 at `≤1.5` to 1.0 at `10`, and every band covers the truth (30/30).  The noisy single-component
   label is now `SINGLE_COMPONENT`; no `UNIQUE` label remains in the code or tests.

Reproduce:

```bash
python -m benchmarks.joint_lp_diagnostic    # writes joint_lp_diagnostic*.csv (new files only)
python -m benchmarks.safety_threshold_curve # writes safety_threshold_curve.csv (new file only)
```

---

## Documentation index

| Document | Purpose |
|---|---|
| [`docs/P73_ALGO_EXPERIMENTS_HANDOFF_FOR_WRITING.md`](docs/P73_ALGO_EXPERIMENTS_HANDOFF_FOR_WRITING.md) | **Main handoff.** M1–M4 pseudocode and state machine, enclosure-before-projection discipline, complexity decomposition, both FEM ranges, five quantitative result groups, six limitations, Figures 1–5 → CSV column mapping, reproduction commands, SHA-256 ledger. Written so a co-author can draft Methods / Results / Discussion **without reading the source**. |
| [`docs/prop2_42point_matrix.md`](docs/prop2_42point_matrix.md) | The 6 ε_stretch × 7 K_max grid expanded point-by-point (naive vs Proposition 2), ready for a paper appendix. |
| [`docs/acceptance_run_2026-12-12.txt`](docs/acceptance_run_2026-12-12.txt) | Full `run_acceptance.py` output, 5/5 PASS. |
| [`docs/pytest_run_2026-12-12.txt`](docs/pytest_run_2026-12-12.txt) | Full `pytest` output, 89 passed. |

Key numbers a writer will need immediately: bare-shell scalarization misses the truth on **8/30**
frames (26.7 %) and OE-LP reduces that to **0/30**, at the cost of a 7.28× band and 100 % abstention
(regime C degenerates to unbounded). Proposition 2 removes **11/42 → 0/42** false-safe points (worst
naive over-estimate `F_LB/F_true = 2832.8×`) but leaves `F_LB = 0` on all 42 points. On the composite
skin, `GC-A/GC-B` reach `F_LB > 0` on 30/30 frames in regimes A/B while `NLS` degrades to 0.867
false-safe in regime C.

---

## Integrity

Two complementary checksums are shipped:

```bash
# full-repository snapshot for this release commit (every tracked file except itself)
sha256sum -c SHA256SUMS.txt

# the 44 immutable inputs (10 frozen CSVs, solver modules, benchmark scripts, tests, captures)
sha256sum -c docs/SHA256SUMS.txt
```

`docs/SHA256SUMS.txt` is the ledger cited by the handoff document and is itself frozen; the
top-level `SHA256SUMS.txt` is a superset snapshot of all 62 tracked files, additionally covering
this README, `.gitignore`, `.gitattributes` and the two `docs/*.md` deliverables. Line-ending
conversion is disabled repository-wide (`.gitattributes`: `* -text`), so a clone on any platform
gets the exact bytes that produced these checksums.
