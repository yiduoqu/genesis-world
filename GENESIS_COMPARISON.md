# DiagGen Genesis vs Original Genesis - Comparison Report

Comparison of the engine DiagGen actually simulates with (the fork vendored in their repo) and this
repository's upstream Genesis. All findings below were measured directly against the two trees: the fork on
Arrhenius at `work/diaggen/third_party/genesis-world` (commit `3d2d377`, "Vendor pipeline dependencies",
dated 2026-09-22) and this repo at `C:\Users\docto\Documents\GitHub\genesis-world` (HEAD `0796d276` of
2026-08-18, post-#3243). The fork is newer than the local upstream HEAD, contrary to the naive assumption.

## Identity

| | Fork (DiagGen) | This repo (upstream) |
|---|---|---|
| Version | `1.2.0` | `1.3.3` |
| Source | `github.com/diaggen/diaggen`, bundled under `third_party/genesis-world` | upstream Genesis checkout, editable install |
| Commit | `3d2d377` (single commit on top of their vendored tree) | `0796d276` (active development, 3200+ PRs) |
| Role in our workflow | Physics authority: every drop test runs under it via `venv_diag` | Reference/IDE tree; its pyrender is used for the local render pass fallback |

The fork is a **snapshot fork**: one vendoring commit dated 2026-09-22, not a branch tracking upstream.
It has diverged substantially from the 2026-08-18 local HEAD in both directions since then, especially in
the FEM/contact engine.

## Concrete divergence measured

### Scale of the changes (measured 2026-10-20, against fork commit 3d2d377 of 2026-09-22 and local HEAD 0796d276 of 2026-08-18)

| Module | Fork | Upstream | Delta |
|---|---|---|---|
| `engine/solvers/fem_solver.py` | 3391 lines, 138 defs, 77 kernels/funcs | 1595 lines | +2.1x, entirely rewritten around an implicit solver |
| `engine/solvers/fem_coarse_space.py` | 234 lines (new file) | absent | new: graph-based coarse-space for FEM |
| `engine/couplers/sap_coupler.py` | 10 998 lines | 3924 lines | +2.8x: rigid-FEM contact, vertex constraints, snap constraints |
| `options/solvers.py` | 1013 lines | 937 lines | fork adds ~80 lines of new solver knobs |
| `utils/` | adds `cudss_sparse.py`, `heterogeneous_materials.py` | those absent | new utilities |
| examples | 26 | 18 | fork includes a `validation/` set (e.g. `clawhauser_tetmesh_drop.py`) |
| tests | 51 files | (upstream suite) | fork carries targeted FEM/heterogeneous/contact tests |

### Feature groups unique to the fork (not in upstream 1.3.3)

1. **Implicit FEM solver as the primary path.** The fork rewrote `fem_solver.py` around a
   Newton + PCG implicit solve with a per-vertex block-Jacobi preconditioner
   (`n_newton_iterations`, `n_pcg_iterations`, `use_implicit_solver` options). Upstream remains
   explicit-by-default; the fork's implicit path is what DiagGen's diagnostic bodies are tuned for.
2. **Rigid-mode deflation.** `enable_rigid_mode_deflation` (fork-only option): augments the
   per-vertex preconditioner with six rigid modes per body - a per-component 6x6 coarse block
   (fields `rigid_mode_basis`, `rigid_mode_coarse_matrix`, etc., ~20 kernel entries in
   `fem_solver.py`). Purpose: mixed-stiffness volumes (soft Silicone + rigid hardware in one
   tet mesh) stall the plain block-Jacobi preconditioner; deflation restores bulk motion.
   Note: our A/B showed this option currently has zero effect on the sneaker trajectory
   (bit-identical with it off), meaning it is not exercised by our scene's contact path - a
   silent option, worth flagging upstream.
3. **Per-tetrahedron heterogeneous materials.** `FEM.HeterogeneousMaterial` +
   `utils/heterogeneous_materials.py`: per-element E/nu/density fields read from an npz
   (`tet_E_nu`, `tet_density`, `tet_part_labels`), with `part_*` per-part summaries. Upstream
   has no such material; this is the mechanism that makes a single-Entity multi-material body
   possible (parts share the tet mesh, so part interfaces cannot separate under tension).
   The fork tests it (`tests/test_heterogeneous_materials.py`,
   `test_fem_heterogeneous_precision.py`, `test_surface_heterogeneous_materials.py`).
4. **Rigid-FEM contact + vertex constraints in sap_coupler.** The fork's SAP coupler carries
   rigid-FEM contact blocks, `enable_vertex_constraints` machinery, and
   `max_rigid_fem_snap_constraints` (snap constraints). Upstream's coupler is 1/3 the size with
   none of these code paths.
5. **`genesis/live/` subsystem.** A server/session/`snapshots`/`actions`/`capabilities`
   protocol plus `static_diagnostic_renderer`, `visual_overlay`, `visual_telemetry`,
   `triptych`. This is DiagGen's diagnostic harness: `live/session.py` is where their episode
   config (`fem_options = {"enable_vertex_constraints": True}` etc.) gets injected. Upstream
   has no `live/` package at all.
6. **CUDA sparse backend.** `utils/cudss_sparse.py` (NVIDIA cuDSS) - not in upstream.

### Features in upstream 1.3.3 missing from the fork (1.2.0 snapshot)

- Upstream work later than the vendoring date (2026-09-22): five weeks of upstream development
  after 2026-09-22 is absent from the fork, including fixes that postdate #3241..#3243.
- Upstream's `fem_solver.py` is the *older* architecture: smaller and explicit-method oriented.
  The local upstream HEAD is one month older than the fork's vendoring date, so upstream-only content
  comprises both earlier commits predating 2026-08-18 that DiagGen dropped when vendoring, and any
  upstream work after 2026-09-22. The direction is read accordingly.

## API surfaces we depend on, side by side

Our scripts run under the fork with occasional import fallbacks to whatever Genesis is installed.
Behavior differences encountered in practice:

| Symbol | Fork | Upstream (this repo) |
|---|---|---|
| `FEM.Elastic(heterogeneous=...)` | supported (per-tet E/nu/rho) | absent - multi-part bodies require one Entity per part (`diaggen_asset_drop_test.py` approach) |
| `FEMOptions.enable_rigid_mode_deflation` | exists, plumbable | absent (upstream `FEMOptions` has no such field) |
| `FEMOptions.enable_vertex_constraints` | meaningful gate: enables implicit-solver vertex constraints; required for advanced FEM features | absent or different meaning |
| `OffscreenRenderer.render(...)` | extended signature: `excluded_nodes`, `active_nodes`, `render_pass="rgb"` | shorter signature: `seg_node_map`, flags only; no `active_nodes`/`render_pass` |
| `pyrender.JITRenderer` import path | `genesis.ext.pyrender.jit_render` (stable) | same path, but the surrounding fork extensions are larger |
| `gs._initialized` guard | needed before OffscreenRenderer creation (fork logs through gs.logger) | same requirement |
| Floor default | `create_plane` textures with `textures/checker.png`, 1 tile per meter | identical convention (this repo copies it) |

The last row matters for our render pass: it must recreate the fork's default look (checkered
floor, per-meter tiles) because our states npz carries no scene info - only vertex positions.

## Behavioral divergence found during our drop tests (not in any changelog)

These are defects/quirks we *proved* live, all in the fork's implicit solver, all reproducible
with scripts in `testing/`:

1. **Truncates free-fall momentum at small dt.** With the floor removed entirely (`--no-floor`,
   dt=1e-2, no contact possible), the body free-falls ~1 s to ~1 m/s then stops in mid-air
   (CoM frozen to 1.3 mm over the next 7 s). Under-convergence rules out: 8 Newton/2000 PCG
   reproduces the stall. At dt=1e-2 with a simpler material the same solver integrates gravity
   correctly, so the defect sits in the implicit-solve internals (gravity/body-force increment
   or its preconditioner interplay). Upstream Genesis was never tested against this scenario,
   so we cannot claim upstream is immune - but upstream's FEM solver is a different code path
   entirely, so the defect is fork-specific by construction.
2. **Anchored diagnostic bias.** The fork's own test episodes (`live/session.py`) pin bodies
   and run 0.1 s windows, so none of their pipelines exercise free-fall or long-horizon toppling;
   the defect above is invisible in their test suite. Our `test_clawhauser_tetmesh_drop`
   style validation runs are the counterexample.
3. **Rigid-mode deflation is a no-op on our scene.** With deflation ON vs OFF the recorded
   trajectory is bit-identical. Either the coupling path that uses the coarse mode basis never
   activates for our entity, or the option is silently gated. Worth an upstream question.

## Why the split matters for the project

- **Physics fidelity claims must name the engine.** DiagGen-parity numbers (dt, material
  recipe, camera recipe) are only meaningful under the fork (v1.2.0 + their implicit solver).
  Anything re-run under upstream 1.3.3 is a different solver and cannot be compared
  element-for-element.
- **Rendering is upstream-compatible but engine-tuned.** Our `diaggen_asset_render.py` runs
  physics-free off the states npz, under either engine; it reproduces the fork's default look
  (checker.png floor at 1 tile/m) by construction rather than by importing their scene.
- **Bisecting a physics bug requires the fork's repo, not upstream.** All FEM solving, contact
  coupling and material-field handling involved in our drop tests lives in the fork's 34-kLoC
  `fem_solver.py` / 11-kLoC `sap_coupler.py`; upstream's copies of those files are different
  programs wearing the same names.

## Practical guardrails going forward

1. Treat the fork as a pinned engine: record its commit hash with every published result.
2. Never "fix" physics by editing the fork ad hoc on the node; stage script-level changes from
   this repo, and route engine-level findings into a patch or upstream report.
3. When upstream gains a feature the fork lacks (or vice versa), re-check the API-compat table
   above before assuming a script is portable between engines.
4. The momentum-truncation defect (item 1 under "Behavioral divergence") is the highest-value
   target at the engine level; its minimal repro is our drop script with `--no-floor` at
   dt=1e-2 (30-40 s of runtime on one GPU).
