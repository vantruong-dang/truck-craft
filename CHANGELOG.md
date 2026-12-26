# Changelog

All notable changes to `truck-craft` are documented in this file. All published
crates share the current `0.1.2` version.

## [0.1.2] - 2026-12-26

### Changed

- **Toolchain and packaging:** moved the workspace to Rust `1.101.0`, adopted
  the `1.101` lints and `#[optimize]` hot/cold hints, and enabled
  `trim-paths = "all"` for reproducible release artifacts.
- **Booleans and SSI:** added conservative BVH broad-phase and hybrid
  classification (on-demand winding classification, tangent-union closure,
  deterministic unit-box scale normalization), stabilized pole tessellation and
  parallel sheet refinement, and restored isolated tangency points in
  torus–ellipsoid SSI.
- **Shelling:** shared the fail-closed Boolean post-audit with `shell_solid`
  (`deterministic_sum`, signed-volume positivity, double-cover/inverted-shell
  winding checks) and reject degenerate 0D/1D offset contacts such as
  `box-hole` at `ratio = 1.0` with `Err(WallTooThick)`.
- **Verification:** Paper 1 chained-Boolean invariance now runs on real-scale
  solids with normalized measurement, law pairs use B-Rep volume integration,
  and 0D/1D contact intersections follow the `EmptyOutputShell` contract.

## [0.1.1] - 2026-12-22

### Changed

- **Workspace layout:** removed `truck-craft-render` and organized all 18
  crates into `crates/`.
- **Geometry and STEP fidelity:** stabilized antipodal revolution angles with
  `atan2`, kept `RevolutionSurface` large-sphere (`R = 500..10_000`) shells
  consistent, emitted exact STEP `CIRCLE` entities with tightened
  `ParameterCurve` endpoint anchoring, made STEP `same_sense` orientation-aware,
  and removed degenerate zero-area on-axis revolution faces. Fixes `horn-torus`,
  `torus-hollowed`, `abc-0008`/`0035`, and the two-pass revolved round-trip.
- **Booleans:** resolved strict-interior partial coplanar box overlaps
  (`boxes-common/cut/union`) and curved half-solid seam cuts (`hemisphere`,
  `half-torus`), restoring 0 regressions across all multi-oracle suites.

## [0.1.0] - 2026-12-21

### Added

- **Core kernel:** deterministic, fail-closed pure-Rust B-Rep kernel targeting
  Rust `1.100.1` (`unsafe_code = "forbid"`), native and `wasm32` with an 8 MiB
  stack budget.
- **Geometry and topology:** analytic and NURBS surface-surface intersection,
  exact rational curves and surfaces, Antipodal 3D generalized winding numbers,
  and B-Rep topology with compressed-shell support.
- **Modeling and solids:** sweeps, lofts, primitives, tessellation, and
  exact/GWN-assisted boolean operations (`and`, `or`, `difference`, normalized
  variants).
- **Post-CSG operations:** rolling-ball fillets and chamfers including
  simultaneous multi-edge vertex blends (trihedral and all-12 box corners),
  shape healing with GWN orientation repair, and solid shelling for analytic
  and NURBS bodies.
- **Exchange and tooling:** STEP and IGES I/O, DAG assemblies, the `truck-craft`
  facade crate, `wasm32` bindings, verification utilities, and the
  `truck-craft-bench` benchmark harness.
- **Packaging and CI:** Apache-2.0 licensing with `NOTICE` and `ATTRIBUTION.md`
  bundled in every published crate, pinned Rust toolchain, formatting/lint/test
  workflows, and `wasm32-unknown-unknown` build verification.
