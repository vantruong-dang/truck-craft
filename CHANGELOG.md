# Changelog

All notable changes to `truck-craft` are documented in this file. This is the
first public release of the `truck-craft` crate family; all crates share the
`0.1.0` version.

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
