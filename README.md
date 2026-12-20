# `truck-craft`

[![crates.io](https://img.shields.io/crates/v/truck-craft.svg)](https://crates.io/crates/truck-craft)
[![docs.rs](https://img.shields.io/docsrs/truck-craft)](https://docs.rs/truck-craft)
[![CI](https://img.shields.io/github/actions/workflow/status/vantruong-dang/truck-craft/ci.yml?branch=master&label=ci)](https://github.com/vantruong-dang/truck-craft/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/crates/l/truck-craft.svg)](#license)

An open-source Rust CAD kernel: B-rep modeling, NURBS curves and surfaces, meshing and GPU rendering.

## Fork origin

`truck-craft` is an Apache-2.0 fork of [`monstertruck`](https://github.com/virtualritz/monstertruck), which is itself a fork of [`truck`](https://github.com/ricosjp/truck).

Fork lineage: `ricosjp/truck` -> `virtualritz/monstertruck` -> `vantruong-dang/truck-craft`.

The upstream `LICENSE`, `NOTICE` and `ATTRIBUTION.md` are retained in this repository, along with the original copyright lines in every source file. Per-crate parity with upstream is tracked in [`TRUCK-PARITY.md`](TRUCK-PARITY.md); porting rationale is in [`truck-sync.md`](truck-sync.md).

## What this fork adds

- **Workspace modernization** - all crates renamed `truck-*` -> `truck-craft-*`, Rust edition 2024, `wgpu` 29, `just` + GitHub Actions, one shared dependency table.
- **Boolean kernel** - result-shaped `solid::{and, or, difference, symmetric_difference}`, analytic SSI dispatch (plane/cylinder/cone/sphere/torus), NURBS SSI, coplanar imprinting, fail-closed tolerance validation and Antipodal generalized winding numbers for classification.
- **Post-CSG passes** - rolling-ball fillets (per-edge radii, variable radius, chamfer, ridge/custom profiles) and shape healing (seam stripping, closed-face splitting, naked-edge welding) live in their own crates.
- **I/O** - all exchange formats in `truck-craft-io`, one feature per format: STEP read/write, IGES scaffolding. `step-p21` is our published fork of `ruststep`.
- **Ergonomics** - idiomatic naming and CAD terminology throughout, with deprecated aliases so upstream-style code keeps compiling.

## Usage

Every `truck-craft-*` crate is released in lockstep and shares one version number; internal dependencies are pinned to the same minor, so mixing versions across a release boundary is unsupported.

```bash
cargo add truck-craft
# or granular:
cargo add truck-craft-modeling truck-craft-solid truck-craft-meshing
```

The facade defaults to `modeling` + `meshing`. Enable `solid` and `step` explicitly:

```toml
truck-craft = { version = "0.4", features = ["solid", "step"] }
```

## Building and testing

The workspace pins Rust `1.100.1` (`rust-version` in `Cargo.toml`).

```bash
cargo test                    # default-members: every crate except render
cargo test --workspace --exclude truck-craft-render
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

`just` wraps the same gates plus the GPU and wasm suites:

```bash
just fmt-check     # formatting
just lint-check    # clippy, warnings as errors
just test-cpu      # CPU kernel crates (nextest)
just test-doc      # doctests
just test-gpu      # GPU crates, requires a GPU
just wasm-test     # wasm32 build + JS tests
```

`truck-craft-render` is excluded from the default members because its legacy wgpu fixture does not run headless; run it explicitly with `cargo test -p truck-craft-render`.

## Architecture

The kernel is split into independent crates so a caller compiles only what it needs.

### Core & geometry

- [`truck-craft-core`](truck-craft-core/) - linear algebra, tolerances, bounding boxes, hashing.
- [`truck-craft-derive`](truck-craft-derive/) - derive macros for geometric and STEP traits.
- [`truck-craft-traits`](truck-craft-traits/) - the geometric trait family, including the scalar-generic `v2` successor.
- [`truck-craft-geometry`](truck-craft-geometry/) - knot vectors, B-splines, NURBS, T-splines, analytic surfaces and SSI.

### Topology & modeling

- [`truck-craft-topology`](truck-craft-topology/) - vertices, edges, wires, faces, shells, solids and their compressed forms.
- [`truck-craft-modeling`](truck-craft-modeling/) - builder, sweeps and primitives.
- [`truck-craft-solid`](truck-craft-solid/) - boolean operations on solids.
- [`truck-craft-fillet`](truck-craft-fillet/) - rolling-ball fillets and chamfers, post-CSG.
- [`truck-craft-healing`](truck-craft-healing/) - shape healing for imported solids, post-CSG.
- [`truck-craft-assembly`](truck-craft-assembly/) - DAG-structured assemblies.

### Meshing & rendering

- [`truck-craft-mesh`](truck-craft-mesh/) - polygon and structured mesh data structures.
- [`truck-craft-meshing`](truck-craft-meshing/) - tessellation and meshing of B-rep shapes.
- [`truck-craft-gpu`](truck-craft-gpu/) - `wgpu` device wrapper.
- [`truck-craft-render`](truck-craft-render/) - shape and mesh visualization.

### I/O & bindings

- [`truck-craft-io`](truck-craft-io/) - CAD exchange formats, one feature per format: STEP (read/write, on by default), IGES scaffolding.
- [`truck-craft-step`](truck-craft-step/) - **deprecated**, a re-export of `truck-craft-io`'s `step` module.
- [`truck-craft-wasm`](truck-craft-wasm/) - WebAssembly/JavaScript bindings.

The `truck-craft` facade crate re-exports all of the above behind feature flags.

## License

Apache License 2.0. See [`LICENSE`](LICENSE); upstream attribution is recorded in [`NOTICE`](NOTICE) and [`ATTRIBUTION.md`](ATTRIBUTION.md).
