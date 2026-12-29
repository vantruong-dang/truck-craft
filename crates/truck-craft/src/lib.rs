//! **A deterministic, fail-closed, pure-Rust B-Rep CAD kernel — built for native apps and WebAssembly.**
//!
//! # Why `truck-craft` Exists
//!
//! Open-source CAD has long been stuck in a painful trade-off. Legacy C++ kernels like OpenCASCADE are battle-tested but heavy, hard to compile cleanly to WASM, and sensitive to platform drift. Pure-Rust B-Rep kernels are clean and embeddable, yet real-world models quickly expose their sharp edges: silent boolean no-ops, inside-out shells on dirty STEP files, and missing solid-modeling staples like multi-radius corner blends or curved shelling.
//!
//! `truck-craft` forks `ricosjp/truck` (via `virtualritz/monstertruck`) and rebuilds the hard geometry layers around **one uncompromising contract**: *return a watertight, bit-exact, geometrically verified B-Rep solid — or fail closed with a typed error.*
//!
//! # Four Breakthroughs in `v0.1.2`
//!
//! 1. **Single-Call Multi-Radius $G^1$ Vertex Blends (`r1 ≠ r2 ≠ r3`)** — Blend three distinct radii like `(3, 5, 8)` at a single corner in one call with rational Bézier degree-7 patches (`G1 ≤ 0.9974°`, max triangle aspect `≤ 54.1`), arbitrary convex trihedral corners (`60°` prisms), and **all 12 edges of a box simultaneously**.
//! 2. **Analytic & NURBS Solid Shelling (`1.3×–49×` faster)** — Hollow planar solids in **`1.4–4.5 ms`** (`23×–49×` faster than SolidCraft `0.68.0`), catch wall-thickness overflow cleanly (`14.9 mm` pass / `15.1 mm` `Err(WallTooThick)`), and **shell wavy NURBS surfaces** (`watertight 0/0/0`, `SI == 0`) where SolidCraft `0.68.0` refuses lofted/swept faces.
//! 3. **Antipodal 3D Generalized Winding Numbers in the Core (SIGGRAPH 2026)** — Live inside `geometry`, `healing`, and `shelling`, fixing inverted/nested dirty-STEP shells (`abc-0006/0008/0035` all `0/0/0`) and staying sign-stable across `1e-5..1e5` scale.
//! 4. **Zero `unsafe`, `< 8 MiB` WASM, Multi-Oracle Audited** — `#![forbid(unsafe_code)]`, bit-exact determinism (`BTreeMap` / `FxBuildHasher`), **`119/119` `jyviko/ssi-corpus`** (`1.182e-10 mm` max gap), and an independent red-team harness cross-checking every release against **SolidCraft `0.68.0`**, **Gmsh linear + order-2**, and **metamorphic invariance** (`0.01×–100×` scale + 3D rotation).
//!
//! # Quick Start
//!
//! Requires Rust `1.101.0+`. Add `truck-craft` to your `Cargo.toml`:
//!
//! ```toml
//! [dependencies]
//! truck-craft = { version = "0.1.2", features = ["solid"] }
//! ```
//!
//! ```rust
//! # #[cfg(not(feature = "solid"))]
//! # fn main() {}
//! # #[cfg(feature = "solid")]
//! # fn main() {
//! use truck_craft::modeling::*;
//! use truck_craft::shell_solid;
//!
//! let block: Solid = primitive::cuboid(BoundingBox::from_iter([
//!     Point3::new(0.0, 0.0, 0.0),
//!     Point3::new(20.0, 20.0, 10.0),
//! ]));
//! let top = block
//!     .face_iter()
//!     .find(|f| f.vertex_iter().all(|v| v.point().z > 5.0))
//!     .expect("top face")
//!     .id();
//!
//! let hollow = shell_solid(&block, &[top], 1.5).expect("shelled solid");
//! assert_eq!(hollow.face_iter().count(), 11);
//! # }
//! ```
//!
//! # How `truck-craft` Compares
//!
//! Bold cells highlight where `truck-craft v0.1.2` matches or leads peer open-source kernels; unbolded gaps are our exact roadmap for `v0.2.0+`.
//!
//! | Criterion | `truck-craft v0.1.2` | `monstertruck` / `truck` | SolidCraft `0.68.0` | OpenCASCADE `8.x` |
//! | --- | --- | --- | --- | --- |
//! | **Stack & Safety** | **Pure Rust (`unsafe_code = "forbid"`)** | Pure Rust | **Pure Rust** (`truck`-derived + `solidcore`) | C++ |
//! | **License & Embeddability** | **Apache-2.0**, **WASM `< 8 MiB` stack** | Apache-2.0, partial WASM | **MIT OR Apache-2.0**, browser + desktop | LGPL-2.1, heavy Emscripten |
//! | **Determinism** | **Bit-exact** (verified across repeated runs) | Best-effort | Deterministic | Platform-sensitive |
//! | **3-Edge Unequal Fillet (`r1 ≠ r2 ≠ r3`)** | **Yes — 1 call (`G1 < 1°`), all-12 box & 60° prism** | No | 1 radius per corner call | Yes |
//! | **Analytic Solid Shelling** | **5/5 verified, `1.3×–49×` faster (`1.4–216.8 ms`)** | No | Yes (`88–288 ms`) | Yes |
//! | **NURBS / Curved Shelling** | **Yes — watertight `0/0/0`, `SI == 0` (`90.4 ms`)** | No | Refuses lofted/swept NURBS | Yes |
//! | **Verification** | **SolidCraft + Gmsh + Antipodal GWN + Analytic $G^1$ + Metamorphic** | Unit tests | `kernel-rig` + mutation tests | TCL Draw `testgrid` |
//! | **Tangent Overlap & Valence ≥ 4 Fillets** | Partial (fail-closed; `v0.2.0` target) | No | Partial | **Mature** |
//!
//! <details>
//! <summary><strong>Full v0.1.1 Multi-Oracle Scoreboard & Head-to-Head Numbers</strong> (116/128 adversarial + 119/119 SSI, 0 regressions)</summary>
//!
//! ## Release Scoreboard (`dev/geometry-redteam`, Release, `--oracles --ssi-corpus`)
//!
//! | Suite | Scope | Result | Verified Highlights |
//! | --- | --- | ---: | --- |
//! | **Suites A–F** | Primitives, coplanar, analytic/curved SSI, chained Booleans, fuzzing | **66 / 66** (100%) | Zero coplanar/seam regressions; bit-exact determinism |
//! | **`jyviko/ssi-corpus`** | 49 analytic + 70 NURBS (`y23_*`) SSI benchmarks | **119 / 119** (100%) | Max pcurve-to-3D gap **`1.182e-10 mm`** (`c2n_quartic_circle`) |
//! | **Suite G** | Real-world dirty STEP / ABC cuts | **8 / 10** | `abc-0006`, `abc-0008`, `abc-0035` pass Antipodal GWN `0/0/0` |
//! | **Suite H** | Multi-edge Vertex Blend & Shelling | **16 / 19** | **6/6 shelling PASS**; `(5,5,5)`, `(5,5,10)`, `(3,5,8)`, 60° prism & all-12 box PASS |
//! | **Suite I** | Research adversarial (SSI, JCDE tessellation, `brep-bench` probes) | **16 / 21** | 3/3 JCDE `SI == 0` tessellation cases & curved-grid stress PASS |
//! | **Suite K** | Multi-stage CAD acid tests | **2 / 4** | 4-stage `block → hole → blend → pocket` & 3-stage `NURBS loft → cut → recut` PASS |
//! | **Suite M** | Architectural massing (`MassingCraft`) | **8 / 8** (100%) | Stepped tower, B-spline loft core cut, spherical dome cut |
//!
//! External benchmark runners on `truck-craft 0.1.1` (crates.io): [`bmander/brep-bench`](https://github.com/bmander/brep-bench/pull/410) **83 pass / 5 wrong / 34 refused** on 122 implemented cases (582 stubs, 1 locked on the 705-case suite; baseline was 30 pass / 20 wrong on 75 cases at `0.1.0`, and 54 pass / 4 wrong on the same 75 cases at `0.1.1`); [`theironchef/cad-acid-tests`](https://github.com/theironchef/cad-acid-tests/pull/3) **15 / 72 stages pass**, up from 13/72 at `0.1.0` (`acid-6` stage 1 and `acid-7` stage 1 now pass).
//!
//! ## Head-to-Head Shelling & Vertex Blend (`truck-craft v0.1.1` vs SolidCraft `0.68.0`)
//!
//! | Case | `truck-craft v0.1.1` | SolidCraft `0.68.0` | Oracle & Quality Check |
//! | --- | ---: | ---: | --- |
//! | `shelling_box_hollow` (`t = 1.5`) | **4.5 ms** (`1543.5 mm³`) | 103.71 ms (`1543.5 mm³`) | **23× faster**, wall `1.500000`, GWN `0/0/0` |
//! | `shelling_near_overflow` (`t = 9.9`) | **1.8 ms** (`21918.996 mm³`) | 88.44 ms (`21918.996 mm³`) | **49× faster**, wall `9.900000`, GWN `0/0/0` |
//! | `shelling_sharp_corner_overflow` | **1.4 ms** (`14.9` PASS / `15.1` `Err`) | `14.9` PASS / `15.1` `Err` | Exact `23989.596 mm³`; fail-closed `WallTooThick` |
//! | `shelling_curved_spline` (`t = 1.5`) | **156.3 ms** (`1565.691 mm³`) | 248.21 ms (`1565.691 mm³`) | **1.6× faster**, wall mean `1.499848`, GWN `0/0/0` |
//! | `shelling_block_with_through_hole` | **216.8 ms** (`13069.168 mm³`) | 288.07 ms (`13069.168 mm³`) | **1.3× faster**, wall mean `1.999882`, GWN `0/0/0` |
//! | `shelling_nurbs_curved` (`t = 0.5`) | **90.4 ms** (`570.783 mm³`) | *Refuses lofted/swept NURBS* | Watertight `0/0/0`, GWN `0/0/0`, `SI == 0`, Gmsh `1.73e-4` |
//! | `vertex_blend (5,5,5) / (5,5,10) / (3,5,8)` | **$G^1$: `0.0000° / 0.6712° / 0.9974°`** | `(5,5,10)` only | Max aspect `7.2 / 54.1 / 42.8`, STEP within `2.92e-6` |
//!
//! </details>
//!
//! # Build `v0.2.0` With Us
//!
//! `v0.1.2` is just the starting line. Roughly **65% of our 2025–2026 research roadmap** is still ahead — and every item below already has a reproducible failing test ready for your PR:
//!
//! - **`v0.1.x` — Public Benchmark Runners** (`good first issue`): submit official `truck-craft` runners to [`bmander/brep-bench`](https://github.com/bmander/brep-bench) and [`theironchef/cad-acid-tests`](https://github.com/theironchef/cad-acid-tests).
//! - **`v0.2.0` — Overlap & Tangent NURBS SSI** (Yang & Jia, SIGGRAPH Asia 2025 / ACM TOG 2026): bilevel overlap extraction & small-loop tracing to close `abc-0000`, `i/viviani_common`, `i/ice_cream_cone`, and `k/acid_cylinders_union_cross_drill`.
//! - **`v0.2.0` — Cross-Parametric Watertight Mesher** (Li et al., JCDE 2026): replace the tessellation hot path in `truck-craft-meshing` (~51.5% of runtime at `N = 8` curved Booleans) with parallel-hexahedron BVH + CDT.
//! - **`v0.2.x` — General Vertex Blends**: mixed convex–concave corners (`h/fillet_lshape_mixed_convex_concave`), valence-4 vertices (`h/fillet_pyramid_apex_4edge_vertex`), and curved intersections (`h/fillet_steinmetz_tee`).
//! - **`v0.3.0` — Hybrid B-Rep Boolean** (Yang et al., SIGGRAPH 2025): bijective B-Rep↔mesh acceleration for dense curved assemblies.
//!
//! <details>
//! <summary><strong>Crate Architecture & Development Checks</strong></summary>
//!
//! - **Core**: `truck-craft-core`, `truck-craft-traits`, `truck-craft-derive`
//! - **Geometry & Topology**: `truck-craft-geometry`, `truck-craft-topology`
//! - **Modeling & Solid**: `truck-craft-modeling`, `truck-craft-mesh`, `truck-craft-meshing`, `truck-craft-solid`
//! - **Post-CSG & I/O**: `truck-craft-fillet`, `truck-craft-healing`, `truck-craft-assembly`, `truck-craft-io`, `truck-craft-step`
//! - **Facade & Targets**: `truck-craft`, `truck-craft-wasm`, `truck-craft-bench`
//!
//! ```bash
//! cargo fmt --all -- --check
//! cargo clippy --all-targets -- -D warnings
//! cargo test
//! cargo check -p truck-craft-fillet -p truck-craft-solid -p truck-craft-geometry --target wasm32-unknown-unknown
//! ```
//!
//! </details>
//!
//! # License & Attribution
//!
//! Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). `truck-craft` is a downstream fork descending from `ricosjp/truck` via `virtualritz/monstertruck`; full upstream notices are preserved in [NOTICE](NOTICE) and [ATTRIBUTION.md](ATTRIBUTION.md).
//!

pub use truck_craft_core as core;

pub mod example_output;

#[cfg(feature = "traits")]
pub use truck_craft_traits as traits;

#[cfg(feature = "derive")]
pub use truck_craft_derive as derive;

#[cfg(feature = "geometry")]
pub use truck_craft_geometry as geometry;

#[cfg(feature = "topology")]
pub use truck_craft_topology as topology;

#[cfg(feature = "mesh")]
pub use truck_craft_mesh as mesh;

#[cfg(feature = "modeling")]
pub use truck_craft_modeling as modeling;

#[cfg(feature = "modeling")]
pub use truck_craft_modeling::{
    CornerMode, LoftOptions, LoftSeamAlignment, LoftSection, SweepOptions, fill_boundary_wire,
    loft_sections, sweep_profile_along_path, sweep_solid_linear,
};

#[cfg(feature = "meshing")]
pub use truck_craft_meshing as meshing;

// `solid` is the BOOLEAN KERNEL and nothing else, so a drop-in external SSI
// backend exporting the same surface can replace the whole module and consumers
// need no code change. This is only possible because the post-CSG,
// kernel-independent passes (`fillet`, `healing`) are their own crates: while
// they lived inside `truck-craft-solid`, two kernels differed by more than
// their `ShapeOpsError`, and a glob facade would have exported two same-named
// error types.
#[cfg(feature = "solid")]
pub use truck_craft_solid as solid;

#[cfg(feature = "solid")]
pub use truck_craft_solid::{
    ShellError, delete_faces, draft_faces, drill_hole_to_next_face, extrude_up_to_face, move_faces,
    push_pull_face, shell_solid, shell_solid_closed_void,
};

#[cfg(feature = "solid")]
pub use truck_craft_fillet as fillet;

#[cfg(feature = "solid")]
pub use truck_craft_fillet::{
    ChamferSpec, EdgeConvexity, chamfer_edges, chamfer_edges_shell, chamfer_shell,
    classify_shell_edge_convexity, fillet_mixed_convex_concave_corner, fillet_valence_n_vertex,
    fillet_with_edge_consumption,
};

#[cfg(feature = "solid")]
pub use truck_craft_healing as healing;

#[cfg(feature = "assembly")]
pub use truck_craft_assembly as assembly;

#[cfg(feature = "step")]
pub use truck_craft_io::step;

#[cfg(feature = "gpu")]
pub use truck_craft_gpu as gpu;
