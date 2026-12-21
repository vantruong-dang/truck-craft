# truck-craft

[![crates.io](https://img.shields.io/crates/v/truck-craft.svg)](https://crates.io/crates/truck-craft)
[![docs.rs](https://docs.rs/truck-craft/badge.svg)](https://docs.rs/truck-craft)
[![CI](https://github.com/vantruong-dang/truck-craft/actions/workflows/ci.yml/badge.svg)](https://github.com/vantruong-dang/truck-craft/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![unsafe](https://img.shields.io/badge/unsafe-forbidden-success.svg)](Cargo.toml)
[![wasm32](https://img.shields.io/badge/wasm32-%3C8%20MiB%20stack-654ff0.svg)](#quick-start)

A **deterministic, fail-closed, pure-Rust B-Rep CAD kernel** (`unsafe_code = "forbid"`, native + `wasm32` within an 8 MiB stack budget).

Forked from [`virtualritz/monstertruck`](https://github.com/virtualritz/monstertruck) (originally [`ricosjp/truck`](https://github.com/ricosjp/truck)), `truck-craft` focuses on industrial-grade geometric robustness: exact analytic and subdivision-based NURBS surface-surface intersection (SSI), Antipodal 3D Generalized Winding Numbers (GWN), fail-closed solid modeling and shelling, and multi-oracle verification against independent CAD kernels.

## How `truck-craft` Compares (v0.1.0)

`truck-craft` is a **deterministic, fail-closed, pure-Rust B-Rep CAD kernel** (`unsafe_code = "forbid"`, native + `wasm32` `< 8 MiB` stack) focused on geometric correctness, multi-oracle verification, and clean-room Apache-2.0 embeddability. Bold entries highlight areas where `truck-craft v0.1.0` matches or leads peer open-source kernels; unbolded gaps are tracked transparently in the [Post-v0.1.0 Roadmap](#post-v010-roadmap--open-pr-targets).

| Criterion | `truck-craft` (`v0.1.0`) | `monstertruck` / `truck` | SolidCraft (`0.68.0`) | OpenCASCADE (OCCT 8.x) | MitCAD (patched OCCT) |
| --- | --- | --- | --- | --- | --- |
| **Core Stack & Memory Safety** | **Pure Rust (`unsafe_code = "forbid"`)** | Pure Rust | **Pure Rust** (`truck`-derived + custom `solidcore`) | C++ | C++17 / OCCT 8.0.1 (+1,600 patches) + Rust |
| **License** | **Apache-2.0** (clean-room) | Apache-2.0 | **MIT OR Apache-2.0** (brand separate) | LGPL-2.1 (with exception) | Dual / OCCT-coupled |
| **WASM (`wasm32`)** | **First-class CI gate (`< 8 MiB` stack)** | Partial | **Yes** (browser + desktop) | Heavy (Emscripten) | Desktop (Qt 6) |
| **Determinism** | **Bit-exact** (`BTreeMap` / `FxBuildHasher`, 3–5× verified) | Best-effort | Deterministic | Platform-sensitive | Platform-sensitive |
| **Single-Call Multi-Radius Vertex Blend (`r1 ≠ r2 ≠ r3`)** | **Yes — `(3,5,8)` in 1 call, $G^1 \le 0.9974°$, all-12 box & 60° prism** | No | Limited to 1 radius per call (`0.68.0`) | Yes | Yes (via OCCT) |
| **Analytic Solid Shelling** | **5/5 verified, 1.3×–49× faster than SolidCraft `0.68.0`** (`1.4–216.8 ms`) | No | Yes (`88–288 ms`) | Yes | Yes |
| **NURBS / Curved Solid Shelling** | **Yes — watertight `0/0/0`, GWN `0/0/0`, `SI == 0`** (`90.4 ms`) | No | Refuses lofted/swept NURBS (`0.68.0`) | Yes | Yes |
| **Verification Architecture** | **Dual-oracle (SolidCraft + Gmsh) + Antipodal 3D GWN + Analytic $G^1$ + Watertight/`SI == 0` + Metamorphic (`0.01×–100×`)** | Unit `cargo test` | `kernel-rig` / `ladder` + mutation tests | TCL Draw `testgrid` | `mitcad-model-testkit` + CTest |
| **Tangent / Degenerate Overlap & Valence ≥ 4 Fillets** | Partial (fail-closed; Post-`v0.1.0` focus) | No | Partial | **Mature** | **Mature** |
| **Public Open Benchmarks** | `brep-bench` & `cad-acid-tests` runners **targeted right after `v0.1.0`** | Listed on `brep-bench` (no runner) | Benchmarked on `brep-bench` & `cad-acid-tests` | Benchmarked on `brep-bench` (606 cases) | Benchmarked on `cad-acid-tests` |

## Multi-Oracle Verification & Benchmarks (`v0.1.0`)

Every release candidate is audited by an independent adversarial harness (`dev/geometry-redteam`) that never modifies core kernel crates and validates outputs across **SolidCraft 0.68.0**, **Gmsh linear + order-2**, **Antipodal 3D GWN**, **analytic B-Rep $G^1$ continuity**, **shared-edge watertightness**, **self-intersection (`SI == 0`)**, **wall-thickness sampling**, and **metamorphic invariance** (translation + quaternion rotation + `0.01× / 1× / 100×` scale).

### Release Scoreboard (`--oracles --ssi-corpus`, Release)

| Suite | Scope | Result | Verified Highlights |
| --- | --- | ---: | --- |
| **Suites A–F** | Primitives, coplanar, analytic/curved SSI, chained Booleans, fuzzing | **66 / 66** (100% exec.) | **Zero coplanar/seam regressions**; bit-exact determinism across repeated runs |
| **`jyviko/ssi-corpus`** | 49 analytic + 70 NURBS (`y23_*`) SSI benchmarks | **119 / 119** (100%) | Max pcurve-to-3D gap **`1.182e-10 mm`** (`c2n_quartic_circle`) |
| **Suite G** | Real-world dirty STEP / ABC cuts | **8 / 10** | **`abc-0006`, `abc-0008`, `abc-0035` pass Antipodal GWN `0/0/0`** (`flipped/open/nested`) |
| **Suite H** | Multi-edge Vertex Blend & Shelling | **16 / 19** | **6/6 shelling PASS** (incl. wavy NURBS); **`(5,5,5)`, `(5,5,10)`, `(3,5,8)`, 60° prism & all-12 box PASS** |
| **Suite I** | Research adversarial (SSI, JCDE tessellation, `brep-bench` probes) | **8 / 12** | **3/3 JCDE `SI == 0` tessellation cases**, curved-grid stress & rounded-pocket cut PASS |
| **Suite K** | Multi-stage CAD acid tests | **2 / 4** | 4-stage `block → hole → 3-edge blend → pocket` & 3-stage `NURBS loft → cut → recut` PASS |
| **Suite M** | Architectural massing (`MassingCraft`) | **3 / 3** (100%) | Stepped tower, B-spline loft core cut, spherical dome cut (analytic carriers preserved) |
| **Total** | Adversarial harness + SSI corpus | **103 / 114** + **119 / 119** | **0 regressions**; scale fuzz `1e-5..1e5` & metamorphic invariance PASS |

### Head-to-Head Shelling & Vertex Blend Metrics

| Benchmark Case | `truck-craft v0.1.0` | SolidCraft `0.68.0` Oracle | Quality / Oracle Check |
| --- | ---: | ---: | --- |
| `shelling_box_hollow` (`t = 1.5`) | **4.5 ms** (`1543.5 mm³`) | 103.71 ms (`1543.5 mm³`) | **23× faster**, wall `1.500000` (`p99 6.7e-13`), GWN `0/0/0` |
| `shelling_near_overflow` (`t = 9.9`) | **1.8 ms** (`21918.996 mm³`) | 88.44 ms (`21918.996 mm³`) | **49× faster**, wall `9.900000` (`p99 6.7e-13`), GWN `0/0/0` |
| `shelling_sharp_corner_overflow` | **1.4 ms** (`14.9` PASS / `15.1` `Err`) | `14.9` PASS / `15.1` `Err` | Exact `23989.596 mm³`; **fail-closed `WallTooThick`** |
| `shelling_curved_spline` (`t = 1.5`) | **156.3 ms** (`1565.691 mm³`) | 248.21 ms (`1565.691 mm³`) | **1.6× faster**, wall mean `1.499848`, GWN `0/0/0` |
| `shelling_block_with_through_hole` | **216.8 ms** (`13069.168 mm³`) | 288.07 ms (`13069.168 mm³`) | **1.3× faster**, wall mean `1.999882`, GWN `0/0/0` |
| `shelling_nurbs_curved` (`t = 0.5`) | **90.4 ms** (`570.783 mm³`) | *Refuses lofted/swept NURBS* | **Watertight `0/0/0`, GWN `0/0/0`, `SI == 0`**, STEP passes Gmsh (`1.73e-4`) |
| `vertex_blend (5,5,5)` / `(5,5,10)` / `(3,5,8)` | **$G^1$: `0.0000°` / `0.6712°` / `0.9974°`** | `(5,5,10)` only (`(3,5,8)` unsupported in 1 call) | **Max aspect `7.2 / 54.1 / 42.8`**, STEP matches SolidCraft within `2.92e-6` |

## Crate Architecture

```mermaid
flowchart TB
    classDef core fill:#1e293b,stroke:#64748b,color:#f8fafc,stroke-width:1.5px
    classDef geom fill:#0f3d3e,stroke:#2dd4bf,color:#f0fdfa,stroke-width:1.5px
    classDef kernel fill:#1e3a5f,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px
    classDef post fill:#3b2f4a,stroke:#c084fc,color:#faf5ff,stroke-width:1.5px
    classDef io fill:#422006,stroke:#fbbf24,color:#fefce8,stroke-width:1.5px
    classDef facade fill:#14532d,stroke:#4ade80,color:#f0fdf4,stroke-width:2px

    subgraph Core ["Core & Math"]
        derive["truck-craft-derive"]
        core["truck-craft-core"]
        traits["truck-craft-traits"]
        derive --> core
        core --> traits
    end

    subgraph GeomTopo ["Geometry & Topology"]
        geometry["truck-craft-geometry (Analytic SSI / NURBS SSI / GWN)"]
        topology["truck-craft-topology"]
        traits --> geometry
        traits --> topology
    end

    subgraph Modeling ["Modeling & Solid Kernel"]
        modeling["truck-craft-modeling"]
        mesh["truck-craft-mesh"]
        meshing["truck-craft-meshing"]
        solid["truck-craft-solid (Booleans)"]
        geometry --> modeling
        topology --> modeling
        core --> mesh
        topology --> meshing
        geometry --> meshing
        mesh --> meshing
        modeling --> solid
        meshing --> solid
    end

    subgraph PostCSG ["Post-CSG & Assembly"]
        fillet["truck-craft-fillet"]
        healing["truck-craft-healing (GWN Repair)"]
        assembly["truck-craft-assembly"]
        solid --> fillet
        solid --> healing
        topology --> assembly
    end

    subgraph IO ["Exchange, GPU & Bindings"]
        io["truck-craft-io (STEP / IGES)"]
        wasm["truck-craft-wasm"]
        gpu["truck-craft-gpu (wgpu)"]
        render["truck-craft-render (legacy)"]
        topology --> io
        geometry --> io
        assembly --> io
        solid --> wasm
        gpu --> render
        meshing --> render
    end

    facade["truck-craft (Facade Crate)"]
    bench["truck-craft-bench (Criterion & Multi-Oracle)"]

    modeling --> facade
    meshing --> facade
    solid --> facade
    fillet --> facade
    healing --> facade
    io --> facade
    solid -.-> bench
    fillet -.-> bench
    healing -.-> bench
    io -.-> bench

    class derive,core,traits core
    class geometry,topology geom
    class modeling,mesh,meshing,solid kernel
    class fillet,healing,assembly post
    class io,wasm,gpu,render io
    class facade,bench facade
```

## Quick Start

Requires **Rust 1.100.1+** (pinned in `rust-toolchain.toml`).

Add the facade crate with the features you need (or use `features = ["full"]`):

```toml
[dependencies]
truck-craft = { version = "0.1.0", features = ["solid"] }
```

```rust
use truck_craft::modeling::*;
use truck_craft::shell_solid;

let block: Solid = primitive::cuboid(BoundingBox::from_iter([
    Point3::new(0.0, 0.0, 0.0),
    Point3::new(20.0, 20.0, 10.0),
]));
let top = block
    .face_iter()
    .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 5.0))
    .expect("top face")
    .id();
let hollow = shell_solid(&block, &[top], 1.5).expect("shelled solid");
assert_eq!(hollow.face_iter().count(), 11);
```

With the `solid` feature, the facade also re-exports `truck_craft::fillet` and
`truck_craft::healing`; `truck_craft::solid` exposes booleans and shelling.

### Development checks

```bash
# Format, lint, and test all default workspace crates in one command each
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test

# Verify WebAssembly compatibility
cargo check -p truck-craft-fillet -p truck-craft-solid -p truck-craft-geometry \
  --target wasm32-unknown-unknown

# Run Criterion kernel benchmarks
cargo bench -p truck-craft-bench --bench kernel
```

## Crate Overview

| Layer | Crates | Role |
| --- | --- | --- |
| **Core** | `truck-craft-core`, `truck-craft-traits`, `truck-craft-derive` | Linear algebra, tolerances, geometric trait definitions, derive macros |
| **Geometry & Topology** | `truck-craft-geometry`, `truck-craft-topology` | B-Splines, NURBS, T-Splines, Analytic/NURBS SSI, Antipodal 3D GWN, B-Rep topology |
| **Modeling & Solid** | `truck-craft-modeling`, `truck-craft-mesh`, `truck-craft-meshing`, `truck-craft-solid` | Sweeps/lofts, tessellation, exact & GWN-assisted solid Booleans |
| **Post-CSG & I/O** | `truck-craft-fillet`, `truck-craft-healing`, `truck-craft-assembly`, `truck-craft-io` | Rolling-ball fillets/chamfers, dirty-STEP healing, DAG assemblies, STEP/IGES I/O |
| **Facade & Targets** | `truck-craft`, `truck-craft-wasm`, `truck-craft-gpu`, `truck-craft-bench` | Unified facade crate, WASM bindings, `wgpu` utilities, criterion & oracle benchmarks |

## Research Foundations

- **Antipodal 3D Generalized Winding Numbers** (Martens et al., SIGGRAPH 2026 / [arXiv:2605.01536](https://arxiv.org/abs/2605.01536)) — **live in core** (`truck-craft-geometry::winding`, `truck-craft-healing::orient_shell_gwn`, `truck-craft-solid::shelling`) and verification harness.
- **NURBS SSI Overlap, Watertightness & Small Loops** (Yang & Jia et al., CGF 2025 / SIGGRAPH Asia 2025 / ACM TOG 2026) — active in pcurve-gap (`1.182e-10 mm`) & Suite I; bilevel overlap extraction targeted for `v0.2.0`.
- **Self-Intersection-Free CAD Tessellation** (Li et al., JCDE 2026) — active in `SI == 0` & crack audit; cross-parametric mesher replacement targeted for `v0.2.0`.
- **Hybrid B-Rep Boolean** (Yang et al., SIGGRAPH 2025) — active in Suite I stress benchmarks; hybrid B-Rep↔mesh fallback targeted for `v0.3.0`.

## Post-v0.1.0 Roadmap & Open PR Targets

Contributions are warmly welcome! Every item below already has a reproducible failing test case ready for PRs:

- **`v0.1.x` — Public Benchmark Runners** (`good first issue`): submit official `truck-craft` runners to [`bmander/brep-bench`](https://github.com/bmander/brep-bench) (606 exact STEP cases) and [`theironchef/cad-acid-tests`](https://github.com/theironchef/cad-acid-tests).
- **`v0.2.0` — Overlap & Tangent SSI (`02a` / `02c`)**: implement bilevel overlap region extraction and small-loop tangent tracing in `nurbs_ssi` to close `abc-0000`, `i/viviani_common`, `i/ice_cream_cone`, `i/small_cylinder_raised_a_hundredth_common`, and `k/acid_cylinders_union_cross_drill` (stage 2).
- **`v0.2.0` — Cross-Parametric Watertight Mesher (JCDE 2026)**: replace tessellation hot path in `truck-craft-meshing` (currently ~51.5% of runtime at `N = 8` curved Booleans) with parallel-hexahedron BVH + CDT while keeping `SI == 0` and `< 8 MiB` stack.
- **`v0.2.x` — General Vertex Blends**: extend `vertex_blend.rs` to mixed convex–concave corners (`h/fillet_lshape_mixed_convex_concave`), valence-4 vertices (`h/fillet_pyramid_apex_4edge_vertex`), and curved-surface intersections (`h/fillet_steinmetz_tee`), plus `k/acid_fillet_3edge_shell`.
- **`v0.3.0` — Hybrid B-Rep Boolean (`01b`)**: bijective B-Rep↔mesh Boolean acceleration for dense curved assemblies (`m/bspline_loft_core_cut`, `i/boolean_4sphere_singular_point`).

## License & Attribution

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).

`truck-craft` is a clean-room fork descending from [`ricosjp/truck`](https://github.com/ricosjp/truck) via [`virtualritz/monstertruck`](https://github.com/virtualritz/monstertruck). Full upstream attributions and modification notices are preserved in [NOTICE](NOTICE) and [ATTRIBUTION.md](ATTRIBUTION.md).
