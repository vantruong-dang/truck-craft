# truck-craft

A deterministic, fail-closed **B-Rep 3D CAD kernel in pure Rust**, targeting both native desktop (`x86_64` / `aarch64`) and `wasm32-unknown-unknown` within an 8 MiB stack budget.

Forked from [`virtualritz/monstertruck`](https://github.com/virtualritz/monstertruck) (originally [`ricosjp/truck`](https://github.com/ricosjp/truck)), `truck-craft` focuses on industrial-grade geometric robustness: exact analytic & subdivision-based NURBS surface-surface intersection (SSI), Antipodal 3D Generalized Winding Numbers (GWN), scale-aware STEP round-trip I/O, and multi-oracle verification against independent CAD kernels.

## Highlights

- **Exact Analytic & NURBS SSI:** Dedicated analytic solvers (`Plane`, `Cylinder`, `Sphere`, `Cone`, `Torus`) paired with a subdivision-based NURBS intersection engine (`truck-craft-geometry::nurbs_ssi`). Passes **119/119** cases on `jyviko/ssi-corpus` (49 analytic + 70 NURBS/`y23_*`) with a maximum pcurve-to-3D gap of `1.182e-10 mm`.
- **Antipodal 3D Generalized Winding Numbers:** Pure-Rust `f64`, `wasm32`-safe winding-number engine (`truck-craft-geometry::winding`) powering global shell orientation repair (`truck-craft-healing::orient_shell_gwn`) and fail-closed geometric retry in solid Booleans.
- **Fail-Closed & Deterministic:** All Boolean and fillet operations return typed `Result` errors rather than silent no-ops; topological ordering avoids hash-iteration non-determinism across runs and targets.
- **Rust 1.100.1 Workspace:** Standardized `[workspace.lints]` with `unsafe_code = "forbid"`, MSRV `1.100.1`, and executable `architecture_guards` enforcing determinism, recursion bounds, and 8 MiB stack safety.
- **Verified by Multi-Oracle Benchmarks:** Independently audited against `SolidCraft 0.68.0`, `Gmsh`, and Antipodal GWN (`77/82` executed = **93.9%** on Suites A–H; **100%** on Suites A–F).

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

```bash
# Format, lint, and test all default workspace crates in one command each
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test

# Verify WebAssembly compatibility
cargo check -p truck-craft-solid -p truck-craft-geometry -p truck-craft-fillet \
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

## Roadmap to `v0.1.0`

- [x] Deterministic tolerance layers, Analytic SSI & Subdivision NURBS SSI (`119/119` corpus)
- [x] Antipodal 3D GWN in core geometry, healing, and fail-closed Boolean retry
- [x] Full `truck-craft-*` crate rename & Rust 1.100.1 workspace standardization
- [ ] Dirty-STEP multi-body closure (`abc-0000`, `abc-0008` shell orientation) & curved-grid silent no-op fixes
- [ ] Phase D.2: Multi-edge Vertex Blend (`truck-craft-fillet`) & Shelling/Thickening (`truck-craft-solid`)
- [ ] Initial `v0.1.0` publication to crates.io

## License & Attribution

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).

`truck-craft` is a clean-room fork descending from [`ricosjp/truck`](https://github.com/ricosjp/truck) via [`virtualritz/monstertruck`](https://github.com/virtualritz/monstertruck). Full upstream attributions and modification notices are preserved in [NOTICE](NOTICE) and [ATTRIBUTION.md](ATTRIBUTION.md).
