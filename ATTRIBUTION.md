# Attribution

`truck-craft` ([`vantruong-dang/truck-craft`](https://github.com/vantruong-dang/truck-craft))
is an Apache-2.0 fork of
[`monstertruck`](https://github.com/virtualritz/monstertruck), which in turn is
a fork of [`truck`](https://github.com/ricosjp/truck). The upstream `LICENSE`
and attribution history are kept in this repository. Changes made by
`truck-craft` are recorded in the repository history.

Fork lineage: `ricosjp/truck` -> `virtualritz/monstertruck` -> `vantruong-dang/truck-craft`.

The workspace crates were renamed from `monstertruck-*` to `truck-craft-*` (directories, package names and Rust module paths). Upstream copyright lines in the source files are left untouched; this rename is recorded here as required by section 4(b) of the Apache License, Version 2.0.

## Upstream lineage

| Project | Licence | Use in `truck-craft` |
| --- | --- | --- |
| [`virtualritz/monstertruck`](https://github.com/virtualritz/monstertruck) | Apache-2.0 | Direct fork basis (`0.4.3`). Copyright and attribution are retained. |
| [`ricosjp/truck`](https://github.com/ricosjp/truck) | Apache-2.0 | Upstream of `monstertruck`. Copyright and attribution are retained through the fork lineage. |

## Absorbed upstream changes

Changes ported from open pull requests by `v0l` against
`virtualritz/monstertruck` are recorded here with the original author, PR and
commit SHA.

| PR | Original commit | Files / change |
| --- | --- | --- |
| [#32](https://github.com/virtualritz/monstertruck/pull/32) | `1b6f1de61e929ecd636cf7dadf8b64174f9b4986` | `fix(geometry): cut onto a knot just above the cut parameter`; adapted to the 0.4.3 tree with the new `cut_near_knot` regression test. |
| [#29](https://github.com/virtualritz/monstertruck/pull/29) | `882d6cfb25b6a38c7caade2e5ebd7cbf357616b3` | `perf: divide intersection curves along their leader, thinned to the tolerance`; includes `thin_division`, leader-following division, and the geometry/modeling division tests. |
| [#31](https://github.com/virtualritz/monstertruck/pull/31) | `d52dd8818b619a15b71a791b80370158cbcfc1ce`, `f82dbe73a94ca39ce6e770d8903d3b061b91159a`, `79ef869bc221bbe5cc0b7aefe708e6c6c92f01d6` | `fix(meshing)`: collision culling gap and on-plane tracing; `feat(solid)`: normalized boolean entry points; `fix(solid)`: coplanar pre-split, 5-ray classification, degenerate loops and holes. |
| [#30](https://github.com/virtualritz/monstertruck/pull/30) | `55d2a87fc29810cff9a80cd1b2d7290ee1f15bb9`, `1e203fb0b40317a03c16f5880b078169f96e08c2` | `fix(fillet)!`: shared-topology chain blending, `FilletError::VertexBlendUnsupported`, original curve/surface restoration, and chord-length corner interpolation; adds fillet regression and corner-accuracy tests. |

Issue [#34](https://github.com/virtualritz/monstertruck/issues/34), reported by
`gntech`, supplied the reproduction and expected exact-arc behavior for the
constant-radius fillet end-edge fix; the regression test is original to
`truck-craft`.

## Reference projects

These projects are used as references for specifications, test cases and
architectural ideas. No source code is copied from them unless a file states
otherwise and carries the required attribution and licence notice.

| Project | Licence | Use in `truck-craft` |
| --- | --- | --- |
| [`solidcore`](https://github.com/tangency-labs/solidcore) | Apache-2.0; a Rust port of NVIDIA USD BRep v1.0.1 / SMLib, Copyright (c) 2020-2026 NVIDIA CORPORATION & AFFILIATES | Reference for kernel architecture, determinism and benchmark design. "SMLib" and "NVIDIA" are used only to identify the origin of that work, not as branding. |
| [`SolidCraft`](https://github.com/tangency-labs/solidcraft) | Code: MIT OR Apache-2.0. Branding and artwork: `LICENSE-BRAND` | Reference for test harness structure and synthetic STEP generation. Branding, icons and artwork are not used. |
| [`jyviko/ssi-corpus`](https://github.com/jyviko/ssi-corpus) | MIT OR Apache-2.0; the 25 `y23_*` cases are CC-BY from Yang, Jia & Yan (2023) | Optional external SSI corpus, fetched into a gitignored directory. Attribution for the `y23_*` cases is retained when fetched. |
| [ABC Dataset](https://deep-geometry.github.io/abc-dataset/) | CAD model copyright remains with model creators; see Onshape Terms of Use | Optional externally supplied STEP fixtures only. No ABC model files are checked into this repository. |
| [`MitCad`](https://github.com/mitcad/Mitcad) | Application/model: MIT. OCCT patches: LGPL-2.1 | Clean-room reference only: the architecture notes are read for edge-case specifications. No code from the `geometry/` layer, OCCT patches or vcpkg ports is copied. |
| [PR #31 on `v0l/monstertruck`](https://github.com/virtualritz/monstertruck/pull/31) | Apache-2.0 (contribution to an Apache-2.0 repository) | Reference for coplanar and small-hole regression scenarios. Attribution to the author `v0l` is kept when cases are ported or adapted. |

The Antipodal generalized winding number in
`truck-craft-geometry/src/winding.rs` follows the published mathematics of
Martens, Trettner and Bessmeltsev, "The Antipodal Method: Fast, Accurate, and
Robust 3D Generalized Winding Numbers", ACM Transactions on Graphics 45(4),
2026. Only the mathematical formulation was used; the implementation is
original Rust.
