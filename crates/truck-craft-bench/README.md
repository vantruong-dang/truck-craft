# `truck-craft-bench`

Baseline and regression scoreboard for `truck-craft`. The crate is a workspace
member and is never published (`publish = false`).

## Usage

```bash
cargo run -p truck-craft-bench
cargo run -p truck-craft-bench -- A C --strict
cargo run -p truck-craft-bench -- C --json target/bench.json
cargo run -p truck-craft-bench --features external-oracles -- A --oracle-step resources/step/sample.step --json target/oracles.json
cargo run -p truck-craft-bench --example export-cube-step -- target/oracle-cube.step
cargo run -p truck-craft-bench --features external-oracles -- --oracle-step target/oracle-cube.step
cargo run -p truck-craft-bench -- B --ssi-corpus --json target/ssi-corpus.json
```

With no suite labels every suite runs. `--strict` exits non-zero when any case
fails; without it the command prints the scoreboard and exits zero so baseline
failures remain visible without breaking local runs.

Native cases run in isolated child processes with a 120-second per-case timeout,
then return in canonical case-ID order. Panics and timeouts become failures.
`wasm32` uses the same cases sequentially. `--json PATH` writes cases, oracle
results, and SSI corpus results as JSON. `--ssi-corpus` calls
`analytic_ssi::intersect_canonical` for pure analytic plane, cylinder, sphere,
cone, and torus pairs and routes all NURBS and `y23_*` pairs through
`nurbs_ssi::intersect_surface_patches`, comparing strict branch, closed,
singular, and isolated counts, `max_truth_deviation`, finite output, and
per-sample surface residuals. The analytic adapter applies cone height ranges
and handles the two corpus-specific trimmed cylinder cases
(`c1_plane_halfcyl_arc` and `c5_cyl_quilt_seam`). Other finite face trims are
not clipped, so this is not full trimmed-face certification. External checks are
optional: build with the
`external-oracles` feature and pass one or more Builder-produced STEP files via
`--oracle-step PATH` (or `TRUCK_CRAFT_ORACLE_STEP`, using semicolons between
paths on Windows). `solidcraft-cli eval` checks STEP import and measurement;
`wsl gmsh` runs with `OMP_NUM_THREADS=4` in a private temporary directory at
both first and second order. The second-order volume uses eight linear
subtetrahedra per quadratic tetrahedron as an approximation.
Missing tools or inputs are reported as `skip`, and the oracle measurements are
not silently treated as agreement with Builder expectations. `--oracles` also
re-imports every exported STEP and runs the Antipodal generalized winding
number probes. A Suite G case that passes the in-process TCB but whose exported
STEP is rejected by every oracle is downgraded to `FAIL`: TCB alone is not
sufficient.

Fetch the optional SSI corpus with `scripts/fetch-ssi-corpus.ps1`. It is stored
under the already gitignored `truck-craft-bench/corpus/ssi-corpus` directory;
the upstream license files and per-case source notes are retained, including
the CC-BY attribution on the `y23_*` cases. `--ssi-corpus` runs all corpus cases
through the direct analytic SSI API where the pair is supported and reports
unsupported families separately. It does not route NURBS or trimmed-face cases
through the private Boolean SSI backend.

Set `TRUCK_CRAFT_STEP_CORPUS` to a directory containing `abc-0000.step`,
`abc-0006.step`, `abc-0008.step`, and `abc-0035.step` to run Suite G ingestion.
Pass those file paths with `--oracle-step` to run the external tools too.

## Suites

| Suite | Focus |
| --- | --- |
| A | Coplanar stacks, flush pockets and notches, small holes at scales `0.01`, `1`, `100`, annular boss, `2e-16` coplanar offsets. |
| B | Analytic cylinder-cylinder and cylinder-plate intersections; eight cylinder-plane tangent and grazing offsets; external `ssi-corpus` and `brep-bench` slots. |
| C | 16-hole plate, near-miss gaps `1e-4..1e-3`, explicit `0..1e-2` gap sweep at `tol=0.05`, constant-radius fillet circularity, near-miss overlap and cylinder seam cut. |
| D | STEP save/parse/reload, punched-cube STEP round-trip, invalid-tolerance fail-closed gate, repeated-union determinism. |
| E | 3--10 sequential overlapping box unions and overlap slivers from `1e-2` to `1e-6` mm at `tol=0.05`. |
| F | 12 deterministic three-axis box perturbations from fixed `0x5eed0001..0x5eed000c` LCG seeds. |
| G | Four ABC Dataset STEP files (`abc-0000`, `0006`, `0008`, `0035`) parsed from the configured local corpus, plus Boolean/fillet round-trips. |
| H | Multi-edge fillet, shelling/thickening and scale stress. |
| I | Research adversarial NURBS overlap and curved Boolean probes. |
| M | MassingCraft architectural massing: stepped tower, flat-cut dome roof, B-spline loft with a lift core. |

Every `Ok` solid is checked for non-empty closed oriented shells, geometric
consistency, non-empty triangulation, finite volume and a volume bound. The
coplanar cases follow the regression scenarios reported in
[PR #31](https://github.com/virtualritz/monstertruck/pull/31) by `v0l`; see the
repository `ATTRIBUTION.md`.

## Baseline: monstertruck 0.4.3 (`467ac2f5`)

Measured on Windows x64 with Rust `1.100.1` in the debug profile. Timings vary
by machine; pass/fail/skip counts are the pinned baseline.

| Suite | Pass | Fail | Skip | Pass rate |
| --- | ---: | ---: | ---: | ---: |
| A -- Coplanar and small-hole regressions | 3 | 9 | 0 | 25.0% |
| B -- Analytic and curved SSI | 0 | 3 | 2 | 0.0% |
| C -- Stress and near-miss | 3 | 3 | 0 | 50.0% |
| D -- STEP round-trip and fail-closed | 1 | 3 | 0 | 25.0% |
| **Total** | **7** | **18** | **2** | **28.0%** |

Passing cases: centered smaller stacked cube, top-centre pocket, side-flush
tunnel, three near-miss gaps, and single-cube STEP round-trip. The main failure
classes are non-closed output shells, empty output shells, geometric consistency
failures, invalid-tolerance calls returning an output-shell error instead of
`InvalidTolerance`, and all curved boolean cases.

## After absorbing #32, #29, #31, #30 and fixing #34

| Suite | Pass | Fail | Skip | Pass rate |
| --- | ---: | ---: | ---: | ---: |
| A -- Coplanar and small-hole regressions | 8 | 4 | 0 | 66.7% |
| B -- Analytic and curved SSI | 1 | 2 | 2 | 33.3% |
| C -- Stress and near-miss | 0 | 6 | 0 | 0.0% |
| D -- STEP round-trip and fail-closed | 2 | 2 | 0 | 50.0% |
| **Total** | **11** | **14** | **2** | **44.0%** |

All six coplanar cases and both `2e-16` offset cases now pass, as does the
cylinder-through-plate intersection and repeated-union determinism. Suite C's
near-miss gap cases now fail the geometric-consistency check: with `tol = 0.05`
the coplanar imprint treats the sub-tolerance gap as coincident, a known limit
to investigate next instead of a hidden pass.
