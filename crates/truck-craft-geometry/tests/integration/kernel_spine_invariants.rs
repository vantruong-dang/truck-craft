//! Regression tests for the kernel spine (`CanonicalFrame` and `ComputeBudget`).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::result::Result as StdResult;
use std::time::Instant;
use truck_craft_geometry::prelude::*;

/// WHY: Kernel geometry operations run in arbitrary 3D orientations and across
/// micro-to-macro length scales (`0.01x`, `1x`, `100x`).
/// ROOT CAUSE: Ad-hoc frame construction without deterministic helper selection
/// or right-handed orthonormal normalization introduces conditioning drift,
/// handedness flips, and round-trip loss above `1e-12`.
/// INVARIANT: `CanonicalFrame::from_axis_origin` constructs a deterministic
/// right-handed orthonormal basis (`det == 1`) with point, vector, and
/// tolerance round-trip error strictly below `1e-12` across 12 3D orientations
/// and 3 scales.
/// GENERALIZATION: GENERAL.
#[test]
fn canonical_frame_round_trip_all_orientations_and_scales() {
    let orientations = [
        Vector3::new(1.0, 0.0, 0.0),
        Vector3::new(-1.0, 0.0, 0.0),
        Vector3::new(0.0, 1.0, 0.0),
        Vector3::new(0.0, -1.0, 0.0),
        Vector3::new(0.0, 0.0, 1.0),
        Vector3::new(0.0, 0.0, -1.0),
        Vector3::new(1.0, 1.0, 1.0),
        Vector3::new(-1.0, 1.0, -1.0),
        Vector3::new(0.3, -0.7, 0.65),
        Vector3::new(-2.5, 4.1, -0.9),
        Vector3::new(1.0e-3, 1.0, 1.0e-3),
        Vector3::new(7.0, -3.0, 11.0),
    ];
    let scales = [0.01_f64, 1.0_f64, 100.0_f64];
    let origin = Point3::new(12.5, -7.25, 3.75);
    let sample_offsets = [
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(0.35, -0.62, 0.91),
        Vector3::new(-1.25, 0.44, -0.83),
    ];

    for axis in orientations {
        let unit_axis = axis.normalize();
        for scale in scales {
            let frame = CanonicalFrame::from_axis_origin(origin, axis, scale)
                .expect("valid axis and positive scale must build a CanonicalFrame");
            let repeated = CanonicalFrame::from_axis_origin(origin, axis, scale)
                .expect("repeated construction must succeed");
            assert_eq!(frame, repeated, "frame construction must be deterministic");

            let ux = frame.axis_x();
            let uy = frame.axis_y();
            let uz = frame.axis_z();
            assert!((ux.magnitude() - 1.0).abs() < 1.0e-14);
            assert!((uy.magnitude() - 1.0).abs() < 1.0e-14);
            assert!((uz.magnitude() - 1.0).abs() < 1.0e-14);
            assert!(ux.dot(uy).abs() < 1.0e-14);
            assert!(uy.dot(uz).abs() < 1.0e-14);
            assert!(uz.dot(ux).abs() < 1.0e-14);
            assert!((uz - unit_axis).magnitude() < 1.0e-14);
            assert!((frame.basis().determinant() - 1.0).abs() < 1.0e-14);
            assert_eq!(frame.origin(), origin);
            assert_eq!(frame.scale(), scale);
            assert!((frame.scale() * frame.inv_scale() - 1.0).abs() < 1.0e-14);

            for offset in sample_offsets {
                let world_pt = origin + offset * scale;
                let local_pt = frame.to_local_point(world_pt);
                let restored_pt = frame.to_world_point(local_pt);
                let pt_err = world_pt.distance(restored_pt);
                assert!(
                    pt_err < 1.0e-12,
                    "point round-trip error {pt_err:e} exceeded 1e-12 for axis {axis:?}, scale {scale}"
                );

                let world_vec = offset * scale;
                let local_vec = frame.to_local_vec(world_vec);
                let restored_vec = frame.to_world_vec(local_vec);
                let vec_err = (world_vec - restored_vec).magnitude();
                assert!(
                    vec_err < 1.0e-12,
                    "vector round-trip error {vec_err:e} exceeded 1e-12 for axis {axis:?}, scale {scale}"
                );
            }

            let world_tol = 1.0e-4 * scale;
            let local_tol = frame.to_local_tol(world_tol);
            let restored_tol = frame.to_world_tol(local_tol);
            assert!(
                (world_tol - restored_tol).abs() < 1.0e-12,
                "tolerance round-trip drift exceeded 1e-12 for scale {scale}"
            );
        }
    }
}

/// WHY: Normalization frames constructed from bounding boxes must map finite
/// geometry into `[-1, 1]^3` while rejecting degenerate or non-finite inputs.
/// ROOT CAUSE: Dividing by zero or NaN box extents silently propagates NaNs
/// into SSI and Boolean stages.
/// INVARIANT: `CanonicalFrame::from_bbox` maps every box corner into
/// `[-1, 1]^3` and returns `None` for zero-extent, inverted, or non-finite
/// boxes; `from_axis_origin` returns `None` for zero/non-finite axis or
/// non-positive/non-finite scale.
/// GENERALIZATION: GENERAL.
#[test]
fn canonical_frame_from_bbox_maps_to_unit_cube_and_guards_degenerate() {
    let min = Point3::new(-4.0, 10.0, 2.0);
    let max = Point3::new(6.0, 14.0, 22.0);
    let frame = CanonicalFrame::from_bbox(min, max).expect("valid bbox must succeed");

    for corner in [min, max, Point3::new(min.x, max.y, min.z)] {
        let local = frame.to_local_point(corner).0;
        assert!(local.x.abs() <= 1.0 + 1.0e-12);
        assert!(local.y.abs() <= 1.0 + 1.0e-12);
        assert!(local.z.abs() <= 1.0 + 1.0e-12);
        assert!(frame.to_world_point(LocalPoint(local)).distance(corner) < 1.0e-12);
    }

    // Flat planar bbox with two positive dimensions and zero thickness is valid.
    let planar = CanonicalFrame::from_bbox(Point3::new(0.0, 0.0, 5.0), Point3::new(4.0, 2.0, 5.0));
    assert!(planar.is_some());

    // Degenerate and non-finite boxes fail closed.
    assert!(
        CanonicalFrame::from_bbox(Point3::new(1.0, 2.0, 3.0), Point3::new(1.0, 2.0, 3.0)).is_none()
    );
    assert!(
        CanonicalFrame::from_bbox(Point3::new(2.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0)).is_none()
    );
    assert!(
        CanonicalFrame::from_bbox(Point3::new(f64::NAN, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0))
            .is_none()
    );
    assert!(
        CanonicalFrame::from_bbox(
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(f64::INFINITY, 1.0, 1.0)
        )
        .is_none()
    );

    // Invalid axis/origin/scale inputs fail closed.
    assert!(
        CanonicalFrame::from_axis_origin(Point3::origin(), Vector3::new(0.0, 0.0, 0.0), 1.0)
            .is_none()
    );
    assert!(CanonicalFrame::from_axis_origin(Point3::origin(), Vector3::unit_z(), 0.0).is_none());
    assert!(CanonicalFrame::from_axis_origin(Point3::origin(), Vector3::unit_z(), -2.0).is_none());
    assert!(
        CanonicalFrame::from_axis_origin(Point3::origin(), Vector3::unit_z(), f64::NAN).is_none()
    );
    assert!(
        CanonicalFrame::from_axis_origin(
            Point3::new(f64::INFINITY, 0.0, 0.0),
            Vector3::unit_z(),
            1.0
        )
        .is_none()
    );
}

fn runaway_recurse(budget: &mut ComputeBudget) -> StdResult<(), BudgetError> {
    let mut guard = budget.enter_depth()?;
    guard.charge_step()?;
    runaway_recurse(&mut guard)
}

/// WHY: Recursive SSI and meshing walkers run on an 8 MiB native/WASM stack
/// and must halt deterministically rather than overflowing the stack.
/// ROOT CAUSE: Missing depth guards or manual depth counters leaked across
/// early returns and panics allow unbounded recursion or corrupt depth state.
/// INVARIANT: `ComputeBudget::enter_depth` + `BudgetGuard` halts infinite
/// recursion with `BudgetError::DepthExceeded` in `< 10 ms` and restores
/// `depth == 0` on both normal drop and unwind.
/// GENERALIZATION: GENERAL.
#[test]
fn compute_budget_blocks_runaway_recursion_and_restores_depth() {
    let mut budget = ComputeBudget::ssi_default();
    let started = Instant::now();
    let result = runaway_recurse(&mut budget);
    let elapsed = started.elapsed();

    assert_eq!(result, Err(BudgetError::DepthExceeded));
    assert_eq!(budget.depth(), 0, "BudgetGuard must restore depth to 0");
    assert_eq!(budget.used_steps(), budget.max_depth);
    assert!(
        elapsed.as_millis() < 10,
        "runaway recursion guard took {:?}, expected < 10 ms",
        elapsed
    );

    // Verify depth is also restored when a panic unwinds through active guards.
    let unwind_res = catch_unwind(AssertUnwindSafe(|| {
        let mut g1 = budget.enter_depth().expect("depth 1");
        assert_eq!(g1.depth(), 1);
        let g2 = g1.enter_depth().expect("depth 2");
        assert_eq!(g2.depth(), 2);
        panic!("simulated unwind");
    }));
    assert!(unwind_res.is_err());
    assert_eq!(
        budget.depth(),
        0,
        "BudgetGuard must restore depth to 0 even after unwind"
    );
}

/// WHY: Degenerate subdivision or tessellation inputs can request hundreds of
/// megabytes and trigger abort-on-OOM in native or WASM builds.
/// ROOT CAUSE: Unchecked `Vec::reserve` calls ask the global allocator for
/// unbounded buffers without consulting a per-operation ceiling.
/// INVARIANT: `ComputeBudget::ssi_default().max_bytes <= 64 MiB`,
/// `try_reserve_budgeted` rejects over-budget requests with
/// `BudgetError::MemoryExceeded` in `< 10 ms` without mutating `used_bytes`,
/// `charge_step` fails with `BudgetError::StepsExceeded`, and `ScratchVec`
/// reuses cleared capacity without recharging the budget.
/// GENERALIZATION: GENERAL.
#[test]
fn compute_budget_blocks_over_budget_allocation_fast() {
    let mut ssi = ComputeBudget::ssi_default();
    assert!(ssi.max_bytes <= 64 * 1024 * 1024);
    let meshing = ComputeBudget::meshing_default();
    assert!(meshing.max_bytes <= 64 * 1024 * 1024);

    let mut buf: Vec<u64> = Vec::new();
    let started = Instant::now();
    let over_budget = try_reserve_budgeted(&mut buf, 16 * 1024 * 1024, &mut ssi);
    let overflow = try_reserve_budgeted(&mut buf, usize::MAX, &mut ssi);
    let elapsed = started.elapsed();

    assert_eq!(over_budget, Err(BudgetError::MemoryExceeded));
    assert_eq!(overflow, Err(BudgetError::MemoryExceeded));
    assert_eq!(ssi.used_bytes(), 0);
    assert_eq!(buf.capacity(), 0);
    assert!(
        elapsed.as_millis() < 10,
        "over-budget allocation check took {:?}, expected < 10 ms",
        elapsed
    );

    // Step limit fails closed.
    let mut step_budget = ComputeBudget::new(8, 3, 8, 1024);
    assert_eq!(step_budget.charge_step(), Ok(()));
    assert_eq!(step_budget.charge_step(), Ok(()));
    assert_eq!(step_budget.charge_step(), Ok(()));
    assert_eq!(step_budget.charge_step(), Err(BudgetError::StepsExceeded));

    // ScratchVec reuse across `clear()` does not recharge within existing capacity.
    let mut scratch: ScratchVec<u64> =
        ScratchVec::try_with_capacity(64, &mut ssi).expect("small scratch allocation");
    let charged_first = ssi.used_bytes();
    assert!(charged_first > 0);
    for value in 0..32_u64 {
        scratch
            .try_push(value, &mut ssi)
            .expect("push within capacity");
    }
    scratch.clear();
    assert!(scratch.is_empty());
    assert!(scratch.capacity() >= 64);
    for value in 100..132_u64 {
        scratch
            .try_push(value, &mut ssi)
            .expect("reuse cleared capacity");
    }
    assert_eq!(
        ssi.used_bytes(),
        charged_first,
        "reusing cleared ScratchVec capacity must not charge extra bytes"
    );
    let boxed = scratch.into_boxed_slice();
    assert_eq!(boxed.len(), 32);
    assert_eq!(boxed[0], 100);
    assert_eq!(boxed[31], 131);
}
