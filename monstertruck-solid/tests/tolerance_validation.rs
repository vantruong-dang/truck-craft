//! Boolean entry points reject non-finite and sub-tolerance values up front.

use monstertruck_modeling::*;
use monstertruck_solid::{ShapeOpsError, and, difference, or, symmetric_difference};
use std::result::Result;

fn cube() -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::origin(),
        Point3::new(1.0, 1.0, 1.0),
    ]))
}

fn assert_invalid(label: &str, tol: f64, result: Result<Solid, ShapeOpsError>) {
    match result {
        Err(ShapeOpsError::InvalidTolerance) => {}
        Err(other) => panic!("{label} with tol {tol:?}: wrong error {other}"),
        Ok(solid) => panic!(
            "{label} with tol {tol:?}: returned Ok with {} shells",
            solid.boundaries().len()
        ),
    }
}

#[test]
fn invalid_tolerances_return_invalid_tolerance() {
    let a = cube();
    let b = cube();
    for tol in [
        0.0,
        -0.05,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.0e-7,
    ] {
        assert_invalid("and", tol, and(&a, &b, tol));
        assert_invalid("or", tol, or(&a, &b, tol));
        assert_invalid("difference", tol, difference(&a, &b, tol));
        assert_invalid(
            "symmetric_difference",
            tol,
            symmetric_difference(&a, &b, tol),
        );
    }
}
