//! Architecture and historic-regression guards for analytic SSI and work metering.
//!
//! These guards cover the canonical analytic SSI dispatch table and the
//! parallel-safe division work meter. Each behavioral guard names the commit
//! that introduced the regression it prevents.

use monstertruck_geometry::analytic_ssi::{
    CanonicalSurface, Cone, Cylinder, Torus, intersect_canonical,
};
use monstertruck_geometry::prelude::*;
use monstertruck_traits::ParametricSurface;
use monstertruck_traits::algo::surface::{
    parameter_division_with_budget, take_division_totals, take_division_work,
};
use std::f64::consts::PI;

fn plane_xy(z: f64) -> Plane {
    Plane::new(
        Point3::new(0.0, 0.0, z),
        Point3::new(1.0, 0.0, z),
        Point3::new(0.0, 1.0, z),
    )
}

fn plane_x(x: f64) -> Plane {
    Plane::new(
        Point3::new(x, 0.0, 0.0),
        Point3::new(x, 1.0, 0.0),
        Point3::new(x, 0.0, 1.0),
    )
}

fn plane_y(y: f64) -> Plane {
    Plane::new(
        Point3::new(0.0, y, 0.0),
        Point3::new(1.0, y, 0.0),
        Point3::new(0.0, y, 1.0),
    )
}

fn assert_on_cone(point: Point3, cone: Cone, label: &str) {
    let offset = point - cone.apex();
    let axial = offset.dot(cone.axis());
    assert!(
        axial >= -1.0e-8,
        "{label}: {point:?} is below the cone apex"
    );
    let radial = (offset - cone.axis() * axial).magnitude();
    let expected = axial * cone.half_angle().tan();
    assert!(
        (radial - expected).abs() <= 1.0e-7 * (1.0 + radial + axial),
        "{label}: {point:?}: radial {radial:.6}, expected {expected:.6}"
    );
}

fn assert_on_torus(point: Point3, torus: Torus, label: &str) {
    let offset = point - torus.center();
    let axial = offset.dot(torus.axis());
    let radial = (offset - torus.axis() * axial).magnitude();
    let ring = radial - torus.major_radius();
    let distance = (ring * ring + axial * axial).sqrt();
    assert!(
        (distance - torus.minor_radius()).abs()
            <= 1.0e-7 * (1.0 + torus.major_radius() + torus.minor_radius()),
        "{label}: {point:?}: torus distance {distance:.6}"
    );
}

fn assert_point_on(surface: CanonicalSurface, point: Point3, label: &str) {
    assert!(
        point.x.is_finite() && point.y.is_finite() && point.z.is_finite(),
        "{label}: non-finite point {point:?}"
    );
    match surface {
        CanonicalSurface::Plane(plane) => {
            let residual = (point - plane.origin()).dot(plane.normal()).abs();
            assert!(
                residual <= 1.0e-5 * (1.0 + plane.origin().to_vec().magnitude()),
                "{label}: {point:?} off plane by {residual:.3e}"
            );
        }
        CanonicalSurface::Cylinder(cylinder) => {
            let distance = cylinder.distance(point);
            assert!(
                distance <= 1.0e-5 * cylinder.radius().max(1.0),
                "{label}: {point:?} off cylinder by {distance:.3e}"
            );
        }
        CanonicalSurface::Sphere(sphere) => {
            let distance = (point.distance(sphere.center()) - sphere.radius()).abs();
            assert!(
                distance <= 1.0e-5 * sphere.radius().max(1.0),
                "{label}: {point:?} off sphere by {distance:.3e}"
            );
        }
        CanonicalSurface::Cone(cone) => assert_on_cone(point, cone, label),
        CanonicalSurface::Torus(torus) => assert_on_torus(point, torus, label),
    }
}

/// Regression for `f1528a6d`: every supported canonical pair returns `Some`
/// in both argument orders, with samples on both carriers.
#[test]
fn canonical_ssi_dispatch_covers_plane_cyl_circle_cone_torus_pairs_f1528a6d() {
    let plane_xy0 = CanonicalSurface::Plane(plane_xy(0.0));
    let plane_x0 = CanonicalSurface::Plane(plane_x(0.0));
    let plane_y0 = CanonicalSurface::Plane(plane_y(0.0));
    let plane_cone_section = CanonicalSurface::Plane(plane_xy(1.0));
    let cylinder_z = CanonicalSurface::Cylinder(
        Cylinder::new(Point3::origin(), Vector3::unit_z(), 1.0).expect("cylinder"),
    );
    let cylinder_x = CanonicalSurface::Cylinder(
        Cylinder::new(Point3::origin(), Vector3::unit_x(), 1.0).expect("cylinder"),
    );
    let sphere_2 = CanonicalSurface::Sphere(Sphere::new(Point3::origin(), 2.0));
    let sphere_torus = CanonicalSurface::Sphere(Sphere::new(Point3::origin(), 10.0_f64.sqrt()));
    let cone_section = CanonicalSurface::Cone(
        Cone::new(Point3::origin(), Vector3::unit_z(), PI / 4.0).expect("cone"),
    );
    let torus = CanonicalSurface::Torus(
        Torus::new(Point3::origin(), Vector3::unit_z(), 3.0, 1.0).expect("torus"),
    );
    let cone_a = CanonicalSurface::Cone(
        Cone::new(Point3::origin(), Vector3::unit_z(), 0.3).expect("cone a"),
    );
    let cone_b = CanonicalSurface::Cone(
        Cone::new(
            Point3::origin(),
            Vector3::new((0.3_f64 + 0.4).sin(), 0.0, (0.3_f64 + 0.4).cos()),
            0.4,
        )
        .expect("cone b"),
    );

    let pairs = [
        ("Plane x Plane", plane_x0, plane_y0),
        ("Plane x Cylinder", plane_x0, cylinder_z),
        ("Plane x Sphere", plane_xy0, sphere_2),
        ("Plane x Cone", plane_cone_section, cone_section),
        ("Plane x Torus", plane_xy0, torus),
        ("Cylinder x Cylinder", cylinder_z, cylinder_x),
        ("Cone x Cone", cone_a, cone_b),
        ("Sphere x Torus", sphere_torus, torus),
    ];

    for (label, a, b) in pairs {
        for (order, first, second) in [("forward", a, b), ("reversed", b, a)] {
            let result = intersect_canonical(first, second)
                .unwrap_or_else(|| panic!("{label} ({order}) is not dispatched"));
            assert!(
                !result.branches.is_empty() || !result.singular_points.is_empty(),
                "{label} ({order}) returned no branches or singular points"
            );
            for branch in &result.branches {
                assert!(
                    branch.points.len() >= 2,
                    "{label} ({order}): degenerate branch with {} points",
                    branch.points.len()
                );
                for &point in &branch.points {
                    assert_point_on(first, point, &format!("{label} ({order}) first"));
                    assert_point_on(second, point, &format!("{label} ({order}) second"));
                }
            }
            for &point in &result.singular_points {
                assert_point_on(first, point, &format!("{label} ({order}) singular first"));
                assert_point_on(second, point, &format!("{label} ({order}) singular second"));
            }
        }
    }
}

/// Regressions for `8e508545` and `f1528a6d`: plane-cylinder grazing offsets
/// keep two branches while exact tangency collapses and near-misses are empty.
#[test]
fn plane_cylinder_grazing_keeps_branches_and_near_misses_collapse_8e508545_f1528a6d() {
    let cylinder = CanonicalSurface::Cylinder(
        Cylinder::new(Point3::origin(), Vector3::unit_z(), 1.0).expect("cylinder"),
    );
    for offset in [0.99, 0.999, 0.9999] {
        let plane = CanonicalSurface::Plane(plane_x(offset));
        let result = intersect_canonical(plane, cylinder)
            .unwrap_or_else(|| panic!("grazing offset {offset} unsupported"));
        assert_eq!(
            result.branches.len(),
            2,
            "grazing offset {offset} must keep two distinct branches"
        );
        for branch in &result.branches {
            assert!(
                !branch.closed,
                "grazing offset {offset}: open cylinder-plane branches are not closed"
            );
            for &point in &branch.points {
                assert!(
                    (point.x - offset).abs() <= 1.0e-7,
                    "grazing offset {offset}: point {point:?} is off the cutting plane"
                );
                assert_point_on(plane, point, &format!("grazing {offset} plane"));
                assert_point_on(cylinder, point, &format!("grazing {offset} cylinder"));
            }
        }
    }

    let tangent = intersect_canonical(CanonicalSurface::Plane(plane_x(1.0)), cylinder)
        .expect("exact tangency supported");
    assert_eq!(
        tangent.branches.len(),
        1,
        "exact tangency collapses to one branch"
    );
    assert!(!tangent.branches[0].closed);
    for &point in &tangent.branches[0].points {
        assert_point_on(
            CanonicalSurface::Plane(plane_x(1.0)),
            point,
            "tangent plane",
        );
        assert_point_on(cylinder, point, "tangent cylinder");
    }

    let miss = intersect_canonical(CanonicalSurface::Plane(plane_x(1.0001)), cylinder)
        .expect("near-miss pair supported");
    assert!(
        miss.branches.is_empty() && miss.singular_points.is_empty(),
        "near-miss plane must produce an empty intersection, not a phantom branch"
    );
}

#[derive(Clone, Copy, Debug)]
struct NonConvergingSurface;

impl ParametricSurface for NonConvergingSurface {
    type Point = Point3;
    type Vector = Vector3;

    fn evaluate(&self, u: f64, v: f64) -> Point3 {
        Point3::new(u, v, f64::sin(1.0e9 * u) * f64::cos(1.0e9 * v))
    }

    fn derivative_u(&self, _: f64, _: f64) -> Vector3 {
        Vector3::unit_x()
    }

    fn derivative_v(&self, _: f64, _: f64) -> Vector3 {
        Vector3::unit_y()
    }

    fn derivative_uu(&self, _: f64, _: f64) -> Vector3 {
        Vector3::zero()
    }

    fn derivative_uv(&self, _: f64, _: f64) -> Vector3 {
        Vector3::zero()
    }

    fn derivative_vv(&self, _: f64, _: f64) -> Vector3 {
        Vector3::zero()
    }

    fn derivative_mn(&self, m: usize, n: usize, u: f64, v: f64) -> Vector3 {
        match (m, n) {
            (0, 0) => self.evaluate(u, v).to_vec(),
            (1, 0) => self.derivative_u(u, v),
            (0, 1) => self.derivative_v(u, v),
            _ => Vector3::zero(),
        }
    }
}

/// Regression for `b4414965`: the thread-local work meter is exact on every
/// parallel thread and the process-wide totals include every thread's work.
#[test]
fn division_work_meter_is_stable_across_parallel_threads_b4414965() {
    let _ = take_division_totals();
    let workers = 8;
    let handles: Vec<_> = (0..workers)
        .map(|_| {
            std::thread::spawn(|| {
                let _ = take_division_work();
                let budgeted = parameter_division_with_budget(
                    &NonConvergingSurface,
                    ((0.0, 1.0), (0.0, 1.0)),
                    0.01,
                    1024,
                );
                let work = take_division_work();
                (
                    budgeted.cells,
                    budgeted.truncated,
                    work.cells,
                    work.truncated,
                )
            })
        })
        .collect();

    let results: Vec<_> = handles
        .into_iter()
        .map(|handle| handle.join().expect("work-meter worker"))
        .collect();
    let expected_cells: u64 = results.iter().map(|result| result.0).sum();
    for (budgeted_cells, budgeted_truncated, work_cells, work_truncated) in results {
        assert_eq!(
            work_cells, budgeted_cells,
            "thread-local meter must charge exactly its own division"
        );
        assert!(budgeted_truncated, "non-converging surface must truncate");
        assert_eq!(
            work_truncated, budgeted_truncated,
            "thread-local truncation flag must match the division"
        );
    }

    let (total_cells, truncations) = take_division_totals();
    assert!(
        total_cells >= expected_cells,
        "global cells {total_cells} did not include the {expected_cells} cells across threads"
    );
    assert!(
        truncations >= workers as u64,
        "global truncations {truncations} did not include all {workers} truncated divisions"
    );
}
