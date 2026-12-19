//! Unit tests for the canonical analytic SSI dispatch.

use monstertruck_geometry::analytic_ssi::{CanonicalSurface, Cylinder, intersect_canonical};
use monstertruck_geometry::prelude::*;
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

fn plane_xy(z: f64) -> Plane {
    Plane::new(
        Point3::new(0.0, 0.0, z),
        Point3::new(1.0, 0.0, z),
        Point3::new(0.0, 1.0, z),
    )
}

fn assert_on_plane(point: Point3, plane: Plane) {
    let distance = (point - plane.origin()).dot(plane.normal()).abs();
    assert!(distance < 1.0e-8, "{point:?} is {distance:.3e} off plane");
}

fn assert_on_cylinder(point: Point3, cylinder: Cylinder) {
    let distance = cylinder.distance(point);
    assert!(
        distance < 1.0e-8,
        "{point:?} is {distance:.3e} off cylinder"
    );
}

fn assert_on_sphere(point: Point3, sphere: Sphere) {
    let distance = (point.distance(sphere.center()) - sphere.radius()).abs();
    assert!(distance < 1.0e-8, "{point:?} is {distance:.3e} off sphere");
}

fn all_points(result: &AnalyticIntersection) -> impl Iterator<Item = Point3> + '_ {
    result
        .branches
        .iter()
        .flat_map(|branch| branch.points.iter().copied())
}

use monstertruck_geometry::analytic_ssi::AnalyticIntersection;

#[test]
fn recognizes_plane_sphere_and_extruded_circle_cylinder() {
    let plane = plane_xy(3.0);
    let recognized = CanonicalSurface::recognize(&plane).expect("plane recognized");
    assert!(matches!(recognized, CanonicalSurface::Plane(_)));

    let kind = AnalyticSurfaceKind::SphericalRevolution(SphericalRevolutionSurface {
        center: Point3::new(1.0, 2.0, 3.0),
        radius: 4.0,
        axis: Vector3::unit_z(),
        meridian_direction: Vector3::unit_x(),
        profile_range: (0.0, PI),
        revolution_range: (0.0, 2.0 * PI),
    });
    let sphere = CanonicalSurface::from_analytic_kind(kind).expect("sphere recognized");
    match sphere {
        CanonicalSurface::Sphere(sphere) => {
            assert_eq!(sphere.center(), Point3::new(1.0, 2.0, 3.0));
            assert_eq!(sphere.radius(), 4.0);
        }
        _ => panic!("expected sphere"),
    }

    let h = FRAC_1_SQRT_2;
    let arc = BsplineCurve::new(
        KnotVector::bezier_knot(2),
        vec![
            Vector4::new(1.0, 0.0, 0.0, 1.0),
            Vector4::new(h, h, 0.0, h),
            Vector4::new(0.0, 1.0, 0.0, 1.0),
        ],
    );
    let extrusion = HomogeneousExtrusionSurface {
        curve: arc,
        vector: Vector3::new(0.0, 0.0, 2.0),
        curve_axis: SurfaceParameterAxis::U,
        extrusion_axis: SurfaceParameterAxis::V,
        curve_range: (0.0, 1.0),
        extrusion_range: (0.0, 1.0),
    };
    let cylinder =
        CanonicalSurface::from_analytic_kind(AnalyticSurfaceKind::HomogeneousExtrusion(extrusion))
            .expect("cylinder recognized");
    match cylinder {
        CanonicalSurface::Cylinder(cylinder) => {
            assert!(cylinder.origin().distance(Point3::origin()) < 1.0e-8);
            assert!(cylinder.axis().cross(Vector3::unit_z()).magnitude() < 1.0e-8);
            assert!((cylinder.radius() - 1.0).abs() < 1.0e-8);
        }
        _ => panic!("expected cylinder"),
    }
}

#[test]
fn cylinder_cylinder_equal_radius_perpendicular_has_steinmetz_singularities() {
    let vertical = Cylinder::new(Point3::origin(), Vector3::unit_z(), 2.0).unwrap();
    let horizontal = Cylinder::new(Point3::new(0.0, 0.0, 5.0), Vector3::unit_x(), 2.0).unwrap();
    let result = intersect_canonical(
        CanonicalSurface::Cylinder(vertical),
        CanonicalSurface::Cylinder(horizontal),
    )
    .expect("supported pair");
    assert_eq!(result.branches.len(), 2, "two ellipse branches");
    assert!(result.branches.iter().all(|branch| branch.closed));
    assert_eq!(result.singular_points.len(), 2, "two Steinmetz points");
    for branch in &result.branches {
        assert_eq!(branch.points.len(), 256);
        for &point in &branch.points {
            assert_on_cylinder(point, vertical);
            assert_on_cylinder(point, horizontal);
        }
    }
    for &point in &result.singular_points {
        assert_on_cylinder(point, vertical);
        assert_on_cylinder(point, horizontal);
    }
}

#[test]
fn cylinder_cylinder_equal_radius_inclined_axes() {
    let angle = PI / 4.0;
    let vertical = Cylinder::new(Point3::origin(), Vector3::unit_z(), 2.0).unwrap();
    let inclined = Cylinder::new(
        Point3::new(0.0, 0.0, 5.0),
        Vector3::new(angle.sin(), 0.0, angle.cos()),
        2.0,
    )
    .unwrap();
    let result = intersect_canonical(
        CanonicalSurface::Cylinder(vertical),
        CanonicalSurface::Cylinder(inclined),
    )
    .expect("supported pair");
    assert!(!result.branches.is_empty());
    assert!(result.branches.iter().all(|branch| branch.closed));
    for point in all_points(&result) {
        assert_on_cylinder(point, vertical);
        assert_on_cylinder(point, inclined);
    }
    for &point in &result.singular_points {
        assert_on_cylinder(point, vertical);
        assert_on_cylinder(point, inclined);
    }
}

#[test]
fn cylinder_cylinder_unequal_radii() {
    let vertical = Cylinder::new(Point3::origin(), Vector3::unit_z(), 2.0).unwrap();
    let horizontal = Cylinder::new(Point3::new(0.0, 0.0, 5.0), Vector3::unit_x(), 1.0).unwrap();
    let result = intersect_canonical(
        CanonicalSurface::Cylinder(vertical),
        CanonicalSurface::Cylinder(horizontal),
    )
    .expect("supported pair");
    assert!(!result.branches.is_empty());
    assert!(all_points(&result).count() > 2);
    for point in all_points(&result) {
        assert_on_cylinder(point, vertical);
        assert_on_cylinder(point, horizontal);
    }
}

#[test]
fn cylinder_cylinder_small_axis_offsets() {
    let base = Cylinder::new(Point3::origin(), Vector3::unit_z(), 2.0).unwrap();
    let parallel = Cylinder::new(Point3::new(1.0e-3, 0.0, 0.0), Vector3::unit_z(), 2.0).unwrap();
    let parallel_result = intersect_canonical(
        CanonicalSurface::Cylinder(base),
        CanonicalSurface::Cylinder(parallel),
    )
    .expect("supported pair");
    assert_eq!(
        parallel_result.branches.len(),
        2,
        "two parallel intersection lines"
    );
    for point in all_points(&parallel_result) {
        assert_on_cylinder(point, base);
        assert_on_cylinder(point, parallel);
    }

    let skew = Cylinder::new(Point3::new(0.0, 1.0e-3, 5.0), Vector3::unit_x(), 2.0).unwrap();
    let skew_result = intersect_canonical(
        CanonicalSurface::Cylinder(base),
        CanonicalSurface::Cylinder(skew),
    )
    .expect("supported pair");
    assert!(!skew_result.branches.is_empty());
    for point in all_points(&skew_result) {
        assert_on_cylinder(point, base);
        assert_on_cylinder(point, skew);
    }
}

#[test]
fn plane_cylinder_perpendicular_inclined_and_through_axis() {
    let cylinder = Cylinder::new(Point3::origin(), Vector3::unit_z(), 2.0).unwrap();
    let perpendicular = plane_xy(0.0);
    let result = intersect_canonical(
        CanonicalSurface::Plane(perpendicular),
        CanonicalSurface::Cylinder(cylinder),
    )
    .expect("supported pair");
    assert_eq!(result.branches.len(), 1);
    assert!(result.branches[0].closed);
    for &point in &result.branches[0].points {
        assert_on_plane(point, perpendicular);
        assert_on_cylinder(point, cylinder);
    }

    let inclined = Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, -1.0),
    );
    let result = intersect_canonical(
        CanonicalSurface::Plane(inclined),
        CanonicalSurface::Cylinder(cylinder),
    )
    .expect("supported pair");
    assert_eq!(result.branches.len(), 1);
    assert!(result.branches[0].closed);
    for &point in &result.branches[0].points {
        assert_on_plane(point, inclined);
        assert_on_cylinder(point, cylinder);
    }

    let through_axis = Plane::new(
        Point3::origin(),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(0.0, 0.0, 1.0),
    );
    let result = intersect_canonical(
        CanonicalSurface::Plane(through_axis),
        CanonicalSurface::Cylinder(cylinder),
    )
    .expect("supported pair");
    assert_eq!(result.branches.len(), 2);
    for point in all_points(&result) {
        assert_on_plane(point, through_axis);
        assert_on_cylinder(point, cylinder);
    }
}

#[test]
fn cylinder_sphere_and_sphere_sphere_circles() {
    let cylinder = Cylinder::new(Point3::origin(), Vector3::unit_z(), 2.0).unwrap();
    let sphere = Sphere::new(Point3::origin(), 3.0);
    let result = intersect_canonical(
        CanonicalSurface::Cylinder(cylinder),
        CanonicalSurface::Sphere(sphere),
    )
    .expect("supported pair");
    assert_eq!(result.branches.len(), 2);
    for branch in &result.branches {
        assert!(branch.closed);
        for &point in &branch.points {
            assert_on_cylinder(point, cylinder);
            assert_on_sphere(point, sphere);
        }
    }

    let a = Sphere::new(Point3::new(0.0, 0.0, 1.0), SQRT_2);
    let b = Sphere::new(Point3::new(0.0, 0.0, -1.0), SQRT_2);
    let result = intersect_canonical(CanonicalSurface::Sphere(a), CanonicalSurface::Sphere(b))
        .expect("supported pair");
    assert_eq!(result.branches.len(), 1);
    assert!(result.branches[0].closed);
    for &point in &result.branches[0].points {
        assert_on_sphere(point, a);
        assert_on_sphere(point, b);
        assert!(point.z.abs() < 1.0e-8);
    }
}

#[test]
fn disjoint_parallel_plane_cylinder_is_proven_empty() {
    let cylinder = Cylinder::new(Point3::origin(), Vector3::unit_z(), 2.0).unwrap();
    let parallel = Plane::new(
        Point3::new(3.0, 0.0, 0.0),
        Point3::new(3.0, 1.0, 0.0),
        Point3::new(3.0, 0.0, 1.0),
    );
    let result = intersect_canonical(
        CanonicalSurface::Plane(parallel),
        CanonicalSurface::Cylinder(cylinder),
    )
    .expect("supported pair");
    assert!(result.branches.is_empty());
    assert!(result.singular_points.is_empty());
}
