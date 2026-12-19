//! Regression tests for the extended canonical analytic SSI solvers.

use monstertruck_geometry::analytic_ssi::{
    CanonicalSurface, Cone, Cylinder, Torus, intersect_canonical,
};
use monstertruck_geometry::prelude::*;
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

fn assert_on_cone(point: Point3, cone: Cone) {
    let offset = point - cone.apex();
    let axial = offset.dot(cone.axis());
    assert!(axial >= -1.0e-8, "{point:?} is below the cone apex");
    let radial = (offset - cone.axis() * axial).magnitude();
    let expected = axial * cone.half_angle().tan();
    assert!(
        (radial - expected).abs() <= 1.0e-7 * (1.0 + radial + axial),
        "{point:?}: radial {radial:.6}, expected {expected:.6}"
    );
}

fn assert_on_torus(point: Point3, torus: Torus) {
    let offset = point - torus.center();
    let axial = offset.dot(torus.axis());
    let radial = (offset - torus.axis() * axial).magnitude();
    let ring = radial - torus.major_radius();
    let distance = (ring * ring + axial * axial).sqrt();
    assert!(
        (distance - torus.minor_radius()).abs() <= 1.0e-7 * (1.0 + torus.major_radius()),
        "{point:?}: torus distance {distance:.6}"
    );
}

fn assert_on_cylinder(point: Point3, cylinder: Cylinder) {
    assert!(
        cylinder.distance(point) <= 1.0e-7,
        "{point:?}: off cylinder by {:.3e}",
        cylinder.distance(point)
    );
}

fn assert_on_sphere(point: Point3, sphere: Sphere) {
    let distance = (point.distance(sphere.center()) - sphere.radius()).abs();
    assert!(
        distance <= 1.0e-7,
        "{point:?}: off sphere by {distance:.3e}"
    );
}

fn assert_closed_branch(branch: &monstertruck_geometry::analytic_ssi::IntersectionBranch) {
    assert!(branch.closed);
    assert!(branch.points.len() > 8);
    assert!(
        branch.points[0].distance(*branch.points.last().unwrap()) > 1.0e-9,
        "closed branches list one period without repeating the first point"
    );
}

#[test]
fn plane_cone_apex_generators_and_closed_sections() {
    let cone = Cone::new(Point3::origin(), Vector3::unit_z(), PI / 4.0).unwrap();

    let axial_plane = plane_x(0.0);
    let result = intersect_canonical(
        CanonicalSurface::Plane(axial_plane),
        CanonicalSurface::Cone(cone),
    )
    .expect("plane-cone supported");
    assert_eq!(result.branches.len(), 2);
    assert_eq!(result.singular_points, vec![Point3::origin()]);
    for branch in &result.branches {
        assert!(!branch.closed);
        for &point in &branch.points {
            assert!((point.x).abs() <= 1.0e-8);
            assert_on_cone(point, cone);
        }
    }

    let section = plane_xy(1.0);
    let result = intersect_canonical(
        CanonicalSurface::Plane(section),
        CanonicalSurface::Cone(cone),
    )
    .expect("plane-cone supported");
    assert_eq!(result.branches.len(), 1);
    let branch = &result.branches[0];
    assert!(branch.closed);
    for &point in &branch.points {
        assert!((point.z - 1.0).abs() <= 1.0e-8);
        assert!((point.x * point.x + point.y * point.y).sqrt() - 1.0 <= 1.0e-7);
        assert_on_cone(point, cone);
    }

    let below = plane_xy(-1.0);
    let result = intersect_canonical(CanonicalSurface::Plane(below), CanonicalSurface::Cone(cone))
        .expect("plane-cone supported");
    assert!(result.branches.is_empty());
    assert!(result.singular_points.is_empty());
}

#[test]
fn cone_cone_tangent_generator_is_a_single_nappe_ray() {
    let alpha_a = 0.3;
    let alpha_b = 0.4;
    let tilt = alpha_a + alpha_b;
    let a = Cone::new(Point3::origin(), Vector3::unit_z(), alpha_a).unwrap();
    let b = Cone::new(
        Point3::origin(),
        Vector3::new(tilt.sin(), 0.0, tilt.cos()),
        alpha_b,
    )
    .unwrap();
    let result = intersect_canonical(CanonicalSurface::Cone(a), CanonicalSurface::Cone(b)).unwrap();
    assert_eq!(result.branches.len(), 1);
    let branch = &result.branches[0];
    assert!(!branch.closed);
    assert_eq!(branch.points.len(), 2);
    for &point in &branch.points {
        assert_on_cone(point, a);
        assert_on_cone(point, b);
    }
    assert!(
        branch.points[1].to_vec().magnitude() > branch.points[0].to_vec().magnitude(),
        "branch runs outward from the shared apex"
    );
}

#[test]
fn plane_torus_sections_and_sphere_torus_rings() {
    let torus = Torus::new(Point3::origin(), Vector3::unit_z(), 3.0, 1.0).unwrap();

    let equatorial = plane_xy(0.0);
    let result = intersect_canonical(
        CanonicalSurface::Plane(equatorial),
        CanonicalSurface::Torus(torus),
    )
    .unwrap();
    assert_eq!(result.branches.len(), 2);
    for branch in &result.branches {
        assert!(branch.closed);
        for &point in &branch.points {
            assert!(point.z.abs() <= 1.0e-8);
            assert_on_torus(point, torus);
        }
    }

    let tangent = plane_xy(1.0);
    let result = intersect_canonical(
        CanonicalSurface::Plane(tangent),
        CanonicalSurface::Torus(torus),
    )
    .unwrap();
    assert_eq!(result.branches.len(), 1);
    assert!(result.branches[0].closed);
    for &point in &result.branches[0].points {
        assert!((point.z - 1.0).abs() <= 1.0e-8);
        assert_on_torus(point, torus);
    }

    let vertical = plane_x(0.0);
    let result = intersect_canonical(
        CanonicalSurface::Plane(vertical),
        CanonicalSurface::Torus(torus),
    )
    .unwrap();
    assert_eq!(result.branches.len(), 2);
    for branch in &result.branches {
        assert!(branch.closed);
        for &point in &branch.points {
            assert!(point.x.abs() <= 1.0e-8);
            assert_on_torus(point, torus);
        }
    }

    let sphere = Sphere::new(Point3::origin(), 10.0_f64.sqrt());
    let result = intersect_canonical(
        CanonicalSurface::Sphere(sphere),
        CanonicalSurface::Torus(torus),
    )
    .unwrap();
    assert_eq!(result.branches.len(), 2);
    for branch in &result.branches {
        assert!(branch.closed);
        for &point in &branch.points {
            assert!((point.z.abs() - 1.0).abs() <= 1.0e-7);
            assert_on_sphere(point, sphere);
            assert_on_torus(point, torus);
        }
    }
}

#[test]
fn plane_plane_long_line_covers_finite_trim_ranges() {
    let result = intersect_canonical(
        CanonicalSurface::Plane(plane_x(0.0)),
        CanonicalSurface::Plane(plane_y(0.0)),
    )
    .unwrap();
    assert_eq!(result.branches.len(), 1);
    let branch = &result.branches[0];
    assert!(!branch.closed);
    assert_eq!(branch.points.len(), 2);
    for &point in &branch.points {
        assert!(point.x.abs() <= 1.0e-8 && point.y.abs() <= 1.0e-8);
    }
    assert!(
        (branch.points[1].z - branch.points[0].z).abs() > 1.0e5,
        "unbounded line must use a long representative segment"
    );
}

#[test]
fn cylinder_cylinder_tangent_lines_and_disjoint_gap() {
    let a = Cylinder::new(Point3::origin(), Vector3::unit_z(), 1.0).unwrap();
    let tangent = Cylinder::new(Point3::new(2.0, 0.0, 0.0), Vector3::unit_z(), 1.0).unwrap();
    let result = intersect_canonical(
        CanonicalSurface::Cylinder(a),
        CanonicalSurface::Cylinder(tangent),
    )
    .unwrap();
    assert_eq!(result.branches.len(), 1);
    assert!(!result.branches[0].closed);
    for &point in &result.branches[0].points {
        assert!((point.x - 1.0).abs() <= 1.0e-7 && point.y.abs() <= 1.0e-7);
        assert_on_cylinder(point, a);
        assert_on_cylinder(point, tangent);
    }

    let miss = Cylinder::new(Point3::new(2.001, 0.0, 0.0), Vector3::unit_z(), 1.0).unwrap();
    let result = intersect_canonical(
        CanonicalSurface::Cylinder(a),
        CanonicalSurface::Cylinder(miss),
    )
    .unwrap();
    assert!(result.branches.is_empty());
    assert!(result.singular_points.is_empty());
}

#[test]
fn plane_cylinder_tangent_collapse_and_near_sunk_offsets() {
    let cylinder = Cylinder::new(Point3::origin(), Vector3::unit_z(), 1.0).unwrap();

    let tangent = intersect_canonical(
        CanonicalSurface::Plane(plane_x(1.0)),
        CanonicalSurface::Cylinder(cylinder),
    )
    .unwrap();
    assert_eq!(
        tangent.branches.len(),
        1,
        "tangent plane collapses to one line"
    );
    assert!(!tangent.branches[0].closed);
    for &point in &tangent.branches[0].points {
        assert!((point.x - 1.0).abs() <= 1.0e-7 && point.y.abs() <= 1.0e-7);
        assert_on_cylinder(point, cylinder);
    }

    let near_tangent = intersect_canonical(
        CanonicalSurface::Plane(plane_x(0.999)),
        CanonicalSurface::Cylinder(cylinder),
    )
    .unwrap();
    assert_eq!(near_tangent.branches.len(), 2);
    for branch in &near_tangent.branches {
        assert!(!branch.closed);
        for &point in &branch.points {
            assert!((point.x - 0.999).abs() <= 1.0e-7);
            assert_on_cylinder(point, cylinder);
        }
    }

    let miss = intersect_canonical(
        CanonicalSurface::Plane(plane_x(1.0001)),
        CanonicalSurface::Cylinder(cylinder),
    )
    .unwrap();
    assert!(miss.branches.is_empty());
    assert!(miss.singular_points.is_empty());
}

#[test]
fn sphere_cylinder_dedupes_tangent_circle_and_viviani_figure_eight() {
    let cylinder = Cylinder::new(Point3::origin(), Vector3::unit_z(), 1.0).unwrap();

    let tangent_sphere = Sphere::new(Point3::origin(), 1.0);
    let result = intersect_canonical(
        CanonicalSurface::Cylinder(cylinder),
        CanonicalSurface::Sphere(tangent_sphere),
    )
    .unwrap();
    assert_eq!(
        result.branches.len(),
        1,
        "coincident plus/minus roots are deduped"
    );
    assert_closed_branch(&result.branches[0]);
    assert!(result.singular_points.is_empty());
    for &point in &result.branches[0].points {
        assert!(point.z.abs() <= 1.0e-8);
        assert_on_cylinder(point, cylinder);
        assert_on_sphere(point, tangent_sphere);
    }

    let viviani = Sphere::new(Point3::new(1.0, 0.0, 0.0), 2.0);
    let result = intersect_canonical(
        CanonicalSurface::Cylinder(cylinder),
        CanonicalSurface::Sphere(viviani),
    )
    .unwrap();
    assert_eq!(result.branches.len(), 1);
    assert_eq!(result.singular_points.len(), 1);
    assert!(result.singular_points[0].distance(Point3::new(-1.0, 0.0, 0.0)) <= 1.0e-4);
    assert_closed_branch(&result.branches[0]);
    for &point in &result.branches[0].points {
        assert_on_cylinder(point, cylinder);
        assert_on_sphere(point, viviani);
    }
}
