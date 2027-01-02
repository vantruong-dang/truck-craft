//! Regression lock for the published torus/ellipsoid singular-corpus pair.

use truck_craft_geometry::prelude::*;

fn ellipsoid_patch(a: f64, b: f64, c: f64) -> GeneralSurfacePatch {
    let sphere = Sphere::new(Point3::origin(), 1.0)
        .try_into_homogeneous_bspline_surface()
        .expect("unit sphere net");
    let rows = sphere
        .control_points()
        .iter()
        .map(|row| {
            row.iter()
                .map(|point| Vector4::new(point.x * a, point.y * b, point.z * c, point.w))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let surface = BsplineSurface::new_unchecked(
        (
            sphere.knot_vector_u().clone(),
            sphere.knot_vector_v().clone(),
        ),
        rows,
    );
    let domain = SurfaceDomain::new(
        surface.knot_vector_u()[0],
        surface.knot_vector_u()[surface.knot_vector_u().len() - 1],
        surface.knot_vector_v()[0],
        surface.knot_vector_v()[surface.knot_vector_v().len() - 1],
    )
    .expect("ellipsoid domain");
    GeneralSurfacePatch::new(surface, domain).expect("ellipsoid patch")
}

#[test]
fn y23_t3_ex1_torus_ellipsoid_keeps_two_loops_and_two_isolated_points() {
    let torus = Torus::new(Point3::origin(), 4.0, 1.0)
        .try_into_homogeneous_bspline_surface()
        .expect("torus net");
    let torus_domain = SurfaceDomain::full(&torus).expect("torus domain");
    let torus_patch = GeneralSurfacePatch::new(torus, torus_domain).expect("torus patch");
    let ellipsoid_patch = ellipsoid_patch(1.0, 5.0, 2.0);
    let result = intersect_surface_patches(&torus_patch, &ellipsoid_patch, 1.0e-7)
        .expect("torus/ellipsoid intersection");
    assert_eq!(result.branches.len(), 2);
    assert!(result.branches.iter().all(|branch| branch.closed));
    assert_eq!(result.singular_points.len(), 0);
    assert_eq!(result.isolated_points.len(), 2);
    assert!(
        result
            .branches
            .iter()
            .flat_map(|branch| &branch.points)
            .all(|point| point.x.is_finite() && point.y.is_finite() && point.z.is_finite())
    );
}
