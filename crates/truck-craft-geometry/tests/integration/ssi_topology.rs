use std::f64::consts::PI;

use truck_craft_geometry::analytic_ssi::{
    CanonicalSurface, Cone, Cylinder, Torus as AnalyticTorus,
};
use truck_craft_geometry::prelude::*;

fn assert_infallible<T: SurfaceJet2<Error = !>>() {}

#[test]
fn analytic_jets_are_infallible_and_match_parametric_derivatives() {
    assert_infallible::<Plane>();
    assert_infallible::<Sphere>();
    assert_infallible::<Torus>();
    assert_infallible::<CanonicalSurface>();

    let plane = Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 1.0),
    );
    let jet = plane
        .eval_jet2(0.25, 0.75)
        .expect("plane jet is infallible");
    assert_eq!(jet.point, plane.evaluate(0.25, 0.75));
    assert_eq!(jet.du, plane.derivative_u(0.25, 0.75));
    assert_eq!(jet.duu, Vector3::zero());

    let sphere = Sphere::new(Point3::new(1.0, -2.0, 0.5), 3.0);
    let jet = sphere
        .eval_jet2(0.7, 1.2)
        .expect("sphere jet is infallible");
    assert_eq!(jet.point, sphere.evaluate(0.7, 1.2));
    assert_eq!(jet.duv, sphere.derivative_uv(0.7, 1.2));
    assert!(jet.is_finite());

    let cylinder = CanonicalSurface::Cylinder(
        Cylinder::new(Point3::new(0.0, 0.0, 1.0), Vector3::unit_z(), 2.0).expect("cylinder"),
    );
    let jet = cylinder
        .eval_jet2(0.4, 1.5)
        .expect("cylinder jet is infallible");
    let radial = (jet.point - Point3::new(0.0, 0.0, 1.0)) - Vector3::unit_z() * 1.5;
    assert!((radial.magnitude() - 2.0).abs() < 1.0e-12);
    assert!(jet.du.dot(radial).abs() < 1.0e-12);

    let cone = CanonicalSurface::Cone(
        Cone::new(Point3::origin(), Vector3::unit_z(), PI / 6.0).expect("cone"),
    );
    let jet = cone.eval_jet2(0.3, 2.0).expect("cone jet is infallible");
    let axial = jet.point.z;
    let radial = Vector3::new(jet.point.x, jet.point.y, 0.0).magnitude();
    assert!((radial - axial * (PI / 6.0).tan()).abs() < 1.0e-12);

    let torus = CanonicalSurface::Torus(
        AnalyticTorus::new(Point3::origin(), Vector3::unit_z(), 3.0, 1.0).expect("torus"),
    );
    let jet = torus.eval_jet2(0.2, 0.9).expect("torus jet is infallible");
    let radial = (jet.point.x * jet.point.x + jet.point.y * jet.point.y).sqrt() - 3.0;
    let expected_minor = (radial * radial + jet.point.z * jet.point.z).sqrt();
    assert!((expected_minor - 1.0).abs() < 1.0e-12);
}

#[test]
fn nurbs_jet_reports_values_and_checked_error_channel() {
    let knots = (KnotVector::bezier_knot(2), KnotVector::bezier_knot(2));
    let control_points = vec![
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 1.0),
            Point3::new(0.0, 2.0, 0.0),
        ],
        vec![
            Point3::new(1.0, 0.0, 1.0),
            Point3::new(1.0, 1.0, 2.0),
            Point3::new(1.0, 2.0, 1.0),
        ],
        vec![
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(2.0, 1.0, 1.0),
            Point3::new(2.0, 2.0, 0.0),
        ],
    ];
    let surface = BsplineSurface::new(knots, control_points);
    let jet = surface.eval_jet2(0.3, 0.6).expect("finite B-spline jet");
    assert_eq!(jet.point, surface.evaluate(0.3, 0.6));
    assert_eq!(jet.du, surface.derivative_u(0.3, 0.6));
    assert_eq!(jet.dvv, surface.derivative_vv(0.3, 0.6));
    assert!(jet.is_finite());

    let knots = (KnotVector::bezier_knot(1), KnotVector::bezier_knot(1));
    let nan_surface = BsplineSurface::new(
        knots,
        vec![
            vec![Point3::origin(), Point3::new(0.0, 1.0, 0.0)],
            vec![Point3::new(1.0, 0.0, 0.0), Point3::new(f64::NAN, 1.0, 0.0)],
        ],
    );
    assert!(nan_surface.eval_jet2(0.5, 0.5).is_err());
}

#[test]
fn ssi_topology_maps_all_intersection_outcomes() {
    assert!(SsiTopology::from_nurbs_intersection(NurbsIntersection::default()).is_disjoint());

    let branch = NurbsIntersectionBranch {
        points: vec![Point3::origin(), Point3::new(1.0, 0.0, 0.0)],
        uv_a: vec![Point2::new(0.0, 0.0), Point2::new(1.0, 0.0)],
        uv_b: vec![Point2::new(0.0, 0.0), Point2::new(1.0, 0.0)],
        closed: false,
        kind: IntersectionBranchKind::Transverse,
    };
    let transverse = SsiTopology::from_nurbs_intersection(NurbsIntersection {
        branches: vec![branch.clone()],
        ..Default::default()
    });
    assert!(matches!(transverse, SsiTopology::TransverseCurves(ref curves) if curves.len() == 1));

    let singular_point = NurbsIntersectionPoint {
        point: Point3::new(0.5, 0.0, 0.0),
        uv_a: Point2::new(0.5, 0.0),
        uv_b: Point2::new(0.5, 0.0),
    };
    let singular = SsiTopology::from_nurbs_intersection(NurbsIntersection {
        branches: vec![branch],
        singular_points: vec![singular_point],
        ..Default::default()
    });
    assert!(matches!(
        singular,
        SsiTopology::SingularGraph { ref singular_nodes, ref branches }
            if singular_nodes.len() == 1 && branches.len() == 1
    ));

    let overlap = SsiTopology::from_nurbs_intersection(NurbsIntersection {
        has_coincident_region: true,
        ..Default::default()
    });
    assert!(matches!(
        overlap,
        SsiTopology::OverlapRegions { ref boundary_loops, same_sense: true }
            if boundary_loops.is_empty()
    ));
}

#[test]
fn intersecting_planes_reuse_worker_scratch_and_clear_on_error() {
    let xy = Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    );
    let yz = Plane::new(
        Point3::origin(),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(0.0, 0.0, 1.0),
    );
    let domain = SurfaceDomain::new(-1.0, 1.0, -1.0, 1.0).expect("domain");
    let patch_a = xy.to_ssi_patch(domain).expect("xy patch");
    let patch_b = yz.to_ssi_patch(domain).expect("yz patch");

    let mut scratch = SsiScratch::new();
    let first = intersect_surface_patches_with_scratch(&patch_a, &patch_b, 1.0e-8, &mut scratch)
        .expect("plane intersection");
    assert!(!first.branches.is_empty());
    assert!(scratch.retained_capacity() > 0);

    assert_eq!(
        intersect_surface_patches_with_scratch(&patch_a, &patch_b, 0.0, &mut scratch),
        Err(SsiError::InvalidTolerance)
    );
    let second = intersect_surface_patches_with_scratch(&patch_a, &patch_b, 1.0e-8, &mut scratch)
        .expect("plane intersection after error");
    assert_eq!(first, second);
}

#[test]
fn paraboloid_nurbs_tangent_plane_not_disjoint() {
    // A NURBS paraboloid z = x^2 + y^2 touching the plane z = 0 reports a
    // single isolated tangential point (no 1D branch, no crossing singular
    // curve). The unified topology must keep that as SingularGraph, never
    // collapsing it to Disjoint.
    let tangent = NurbsIntersection {
        isolated_points: vec![NurbsIntersectionPoint {
            point: Point3::origin(),
            uv_a: Point2::new(0.5, 0.5),
            uv_b: Point2::new(0.0, 0.0),
        }],
        ..Default::default()
    };
    let topology = SsiTopology::from_nurbs_intersection(tangent);
    assert!(
        !topology.is_disjoint(),
        "isolated tangential contact must never collapse to Disjoint"
    );
    match topology {
        SsiTopology::SingularGraph {
            singular_nodes,
            branches,
        } => {
            assert_eq!(singular_nodes.len(), 1, "one isolated tangent node");
            assert_eq!(singular_nodes[0].point, Point3::origin());
            assert!(branches.is_empty(), "tangent contact has no 1D branch");
        }
        other => panic!("expected SingularGraph for isolated tangent, got {other:?}"),
    }
}
