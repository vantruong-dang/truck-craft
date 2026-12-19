use monstertruck_geometry::prelude::*;

fn paraboloid() -> NurbsSurface<Vector4> {
    let ku = KnotVector::bezier_knot(2);
    let kv = KnotVector::bezier_knot(2);
    let xs = [-1.0, 0.0, 1.0];
    let zs = [1.0, -1.0, 1.0];
    let rows = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| {
                    let p = Point3::new(xs[i], xs[j], zs[i] + zs[j]);
                    Vector4::new(p.x, p.y, p.z, 1.0)
                })
                .collect()
        })
        .collect();
    NurbsSurface::new(BsplineSurface::new_unchecked((ku, kv), rows))
}

fn main() {
    let surf = paraboloid();
    let plane = Plane::new(
        Point3::new(0.0, 0.0, 1.0),
        Point3::new(1.0, 0.0, 1.0),
        Point3::new(0.0, 1.0, 1.0),
    );
    let domain = SurfaceDomain::new(-1.0, 1.0, -1.0, 1.0).unwrap();
    let result = intersect_general_surfaces(&plane, domain, &surf, domain, 1.0e-8).unwrap();
    println!("branches={}", result.branches.len());
    for (i, b) in result.branches.iter().enumerate() {
        println!(
            "branch {i}: closed={} points={} first={:?} last={:?}",
            b.closed,
            b.points.len(),
            b.points.first(),
            b.points.last()
        );
    }
    println!(
        "isolated={} singular={} coincident={}",
        result.isolated_points.len(),
        result.singular_points.len(),
        result.has_coincident_region
    );
}
