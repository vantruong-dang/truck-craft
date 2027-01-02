//! Integration tests for Stage 2F-1a: pull-parallel ruled spline face drafting
//! and closed-void shelling.

use std::collections::HashMap;
use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::draft::shell_solid_closed_void;
use truck_craft_solid::{ShellError, draft_faces};
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;
type TFace = truck_craft_modeling::Face;

const DEG: f64 = PI / 180.0;

/// Acid-2 spline outline: the C2 periodic cubic from `expected/values.py`
/// expressed as eight cubic Bezier segments.
const SPLINE_BEZIER: [[[f64; 2]; 4]; 8] = [
    [
        [60.0, 0.0],
        [60.2990388147, 11.5622806966],
        [51.9793578748, 23.0940512294],
        [42.0, 30.0],
    ],
    [
        [42.0, 30.0],
        [29.684987912, 38.5222760477],
        [14.842493956, 40.0],
        [0.0, 40.0],
    ],
    [
        [0.0, 40.0],
        [-14.842493956, 40.0],
        [-29.684987912, 38.5222760477],
        [-42.0, 30.0],
    ],
    [
        [-42.0, 30.0],
        [-51.9793578748, 23.0940512294],
        [-60.2990388147, 11.5622806966],
        [-60.0, 0.0],
    ],
    [
        [-60.0, 0.0],
        [-59.715483974, -11.0007597434],
        [-51.6290549675, -22.0291381645],
        [-42.0, -28.0],
    ],
    [
        [-42.0, -28.0],
        [-29.6827803053, -35.6377606362],
        [-14.8413901526, -35.0],
        [0.0, -35.0],
    ],
    [
        [0.0, -35.0],
        [14.8413901526, -35.0],
        [29.6827803053, -35.6377606362],
        [42.0, -28.0],
    ],
    [
        [42.0, -28.0],
        [51.6290549675, -22.0291381645],
        [59.715483974, -11.0007597434],
        [60.0, 0.0],
    ],
];

fn spline_outline_solid(height: f64) -> TSolid {
    let vertices: Vec<Vertex> = SPLINE_BEZIER
        .iter()
        .map(|segment| builder::vertex(Point3::new(segment[0][0], segment[0][1], 0.0)))
        .collect();
    let edges: Vec<Edge> = SPLINE_BEZIER
        .iter()
        .enumerate()
        .map(|(index, segment)| {
            let v0 = &vertices[index];
            let v1 = &vertices[(index + 1) % SPLINE_BEZIER.len()];
            let p1 = Point3::new(segment[1][0], segment[1][1], 0.0);
            let p2 = Point3::new(segment[2][0], segment[2][1], 0.0);
            builder::bezier(v0, v1, vec![p1, p2])
        })
        .collect();
    let wire: Wire = Wire::from(edges);
    profile::solid_from_planar_profile::<Curve, Surface>(vec![wire], Vector3::new(0.0, 0.0, height))
        .expect("acid-2 spline extrusion")
}

fn cuboid(min: [f64; 3], max: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::new();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::new();
    let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
    for tri in mesh.faces().triangle_iter() {
        let ids = tri.map(|v| {
            let p = mesh.positions()[v.pos];
            let k = (bits(p.x), bits(p.y), bits(p.z));
            let next = nodes.len();
            *nodes.entry(k).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let fwd = a < b;
            let key = if fwd { (a, b) } else { (b, a) };
            let entry = edges.entry(key).or_default();
            if fwd {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    let (mut open, mut non_manifold, mut inverted) = (0, 0, 0);
    for &(f, b) in edges.values() {
        let u = f + b;
        if u == 1 {
            open += 1;
        } else if u > 2 {
            non_manifold += 1;
        } else if f != 1 || b != 1 {
            inverted += 1;
        }
    }
    (open, non_manifold, inverted)
}

fn triangle_self_intersections(mesh: &PolygonMesh, tol: f64) -> usize {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::new();
    let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
    let mut tris = Vec::<([usize; 3], [Point3; 3], [f64; 3], [f64; 3])>::new();
    for tri in mesh.faces().triangle_iter() {
        let pts = tri.map(|v| mesh.positions()[v.pos]);
        let ids = tri.map(|v| {
            let p = mesh.positions()[v.pos];
            let k = (bits(p.x), bits(p.y), bits(p.z));
            let next = nodes.len();
            *nodes.entry(k).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        let min = [
            pts[0].x.min(pts[1].x).min(pts[2].x) - tol,
            pts[0].y.min(pts[1].y).min(pts[2].y) - tol,
            pts[0].z.min(pts[1].z).min(pts[2].z) - tol,
        ];
        let max = [
            pts[0].x.max(pts[1].x).max(pts[2].x) + tol,
            pts[0].y.max(pts[1].y).max(pts[2].y) + tol,
            pts[0].z.max(pts[1].z).max(pts[2].z) + tol,
        ];
        tris.push((ids, pts, min, max));
    }

    let seg_tri_intersect = |a: Point3, b: Point3, t: [Point3; 3]| -> bool {
        let d = b - a;
        let e1 = t[1] - t[0];
        let e2 = t[2] - t[0];
        let p = d.cross(e2);
        let det = e1.dot(p);
        if det.abs() <= 1.0e-12 {
            return false;
        }
        let inv = 1.0 / det;
        let s = a - t[0];
        let u = s.dot(p) * inv;
        if u <= 1.0e-6 || u >= 1.0 - 1.0e-6 {
            return false;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv;
        if v <= 1.0e-6 || u + v >= 1.0 - 1.0e-6 {
            return false;
        }
        let w = e2.dot(q) * inv;
        w > 1.0e-6 && w < 1.0 - 1.0e-6
    };

    let mut count = 0usize;
    for i in 0..tris.len() {
        for j in (i + 1)..tris.len() {
            let (id_a, pa, min_a, max_a) = tris[i];
            let (id_b, pb, min_b, max_b) = tris[j];
            if max_a[0] < min_b[0]
                || max_b[0] < min_a[0]
                || max_a[1] < min_b[1]
                || max_b[1] < min_a[1]
                || max_a[2] < min_b[2]
                || max_b[2] < min_a[2]
            {
                continue;
            }
            if id_a.iter().any(|x| id_b.contains(x)) {
                continue;
            }
            let hit = seg_tri_intersect(pa[0], pa[1], pb)
                || seg_tri_intersect(pa[1], pa[2], pb)
                || seg_tri_intersect(pa[2], pa[0], pb)
                || seg_tri_intersect(pb[0], pb[1], pa)
                || seg_tri_intersect(pb[1], pb[2], pa)
                || seg_tri_intersect(pb[2], pb[0], pa);
            if hit {
                count += 1;
            }
        }
    }
    count
}

fn welded_polygon(solid: &TSolid, tol: f64) -> PolygonMesh {
    let mut poly = solid.triangulation(tol).to_polygon();
    poly.put_together_same_attrs(TOLERANCE * 2.0);
    poly.remove_degenerate_faces();
    poly
}

fn assert_watertight_zero_si(solid: &TSolid, tol: f64) -> PolygonMesh {
    for shell in solid.boundaries() {
        assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    }
    assert!(solid.is_geometric_consistent());
    let poly = welded_polygon(solid, tol);
    let (open, nm, inv) = edge_watertightness(&poly);
    assert_eq!((open, nm, inv), (0, 0, 0), "expected 0/0/0 watertight mesh");
    let si = triangle_self_intersections(&poly, tol * 0.25);
    assert_eq!(si, 0, "expected SI == 0, got {si}");
    poly
}

/// Checks the outward winding field on every sampled triangle: material side
/// winding is one and exterior/cavity side winding is zero, with no flipped,
/// open, nested, or negative winding probes.
fn assert_gwn_clean(poly: &PolygonMesh) {
    let positions = poly.positions().to_vec();
    if positions.is_empty() {
        panic!("GWN audit received an empty mesh");
    }
    let triangles: Vec<[usize; 3]> = poly
        .faces()
        .triangle_iter()
        .map(|tri| tri.map(|v| v.pos))
        .filter(|tri| tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0])
        .collect();
    assert!(!triangles.is_empty(), "expected non-empty triangle mesh");
    let min = positions.iter().copied().fold(
        Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        |acc, p| Point3::new(acc.x.min(p.x), acc.y.min(p.y), acc.z.min(p.z)),
    );
    let max = positions.iter().copied().fold(
        Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        |acc, p| Point3::new(acc.x.max(p.x), acc.y.max(p.y), acc.z.max(p.z)),
    );
    let diag = (max - min).magnitude().max(1.0);
    let delta = (diag * 1.0e-3).max(1.0e-5);
    let winding_mesh = WindingMesh::new(&positions, &triangles);
    let stride = triangles.len().div_ceil(512).max(1);
    for index in (0..triangles.len()).step_by(stride) {
        let [a, b, c] = triangles[index].map(|i| positions[i]);
        let normal = (b - a).cross(c - a);
        let length = normal.magnitude();
        if !length.is_finite() || length <= 1.0e-12 {
            continue;
        }
        let normal = normal / length;
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        let w_in = winding_mesh.winding_number(centroid - normal * delta);
        let w_out = winding_mesh.winding_number(centroid + normal * delta);
        assert!(
            w_in.is_finite() && w_out.is_finite(),
            "non-finite GWN at triangle {index}"
        );
        assert!(
            (w_in - 1.0).abs() <= 0.05,
            "GWN material side at triangle {index} = {w_in}, expected 1"
        );
        assert!(
            w_out.abs() <= 0.05,
            "GWN exterior/cavity side at triangle {index} = {w_out}, expected 0"
        );
    }
}

fn face_outward_normal(face: &TFace) -> Option<Vector3> {
    match face_analytic_carrier(face)? {
        AnalyticSurfaceKind::Plane(plane) => {
            let mut n = plane.normal().normalize();
            if !face.orientation() {
                n = -n;
            }
            Some(n)
        }
        _ => None,
    }
}

fn side_faces_of(solid: &TSolid) -> Vec<FaceId> {
    solid.boundaries()[0]
        .face_iter()
        .filter(|face| face_outward_normal(face).is_none())
        .map(|face| face.id())
        .collect()
}

fn mesh_volume(solid: &TSolid, tol: f64) -> f64 {
    welded_polygon(solid, tol).volume()
}

#[test]
fn acid2_spline_extruded_draft_3deg() {
    let height = 25.0_f64;
    let body = spline_outline_solid(height);
    assert_eq!(
        body.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    assert!(body.is_geometric_consistent());

    let side_faces: Vec<FaceId> = body
        .face_iter()
        .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
        .map(|face| face.id())
        .collect();
    assert_eq!(
        side_faces.len(),
        8,
        "expected eight extruded spline side faces"
    );

    let neutral = Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    );
    let pull = Vector3::unit_z();
    let angle = -3.0 * DEG;
    let drafted = draft_faces(&body, &side_faces, pull, neutral, angle)
        .expect("draft spline/extruded side faces");
    let poly = assert_watertight_zero_si(&drafted, 0.05);
    assert_gwn_clean(&poly);
    assert_eq!(drafted.boundaries().len(), 1);

    // The drafted side walls must be tilted 3 degrees outward from the bottom
    // neutral plane: their outward normals tip downward by sin(3 deg).
    let expected_normal_dot = -angle.abs().sin();
    let drafted_sides = side_faces_of(&drafted);
    assert_eq!(
        drafted_sides.len(),
        8,
        "drafting must keep eight ruled side faces"
    );
    let mut checked = 0usize;
    for face in drafted
        .face_iter()
        .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
    {
        let surface = face.surface();
        let (u_range, v_range) = surface.try_range_tuple();
        let u_range = u_range.unwrap_or((0.0, 1.0));
        let v_range = v_range.unwrap_or((0.0, 1.0));
        for fu in [0.35, 0.5, 0.65] {
            for fv in [0.3, 0.5, 0.7] {
                let u = u_range.0 + (u_range.1 - u_range.0) * fu;
                let v = v_range.0 + (v_range.1 - v_range.0) * fv;
                let mut normal = surface.normal(u, v).normalize();
                if !face.orientation() {
                    normal = -normal;
                }
                let dot = normal.dot(pull);
                assert!(
                    (dot - expected_normal_dot).abs() <= 1.0e-4,
                    "side wall outward normal vertical component {dot} != {expected_normal_dot}"
                );
                let horizontal = (normal - pull * dot).magnitude();
                assert!(
                    (horizontal - angle.abs().cos()).abs() <= 1.0e-4,
                    "side wall horizontal normal component {horizontal} != {}",
                    angle.abs().cos()
                );
                checked += 1;
            }
        }
    }
    assert!(
        checked >= 8 * 9,
        "expected to sample every drafted side face"
    );

    // Top and bottom caps remain planar and are re-trimmed to the drafted loops.
    let planes: Vec<&TFace> = drafted
        .face_iter()
        .filter(|face| face_outward_normal(face).is_some())
        .collect();
    assert_eq!(planes.len(), 2, "expected two planar caps");
    let volume = poly.volume();
    // Outward 3 degree draft expands the part above z=0; volume must grow.
    let original_volume = welded_polygon(&body, 0.05).volume();
    assert!(
        volume > original_volume * 1.02 && volume < original_volume * 1.2,
        "drafted outward volume {volume} vs original {original_volume}"
    );
}

fn unique_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &Edge| known.id() == edge.id()) {
            edges.push(edge.clone());
        }
        edges
    })
}

fn filleted_corner_cube() -> TSolid {
    let cube = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]);
    let mut shell = cube.boundaries()[0].clone();
    let corner = Point3::new(20.0, 20.0, 20.0);
    let edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            (front.point() - corner).magnitude() < 1.0e-9
                || (back.point() - corner).magnitude() < 1.0e-9
        })
        .collect();
    assert_eq!(edges.len(), 3);
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(vec![3.0, 3.0, 3.0]),
        ..Default::default()
    };
    fillet_edges(&mut shell, &edges, Some(&options)).expect("3-edge corner fillet");
    TSolid::try_new(vec![shell]).expect("filleted solid")
}

#[test]
fn closed_void_shell_box_sphere_and_overflow() {
    // Box closed void: two nested shells, exact material volume.
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let thickness = 1.0_f64;
    let hollow = shell_solid_closed_void(&block, thickness).expect("closed-void box");
    assert_eq!(
        hollow.boundaries().len(),
        2,
        "expected outer and cavity shells"
    );
    assert_eq!(
        hollow.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    assert_eq!(
        hollow.boundaries()[1].shell_condition(),
        ShellCondition::Closed
    );
    assert!(hollow.is_geometric_consistent());
    let poly = assert_watertight_zero_si(&hollow, 0.02);
    assert_gwn_clean(&poly);
    let expected_box = 10.0 * 8.0 * 6.0 - 8.0 * 6.0 * 4.0;
    let box_volume = mesh_volume(&hollow, 0.02);
    assert!(
        (box_volume - expected_box).abs() <= 1.0e-3 * expected_box,
        "box closed-void volume {box_volume} != {expected_box}"
    );
    // Probe winding at material and cavity points directly.
    let positions = poly.positions().to_vec();
    let triangles: Vec<[usize; 3]> = poly
        .faces()
        .triangle_iter()
        .map(|tri| tri.map(|v| v.pos))
        .collect();
    let winding = WindingMesh::new(&positions, &triangles);
    assert!((winding.winding_number(Point3::new(0.5, 4.0, 3.0)) - 1.0).abs() <= 0.05);
    assert!(winding.winding_number(Point3::new(5.0, 4.0, 3.0)).abs() <= 0.05);

    // Sphere closed void: two nested shells, analytic outer-minus-inner volume.
    let radius = 10.0_f64;
    let sphere = primitive::sphere(Point3::origin(), radius);
    let sphere_wall = 2.0_f64;
    let hollow_sphere = shell_solid_closed_void(&sphere, sphere_wall).expect("closed-void sphere");
    assert_eq!(
        hollow_sphere.boundaries().len(),
        2,
        "expected outer and cavity sphere shells"
    );
    assert!(hollow_sphere.is_geometric_consistent());
    let sphere_poly = assert_watertight_zero_si(&hollow_sphere, 0.02);
    assert_gwn_clean(&sphere_poly);
    let expected_sphere = 4.0 / 3.0 * PI * (radius.powi(3) - (radius - sphere_wall).powi(3));
    let sphere_volume = mesh_volume(&hollow_sphere, 0.01);
    assert!(
        (sphere_volume - expected_sphere).abs() <= 0.01 * expected_sphere,
        "sphere closed-void volume {sphere_volume} != {expected_sphere}"
    );

    // Cylinder closed void: two nested shells, analytic outer-minus-inner volume.
    let cylinder_radius = 8.0_f64;
    let cylinder_height = 20.0_f64;
    let rim: Wire = primitive::circle(
        Point3::new(cylinder_radius, 0.0, 0.0),
        Point3::origin(),
        Vector3::unit_z(),
        32,
    );
    let base = builder::try_attach_plane(&[rim]).expect("cylinder cap");
    let cylinder: TSolid = builder::extrude(&base, Vector3::unit_z() * cylinder_height);
    let cylinder_wall = 1.5_f64;
    let hollow_cylinder =
        shell_solid_closed_void(&cylinder, cylinder_wall).expect("closed-void cylinder");
    assert_eq!(
        hollow_cylinder.boundaries().len(),
        2,
        "expected outer and cavity cylinder shells"
    );
    assert!(hollow_cylinder.is_geometric_consistent());
    let cylinder_poly = assert_watertight_zero_si(&hollow_cylinder, 0.02);
    assert_gwn_clean(&cylinder_poly);
    let expected_cylinder = PI * cylinder_radius.powi(2) * cylinder_height
        - PI * (cylinder_radius - cylinder_wall).powi(2) * (cylinder_height - 2.0 * cylinder_wall);
    let cylinder_volume = mesh_volume(&hollow_cylinder, 0.01);
    assert!(
        (cylinder_volume - expected_cylinder).abs() <= 0.01 * expected_cylinder,
        "cylinder closed-void volume {cylinder_volume} != {expected_cylinder}"
    );

    // Filleted-edge solid closed void: two nested closed shells and clean mesh.
    let filleted = filleted_corner_cube();
    let hollow_filleted =
        shell_solid_closed_void(&filleted, 1.0).expect("closed-void filleted solid");
    assert_eq!(
        hollow_filleted.boundaries().len(),
        2,
        "expected outer and cavity filleted shells"
    );
    assert!(hollow_filleted.is_geometric_consistent());
    let filleted_poly = assert_watertight_zero_si(&hollow_filleted, 0.02);
    assert_gwn_clean(&filleted_poly);
    let original_volume = mesh_volume(&filleted, 0.01);
    let filleted_volume = mesh_volume(&hollow_filleted, 0.01);
    assert!(
        filleted_volume > 0.0 && filleted_volume < original_volume,
        "filleted closed-void volume {filleted_volume} must be inside {original_volume}"
    );

    // Overflow: no cavity remains when the wall reaches half the minimum width.
    for wall in [3.0_f64, 3.5, 10.0] {
        let error = shell_solid_closed_void(&block, wall)
            .expect_err("wall consuming the entire interior must fail closed");
        assert!(
            matches!(error, ShellError::WallTooThick),
            "box wall {wall}: unexpected error {error}"
        );
    }
    for wall in [radius, radius + 1.0] {
        let error = shell_solid_closed_void(&sphere, wall)
            .expect_err("sphere wall consuming the radius must fail closed");
        assert!(
            matches!(error, ShellError::WallTooThick),
            "sphere wall {wall}: unexpected error {error}"
        );
    }
    let error = shell_solid_closed_void(&block, 0.0).expect_err("zero wall must fail closed");
    assert!(matches!(error, ShellError::InvalidThickness), "{error}");
}
