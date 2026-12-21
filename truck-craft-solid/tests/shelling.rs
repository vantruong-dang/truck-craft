use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{ShellError, shell_solid};
use truck_craft_topology::shell::ShellCondition;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64, division: usize) -> Solid {
    let origin = Point3::new(cx, cy, z0);
    let rim: Wire = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        division,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * height)
}

fn shell_counts(solid: &Solid) -> (usize, usize, usize) {
    let shell = &solid.boundaries()[0];
    let mut vertices: Vec<_> = Vec::new();
    let mut edges: Vec<_> = Vec::new();
    for edge in shell.edge_iter() {
        if !edges.iter().any(|id| *id == edge.id()) {
            edges.push(edge.id());
        }
        for vertex in [edge.front(), edge.back()] {
            if !vertices.iter().any(|id| *id == vertex.id()) {
                vertices.push(vertex.id());
            }
        }
    }
    (vertices.len(), edges.len(), shell.face_iter().count())
}

fn mesh_volume(solid: &Solid) -> f64 {
    solid.triangulation(0.005).to_polygon().volume()
}

fn winding_at(solid: &Solid, point: Point3) -> f64 {
    use std::collections::BTreeMap;
    let triangulated = solid.triangulation(0.005);
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    for shell in triangulated.boundaries() {
        for face in shell.face_iter() {
            let Some(mesh) = face.surface() else {
                continue;
            };
            let local: Vec<usize> = mesh
                .positions()
                .iter()
                .map(|point| {
                    let key = [
                        (point.x * 1.0e6).round() as i64,
                        (point.y * 1.0e6).round() as i64,
                        (point.z * 1.0e6).round() as i64,
                    ];
                    *lookup.entry(key).or_insert_with(|| {
                        vertices.push(*point);
                        vertices.len() - 1
                    })
                })
                .collect();
            let flip = !face.orientation();
            for triangle in mesh.faces().triangle_iter() {
                let [a, b, c] = triangle.map(|vertex| local[vertex.pos]);
                triangles.push(if flip { [a, c, b] } else { [a, b, c] });
            }
        }
    }
    truck_craft_geometry::prelude::WindingMesh::new(&vertices, &triangles).winding_number(point)
}

fn assert_winding(solid: &Solid, point: Point3, expected: f64) {
    let winding = winding_at(solid, point);
    assert!(
        (winding - expected).abs() < 0.05,
        "winding at {point:?} = {winding}, expected {expected}"
    );
}

#[test]
fn shelling_box_hollow() {
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let top = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 5.0))
        .expect("top face")
        .id();
    let hollow = shell_solid(&block, &[top], 1.5).expect("hollow box");
    assert_eq!(
        hollow.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    assert!(hollow.is_geometric_consistent());
    let (vertices, edges, faces) = shell_counts(&hollow);
    assert_eq!((vertices, edges, faces), (16, 24, 11));
    let volume = mesh_volume(&hollow);
    assert!((volume - 1543.5).abs() < 1.0e-3, "volume {volume}");
    assert_winding(&hollow, Point3::new(0.75, 10.0, 5.0), 1.0);
    assert_winding(&hollow, Point3::new(10.0, 10.0, 5.0), 0.0);
    assert_winding(&hollow, Point3::new(25.0, 10.0, 5.0), 0.0);
}

#[test]
fn shelling_cylinder_hollow() {
    let cylinder = cylinder_z(0.0, 0.0, 0.0, 8.0, 20.0, 8);
    let top = cylinder
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 10.0))
        .expect("top face")
        .id();
    let hollow = shell_solid(&cylinder, &[top], 1.5).expect("hollow cylinder");
    assert_eq!(
        hollow.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let (vertices, edges, faces) = shell_counts(&hollow);
    println!("cylinder counts V={vertices} E={edges} F={faces}");
    let volume = mesh_volume(&hollow);
    println!("cylinder volume {volume}");
    let analytic = std::f64::consts::PI * 8.0_f64.powi(2) * 20.0
        - std::f64::consts::PI * 6.5_f64.powi(2) * 18.5;
    assert!(
        (volume - analytic).abs() < 0.01 * analytic,
        "volume {volume} vs analytic {analytic}"
    );
    assert_winding(&hollow, Point3::new(7.25, 0.0, 10.0), 1.0);
    assert_winding(&hollow, Point3::new(0.0, 0.0, 10.0), 0.0);
}

#[test]
fn shelling_through_hole() {
    let block = cuboid([0.0, 0.0, 0.0], [60.0, 40.0, 20.0]);
    let drill = cylinder_z(30.0, 20.0, -1.0, 6.0, 22.0, 16);
    let drilled = truck_craft_solid::difference(&block, &drill, 0.05).expect("drilled");
    let top = drilled
        .face_iter()
        .filter(|face| face.vertex_iter().all(|vertex| vertex.point().z > 15.0))
        .max_by_key(|face| face.vertex_iter().count())
        .expect("top face")
        .id();
    let hollow = shell_solid(&drilled, &[top], 2.0).expect("hollow drilled");
    assert_eq!(
        hollow.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let (vertices, edges, faces) = shell_counts(&hollow);
    println!("hole counts V={vertices} E={edges} F={faces}");
    let volume = mesh_volume(&hollow);
    println!("hole volume {volume}");
    assert!((volume - 13069.168).abs() < 0.005 * 13069.168);
    assert_winding(&hollow, Point3::new(1.0, 1.0, 10.0), 1.0);
    assert_winding(&hollow, Point3::new(30.0, 20.0, 10.0), 0.0);
    assert_winding(&hollow, Point3::new(30.0, 20.0, 1.0), 0.0);
}

#[test]
fn shelling_nurbs_wavy_block() {
    use std::f64::consts::TAU;
    let count = 6usize;
    let degree = 3usize;
    let mut knots = vec![0.0; degree + 1];
    (1..count - degree).for_each(|index| {
        knots.push(index as f64 / (count - degree) as f64);
    });
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    let knots = KnotVector::from(knots);
    let rows = (0..count)
        .map(|row| {
            (0..count)
                .map(|column| {
                    let u = row as f64 / 5.0;
                    let v = column as f64 / 5.0;
                    Point3::new(20.0 * u, 20.0 * v, 0.5 * (TAU * u).sin() * (TAU * v).sin())
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let surface = BsplineSurface::try_new((knots.clone(), knots), rows).expect("wavy surface");
    let vertices = builder::vertices([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(20.0, 0.0, 0.0),
        Point3::new(20.0, 20.0, 0.0),
        Point3::new(0.0, 20.0, 0.0),
    ]);
    let wire = wire![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
        builder::line(&vertices[2], &vertices[3]),
        builder::line(&vertices[3], &vertices[0]),
    ];
    let face = Face::new(vec![wire], surface.into());
    let block = builder::extrude(&face, Vector3::unit_z() * 10.0);
    let top = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 9.0))
        .expect("top wavy face")
        .id();
    let first = shell_solid(&block, &[top], 0.5).expect("hollow wavy block");
    assert_eq!(
        first.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    assert!(first.is_geometric_consistent());
    let volume = mesh_volume(&first);
    println!("wavy volume {volume}");
    // Wall thickness: the inner bottom offset carrier must stay ~0.5 mm from
    // the original wavy bottom carrier across the interior.
    let bottom_surface = block
        .face_iter()
        .find(|face| {
            face.vertex_iter()
                .all(|vertex| vertex.point().z.abs() < 1.0e-9)
        })
        .expect("bottom wavy face")
        .surface();
    let inner_surface = first
        .face_iter()
        .find_map(|face| match face.surface() {
            Surface::NurbsSurface(surface) => Some(surface),
            _ => None,
        })
        .expect("inner offset NURBS face");
    let mut max_error = 0.0_f64;
    let mut min_thickness = f64::INFINITY;
    let mut max_thickness = 0.0_f64;
    for i in 0..=8 {
        for j in 0..=8 {
            let u = 0.15 + 0.7 * i as f64 / 8.0;
            let v = 0.15 + 0.7 * j as f64 / 8.0;
            let point = inner_surface.subs(u, v);
            let (bu, bv) = bottom_surface
                .search_nearest_parameter(point, None, 64)
                .expect("project onto bottom surface");
            let thickness = point.distance(bottom_surface.subs(bu, bv));
            let error = (thickness - 0.5).abs();
            max_error = max_error.max(error);
            min_thickness = min_thickness.min(thickness);
            max_thickness = max_thickness.max(thickness);
        }
    }
    println!("wavy thickness min={min_thickness} max={max_thickness} max_error={max_error}");
    assert!(max_error < 0.02, "wavy wall error {max_error}");
    // Determinism: repeat three times and compare volume bits and counts.
    let mut reference_volume = volume.to_bits();
    let reference_faces = first.face_iter().count();
    for _ in 0..2 {
        let repeat = shell_solid(&block, &[top], 0.5).expect("repeat");
        let repeat_volume = repeat.triangulation(0.005).to_polygon().volume();
        assert_eq!(repeat_volume.to_bits(), reference_volume);
        assert_eq!(repeat.face_iter().count(), reference_faces);
        reference_volume = repeat_volume.to_bits();
    }
}

#[test]
fn shelling_overflow_boundary() {
    let block = cuboid([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]);
    let top = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 10.0))
        .expect("top face")
        .id();
    let hollow = shell_solid(&block, &[top], 14.9).expect("14.9 wall");
    assert_eq!(
        hollow.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let volume = mesh_volume(&hollow);
    println!("overflow 14.9 volume {volume}");
    assert!((volume - 23989.596).abs() < 0.005 * 23989.596);
    let error = shell_solid(&block, &[top], 15.1).expect_err("15.1 wall must fail");
    assert!(matches!(error, ShellError::WallTooThick), "{error}");
    // Near-overflow case from the SolidCraft reference (9.9 mm wall).
    let near = shell_solid(&block, &[top], 9.9).expect("9.9 wall");
    let near_volume = mesh_volume(&near);
    assert!(
        (near_volume - 21918.996).abs() < 0.005 * 21918.996,
        "near volume {near_volume}"
    );
}

#[test]
fn shelling_invalid_inputs_fail_closed() {
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let top = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 5.0))
        .expect("top face")
        .id();
    for thickness in [f64::NAN, f64::INFINITY, 0.0, -1.0, 1.0e-9] {
        let error = shell_solid(&block, &[top], thickness).expect_err("invalid thickness");
        assert!(matches!(error, ShellError::InvalidThickness), "{error}");
    }
    let error = shell_solid(&block, &[], 1.0).expect_err("missing open face");
    assert!(matches!(error, ShellError::InvalidOpenFaces), "{error}");
    let error = shell_solid(&block, &[top, top], 1.0).expect_err("duplicate open face");
    assert!(matches!(error, ShellError::InvalidOpenFaces), "{error}");
    let other = cuboid([100.0, 0.0, 0.0], [120.0, 20.0, 10.0]);
    let foreign = other.face_iter().next().expect("foreign face").id();
    let error = shell_solid(&block, &[foreign], 1.0).expect_err("foreign open face");
    assert!(matches!(error, ShellError::InvalidOpenFaces), "{error}");
    let mut open_shell = block.boundaries()[0].clone();
    open_shell.pop();
    let open_solid = Solid::new_unchecked(vec![open_shell]);
    let error = shell_solid(&open_solid, &[top], 1.0).expect_err("closed shell required");
    assert!(matches!(error, ShellError::NotClosed), "{error}");
}
