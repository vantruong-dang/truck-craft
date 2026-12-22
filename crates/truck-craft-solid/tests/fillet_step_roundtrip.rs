use truck_craft_io::step::load::{
    Table,
    step_geometry::{Curve3D, Surface as StepSurface},
};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::Solid as TopologySolid;

fn build_corner(radii: Vec<f64>) -> Solid {
    let block: Solid = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(100.0, 100.0, 100.0),
    ]));
    let mut shell = block.boundaries()[0].clone();
    let corner = Point3::new(100.0, 100.0, 100.0);
    let mut edges = Vec::new();
    for edge in shell.edge_iter() {
        if edges.iter().any(|known: &Edge| known.id() == edge.id()) {
            continue;
        }
        let (a, b) = (edge.front().point(), edge.back().point());
        if (a - corner).magnitude() < 1.0e-9 || (b - corner).magnitude() < 1.0e-9 {
            edges.push(edge);
        }
    }
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(radii),
        ..Default::default()
    };
    fillet_edges(&mut shell, &edges, Some(&options)).expect("fillet");
    Solid::try_new(vec![shell]).expect("solid")
}

fn load_clean(source: &str) -> Solid {
    let table = Table::from_step(source).expect("parse");
    let (_, holder) = table.manifold_solid_brep.iter().next().expect("brep");
    let csolid = table.to_compressed_solid(holder).expect("compressed");
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> =
        TopologySolid::extract(csolid).expect("extract");
    extracted
        .try_mapped(
            |point| Some(*point),
            |curve: &Curve3D| Curve::try_from(curve).ok(),
            |surface: &StepSurface| Surface::try_from(surface).ok(),
        )
        .expect("mapped")
}

fn measure_edge_face_deviation(solid: &Solid, divisions: usize) -> (f64, f64) {
    let mut max_edge_face = 0.0_f64;
    let mut max_vertex_edge = 0.0_f64;
    let mut edge_count = 0usize;
    for shell in solid.boundaries() {
        let surfaces: Vec<Surface> = shell.face_iter().map(|face| face.surface()).collect();
        let mut edge_ids = Vec::new();
        for face in shell.face_iter() {
            for edge in face.edge_iter() {
                if edge_ids.iter().any(|id| *id == edge.id()) {
                    continue;
                }
                edge_ids.push(edge.id());
                let incident: Vec<usize> = shell
                    .face_iter()
                    .enumerate()
                    .filter(|(_, other)| other.edge_iter().any(|e| e.id() == edge.id()))
                    .map(|(index, _)| index)
                    .collect();
                let curve = edge.curve();
                let (low, high) = curve.range_tuple();
                let points: Vec<Point3> = (0..=divisions)
                    .map(|index| {
                        curve.evaluate(low + (high - low) * index as f64 / divisions as f64)
                    })
                    .collect();
                max_vertex_edge = max_vertex_edge
                    .max(distance_to_polyline(edge.front().point(), &points))
                    .max(distance_to_polyline(edge.back().point(), &points));
                for &index in &incident {
                    let surface = &surfaces[index];
                    for point in &points {
                        let deviation = surface
                            .search_parameter(*point, None, 12)
                            .map(|(u, v)| point.distance(surface.evaluate(u, v)))
                            .unwrap_or(f64::INFINITY);
                        max_edge_face = max_edge_face.max(deviation);
                    }
                }
                edge_count += 1;
            }
        }
    }
    assert!(edge_count > 0, "solid has no edges");
    (max_edge_face, max_vertex_edge)
}

fn distance_to_polyline(point: Point3, polyline: &[Point3]) -> f64 {
    polyline
        .windows(2)
        .map(|segment| point_segment_distance(point, segment[0], segment[1]))
        .fold(f64::INFINITY, f64::min)
}

fn point_segment_distance(point: Point3, start: Point3, end: Point3) -> f64 {
    let direction = end - start;
    let length_squared = direction.magnitude2();
    let parameter = if length_squared > 0.0 {
        ((point - start).dot(direction) / length_squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (point - (start + direction * parameter)).magnitude()
}

fn assert_step_roundtrip_consistent(radii: Vec<f64>) {
    let solid = build_corner(radii.clone());
    assert!(solid.is_geometric_consistent());
    let compressed = solid.compress();
    let step = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "vertex-blend-regression".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    let reloaded = load_clean(&step);
    assert!(reloaded.is_geometric_consistent());
    let (edge_gap, vertex_gap) = measure_edge_face_deviation(&reloaded, 32);
    assert!(
        edge_gap.is_finite() && edge_gap < 1.0e-4,
        "radii {radii:?}: edge-face deviation {edge_gap:.6e}"
    );
    assert!(
        vertex_gap.is_finite() && vertex_gap < 1.0e-4,
        "radii {radii:?}: vertex-edge deviation {vertex_gap:.6e}"
    );
}

#[test]
fn fillet_step_roundtrip_equal_radii_5_5_5() {
    assert_step_roundtrip_consistent(vec![5.0, 5.0, 5.0]);
}

#[test]
fn fillet_step_roundtrip_unequal_radii_5_5_10() {
    assert_step_roundtrip_consistent(vec![5.0, 5.0, 10.0]);
}

#[test]
fn fillet_step_roundtrip_unequal_radii_3_5_8() {
    assert_step_roundtrip_consistent(vec![3.0, 5.0, 8.0]);
}
