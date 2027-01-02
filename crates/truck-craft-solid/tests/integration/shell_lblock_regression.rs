//! Regression for shelling an L-block whose step face is open.

use std::collections::BTreeMap;

use truck_craft_io::step::load::{
    Table,
    step_geometry::{Curve3D, Surface as StepSurface},
};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::shell_solid;
use truck_craft_topology::Solid as TopologySolid;
use truck_craft_topology::shell::ShellCondition;

fn indexed_polyhedron(points: &[Point3], face_indices: &[&[usize]]) -> Solid {
    let vertices = Vertex::from_points(points);
    let mut edge_map: BTreeMap<(usize, usize), Edge> = BTreeMap::new();
    let mut faces = Vec::with_capacity(face_indices.len());
    for indices in face_indices {
        let mut oriented = Vec::with_capacity(indices.len());
        for position in 0..indices.len() {
            let a = indices[position];
            let b = indices[(position + 1) % indices.len()];
            let key = (a.min(b), a.max(b));
            let edge = edge_map
                .entry(key)
                .or_insert_with(|| builder::line::<Curve>(&vertices[key.0], &vertices[key.1]));
            oriented.push(if a < b { edge.clone() } else { edge.inverse() });
        }
        let wire: Wire = oriented.into();
        let area_normal =
            indices
                .iter()
                .enumerate()
                .fold(Vector3::zero(), |sum, (position, &a)| {
                    let b = indices[(position + 1) % indices.len()];
                    sum + points[a].to_vec().cross(points[b].to_vec())
                });
        let mut plane = None;
        for window in indices.windows(3) {
            let candidate = Plane::new(points[window[0]], points[window[1]], points[window[2]]);
            if candidate.normal().magnitude() > 1.0e-9 {
                plane = Some(if candidate.normal().dot(area_normal) < 0.0 {
                    Plane::new(points[window[0]], points[window[2]], points[window[1]])
                } else {
                    candidate
                });
                break;
            }
        }
        let plane = plane.expect("non-degenerate planar face");
        faces.push(Face::new(vec![wire], plane.into()));
    }
    Solid::try_new(vec![faces.into()]).expect("valid polyhedron")
}

fn l_block() -> Solid {
    let outline = [
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 20.0),
        (15.0, 20.0),
        (15.0, 5.0),
        (0.0, 5.0),
    ];
    let points: Vec<Point3> = [0.0_f64, 20.0]
        .into_iter()
        .flat_map(|z| outline.iter().map(move |(x, y)| Point3::new(*x, *y, z)))
        .collect();
    let bottom = [5, 4, 3, 2, 1, 0];
    let top = [6, 7, 8, 9, 10, 11];
    let side_01 = [0, 1, 7, 6];
    let side_12 = [1, 2, 8, 7];
    let side_23 = [2, 3, 9, 8];
    let side_34 = [3, 4, 10, 9];
    let side_45 = [4, 5, 11, 10];
    let side_50 = [5, 0, 6, 11];
    indexed_polyhedron(
        &points,
        &[
            &bottom, &top, &side_01, &side_12, &side_23, &side_34, &side_45, &side_50,
        ],
    )
}

fn mesh_volume(solid: &Solid) -> f64 {
    solid.triangulation(0.005).to_polygon().volume()
}

fn mesh_area(solid: &Solid) -> f64 {
    let polygon = solid.triangulation(0.005).to_polygon();
    let positions = polygon.positions();
    polygon
        .faces()
        .triangle_iter()
        .map(|triangle| {
            let points = triangle.map(|vertex| positions[vertex.pos]);
            0.5 * (points[1] - points[0])
                .cross(points[2] - points[0])
                .magnitude()
        })
        .sum()
}

fn load_clean_step_text(text: &str) -> Solid {
    let table = Table::from_step(text).expect("parse emitted STEP");
    let holder = table
        .manifold_solid_brep
        .values()
        .next()
        .expect("emitted STEP has one solid");
    let csolid = table
        .to_compressed_solid(holder)
        .expect("compress emitted STEP solid");
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> =
        TopologySolid::extract(csolid).expect("extract emitted STEP solid");
    extracted
        .try_mapped(
            |point| Some(*point),
            |curve: &Curve3D| Curve::try_from(curve).ok(),
            |surface: &StepSurface| Surface::try_from(surface).ok(),
        )
        .expect("map emitted STEP solid")
}

fn assert_l_block_measurements(label: &str, solid: &Solid) {
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{label}: shell must be closed"
    );
    assert!(
        solid.is_geometric_consistent(),
        "{label}: B-rep must be geometrically consistent"
    );
    let volume = mesh_volume(solid);
    let area = mesh_area(solid);
    assert!(
        (volume - 1448.0).abs() < 1.0e-6,
        "{label}: volume {volume:.9} differs from 1448"
    );
    assert!(
        (area - 2970.0).abs() < 1.0e-6,
        "{label}: area {area:.9} differs from 2970"
    );
}

#[test]
fn shell_l_block_open_at_its_step_sharp() {
    let block = l_block();
    let open = block
        .face_iter()
        .find(|face| {
            face.vertex_iter()
                .all(|vertex| (vertex.point().y - 5.0).abs() < 1.0e-9)
        })
        .expect("step face y = 5")
        .id();
    let hollow = shell_solid(&block, &[open], 1.0).expect("shelled L-block");
    assert_l_block_measurements("in-memory", &hollow);

    let compressed = hollow.compress();
    let step = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "shell-lblock-regression".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    let reloaded = load_clean_step_text(&step);
    assert_l_block_measurements("step", &reloaded);
}
