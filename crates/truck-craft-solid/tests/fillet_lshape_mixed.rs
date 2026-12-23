//! Regression for a mixed convex/concave reentrant L-shape corner fillet.

use std::collections::BTreeMap;

use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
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

fn l_shape() -> Solid {
    let outline = [
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 10.0),
        (10.0, 10.0),
        (10.0, 20.0),
        (0.0, 20.0),
    ];
    let points: Vec<Point3> = [0.0_f64, 10.0]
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

fn unique_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &Edge| known.id() == edge.id()) {
            edges.push(edge.clone());
        }
        edges
    })
}

#[test]
fn fillet_lshape_mixed_convex_concave() {
    let solid = l_shape();
    let mut shell = solid.boundaries()[0].clone();
    let corner = Point3::new(10.0, 10.0, 10.0);
    let edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            (front.point() - corner).magnitude() < 1.0e-9
                || (back.point() - corner).magnitude() < 1.0e-9
        })
        .collect();
    assert_eq!(edges.len(), 3);
    let original_faces = shell.len();
    // The reentrant L-shape vertex is a non-convex trihedral corner: two
    // edges point along their opposite face normals, so the convex-corner
    // `VertexBlend` construction must keep refusing rather than emit a
    // non-closed or inverted shell.
    let error = fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(1.0)))
        .expect_err("mixed convex/concave corner must stay fail-closed");
    assert!(
        matches!(error, FilletError::VertexBlendUnsupported),
        "{error}"
    );
    assert_eq!(shell.len(), original_faces);
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    let result = Solid::try_new(vec![shell]).expect("unchanged L-shape stays valid");
    assert!(result.is_geometric_consistent());
    let volume = result.triangulation(0.01).to_polygon().volume();
    assert!(volume.is_finite() && volume > 0.0, "volume {volume}");
}
