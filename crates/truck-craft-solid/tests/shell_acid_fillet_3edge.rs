//! Regression for shelling a cube corner with a 3-edge equal-radius fillet.

use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::shell_solid;
use truck_craft_topology::shell::ShellCondition;

fn unique_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &Edge| known.id() == edge.id()) {
            edges.push(edge.clone());
        }
        edges
    })
}

fn filleted_corner_cube() -> Solid {
    let cube: Solid = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(100.0, 100.0, 100.0),
    ]));
    let mut shell = cube.boundaries()[0].clone();
    let corner = Point3::new(100.0, 100.0, 100.0);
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
        radius: RadiusSpec::PerEdge(vec![5.0, 5.0, 5.0]),
        ..Default::default()
    };
    fillet_edges(&mut shell, &edges, Some(&options)).expect("3-edge corner fillet");
    Solid::try_new(vec![shell]).expect("filleted solid")
}

#[test]
fn acid_fillet_3edge_shell() {
    let filleted = filleted_corner_cube();
    let open = filleted
        .face_iter()
        .filter(|face| face.vertex_iter().all(|vertex| vertex.point().z > 99.0))
        .max_by_key(|face| face.vertex_iter().count())
        .expect("top open face")
        .id();
    // The top open face is tangent to the fillet cylinders along its trimmed
    // edges. Offsetting those cylinders inward lowers their tangent line by
    // the wall thickness, so the inner offset no longer meets the open face
    // plane z = 100 and the inner vertex solve has no intersection. Keep
    // refusing instead of emitting an open or self-intersecting shell.
    let error =
        shell_solid(&filleted, &[open], 2.0).expect_err("tangent fillet rim must stay fail-closed");
    assert!(
        matches!(error, truck_craft_solid::ShellError::WallTooThick),
        "{error}"
    );
    assert_eq!(
        filleted.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
}
