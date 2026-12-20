use itertools::Itertools;
use monstertruck_topology::shell::ShellCondition;

use super::*;

#[test]
fn closed_top_loop_fillet_stays_geometrically_consistent() {
    let (mut shell, edge, _) = build_6face_box();
    let top_ids: Vec<EdgeId> = (0..4).map(|index| edge[index].id()).collect();
    fillet_edges(&mut shell, &top_ids, Some(&FilletOptions::constant(0.2)))
        .expect("closed four-edge top loop fillet");
    assert_eq!(
        shell.shell_condition(),
        ShellCondition::Closed,
        "closed top-loop fillet must produce a closed shell"
    );
    assert!(
        shell.edge_iter().all(|edge| edge.is_geometric_consistent()),
        "every fillet edge curve must run from its front vertex to its back vertex"
    );
}

fn build_plate_shell() -> (Shell, Vec<Edge>) {
    let p = [
        Point3::new(0.0, 0.0, 10.0),
        Point3::new(20.0, 0.0, 10.0),
        Point3::new(20.0, 20.0, 10.0),
        Point3::new(0.0, 20.0, 10.0),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(20.0, 0.0, 0.0),
        Point3::new(20.0, 20.0, 0.0),
        Point3::new(0.0, 20.0, 0.0),
    ];
    let v = Vertex::from_points(p);
    let line = |i: usize, j: usize| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p[i], p[j]]);
        Edge::new(&v[i], &v[j], NurbsCurve::from(bsp).into())
    };
    let edge = vec![
        line(0, 1),
        line(1, 2),
        line(2, 3),
        line(3, 0),
        line(0, 4),
        line(1, 5),
        line(2, 6),
        line(3, 7),
        line(4, 5),
        line(5, 6),
        line(6, 7),
        line(7, 4),
    ];
    let plane = |i: usize, j: usize, k: usize, l: usize| {
        let bsp = BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(1)),
            vec![vec![p[i], p[l]], vec![p[j], p[k]]],
        );
        let wire: Wire = [i, j, k, l]
            .into_iter()
            .circular_tuple_windows()
            .map(|(i, j)| {
                edge.iter()
                    .find_map(|edge| {
                        if edge.front() == &v[i] && edge.back() == &v[j] {
                            Some(edge.clone())
                        } else if edge.back() == &v[i] && edge.front() == &v[j] {
                            Some(edge.inverse())
                        } else {
                            None
                        }
                    })
                    .unwrap()
            })
            .collect();
        Face::new(vec![wire], bsp.into())
    };
    let shell: Shell = [
        plane(0, 1, 2, 3),
        plane(1, 0, 4, 5),
        plane(2, 1, 5, 6),
        plane(3, 2, 6, 7),
        plane(0, 3, 7, 4),
        plane(5, 4, 7, 6),
    ]
    .into();
    (shell, edge)
}

#[test]
fn single_edge_fillet_overflow_boundary_refuses_without_mutating() {
    let (base_shell, edges) = build_plate_shell();
    let top_edge = [edges[1].id()];
    for radius in [9.5, 9.9, 9.99] {
        let mut shell = base_shell.clone();
        fillet_edges(
            &mut shell,
            &top_edge,
            Some(&FilletOptions::constant(radius)),
        )
        .unwrap_or_else(|error| panic!("near-overflow radius {radius}: {error}"));
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "near-overflow radius {radius} must keep the shell closed"
        );
        assert!(
            shell.edge_iter().all(|edge| edge.is_geometric_consistent()),
            "near-overflow radius {radius} produced an inconsistent edge curve"
        );
    }
    let mut shell = base_shell.clone();
    let face_count = shell.face_iter().count();
    let result = fillet_edges(&mut shell, &top_edge, Some(&FilletOptions::constant(10.0)));
    assert!(
        result.is_err(),
        "exact overflow radius must fail closed, got {result:?}"
    );
    assert_eq!(
        shell.face_iter().count(),
        face_count,
        "refused fillet must leave the shell unchanged"
    );
}
