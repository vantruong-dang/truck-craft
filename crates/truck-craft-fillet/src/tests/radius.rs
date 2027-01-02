use itertools::Itertools;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;

use crate::types::*;

// `FilletError` is deliberately NOT imported here: the tests below name it as
// `super::FilletError`, and importing it would make that qualification
// redundant.
use super::{
    FilletOptions, RadiusSpec, build_box_shell, fillet_along_wire, fillet_edges, fillet_with_side,
};

/// Variable-radius fillet along a closed wire (radius varies 0.15..0.20, f(0) ≈ f(1)).
#[test]
fn variable_radius_closed_wire() {
    let p = [
        Point3::new(0.0, 0.0, 1.0),
        Point3::new(1.0, 0.0, 1.0),
        Point3::new(1.0, 1.0, 1.0),
        Point3::new(0.0, 1.0, 1.0),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(1.0, 1.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    ];
    let v = Vertex::from_points(p);

    let line = |i: usize, j: usize| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p[i], p[j]]);
        Edge::new(&v[i], &v[j], NurbsCurve::from(bsp).into())
    };
    let edge = [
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
        let control_points = vec![vec![p[i], p[l]], vec![p[j], p[k]]];
        let knot_vec = KnotVector::bezier_knot(1);
        let bsp = BsplineSurface::new((knot_vec.clone(), knot_vec), control_points);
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

    let mut shell: Shell = [
        plane(0, 1, 2, 3),
        plane(1, 0, 4, 5),
        plane(2, 1, 5, 6),
        plane(3, 2, 6, 7),
        plane(0, 3, 7, 4),
    ]
    .into();

    let initial_face_count = shell.len();

    let closed_wire: Wire = [
        edge[0].clone(),
        edge[1].clone(),
        edge[2].clone(),
        edge[3].clone(),
    ]
    .into();
    assert!(closed_wire.is_closed());

    // Variable radius: 0.15 at endpoints, peaks at ~0.20 at t=0.5.
    // f(0) ≈ f(1) ≈ 0.15, satisfying the closed-wire constraint.
    let opts = FilletOptions {
        radius: RadiusSpec::Variable(Box::new(|t| 0.15 + 0.05 * (std::f64::consts::PI * t).sin())),
        ..Default::default()
    };
    fillet_along_wire(&mut shell, &closed_wire, &opts).unwrap();

    assert_eq!(shell.len(), initial_face_count + 4);
    let _poly = shell.robust_triangulation(0.001).to_polygon();
}

// ---------------------------------------------------------------------------
// Phase 6c: Variable radius on open wires
// ---------------------------------------------------------------------------

/// Variable radius on an open wire should succeed (no f(0)≈f(1) constraint).
#[test]
fn variable_radius_open_wire() {
    // Reuse fillet_semi_cube topology: 4-face open box, 2-edge open wire.
    let p = [
        Point3::new(0.0, 0.0, 1.0),
        Point3::new(1.0, 0.0, 1.0),
        Point3::new(1.0, 1.0, 1.0),
        Point3::new(0.0, 1.0, 1.0),
        Point3::new(0.0, -0.1, 0.0),
        Point3::new(1.1, -0.1, 0.0),
        Point3::new(1.1, 1.1, 0.0),
        Point3::new(0.0, 1.1, 0.0),
    ];
    let v = Vertex::from_points(p);

    let line = |i: usize, j: usize| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p[i], p[j]]);
        Edge::new(&v[i], &v[j], NurbsCurve::from(bsp).into())
    };
    let edge = [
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
        let control_points = vec![vec![p[i], p[l]], vec![p[j], p[k]]];
        let knot_vec = KnotVector::bezier_knot(1);
        let bsp = BsplineSurface::new((knot_vec.clone(), knot_vec), control_points);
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

    let mut shell: Shell = [
        plane(0, 1, 2, 3),
        plane(1, 0, 4, 5),
        plane(2, 1, 5, 6),
        plane(3, 2, 6, 7),
    ]
    .into();

    let opts = FilletOptions {
        radius: RadiusSpec::Constant(0.4),
        ..Default::default()
    };
    let (face0, face1, face2, _, side1) = fillet_with_side(
        &shell[1],
        &shell[2],
        edge[5].id(),
        None,
        Some(&shell[0]),
        &opts,
    )
    .unwrap();
    (shell[1], shell[2], shell[0]) = (face0, face1, side1.unwrap());
    shell.push(face2);

    let (face0, face1, face2, _, side1) = fillet_with_side(
        &shell[2],
        &shell[3],
        edge[6].id(),
        None,
        Some(&shell[0]),
        &opts,
    )
    .unwrap();
    (shell[2], shell[3], shell[0]) = (face0, face1, side1.unwrap());
    shell.push(face2);

    let mut boundary = shell[0].boundaries().pop().unwrap();
    boundary.pop_back();
    assert_eq!(boundary.front_vertex().unwrap(), &v[0]);
    assert!(!boundary.is_closed());

    // Variable radius where f(0)=0.1, f(1)=0.3 -- NOT equal, would fail on closed wire.
    let var_opts = FilletOptions {
        radius: RadiusSpec::Variable(Box::new(|t| 0.1 + 0.2 * t)),
        ..Default::default()
    };
    fillet_along_wire(&mut shell, &boundary, &var_opts).unwrap();

    let _poly = shell.robust_triangulation(0.001).to_polygon();
}

// ---------------------------------------------------------------------------
// Phase 6b: Per-edge radius
// ---------------------------------------------------------------------------

/// Per-edge radius with two edges having different radii.
#[test]
fn per_edge_radius_two_edges() {
    let p = [
        Point3::new(0.0, 0.0, 1.0),
        Point3::new(1.0, 0.0, 1.0),
        Point3::new(1.0, 1.0, 1.0),
        Point3::new(0.0, 1.0, 1.0),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(1.0, 1.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    ];
    let v = Vertex::from_points(p);

    let line = |i: usize, j: usize| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p[i], p[j]]);
        Edge::new(&v[i], &v[j], NurbsCurve::from(bsp).into())
    };
    let edge = [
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
        let control_points = vec![vec![p[i], p[l]], vec![p[j], p[k]]];
        let knot_vec = KnotVector::bezier_knot(1);
        let bsp = BsplineSurface::new((knot_vec.clone(), knot_vec), control_points);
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

    let mut shell: Shell = [
        plane(0, 1, 2, 3),
        plane(1, 0, 4, 5),
        plane(2, 1, 5, 6),
        plane(3, 2, 6, 7),
        plane(0, 3, 7, 4),
    ]
    .into();

    let initial_face_count = shell.len();

    // Two independent edges with different radii.
    let params = FilletOptions {
        radius: RadiusSpec::PerEdge(vec![0.3, 0.15]),
        ..Default::default()
    };
    fillet_edges(&mut shell, &[edge[5].id(), edge[7].id()], Some(&params)).unwrap();

    assert!(
        shell.len() >= initial_face_count + 2,
        "expected at least 2 new fillet faces, got {} total (was {})",
        shell.len(),
        initial_face_count
    );
    let _poly = shell.robust_triangulation(0.001).to_polygon();
}

/// Per-edge radius count mismatch → PerEdgeRadiusMismatch error.
#[test]
fn per_edge_radius_mismatch() {
    let (mut shell, edge, _) = build_box_shell();

    // Provide 1 radius for 2 edges → mismatch.
    let params = FilletOptions {
        radius: RadiusSpec::PerEdge(vec![0.3]),
        ..Default::default()
    };
    let result = fillet_edges(&mut shell, &[edge[5].id(), edge[6].id()], Some(&params));
    assert!(
        matches!(
            result,
            Err(super::FilletError::PerEdgeRadiusMismatch {
                given: 1,
                expected: 2
            })
        ),
        "expected PerEdgeRadiusMismatch, got: {result:?}"
    );
}

/// Per-edge radius where one edge is too short → DegenerateEdge.
#[test]
fn per_edge_radius_degenerate() {
    let (mut shell, edge, _) = build_box_shell();

    // edge[5] length ~1.0, radius 0.15 → ok (2*0.15=0.3 < 1.0).
    // edge[6] length ~1.0, radius 0.6 → too big (2*0.6=1.2 > 1.0).
    let params = FilletOptions {
        radius: RadiusSpec::PerEdge(vec![0.15, 0.6]),
        ..Default::default()
    };
    let result = fillet_edges(&mut shell, &[edge[5].id(), edge[6].id()], Some(&params));
    assert!(
        matches!(result, Err(super::FilletError::DegenerateEdge)),
        "expected DegenerateEdge, got: {result:?}"
    );
}

// Why: Prevent NaN panic in `RelaySphere::generate_with_hints` / `expand_fillet` when variable radius reaches zero.
// Entry: `truck_craft_fillet::ops::fillet_with_side` / `crate::edge_select::fillet_edges`.
// Fails if: Variable radius shrinking to 0 at an edge endpoint panics instead of succeeding or returning `Err`.
#[test]
fn variable_radius_to_zero_no_panic_se3_multiscale() {
    // WHY: Variable-radius fillets whose radius reaches 0 at either endpoint must fail-closed
    // cleanly or succeed without panicking across scales `0.01x..100x` and SE(3) poses.
    // HOW: Run `fillet_edges` with `r(t) = r0 * (1 - t)` and `r(t) = r0 * t` on a box edge
    // across `0.01x`, `1x`, `100x` and an SE(3)-transformed shell, asserting 0 panics.
    let se3 = Matrix4::from_translation(Vector3::new(120.0, -85.0, 40.0))
        * Matrix4::from_axis_angle(Vector3::new(1.0, 2.0, 3.0).normalize(), Rad(0.8));

    for scale in [0.01_f64, 1.0, 100.0] {
        let scale_mat = Matrix4::from_scale(scale);
        for tr in [scale_mat, se3 * scale_mat] {
            let p = [
                Point3::new(0.0, 0.0, 1.0),
                Point3::new(1.0, 0.0, 1.0),
                Point3::new(1.0, 1.0, 1.0),
                Point3::new(0.0, 1.0, 1.0),
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(1.0, 1.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
            ]
            .map(|pt| tr.transform_point(pt));
            let v = Vertex::from_points(p);
            let line = |i: usize, j: usize| {
                let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p[i], p[j]]);
                Edge::new(&v[i], &v[j], NurbsCurve::from(bsp).into())
            };
            let e = [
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
            let face_quad = |wire: Wire, a: usize, b: usize, c: usize, d: usize| {
                let surf = BsplineSurface::new(
                    (KnotVector::bezier_knot(1), KnotVector::bezier_knot(1)),
                    vec![
                        vec![p[a].to_homogeneous(), p[b].to_homogeneous()],
                        vec![p[d].to_homogeneous(), p[c].to_homogeneous()],
                    ],
                );
                Face::new(vec![wire], NurbsSurface::new(surf))
            };
            let shell = Shell::from(vec![
                face_quad(
                    Wire::from(vec![e[0].clone(), e[1].clone(), e[2].clone(), e[3].clone()]),
                    0,
                    1,
                    2,
                    3,
                ),
                face_quad(
                    Wire::from(vec![
                        e[8].clone(),
                        e[5].inverse(),
                        e[0].inverse(),
                        e[4].clone(),
                    ]),
                    4,
                    5,
                    1,
                    0,
                ),
                face_quad(
                    Wire::from(vec![
                        e[9].clone(),
                        e[6].inverse(),
                        e[1].inverse(),
                        e[5].clone(),
                    ]),
                    5,
                    6,
                    2,
                    1,
                ),
                face_quad(
                    Wire::from(vec![
                        e[10].clone(),
                        e[7].inverse(),
                        e[2].inverse(),
                        e[6].clone(),
                    ]),
                    6,
                    7,
                    3,
                    2,
                ),
                face_quad(
                    Wire::from(vec![
                        e[11].clone(),
                        e[4].inverse(),
                        e[3].inverse(),
                        e[7].clone(),
                    ]),
                    7,
                    4,
                    0,
                    3,
                ),
                face_quad(
                    Wire::from(vec![
                        e[11].inverse(),
                        e[10].inverse(),
                        e[9].inverse(),
                        e[8].inverse(),
                    ]),
                    4,
                    7,
                    6,
                    5,
                ),
            ]);
            let edge_id = e[0].id();
            let r0 = 0.2 * scale;

            let dec = FilletOptions::variable(move |t| r0 * (1.0 - t));
            let mut shell_dec = shell.clone();
            let _ = fillet_edges(&mut shell_dec, &[edge_id], Some(&dec));

            let inc = FilletOptions::variable(move |t| r0 * t);
            let mut shell_inc = shell;
            let _ = fillet_edges(&mut shell_inc, &[edge_id], Some(&inc));
        }
    }
}
