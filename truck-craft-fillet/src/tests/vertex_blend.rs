//! Vertex blend (`VertexJunction`) tests for the three-edge box corner.

use super::*;
use crate::{FilletError, FilletOptions, RadiusSpec, fillet_edges};
use itertools::Itertools;
use std::f64::consts::PI;
use truck_craft_topology::shell::ShellCondition;

/// Minimal Antipodal generalized winding probes used by the blend tests.
mod winding {
    use std::collections::BTreeMap;

    const RAYS: [[f64; 3]; 4] = [
        [0.234_567_891, 0.543_219_876, 0.789_123_456],
        [-0.361_718_283, 0.829_382_091, 0.182_736_455],
        [0.617_283_945, -0.271_828_183, 0.738_291_827],
        [-0.529_381_726, -0.683_928_172, 0.501_928_371],
    ];

    fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    fn normalize(v: [f64; 3]) -> Option<[f64; 3]> {
        let l = dot(v, v).sqrt();
        (l > 0.0).then(|| [v[0] / l, v[1] / l, v[2] / l])
    }

    fn boundary(triangles: &[[usize; 3]]) -> Vec<(usize, usize, i64)> {
        let mut directed = BTreeMap::<(usize, usize), i64>::new();
        for t in triangles {
            for i in 0..3 {
                *directed.entry((t[i], t[(i + 1) % 3])).or_default() += 1;
            }
        }
        directed
            .iter()
            .filter_map(|(&(a, b), &count)| {
                let reverse = directed.get(&(b, a)).copied().unwrap_or(0);
                (count - reverse > 0).then_some((a, b, count - reverse))
            })
            .collect()
    }

    fn winding(vertices: &[[f64; 3]], triangles: &[[usize; 3]], p: [f64; 3]) -> f64 {
        let edges = boundary(triangles);
        RAYS.iter()
            .find_map(|raw| {
                let dir = normalize(*raw)?;
                let mut intersections = 0i64;
                for t in triangles {
                    let (a, b, c) = (vertices[t[0]], vertices[t[1]], vertices[t[2]]);
                    let normal = cross(sub(b, a), sub(c, a));
                    let denom = dot(normal, dir);
                    if denom.abs() <= dot(normal, normal).sqrt() * f64::EPSILON {
                        continue;
                    }
                    let dist = dot(normal, sub(a, p)) / denom;
                    if !(dist.is_finite() && dist > 1.0e-9) {
                        continue;
                    }
                    let hit = [
                        p[0] + dir[0] * dist,
                        p[1] + dir[1] * dist,
                        p[2] + dir[2] * dist,
                    ];
                    let v0 = sub(b, a);
                    let v1 = sub(c, a);
                    let v2 = sub(hit, a);
                    let d00 = dot(v0, v0);
                    let d01 = dot(v0, v1);
                    let d11 = dot(v1, v1);
                    let d20 = dot(v2, v0);
                    let d21 = dot(v2, v1);
                    let det = d00 * d11 - d01 * d01;
                    if det.abs() <= d00 * d11 * f64::EPSILON {
                        continue;
                    }
                    let v = (d11 * d20 - d01 * d21) / det;
                    let w = (d00 * d21 - d01 * d20) / det;
                    let u = 1.0 - v - w;
                    let slack = 1.0e-9;
                    if u > slack && v > slack && w > slack {
                        intersections += if denom > 0.0 { 1 } else { -1 };
                    } else if u > -slack && v > -slack && w > -slack {
                        return None;
                    }
                }
                let anti = [-dir[0], -dir[1], -dir[2]];
                let area: f64 = edges
                    .iter()
                    .filter(|(_, _, m)| *m > 0)
                    .filter_map(|&(a, b, m)| {
                        let ua = normalize(sub(vertices[a], p))?;
                        let ub = normalize(sub(vertices[b], p))?;
                        let num = dot(ua, cross(ub, anti));
                        let den = 1.0 + dot(ua, ub) + dot(ua, anti) + dot(ub, anti);
                        Some(m as f64 * 2.0 * num.atan2(den))
                    })
                    .sum();
                let value = intersections as f64 + area / (4.0 * std::f64::consts::PI);
                (value.is_finite() && (value.round() - value).abs() < 0.05).then_some(value)
            })
            .unwrap_or(f64::NAN)
    }

    pub fn assert_closed_shell_winding(vertices: &[[f64; 3]], triangles: &[[usize; 3]]) {
        let diag = vertices
            .iter()
            .flat_map(|p| p.iter())
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], x| {
                [lo.min(*x), hi.max(*x)]
            });
        let span = (diag[1] - diag[0]).max(1.0e-6);
        let mut checked = 0usize;
        for t in triangles.iter().step_by((triangles.len() / 64).max(1)) {
            let (a, b, c) = (vertices[t[0]], vertices[t[1]], vertices[t[2]]);
            let n = normalize(cross(sub(b, a), sub(c, a))).expect("non-degenerate triangle");
            let centroid = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            let delta = span * 1.0e-4;
            let back = [
                centroid[0] - n[0] * delta,
                centroid[1] - n[1] * delta,
                centroid[2] - n[2] * delta,
            ];
            let front = [
                centroid[0] + n[0] * delta,
                centroid[1] + n[1] * delta,
                centroid[2] + n[2] * delta,
            ];
            let (w0, w1) = (
                winding(vertices, triangles, back),
                winding(vertices, triangles, front),
            );
            assert!(
                w0.is_finite() && w1.is_finite(),
                "Antipodal winding is not finite at face {t:?}: {w0}, {w1}"
            );
            assert!(
                (-0.05..=1.05).contains(&w0) && (-0.05..=1.05).contains(&w1),
                "flipped/nested winding at face {t:?}: back={w0}, front={w1}"
            );
            checked += 1;
        }
        assert!(checked > 0, "no faces sampled");
    }
}

fn build_box_shell(extent: f64) -> (Shell, [EdgeId; 12]) {
    let p = [
        Point3::new(0.0, 0.0, extent),
        Point3::new(extent, 0.0, extent),
        Point3::new(extent, extent, extent),
        Point3::new(0.0, extent, extent),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(extent, 0.0, 0.0),
        Point3::new(extent, extent, 0.0),
        Point3::new(0.0, extent, 0.0),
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
            .map(|(a, b)| {
                edge.iter()
                    .find_map(|edge| {
                        if edge.front() == &v[a] && edge.back() == &v[b] {
                            Some(edge.clone())
                        } else if edge.back() == &v[a] && edge.front() == &v[b] {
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
    let ids = edge.each_ref().map(|edge| edge.id());
    (shell, ids)
}

/// Three edges meeting at vertex 0: top-front (0), top-left (3), front-left (4).
fn corner_edge_ids(ids: &[EdgeId; 12]) -> Vec<EdgeId> {
    vec![ids[0], ids[3], ids[4]]
}

fn volume(shell: &Shell, chord: f64) -> f64 {
    shell.robust_triangulation(chord).to_polygon().volume()
}

fn assert_winding_clean(shell: &Shell) {
    let polygon = shell.robust_triangulation(0.01).to_polygon();
    let vertices: Vec<[f64; 3]> = polygon
        .positions()
        .iter()
        .map(|point| [point.x, point.y, point.z])
        .collect();
    let triangles: Vec<[usize; 3]> = polygon
        .faces()
        .triangle_iter()
        .map(|triangle| triangle.map(|vertex| vertex.pos))
        .collect();
    winding::assert_closed_shell_winding(&vertices, &triangles);
}

fn signature(shell: &Shell) -> (u64, usize, Vec<u64>) {
    let volume_bits = volume(shell, 0.01).to_bits();
    let faces = shell.len();
    let mut points: Vec<u64> = shell
        .vertex_iter()
        .flat_map(|vertex| {
            let p = vertex.point();
            [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]
        })
        .collect();
    points.sort_unstable();
    points.dedup();
    (volume_bits, faces, points)
}

fn equal_corner_analytic_volume(length: f64, radius: f64) -> f64 {
    length.powi(3)
        - (3.0 * (length - radius) * radius * radius * (1.0 - PI / 4.0)
            + radius.powi(3) * (1.0 - PI / 6.0))
}

/// Maximum normal gap (degrees) along corner arcs, setback connectors, and
/// internal spokes, with the number of edges sampled in each class.
fn g1_dihedral_gaps(shell: &Shell) -> ([usize; 3], [f64; 3]) {
    let faces: Vec<(NurbsSurface<Vector4>, bool)> = shell
        .face_iter()
        .map(|face| (face.surface(), face.orientation()))
        .collect();
    let is_plane = |index: usize| index < 6;
    let is_cylinder = |index: usize| (6..9).contains(&index);
    let is_patch = |index: usize| (9..12).contains(&index);
    let mut counts = [0usize; 3];
    let mut maxima = [0.0_f64; 3];
    for (face_index, face) in shell.face_iter().enumerate() {
        for edge in face.edge_iter() {
            let edge_id = edge.id();
            let incident: Vec<usize> = shell
                .face_iter()
                .enumerate()
                .filter(|(_, other)| other.edge_iter().any(|candidate| candidate.id() == edge_id))
                .map(|(index, _)| index)
                .collect();
            if incident.len() != 2 || incident[0] != face_index {
                continue;
            }
            let (first, second) = (incident[0], incident[1]);
            let class = if (is_cylinder(first) && is_patch(second))
                || (is_cylinder(second) && is_patch(first))
            {
                0
            } else if (is_plane(first) && is_patch(second)) || (is_plane(second) && is_patch(first))
            {
                1
            } else if is_patch(first) && is_patch(second) {
                2
            } else {
                continue;
            };
            counts[class] += 1;
            let curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            let mut max_gap = 0.0_f64;
            for step in 1..=12 {
                let t = t0 + (t1 - t0) * step as f64 / 13.0;
                let point = curve.evaluate(t);
                let face_normal = |index: usize| -> Vector3 {
                    let (surface, orientation) = &faces[index];
                    let (u, v) = surface
                        .search_nearest_parameter(point, None, 50)
                        .expect("nearest patch parameter");
                    let normal = surface.derivative_u(u, v).cross(surface.derivative_v(u, v));
                    let normal = normal.normalize();
                    if *orientation { normal } else { -normal }
                };
                let gap = face_normal(first)
                    .dot(face_normal(second))
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                max_gap = max_gap.max(gap);
            }
            maxima[class] = maxima[class].max(max_gap);
        }
    }
    (counts, maxima)
}

/// Worst triangle aspect ratio (longest edge / altitude) over the three blend
/// patches, matching the mesh audit metric.
fn max_patch_aspect(shell: &Shell, tolerance: f64) -> f64 {
    let mut max_aspect = 0.0_f64;
    for face in shell.face_iter().skip(9).take(3) {
        let sub: Shell = vec![face.clone()].into();
        let meshed = sub.robust_triangulation(tolerance);
        for meshed_face in meshed.face_iter() {
            let Some(polygon) = meshed_face.surface() else {
                continue;
            };
            for triangle in polygon.faces().triangle_iter() {
                let points: Vec<Point3> = triangle
                    .iter()
                    .map(|vertex| polygon.positions()[vertex.pos])
                    .collect();
                let area = 0.5
                    * (points[1] - points[0])
                        .cross(points[2] - points[0])
                        .magnitude();
                let longest = (points[0] - points[1])
                    .magnitude()
                    .max((points[1] - points[2]).magnitude())
                    .max((points[2] - points[0]).magnitude());
                if !(area.is_finite() && area > 1.0e-12 && longest.is_finite() && longest > 0.0) {
                    continue;
                }
                let altitude = 2.0 * area / longest;
                max_aspect = max_aspect.max(longest / altitude);
            }
        }
    }
    max_aspect
}

fn assert_g1(shell: &Shell, label: &str, expected_counts: [usize; 3], max_degrees: [f64; 3]) {
    let (counts, maxima) = g1_dihedral_gaps(shell);
    assert_eq!(
        counts, expected_counts,
        "{label}: unexpected corner boundary edge counts"
    );
    for (index, name) in ["arc", "setback", "spoke"].iter().enumerate() {
        assert!(
            maxima[index] <= max_degrees[index],
            "{label}: {name} normal gap {:.4} deg exceeds {:.4} deg",
            maxima[index],
            max_degrees[index]
        );
    }
}

#[test]
fn fillet_box_3edge_corner_equal_radii() {
    let length = 100.0;
    let radius = 5.0;
    let (mut shell, ids) = build_box_shell(length);
    let edges = corner_edge_ids(&ids);
    let options = FilletOptions::constant(radius);
    fillet_edges(&mut shell, &edges, Some(&options)).expect("equal-radius corner blend");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert_winding_clean(&shell);
    assert_g1(&shell, "(5,5,5)", [6, 0, 3], [1.0, 1.0, 1.0]);
    let aspect = max_patch_aspect(&shell, 0.01);
    assert!(
        aspect < 200.0,
        "(5,5,5) patch aspect {aspect:.1} exceeds 200"
    );
    let expected = equal_corner_analytic_volume(length, radius);
    let measured = volume(&shell, 0.01);
    let relative = (measured - expected).abs() / expected;
    assert!(
        relative < 1.0e-4,
        "equal-radius corner volume {measured:.6} vs analytic {expected:.6} (relative {relative:.3e})"
    );
}

#[test]
fn fillet_box_3edge_unequal_5_5_10() {
    let (mut shell, ids) = build_box_shell(100.0);
    let edges = corner_edge_ids(&ids);
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(vec![5.0, 5.0, 10.0]),
        ..Default::default()
    };
    fillet_edges(&mut shell, &edges, Some(&options)).expect("5/5/10 corner blend");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert_winding_clean(&shell);
    assert_g1(&shell, "(5,5,10)", [3, 3, 3], [2.0, 2.0, 2.0]);
    let aspect = max_patch_aspect(&shell, 0.01);
    assert!(
        aspect < 200.0,
        "(5,5,10) patch aspect {aspect:.1} exceeds 200"
    );
    let measured = volume(&shell, 0.01);
    let solidcraft_reference = 996_813.411_473_705_8;
    let relative = (measured - solidcraft_reference).abs() / solidcraft_reference;
    // The blend is a setback patch, not SolidCraft's exact surface; compare
    // against the recorded reference while reporting the measured value.
    assert!(
        relative < 2.0e-4,
        "5/5/10 corner volume {measured:.6} vs SolidCraft 0.68.0 reference {solidcraft_reference:.6} (relative {relative:.3e})"
    );
}

#[test]
fn fillet_box_3edge_unequal_3_5_8() {
    let (mut shell, ids) = build_box_shell(100.0);
    let edges = corner_edge_ids(&ids);
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(vec![3.0, 5.0, 8.0]),
        ..Default::default()
    };
    fillet_edges(&mut shell, &edges, Some(&options)).expect("3/5/8 corner blend");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert_winding_clean(&shell);
    assert_g1(&shell, "(3,5,8)", [3, 3, 3], [2.0, 2.0, 2.0]);
    let aspect = max_patch_aspect(&shell, 0.01);
    assert!(
        aspect < 200.0,
        "(3,5,8) patch aspect {aspect:.1} exceeds 200"
    );
    let reference = signature(&shell);
    for _ in 0..2 {
        let (mut repeat, repeat_ids) = build_box_shell(100.0);
        let repeat_edges = corner_edge_ids(&repeat_ids);
        fillet_edges(&mut repeat, &repeat_edges, Some(&options)).expect("3/5/8 corner repeat");
        assert_eq!(
            signature(&repeat),
            reference,
            "3/5/8 corner blend is not bit-exact across runs"
        );
    }
}

#[test]
fn fillet_box_3edge_overflow_fails_closed() {
    let (mut shell, ids) = build_box_shell(100.0);
    let original = shell.clone();
    let edges = corner_edge_ids(&ids);
    let options = FilletOptions::constant(120.0);
    let result = fillet_edges(&mut shell, &edges, Some(&options));
    assert!(
        matches!(result, Err(FilletError::DegenerateEdge)),
        "radius larger than the edge must fail closed, got {result:?}"
    );
    assert_eq!(shell.len(), original.len());
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    let options = FilletOptions::constant(60.0);
    let result = fillet_edges(&mut shell, &edges, Some(&options));
    assert!(
        matches!(result, Err(FilletError::DegenerateEdge)),
        "radius larger than half the edge must fail closed, got {result:?}"
    );
    assert_eq!(shell.len(), original.len());
}

#[test]
fn degree_four_vertex_stays_fail_closed() {
    // Square pyramid: four lateral edges meet at the apex.
    let corners = Vertex::from_points([
        Point3::new(-5.0, -5.0, 0.0),
        Point3::new(5.0, -5.0, 0.0),
        Point3::new(5.0, 5.0, 0.0),
        Point3::new(-5.0, 5.0, 0.0),
    ]);
    let apex = Vertex::new(Point3::new(0.0, 0.0, 10.0));
    let edge = |a: &Vertex, b: &Vertex| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![a.point(), b.point()]);
        Edge::new(a, b, NurbsCurve::from(bsp).into())
    };
    let base: Vec<Edge> = (0..4)
        .map(|i| edge(&corners[i], &corners[(i + 1) % 4]))
        .collect();
    let lateral: Vec<Edge> = (0..4).map(|i| edge(&corners[i], &apex)).collect();
    let plane_surface = |a: Point3, b: Point3, c: Point3, d: Point3| {
        let knot = KnotVector::bezier_knot(1);
        let bsp = BsplineSurface::new((knot.clone(), knot), vec![vec![a, d], vec![b, c]]);
        NurbsSurface::from(bsp)
    };
    let mut faces: Vec<Face> = Vec::new();
    for i in 0..4 {
        let wire: Wire = wire![
            base[i].clone(),
            lateral[(i + 1) % 4].clone(),
            lateral[i].inverse(),
        ];
        let (a, b) = (corners[i].point(), corners[(i + 1) % 4].point());
        let p = apex.point();
        let surface = plane_surface(a, b, p, b + (p - a));
        faces.push(Face::new(vec![wire], surface));
    }
    let base_wire: Wire = wire![
        base[0].clone(),
        base[1].clone(),
        base[2].clone(),
        base[3].clone(),
    ];
    let mut base_face = Face::new(
        vec![base_wire],
        plane_surface(
            corners[0].point(),
            corners[1].point(),
            corners[2].point(),
            corners[3].point(),
        ),
    );
    base_face.invert();
    faces.push(base_face);
    let mut shell: Shell = faces.into();
    let original_faces = shell.len();
    let lateral_ids: Vec<EdgeId> = lateral.iter().map(|edge| edge.id()).collect();
    let options = FilletOptions::constant(0.5);
    let result = fillet_edges(&mut shell, &lateral_ids, Some(&options));
    assert!(
        matches!(result, Err(FilletError::VertexBlendUnsupported)),
        "four-edge vertex must stay fail-closed, got {result:?}"
    );
    assert_eq!(shell.len(), original_faces);
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
}

/// Two curved (non-planar) faces sharing one curved intersection edge model
/// the Steinmetz tee branch: no planar carrier can host the rolling ball, so
/// the fillet must refuse with `VertexBlendUnsupported` up front and leave
/// the shell untouched instead of returning `Ok` and a non-closed shell.
#[test]
fn curved_nonplanar_intersection_fails_closed() {
    let p = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.5, 0.5, 0.4),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(1.0, 1.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(1.0, -1.0, 0.5),
        Point3::new(0.0, -1.0, 0.5),
    ];
    let v = Vertex::from_points(p);
    let line_edge = |i: usize, j: usize| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p[i], p[j]]);
        Edge::new(&v[i], &v[j], NurbsCurve::from(bsp).into())
    };
    let curved_edge = Edge::new(
        &v[0],
        &v[2],
        NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(2),
            vec![
                Vector4::new(p[0].x, p[0].y, p[0].z, 1.0),
                Vector4::new(p[1].x, p[1].y, p[1].z, 1.0),
                Vector4::new(p[2].x, p[2].y, p[2].z, 1.0),
            ],
        ))
        .into(),
    );
    let curved_surface = |first_row: [Point3; 3], second_row: [Point3; 3]| {
        let bsp = BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
            vec![first_row.to_vec(), second_row.to_vec()],
        );
        NurbsSurface::from(bsp)
    };
    let a2 = line_edge(2, 3);
    let a3 = line_edge(3, 4);
    let a4 = line_edge(4, 0);
    let wire_a: Wire = wire![curved_edge.clone(), a2.clone(), a3.clone(), a4.clone()];
    let b1 = line_edge(0, 6);
    let b2 = line_edge(6, 5);
    let b3 = line_edge(5, 2);
    let wire_b: Wire = wire![curved_edge.inverse(), b1.clone(), b2.clone(), b3.clone()];
    let face_a = Face::new(
        vec![wire_a],
        curved_surface([p[0], p[1], p[2]], [p[4], Point3::new(0.5, 1.5, 0.4), p[3]]),
    );
    let face_b = Face::new(
        vec![wire_b],
        curved_surface(
            [p[0], p[1], p[2]],
            [p[6], Point3::new(0.5, -1.5, 0.9), p[5]],
        ),
    );
    let mut shell: Shell = [face_a, face_b].into();
    let original_faces = shell.len();
    let result = fillet_edges(
        &mut shell,
        &[curved_edge.id()],
        Some(&FilletOptions::constant(0.2)),
    );
    assert!(
        matches!(result, Err(crate::FilletError::VertexBlendUnsupported)),
        "curved non-planar intersection must fail closed, got {result:?}"
    );
    assert_eq!(shell.len(), original_faces);
}
