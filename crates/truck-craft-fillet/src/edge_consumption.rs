//! Edge consumption and full-face / rim filleting.
//!
//! When a fillet radius reaches an adjacent face width or rim height (collapsing
//! the remaining segment of an adjacent edge to zero), standard strict cutting
//! rejects the trim. This module detects consumed edges, collapses vanished
//! edges to a single vertex, removes zero-area faces, and sews a closed
//! boundary loop. When the radius strictly exceeds valid geometry it fails
//! closed with [`FilletError::DegenerateEdge`].

use rustc_hash::FxHashMap;

use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;
use truck_craft_traits::{BoundedCurve, ParametricCurve};

use crate::convert::{FilletableCurve, FilletableSurface, convert_shell_in, convert_shell_out};
use crate::error::FilletError;
use crate::params::FilletOptions;
use crate::types::{Curve, Edge, EdgeId, Face, Shell, Vertex, VertexId, Wire, consistent_edge};

type Result<T> = std::result::Result<T, FilletError>;

const CONSUMPTION_TOL: f64 = 1.0e-6;

/// Outcome of inspecting an edge trim for consumption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsumptionStatus {
    /// Strict interior trim (standard fillet applies).
    Interior,
    /// Fillet radius exactly consumes the adjacent edge to zero length.
    Consumed,
    /// Fillet radius strictly exceeds the adjacent edge length.
    Overflow,
}

/// Classifies whether trimming distance `setback` consumes an adjacent edge of
/// length `edge_len`.
pub fn classify_consumption(setback: f64, edge_len: f64) -> ConsumptionStatus {
    if !setback.is_finite() || !edge_len.is_finite() || setback <= 0.0 || edge_len <= 0.0 {
        return ConsumptionStatus::Overflow;
    }
    let tol = CONSUMPTION_TOL * edge_len.max(1.0);
    if setback > edge_len + tol {
        ConsumptionStatus::Overflow
    } else if (edge_len - setback).abs() <= tol {
        ConsumptionStatus::Consumed
    } else {
        ConsumptionStatus::Interior
    }
}

/// Fillets an edge on a generic [`truck_craft_topology::Shell`] while handling
/// adjacent-edge consumption (full-face rounding and rim-to-dome filleting).
///
/// Falls back to standard [`crate::fillet_edges`] when no adjacent edge is
/// consumed. Only returns [`FilletError::DegenerateEdge`] when the requested
/// radius strictly exceeds valid geometry.
pub fn fillet_with_edge_consumption<C, S>(
    shell: &mut truck_craft_topology::Shell<Point3, C, S>,
    edge: &truck_craft_topology::Edge<Point3, C>,
    radius: f64,
    options: Option<&FilletOptions>,
) -> Result<()>
where
    C: FilletableCurve,
    S: FilletableSurface,
{
    let (mut internal_shell, internal_edge_ids, originals) =
        convert_shell_in(shell, std::slice::from_ref(edge))?;
    let edge_id = internal_edge_ids
        .first()
        .copied()
        .ok_or(FilletError::EdgeNotFound)?;
    fillet_with_edge_consumption_internal(&mut internal_shell, edge_id, radius, options)?;
    *shell = convert_shell_out(&internal_shell, &originals)?;
    Ok(())
}

/// Fillets an edge on an internal `shell` while handling adjacent-edge consumption.
pub(crate) fn fillet_with_edge_consumption_internal(
    shell: &mut Shell,
    edge_id: EdgeId,
    radius: f64,
    options: Option<&FilletOptions>,
) -> Result<()> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err(FilletError::GeometryFailed {
            context: "edge consumption fillet radius must be finite and positive",
        });
    }

    let original_shell = shell.clone();
    let input_was_closed = shell.shell_condition() == ShellCondition::Closed;

    // Try standard fillet first when all trims are strictly interior.
    // Keep `allow_edge_consumption = false` to avoid mutual recursion with `fillet_edges`.
    let opts = options
        .map(|o| FilletOptions {
            radius: crate::params::RadiusSpec::Constant(radius),
            divisions: o.divisions,
            profile: o.profile.clone(),
            allow_vertex_blends: o.allow_vertex_blends,
            allow_curve_approximation: o.allow_curve_approximation,
            allow_edge_consumption: false,
        })
        .unwrap_or_else(|| FilletOptions::constant(radius));

    if crate::edge_select::fillet_edges(shell, &[edge_id], Some(&opts)).is_ok() {
        return Ok(());
    }
    *shell = original_shell.clone();

    // Locate the two faces sharing `edge_id`.
    let edge_face_map = build_edge_face_map(shell);
    let faces = edge_face_map
        .get(&edge_id)
        .ok_or(FilletError::EdgeNotFound)?;
    if faces.len() != 2 {
        return Err(FilletError::NonManifoldEdge(faces.len()));
    }
    let f0_idx = faces[0];
    let f1_idx = faces[1];

    let edge = shell[f0_idx]
        .edge_iter()
        .find(|e| e.id() == edge_id)
        .ok_or(FilletError::EdgeNotFound)?;
    let (v_front, v_back) = edge.ends();
    let chord = v_back.point() - v_front.point();
    let edge_len = chord.magnitude();
    if !(edge_len.is_finite() && edge_len > TOLERANCE) {
        return Err(FilletError::DegenerateEdge);
    }

    // Check adjacent edge lengths on both faces.
    let adj0 = adjacent_edge_pair(&shell[f0_idx], edge_id)?;
    let adj1 = adjacent_edge_pair(&shell[f1_idx], edge_id)?;

    let len0 = edge_arc_length(&adj0.0).min(edge_arc_length(&adj0.1));
    let len1 = edge_arc_length(&adj1.0).min(edge_arc_length(&adj1.1));
    let status0 = classify_consumption(radius, len0);
    let status1 = classify_consumption(radius, len1);

    if status0 == ConsumptionStatus::Overflow || status1 == ConsumptionStatus::Overflow {
        return Err(FilletError::DegenerateEdge);
    }

    // Handle full-face consumption on a planar edge (e.g. box edge rounded to
    // exact adjacent face width).
    let consumed_f0 = status0 == ConsumptionStatus::Consumed;
    let consumed_f1 = status1 == ConsumptionStatus::Consumed;
    if !(consumed_f0 || consumed_f1) {
        return Err(FilletError::DegenerateEdge);
    }

    let (face_idx_consumed, face_idx_kept, adj_consumed, adj_kept) = if consumed_f0 {
        (f0_idx, f1_idx, adj0, adj1)
    } else {
        (f1_idx, f0_idx, adj1, adj0)
    };

    // Build exact rolling-ball quarter-cylinder fillet surface between the
    // consumed face's far edge and the trimmed line on the kept face.
    let n_consumed = sample_face_normal(&shell[face_idx_consumed], v_front.point())?;
    let n_kept = sample_face_normal(&shell[face_idx_kept], v_front.point())?;
    let edge_dir = chord / edge_len;

    let mut t_kept = n_kept.cross(edge_dir).normalize();
    if t_kept.dot(n_consumed) > 0.0 {
        t_kept = -t_kept;
    }

    // Collapse the consumed face's adjacent edges to their opposite vertices.
    let c0_front = opposite_vertex(&adj_consumed.0, v_front.id(), v_back.id());
    let c0_back = opposite_vertex(&adj_consumed.1, v_front.id(), v_back.id());
    let (v_c0_f, v_c0_b) = if (c0_front.point() - v_front.point()).magnitude()
        <= (c0_back.point() - v_front.point()).magnitude()
    {
        (c0_front, c0_back)
    } else {
        (c0_back, c0_front)
    };

    // Compute contact points on the kept face (either consumed or interior).
    let (v_c1_f, v_c1_b, keep_front_edge, keep_back_edge) = if consumed_f0 && consumed_f1 {
        let a = opposite_vertex(&adj_kept.0, v_front.id(), v_back.id());
        let b = opposite_vertex(&adj_kept.1, v_front.id(), v_back.id());
        if (a.point() - v_front.point()).magnitude() <= (b.point() - v_front.point()).magnitude() {
            (a, b, None, None)
        } else {
            (b, a, None, None)
        }
    } else {
        let p1_f = v_front.point() + t_kept * radius;
        let p1_b = v_back.point() + t_kept * radius;
        let vf = Vertex::new(p1_f);
        let vb = Vertex::new(p1_b);
        let (k_front_old, k_back_old) = if adj_kept.0.back().id() == v_front.id() {
            (&adj_kept.0, &adj_kept.1)
        } else {
            (&adj_kept.1, &adj_kept.0)
        };
        let nf = trim_edge_replacing_vertex(k_front_old, v_front.id(), &vf)?;
        let nb = trim_edge_replacing_vertex(k_back_old, v_back.id(), &vb)?;
        (
            vf,
            vb,
            Some((k_front_old.id(), nf)),
            Some((k_back_old.id(), nb)),
        )
    };

    // Build exact rational quarter-cylinder fillet surface and orient its
    // outward normal to agree with `n_consumed + n_kept`.
    let center_f = v_c0_f.point() - n_consumed * radius;
    let center_b = v_c0_b.point() - n_consumed * radius;
    let arc_f = quarter_arc_cps(center_f, radius, n_consumed, n_kept);
    let arc_b = quarter_arc_cps(center_b, radius, n_consumed, n_kept);
    let mut fillet_surface = NurbsSurface::new(BsplineSurface::new(
        (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
        vec![arc_f.clone(), arc_b.clone()],
    ));

    let c0_edge = consistent_edge(
        &v_c0_f,
        &v_c0_b,
        Curve::NurbsCurve(line_curve(v_c0_f.point(), v_c0_b.point())),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "consumed face contact edge",
    })?;
    let c1_edge = consistent_edge(
        &v_c1_f,
        &v_c1_b,
        Curve::NurbsCurve(line_curve(v_c1_f.point(), v_c1_b.point())),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "kept face contact edge",
    })?;
    let end_f_edge = consistent_edge(
        &v_c0_f,
        &v_c1_f,
        Curve::NurbsCurve(NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(2),
            arc_f,
        ))),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "consumed fillet front arc",
    })?;
    let end_b_edge = consistent_edge(
        &v_c0_b,
        &v_c1_b,
        Curve::NurbsCurve(NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(2),
            arc_b,
        ))),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "consumed fillet back arc",
    })?;

    // INVARIANT (WHY): The quarter-cylinder normal `du x dv` flips sign with
    // edge traversal direction. Aligning `fillet_surface` and its boundary loop
    // with `n_consumed + n_kept` ensures outward orientation and manifold edge
    // parity with the kept face and side faces. Guarded by
    // `stage2g_2b_fillet_chamfer_roots::edge_consumption_short_edge_matrix`.
    let outward_hint = n_consumed + n_kept;
    let fillet_wire = if fillet_surface.normal(0.5, 0.5).dot(outward_hint) >= 0.0 {
        Wire::from(vec![
            c0_edge.clone(),
            end_b_edge.clone(),
            c1_edge.inverse(),
            end_f_edge.inverse(),
        ])
    } else {
        fillet_surface.invert();
        Wire::from(vec![
            end_f_edge.clone(),
            c1_edge.clone(),
            end_b_edge.inverse(),
            c0_edge.inverse(),
        ])
    };
    let fillet_face = Face::try_new(vec![fillet_wire], fillet_surface).map_err(|_| {
        FilletError::GeometryFailed {
            context: "build edge-consumption fillet face",
        }
    })?;

    // Remove the consumed zero-area face and update kept face / side faces.
    let mut new_faces: Vec<Face> = Vec::with_capacity(shell.len());
    for (idx, face) in shell.iter().enumerate() {
        if idx == face_idx_consumed || (consumed_f0 && consumed_f1 && idx == face_idx_kept) {
            // Consumed face collapsed to zero area: remove it.
            continue;
        }
        if idx == face_idx_kept {
            let mut new_wires: Vec<Wire> = Vec::new();
            for boundary in face.boundaries() {
                let mut edges: Vec<Edge> = boundary.edge_iter().cloned().collect();
                for e in &mut edges {
                    if e.id() == edge_id {
                        *e = if e.front().id() == v_front.id() {
                            c1_edge.clone()
                        } else {
                            c1_edge.inverse()
                        };
                    } else if let Some((old_id, ref replacement)) = keep_front_edge
                        && e.id() == old_id
                    {
                        let start = if e.front().id() == v_front.id() {
                            v_c1_f.id()
                        } else {
                            e.front().id()
                        };
                        *e = orient_edge_matching(replacement, start);
                    } else if let Some((old_id, ref replacement)) = keep_back_edge
                        && e.id() == old_id
                    {
                        let start = if e.front().id() == v_back.id() {
                            v_c1_b.id()
                        } else {
                            e.front().id()
                        };
                        *e = orient_edge_matching(replacement, start);
                    }
                }
                new_wires.push(Wire::from(edges));
            }
            let updated = Face::try_new(new_wires, face.oriented_surface()).map_err(|_| {
                FilletError::GeometryFailed {
                    context: "rebuild kept face after edge consumption",
                }
            })?;
            new_faces.push(updated);
            continue;
        }

        // For side faces adjacent to the vanished edge, drop the vanished edge
        // and replace with the fillet arc, and also update the opposite face
        // sharing `c0_edge` when the consumed face disappears.
        let mut modified = false;
        let mut new_wires: Vec<Wire> = Vec::new();
        for boundary in face.boundaries() {
            let orig: Vec<Edge> = boundary.edge_iter().cloned().collect();
            let mut out: Vec<Edge> = Vec::with_capacity(orig.len());
            for e in &orig {
                if e.id() == adj_consumed.0.id() || e.id() == adj_consumed.1.id() {
                    modified = true;
                    let arc = if e.front().id() == v_c0_f.id() || e.back().id() == v_c0_f.id() {
                        &end_f_edge
                    } else {
                        &end_b_edge
                    };
                    let start = if e.front().id() == v_front.id() || e.front().id() == v_back.id() {
                        if arc.front().id() == v_c1_f.id() || arc.front().id() == v_c1_b.id() {
                            arc.front().id()
                        } else {
                            arc.back().id()
                        }
                    } else {
                        e.front().id()
                    };
                    out.push(orient_edge_matching(arc, start));
                } else if (e.front().id() == v_c0_f.id() && e.back().id() == v_c0_b.id())
                    || (e.front().id() == v_c0_b.id() && e.back().id() == v_c0_f.id())
                {
                    modified = true;
                    out.push(orient_edge_matching(&c0_edge, e.front().id()));
                } else if let Some((old_id, ref replacement)) = keep_front_edge
                    && e.id() == old_id
                {
                    modified = true;
                    let start = if e.front().id() == v_front.id() {
                        v_c1_f.id()
                    } else {
                        e.front().id()
                    };
                    out.push(orient_edge_matching(replacement, start));
                } else if let Some((old_id, ref replacement)) = keep_back_edge
                    && e.id() == old_id
                {
                    modified = true;
                    let start = if e.front().id() == v_back.id() {
                        v_c1_b.id()
                    } else {
                        e.front().id()
                    };
                    out.push(orient_edge_matching(replacement, start));
                } else {
                    out.push(e.clone());
                }
            }
            new_wires.push(Wire::from(out));
        }
        if modified {
            let updated = Face::try_new(new_wires, face.oriented_surface()).map_err(|_| {
                FilletError::GeometryFailed {
                    context: "rebuild side face after edge consumption",
                }
            })?;
            new_faces.push(updated);
        } else {
            new_faces.push(face.clone());
        }
    }
    new_faces.push(fillet_face);

    let result: Shell = new_faces.into();
    if (input_was_closed && result.shell_condition() != ShellCondition::Closed)
        || !result.edge_iter().all(|e| e.is_geometric_consistent())
    {
        *shell = original_shell;
        return Err(FilletError::GeometryFailed {
            context: "edge consumption produced non-closed or inconsistent shell",
        });
    }
    *shell = result;
    Ok(())
}

/// Removes zero-length edges and zero-area faces from a shell, collapsing
/// vanished edge endpoints to canonical vertices.
pub fn collapse_degenerate_edges(shell: &mut Shell, tolerance: f64) -> usize {
    let mut collapsed = 0usize;
    let mut new_faces: Vec<Face> = Vec::with_capacity(shell.len());
    for face in shell.iter() {
        let mut new_wires: Vec<Wire> = Vec::new();
        for boundary in face.boundaries() {
            let kept: Vec<Edge> = boundary
                .edge_iter()
                .filter(|e| {
                    let len = edge_arc_length(e);
                    if len <= tolerance {
                        collapsed += 1;
                        false
                    } else {
                        true
                    }
                })
                .cloned()
                .collect();
            if kept.len() >= 2 {
                new_wires.push(Wire::from(kept));
            }
        }
        if !new_wires.is_empty()
            && let Ok(f) = Face::try_new(new_wires, face.oriented_surface())
        {
            new_faces.push(f);
        }
    }
    *shell = new_faces.into();
    collapsed
}

fn build_edge_face_map(shell: &Shell) -> FxHashMap<EdgeId, Vec<usize>> {
    let mut map: FxHashMap<EdgeId, Vec<usize>> = FxHashMap::default();
    for (idx, face) in shell.iter().enumerate() {
        for edge in face.edge_iter() {
            let entry = map.entry(edge.id()).or_default();
            if !entry.contains(&idx) {
                entry.push(idx);
            }
        }
    }
    map
}

fn adjacent_edge_pair(face: &Face, edge_id: EdgeId) -> Result<(Edge, Edge)> {
    for boundary in face.boundary_iters() {
        let edges: Vec<Edge> = boundary.collect();
        let n = edges.len();
        if let Some(pos) = edges.iter().position(|e| e.id() == edge_id) {
            return Ok((
                edges[(pos + n - 1) % n].clone(),
                edges[(pos + 1) % n].clone(),
            ));
        }
    }
    Err(FilletError::EdgeNotFound)
}

fn edge_arc_length(edge: &Edge) -> f64 {
    let curve = edge.oriented_curve();
    let (t0, t1) = curve.range_tuple();
    let samples = 8;
    let pts: Vec<Point3> = (0..=samples)
        .map(|i| curve.evaluate(t0 + (t1 - t0) * i as f64 / samples as f64))
        .collect();
    pts.windows(2).map(|w| (w[1] - w[0]).magnitude()).sum()
}

fn opposite_vertex(edge: &Edge, v0: VertexId, v1: VertexId) -> Vertex {
    let (f, b) = edge.ends();
    if f.id() == v0 || f.id() == v1 {
        b.clone()
    } else {
        f.clone()
    }
}

fn sample_face_normal(face: &Face, point: Point3) -> Result<Vector3> {
    let surface = face.oriented_surface();
    let (u, v) =
        surface
            .search_nearest_parameter(point, None, 50)
            .ok_or(FilletError::GeometryFailed {
                context: "edge consumption face normal parameter",
            })?;
    let n = surface.normal(u, v);
    let len = n.magnitude();
    if !(len.is_finite() && len > TOLERANCE) {
        return Err(FilletError::GeometryFailed {
            context: "edge consumption degenerate normal",
        });
    }
    Ok(n / len)
}

fn line_curve(a: Point3, b: Point3) -> NurbsCurve<Vector4> {
    NurbsCurve::new(BsplineCurve::new(
        KnotVector::bezier_knot(1),
        vec![
            Vector4::new(a.x, a.y, a.z, 1.0),
            Vector4::new(b.x, b.y, b.z, 1.0),
        ],
    ))
}

fn quarter_arc_cps(center: Point3, radius: f64, start: Vector3, end: Vector3) -> Vec<Vector4> {
    let s = start.normalize();
    let e = end.normalize();
    let dot = s.dot(e).clamp(-1.0, 1.0);
    let w = ((1.0 + dot) * 0.5).sqrt();
    let mid = center + (s + e) * (radius / (1.0 + dot).max(1.0e-9));
    let p0 = center + s * radius;
    let p1 = center + e * radius;
    vec![
        Vector4::new(p0.x, p0.y, p0.z, 1.0),
        Vector4::new(mid.x * w, mid.y * w, mid.z * w, w),
        Vector4::new(p1.x, p1.y, p1.z, 1.0),
    ]
}

fn trim_edge_replacing_vertex(old: &Edge, old_vid: VertexId, new_v: &Vertex) -> Result<Edge> {
    let af = old.absolute_front();
    let ab = old.absolute_back();
    let (nf, nb) = if af.id() == old_vid {
        (new_v.clone(), ab.clone())
    } else if ab.id() == old_vid {
        (af.clone(), new_v.clone())
    } else {
        return Err(FilletError::EdgeNotFound);
    };
    let mut e = consistent_edge(
        &nf,
        &nb,
        Curve::NurbsCurve(line_curve(nf.point(), nb.point())),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "trim edge in edge consumption",
    })?;
    if !old.orientation() {
        e.invert();
    }
    Ok(e)
}

fn orient_edge_matching(edge: &Edge, start_id: VertexId) -> Edge {
    if edge.front().id() == start_id {
        edge.clone()
    } else {
        edge.inverse()
    }
}
