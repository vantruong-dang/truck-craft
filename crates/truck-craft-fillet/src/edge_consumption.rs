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
use truck_craft_geometry::spine::CanonicalFrame;
use truck_craft_topology::shell::ShellCondition;
use truck_craft_traits::{BoundedCurve, ParametricCurve};

use crate::convert::{FilletableCurve, FilletableSurface, convert_shell_in, convert_shell_out};
use crate::error::FilletError;
use crate::params::FilletOptions;
use crate::types::{
    Curve, Edge, EdgeId, Face, Shell, Vertex, VertexId, Wire, consistent_edge,
    shell_is_geometrically_consistent,
};

type Result<T> = std::result::Result<T, FilletError>;

const CONSUMPTION_TOL: f64 = 1.0e-5;
const PARALLEL_NORMAL_COS: f64 = 1.0 - 1.0e-5;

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
    let edge_dir = chord / edge_len;
    let _frame = CanonicalFrame::from_axis_origin(v_front.point(), edge_dir, edge_len)
        .ok_or(FilletError::DegenerateEdge)?;

    // Check adjacent edge extents and in-plane directions on both faces.
    let adj0 = adjacent_edge_pair(&shell[f0_idx], edge_id)?;
    let adj1 = adjacent_edge_pair(&shell[f1_idx], edge_id)?;

    let n0 = sample_face_normal(&shell[f0_idx], v_front.point())?;
    let n1 = sample_face_normal(&shell[f1_idx], v_front.point())?;
    let t0 = in_plane_direction_from_adjacent(&adj0, v_front.id(), v_back.id(), edge_dir, n0)?;
    let t1 = in_plane_direction_from_adjacent(&adj1, v_front.id(), v_back.id(), edge_dir, n1)?;

    // INVARIANT (WHY): Determining convexity from the actual adjacent edges
    // (`is_concave = t0.dot(n1) > 0`) and solving the exact 3x3 dihedral
    // rolling-ball offset supports convex, concave (`l-block-inside-consumed`),
    // and oblique-dihedral consumption uniformly, while `try_swallow_tiny_face`
    // handles strip faces narrower than the setback (`round-swallowing-a-tiny-face`)
    // without allowing parallel-face box overflow. Guarded by
    // `stage3a_fillet_acid::edge_consumption_short_curved_edge_and_full_round`.
    let is_concave = t0.dot(n1) > 0.0;
    let offset_sign = if is_concave { 1.0 } else { -1.0 };
    let q_offset = solve_linear3(
        [n0, n1, edge_dir],
        [offset_sign * radius, offset_sign * radius, 0.0],
    )
    .ok_or(FilletError::DegenerateEdge)?;
    let c0_off = q_offset - n0 * (offset_sign * radius);
    let c1_off = q_offset - n1 * (offset_sign * radius);
    let setback0 = c0_off.dot(t0);
    let setback1 = c1_off.dot(t1);
    if !(setback0.is_finite() && setback0 > 0.0 && setback1.is_finite() && setback1 > 0.0) {
        return Err(FilletError::DegenerateEdge);
    }

    let width0 = adjacent_extent_along(&adj0, v_front.id(), v_back.id(), t0);
    let width1 = adjacent_extent_along(&adj1, v_front.id(), v_back.id(), t1);
    let status0 = classify_consumption(setback0, width0);
    let status1 = classify_consumption(setback1, width1);

    if status0 == ConsumptionStatus::Overflow || status1 == ConsumptionStatus::Overflow {
        if status0 == ConsumptionStatus::Overflow
            && status1 != ConsumptionStatus::Overflow
            && try_swallow_tiny_face(shell, edge_id, f0_idx, f1_idx, radius, input_was_closed)?
        {
            return Ok(());
        }
        if status1 == ConsumptionStatus::Overflow
            && status0 != ConsumptionStatus::Overflow
            && try_swallow_tiny_face(shell, edge_id, f1_idx, f0_idx, radius, input_was_closed)?
        {
            return Ok(());
        }
        return Err(FilletError::DegenerateEdge);
    }

    // Handle full-face consumption on a planar edge (convex, concave, or oblique).
    let consumed_f0 = status0 == ConsumptionStatus::Consumed;
    let consumed_f1 = status1 == ConsumptionStatus::Consumed;
    if !(consumed_f0 || consumed_f1) {
        return Err(FilletError::DegenerateEdge);
    }

    let (face_idx_consumed, face_idx_kept, adj_consumed, adj_kept, n_consumed, n_kept, c_kept_off) =
        if consumed_f0 {
            (f0_idx, f1_idx, adj0, adj1, n0, n1, c1_off)
        } else {
            (f1_idx, f0_idx, adj1, adj0, n1, n0, c0_off)
        };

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
        let p1_f = v_front.point() + c_kept_off;
        let p1_b = v_back.point() + c_kept_off;
        let vf = Vertex::new(p1_f);
        let vb = Vertex::new(p1_b);
        let (k_front_old, k_back_old) =
            if adj_kept.0.front().id() == v_front.id() || adj_kept.0.back().id() == v_front.id() {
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

    // Build exact rational circular-cylinder fillet surface and orient its
    // outward normal to agree with `n_consumed + n_kept`.
    let center_f = v_front.point() + q_offset;
    let center_b = v_back.point() + q_offset;
    let arc_radial_start = -n_consumed * offset_sign;
    let arc_radial_end = -n_kept * offset_sign;
    let arc_f = quarter_arc_cps(center_f, radius, arc_radial_start, arc_radial_end);
    let arc_b = quarter_arc_cps(center_b, radius, arc_radial_start, arc_radial_end);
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
                } else if consumed_f0
                    && consumed_f1
                    && (e.id() == adj_kept.0.id() || e.id() == adj_kept.1.id())
                {
                    // When both incident faces are consumed, `adj_consumed`
                    // already emits the single arc bridging `v_c0` and `v_c1`;
                    // drop the vanished `adj_kept` edge from the side face loop.
                    modified = true;
                } else if (e.front().id() == v_c0_f.id() && e.back().id() == v_c0_b.id())
                    || (e.front().id() == v_c0_b.id() && e.back().id() == v_c0_f.id())
                {
                    modified = true;
                    out.push(orient_edge_matching(&c0_edge, e.front().id()));
                } else if consumed_f0
                    && consumed_f1
                    && ((e.front().id() == v_c1_f.id() && e.back().id() == v_c1_b.id())
                        || (e.front().id() == v_c1_b.id() && e.back().id() == v_c1_f.id()))
                {
                    modified = true;
                    out.push(orient_edge_matching(&c1_edge, e.front().id()));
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
        || !shell_is_geometrically_consistent(&result)
    {
        *shell = original_shell;
        return Err(FilletError::GeometryFailed {
            context: "edge consumption produced non-closed or inconsistent shell",
        });
    }
    *shell = result;
    Ok(())
}

fn solve_linear3(rows: [Vector3; 3], rhs: [f64; 3]) -> Option<Vector3> {
    let det = rows[0].dot(rows[1].cross(rows[2]));
    if !det.is_finite() || det.abs() <= 1.0e-9 {
        return None;
    }
    let c0 = rows[1].cross(rows[2]);
    let c1 = rows[2].cross(rows[0]);
    let c2 = rows[0].cross(rows[1]);
    let sol = (c0 * rhs[0] + c1 * rhs[1] + c2 * rhs[2]) / det;
    (sol.x.is_finite() && sol.y.is_finite() && sol.z.is_finite()).then_some(sol)
}

fn in_plane_direction_from_adjacent(
    adj: &(Edge, Edge),
    v_front: VertexId,
    v_back: VertexId,
    edge_dir: Vector3,
    face_normal: Vector3,
) -> Result<Vector3> {
    let anchor = if adj.0.front().id() == v_front || adj.0.back().id() == v_front {
        v_front
    } else {
        v_back
    };
    let (f, b) = adj.0.ends();
    let (p_anchor, p_far) = if f.id() == anchor {
        (f.point(), b.point())
    } else {
        (b.point(), f.point())
    };
    let raw = p_far - p_anchor;
    let in_plane = raw - edge_dir * raw.dot(edge_dir) - face_normal * raw.dot(face_normal);
    let len = in_plane.magnitude();
    if !(len.is_finite() && len > TOLERANCE) {
        return Err(FilletError::DegenerateEdge);
    }
    Ok(in_plane / len)
}

fn adjacent_extent_along(
    adj: &(Edge, Edge),
    v_front: VertexId,
    v_back: VertexId,
    in_plane_dir: Vector3,
) -> f64 {
    let span = |edge: &Edge| -> f64 {
        let (f, b) = edge.ends();
        let (p_a, p_b) = if f.id() == v_front || f.id() == v_back {
            (f.point(), b.point())
        } else {
            (b.point(), f.point())
        };
        (p_b - p_a).dot(in_plane_dir)
    };
    span(&adj.0).min(span(&adj.1))
}

/// Attempts to swallow a tiny 4-sided planar strip face `f_tiny_idx` adjacent
/// to `edge_id` by building the exact rolling-ball cylinder directly between
/// `f_kept_idx` and the non-parallel planar face `f_third_idx` across the far
/// edge of `f_tiny_idx` (`round-swallowing-a-tiny-face`).
fn try_swallow_tiny_face(
    shell: &mut Shell,
    edge_id: EdgeId,
    f_tiny_idx: usize,
    f_kept_idx: usize,
    radius: f64,
    input_was_closed: bool,
) -> Result<bool> {
    let tiny_boundaries = shell[f_tiny_idx].boundaries();
    if tiny_boundaries.len() != 1 || tiny_boundaries[0].len() != 4 {
        return Ok(false);
    }
    let tiny_edges: Vec<Edge> = tiny_boundaries[0].edge_iter().cloned().collect();
    let Some(pos) = tiny_edges.iter().position(|e| e.id() == edge_id) else {
        return Ok(false);
    };
    let e_sel = &tiny_edges[pos];
    let e_far = &tiny_edges[(pos + 2) % 4];
    let e_side_a = &tiny_edges[(pos + 3) % 4];
    let e_side_b = &tiny_edges[(pos + 1) % 4];

    let (v_f, v_b) = e_sel.ends();
    let chord = v_b.point() - v_f.point();
    let edge_len = chord.magnitude();
    if !(edge_len.is_finite() && edge_len > TOLERANCE) {
        return Ok(false);
    }
    let edge_dir = chord / edge_len;

    let (vf_far_raw, vb_far_raw) = e_far.ends();
    let far_chord = vb_far_raw.point() - vf_far_raw.point();
    let far_len = far_chord.magnitude();
    if !(far_len.is_finite() && far_len > TOLERANCE) {
        return Ok(false);
    }
    // `e_far` must be parallel to `e_sel`.
    if (far_chord / far_len).dot(edge_dir).abs() < PARALLEL_NORMAL_COS {
        return Ok(false);
    }
    let (v_far_f, v_far_b) =
        if vf_far_raw.point().distance(v_f.point()) <= vb_far_raw.point().distance(v_f.point()) {
            (vf_far_raw.clone(), vb_far_raw.clone())
        } else {
            (vb_far_raw.clone(), vf_far_raw.clone())
        };

    let edge_face_map = build_edge_face_map(shell);
    let Some(far_faces) = edge_face_map.get(&e_far.id()) else {
        return Ok(false);
    };
    let Some(&f_third_idx) = far_faces.iter().find(|&&fi| fi != f_tiny_idx) else {
        return Ok(false);
    };
    if f_third_idx == f_kept_idx {
        return Ok(false);
    }

    let n_kept = sample_face_normal(&shell[f_kept_idx], v_f.point())?;
    let n_third = sample_face_normal(&shell[f_third_idx], v_far_f.point())?;
    // Parallel opposite faces (e.g. a box of height h < 2r) cannot be swallowed
    // by a single-edge rolling ball and must fail closed as `DegenerateEdge`.
    if n_kept.dot(n_third).abs() >= PARALLEL_NORMAL_COS {
        return Ok(false);
    }

    let adj_kept = adjacent_edge_pair(&shell[f_kept_idx], edge_id)?;
    let adj_third = adjacent_edge_pair(&shell[f_third_idx], e_far.id())?;
    let t_kept = in_plane_direction_from_adjacent(&adj_kept, v_f.id(), v_b.id(), edge_dir, n_kept)?;
    let t_third = in_plane_direction_from_adjacent(
        &adj_third,
        v_far_f.id(),
        v_far_b.id(),
        edge_dir,
        n_third,
    )?;

    let is_concave = t_kept.dot(n_third) > 0.0;
    let offset_sign = if is_concave { 1.0 } else { -1.0 };

    // Intersect planes `(v_f, n_kept)` and `(v_far_f, n_third)` in the cross-section
    // through `v_f` to find the rolling-ball axis center `c_f`.
    let d_kept = n_kept.dot(v_f.point().to_vec()) + offset_sign * radius;
    let d_third = n_third.dot(v_far_f.point().to_vec()) + offset_sign * radius;
    let d_axial = edge_dir.dot(v_f.point().to_vec());
    let Some(c_f_vec) = solve_linear3([n_kept, n_third, edge_dir], [d_kept, d_third, d_axial])
    else {
        return Ok(false);
    };
    let c_f = Point3::from_vec(c_f_vec);
    let c_b = c_f + edge_dir * edge_len;

    let p_kept_f = c_f - n_kept * (offset_sign * radius);
    let p_kept_b = c_b - n_kept * (offset_sign * radius);
    let p_third_f = c_f - n_third * (offset_sign * radius);
    let p_third_b = c_b - n_third * (offset_sign * radius);

    // Ensure both contact lines lie strictly inside `f_kept` and `f_third`,
    // strictly past `e_sel` and `e_far` (so `f_tiny` is genuinely swallowed).
    let dist_kept = (p_kept_f - v_f.point()).dot(t_kept);
    let dist_third = (p_third_f - v_far_f.point()).dot(t_third);
    let max_kept = adjacent_extent_along(&adj_kept, v_f.id(), v_b.id(), t_kept);
    let max_third = adjacent_extent_along(&adj_third, v_far_f.id(), v_far_b.id(), t_third);
    if dist_kept <= TOLERANCE
        || dist_kept >= max_kept - TOLERANCE
        || dist_third <= TOLERANCE
        || dist_third >= max_third - TOLERANCE
    {
        return Ok(false);
    }

    let vk_f = Vertex::new(p_kept_f);
    let vk_b = Vertex::new(p_kept_b);
    let vt_f = Vertex::new(p_third_f);
    let vt_b = Vertex::new(p_third_b);

    let (k_front_old, k_back_old) =
        if adj_kept.0.front().id() == v_f.id() || adj_kept.0.back().id() == v_f.id() {
            (&adj_kept.0, &adj_kept.1)
        } else {
            (&adj_kept.1, &adj_kept.0)
        };
    let (t_front_old, t_back_old) =
        if adj_third.0.front().id() == v_far_f.id() || adj_third.0.back().id() == v_far_f.id() {
            (&adj_third.0, &adj_third.1)
        } else {
            (&adj_third.1, &adj_third.0)
        };

    let new_k_front = trim_edge_replacing_vertex(k_front_old, v_f.id(), &vk_f)?;
    let new_k_back = trim_edge_replacing_vertex(k_back_old, v_b.id(), &vk_b)?;
    let new_t_front = trim_edge_replacing_vertex(t_front_old, v_far_f.id(), &vt_f)?;
    let new_t_back = trim_edge_replacing_vertex(t_back_old, v_far_b.id(), &vt_b)?;

    let arc_radial_k = -n_kept * offset_sign;
    let arc_radial_t = -n_third * offset_sign;
    let arc_f_cps = quarter_arc_cps(c_f, radius, arc_radial_k, arc_radial_t);
    let arc_b_cps = quarter_arc_cps(c_b, radius, arc_radial_k, arc_radial_t);
    let mut fillet_surf = NurbsSurface::new(BsplineSurface::new(
        (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
        vec![arc_f_cps.clone(), arc_b_cps.clone()],
    ));

    let rail_k = consistent_edge(
        &vk_f,
        &vk_b,
        Curve::NurbsCurve(line_curve(vk_f.point(), vk_b.point())),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "swallow tiny face kept rail",
    })?;
    let rail_t = consistent_edge(
        &vt_f,
        &vt_b,
        Curve::NurbsCurve(line_curve(vt_f.point(), vt_b.point())),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "swallow tiny face third rail",
    })?;
    let end_f = consistent_edge(
        &vk_f,
        &vt_f,
        Curve::NurbsCurve(NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(2),
            arc_f_cps,
        ))),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "swallow tiny face front arc",
    })?;
    let end_b = consistent_edge(
        &vk_b,
        &vt_b,
        Curve::NurbsCurve(NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(2),
            arc_b_cps,
        ))),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "swallow tiny face back arc",
    })?;

    let outward_hint = n_kept + n_third;
    let fillet_wire = if fillet_surf.normal(0.5, 0.5).dot(outward_hint) >= 0.0 {
        Wire::from(vec![
            rail_k.clone(),
            end_b.clone(),
            rail_t.inverse(),
            end_f.inverse(),
        ])
    } else {
        fillet_surf.invert();
        Wire::from(vec![
            end_f.clone(),
            rail_t.clone(),
            end_b.inverse(),
            rail_k.inverse(),
        ])
    };
    let fillet_face =
        Face::try_new(vec![fillet_wire], fillet_surf).map_err(|_| FilletError::GeometryFailed {
            context: "build swallow tiny face fillet",
        })?;

    let side_a_id = e_side_a.id();
    let side_b_id = e_side_b.id();
    let is_side_a_front = e_side_a.front().id() == v_f.id() || e_side_a.back().id() == v_f.id();

    let mut new_faces: Vec<Face> = Vec::with_capacity(shell.len());
    for (idx, face) in shell.iter().enumerate() {
        if idx == f_tiny_idx {
            continue;
        }
        let mut new_wires: Vec<Wire> = Vec::new();
        for boundary in face.boundaries() {
            let orig: Vec<Edge> = boundary.edge_iter().cloned().collect();
            let mut out: Vec<Edge> = Vec::with_capacity(orig.len());
            for e in &orig {
                if e.id() == edge_id {
                    let start = if e.front().id() == v_f.id() {
                        vk_f.id()
                    } else {
                        vk_b.id()
                    };
                    out.push(orient_edge_matching(&rail_k, start));
                } else if e.id() == e_far.id() {
                    let start = if e.front().id() == v_far_f.id() {
                        vt_f.id()
                    } else {
                        vt_b.id()
                    };
                    out.push(orient_edge_matching(&rail_t, start));
                } else if e.id() == side_a_id || e.id() == side_b_id {
                    let is_front = (e.id() == side_a_id) == is_side_a_front;
                    let arc = if is_front { &end_f } else { &end_b };
                    let start = if e.front().id() == v_f.id() || e.front().id() == v_b.id() {
                        if is_front { vk_f.id() } else { vk_b.id() }
                    } else if is_front {
                        vt_f.id()
                    } else {
                        vt_b.id()
                    };
                    out.push(orient_edge_matching(arc, start));
                } else if e.id() == k_front_old.id() {
                    let start = if e.front().id() == v_f.id() {
                        vk_f.id()
                    } else {
                        e.front().id()
                    };
                    out.push(orient_edge_matching(&new_k_front, start));
                } else if e.id() == k_back_old.id() {
                    let start = if e.front().id() == v_b.id() {
                        vk_b.id()
                    } else {
                        e.front().id()
                    };
                    out.push(orient_edge_matching(&new_k_back, start));
                } else if e.id() == t_front_old.id() {
                    let start = if e.front().id() == v_far_f.id() {
                        vt_f.id()
                    } else {
                        e.front().id()
                    };
                    out.push(orient_edge_matching(&new_t_front, start));
                } else if e.id() == t_back_old.id() {
                    let start = if e.front().id() == v_far_b.id() {
                        vt_b.id()
                    } else {
                        e.front().id()
                    };
                    out.push(orient_edge_matching(&new_t_back, start));
                } else {
                    out.push(e.clone());
                }
            }
            new_wires.push(Wire::from(out));
        }
        let updated = Face::try_new(new_wires, face.oriented_surface()).map_err(|_| {
            FilletError::GeometryFailed {
                context: "rebuild face after swallowing tiny face",
            }
        })?;
        new_faces.push(updated);
    }
    new_faces.push(fillet_face);

    let candidate: Shell = new_faces.into();
    if (input_was_closed && candidate.shell_condition() != ShellCondition::Closed)
        || !shell_is_geometrically_consistent(&candidate)
    {
        return Ok(false);
    }
    *shell = candidate;
    Ok(true)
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
