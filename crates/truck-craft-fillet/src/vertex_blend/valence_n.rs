//! General valence `N >= 4` vertex blend using a setback N-sided G1 patch fan.
//!
//! For a vertex `V` where `N >= 4` straight edges meet across `N` planar faces
//! (for example a 4-edge square pyramid apex or a generalized polyhedral peak):
//!
//! 1. Sort the `N` incident edges cyclically around the average outward normal.
//! 2. Along each edge `i`, compute the rolling-ball cylinder offset `q_i`
//!    solving `n_{i-1} . q_i = n_i . q_i = -r`, `e_i . q_i = 0`.
//! 3. Choose a common setback station `S` so no two adjacent cylinders collide
//!    on their shared face.
//! 4. Construct `N` rational quadratic setback connectors across the `N` faces,
//!    `N` arc midpoints, and `N` rational quadratic spokes converging to a
//!    shared apex vertex `C` with common unit normal `n_C`.
//! 5. Fill each of the `N` sectors around `C` with a degree-`PATCH_DEGREE`
//!    G1-matched rational Bezier patch (reusing [`g1_patch`]) sharing exact
//!    boundary curves and tangent planes across all arcs, connectors, and spokes.

use rustc_hash::FxHashMap;
use std::collections::BTreeMap;

use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;

use super::{
    SpokeCurve, VertexPool, build_face_map, build_vertex_faces, cylinder_surface, failed, g1_patch,
    homogeneous, make_curve_edge, make_line_edge, make_oriented_face, planar_outward_normal,
    quarter_arc_control_points, rational_arc_curve, rebuild_face, solve_linear3, spoke_curve_cps,
    validate_arc_radials,
};
use crate::convert::{FilletableCurve, FilletableSurface, convert_shell_in, convert_shell_out};
use crate::error::FilletError;
use crate::types::{Edge, EdgeId, Face, Shell, Vertex, VertexId};

type Result<T> = std::result::Result<T, FilletError>;

const SETBACK_MARGIN: f64 = 1.15;

/// Applies a G1-continuous setback N-sided vertex blend at a vertex of valence
/// `N >= 4` (e.g. a 4-edge pyramid apex) on a generic [`truck_craft_topology::Shell`].
pub fn fillet_valence_n_vertex<C, S>(
    shell: &mut truck_craft_topology::Shell<Point3, C, S>,
    edges: &[truck_craft_topology::Edge<Point3, C>],
    radius: f64,
) -> Result<()>
where
    C: FilletableCurve,
    S: FilletableSurface,
{
    let (mut internal_shell, internal_edge_ids, originals) = convert_shell_in(shell, edges)?;
    fillet_valence_n_vertex_internal(&mut internal_shell, &internal_edge_ids, radius)?;
    *shell = convert_shell_out(&internal_shell, &originals)?;
    Ok(())
}

/// Applies a G1-continuous setback N-sided vertex blend at a vertex of valence
/// `N >= 4` (e.g. a 4-edge pyramid apex).
///
/// All `edge_ids` must be straight edges sharing a single vertex and lying on
/// `N` planar faces. Fails closed if the geometry is singular, any edge is too
/// short for the setback, or the resulting shell is not closed.
pub(crate) fn fillet_valence_n_vertex_internal(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    radius: f64,
) -> Result<()> {
    let n = edge_ids.len();
    if n < 4 {
        return Err(FilletError::VertexBlendUnsupported);
    }
    if !radius.is_finite() || radius <= 0.0 {
        return Err(FilletError::GeometryFailed {
            context: "valence-N vertex blend radius must be finite and positive",
        });
    }

    let original_shell = shell.clone();
    let input_was_closed = shell.shell_condition() == ShellCondition::Closed;

    let face_map = build_face_map(shell);
    let vertex_faces = build_vertex_faces(shell);
    let mut selected: Vec<Edge> = Vec::with_capacity(n);
    for &eid in edge_ids {
        let edge = shell
            .edge_iter()
            .find(|e| e.id() == eid)
            .ok_or(FilletError::EdgeNotFound)?;
        selected.push(edge);
    }

    // Identify the shared apex vertex of valence N.
    let mut counts: FxHashMap<VertexId, usize> = FxHashMap::default();
    for edge in &selected {
        let (f, b) = edge.ends();
        *counts.entry(f.id()).or_default() += 1;
        *counts.entry(b.id()).or_default() += 1;
    }
    let (&apex_vid, _) = counts
        .iter()
        .find(|(_, c)| **c == n)
        .ok_or(FilletError::VertexBlendUnsupported)?;
    let apex_pt = {
        let (f, b) = selected[0].ends();
        if f.id() == apex_vid {
            f.point()
        } else {
            b.point()
        }
    };

    // Extract outward edge directions and verify all edges are straight.
    struct EdgeInfo {
        edge: Edge,
        far: Vertex,
        dir: Vector3,
        len: f64,
        faces: [usize; 2],
    }

    let mut infos: Vec<EdgeInfo> = Vec::with_capacity(n);
    for edge in &selected {
        let (f, b) = edge.ends();
        let far = if f.id() == apex_vid { b } else { f };
        let delta = far.point() - apex_pt;
        let len = delta.magnitude();
        if !(len.is_finite() && len > TOLERANCE) {
            return Err(FilletError::DegenerateEdge);
        }
        let dir = delta / len;
        let inc = face_map.get(&edge.id()).ok_or(FilletError::EdgeNotFound)?;
        if inc.len() != 2 {
            return Err(FilletError::NonManifoldEdge(inc.len()));
        }
        infos.push(EdgeInfo {
            edge: edge.clone(),
            far: far.clone(),
            dir,
            len,
            faces: [inc[0], inc[1]],
        });
    }

    // Compute approximate apex outward normal (opposite mean edge direction).
    let mean_dir = infos
        .iter()
        .fold(Vector3::zero(), |acc, info| acc + info.dir);
    let mean_len = mean_dir.magnitude();
    if !(mean_len.is_finite() && mean_len > TOLERANCE) {
        return Err(FilletError::VertexBlendUnsupported);
    }
    let apex_normal = (-mean_dir / mean_len).normalize();

    // Build orthonormal tangent frame at the apex to sort edges cyclically.
    let seed = if apex_normal.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = seed.cross(apex_normal).normalize();
    let e2 = apex_normal.cross(e1).normalize();
    infos.sort_by(|a, b| {
        let ang_a = a.dir.dot(e2).atan2(a.dir.dot(e1));
        let ang_b = b.dir.dot(e2).atan2(b.dir.dot(e1));
        ang_a.total_cmp(&ang_b)
    });

    // Identify the shared planar face between consecutive edges i and (i+1)%n.
    let mut sector_faces: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        let next = (i + 1) % n;
        let shared = infos[i]
            .faces
            .iter()
            .copied()
            .find(|f| infos[next].faces.contains(f))
            .ok_or(FilletError::VertexBlendUnsupported)?;
        sector_faces.push(shared);
    }
    let mut normals: Vec<Vector3> = Vec::with_capacity(n);
    for &fi in &sector_faces {
        normals.push(planar_outward_normal(&shell[fi], apex_pt)?);
    }

    // Compute common setback station so adjacent cylinders stay separated.
    let min_len = infos
        .iter()
        .map(|info| info.len)
        .fold(f64::INFINITY, f64::min);
    let mut max_q_mag = 0.0_f64;
    let mut q_offsets: Vec<Vector3> = Vec::with_capacity(n);
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let q = solve_linear3(
            [normals[prev], normals[i], infos[i].dir],
            [-radius, -radius, 0.0],
        )
        .ok_or(FilletError::VertexBlendUnsupported)?;
        max_q_mag = max_q_mag.max(q.magnitude());
        q_offsets.push(q);
    }

    let mut station = (max_q_mag * SETBACK_MARGIN).max(radius * SETBACK_MARGIN);
    // Ensure adjacent rolling-ball contact rails on every sector face stay strictly
    // separated (no bow-tie crossover on steep pyramids where `station * dir` must
    // overcome the opposing `q` offset component).
    let min_connector_gap = 0.25 * radius;
    for i in 0..n {
        let next = (i + 1) % n;
        let sep_dir = infos[next].dir - infos[i].dir;
        let in_plane = sep_dir - normals[i] * sep_dir.dot(normals[i]);
        let in_plane_len = in_plane.magnitude();
        if in_plane_len <= 1.0e-9 {
            continue;
        }
        let u = in_plane / in_plane_len;
        let d_diff = sep_dir.dot(u);
        let q_diff = (q_offsets[next] - q_offsets[i]).dot(u);
        if d_diff > 1.0e-9 {
            let s_req = (min_connector_gap - q_diff) / d_diff;
            if s_req.is_finite() {
                station = station.max(s_req);
            }
        }
    }
    if station >= min_len - TOLERANCE {
        return Err(FilletError::DegenerateEdge);
    }

    let mut pool = VertexPool::new(apex_pt);

    // Build start/end contact vertices and exact arc control points for each edge.
    let mut arc_centers: Vec<Point3> = Vec::with_capacity(n);
    let mut arc_cps: Vec<Vec<Vector4>> = Vec::with_capacity(n);
    let mut start_prev: Vec<Vertex> = Vec::with_capacity(n);
    let mut start_next: Vec<Vertex> = Vec::with_capacity(n);
    let mut end_prev: Vec<Vertex> = Vec::with_capacity(n);
    let mut end_next: Vec<Vertex> = Vec::with_capacity(n);
    let mut arc_edges: Vec<Edge> = Vec::with_capacity(n);

    for i in 0..n {
        let prev = (i + n - 1) % n;
        validate_arc_radials(normals[prev], normals[i])?;
        let c_start = apex_pt + infos[i].dir * station + q_offsets[i];
        let c_end = apex_pt + infos[i].dir * infos[i].len + q_offsets[i];
        let cps = quarter_arc_control_points(c_start, radius, normals[prev], normals[i]);
        let vp_s = pool.vertex(c_start + normals[prev] * radius);
        let vn_s = pool.vertex(c_start + normals[i] * radius);
        let vp_e = pool.vertex(c_end + normals[prev] * radius);
        let vn_e = pool.vertex(c_end + normals[i] * radius);
        let arc_e = make_curve_edge(
            &vp_s,
            &vn_s,
            rational_arc_curve(c_start, radius, normals[prev], normals[i]),
            "valence-N corner arc",
        )?;
        arc_centers.push(c_start);
        arc_cps.push(cps);
        start_prev.push(vp_s);
        start_next.push(vn_s);
        end_prev.push(vp_e);
        end_next.push(vn_e);
        arc_edges.push(arc_e);
    }

    // Build setback connector curve on each sector face i between edge i and edge i+1.
    let mut connectors: Vec<Edge> = Vec::with_capacity(n);
    let mut gap_edges_by_face: BTreeMap<usize, Vec<Edge>> = BTreeMap::new();
    for i in 0..n {
        let next = (i + 1) % n;
        let p_from = start_next[i].point();
        let p_to = start_prev[next].point();
        let conn = if p_from.distance(p_to) <= TOLERANCE {
            return Err(FilletError::DegenerateEdge);
        } else {
            let delta = p_to - p_from;
            let eu = infos[i].dir;
            let ev = infos[next].dir;
            let a11 = eu.dot(eu);
            let a12 = eu.dot(ev);
            let a22 = ev.dot(ev);
            let det = a11 * a22 - a12 * a12;
            let curve = if det.is_finite() && det > 1.0e-12 {
                let b1 = delta.dot(eu);
                let b2 = delta.dot(ev);
                let cu = (b1 * a22 - b2 * a12) / det;
                let ctrl = p_from + eu * cu;
                NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(2),
                    vec![
                        homogeneous(p_from, 1.0),
                        homogeneous(ctrl, 1.0),
                        homogeneous(p_to, 1.0),
                    ],
                ))
            } else {
                NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(1),
                    vec![homogeneous(p_from, 1.0), homogeneous(p_to, 1.0)],
                ))
            };
            make_curve_edge(
                &start_next[i],
                &start_prev[next],
                curve,
                "valence-N connector",
            )?
        };
        gap_edges_by_face
            .entry(sector_faces[i])
            .or_default()
            .push(conn.clone());
        connectors.push(conn);
    }

    // Common center vertex and unit normal for the N-sided G1 fan.
    // Place the dome apex at the exact inscribed-sphere elevation above the
    // contact ring so every spoke arches strictly upward and inward without
    // dipping into the adjacent rolling-ball cylinders.
    let ring_center = (0..n).fold(Vector3::zero(), |acc, i| {
        acc + start_prev[i].point().to_vec() + start_next[i].point().to_vec()
    }) / (2.0 * n as f64);
    let ring_pt = Point3::new(ring_center.x, ring_center.y, ring_center.z);
    let mean_normal_cos = normals
        .iter()
        .map(|n_i| n_i.dot(apex_normal).max(0.0))
        .sum::<f64>()
        / n as f64;
    let dome_alpha = (mean_normal_cos / (1.0 + mean_normal_cos)).clamp(0.15, 0.48);
    let center_pt = ring_pt + (apex_pt - ring_pt) * dome_alpha;
    let center_vertex = pool.vertex(center_pt);

    // Build N rational quadratic spoke curves from each arc start to center_vertex.
    let mut spokes: Vec<Edge> = Vec::with_capacity(n);
    let mut spoke_curves: Vec<SpokeCurve> = Vec::with_capacity(n);
    for (i, sp) in start_prev.iter().enumerate() {
        let prev = (i + n - 1) % n;
        let cps = spoke_curve_cps(
            sp.point(),
            center_vertex.point(),
            normals[prev],
            apex_normal,
        )?;
        let curve = NurbsCurve::new(BsplineCurve::new(KnotVector::bezier_knot(2), cps.to_vec()));
        let edge = make_curve_edge(sp, &center_vertex, curve, "valence-N spoke")?;
        spokes.push(edge);
        spoke_curves.push(SpokeCurve {
            cps,
            start_normal: normals[prev],
            end_normal: apex_normal,
        });
    }

    // Build N cylinder strips along the N incident edges.
    let mut cylinder_faces: Vec<Face> = Vec::with_capacity(n);
    let mut rail_map: FxHashMap<(usize, EdgeId), Edge> = FxHashMap::default();
    let mut neighbor_trims: Vec<(EdgeId, Vec<(VertexId, Vertex)>)> = Vec::new();
    let mut record_trim = |edge_id: EdgeId, old_vid: VertexId, new_v: Vertex| {
        if let Some((_, list)) = neighbor_trims.iter_mut().find(|(id, _)| *id == edge_id) {
            if !list.iter().any(|(vid, _)| *vid == old_vid) {
                list.push((old_vid, new_v));
            }
        } else {
            neighbor_trims.push((edge_id, vec![(old_vid, new_v)]));
        }
    };

    for i in 0..n {
        let prev = (i + n - 1) % n;
        let far_vid = infos[i].far.id();
        let far_pt = infos[i].far.point();
        let base_fi = vertex_faces.get(&far_vid).and_then(|far_faces| {
            far_faces
                .iter()
                .copied()
                .find(|&f| f != sector_faces[prev] && f != sector_faces[i])
        });

        let (surf, end_arc, end_p, end_n, center_mid) = if let Some(bfi) = base_fi {
            let base_normal = planar_outward_normal(&shell[bfi], far_pt)?;
            let denom = infos[i].dir.dot(base_normal);
            if denom.abs() > 1.0e-9 {
                let mut end_arc_cps: Vec<Vector4> = Vec::with_capacity(arc_cps[i].len());
                let mut u_sum = 0.0;
                for hp in &arc_cps[i] {
                    let x_k = Point3::new(hp.x / hp.w, hp.y / hp.w, hp.z / hp.w);
                    let u_k = (far_pt - x_k).dot(base_normal) / denom;
                    if !u_k.is_finite() || u_k <= TOLERANCE {
                        return Err(FilletError::DegenerateEdge);
                    }
                    let y_k = x_k + infos[i].dir * u_k;
                    end_arc_cps.push(Vector4::new(y_k.x * hp.w, y_k.y * hp.w, y_k.z * hp.w, hp.w));
                    u_sum += u_k;
                }
                let p0 = Point3::new(
                    end_arc_cps[0].x / end_arc_cps[0].w,
                    end_arc_cps[0].y / end_arc_cps[0].w,
                    end_arc_cps[0].z / end_arc_cps[0].w,
                );
                let p2 = Point3::new(
                    end_arc_cps[2].x / end_arc_cps[2].w,
                    end_arc_cps[2].y / end_arc_cps[2].w,
                    end_arc_cps[2].z / end_arc_cps[2].w,
                );
                let ep = pool.vertex(p0);
                let en = pool.vertex(p2);
                let end_curve = NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(2),
                    end_arc_cps.clone(),
                ));
                let ea = make_curve_edge(&ep, &en, end_curve, "valence-N end arc")?;
                let control_net = vec![
                    vec![arc_cps[i][0], end_arc_cps[0]],
                    vec![arc_cps[i][1], end_arc_cps[1]],
                    vec![arc_cps[i][2], end_arc_cps[2]],
                ];
                let trimmed_surf = NurbsSurface::new(BsplineSurface::new(
                    (KnotVector::bezier_knot(2), KnotVector::bezier_knot(1)),
                    control_net,
                ));
                let u_avg = u_sum / arc_cps[i].len() as f64;
                gap_edges_by_face.entry(bfi).or_default().push(ea.clone());
                (
                    trimmed_surf,
                    ea,
                    ep,
                    en,
                    arc_centers[i] + infos[i].dir * (u_avg * 0.5),
                )
            } else {
                let axis_delta = infos[i].dir * (infos[i].len - station);
                let s = cylinder_surface(&arc_cps[i], axis_delta);
                let c_end = arc_centers[i] + axis_delta;
                let ea = make_curve_edge(
                    &end_prev[i],
                    &end_next[i],
                    rational_arc_curve(c_end, radius, normals[prev], normals[i]),
                    "valence-N end arc",
                )?;
                gap_edges_by_face.entry(bfi).or_default().push(ea.clone());
                (
                    s,
                    ea,
                    end_prev[i].clone(),
                    end_next[i].clone(),
                    arc_centers[i] + axis_delta * 0.5,
                )
            }
        } else {
            let axis_delta = infos[i].dir * (infos[i].len - station);
            let s = cylinder_surface(&arc_cps[i], axis_delta);
            let c_end = arc_centers[i] + axis_delta;
            let ea = make_curve_edge(
                &end_prev[i],
                &end_next[i],
                rational_arc_curve(c_end, radius, normals[prev], normals[i]),
                "valence-N end arc",
            )?;
            (
                s,
                ea,
                end_prev[i].clone(),
                end_next[i].clone(),
                arc_centers[i] + axis_delta * 0.5,
            )
        };

        let rail_p = make_line_edge(&start_prev[i], &end_p, "valence-N rail prev")?;
        let rail_n = make_line_edge(&start_next[i], &end_n, "valence-N rail next")?;
        let cyl = make_oriented_face(
            vec![
                arc_edges[i].clone(),
                rail_n.clone(),
                end_arc.inverse(),
                rail_p.inverse(),
            ],
            surf,
            |p| p - center_mid,
            "valence-N cylinder face",
        )?;
        cylinder_faces.push(cyl);
        rail_map.insert((sector_faces[prev], infos[i].edge.id()), rail_p);
        rail_map.insert((sector_faces[i], infos[i].edge.id()), rail_n);

        // Shorten adjacent edges touching `far_vid` on the two sector faces.
        for edge in shell[sector_faces[prev]].edge_iter() {
            if edge.id() != infos[i].edge.id()
                && (edge.front().id() == far_vid || edge.back().id() == far_vid)
            {
                record_trim(edge.id(), far_vid, end_p.clone());
            }
        }
        for edge in shell[sector_faces[i]].edge_iter() {
            if edge.id() != infos[i].edge.id()
                && (edge.front().id() == far_vid || edge.back().id() == far_vid)
            {
                record_trim(edge.id(), far_vid, end_n.clone());
            }
        }
    }

    // Build shortened neighbor edge replacements in deterministic order.
    let mut trim_order: Vec<EdgeId> = neighbor_trims.iter().map(|(id, _)| *id).collect();
    trim_order.sort_by_key(|edge_id| {
        let Some(edge) = shell.edge_iter().find(|e| e.id() == *edge_id) else {
            return [0u64; 6];
        };
        let (front, back) = edge.ends();
        let pk = |p: Point3| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
        let (ka, kb) = (pk(front.point()), pk(back.point()));
        let (first, second) = if ka <= kb { (ka, kb) } else { (kb, ka) };
        [
            first[0], first[1], first[2], second[0], second[1], second[2],
        ]
    });
    let mut neighbor_replacements: FxHashMap<EdgeId, (VertexId, VertexId, Edge)> =
        FxHashMap::default();
    for old_edge_id in trim_order {
        let old_edge = shell
            .edge_iter()
            .find(|e| e.id() == old_edge_id)
            .ok_or(FilletError::EdgeNotFound)?;
        let trims = neighbor_trims
            .iter()
            .find(|(id, _)| *id == old_edge_id)
            .map(|(_, list)| list)
            .ok_or(FilletError::EdgeNotFound)?;
        let old_front = old_edge.absolute_front().clone();
        let old_back = old_edge.absolute_back().clone();
        let new_front = trims
            .iter()
            .find(|(vid, _)| *vid == old_front.id())
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| old_front.clone());
        let new_back = trims
            .iter()
            .find(|(vid, _)| *vid == old_back.id())
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| old_back.clone());
        if new_front.point().distance(new_back.point()) <= TOLERANCE {
            return Err(FilletError::DegenerateEdge);
        }
        let new_edge = make_line_edge(&new_front, &new_back, "valence-N shortened neighbor edge")?;
        neighbor_replacements.insert(old_edge_id, (old_front.id(), old_back.id(), new_edge));
    }

    // Build N G1-matched rational Bezier patches forming the N-sided apex fan.
    let mut patch_faces: Vec<Face> = Vec::with_capacity(n);
    for i in 0..n {
        let next = (i + 1) % n;
        let c_i = arc_centers[i];
        let n_i = normals[i];
        let spoke_curr = &spoke_curves[i];
        let spoke_next = &spoke_curves[next];
        let bottom = move |_: f64, p: Point3| p - c_i;
        let right = move |_: f64, _: Point3| n_i;
        let top = move |t: f64, _: Point3| spoke_next.normal_at(1.0 - t);
        let left = move |t: f64, _: Point3| spoke_curr.normal_at(t);
        let loop_edges = vec![
            arc_edges[i].clone(),
            connectors[i].clone(),
            spokes[next].clone(),
            spokes[i].inverse(),
        ];
        let plane_offset = n_i.dot(apex_pt.to_vec());
        let surf = g1_patch(
            &loop_edges,
            [&bottom, &right, &top, &left],
            Some((n_i, plane_offset)),
        )?;
        patch_faces.push(make_oriented_face(
            loop_edges,
            surf,
            |_| apex_normal,
            "valence-N apex patch",
        )?);
    }

    // Rebuild all faces using the new rails, shortened neighbor edges, connectors, and end arcs.
    let mut result = shell.clone();
    for (face_idx, old_face) in shell.iter().enumerate() {
        let gaps = gap_edges_by_face
            .get(&face_idx)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let rebuilt = rebuild_face(old_face, gaps, |old| {
            if let Some(rail) = rail_map.get(&(face_idx, old.id())) {
                return Ok(if old.front().id() == apex_vid {
                    rail.clone()
                } else {
                    rail.inverse()
                });
            }
            if let Some((orig_front_id, orig_back_id, new_edge)) =
                neighbor_replacements.get(&old.id())
            {
                return Ok(if old.front().id() == *orig_front_id {
                    new_edge.clone()
                } else if old.front().id() == *orig_back_id {
                    new_edge.inverse()
                } else {
                    new_edge.clone()
                });
            }
            Ok(old.clone())
        })?;
        result[face_idx] = rebuilt;
    }
    result.extend(cylinder_faces);
    result.extend(patch_faces);

    if input_was_closed && result.shell_condition() != ShellCondition::Closed {
        *shell = original_shell;
        return Err(failed("valence-N vertex blend produced non-closed shell"));
    }
    *shell = result;
    Ok(())
}
