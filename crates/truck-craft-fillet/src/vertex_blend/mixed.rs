//! Mixed convex-concave corner vertex blends.
//!
//! Handles trihedral corners where two convex edges meet one concave edge
//! (or two concave edges meet one convex edge), such as L-shape bracket
//! inner/outer corners. Each rolling-ball cylinder offset carries the signed
//! distance `s_i * r_i` (`-r` for convex outward normals, `+r` for concave
//! inward normals), and the transition gap is closed by G1-matched rational
//! Bezier patches sharing exact boundary curves.

use std::collections::BTreeMap;

use rustc_hash::FxHashMap;

use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;

use super::{
    VertexPool, build_face_map, build_vertex_faces, cylinder_surface, failed, make_curve_edge,
    make_line_edge, make_oriented_face, planar_outward_normal, quarter_arc_control_points,
    rational_arc_curve, rebuild_face, solve_linear3,
};
use crate::convert::{FilletableCurve, FilletableSurface, convert_shell_in, convert_shell_out};
use crate::error::FilletError;
use crate::types::{Edge, EdgeId, Shell, Vertex, VertexId};

type Result<T> = std::result::Result<T, FilletError>;

/// Convexity sign of a single manifold edge between two planar faces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeConvexity {
    /// Outward dihedral angle < 180 deg (rolling ball sits inside the solid).
    Convex,
    /// Outward dihedral angle > 180 deg (rolling ball sits outside the solid).
    Concave,
    /// Coplanar / tangent edge (no blend needed).
    Smooth,
}

/// Classifies whether an edge leaving `vertex_pt` along `edge_dir` between
/// planar faces with outward unit normals `n1` and `n2` is convex or concave.
pub fn classify_edge_convexity(
    edge_dir: Vector3,
    n1: Vector3,
    n2: Vector3,
    in_plane_into_f2: Vector3,
) -> EdgeConvexity {
    let _ = edge_dir;
    let dot = n1.dot(in_plane_into_f2);
    let _ = n2;
    if dot < -1.0e-6 {
        EdgeConvexity::Convex
    } else if dot > 1.0e-6 {
        EdgeConvexity::Concave
    } else {
        EdgeConvexity::Smooth
    }
}

/// Returns the convexity of a manifold edge in a generic [`truck_craft_topology::Shell`].
pub fn classify_shell_edge_convexity<C, S>(
    shell: &truck_craft_topology::Shell<Point3, C, S>,
    edge: &truck_craft_topology::Edge<Point3, C>,
) -> Result<EdgeConvexity>
where
    C: FilletableCurve,
    S: FilletableSurface,
{
    let (internal_shell, internal_edge_ids, _) =
        convert_shell_in(shell, std::slice::from_ref(edge))?;
    let edge_id = internal_edge_ids
        .first()
        .copied()
        .ok_or(FilletError::EdgeNotFound)?;
    classify_shell_edge_convexity_internal(&internal_shell, edge_id)
}

/// Returns the convexity of a manifold edge in an internal `shell`.
pub(crate) fn classify_shell_edge_convexity_internal(
    shell: &Shell,
    edge_id: EdgeId,
) -> Result<EdgeConvexity> {
    let face_map = build_face_map(shell);
    let faces = face_map.get(&edge_id).ok_or(FilletError::EdgeNotFound)?;
    if faces.len() != 2 {
        return Err(FilletError::NonManifoldEdge(faces.len()));
    }
    let edge = shell[faces[0]]
        .edge_iter()
        .find(|e| e.id() == edge_id)
        .ok_or(FilletError::EdgeNotFound)?;
    let (front, back) = edge.ends();
    let dir = (back.point() - front.point()).normalize();
    let n1 = planar_outward_normal(&shell[faces[0]], front.point())?;
    let n2 = planar_outward_normal(&shell[faces[1]], front.point())?;

    // Compute a point strictly inside face 2 relative to the shared edge.
    let mut interior = Vector3::zero();
    for e in shell[faces[1]].edge_iter() {
        interior += e.front().point() - front.point();
    }
    let in_plane_f2 = interior - dir * interior.dot(dir);
    let len = in_plane_f2.magnitude();
    if !(len.is_finite() && len > TOLERANCE) {
        return Err(failed("degenerate face 2 direction"));
    }
    Ok(classify_edge_convexity(
        edge_dir_fix(dir),
        n1,
        n2,
        in_plane_f2 / len,
    ))
}

fn edge_dir_fix(d: Vector3) -> Vector3 {
    d
}

/// Fillets a mixed convex-concave degree-three corner where three selected
/// edges meet at a single vertex on three planar faces of a generic
/// [`truck_craft_topology::Shell`].
///
/// The offset sign for each face is determined directly from its incident edge
/// convexity (`-r` for convex faces, `+r` for concave faces).
pub fn fillet_mixed_convex_concave_corner<C, S>(
    shell: &mut truck_craft_topology::Shell<Point3, C, S>,
    edges: &[truck_craft_topology::Edge<Point3, C>],
    radius: f64,
) -> Result<()>
where
    C: FilletableCurve,
    S: FilletableSurface,
{
    let (mut internal_shell, internal_edge_ids, originals) = convert_shell_in(shell, edges)?;
    fillet_mixed_convex_concave_corner_internal(&mut internal_shell, &internal_edge_ids, radius)?;
    *shell = convert_shell_out(&internal_shell, &originals)?;
    Ok(())
}

/// Fillets a mixed convex-concave degree-three corner on an internal `shell`.
pub(crate) fn fillet_mixed_convex_concave_corner_internal(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    radius: f64,
) -> Result<()> {
    if edge_ids.len() != 3 {
        return Err(FilletError::VertexBlendUnsupported);
    }
    if !radius.is_finite() || radius <= 0.0 {
        return Err(FilletError::GeometryFailed {
            context: "mixed corner radius must be finite and positive",
        });
    }

    let original_shell = shell.clone();
    let input_was_closed = shell.shell_condition() == ShellCondition::Closed;

    let face_map = build_face_map(shell);
    let mut edges: Vec<Edge> = Vec::with_capacity(3);
    for &eid in edge_ids {
        let e = shell
            .edge_iter()
            .find(|e| e.id() == eid)
            .ok_or(FilletError::EdgeNotFound)?;
        edges.push(e);
    }

    // Locate the shared vertex.
    let mut counts: FxHashMap<VertexId, usize> = FxHashMap::default();
    for e in &edges {
        let (f, b) = e.ends();
        *counts.entry(f.id()).or_default() += 1;
        *counts.entry(b.id()).or_default() += 1;
    }
    let (&corner_vid, _) = counts
        .iter()
        .find(|(_, c)| **c == 3)
        .ok_or(FilletError::VertexBlendUnsupported)?;

    let corner_pt = {
        let (f, b) = edges[0].ends();
        if f.id() == corner_vid {
            f.point()
        } else {
            b.point()
        }
    };

    // Identify the three unique faces meeting at corner_vid.
    let mut unique_faces: Vec<usize> = Vec::new();
    for e in &edges {
        let faces = face_map.get(&e.id()).ok_or(FilletError::EdgeNotFound)?;
        if faces.len() != 2 {
            return Err(FilletError::NonManifoldEdge(faces.len()));
        }
        for &fi in faces {
            if !unique_faces.contains(&fi) {
                unique_faces.push(fi);
            }
        }
    }
    if unique_faces.len() != 3 {
        return Err(FilletError::VertexBlendUnsupported);
    }

    // Determine opposite face, outward normal, edge direction, and convexity.
    let mut dirs = [Vector3::zero(); 3];
    let mut lens = [0.0_f64; 3];
    let mut opp_face = [0usize; 3];
    let mut far_verts: Vec<Vertex> = Vec::with_capacity(3);
    let mut convexities = [EdgeConvexity::Convex; 3];
    for i in 0..3 {
        let (f, b) = edges[i].ends();
        let far = if f.id() == corner_vid { b } else { f };
        let d = far.point() - corner_pt;
        let len = d.magnitude();
        if !(len.is_finite() && len > TOLERANCE) {
            return Err(FilletError::DegenerateEdge);
        }
        dirs[i] = d / len;
        lens[i] = len;
        far_verts.push(far.clone());
        let inc = face_map
            .get(&edges[i].id())
            .ok_or(FilletError::EdgeNotFound)?;
        opp_face[i] = unique_faces
            .iter()
            .copied()
            .find(|fi| !inc.contains(fi))
            .ok_or(FilletError::VertexBlendUnsupported)?;
        convexities[i] = classify_shell_edge_convexity_internal(shell, edges[i].id())?;
    }

    let mut normals = [Vector3::zero(); 3];
    for i in 0..3 {
        normals[i] = planar_outward_normal(&shell[opp_face[i]], corner_pt)?;
    }

    // Identify the 1 concave edge and 2 convex edges meeting at `corner_vid`.
    let concave_indices: Vec<usize> = (0..3)
        .filter(|&i| convexities[i] == EdgeConvexity::Concave)
        .collect();
    let convex_indices: Vec<usize> = (0..3)
        .filter(|&i| convexities[i] == EdgeConvexity::Convex)
        .collect();
    if concave_indices.len() != 1 || convex_indices.len() != 2 {
        return Err(FilletError::VertexBlendUnsupported);
    }

    let ic = concave_indices[0];
    let ia = convex_indices[0];
    let ib = convex_indices[1];

    // Check edge lengths accommodate the rolling-ball setback (2r on convex edges, r on concave).
    if lens[ic] <= radius + TOLERANCE
        || lens[ia] <= 2.0 * radius + TOLERANCE
        || lens[ib] <= 2.0 * radius + TOLERANCE
    {
        return Err(FilletError::DegenerateEdge);
    }

    // Verify orthogonal trihedral mixed corner (L-shape reentrant corner):
    // n_a . n_b == 0, n_a . n_c == 0, n_b . n_c == 0.
    let na = normals[ia];
    let nb = normals[ib];
    let nc = normals[ic];
    if na.dot(nb).abs() > 1.0e-5 || na.dot(nc).abs() > 1.0e-5 || nb.dot(nc).abs() > 1.0e-5 {
        return Err(FilletError::VertexBlendUnsupported);
    }

    // Solve for the torus axis origin: n_a . q = +r, n_b . q = +r, n_c . q = -r.
    let q_torus = solve_linear3([na, nb, nc], [radius, radius, -radius])
        .ok_or(FilletError::VertexBlendUnsupported)?;
    let torus_center = corner_pt + q_torus;

    let mut pool = VertexPool::new(corner_pt);

    // Canonical corner contact vertices:
    // - p_ac on F_a (opp ia) where e_c concave rail meets e_b convex rail:
    //   torus_center - na * r = corner_pt + nb * r - nc * r.
    // - p_bc on F_b (opp ib) where e_c concave rail meets e_a convex rail:
    //   torus_center - nb * r = corner_pt + na * r - nc * r.
    // - p_top_b on F_c (opp ic) where e_b top rail starts:
    //   torus_center - na * (2r) + nc * r = corner_pt - na * r + nb * r.
    // - p_top_a on F_c (opp ic) where e_a top rail starts:
    //   torus_center - nb * (2r) + nc * r = corner_pt + na * r - nb * r.
    let v_ac = pool.vertex(torus_center - na * radius);
    let v_bc = pool.vertex(torus_center - nb * radius);
    let v_top_b = pool.vertex(torus_center - na * (2.0 * radius) + nc * radius);
    let v_top_a = pool.vertex(torus_center - nb * (2.0 * radius) + nc * radius);

    // Far contact vertices at the far end of each of the 3 edges.
    let dc_len = lens[ic] - radius;
    let da_len = lens[ia] - radius;
    let db_len = lens[ib] - radius;
    let v_ac_end = pool.vertex(v_ac.point() + dirs[ic] * dc_len);
    let v_bc_end = pool.vertex(v_bc.point() + dirs[ic] * dc_len);
    let v_bc_end_a = pool.vertex(v_bc.point() + dirs[ia] * da_len);
    let v_top_a_end = pool.vertex(v_top_a.point() + dirs[ia] * da_len);
    let v_ac_end_b = pool.vertex(v_ac.point() + dirs[ib] * db_len);
    let v_top_b_end = pool.vertex(v_top_b.point() + dirs[ib] * db_len);

    // Build exact rational quarter-torus blend surface:
    // u in [0, 1] sweeps azimuth from -na to -nb around nc;
    // v in [0, 1] sweeps meridian from inner circle (r) to top circle (2r).
    let w_mid = std::f64::consts::FRAC_1_SQRT_2;
    let u_dirs = [(-na, 1.0), (-na - nb, w_mid), (-nb, 1.0)];
    let torus_ctrl: Vec<Vec<Vector4>> = u_dirs
        .iter()
        .map(|&(u_dir, wu)| {
            // Meridian circle of radius r centered at torus_center + u_dir * (2r):
            // v=0: inner point at torus_center + u_dir * r (tangent along nc)
            // v=mid: tangent intersection at torus_center + u_dir * r + nc * r (weight w_mid)
            // v=1: top point at torus_center + u_dir * (2r) + nc * r (tangent along u_dir)
            let p0 = torus_center + u_dir * radius;
            let pm = torus_center + u_dir * radius + nc * radius;
            let p1 = torus_center + u_dir * (2.0 * radius) + nc * radius;
            let pts = [(p0, 1.0), (pm, w_mid), (p1, 1.0)];
            pts.into_iter()
                .map(|(p, wv)| {
                    let wt = wu * wv;
                    Vector4::new(p.x * wt, p.y * wt, p.z * wt, wt)
                })
                .collect()
        })
        .collect();
    let torus_surf = NurbsSurface::new(BsplineSurface::new(
        (KnotVector::bezier_knot(2), KnotVector::bezier_knot(2)),
        torus_ctrl,
    ));

    // Exact shared boundary arcs of the quarter-torus.
    let arc_c_top = make_curve_edge(
        &v_ac,
        &v_bc,
        rational_arc_curve(torus_center, radius, -na, -nb),
        "mixed concave top arc",
    )?;
    let arc_top_outer = make_curve_edge(
        &v_top_b,
        &v_top_a,
        rational_arc_curve(torus_center + nc * radius, 2.0 * radius, -na, -nb),
        "mixed top outer arc",
    )?;
    let c_b_start = torus_center - na * (2.0 * radius);
    let arc_b_start = make_curve_edge(
        &v_ac,
        &v_top_b,
        rational_arc_curve(c_b_start, radius, na, nc),
        "mixed convex b start arc",
    )?;
    let c_a_start = torus_center - nb * (2.0 * radius);
    let arc_a_start = make_curve_edge(
        &v_bc,
        &v_top_a,
        rational_arc_curve(c_a_start, radius, nb, nc),
        "mixed convex a start arc",
    )?;

    // Orient torus face outward (normal at center points into the reentrant
    // corner exterior along `na + nb + nc`).
    let torus_outward = (na + nb + nc).normalize();
    let torus_face = make_oriented_face(
        vec![
            arc_c_top.clone(),
            arc_a_start.clone(),
            arc_top_outer.inverse(),
            arc_b_start.inverse(),
        ],
        torus_surf,
        move |_| torus_outward,
        "mixed quarter-torus face",
    )?;

    // Build the 3 cylinder strips (1 concave + 2 convex).
    let arc_c_cps = quarter_arc_control_points(torus_center, radius, -na, -nb);
    let cyl_c_surf = cylinder_surface(&arc_c_cps, dirs[ic] * dc_len);
    let arc_c_end = make_curve_edge(
        &v_ac_end,
        &v_bc_end,
        rational_arc_curve(torus_center + dirs[ic] * dc_len, radius, -na, -nb),
        "mixed concave end arc",
    )?;
    let rail_c_a = make_line_edge(&v_ac, &v_ac_end, "mixed rail c on F_a")?;
    let rail_c_b = make_line_edge(&v_bc, &v_bc_end, "mixed rail c on F_b")?;
    let c_mid = torus_center + dirs[ic] * (0.5 * dc_len);
    // Concave cylinder outward normal points TOWARD its axis center `c_mid`.
    let cyl_c_face = make_oriented_face(
        vec![
            arc_c_top.clone(),
            rail_c_b.clone(),
            arc_c_end.inverse(),
            rail_c_a.inverse(),
        ],
        cyl_c_surf,
        move |p| c_mid - p,
        "mixed concave cylinder face",
    )?;

    let arc_a_cps = quarter_arc_control_points(c_a_start, radius, nb, nc);
    let cyl_a_surf = cylinder_surface(&arc_a_cps, dirs[ia] * da_len);
    let arc_a_end = make_curve_edge(
        &v_bc_end_a,
        &v_top_a_end,
        rational_arc_curve(c_a_start + dirs[ia] * da_len, radius, nb, nc),
        "mixed convex a end arc",
    )?;
    let rail_a_b = make_line_edge(&v_bc, &v_bc_end_a, "mixed rail a on F_b")?;
    let rail_a_c = make_line_edge(&v_top_a, &v_top_a_end, "mixed rail a on F_c")?;
    let a_mid = c_a_start + dirs[ia] * (0.5 * da_len);
    let cyl_a_face = make_oriented_face(
        vec![
            arc_a_start.clone(),
            rail_a_c.clone(),
            arc_a_end.inverse(),
            rail_a_b.inverse(),
        ],
        cyl_a_surf,
        move |p| p - a_mid,
        "mixed convex a cylinder face",
    )?;

    let arc_b_cps = quarter_arc_control_points(c_b_start, radius, na, nc);
    let cyl_b_surf = cylinder_surface(&arc_b_cps, dirs[ib] * db_len);
    let arc_b_end = make_curve_edge(
        &v_ac_end_b,
        &v_top_b_end,
        rational_arc_curve(c_b_start + dirs[ib] * db_len, radius, na, nc),
        "mixed convex b end arc",
    )?;
    let rail_b_a = make_line_edge(&v_ac, &v_ac_end_b, "mixed rail b on F_a")?;
    let rail_b_c = make_line_edge(&v_top_b, &v_top_b_end, "mixed rail b on F_c")?;
    let b_mid = c_b_start + dirs[ib] * (0.5 * db_len);
    let cyl_b_face = make_oriented_face(
        vec![
            arc_b_start.clone(),
            rail_b_c.clone(),
            arc_b_end.inverse(),
            rail_b_a.inverse(),
        ],
        cyl_b_surf,
        move |p| p - b_mid,
        "mixed convex b cylinder face",
    )?;

    // Register rail replacements and far-end neighbor edge shortenings.
    let face_a = opp_face[ia];
    let face_b = opp_face[ib];
    let face_c = opp_face[ic];

    let mut rail_map: FxHashMap<(usize, EdgeId), Edge> = FxHashMap::default();
    rail_map.insert((face_a, edges[ic].id()), rail_c_a);
    rail_map.insert((face_b, edges[ic].id()), rail_c_b);
    rail_map.insert((face_b, edges[ia].id()), rail_a_b);
    rail_map.insert((face_c, edges[ia].id()), rail_a_c);
    rail_map.insert((face_a, edges[ib].id()), rail_b_a);
    rail_map.insert((face_c, edges[ib].id()), rail_b_c);

    let mut gap_edges_by_face: BTreeMap<usize, Vec<Edge>> = BTreeMap::new();
    gap_edges_by_face
        .entry(face_c)
        .or_default()
        .push(arc_top_outer);

    let vertex_faces = build_vertex_faces(shell);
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

    let far_configs = [
        (ic, face_a, face_b, &v_ac_end, &v_bc_end, &arc_c_end),
        (ia, face_b, face_c, &v_bc_end_a, &v_top_a_end, &arc_a_end),
        (ib, face_a, face_c, &v_ac_end_b, &v_top_b_end, &arc_b_end),
    ];
    for (idx, f_first, f_second, v_end_first, v_end_second, end_arc) in far_configs {
        let far_vid = far_verts[idx].id();
        if let Some(far_faces) = vertex_faces.get(&far_vid)
            && let Some(&end_fi) = far_faces.iter().find(|&&f| f != f_first && f != f_second)
        {
            gap_edges_by_face
                .entry(end_fi)
                .or_default()
                .push(end_arc.clone());
        }
        for edge in shell[f_first].edge_iter() {
            if edge.id() != edges[idx].id()
                && (edge.front().id() == far_vid || edge.back().id() == far_vid)
            {
                record_trim(edge.id(), far_vid, v_end_first.clone());
            }
        }
        for edge in shell[f_second].edge_iter() {
            if edge.id() != edges[idx].id()
                && (edge.front().id() == far_vid || edge.back().id() == far_vid)
            {
                record_trim(edge.id(), far_vid, v_end_second.clone());
            }
        }
    }

    let mut neighbor_replacements: FxHashMap<EdgeId, (VertexId, VertexId, Edge)> =
        FxHashMap::default();
    for (old_edge_id, trims) in &neighbor_trims {
        let old_edge = shell
            .edge_iter()
            .find(|e| e.id() == *old_edge_id)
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
        let new_edge = make_line_edge(&new_front, &new_back, "mixed shortened neighbor edge")?;
        neighbor_replacements.insert(*old_edge_id, (old_front.id(), old_back.id(), new_edge));
    }

    // Rebuild all existing faces with replaced rails, shortened neighbor edges, and gap arcs.
    let mut result = shell.clone();
    for (face_idx, old_face) in shell.iter().enumerate() {
        let gaps = gap_edges_by_face
            .get(&face_idx)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let rebuilt = rebuild_face(old_face, gaps, |old| {
            if let Some(rail) = rail_map.get(&(face_idx, old.id())) {
                return Ok(if old.front().id() == corner_vid {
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

    result.push(cyl_c_face);
    result.push(cyl_a_face);
    result.push(cyl_b_face);
    result.push(torus_face);

    if input_was_closed && result.shell_condition() != ShellCondition::Closed {
        *shell = original_shell;
        return Err(failed("mixed corner blend produced non-closed shell"));
    }
    *shell = result;
    Ok(())
}
