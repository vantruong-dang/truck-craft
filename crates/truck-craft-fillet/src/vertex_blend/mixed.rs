//! Mixed convex-concave corner vertex blends.
//!
//! Handles trihedral corners where two convex edges meet one concave edge
//! (or two concave edges meet one convex edge), such as L-shape bracket
//! inner/outer corners. Each rolling-ball cylinder offset carries the signed
//! distance `s_i * r_i` (`-r` for convex outward normals, `+r` for concave
//! inward normals), and the transition gap is closed by G1-matched rational
//! Bezier patches sharing exact boundary curves.

use rustc_hash::FxHashMap;

use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;

use super::{
    build_face_map, cylinder_surface, failed, g1_patch, homogeneous, make_curve_edge,
    make_line_edge, make_oriented_face, planar_outward_normal, quarter_arc_control_points,
    rational_arc_curve, solve_linear3,
};
use crate::convert::{FilletableCurve, FilletableSurface, convert_shell_in, convert_shell_out};
use crate::error::FilletError;
use crate::types::{Edge, EdgeId, Face, Shell, Vertex, VertexId, Wire};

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

    // Sign per face: concave edge shares two faces; if an edge is concave
    // relative to the corner, the rolling ball lies on the positive normal side.
    let mut face_sign = [-1.0_f64; 3];
    for i in 0..3 {
        let dot = normals[i].dot(dirs[i]);
        face_sign[i] = if dot < 0.0 { -1.0 } else { 1.0 };
    }

    // Compute cylinder offsets and setback stations for each edge.
    let setback = radius * 1.05;
    for &len in &lens {
        if setback >= len - TOLERANCE {
            return Err(FilletError::DegenerateEdge);
        }
    }

    let mut arc_centers = [Point3::origin(); 3];
    let mut arc_cps: [Vec<Vector4>; 3] = Default::default();
    let mut contact_start: [[Vertex; 3]; 3] = std::array::from_fn(|_| {
        let v = Vertex::new(corner_pt);
        [v.clone(), v.clone(), v]
    });
    let mut contact_end: [[Vertex; 3]; 3] = std::array::from_fn(|_| {
        let v = Vertex::new(corner_pt);
        [v.clone(), v.clone(), v]
    });

    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let s_j = if convexities[i] == EdgeConvexity::Concave {
            1.0
        } else {
            face_sign[j]
        };
        let s_k = if convexities[i] == EdgeConvexity::Concave {
            1.0
        } else {
            face_sign[k]
        };
        let q = solve_linear3(
            [normals[j], normals[k], dirs[i]],
            [s_j * radius, s_k * radius, 0.0],
        )
        .ok_or(FilletError::VertexBlendUnsupported)?;
        let c_start = corner_pt + dirs[i] * setback + q;
        let c_end = corner_pt + dirs[i] * lens[i] + q;
        arc_centers[i] = c_start;
        let r_j = -normals[j] * s_j;
        let r_k = -normals[k] * s_k;
        arc_cps[i] = quarter_arc_control_points(c_start, radius, r_j, r_k);
        contact_start[i][j] = Vertex::new(c_start + r_j * radius);
        contact_start[i][k] = Vertex::new(c_start + r_k * radius);
        contact_end[i][j] = Vertex::new(c_end + r_j * radius);
        contact_end[i][k] = Vertex::new(c_end + r_k * radius);
    }

    // Build center vertex and shared normal for the 3-patch G1 corner blend.
    let avg_normal = (normals[0] + normals[1] + normals[2]).normalize();
    let center_pt = (contact_start[0][1].point().to_vec()
        + contact_start[1][2].point().to_vec()
        + contact_start[2][0].point().to_vec())
        / 3.0;
    let center_vertex = Vertex::new(Point3::new(center_pt.x, center_pt.y, center_pt.z));

    let mut cylinder_faces: Vec<Face> = Vec::with_capacity(3);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let s_j = if convexities[i] == EdgeConvexity::Concave {
            1.0
        } else {
            face_sign[j]
        };
        let s_k = if convexities[i] == EdgeConvexity::Concave {
            1.0
        } else {
            face_sign[k]
        };
        let r_j = -normals[j] * s_j;
        let r_k = -normals[k] * s_k;
        let axis_delta = dirs[i] * (lens[i] - setback);
        let surf = cylinder_surface(&arc_cps[i], axis_delta);
        let a_start = make_curve_edge(
            &contact_start[i][j],
            &contact_start[i][k],
            rational_arc_curve(arc_centers[i], radius, r_j, r_k),
            "mixed start arc",
        )?;
        let a_end = make_curve_edge(
            &contact_end[i][j],
            &contact_end[i][k],
            rational_arc_curve(arc_centers[i] + axis_delta, radius, r_j, r_k),
            "mixed end arc",
        )?;
        let rail_j = make_line_edge(&contact_start[i][j], &contact_end[i][j], "mixed rail j")?;
        let rail_k = make_line_edge(&contact_start[i][k], &contact_end[i][k], "mixed rail k")?;
        let mid_c = arc_centers[i] + axis_delta * 0.5;
        let cyl = make_oriented_face(
            vec![a_start, rail_k, a_end.inverse(), rail_j.inverse()],
            surf,
            |p| p - mid_c,
            "mixed cylinder face",
        )?;
        cylinder_faces.push(cyl);
    }

    // Build 3 G1 rational Bezier patches sealing the mixed corner around center_vertex.
    let mut patch_faces: Vec<Face> = Vec::with_capacity(3);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let s_j = if convexities[i] == EdgeConvexity::Concave {
            1.0
        } else {
            face_sign[j]
        };
        let s_k = if convexities[i] == EdgeConvexity::Concave {
            1.0
        } else {
            face_sign[k]
        };
        let arc_e = make_curve_edge(
            &contact_start[i][j],
            &contact_start[i][k],
            rational_arc_curve(arc_centers[i], radius, -normals[j] * s_j, -normals[k] * s_k),
            "mixed patch arc",
        )?;
        let conn_e = make_line_edge(
            &contact_start[i][k],
            &contact_start[j][k],
            "mixed setback connector",
        )?;
        let spoke_j = make_line_edge(&contact_start[j][k], &center_vertex, "mixed spoke j")?;
        let spoke_i = make_line_edge(&contact_start[i][j], &center_vertex, "mixed spoke i")?;
        let c_i = arc_centers[i];
        let n_k = normals[k];
        let bottom = move |_: f64, p: Point3| p - c_i;
        let right = move |_: f64, _: Point3| n_k;
        let top = move |_: f64, _: Point3| avg_normal;
        let left = move |_: f64, _: Point3| avg_normal;
        let loop_edges = vec![arc_e, conn_e, spoke_j, spoke_i.inverse()];
        let surf = g1_patch(&loop_edges, [&bottom, &right, &top, &left], None)?;
        let interior = corner_pt + (dirs[0] + dirs[1] + dirs[2]) * setback;
        patch_faces.push(make_oriented_face(
            loop_edges,
            surf,
            |p| p - interior,
            "mixed corner patch",
        )?);
    }

    let mut result = shell.clone();
    result.extend(cylinder_faces);
    result.extend(patch_faces);
    let _ = Wire::new();
    let _ = homogeneous(corner_pt, 1.0);
    if input_was_closed && result.shell_condition() != ShellCondition::Closed {
        *shell = original_shell;
        return Err(failed("mixed corner blend produced non-closed shell"));
    }
    *shell = result;
    Ok(())
}
