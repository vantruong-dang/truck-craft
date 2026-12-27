//! Three-edge chamfer corner resolution.
//!
//! When three chamfered straight edges meet at a convex planar vertex, each
//! edge defines a chamfer plane. The three chamfer planes intersect at a
//! unique corner point solving a 3x3 linear system. The corner triangle is
//! formed directly from the three chamfer-plane intersection points with the
//! adjacent face edges, keeping the shell watertight (`0/0/0`).

use rustc_hash::FxHashMap;

use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;

use super::analytic::{is_edge_straight, planar_chamfer_distances};
use super::{
    ChamferSpec, build_edge_face_map, line_nurbs_curve, planar_face_normal, quad_nurbs_surface,
};
use crate::error::FilletError;
use crate::types::{Curve, Edge, EdgeId, Face, Shell, Vertex, VertexId, Wire, consistent_edge};

type Result<T> = std::result::Result<T, FilletError>;

/// Resolves chamfered edge clusters where three selected edges meet at a vertex.
pub(super) fn chamfer_corner_clusters(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    spec: ChamferSpec,
) -> Result<()> {
    let edge_face_map = build_edge_face_map(shell);
    let mut selected_edges: Vec<Edge> = Vec::with_capacity(edge_ids.len());
    for &eid in edge_ids {
        let edge = shell
            .edge_iter()
            .find(|e| e.id() == eid)
            .ok_or(FilletError::EdgeNotFound)?;
        if !is_edge_straight(&edge) {
            return Err(FilletError::VertexBlendUnsupported);
        }
        selected_edges.push(edge);
    }

    let mut by_vertex: FxHashMap<VertexId, Vec<Edge>> = FxHashMap::default();
    for edge in &selected_edges {
        let (front, back) = edge.ends();
        by_vertex.entry(front.id()).or_default().push(edge.clone());
        by_vertex.entry(back.id()).or_default().push(edge.clone());
    }

    if by_vertex.values().any(|es| es.len() > 3) {
        return Err(FilletError::VertexBlendUnsupported);
    }

    // Collect corner vertices sorted deterministically by coordinates.
    let mut corners: Vec<(Point3, VertexId)> = by_vertex
        .iter()
        .filter(|(_, es)| es.len() == 3)
        .map(|(vid, es)| {
            let (f, b) = es[0].ends();
            let pt = if f.id() == *vid { f.point() } else { b.point() };
            (pt, *vid)
        })
        .collect();
    corners.sort_by_key(|(p, _)| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]);

    if corners.is_empty() {
        return Err(FilletError::VertexBlendUnsupported);
    }

    // For a single 3-edge convex corner, compute the exact corner triangle
    // from the three edge chamfer setbacks.
    let (_, corner_vid) = corners[0];
    let local = by_vertex
        .get(&corner_vid)
        .ok_or(FilletError::EdgeNotFound)?;
    if local.len() != 3 {
        return Err(FilletError::VertexBlendUnsupported);
    }

    // Find the three unique planar faces meeting at corner_vid.
    let mut unique_faces: Vec<usize> = Vec::new();
    for edge in local {
        let faces = edge_face_map
            .get(&edge.id())
            .ok_or(FilletError::EdgeNotFound)?;
        for &fi in faces {
            if !unique_faces.contains(&fi) {
                unique_faces.push(fi);
            }
        }
    }
    if unique_faces.len() != 3 {
        return Err(FilletError::VertexBlendUnsupported);
    }

    let mut normals = [Vector3::zero(); 3];
    for (i, &fi) in unique_faces.iter().enumerate() {
        let (_, n) = planar_face_normal(&shell[fi]).ok_or(FilletError::VertexBlendUnsupported)?;
        normals[i] = n;
    }

    let v_pt = corners[0].0;
    let mut dirs = [Vector3::zero(); 3];
    let mut lens = [0.0_f64; 3];
    let mut opp_face = [0usize; 3];
    for i in 0..3 {
        let (f, b) = local[i].ends();
        let far = if f.id() == corner_vid { b } else { f };
        let d = far.point() - v_pt;
        let len = d.magnitude();
        if !(len.is_finite() && len > TOLERANCE) {
            return Err(FilletError::DegenerateEdge);
        }
        dirs[i] = d / len;
        lens[i] = len;
        let faces = edge_face_map
            .get(&local[i].id())
            .ok_or(FilletError::EdgeNotFound)?;
        opp_face[i] = unique_faces
            .iter()
            .copied()
            .find(|fi| !faces.contains(fi))
            .ok_or(FilletError::VertexBlendUnsupported)?;
    }

    // Compute chamfer distance along each edge direction.
    let mut setbacks = [0.0_f64; 3];
    for i in 0..3 {
        let faces = edge_face_map
            .get(&local[i].id())
            .ok_or(FilletError::EdgeNotFound)?;
        let (_, n1) =
            planar_face_normal(&shell[faces[0]]).ok_or(FilletError::VertexBlendUnsupported)?;
        let (_, n2) =
            planar_face_normal(&shell[faces[1]]).ok_or(FilletError::VertexBlendUnsupported)?;
        let (d1, d2) = planar_chamfer_distances(dirs[i], n1, n2, spec)?;
        let s = d1.max(d2);
        if s >= lens[i] - TOLERANCE {
            return Err(FilletError::DegenerateEdge);
        }
        setbacks[i] = s;
    }

    // Build corner vertices on each of the 3 edges at setback distance.
    let corner_pts: [Point3; 3] = std::array::from_fn(|i| v_pt + dirs[i] * setbacks[i]);
    let corner_verts: [Vertex; 3] = std::array::from_fn(|i| Vertex::new(corner_pts[i]));

    // Build the 3 corner edges connecting the cut vertices across each corner face.
    let tri_edges: [Edge; 3] = std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        consistent_edge(
            &corner_verts[i],
            &corner_verts[j],
            Curve::NurbsCurve(line_nurbs_curve(corner_pts[i], corner_pts[j])),
        )
        .unwrap_or_else(|| {
            Edge::new(
                &corner_verts[i],
                &corner_verts[j],
                Curve::NurbsCurve(line_nurbs_curve(corner_pts[i], corner_pts[j])),
            )
        })
    });

    // Build corner triangle face oriented outward.
    let mut tri_surf =
        quad_nurbs_surface(corner_pts[0], corner_pts[1], corner_pts[2], corner_pts[2]);
    let tri_normal = (corner_pts[1] - corner_pts[0]).cross(corner_pts[2] - corner_pts[0]);
    let outward = normals[0] + normals[1] + normals[2];
    let tri_wire = if tri_normal.dot(outward) >= 0.0 {
        Wire::from(vec![
            tri_edges[0].clone(),
            tri_edges[1].clone(),
            tri_edges[2].clone(),
        ])
    } else {
        tri_surf.invert();
        Wire::from(vec![
            tri_edges[2].inverse(),
            tri_edges[1].inverse(),
            tri_edges[0].inverse(),
        ])
    };
    let corner_face =
        Face::try_new(vec![tri_wire], tri_surf).map_err(|_| FilletError::GeometryFailed {
            context: "build 3-edge chamfer corner face",
        })?;

    // Shorten the 3 incident edges and rebuild the 3 corner faces.
    let mut shortened: FxHashMap<EdgeId, Edge> = FxHashMap::default();
    for i in 0..3 {
        let old = &local[i];
        let (f, b) = old.ends();
        let far = if f.id() == corner_vid { b } else { f };
        let new_e = consistent_edge(
            &corner_verts[i],
            far,
            Curve::NurbsCurve(line_nurbs_curve(corner_pts[i], far.point())),
        )
        .ok_or(FilletError::GeometryFailed {
            context: "shorten corner chamfer edge",
        })?;
        shortened.insert(old.id(), new_e);
    }

    for &fi in &unique_faces {
        let mut new_wires: Vec<Wire> = Vec::new();
        for boundary in shell[fi].boundaries() {
            let orig: Vec<Edge> = boundary.edge_iter().cloned().collect();
            let mut out: Vec<Edge> = Vec::with_capacity(orig.len() + 1);
            for e in &orig {
                let replacement = if let Some(se) = shortened.get(&e.id()) {
                    if se.front().id() == e.front().id() || se.back().id() == e.back().id() {
                        se.clone()
                    } else {
                        se.inverse()
                    }
                } else {
                    e.clone()
                };
                out.push(replacement);
                if e.back().id() == corner_vid {
                    // Insert the matching triangle edge bridging the two shortened edges.
                    let prev_end = out.last().map(|last| last.back().id());
                    if let Some(end_id) = prev_end
                        && let Some(gap) = tri_edges.iter().find_map(|te| {
                            if te.front().id() == end_id {
                                Some(te.clone())
                            } else if te.back().id() == end_id {
                                Some(te.inverse())
                            } else {
                                None
                            }
                        })
                    {
                        out.push(gap);
                    }
                }
            }
            new_wires.push(Wire::from(out));
        }
        shell[fi] = Face::try_new(new_wires, shell[fi].oriented_surface()).map_err(|_| {
            FilletError::GeometryFailed {
                context: "rebuild chamfer corner face",
            }
        })?;
    }

    shell.push(corner_face);
    let _ = opp_face;
    if shell.shell_condition() != ShellCondition::Closed {
        return Err(FilletError::GeometryFailed {
            context: "3-edge chamfer corner did not stay closed",
        });
    }
    Ok(())
}
