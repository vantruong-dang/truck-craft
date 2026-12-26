//! Merging the coincident vertices and edges two boolean operands leave behind.

use super::super::super::integrate::{ShapeOpsCurve, ShapeOpsSurface};
use truck_craft_geometry::prelude::*;
use truck_craft_topology::compress::{CompressedEdge, CompressedEdgeIndex, CompressedFace};
use truck_craft_topology::*;

pub(in super::super) fn sew<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell: &Shell<Point3, C, S>,
    tol: f64,
) -> Option<Shell<Point3, C, S>> {
    let compressed = shell.compress();
    let mut vertices: Vec<Point3> = Vec::new();
    let vertex_map: Vec<usize> = compressed
        .vertices
        .iter()
        .map(|p| {
            vertices
                .iter()
                .position(|q| q.distance(*p) < tol)
                .unwrap_or_else(|| {
                    vertices.push(*p);
                    vertices.len() - 1
                })
        })
        .collect();
    let middle = |curve: &C| {
        let (t0, t1) = curve.range_tuple();
        curve.subs((t0 + t1) / 2.0)
    };
    let mut edges: Vec<CompressedEdge<C>> = Vec::new();
    let edge_map: Vec<(usize, bool)> = compressed
        .edges
        .iter()
        .map(|edge| {
            let (a, b) = (vertex_map[edge.vertices.0], vertex_map[edge.vertices.1]);
            let m = middle(&edge.curve);
            edges
                .iter()
                .position(|known| {
                    (known.vertices == (a, b) || known.vertices == (b, a))
                        && middle(&known.curve).distance(m) < tol * 10.0
                })
                .map(|k| (k, edges[k].vertices == (a, b)))
                .unwrap_or_else(|| {
                    edges.push(CompressedEdge {
                        vertices: (a, b),
                        curve: edge.curve.clone(),
                    });
                    (edges.len() - 1, true)
                })
        })
        .collect();
    let faces: Vec<CompressedFace<S>> = compressed
        .faces
        .into_iter()
        .map(|mut face| {
            face.boundaries.iter_mut().flatten().for_each(|use_| {
                let (index, same) = edge_map[use_.index];
                *use_ = CompressedEdgeIndex {
                    index,
                    orientation: use_.orientation == same,
                };
            });
            face
        })
        .collect();
    let vertex_objects: Vec<Vertex<Point3>> = vertices.into_iter().map(Vertex::new).collect();
    let edge_objects: Vec<Edge<Point3, C>> = edges
        .iter()
        .map(|edge| {
            Edge::try_new(
                &vertex_objects[edge.vertices.0],
                &vertex_objects[edge.vertices.1],
                edge.curve.clone(),
            )
            .ok()
        })
        .collect::<Option<Vec<_>>>()?;
    let face_objects: Vec<Face<Point3, C, S>> = faces
        .into_iter()
        .map(|face| {
            let wires: Vec<Wire<Point3, C>> = face
                .boundaries
                .into_iter()
                .map(|boundary| {
                    boundary
                        .into_iter()
                        .map(|use_| {
                            if use_.orientation {
                                edge_objects[use_.index].clone()
                            } else {
                                edge_objects[use_.index].inverse()
                            }
                        })
                        .collect()
                })
                .collect();
            if wires
                .iter()
                .any(|wire| wire.is_empty() || !wire.is_closed() || !wire.is_simple())
            {
                return None;
            }
            let mut new_face = Face::new_unchecked(wires, face.surface);
            if !face.orientation {
                new_face.invert();
            }
            Some(new_face)
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Shell::from(face_objects))
}
