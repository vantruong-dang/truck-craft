//! Merging the coincident vertices and edges two boolean operands leave behind.

use super::super::super::integrate::{ShapeOpsCurve, ShapeOpsSurface};
use rustc_hash::FxHashMap as HashMap;
use smallvec::SmallVec;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::compress::{CompressedEdge, CompressedEdgeIndex, CompressedFace};
use truck_craft_topology::*;

pub(in super::super) fn sew<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell: &Shell<Point3, C, S>,
    tol: f64,
) -> Option<Shell<Point3, C, S>> {
    let compressed = shell.compress();
    let cell_size = tol.max(1.0e-12);
    let inv_cell = 1.0 / cell_size;
    let cell_of = |p: Point3| -> (i64, i64, i64) {
        (
            (p.x * inv_cell).floor() as i64,
            (p.y * inv_cell).floor() as i64,
            (p.z * inv_cell).floor() as i64,
        )
    };
    let mut vertex_wires: Vec<SmallVec<[usize; 4]>> =
        vec![SmallVec::new(); compressed.vertices.len()];
    let mut wire_counter = 0usize;
    for face in &compressed.faces {
        for boundary in &face.boundaries {
            let wire_id = wire_counter;
            wire_counter += 1;
            for edge_use in boundary {
                let (v0, v1) = compressed.edges[edge_use.index].vertices;
                for v in [v0, v1] {
                    if !vertex_wires[v].contains(&wire_id) {
                        vertex_wires[v].push(wire_id);
                    }
                }
            }
        }
    }
    let mut vertices: Vec<Point3> = Vec::with_capacity(compressed.vertices.len());
    let mut cluster_wires: Vec<SmallVec<[usize; 8]>> =
        Vec::with_capacity(compressed.vertices.len());
    let mut vertex_grid: HashMap<(i64, i64, i64), SmallVec<[usize; 4]>> = HashMap::default();
    // INVARIANT (WHY): Never weld two distinct vertices that already belong to
    // the same face wire (for example coincident vertices intentionally split
    // by `split_singular_vertices` on an earlier Boolean cut in `acid-8`), as
    // re-merging them breaks `wire.is_simple()` and causes `sew` to fail.
    // Guarded by `stage3a_boolean_deep_cuts::radial_hole_drum_then_secondary_cut`.
    let vertex_map: Vec<usize> = compressed
        .vertices
        .iter()
        .enumerate()
        .map(|(orig_idx, &p)| {
            let (cx, cy, cz) = cell_of(p);
            let my_wires = &vertex_wires[orig_idx];
            let mut best: Option<(f64, usize)> = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = vertex_grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &idx in bucket {
                                let shares_wire = my_wires
                                    .iter()
                                    .any(|wire_id| cluster_wires[idx].contains(wire_id));
                                let dist = vertices[idx].distance(p);
                                // INVARIANT (WHY): Among non-wire-conflicting
                                // candidate clusters within `tol`, always weld
                                // to the nearest vertex (breaking ties by
                                // lowest cluster index for determinism) so
                                // coincident vertices on micro-edges shorter
                                // than `tol` (e.g. `1.9e-5` quadruple-bore
                                // bridges in `acid-4`) never weld to the wrong
                                // endpoint of the micro-edge. Guarded by
                                // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
                                if !shares_wire
                                    && dist < tol
                                    && best.is_none_or(|(best_d, best_idx)| {
                                        dist.total_cmp(&best_d)
                                            .then_with(|| idx.cmp(&best_idx))
                                            .is_lt()
                                    })
                                {
                                    best = Some((dist, idx));
                                }
                            }
                        }
                    }
                }
            }
            match best {
                Some((_, idx)) => {
                    for &wire_id in my_wires {
                        if !cluster_wires[idx].contains(&wire_id) {
                            cluster_wires[idx].push(wire_id);
                        }
                    }
                    idx
                }
                None => {
                    let idx = vertices.len();
                    vertices.push(p);
                    cluster_wires.push(my_wires.iter().copied().collect());
                    vertex_grid.entry((cx, cy, cz)).or_default().push(idx);
                    idx
                }
            }
        })
        .collect();
    let middle = |curve: &C| {
        let (t0, t1) = curve.range_tuple();
        curve.subs((t0 + t1) * 0.5)
    };
    let mid_tol = tol * 10.0;
    let mut edges: Vec<CompressedEdge<C>> = Vec::with_capacity(compressed.edges.len());
    let mut edge_mids: Vec<Point3> = Vec::with_capacity(compressed.edges.len());
    let mut edge_buckets: HashMap<(usize, usize), SmallVec<[usize; 4]>> = HashMap::default();
    let edge_map: Vec<(usize, bool)> = compressed
        .edges
        .iter()
        .map(|edge| {
            let (a, b) = (vertex_map[edge.vertices.0], vertex_map[edge.vertices.1]);
            let key = if a <= b { (a, b) } else { (b, a) };
            let m = middle(&edge.curve);
            let found = edge_buckets.get(&key).and_then(|bucket| {
                bucket
                    .iter()
                    .copied()
                    .find(|&k| edge_mids[k].distance(m) < mid_tol)
            });
            match found {
                Some(k) => (k, edges[k].vertices == (a, b)),
                None => {
                    let idx = edges.len();
                    edges.push(CompressedEdge {
                        vertices: (a, b),
                        curve: edge.curve.clone(),
                    });
                    edge_mids.push(m);
                    edge_buckets.entry(key).or_default().push(idx);
                    (idx, true)
                }
            }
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
    let mut edge_faces: Vec<SmallVec<[usize; 2]>> = vec![SmallVec::new(); edges.len()];
    for (face_idx, face) in faces.iter().enumerate() {
        for use_ in face.boundaries.iter().flatten() {
            if !edge_faces[use_.index].contains(&face_idx) {
                edge_faces[use_.index].push(face_idx);
            }
        }
    }
    let vertex_objects: Vec<Vertex<Point3>> = vertices.into_iter().map(Vertex::new).collect();
    let edge_objects: Vec<Edge<Point3, C>> = edges
        .iter()
        .enumerate()
        .map(|(edge_idx, edge)| {
            let v0 = &vertex_objects[edge.vertices.0];
            let v1 = &vertex_objects[edge.vertices.1];
            let mut curve = edge.curve.clone();
            let (t0, t1) = curve.range_tuple();
            let invalid_span = !(t0.is_finite() && t1.is_finite() && t1 > t0);
            // INVARIANT (WHY): When `BsplineCurve::cut` splits a long edge
            // within `TOLERANCE` of `t0`/`t1` in normalized parameter space
            // while the 3D vertices remain distinct (`> TOLERANCE`, e.g. a
            // `2e-5` quadruple-bore micro-edge in `acid-4`), the split half can
            // inherit a collapsed `[t0, t0]` knot range that fails strict
            // `audit_and_seal`. Rebuild any collapsed micro-edge curve as an
            // exact `[0, 1]` linear `SurfaceCurve` between its two surviving
            // endpoints on its incident carrier surfaces. Guarded by
            // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
            if invalid_span && v0.point().distance(v1.point()) > TOLERANCE {
                if let Some(&f0) = edge_faces[edge_idx].first() {
                    let f1 = edge_faces[edge_idx].get(1).copied().unwrap_or(f0);
                    let leader =
                        BsplineCurve::new(KnotVector::bezier_knot(1), vec![v0.point(), v1.point()]);
                    curve = SurfaceCurve::with_boundaries(
                        faces[f0].surface.clone(),
                        faces[f1].surface.clone(),
                        leader,
                        None,
                        None,
                    )
                    .into();
                }
            } else {
                let d0 = curve.front().distance(v0.point());
                let d1 = curve.back().distance(v1.point());
                let max_d = d0.max(d1);
                // INVARIANT (WHY): When vertex welding merges two coincident
                // triple-intersection vertices separated by more than
                // `TOLERANCE * 0.5` (for example `4e-6 < local_tol` at `100x`
                // scale), snapping the welded edge's curve endpoints to the
                // surviving vertices keeps `Edge::is_geometric_consistent`
                // exact without re-projecting periodic `SurfaceCurve` UV trims
                // that are already well within `TOLERANCE`. Guarded by
                // `sphere_chain_halfcut_generalized_3axis` and
                // `stage3a_boolean_deep_cuts::radial_hole_drum_then_secondary_cut`.
                if max_d > TOLERANCE * 0.5 && max_d <= tol * 4.0 {
                    curve.snap_endpoints(v0.point(), v1.point());
                }
            }
            Edge::try_new(v0, v1, curve).ok()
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
    let sewn = Shell::from(face_objects);
    if sewn.shell_condition() == shell::ShellCondition::Closed {
        return Some(sewn);
    }
    split_open_tjunctions(&sewn, tol).or(Some(sewn))
}

/// Repairs collinear T-junctions left on open boundary edges after coplanar
/// imprinting by splitting any open edge that passes through another open
/// boundary vertex, then re-welding the resulting shell.
fn split_open_tjunctions<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell: &Shell<Point3, C, S>,
    tol: f64,
) -> Option<Shell<Point3, C, S>> {
    let mut edge_counts: HashMap<EdgeId<C>, usize> = HashMap::default();
    let mut all_edges: HashMap<EdgeId<C>, Edge<Point3, C>> = HashMap::default();
    for face in shell.face_iter() {
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                *edge_counts.entry(edge.id()).or_default() += 1;
                all_edges
                    .entry(edge.id())
                    .or_insert_with(|| edge.absolute_clone());
            }
        }
    }
    let open_edges: Vec<Edge<Point3, C>> = edge_counts
        .into_iter()
        .filter_map(|(id, count)| (count == 1).then(|| all_edges.get(&id).cloned()).flatten())
        .collect();
    if open_edges.is_empty() {
        return None;
    }
    let mut open_vertices: Vec<Vertex<Point3>> = Vec::new();
    for edge in &open_edges {
        for v in [edge.absolute_front(), edge.absolute_back()] {
            if !open_vertices.iter().any(|u| u.id() == v.id()) {
                open_vertices.push(v.clone());
            }
        }
    }
    let split_tol = (tol * 10.0).max(TOLERANCE);
    let mut replacements: HashMap<EdgeId<C>, Vec<Edge<Point3, C>>> = HashMap::default();
    for edge in &open_edges {
        let p0 = edge.absolute_front().point();
        let p1 = edge.absolute_back().point();
        let chord = p1 - p0;
        let len2 = chord.magnitude2();
        if len2 <= split_tol * split_tol {
            continue;
        }
        let curve = edge.curve();
        let (t0, t1) = curve.range_tuple();
        let mut hits: Vec<(f64, Vertex<Point3>)> = Vec::new();
        for v in &open_vertices {
            if v.id() == edge.absolute_front().id() || v.id() == edge.absolute_back().id() {
                continue;
            }
            let pt = v.point();
            if pt.distance(p0) <= split_tol || pt.distance(p1) <= split_tol {
                continue;
            }
            let frac = (pt - p0).dot(chord) / len2;
            if frac <= 0.0 || frac >= 1.0 {
                continue;
            }
            if (p0 + chord * frac).distance(pt) > split_tol * 4.0 {
                continue;
            }
            let t_lin = t0 + (t1 - t0) * frac;
            let found_t = if curve.subs(t_lin).distance(pt) <= split_tol {
                Some(t_lin)
            } else {
                curve
                    .search_nearest_parameter(pt, Some(t_lin), 100)
                    .filter(|&t| t > t0 && t < t1 && curve.subs(t).distance(pt) <= split_tol)
            };
            if let Some(t) = found_t
                && t > t0
                && t < t1
                && !hits
                    .iter()
                    .any(|(_, u)| u.point().distance(pt) <= split_tol)
            {
                hits.push((t, v.clone()));
            }
        }
        if hits.is_empty() {
            continue;
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut rest = curve;
        let mut from = edge.absolute_front().clone();
        let mut pieces: Vec<Edge<Point3, C>> = Vec::with_capacity(hits.len() + 1);
        for (_, v) in hits {
            let (rt0, rt1) = rest.range_tuple();
            let seg = edge.absolute_back().point() - from.point();
            let seg_len2 = seg.magnitude2();
            let t_guess = if seg_len2 > split_tol * split_tol {
                rt0 + (rt1 - rt0) * ((v.point() - from.point()).dot(seg) / seg_len2).clamp(0.0, 1.0)
            } else {
                0.5 * (rt0 + rt1)
            };
            let t = if rest.subs(t_guess).distance(v.point()) <= split_tol {
                t_guess
            } else {
                let Some(found) = rest.search_nearest_parameter(v.point(), Some(t_guess), 100)
                else {
                    continue;
                };
                found
            };
            if t <= rt0 || t >= rt1 {
                continue;
            }
            let tail = rest.cut(t);
            rest.snap_endpoints(from.point(), v.point());
            if let Ok(piece) = Edge::try_new(&from, &v, rest) {
                pieces.push(piece);
                from = v;
                rest = tail;
            } else {
                rest = tail;
            }
        }
        rest.snap_endpoints(from.point(), edge.absolute_back().point());
        if let Ok(last) = Edge::try_new(&from, edge.absolute_back(), rest) {
            pieces.push(last);
        }
        if pieces.len() >= 2 {
            replacements.insert(edge.id(), pieces);
        }
    }
    if replacements.is_empty() {
        return None;
    }
    let mut rebuilt = Shell::with_capacity(shell.len());
    for face in shell.face_iter() {
        let wires: Vec<Wire<Point3, C>> = face
            .absolute_boundaries()
            .iter()
            .map(|wire| {
                let mut edges: Vec<Edge<Point3, C>> = Vec::with_capacity(wire.len());
                for edge in wire.iter() {
                    if let Some(pieces) = replacements.get(&edge.id()) {
                        if edge.orientation() {
                            edges.extend(pieces.iter().cloned());
                        } else {
                            edges.extend(pieces.iter().rev().map(|e| e.inverse()));
                        }
                    } else {
                        edges.push(edge.clone());
                    }
                }
                Wire::from(edges)
            })
            .collect();
        let mut new_face = Face::new_unchecked(wires, face.surface());
        if !face.orientation() {
            new_face.invert();
        }
        rebuilt.push(new_face);
    }
    sew(&rebuilt, tol)
}
