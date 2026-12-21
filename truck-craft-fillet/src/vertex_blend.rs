//! Simultaneous three-edge vertex blends (`VertexJunction`).
//!
//! A plain chain fillet processes edges one after another. When three selected
//! edges meet at one convex vertex, the first chain's miter cuts away the
//! third edge before its own strip is built, so this module resolves the
//! whole corner in one surgery instead.
//!
//! Scope of this phase: a degree-three vertex whose three selected edges are
//! straight and lie on three mutually orthogonal planar faces (a box corner),
//! with any positive radius per edge. Degree four and curved intersections
//! keep returning [`FilletError::VertexBlendUnsupported`].
//!
//! ## Geometry
//!
//! Write `V` for the vertex and `e_0, e_1, e_2` for the unit edge directions
//! leaving it. Face `F_i` is the plane through `V` with outward normal `-e_i`
//! and contains the other two edges. Each edge `i` has radius `r_i`.
//!
//! All three cylindrical strips stop at the common station `S` along their
//! edge (`S = max r_i` for unequal radii, `S = r` when all radii agree).
//! Cylinder `i` has axis `V + r_i (e_j + e_k) + t e_i`; its corner arc `A_i`
//! is a quarter circle of radius `r_i` in the plane `t = S`, running from the
//! rail on face `j` to the rail on face `k`. At the far vertex `W_i` the strip
//! ends with the matching quarter arc `D_i` in the plane `t = L_i`.
//!
//! Rail `R_{i,a}` is the straight contact line on face `a` between the corner
//! vertex `P_{i,a}` and the far vertex `E_{i,a}`. On face `F_a`, the two rails
//! are joined at the corner by the setback segment `S_a`; when the three
//! radii agree, `P` merges pairwise into the three tangent points of the
//! rolling-ball sphere and the setback segments vanish.
//!
//! The gap between the three corner arcs is closed by three bicubic Coons
//! patches (built with [`BsplineSurface::gordon`]) that share their internal
//! edges and a common centre point. When the radii are equal this is the
//! spherical triangle of the rolling ball; with unequal radii the same layout
//! gives the setback blend with exact shared boundary curves.
//!
//! ## Invariants
//!
//! - Every new edge has one canonical [`Edge`] shared by both incident faces
//!   with opposite traversal direction, so the shell stays `Closed`.
//! - All boundary curves are exact rational arcs or lines lying on their
//!   carrier surfaces; no sampled approximations.
//! - Invalid input (non-planar or non-orthogonal faces, curved edges, a
//!   radius larger than the edge, non-convex orientation) returns an error
//!   before the shell is touched.

use std::collections::BTreeMap;

use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;

use super::error::FilletError;
use super::params::{FilletOptions, FilletProfile};
use super::types::*;

type Result<T> = std::result::Result<T, FilletError>;

const STRAIGHT_TOLERANCE: f64 = 1.0e-6;
const PLANAR_TOLERANCE: f64 = 1.0e-5;
const MERGE_TOLERANCE: f64 = 1.0e-7;
/// Unequal radii stop slightly past the largest radius so every setback
/// segment has non-zero length and the three Coons patches share full edges.
const UNEQUAL_SETBACK_MARGIN: f64 = 1.0e-2;

fn failed(context: &'static str) -> FilletError {
    FilletError::GeometryFailed { context }
}

/// A validated three-edge planar convex corner ready for surgery.
struct VertexJunction {
    vertex: Vertex,
    directions: [Vector3; 3],
    lengths: [f64; 3],
    radii: [f64; 3],
    station: f64,
    equal_radii: bool,
    selected_ids: [EdgeId; 3],
    corner_faces: [usize; 3],
    end_faces: [usize; 3],
    far_vertices: [Vertex; 3],
    neighbor_edges: [[Option<Edge>; 3]; 3],
}

/// Entry point from `fillet_edges`: handles a single three-edge corner.
///
/// Returns `Ok(false)` when the selected edges do not form a vertex cluster,
/// `Err(FilletError::VertexBlendUnsupported)` when a cluster needs a feature
/// this phase does not implement, and `Ok(true)` after the shell has been
/// updated in place.
pub(super) fn try_fillet_vertex_blend(
    shell: &mut Shell,
    edge_entries: &[(EdgeId, f64)],
    options: &FilletOptions,
) -> Result<bool> {
    if !matches!(options.profile, FilletProfile::Round) {
        return Err(FilletError::VertexBlendUnsupported);
    }
    if edge_entries.len() != 3 {
        return Err(FilletError::VertexBlendUnsupported);
    }
    let mut cluster_edges: Vec<Edge> = Vec::with_capacity(3);
    for &(edge_id, _) in edge_entries {
        let edge = shell
            .edge_iter()
            .find(|edge| edge.id() == edge_id)
            .ok_or(FilletError::EdgeNotFound)?;
        if cluster_edges.iter().any(|known| known.id() == edge_id) {
            return Err(FilletError::VertexBlendUnsupported);
        }
        cluster_edges.push(edge);
    }
    // All three edges must meet at one common vertex.
    let endpoints: Vec<[VertexId; 2]> = cluster_edges
        .iter()
        .map(|edge| {
            let (front, back) = edge.ends();
            [front.id(), back.id()]
        })
        .collect();
    let common = [endpoints[0][0], endpoints[0][1]]
        .into_iter()
        .find(|vertex| endpoints[1].contains(vertex) && endpoints[2].contains(vertex))
        .ok_or(FilletError::VertexBlendUnsupported)?;
    // Every far endpoint must be distinct and incident to only its own edge.
    let mut far = Vec::with_capacity(3);
    for endpoints_pair in &endpoints {
        let other = if endpoints_pair[0] == common {
            endpoints_pair[1]
        } else {
            endpoints_pair[0]
        };
        if far.contains(&other) {
            return Err(FilletError::VertexBlendUnsupported);
        }
        far.push(other);
    }
    let junction = VertexJunction::analyze(shell, common, &cluster_edges, edge_entries)?;
    let updated = junction.apply(shell)?;
    *shell = updated;
    Ok(true)
}

impl VertexJunction {
    fn analyze(
        shell: &Shell,
        vertex_id: VertexId,
        edges: &[Edge],
        edge_entries: &[(EdgeId, f64)],
    ) -> Result<Self> {
        // Order the three edges deterministically by the selected input order
        // (then by a geometric tiebreak that does not depend on memory ids).
        let mut ordered: Vec<(Edge, f64)> = edges
            .iter()
            .map(|edge| {
                let radius = edge_entries
                    .iter()
                    .find(|(edge_id, _)| edge_id == &edge.id())
                    .map(|(_, radius)| *radius)
                    .ok_or(FilletError::EdgeNotFound)?;
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(FilletError::GeometryFailed {
                        context: "vertex blend radius must be finite and positive",
                    });
                }
                Ok((edge.clone(), radius))
            })
            .collect::<Result<_>>()?;
        let key = |edge: &Edge, radius: f64| -> [u64; 7] {
            let (front, back) = edge.ends();
            [
                radius.to_bits(),
                front.point().x.to_bits(),
                front.point().y.to_bits(),
                front.point().z.to_bits(),
                back.point().x.to_bits(),
                back.point().y.to_bits(),
                back.point().z.to_bits(),
            ]
        };
        ordered.sort_by_key(|(edge, radius)| key(edge, *radius));

        let vertex = shell
            .edge_iter()
            .find_map(|edge| {
                let (front, back) = edge.ends();
                if front.id() == vertex_id {
                    Some(front.clone())
                } else if back.id() == vertex_id {
                    Some(back.clone())
                } else {
                    None
                }
            })
            .ok_or(FilletError::EdgeNotFound)?;
        let v = vertex.point();

        let mut directions = [Vector3::zero(); 3];
        let mut lengths = [0.0; 3];
        let mut radii = [0.0; 3];
        let mut far_vertices = Vec::with_capacity(3);
        let mut selected_ids = [edges[0].id(); 3];
        for i in 0..3 {
            let (edge, radius) = &ordered[i];
            let (front, back) = edge.ends();
            let far = if front.id() == vertex_id {
                back
            } else if back.id() == vertex_id {
                front
            } else {
                return Err(FilletError::VertexBlendUnsupported);
            };
            let delta = far.point() - v;
            let length = delta.magnitude();
            if !length.is_finite() || length <= TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
            let direction = delta / length;
            // The edge curve must be the straight segment from V to far.
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for k in 0..=4 {
                let t = t0 + (t1 - t0) * k as f64 / 4.0;
                let point = curve.subs(t);
                let along = (point - v).dot(direction);
                let off = (point - v) - along * direction;
                if off.magnitude() > STRAIGHT_TOLERANCE * length.max(1.0) {
                    return Err(FilletError::VertexBlendUnsupported);
                }
            }
            directions[i] = direction;
            lengths[i] = length;
            radii[i] = *radius;
            far_vertices.push(far.clone());
            selected_ids[i] = edge.id();
        }
        for i in 0..3 {
            for j in (i + 1)..3 {
                if directions[i].dot(directions[j]).abs() > STRAIGHT_TOLERANCE {
                    return Err(FilletError::VertexBlendUnsupported);
                }
            }
        }

        let edge_face_map = build_face_map(shell);
        let mut corner_faces = [usize::MAX; 3];
        let mut unique_faces = Vec::new();
        for &selected_id in &selected_ids {
            let faces = edge_face_map
                .get(&selected_id)
                .ok_or(FilletError::EdgeNotFound)?;
            if faces.len() != 2 {
                return Err(FilletError::NonManifoldEdge(faces.len()));
            }
            for &face in faces {
                if !unique_faces.contains(&face) {
                    unique_faces.push(face);
                }
            }
        }
        if unique_faces.len() != 3 {
            return Err(FilletError::VertexBlendUnsupported);
        }
        for i in 0..3 {
            let adjacent = edge_face_map
                .get(&selected_ids[i])
                .ok_or(FilletError::EdgeNotFound)?;
            let opposite = unique_faces
                .iter()
                .copied()
                .find(|face| !adjacent.contains(face))
                .ok_or(FilletError::VertexBlendUnsupported)?;
            corner_faces[i] = opposite;
        }
        // Validate planarity, outward orientation and convexity of F_i.
        for i in 0..3 {
            let face = &shell[corner_faces[i]];
            let normal = planar_outward_normal(face, v)?;
            if (normal + directions[i]).magnitude() > PLANAR_TOLERANCE {
                return Err(FilletError::VertexBlendUnsupported);
            }
        }
        if corner_faces[0] == corner_faces[1]
            || corner_faces[1] == corner_faces[2]
            || corner_faces[0] == corner_faces[2]
        {
            return Err(FilletError::VertexBlendUnsupported);
        }

        // Far faces and neighbour edges at each W_i.
        let mut end_faces = [usize::MAX; 3];
        let mut neighbor_edges: [[Option<Edge>; 3]; 3] = Default::default();
        let vertex_faces = build_vertex_faces(shell);
        for i in 0..3 {
            let far = &far_vertices[i];
            let adjacent_faces = [corner_faces[(i + 1) % 3], corner_faces[(i + 2) % 3]];
            let far_faces = vertex_faces
                .get(&far.id())
                .ok_or(FilletError::VertexBlendUnsupported)?;
            let end_face = far_faces
                .iter()
                .copied()
                .find(|face| !adjacent_faces.contains(face) && *face != corner_faces[i])
                .ok_or(FilletError::VertexBlendUnsupported)?;
            if corner_faces.contains(&end_face) || end_faces.contains(&end_face) {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let end_normal = planar_outward_normal(&shell[end_face], far.point())?;
            if (end_normal - directions[i]).magnitude() > PLANAR_TOLERANCE {
                return Err(FilletError::VertexBlendUnsupported);
            }
            if !all_vertices_on_plane(&shell[end_face], far.point(), directions[i], lengths[i]) {
                return Err(FilletError::VertexBlendUnsupported);
            }
            end_faces[i] = end_face;
            for a in [(i + 1) % 3, (i + 2) % 3] {
                let neighbor = shell[corner_faces[a]]
                    .edge_iter()
                    .find(|edge| {
                        let (front, back) = edge.ends();
                        (front.id() == far.id() || back.id() == far.id())
                            && !selected_ids.contains(&edge.id())
                    })
                    .ok_or(FilletError::VertexBlendUnsupported)?;
                // The neighbour edge must also be a straight segment.
                let (nf, nb) = neighbor.ends();
                let other = if nf.id() == far.id() { nb } else { nf };
                let chord = other.point() - far.point();
                let chord_length = chord.magnitude();
                if chord_length <= TOLERANCE {
                    return Err(FilletError::DegenerateEdge);
                }
                let axis = chord / chord_length;
                let curve = neighbor.oriented_curve();
                let (t0, t1) = curve.range_tuple();
                for k in 0..=2 {
                    let t = t0 + (t1 - t0) * k as f64 / 2.0;
                    let point = curve.subs(t);
                    let along = (point - far.point()).dot(axis);
                    let off = (point - far.point()) - along * axis;
                    if off.magnitude() > STRAIGHT_TOLERANCE * chord_length.max(1.0) {
                        return Err(FilletError::VertexBlendUnsupported);
                    }
                }
                neighbor_edges[i][a] = Some(neighbor.clone());
            }
        }
        for (i, far) in far_vertices.iter().enumerate() {
            for (j, other) in far_vertices.iter().enumerate().skip(i + 1) {
                if far.id() == other.id() {
                    return Err(FilletError::VertexBlendUnsupported);
                }
                let _ = j;
            }
        }

        // Every edge must hold a strip; reject before touching the shell.
        for i in 0..3 {
            if lengths[i] < 2.0 * radii[i] {
                return Err(FilletError::DegenerateEdge);
            }
        }

        let max_radius = radii.iter().copied().fold(0.0_f64, f64::max);
        let min_radius = radii.iter().copied().fold(f64::INFINITY, f64::min);
        let equal_radii = (max_radius - min_radius) <= 1.0e-9 * max_radius.max(1.0);
        let station = if equal_radii {
            max_radius
        } else {
            max_radius * (1.0 + UNEQUAL_SETBACK_MARGIN)
        };
        if lengths.iter().any(|length| station >= *length - TOLERANCE) {
            return Err(FilletError::DegenerateEdge);
        }

        Ok(Self {
            vertex,
            directions,
            lengths,
            radii,
            station,
            equal_radii,
            selected_ids,
            corner_faces,
            end_faces,
            far_vertices: far_vertices
                .try_into()
                .map_err(|_| failed("far vertices"))?,
            neighbor_edges,
        })
    }

    fn point(&self, coordinates: [f64; 3]) -> Point3 {
        let origin = self.vertex.point();
        origin
            + self.directions[0] * coordinates[0]
            + self.directions[1] * coordinates[1]
            + self.directions[2] * coordinates[2]
    }

    fn apply(&self, shell: &Shell) -> Result<Shell> {
        let mut pool = VertexPool::new(self.vertex.point());
        // Corner endpoints P_{i,a} for i != a.
        // Fill the diagonal slots with the origin vertex; they are never
        // referenced by the i != a loops below.
        let placeholder = pool.vertex(self.vertex.point());
        let mut p: [[Vertex; 3]; 3] = std::array::from_fn(|_| {
            [
                placeholder.clone(),
                placeholder.clone(),
                placeholder.clone(),
            ]
        });
        for i in 0..3 {
            for a in 0..3 {
                if i == a {
                    continue;
                }
                let other = 3 - i - a;
                let mut coords = [0.0; 3];
                coords[i] = self.station;
                coords[a] = 0.0;
                coords[other] = self.radii[i];
                p[i][a] = pool.vertex(self.point(coords));
            }
        }
        // End vertices E_{i,a} at station L_i.
        let mut e: [[Vertex; 3]; 3] = std::array::from_fn(|_| {
            [
                placeholder.clone(),
                placeholder.clone(),
                placeholder.clone(),
            ]
        });
        for i in 0..3 {
            for a in 0..3 {
                if i == a {
                    continue;
                }
                let other = 3 - i - a;
                let mut coords = [0.0; 3];
                coords[i] = self.lengths[i];
                coords[a] = 0.0;
                coords[other] = self.radii[i];
                e[i][a] = pool.vertex(self.point(coords));
            }
        }

        // Center of the corner blend.
        let mean_radius = self.radii.iter().sum::<f64>() / 3.0;
        let center_factor = (1.0 - 1.0 / 3.0_f64.sqrt()) * mean_radius;
        let center = pool.vertex(self.point([center_factor; 3]));

        // Rails R_{i,a}: canonical P_{i,a} -> E_{i,a}.
        let mut rails: [[Option<Edge>; 3]; 3] = std::array::from_fn(|_| [None, None, None]);
        for i in 0..3 {
            for a in 0..3 {
                if i == a {
                    continue;
                }
                rails[i][a] = Some(make_line_edge(&p[i][a], &e[i][a], "rail edge endpoints")?);
            }
        }

        // Setback connectors on face f: S_f from P_{f+1,f} -> P_{f+2,f}.
        let mut connectors: [Option<Edge>; 3] = Default::default();
        for f in 0..3 {
            let from = &p[(f + 1) % 3][f];
            let to = &p[(f + 2) % 3][f];
            if from.id() != to.id() {
                connectors[f] = Some(make_line_edge(from, to, "setback connector endpoints")?);
            }
        }

        // Full quarter arcs (used by cylinder surfaces) and edge arcs.
        let mut arc_full_cps: [Vec<Vector4>; 3] = Default::default();
        let mut arc_edges: [Option<Edge>; 3] = Default::default();
        let mut half_arcs: [[Option<Edge>; 2]; 3] = Default::default();
        let mut mid_vertices: [Option<Vertex>; 3] = Default::default();
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let center_s = self.point({
                let mut c = [0.0; 3];
                c[i] = self.station;
                c[j] = self.radii[i];
                c[k] = self.radii[i];
                c
            });
            let cps = quarter_arc_control_points(
                center_s,
                self.radii[i],
                -self.directions[j],
                -self.directions[k],
            );
            arc_full_cps[i] = cps;
            if self.equal_radii {
                let mid_direction = (-(self.directions[j] + self.directions[k])).normalize();
                let mid_point = center_s + mid_direction * self.radii[i];
                let mid = pool.vertex(mid_point);
                mid_vertices[i] = Some(mid.clone());
                let first =
                    rational_arc_curve(center_s, self.radii[i], -self.directions[j], mid_direction);
                let second =
                    rational_arc_curve(center_s, self.radii[i], mid_direction, -self.directions[k]);
                half_arcs[i][0] = Some(make_curve_edge(&p[i][j], &mid, first, "first half arc")?);
                half_arcs[i][1] = Some(make_curve_edge(&mid, &p[i][k], second, "second half arc")?);
            } else {
                let full = rational_arc_curve(
                    center_s,
                    self.radii[i],
                    -self.directions[j],
                    -self.directions[k],
                );
                arc_edges[i] = Some(make_curve_edge(&p[i][j], &p[i][k], full, "corner arc")?);
            }
        }

        // Far end arcs D_i: canonical E_{i,j} -> E_{i,k}.
        let mut end_arcs: [Option<Edge>; 3] = Default::default();
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let center_l = self.point({
                let mut c = [0.0; 3];
                c[i] = self.lengths[i];
                c[j] = self.radii[i];
                c[k] = self.radii[i];
                c
            });
            let curve = rational_arc_curve(
                center_l,
                self.radii[i],
                -self.directions[j],
                -self.directions[k],
            );
            end_arcs[i] = Some(make_curve_edge(&e[i][j], &e[i][k], curve, "end arc")?);
        }

        // Internal spokes for the Coons patches.
        let mut spokes: [Option<Edge>; 3] = Default::default();
        if self.equal_radii {
            for i in 0..3 {
                let mid = mid_vertices[i]
                    .as_ref()
                    .ok_or_else(|| failed("arc midpoint"))?;
                spokes[i] = Some(make_line_edge(mid, &center, "patch spoke")?);
            }
        } else {
            // Spoke_i joins P_{i,(i+1)%3} to the centre.
            for i in 0..3 {
                spokes[i] = Some(make_line_edge(&p[i][(i + 1) % 3], &center, "patch spoke")?);
            }
        }

        // Corner Coons patches.
        let mut patch_faces = Vec::new();
        for i in 0..3 {
            let (edge_loop, corners): (Vec<Edge>, [Point3; 4]) = if self.equal_radii {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                let prev = (i + 2) % 3;
                let half_first = half_arcs[i][0]
                    .as_ref()
                    .ok_or_else(|| failed("first half arc"))?;
                let half_second = half_arcs[prev][1]
                    .as_ref()
                    .ok_or_else(|| failed("previous half arc"))?;
                let mid_next = mid_vertices[i]
                    .as_ref()
                    .ok_or_else(|| failed("arc midpoint"))?;
                let mid_prev = mid_vertices[prev]
                    .as_ref()
                    .ok_or_else(|| failed("previous midpoint"))?;
                let spoke_next = spokes[i].as_ref().ok_or_else(|| failed("spoke"))?;
                let spoke_prev = spokes[prev].as_ref().ok_or_else(|| failed("spoke"))?;
                let _ = (j, k);
                (
                    vec![
                        half_first.clone(),
                        spoke_next.clone(),
                        spoke_prev.inverse(),
                        half_second.clone(),
                    ],
                    [
                        p[i][j].point(),
                        mid_next.point(),
                        center.point(),
                        mid_prev.point(),
                    ],
                )
            } else {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                let arc = arc_edges[i].as_ref().ok_or_else(|| failed("corner arc"))?;
                let connector = connectors[k]
                    .as_ref()
                    .ok_or_else(|| failed("setback connector"))?;
                let spoke_current = spokes[i].as_ref().ok_or_else(|| failed("spoke"))?;
                let spoke_next = spokes[(i + 1) % 3]
                    .as_ref()
                    .ok_or_else(|| failed("next spoke"))?;
                (
                    vec![
                        arc.clone(),
                        connector.clone(),
                        spoke_next.clone(),
                        spoke_current.inverse(),
                    ],
                    [
                        p[i][j].point(),
                        p[i][k].point(),
                        p[(i + 1) % 3][k].point(),
                        center.point(),
                    ],
                )
            };
            let surface = coons_patch(&edge_loop, &corners, &center)?;
            let interior = self.interior_point();
            let probe = |point: Point3| point - interior;
            patch_faces.push(make_oriented_face(
                edge_loop,
                surface,
                probe,
                "corner patch face",
            )?);
        }

        // Cylinder strip faces.
        let mut cylinder_faces = Vec::new();
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let surface = cylinder_surface(
                &arc_full_cps[i],
                self.directions[i] * (self.lengths[i] - self.station),
            );
            let mut face_loop = vec![
                rails[i][j]
                    .as_ref()
                    .ok_or_else(|| failed("rail"))?
                    .inverse(),
            ];
            if self.equal_radii {
                face_loop.push(
                    half_arcs[i][0]
                        .as_ref()
                        .ok_or_else(|| failed("arc"))?
                        .clone(),
                );
                face_loop.push(
                    half_arcs[i][1]
                        .as_ref()
                        .ok_or_else(|| failed("arc"))?
                        .clone(),
                );
            } else {
                face_loop.push(arc_edges[i].as_ref().ok_or_else(|| failed("arc"))?.clone());
            }
            face_loop.push(rails[i][k].as_ref().ok_or_else(|| failed("rail"))?.clone());
            face_loop.push(
                end_arcs[i]
                    .as_ref()
                    .ok_or_else(|| failed("end arc"))?
                    .inverse(),
            );
            let center_s = self.point({
                let mut c = [0.0; 3];
                c[i] = self.station;
                c[j] = self.radii[i];
                c[k] = self.radii[i];
                c
            });
            let axis_delta = self.directions[i] * (self.lengths[i] - self.station);
            let probe = move |point: Point3| point - (center_s + axis_delta * 0.5);
            cylinder_faces.push(make_oriented_face(
                face_loop,
                surface,
                probe,
                "cylinder face",
            )?);
        }

        // Rebuild the six existing faces touched by the corner surgery.
        let mut rebuilt: BTreeMap<usize, Face> = BTreeMap::new();
        // Neighbour edge shortening map.
        let mut shortened_neighbors: Vec<(EdgeId, VertexId, Edge)> = Vec::new();
        for i in 0..3 {
            let far = &self.far_vertices[i];
            for a in [(i + 1) % 3, (i + 2) % 3] {
                let old = self.neighbor_edges[i][a]
                    .as_ref()
                    .ok_or_else(|| failed("neighbor edge"))?;
                let (nf, nb) = old.ends();
                let other = if nf.id() == far.id() { nb } else { nf };
                let new_edge = make_line_edge(&e[i][a], other, "shortened neighbor edge")?;
                shortened_neighbors.push((old.id(), far.id(), new_edge));
            }
        }

        // Corner faces F_a.
        for a in 0..3 {
            let old_face = &shell[self.corner_faces[a]];
            let mut gaps: Vec<Edge> = Vec::new();
            if let Some(connector) = &connectors[a] {
                gaps.push(connector.clone());
            }
            let new_face = rebuild_face(old_face, &gaps, |old| {
                if let Some(i) = (0..3).find(|&i| self.selected_ids[i] == old.id()) {
                    let rail = rails[i][a]
                        .as_ref()
                        .ok_or_else(|| failed("corner face rail"))?;
                    if old.front().id() == self.vertex.id() {
                        Ok(rail.clone())
                    } else {
                        Ok(rail.inverse())
                    }
                } else if let Some((_, far_id, new_edge)) = shortened_neighbors
                    .iter()
                    .find(|(old_id, _, _)| old_id == &old.id())
                {
                    if old.front().id() == *far_id {
                        Ok(new_edge.clone())
                    } else {
                        Ok(new_edge.inverse())
                    }
                } else {
                    Ok(old.clone())
                }
            })?;
            rebuilt.insert(self.corner_faces[a], new_face);
        }
        // End faces G_i.
        for i in 0..3 {
            let old_face = &shell[self.end_faces[i]];
            let mut gaps = vec![
                end_arcs[i]
                    .as_ref()
                    .ok_or_else(|| failed("end arc"))?
                    .clone(),
            ];
            let arc = gaps.remove(0);
            let new_face = rebuild_face(old_face, &[arc], |old| {
                if let Some((_, far_id, new_edge)) = shortened_neighbors
                    .iter()
                    .find(|(old_id, _, _)| old_id == &old.id())
                {
                    if old.front().id() == *far_id {
                        Ok(new_edge.clone())
                    } else {
                        Ok(new_edge.inverse())
                    }
                } else {
                    Ok(old.clone())
                }
            })?;
            rebuilt.insert(self.end_faces[i], new_face);
        }

        let mut result = shell.clone();
        for (index, face) in rebuilt {
            result[index] = face;
        }
        result.extend(cylinder_faces);
        result.extend(patch_faces);
        if result.shell_condition() != ShellCondition::Closed {
            return Err(failed("vertex blend produced a non-closed shell"));
        }
        Ok(result)
    }

    fn interior_point(&self) -> Point3 {
        let mut c = [0.0; 3];
        for i in 0..3 {
            c[i] = self.lengths[i] * 0.5;
        }
        self.point(c)
    }
}

/// Builds the quarter-circle rational quadratic control points from `start`
/// direction to `end` direction around `center` at `radius`.
fn quarter_arc_control_points(
    center: Point3,
    radius: f64,
    start: Vector3,
    end: Vector3,
) -> Vec<Vector4> {
    let start = start.normalize();
    let end = end.normalize();
    let dot = start.dot(end).clamp(-1.0, 1.0);
    let half_weight = ((1.0 + dot) * 0.5).sqrt();
    let tangent = center + (start + end) * (radius / (1.0 + dot));
    let p0 = center + start * radius;
    let p1 = center + end * radius;
    vec![
        Vector4::new(p0.x, p0.y, p0.z, 1.0),
        Vector4::new(
            tangent.x * half_weight,
            tangent.y * half_weight,
            tangent.z * half_weight,
            half_weight,
        ),
        Vector4::new(p1.x, p1.y, p1.z, 1.0),
    ]
}

fn rational_arc_curve(
    center: Point3,
    radius: f64,
    start: Vector3,
    end: Vector3,
) -> NurbsCurve<Vector4> {
    let cps = quarter_arc_control_points(center, radius, start, end);
    NurbsCurve::new(BsplineCurve::new(KnotVector::bezier_knot(2), cps))
}

fn line_curve(from: Point3, to: Point3) -> NurbsCurve<Vector4> {
    NurbsCurve::new(BsplineCurve::new(
        KnotVector::bezier_knot(1),
        vec![
            Vector4::new(from.x, from.y, from.z, 1.0),
            Vector4::new(to.x, to.y, to.z, 1.0),
        ],
    ))
}

fn make_line_edge(from: &Vertex, to: &Vertex, context: &'static str) -> Result<Edge> {
    let curve = line_curve(from.point(), to.point());
    make_curve_edge(from, to, curve, context)
}

fn make_curve_edge(
    from: &Vertex,
    to: &Vertex,
    curve: NurbsCurve<Vector4>,
    context: &'static str,
) -> Result<Edge> {
    consistent_edge(from, to, Curve::NurbsCurve(curve)).ok_or(failed(context))
}

/// Builds a rational cylinder strip from an arc control polygon at station S,
/// translating the second row by `axis_delta` along the edge.
fn cylinder_surface(arc_cps_at_start: &[Vector4], axis_delta: Vector3) -> NurbsSurface<Vector4> {
    let row0 = arc_cps_at_start.to_vec();
    let row1 = arc_cps_at_start
        .iter()
        .map(|cp| {
            Vector4::new(
                cp.x + axis_delta.x * cp.w,
                cp.y + axis_delta.y * cp.w,
                cp.z + axis_delta.z * cp.w,
                cp.w,
            )
        })
        .collect();
    let surface = BsplineSurface::new(
        (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
        vec![row0, row1],
    );
    NurbsSurface::new(surface)
}

fn edge_rational_curve(edge: &Edge) -> Result<BsplineCurve<Vector4>> {
    match edge.oriented_curve() {
        Curve::NurbsCurve(curve) => Ok(curve.into()),
        _ => Err(failed("blend edge is not a rational NURBS curve")),
    }
}

/// Builds a Coons patch from a four-edge boundary loop `P0->P1->P2->P3->P0`.
fn coons_patch(
    loop_edges: &[Edge],
    corners: &[Point3; 4],
    _center: &Vertex,
) -> Result<NurbsSurface<Vector4>> {
    if loop_edges.len() != 4 {
        return Err(failed("coons patch loop"));
    }
    let c0 = edge_rational_curve(&loop_edges[0])?;
    let c1 = edge_rational_curve(&loop_edges[1])?;
    let c2 = edge_rational_curve(&loop_edges[2])?;
    let c3 = edge_rational_curve(&loop_edges[3])?;
    let mut top = c2;
    top.invert();
    let mut left = c3;
    left.invert();
    // c0: P0->P1 (bottom), right: c1 P1->P2, top: P3->P2, left: P0->P3.
    let point = |p: Point3| Vector4::new(p.x, p.y, p.z, 1.0);
    let patch = BsplineSurface::gordon(
        vec![c0, top],
        vec![left, c1],
        &[
            vec![point(corners[0]), point(corners[1])],
            vec![point(corners[3]), point(corners[2])],
        ],
    );
    Ok(NurbsSurface::new(patch))
}

/// Builds a face from an outward surface and a boundary loop.
///
/// The surface is swapped if its normal disagrees with `outward_probe` at the
/// parameter centre, then the loop is reversed when its winding disagrees.
fn make_oriented_face(
    mut loop_edges: Vec<Edge>,
    mut surface: NurbsSurface<Vector4>,
    outward_probe: impl Fn(Point3) -> Vector3,
    context: &'static str,
) -> Result<Face> {
    let (u0, u1) = surface.range_tuple().0;
    let (v0, v1) = surface.range_tuple().1;
    let center_u = (u0 + u1) * 0.5;
    let center_v = (v0 + v1) * 0.5;
    let sample = surface.subs(center_u, center_v);
    let mut normal = surface.normal(center_u, center_v).normalize();
    if normal.dot(outward_probe(sample)) < 0.0 {
        surface.invert();
        let (u0, u1) = surface.range_tuple().0;
        let (v0, v1) = surface.range_tuple().1;
        normal = surface.normal((u0 + u1) * 0.5, (v0 + v1) * 0.5).normalize();
    }
    let mut newell = Vector3::zero();
    let mut points = Vec::new();
    for edge in &loop_edges {
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        for k in 0..=2 {
            let t = t0 + (t1 - t0) * k as f64 / 2.0;
            points.push(curve.subs(t));
        }
    }
    for i in 0..points.len() {
        let a = points[i].to_vec();
        let b = points[(i + 1) % points.len()].to_vec();
        newell += a.cross(b);
    }
    if newell.dot(normal) < 0.0 {
        loop_edges.reverse();
        loop_edges.iter_mut().for_each(|edge| {
            edge.invert();
        });
    }
    if loop_edges.is_empty() {
        return Err(failed(context));
    }
    let wire: Wire = loop_edges.into();
    Face::try_new(vec![wire], surface).map_err(|_| failed(context))
}

/// Rebuilds a face's wires through an edge replacement map, closing gaps with
/// the supplied replacement edges (for the setback connector and end arc).
fn rebuild_face(
    face: &Face,
    gap_edges: &[Edge],
    map: impl Fn(&Edge) -> Result<Edge>,
) -> Result<Face> {
    let mut new_wires: Vec<Wire> = Vec::new();
    for wire in face.boundaries() {
        let edges: Vec<Edge> = wire.edge_iter().map(&map).collect::<Result<Vec<_>>>()?;
        if edges.is_empty() {
            return Err(failed("empty boundary wire"));
        }
        let mut with_gaps = Vec::with_capacity(edges.len() + 1);
        let n = edges.len();
        for i in 0..n {
            let current = &edges[i];
            with_gaps.push(current.clone());
            let end_id = current.back().id();
            let next_start_id = edges[(i + 1) % n].front().id();
            if end_id != next_start_id {
                let gap = gap_edges
                    .iter()
                    .find_map(|gap| {
                        if gap.front().id() == end_id && gap.back().id() == next_start_id {
                            Some(gap.clone())
                        } else if gap.back().id() == end_id && gap.front().id() == next_start_id {
                            Some(gap.inverse())
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| failed("unmatched vertex blend gap"))?;
                with_gaps.push(gap);
            }
        }
        new_wires.push(Wire::from(with_gaps));
    }
    Face::try_new(new_wires, face.oriented_surface()).map_err(|_| failed("rebuilt face"))
}

/// Vertex pool merging vertices that coincide within a small tolerance, so
/// that the equal-radius corner's tangent points are shared.
struct VertexPool {
    points: Vec<Point3>,
    vertices: Vec<Vertex>,
    tolerance: f64,
}

impl VertexPool {
    fn new(origin: Point3) -> Self {
        let tolerance = MERGE_TOLERANCE * origin.to_vec().magnitude().max(1.0);
        Self {
            points: Vec::new(),
            vertices: Vec::new(),
            tolerance,
        }
    }

    fn vertex(&mut self, point: Point3) -> Vertex {
        if let Some(index) = self
            .points
            .iter()
            .position(|known| (*known - point).magnitude() <= self.tolerance)
        {
            return self.vertices[index].clone();
        }
        let vertex = Vertex::new(point);
        self.points.push(point);
        self.vertices.push(vertex.clone());
        vertex
    }
}

fn build_face_map(shell: &Shell) -> std::collections::HashMap<EdgeId, Vec<usize>> {
    let mut map: std::collections::HashMap<EdgeId, Vec<usize>> = std::collections::HashMap::new();
    shell.iter().enumerate().for_each(|(face_index, face)| {
        face.edge_iter().for_each(|edge| {
            let entry = map.entry(edge.id()).or_default();
            if !entry.contains(&face_index) {
                entry.push(face_index);
            }
        });
    });
    map
}

fn build_vertex_faces(shell: &Shell) -> std::collections::HashMap<VertexId, Vec<usize>> {
    let mut map: std::collections::HashMap<VertexId, Vec<usize>> = std::collections::HashMap::new();
    shell.iter().enumerate().for_each(|(face_index, face)| {
        face.edge_iter().for_each(|edge| {
            let (front, back) = edge.ends();
            for vertex in [front, back] {
                let entry = map.entry(vertex.id()).or_default();
                if !entry.contains(&face_index) {
                    entry.push(face_index);
                }
            }
        });
    });
    map
}

/// Finds the outward unit normal of a planar face through `point`.
fn planar_outward_normal(face: &Face, point: Point3) -> Result<Vector3> {
    let surface = face.oriented_surface();
    let (u, v) = surface
        .search_nearest_parameter(point, None, 100)
        .or_else(|| surface.search_parameter(point, None, 100))
        .ok_or_else(|| failed("planar face parameter"))?;
    let (u0, u1) = surface.range_tuple().0;
    let (v0, v1) = surface.range_tuple().1;
    let du = ((u1 - u0) * 1.0e-4).max(1.0e-6);
    let dv = ((v1 - v0) * 1.0e-4).max(1.0e-6);
    let ua = (u - du).max(u0);
    let ub = (u + du).min(u1);
    let va = (v - dv).max(v0);
    let vb = (v + dv).min(v1);
    if (ub - ua).abs() <= TOLERANCE || (vb - va).abs() <= TOLERANCE {
        return Err(failed("degenerate planar parameter"));
    }
    let uder = (surface.subs(ub, v) - surface.subs(ua, v)) / (ub - ua);
    let vder = (surface.subs(u, vb) - surface.subs(u, va)) / (vb - va);
    let normal = uder.cross(vder);
    let magnitude = normal.magnitude();
    if !magnitude.is_finite() || magnitude <= TOLERANCE {
        return Err(failed("degenerate planar normal"));
    }
    let normal = normal / magnitude;
    if !surface_point_is_planar(&surface, point, normal) {
        return Err(FilletError::VertexBlendUnsupported);
    }
    Ok(normal)
}

fn surface_point_is_planar(
    surface: &NurbsSurface<Vector4>,
    origin: Point3,
    normal: Vector3,
) -> bool {
    let (u0, u1) = surface.range_tuple().0;
    let (v0, v1) = surface.range_tuple().1;
    for iu in 0..=4 {
        for iv in 0..=4 {
            let u = u0 + (u1 - u0) * iu as f64 / 4.0;
            let v = v0 + (v1 - v0) * iv as f64 / 4.0;
            let p = surface.subs(u, v);
            if normal.dot(p - origin).abs() > PLANAR_TOLERANCE * (u1 - u0).max(v1 - v0).max(1.0) {
                return false;
            }
        }
    }
    true
}

fn all_vertices_on_plane(face: &Face, origin: Point3, normal: Vector3, length: f64) -> bool {
    face.edge_iter().all(|edge| {
        let (front, back) = edge.ends();
        let distance = normal.dot(front.point() - origin).abs();
        let distance_back = normal.dot(back.point() - origin).abs();
        distance <= PLANAR_TOLERANCE * length.max(1.0)
            && distance_back <= PLANAR_TOLERANCE * length.max(1.0)
    })
}
