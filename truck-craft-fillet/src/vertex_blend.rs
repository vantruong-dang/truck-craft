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
//! are joined at the corner by the setback connector `S_a`, a rational
//! quadratic curve that leaves along the first rail direction and arrives
//! along the second; when the three radii agree, `P` merges pairwise into the
//! three tangent points of the rolling-ball sphere and the connectors vanish.
//!
//! The internal spokes are rational quadratic curves that leave each tangent
//! point inside the carrier tangent plane and meet at a common centre normal.
//! The gap between the three corner arcs is closed by three rational Bezier
//! patches: their boundary rows are the exact rational edge curves, and their
//! adjacent control rows are fitted by a truncated-SVD tangent fit so the
//! patch normal stays tangent to the adjacent cylinder, plane, and
//! neighbouring patch all along every boundary. The connector and spoke end
//! tangents are chosen perpendicular to the adjacent arc tangents, which is
//! the corner compatibility condition for a smooth tangent-continuous patch.
//! When the radii are equal the spokes are great-circle arcs of the rolling
//! ball sphere and the patches stay within the rolling-ball octant.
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
use std::f64::consts::PI;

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
/// segment has non-zero length and the three patches share full edges.
const UNEQUAL_SETBACK_MARGIN: f64 = 1.0e-2;
/// Polynomial degree of the rational corner patches. The interior degrees of
/// freedom of an adjacent control row per boundary give enough room to fit
/// tangent continuity along every arc, setback connector, and internal spoke.
const PATCH_DEGREE: usize = 7;

/// Rational quadratic spoke curve with the normal field shared by both
/// neighbouring patches.
struct SpokeCurve {
    cps: [Vector4; 3],
    start_normal: Vector3,
    end_normal: Vector3,
}

impl SpokeCurve {
    fn point_and_tangent(&self, t: f64) -> Result<(Point3, Vector3)> {
        let w = |i: usize| self.cps[i].w;
        let p = |i: usize| {
            Point3::new(
                self.cps[i].x / self.cps[i].w,
                self.cps[i].y / self.cps[i].w,
                self.cps[i].z / self.cps[i].w,
            )
        };
        let b0 = (1.0 - t) * (1.0 - t);
        let b1 = 2.0 * t * (1.0 - t);
        let b2 = t * t;
        let weight = b0 * w(0) + b1 * w(1) + b2 * w(2);
        if !(weight.is_finite() && weight > TOLERANCE) {
            return Err(failed("spoke curve weight"));
        }
        let position = (p(0).to_vec() * (b0 * w(0))
            + p(1).to_vec() * (b1 * w(1))
            + p(2).to_vec() * (b2 * w(2)))
            / weight;
        // Homogeneous derivative: H'(t) = 2[(1-t)(H1-H0) + t(H2-H1)].
        let d0 = self.cps[1] - self.cps[0];
        let d1 = self.cps[2] - self.cps[1];
        let h_derivative = d0 * (2.0 * (1.0 - t)) + d1 * (2.0 * t);
        let w_derivative = h_derivative.w;
        let derivative = Vector3::new(
            h_derivative.x - position.x * w_derivative,
            h_derivative.y - position.y * w_derivative,
            h_derivative.z - position.z * w_derivative,
        );
        Ok((Point3::new(position.x, position.y, position.z), derivative))
    }

    /// Unit normal perpendicular to the spoke tangent, blending the carrier
    /// normal at the hexagon endpoint into the common centre normal.
    fn normal_at(&self, t: f64) -> Vector3 {
        let (_, tangent) = match self.point_and_tangent(t) {
            Ok(value) => value,
            Err(_) => return self.start_normal,
        };
        let length = tangent.magnitude();
        if !(length.is_finite() && length > TOLERANCE) {
            return self.start_normal;
        }
        let unit_tangent = tangent / length;
        let blend = self.start_normal * (1.0 - t) + self.end_normal * t;
        let blend_length = blend.magnitude();
        if !(blend_length.is_finite() && blend_length > TOLERANCE) {
            return self.start_normal;
        }
        let base = blend / blend_length;
        let projected = base - unit_tangent * base.dot(unit_tangent);
        let projected_length = projected.magnitude();
        if !(projected_length.is_finite() && projected_length > TOLERANCE) {
            return base;
        }
        projected / projected_length
    }
}

fn homogeneous(point: Point3, weight: f64) -> Vector4 {
    Vector4::new(point.x * weight, point.y * weight, point.z * weight, weight)
}

fn dehomogenize(point: Vector4) -> Point3 {
    Point3::new(point.x / point.w, point.y / point.w, point.z / point.w)
}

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

    /// Axis point of cylinder `i` in the corner station plane.
    fn cylinder_center_at(&self, i: usize, station: f64) -> Point3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let mut coords = [0.0; 3];
        coords[i] = station;
        coords[j] = self.radii[i];
        coords[k] = self.radii[i];
        self.point(coords)
    }

    /// Common outward normal of the three patches at the centre point.
    fn center_normal(&self) -> Vector3 {
        let sum = self.directions[0] + self.directions[1] + self.directions[2];
        let length = sum.magnitude();
        if length.is_finite() && length > TOLERANCE {
            -sum / length
        } else {
            -self.directions[0]
        }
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
        // The connector leaves along the rail direction of cylinder f+1 and
        // arrives along the rail direction of cylinder f+2. That makes the
        // boundary tangent at each hexagon corner perpendicular to the arc
        // tangent there, which is required for a smooth tangent-continuous
        // patch (the curvature-symmetry condition at the corner).
        let mut connectors: [Option<Edge>; 3] = Default::default();
        for f in 0..3 {
            let u = (f + 1) % 3;
            let v = (f + 2) % 3;
            let from = &p[u][f];
            let to = &p[v][f];
            if from.id() != to.id() {
                let mut control_coords = [0.0; 3];
                control_coords[f] = 0.0;
                control_coords[u] = self.radii[v];
                control_coords[v] = self.radii[u];
                let control = self.point(control_coords);
                let curve = NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(2),
                    vec![
                        homogeneous(from.point(), 1.0),
                        homogeneous(control, 1.0),
                        homogeneous(to.point(), 1.0),
                    ],
                ));
                connectors[f] = Some(make_curve_edge(from, to, curve, "setback connector curve")?);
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

        let cylinder_centers: [Point3; 3] =
            std::array::from_fn(|i| self.cylinder_center_at(i, self.station));
        let center_normal = self.center_normal();

        // Internal spokes: rational quadratic curves tangent to the carrier
        // surfaces at the hexagon endpoints and to the common centre plane.
        let mut spokes: [Option<Edge>; 3] = Default::default();
        let mut spoke_curves: Vec<SpokeCurve> = Vec::with_capacity(3);
        if self.equal_radii {
            let radius = self.radii[0];
            let sphere_center = self.point([radius, radius, radius]);
            for i in 0..3 {
                let mid = mid_vertices[i]
                    .as_ref()
                    .ok_or_else(|| failed("arc midpoint"))?;
                let cps = great_circle_arc_cps(sphere_center, radius, mid.point(), center.point())?;
                let start_normal = (mid.point() - cylinder_centers[i]).normalize();
                let curve =
                    NurbsCurve::new(BsplineCurve::new(KnotVector::bezier_knot(2), cps.to_vec()));
                spokes[i] = Some(make_curve_edge(mid, &center, curve, "patch spoke")?);
                spoke_curves.push(SpokeCurve {
                    cps,
                    start_normal,
                    end_normal: center_normal,
                });
            }
        } else {
            for i in 0..3 {
                let start = &p[i][(i + 1) % 3];
                let n_start = -self.directions[(i + 1) % 3];
                let cps = spoke_curve_cps(start.point(), center.point(), n_start, center_normal)?;
                let curve =
                    NurbsCurve::new(BsplineCurve::new(KnotVector::bezier_knot(2), cps.to_vec()));
                spokes[i] = Some(make_curve_edge(start, &center, curve, "patch spoke")?);
                spoke_curves.push(SpokeCurve {
                    cps,
                    start_normal: n_start,
                    end_normal: center_normal,
                });
            }
        }
        let spoke_curves: [SpokeCurve; 3] = spoke_curves
            .try_into()
            .map_err(|_| failed("spoke curves"))?;

        // Corner rational Bezier patches with tangent-matched boundaries.
        let mut patch_faces = Vec::new();
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let (edge_loop, surface) = if self.equal_radii {
                let prev = k;
                let half_first = half_arcs[i][0]
                    .as_ref()
                    .ok_or_else(|| failed("first half arc"))?;
                let half_second = half_arcs[prev][1]
                    .as_ref()
                    .ok_or_else(|| failed("previous half arc"))?;
                let spoke_next = spokes[i].as_ref().ok_or_else(|| failed("spoke"))?;
                let spoke_prev = spokes[prev].as_ref().ok_or_else(|| failed("spoke"))?;
                let center_i = cylinder_centers[i];
                let center_k = cylinder_centers[prev];
                let spokes_ref = &spoke_curves;
                let bottom = move |_: f64, point: Point3| point - center_i;
                let right = move |t: f64, _: Point3| spokes_ref[i].normal_at(t);
                let top = move |t: f64, _: Point3| spokes_ref[prev].normal_at(t);
                let left = move |_: f64, point: Point3| point - center_k;
                let loop_edges = vec![
                    half_first.clone(),
                    spoke_next.clone(),
                    spoke_prev.inverse(),
                    half_second.clone(),
                ];
                let surface = g1_patch(&loop_edges, [&bottom, &right, &top, &left], None)?;
                (loop_edges, surface)
            } else {
                let arc = arc_edges[i].as_ref().ok_or_else(|| failed("corner arc"))?;
                let connector = connectors[k]
                    .as_ref()
                    .ok_or_else(|| failed("setback connector"))?;
                let spoke_current = spokes[i].as_ref().ok_or_else(|| failed("spoke"))?;
                let spoke_next = spokes[j].as_ref().ok_or_else(|| failed("next spoke"))?;
                let center_i = cylinder_centers[i];
                let plane_normal = -self.directions[k];
                let spokes_ref = &spoke_curves;
                let bottom = move |_: f64, point: Point3| point - center_i;
                let right = move |_: f64, _: Point3| plane_normal;
                let top = move |t: f64, _: Point3| spokes_ref[j].normal_at(1.0 - t);
                let left = move |t: f64, _: Point3| spokes_ref[i].normal_at(t);
                let loop_edges = vec![
                    arc.clone(),
                    connector.clone(),
                    spoke_next.clone(),
                    spoke_current.inverse(),
                ];
                let plane_offset = plane_normal.dot(self.vertex.point().to_vec());
                let surface = g1_patch(
                    &loop_edges,
                    [&bottom, &right, &top, &left],
                    Some((plane_normal, plane_offset)),
                )?;
                (loop_edges, surface)
            };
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

/// Rational quadratic control points of the great-circle arc on the sphere
/// `(center, radius)` from `start` to `end`.
fn great_circle_arc_cps(
    center: Point3,
    radius: f64,
    start: Point3,
    end: Point3,
) -> Result<[Vector4; 3]> {
    let a = (start - center) / radius;
    let b = (end - center) / radius;
    let dot = a.dot(b).clamp(-1.0, 1.0);
    if !dot.is_finite() || dot <= -1.0 + 1.0e-9 || !radius.is_finite() || radius <= TOLERANCE {
        return Err(failed("degenerate sphere arc"));
    }
    let tangent = center + (a + b) * (radius / (1.0 + dot));
    let weight = ((1.0 + dot) * 0.5).sqrt();
    Ok([
        homogeneous(start, 1.0),
        homogeneous(tangent, weight),
        homogeneous(end, 1.0),
    ])
}

/// Rational quadratic control points of a spoke from `start` to `end` whose
/// tangent at `start` lies in both carrier tangent planes and whose tangent at
/// `end` is perpendicular to `end_normal`.
fn spoke_curve_cps(
    start: Point3,
    end: Point3,
    start_normal: Vector3,
    end_normal: Vector3,
) -> Result<[Vector4; 3]> {
    let n1 = start_normal.normalize();
    let n2 = end_normal.normalize();
    let d1 = start.to_vec().dot(n1);
    let d2 = end.to_vec().dot(n2);
    let coupling = n1.dot(n2);
    let denominator = 1.0 - coupling * coupling;
    if !(denominator.is_finite() && denominator > 1.0e-9) {
        return Err(failed("degenerate spoke tangent planes"));
    }
    let base =
        n1 * ((d1 - d2 * coupling) / denominator) + n2 * ((d2 - d1 * coupling) / denominator);
    let axis = n1.cross(n2);
    let axis_length = axis.magnitude();
    if !(axis_length.is_finite() && axis_length > TOLERANCE) {
        return Err(failed("degenerate spoke axis"));
    }
    let axis = axis / axis_length;
    let midpoint = (start.to_vec() + end.to_vec()) * 0.5;
    let control = base + axis * (midpoint - base).dot(axis);
    let control_point = Point3::new(control.x, control.y, control.z);
    Ok([
        homogeneous(start, 1.0),
        homogeneous(control_point, 1.0),
        homogeneous(end, 1.0),
    ])
}

fn binomial(degree: usize, index: usize) -> f64 {
    let mut value = 1.0;
    for step in 0..index {
        value = value * (degree - step) as f64 / (step + 1) as f64;
    }
    value
}

fn bernstein_basis(degree: usize, t: f64) -> Vec<f64> {
    let complement = 1.0 - t;
    (0..=degree)
        .map(|index| {
            binomial(degree, index)
                * t.powi(index as i32)
                * complement.powi((degree - index) as i32)
        })
        .collect()
}

fn evaluate_homogeneous(cps: &[Vector4], basis: &[f64]) -> Vector4 {
    cps.iter()
        .zip(basis)
        .fold(Vector4::new(0.0, 0.0, 0.0, 0.0), |sum, (cp, weight)| {
            sum + *cp * *weight
        })
}

/// Returns the exact degree-`degree` rational Bezier control points of an edge
/// curve, oriented as the edge. Both linear and rational quadratic edges are
/// degree-elevated in homogeneous coordinates without sampling.
fn edge_bezier_cps(edge: &Edge, degree: usize) -> Result<Vec<Vector4>> {
    let curve = edge_rational_curve(edge)?;
    let (knot_vector, mut cps) = curve.destruct();
    let curve_degree = knot_vector.len() - cps.len() - 1;
    if knot_vector.len() != 2 * curve_degree + 2 || cps.len() != curve_degree + 1 {
        return Err(failed("patch boundary edge is not a Bezier curve"));
    }
    if curve_degree > degree {
        return Err(failed("patch boundary degree exceeds patch degree"));
    }
    if cps.iter().any(|cp| !(cp.w.is_finite() && cp.w > TOLERANCE)) {
        return Err(failed("non-positive boundary weight"));
    }
    while cps.len() - 1 < degree {
        let current_degree = cps.len() - 1;
        let next_degree = current_degree + 1;
        let mut elevated = Vec::with_capacity(next_degree + 1);
        elevated.push(cps[0]);
        for index in 1..=current_degree {
            let alpha = index as f64 / next_degree as f64;
            elevated.push(cps[index - 1] * alpha + cps[index] * (1.0 - alpha));
        }
        elevated.push(cps[current_degree]);
        cps = elevated;
    }
    Ok(cps)
}

fn smooth_weight(weight: f64) -> f64 {
    if weight.is_finite() && weight > 0.05 {
        weight
    } else {
        1.0
    }
}

/// Solves `A (target + delta) = rhs` for the minimum-norm correction `delta`
/// using a one-sided Jacobi SVD. Directions not constrained by tangency (the
/// tangential derivative components) keep their smooth target; near-null
/// Bernstein modes are truncated to keep the control net well behaved.
fn solve_tangent_linear_system(
    mut columns: Vec<Vec<f64>>,
    rhs: &[f64],
    target: &[f64],
) -> Result<Vec<f64>> {
    let columns_count = columns.len();
    let rows = rhs.len();
    if columns_count == 0 || rows == 0 {
        return Err(failed("empty tangent fit"));
    }
    let mut residual = rhs.to_vec();
    for (column, target_value) in columns.iter().zip(target) {
        for (row, value) in column.iter().enumerate() {
            residual[row] -= value * target_value;
        }
    }
    let mut right_vectors: Vec<Vec<f64>> = (0..columns_count)
        .map(|index| {
            let mut basis = vec![0.0; columns_count];
            basis[index] = 1.0;
            basis
        })
        .collect();
    let dot =
        |left: &[f64], right: &[f64]| -> f64 { left.iter().zip(right).map(|(a, b)| a * b).sum() };
    for _sweep in 0..60 {
        let mut worst = 0.0_f64;
        for left in 0..columns_count {
            for right in (left + 1)..columns_count {
                let alpha = dot(&columns[left], &columns[left]);
                let beta = dot(&columns[right], &columns[right]);
                let gamma = dot(&columns[left], &columns[right]);
                let scale = (alpha * beta).sqrt();
                if !(scale.is_finite() && scale > 0.0) {
                    continue;
                }
                let correlation = gamma.abs() / scale;
                if correlation > worst {
                    worst = correlation;
                }
                if correlation <= 1.0e-14 {
                    continue;
                }
                // Orthogonal rotation `up' = c up - s uq`, `uq' = s up + c uq`
                // zeroes the cross term; choose the smaller root for stability.
                let zeta = (beta - alpha) / (2.0 * gamma);
                let root = (1.0 + zeta * zeta).sqrt();
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + root)
                } else {
                    -1.0 / (-zeta + root)
                };
                let cosine = 1.0 / (1.0 + t * t).sqrt();
                let sine = cosine * t;
                let (left_column, right_column) = {
                    let (head, tail) = columns.split_at_mut(right);
                    (&mut head[left], &mut tail[0])
                };
                for row in 0..rows {
                    let old_left = left_column[row];
                    let old_right = right_column[row];
                    left_column[row] = cosine * old_left - sine * old_right;
                    right_column[row] = sine * old_left + cosine * old_right;
                }
                let (left_vector, right_vector) = {
                    let (head, tail) = right_vectors.split_at_mut(right);
                    (&mut head[left], &mut tail[0])
                };
                for row in 0..columns_count {
                    let old_left = left_vector[row];
                    let old_right = right_vector[row];
                    left_vector[row] = cosine * old_left - sine * old_right;
                    right_vector[row] = sine * old_left + cosine * old_right;
                }
            }
        }
        if worst <= 1.0e-14 {
            break;
        }
    }
    let singular_values: Vec<f64> = columns
        .iter()
        .map(|column| dot(column, column).sqrt())
        .collect();
    let largest = singular_values.iter().copied().fold(0.0_f64, f64::max);
    if !(largest.is_finite() && largest > 1.0e-12) {
        return Err(failed("rank-zero tangent fit"));
    }
    // Bernstein collocation modes with tiny singular values are high-order
    // control oscillations: applying them to cancel a sampled residual would
    // require enormous control point excursions. Truncate them; the remaining
    // singular subspace still carries the carrier tangency.
    let cutoff = largest * 1.0e-3;
    let mut delta = vec![0.0; columns_count];
    for (index, &sigma) in singular_values.iter().enumerate() {
        if !(sigma.is_finite() && sigma > cutoff) {
            continue;
        }
        let projection = dot(&columns[index], &residual) / (sigma * sigma);
        let right_vector = &right_vectors[index];
        for (slot, value) in delta.iter_mut().enumerate() {
            *value += projection * right_vector[slot];
        }
    }
    Ok(target
        .iter()
        .zip(&delta)
        .map(|(base, correction)| base + correction)
        .collect())
}

/// Solves for the homogeneous control points adjacent to one patch boundary
/// so that the transverse derivative stays perpendicular to the adjacent
/// carrier normal along the whole boundary:
/// `n(t) . sum_i B_i(t) w_i (p_i - S(t)) = 0`.
fn solve_tangent_controls(
    boundary: &[Vector4],
    normal: &dyn Fn(f64, Point3) -> Vector3,
    known: &[(usize, Vector4)],
    unknowns: &[(usize, f64, Point3)],
    point_constraints: &[(usize, Vector3, f64)],
) -> Result<Vec<Vector4>> {
    let degree = boundary.len() - 1;
    let known_map: BTreeMap<usize, Vector4> = known.iter().copied().collect();
    let weight_map: BTreeMap<usize, f64> = unknowns
        .iter()
        .map(|&(index, weight, _)| (index, weight))
        .collect();
    let target_map: BTreeMap<usize, Point3> = unknowns
        .iter()
        .map(|&(index, _, target)| (index, target))
        .collect();
    let unknown_indices: Vec<usize> = weight_map.keys().copied().collect();
    let variable_count = unknown_indices.len() * 3;
    let tangency_rows = variable_count + 8;
    let rows = tangency_rows + point_constraints.len();
    let mut columns_data = vec![vec![0.0; rows]; variable_count];
    let mut rhs = vec![0.0; rows];
    for row in 0..tangency_rows {
        let angle = PI * (row as f64 + 0.5) / rows as f64;
        let t = 0.5 * (1.0 - angle.cos());
        let basis = bernstein_basis(degree, t);
        let boundary_homogeneous = evaluate_homogeneous(boundary, &basis);
        if !(boundary_homogeneous.w.is_finite() && boundary_homogeneous.w > TOLERANCE) {
            return Err(failed("boundary weight evaluation"));
        }
        let surface_point = dehomogenize(boundary_homogeneous);
        let normal_vector = normal(t, surface_point);
        let normal_length = normal_vector.magnitude();
        if !(normal_length.is_finite() && normal_length > TOLERANCE) {
            return Err(failed("degenerate boundary normal"));
        }
        let mut total_weight = 0.0;
        let mut known_sum = Vector3::zero();
        for (index, basis_value) in basis.iter().copied().enumerate() {
            let weight = if let Some(cp) = known_map.get(&index) {
                cp.w
            } else {
                *weight_map
                    .get(&index)
                    .ok_or_else(|| failed("missing tangent control weight"))?
            };
            let coefficient = basis_value * weight;
            total_weight += coefficient;
            if let Some(cp) = known_map.get(&index) {
                known_sum += dehomogenize(*cp).to_vec() * coefficient;
            }
        }
        for (slot, &index) in unknown_indices.iter().enumerate() {
            let weight = weight_map[&index];
            let factor = basis[index] * weight;
            columns_data[3 * slot][row] = factor * normal_vector.x;
            columns_data[3 * slot + 1][row] = factor * normal_vector.y;
            columns_data[3 * slot + 2][row] = factor * normal_vector.z;
        }
        rhs[row] = normal_vector.dot(surface_point.to_vec() * total_weight - known_sum);
    }
    for (constraint_index, &(cp_index, constraint_normal, constraint_offset)) in
        point_constraints.iter().enumerate()
    {
        let slot = unknown_indices
            .iter()
            .position(|&index| index == cp_index)
            .ok_or_else(|| failed("point constraint on fixed control"))?;
        let row = tangency_rows + constraint_index;
        columns_data[3 * slot][row] = constraint_normal.x;
        columns_data[3 * slot + 1][row] = constraint_normal.y;
        columns_data[3 * slot + 2][row] = constraint_normal.z;
        rhs[row] = constraint_offset;
    }
    let mut target = vec![0.0; variable_count];
    for (slot, &index) in unknown_indices.iter().enumerate() {
        let point = target_map
            .get(&index)
            .ok_or_else(|| failed("missing tangent control target"))?;
        target[3 * slot] = point.x;
        target[3 * slot + 1] = point.y;
        target[3 * slot + 2] = point.z;
    }
    let solution = solve_tangent_linear_system(columns_data, &rhs, &target)?;
    let mut result = vec![Vector4::new(0.0, 0.0, 0.0, 1.0); degree + 1];
    for (&index, cp) in &known_map {
        result[index] = *cp;
    }
    for (slot, &index) in unknown_indices.iter().enumerate() {
        let position = Vector3::new(
            solution[3 * slot],
            solution[3 * slot + 1],
            solution[3 * slot + 2],
        );
        let weight = weight_map[&index];
        result[index] = Vector4::new(
            position.x * weight,
            position.y * weight,
            position.z * weight,
            weight,
        );
    }
    Ok(result)
}

fn corner_close(a: Vector4, b: Vector4, scale: f64) -> bool {
    (dehomogenize(a) - dehomogenize(b)).magnitude() <= 1.0e-6 * scale.max(1.0)
        && (a.w - b.w).abs() <= 1.0e-6
}

/// Builds a rational Bezier patch from a four-edge loop `Q0->Q1->Q2->Q3->Q0`
/// whose boundary rows are the exact rational edge curves and whose adjacent
/// control rows are tangent-matched to the carriers in `normals` (ordered
/// bottom, right, top, left).
fn g1_patch(
    loop_edges: &[Edge],
    normals: [&dyn Fn(f64, Point3) -> Vector3; 4],
    plane: Option<(Vector3, f64)>,
) -> Result<NurbsSurface<Vector4>> {
    if loop_edges.len() != 4 {
        return Err(failed("patch loop"));
    }
    let degree = PATCH_DEGREE;
    let bottom = edge_bezier_cps(&loop_edges[0], degree)?;
    let right = edge_bezier_cps(&loop_edges[1], degree)?;
    let mut top = edge_bezier_cps(&loop_edges[2], degree)?;
    top.reverse();
    let mut left = edge_bezier_cps(&loop_edges[3], degree)?;
    left.reverse();
    let scale = bottom
        .iter()
        .chain(right.iter())
        .chain(top.iter())
        .chain(left.iter())
        .map(|cp| dehomogenize(*cp).to_vec().magnitude())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    if !corner_close(bottom[0], left[0], scale)
        || !corner_close(bottom[degree], right[0], scale)
        || !corner_close(top[degree], right[degree], scale)
        || !corner_close(top[0], left[degree], scale)
    {
        return Err(failed("patch boundary corners do not meet"));
    }
    let corner00 = bottom[0];
    let corner10 = bottom[degree];
    let corner01 = top[0];
    let corner11 = top[degree];
    let mut net = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); degree + 1]; degree + 1];
    for (b, row) in net.iter_mut().enumerate() {
        let v = b as f64 / degree as f64;
        for (a, slot) in row.iter_mut().enumerate() {
            let u = a as f64 / degree as f64;
            let bilinear_corner = corner00 * ((1.0 - u) * (1.0 - v))
                + corner10 * (u * (1.0 - v))
                + corner01 * ((1.0 - u) * v)
                + corner11 * (u * v);
            *slot = bottom[a] * (1.0 - v) + top[a] * v + left[b] * (1.0 - u) + right[b] * u
                - bilinear_corner;
        }
    }
    net[0].clone_from_slice(&bottom);
    net[degree].clone_from_slice(&top);
    for (row, (&left_cp, &right_cp)) in net.iter_mut().zip(left.iter().zip(right.iter())) {
        row[0] = left_cp;
        row[degree] = right_cp;
    }
    // A plane boundary requires every adjacent control point (all Bernstein
    // coefficients of the transverse derivative) to lie in the plane, so the
    // corner-adjacent control points shared with the row solves carry the
    // same point constraint.
    let row_constraints: Vec<(usize, Vector3, f64)> = match plane {
        Some((normal, offset)) => vec![(degree - 1, normal, offset)],
        None => Vec::new(),
    };
    let none_constraints: Vec<(usize, Vector3, f64)> = Vec::new();
    // Bottom adjacent row (v = 1/degree).
    let bottom_unknown: Vec<(usize, f64, Point3)> = (1..degree)
        .map(|a| (a, smooth_weight(net[1][a].w), dehomogenize(net[1][a])))
        .collect();
    let bottom_row = solve_tangent_controls(
        &bottom,
        normals[0],
        &[(0, left[1]), (degree, right[1])],
        &bottom_unknown,
        &row_constraints,
    )?;
    net[1].clone_from_slice(&bottom_row);
    // Top adjacent row (v = (degree-1)/degree).
    let top_unknown: Vec<(usize, f64, Point3)> = (1..degree)
        .map(|a| {
            (
                a,
                smooth_weight(net[degree - 1][a].w),
                dehomogenize(net[degree - 1][a]),
            )
        })
        .collect();
    let top_row = solve_tangent_controls(
        &top,
        normals[2],
        &[(0, left[degree - 1]), (degree, right[degree - 1])],
        &top_unknown,
        &row_constraints,
    )?;
    net[degree - 1].clone_from_slice(&top_row);
    // Left adjacent column (u = 1/degree).
    let left_unknown: Vec<(usize, f64, Point3)> = (2..=degree - 2)
        .map(|b| (b, smooth_weight(net[b][1].w), dehomogenize(net[b][1])))
        .collect();
    let left_column = solve_tangent_controls(
        &left,
        normals[3],
        &[
            (0, net[0][1]),
            (1, net[1][1]),
            (degree - 1, net[degree - 1][1]),
            (degree, net[degree][1]),
        ],
        &left_unknown,
        &none_constraints,
    )?;
    for (b, row) in net.iter_mut().enumerate().take(degree - 1).skip(2) {
        row[1] = left_column[b];
    }
    // Right adjacent column (u = (degree-1)/degree).
    if let Some((plane_normal, plane_offset)) = plane {
        let squared = plane_normal.magnitude2();
        if !(squared.is_finite() && squared > TOLERANCE) {
            return Err(failed("degenerate plane constraint"));
        }
        for row in net.iter_mut() {
            let cp = row[degree - 1];
            let point = dehomogenize(cp);
            let normal_offset = (point.to_vec().dot(plane_normal) - plane_offset) / squared;
            let fixed = Point3::new(
                point.x - plane_normal.x * normal_offset,
                point.y - plane_normal.y * normal_offset,
                point.z - plane_normal.z * normal_offset,
            );
            let weight = if cp.w.is_finite() && cp.w > 0.05 {
                cp.w
            } else {
                1.0
            };
            row[degree - 1] =
                Vector4::new(fixed.x * weight, fixed.y * weight, fixed.z * weight, weight);
        }
    } else {
        let right_unknown: Vec<(usize, f64, Point3)> = (2..=degree - 2)
            .map(|b| {
                (
                    b,
                    smooth_weight(net[b][degree - 1].w),
                    dehomogenize(net[b][degree - 1]),
                )
            })
            .collect();
        let right_column = solve_tangent_controls(
            &right,
            normals[1],
            &[
                (0, net[0][degree - 1]),
                (1, net[1][degree - 1]),
                (degree - 1, net[degree - 1][degree - 1]),
                (degree, net[degree][degree - 1]),
            ],
            &right_unknown,
            &none_constraints,
        )?;
        for (b, row) in net.iter_mut().enumerate().take(degree - 1).skip(2) {
            row[degree - 1] = right_column[b];
        }
    }
    if net
        .iter()
        .flatten()
        .any(|cp| !(cp.w.is_finite() && cp.w > TOLERANCE))
    {
        return Err(failed("non-positive fitted patch weight"));
    }
    let knot_vector = KnotVector::bezier_knot(degree);
    // `BsplineSurface` indexes control points as `[u][v]`; `net` is stored
    // as `[b][a]` with `b` the v-index, so transpose when handing it over.
    let control_points: Vec<Vec<Vector4>> = (0..=degree)
        .map(|a| (0..=degree).map(|b| net[b][a]).collect())
        .collect();
    let surface = BsplineSurface::new((knot_vector.clone(), knot_vector), control_points);
    Ok(NurbsSurface::new(surface))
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
