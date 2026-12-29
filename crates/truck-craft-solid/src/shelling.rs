//! Solid shelling and thickening.
//!
//! `shell_solid` hollows a closed B-rep solid inward by `thickness`, leaving the
//! selected `open_faces` removed so the cavity stays open. The sign convention
//! is fixed: positive `thickness` offsets every non-open face into the material
//! along its outward normal, and the cavity reaches the original surfaces of
//! the open faces.
//!
//! # Mathematical construction
//!
//! For each kept face `F` with outward unit normal `n_F` the inner supporting
//! surface is the normal offset `P + d_F N`, where `d_F = -thickness` in the
//! face's outward frame. Planar faces are translated analytically, cylindrical
//! extrusion patches are rescaled radially around their axis (an affine map on
//! homogeneous control points, so rational circular arcs stay exact), and
//! general B-spline/NURBS faces are sampled at a deterministic tensor grid and
//! refitted by cubic least squares.
//!
//! The inner boundary maintains the connectivity of the outer kept sub-shell:
//! every outer vertex is solved as the least-norm Gauss-Newton intersection of
//! all incident offset constraints, every outer edge becomes a straight line
//! or an interpolated cubic curve lying on the two adjacent offset surfaces,
//! and every kept face is copied with reversed orientation onto its offset
//! carrier. Each boundary wire `W` of an open face produces one rim face on the
//! open carrier with boundary `W` and the reversed mapped inner wire, so rim
//! faces share edges with both shells instead of duplicating them.
//!
//! # Invariants and fail-closed checks
//!
//! - The input must consist of closed manifold shells and a valid, non-adjacent
//!   open-face selection; otherwise [`ShellError::NotClosed`] or
//!   [`ShellError::InvalidOpenFaces`] is returned.
//! - Analytical offset inversions (non-positive cylinder radius, crossing
//!   opposite planar walls, or failed intersection recovery) return
//!   [`ShellError::WallTooThick`].
//! - The candidate solid must pass `Solid::try_new` (`Closed`, compatible
//!   orientations), `is_geometric_consistent`, a positive volume smaller than
//!   the input, and an internal Antipodal generalized winding-number audit with
//!   no flipped, open or nested probes.
//! - The implementation is deterministic (`Vec` traversal order, `BTreeMap`
//!   welding, `FxHashMap` lookup-only maps) and uses no `unsafe`.

use rustc_hash::FxHashMap as HashMap;
use thiserror::Error as ThisError;
use truck_craft_core::tolerance::TOLERANCE;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::{Curve as ModelCurve, Surface as ModelSurface};
use truck_craft_topology::{shell::ShellCondition, *};

use crate::post_audit::{
    AuditFailure, AuditPolicy, UnauditedSolid, WindingFieldDefect, signed_volume_from_triangulated,
    surface_area_from_triangulated, winding_field_defect_from_triangulated,
};
use crate::shelling_rim::{
    SplitMap, build_planar_rim_faces, build_split_chains, detect_rim_crossing, expand_wire,
    rebuild_face,
};
use crate::{ShapeOpsCurve, ShapeOpsSurface};

type ShellResult<T> = std::result::Result<T, ShellError>;
type ModelSolid = Solid<Point3, ModelCurve, ModelSurface>;

/// Fail-closed errors for [`shell_solid`].
#[derive(Debug, Clone, PartialEq, Eq, ThisError)]
pub enum ShellError {
    /// `thickness` was non-finite, non-positive, or not above `TOLERANCE`.
    #[error("thickness must be finite and greater than TOLERANCE.")]
    InvalidThickness,
    /// The input solid has no closed manifold shells.
    #[error("input solid boundaries must be non-empty closed manifold shells.")]
    NotClosed,
    /// The open-face selection is empty, unknown, duplicated, or contains
    /// open faces adjacent along an edge.
    #[error("open face selection is empty, unknown or has adjacent open faces.")]
    InvalidOpenFaces,
    /// A face carrier has no supported analytic or homogeneous B-spline form.
    #[error("surface geometry is not supported for shelling.")]
    UnsupportedSurface,
    /// The requested wall thickness cannot be realized without inverting or
    /// self-intersecting the inner offset shell.
    #[error("the wall may be too thick: no room for a cavity inside the body.")]
    WallTooThick,
    /// The assembled shell failed a topology, geometry, volume or winding
    /// invariant.
    #[error("shelling produced an invalid shell: {0}")]
    InvalidOutput(&'static str),
}

/// Hollows a closed solid by offsetting all non-open faces inward by
/// `thickness`.
///
/// Faces whose ids appear in `open_faces` are removed and replaced by rim faces
/// spanning between the original boundary wires and the inner offset loops.
/// Positive `thickness` is inward; the outer geometry is preserved exactly.
///
/// # Errors
///
/// Returns [`ShellError`] when the input is not a closed solid, the open-face
/// selection is invalid, a face carrier is unsupported, the wall is too thick,
/// or the assembled shell fails the closed/oriented/geometric/winding checks.
///
/// # Examples
///
/// ```
/// use truck_craft_modeling::*;
/// use truck_craft_solid::{ShellError, shell_solid};
///
/// let block: Solid = primitive::cuboid(BoundingBox::from_iter([
///     Point3::new(0.0, 0.0, 0.0),
///     Point3::new(20.0, 20.0, 10.0),
/// ]));
/// let shell = &block.boundaries()[0];
/// let top = shell
///     .face_iter()
///     .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 5.0))
///     .map(|face| face.id())
///     .expect("top face");
/// let hollow = shell_solid(&block, &[top], 1.5).expect("hollow box");
/// assert_eq!(hollow.boundaries()[0].shell_condition(), truck_craft_topology::shell::ShellCondition::Closed);
/// # let _: Option<ShellError> = None;
/// ```
pub fn shell_solid(
    solid: &ModelSolid,
    open_faces: &[FaceId<ModelSurface>],
    thickness: f64,
) -> ShellResult<ModelSolid> {
    let expanded_open_faces = expand_coplanar_open_faces(solid, open_faces);
    let open_faces = expanded_open_faces.as_slice();
    match shell_solid_legacy(solid, open_faces, thickness) {
        Ok(result) => seal_legacy_shell(result),
        Err(legacy_error) => match legacy_error {
            ShellError::WallTooThick if !has_tangent_open_rim(solid, open_faces) => {
                Err(legacy_error)
            }
            _ => match crate::shell_solid_with_side(
                solid,
                open_faces,
                thickness,
                crate::ShellSide::Inward,
            ) {
                Ok(result) => Ok(result),
                Err(_) => Err(legacy_error),
            },
        },
    }
}

// INVARIANT (WHY): Legacy shelling results must also pass the strict
// kernel-spine audit so topology defects are rejected instead of returned as
// Ok. Guarded by `stage2g_1b_audit_and_draft::*` and `post_audit_seal::*`.
fn seal_legacy_shell(solid: ModelSolid) -> ShellResult<ModelSolid> {
    UnauditedSolid::new(solid)
        .audit_and_seal(&AuditPolicy::strict())
        .map_err(|failure| {
            ShellError::InvalidOutput(match failure {
                AuditFailure::OpenBoundary(_) => "shell output has open boundary edges",
                AuditFailure::NonManifold(_) => "shell output has non-manifold edges",
                AuditFailure::TJunction(_) => "shell output has T-junction defects",
                AuditFailure::GeometricInconsistent => {
                    "shell output is not geometrically consistent"
                }
                // INVARIANT (WHY): Edge-surface drift from a legacy shell
                // output must map to a typed invalid-output error instead of
                // leaking as a silent wrong solid. Guarded by
                // `stage2g_3_chaining_acid_audit::chaining_memory_stays_bounded`.
                AuditFailure::EdgeSurfaceDeviation { .. } => {
                    "shell output edge deviates from adjacent face carriers"
                }
                AuditFailure::NonPositiveVolume(_) => "shell output has non-positive signed volume",
            })
        })
}

/// Adds every face connected to a planar open face on the same plane.
///
/// A revolved planar cap can arrive split into several coplanar wedges; opening
/// one of them must open the whole cap, matching the single-face planar cap of
/// analytic primitives.
fn expand_coplanar_open_faces(
    solid: &ModelSolid,
    open_faces: &[FaceId<ModelSurface>],
) -> Vec<FaceId<ModelSurface>> {
    let Some(shell) = solid.boundaries().first() else {
        return open_faces.to_vec();
    };
    let faces: Vec<&Face<Point3, ModelCurve, ModelSurface>> = shell.face_iter().collect();
    let plane_of = |surface: &ModelSurface| match surface {
        ModelSurface::Plane(plane) => Some(*plane),
        _ => None,
    };
    let same_plane = |first: &Plane, second: &Plane| {
        let scale = first
            .origin()
            .to_vec()
            .magnitude()
            .max(second.origin().to_vec().magnitude())
            .max(1.0);
        let normal_dot = first.normal().dot(second.normal());
        let offset = first.normal().dot(first.origin() - second.origin());
        normal_dot.abs() >= 1.0 - 1.0e-9 && offset.abs() <= 1.0e-9 * scale
    };
    let mut selected: Vec<FaceId<ModelSurface>> = open_faces.to_vec();
    loop {
        let mut added = false;
        for face in &faces {
            if selected.contains(&face.id()) {
                continue;
            }
            let Some(plane) = plane_of(&face.surface()) else {
                continue;
            };
            let shares_edge = face.edge_iter().any(|edge| {
                faces.iter().any(|candidate| {
                    selected.contains(&candidate.id())
                        && candidate.edge_iter().any(|known| known.id() == edge.id())
                })
            });
            if !shares_edge {
                continue;
            }
            let connected_coplanar = faces.iter().any(|candidate| {
                selected.contains(&candidate.id())
                    && plane_of(&candidate.surface())
                        .is_some_and(|known| same_plane(&known, &plane))
            });
            if connected_coplanar {
                selected.push(face.id());
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    selected
}

/// Whether an open planar face meets a non-planar neighbour tangentially.
///
/// The legacy shelling path refuses such tangent rims fail-closed with
/// [`ShellError::WallTooThick`]; the unified offset engine builds the offset
/// rim analytically, so only this legacy refusal may fall through to it.
fn has_tangent_open_rim(solid: &ModelSolid, open_faces: &[FaceId<ModelSurface>]) -> bool {
    let Some(shell) = solid.boundaries().first() else {
        return false;
    };
    let faces: Vec<&Face<Point3, ModelCurve, ModelSurface>> = shell.face_iter().collect();
    for open_id in open_faces {
        let Some(open_face) = faces.iter().find(|face| face.id() == *open_id) else {
            continue;
        };
        let open_surface = open_face.surface();
        if !matches!(open_surface, ModelSurface::Plane(_)) {
            continue;
        }
        let open_edges: Vec<EdgeId<ModelCurve>> =
            open_face.edge_iter().map(|edge| edge.id()).collect();
        for other in &faces {
            if other.id() == open_face.id() {
                continue;
            }
            let other_surface = other.surface();
            if matches!(other_surface, ModelSurface::Plane(_)) {
                continue;
            }
            for edge in other.edge_iter() {
                if !open_edges.contains(&edge.id()) {
                    continue;
                }
                let curve = edge.oriented_curve();
                let (t0, t1) = curve.range_tuple();
                let midpoint = curve.evaluate((t0 + t1) * 0.5);
                let Some((u0, v0)) = open_surface.search_nearest_parameter(midpoint, None, 64)
                else {
                    continue;
                };
                let Some((u1, v1)) = other_surface.search_nearest_parameter(midpoint, None, 64)
                else {
                    continue;
                };
                let normal0 = open_surface.normal(u0, v0);
                let normal1 = other_surface.normal(u1, v1);
                if normal0.magnitude() > 0.5
                    && normal1.magnitude() > 0.5
                    && normal0.normalize().dot(normal1.normalize()).abs() > 1.0 - 1.0e-6
                {
                    return true;
                }
            }
        }
    }
    false
}

fn shell_solid_legacy<C, S>(
    solid: &Solid<Point3, C, S>,
    open_faces: &[FaceId<S>],
    thickness: f64,
) -> ShellResult<Solid<Point3, C, S>>
where
    C: ShapeOpsCurve<S>
        + BoundedCurve<Point = Point3>
        + From<Line<Point3>>
        + From<NurbsCurve<Vector4>>,
    S: ShapeOpsSurface + IncludeCurve<C> + From<Plane> + From<NurbsSurface<Vector4>>,
{
    if !thickness.is_finite() || thickness <= TOLERANCE {
        return Err(ShellError::InvalidThickness);
    }
    let shells = solid.boundaries();
    if shells.len() != 1 {
        return Err(ShellError::UnsupportedSurface);
    }
    let shell = shells.first().ok_or(ShellError::NotClosed)?;
    if shell.shell_condition() != ShellCondition::Closed {
        return Err(ShellError::NotClosed);
    }
    if open_faces.is_empty() {
        return Err(ShellError::InvalidOpenFaces);
    }

    let faces: Vec<Face<Point3, C, S>> = shell.face_iter().cloned().collect();
    if faces.is_empty() {
        return Err(ShellError::NotClosed);
    }

    let mut open_set: HashMap<FaceId<S>, ()> = HashMap::default();
    for id in open_faces {
        if open_set.insert(*id, ()).is_some() {
            return Err(ShellError::InvalidOpenFaces);
        }
    }
    let known_ids: Vec<FaceId<S>> = faces.iter().map(Face::id).collect();
    for &id in open_faces {
        if !known_ids.contains(&id) {
            return Err(ShellError::InvalidOpenFaces);
        }
    }

    let scale = solid_scale(solid);
    let mut face_infos = Vec::with_capacity(faces.len());
    for face in &faces {
        let is_open = open_set.contains_key(&face.id());
        let surface = face.surface();
        let orientation = face.orientation();
        let orientation_sign = if orientation { 1.0 } else { -1.0 };
        let offset_distance = if is_open {
            0.0
        } else {
            -thickness * orientation_sign
        };
        let constraint = prepare_constraint(&surface, offset_distance, is_open)?;
        let output_surface = if is_open {
            None
        } else {
            Some(constraint.to_external_surface::<S>())
        };
        face_infos.push(FaceInfo {
            is_open,
            orientation,
            offset_distance,
            constraint,
            output_surface,
            original_surface: surface,
        });
    }

    // Collect edge and vertex incidence in deterministic shell order.
    let mut edge_order: Vec<EdgeId<C>> = Vec::new();
    let mut edge_index: HashMap<EdgeId<C>, usize> = HashMap::default();
    let mut edge_records: Vec<EdgeRecord<C>> = Vec::new();
    let mut vertex_order: Vec<VertexId<Point3>> = Vec::new();
    let mut vertex_index: HashMap<VertexId<Point3>, usize> = HashMap::default();
    let mut vertex_objects: Vec<Vertex<Point3>> = Vec::new();
    let mut vertex_faces: Vec<Vec<usize>> = Vec::new();

    for (face_idx, face) in faces.iter().enumerate() {
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                let edge_id = edge.id();
                let record_idx = match edge_index.get(&edge_id) {
                    Some(index) => *index,
                    None => {
                        let index = edge_records.len();
                        edge_order.push(edge_id);
                        edge_index.insert(edge_id, index);
                        edge_records.push(EdgeRecord {
                            canonical: edge.clone(),
                            faces: Vec::new(),
                        });
                        index
                    }
                };
                let record = edge_records
                    .get_mut(record_idx)
                    .ok_or(ShellError::InvalidOutput("edge record missing"))?;
                if !record.faces.contains(&face_idx) {
                    record.faces.push(face_idx);
                }
                for vertex in [edge.front(), edge.back()] {
                    let vertex_id = vertex.id();
                    let index = match vertex_index.get(&vertex_id) {
                        Some(index) => *index,
                        None => {
                            let index = vertex_objects.len();
                            vertex_order.push(vertex_id);
                            vertex_index.insert(vertex_id, index);
                            vertex_objects.push(vertex.clone());
                            vertex_faces.push(Vec::new());
                            index
                        }
                    };
                    let incident = vertex_faces
                        .get_mut(index)
                        .ok_or(ShellError::InvalidOutput("vertex record missing"))?;
                    if !incident.contains(&face_idx) {
                        incident.push(face_idx);
                    }
                }
            }
        }
    }
    if edge_order.len() != edge_records.len() {
        return Err(ShellError::InvalidOutput("edge index mismatch"));
    }
    for record in &edge_records {
        if record.faces.len() != 2 {
            return Err(ShellError::NotClosed);
        }
        let both_open = record
            .faces
            .iter()
            .all(|index| face_infos.get(*index).is_some_and(|info| info.is_open));
        if both_open {
            return Err(ShellError::InvalidOpenFaces);
        }
    }

    check_opposite_planar_walls(&faces, &face_infos, thickness, scale)?;
    let original_volume = mesh_volume(solid, scale)?;

    // Solve inner vertices.
    let mut inner_vertices: Vec<Vertex<Point3>> = Vec::with_capacity(vertex_objects.len());
    let mut inner_vertex_map: HashMap<VertexId<Point3>, Vertex<Point3>> = HashMap::default();
    for (vertex_idx, outer_vertex) in vertex_objects.iter().enumerate() {
        let incident = vertex_faces
            .get(vertex_idx)
            .ok_or(ShellError::InvalidOutput("vertex incidence missing"))?;
        let point = outer_vertex.point();
        let guess = initial_guess(point, incident, &face_infos);
        let mut vertex_hints = vec![None; incident.len()];
        let solved = solve_constraints(incident, &face_infos, guess, scale, &mut vertex_hints)?;
        let vertex = Vertex::new(solved);
        inner_vertex_map.insert(vertex_order[vertex_idx], vertex.clone());
        inner_vertices.push(vertex);
    }

    // Solve inner edges and build the inner edge map.
    let mut inner_edges: Vec<(bool, Edge<Point3, C>)> = Vec::with_capacity(edge_records.len());
    for record in &edge_records {
        let constraints = &record.faces;
        let canonical_orientation = record.canonical.orientation();
        let front_id = record.canonical.front().id();
        let back_id = record.canonical.back().id();
        let front_vertex = inner_vertex_map
            .get(&front_id)
            .ok_or(ShellError::InvalidOpenFaces)?
            .clone();
        let back_vertex = inner_vertex_map
            .get(&back_id)
            .ok_or(ShellError::InvalidOpenFaces)?
            .clone();

        let outer_curve = record.canonical.oriented_curve();
        let (t0, t1) = outer_curve.range_tuple();
        if !(t0.is_finite() && t1.is_finite()) || (t1 - t0).abs() <= f64::EPSILON {
            return Err(ShellError::UnsupportedSurface);
        }
        const EDGE_SAMPLES: usize = 65;
        let mut points = Vec::with_capacity(EDGE_SAMPLES);
        let mut constraint_hints = vec![None; constraints.len()];
        points.push(front_vertex.point());
        for sample in 1..EDGE_SAMPLES - 1 {
            let fraction = sample as f64 / (EDGE_SAMPLES - 1) as f64;
            let t = t0 + (t1 - t0) * fraction;
            let outer_point = outer_curve.evaluate(t);
            let guess = initial_guess(outer_point, constraints, &face_infos);
            let point = solve_constraints(
                constraints,
                &face_infos,
                guess,
                scale,
                &mut constraint_hints,
            )?;
            points.push(point);
        }
        points.push(back_vertex.point());
        let tangents: Vec<Vector3> = (1..EDGE_SAMPLES - 1)
            .map(|sample| {
                let fraction = sample as f64 / (EDGE_SAMPLES - 1) as f64;
                let t = t0 + (t1 - t0) * fraction;
                let tangent = outer_curve.derivative(t);
                if tangent.magnitude2() > f64::MIN_POSITIVE {
                    tangent
                } else {
                    points[sample] - points[sample - 1]
                }
            })
            .collect();
        let mut forward = vec![false; points.len()];
        let mut previous = 0usize;
        for sample in 1..points.len() - 1 {
            if (points[sample] - points[previous]).dot(tangents[sample - 1]) >= 0.0 {
                forward[sample] = true;
                previous = sample;
            }
        }
        let mut backward = vec![false; points.len()];
        previous = points.len() - 1;
        for sample in (1..points.len() - 1).rev() {
            if (points[previous] - points[sample]).dot(tangents[sample - 1]) >= 0.0 {
                backward[sample] = true;
                previous = sample;
            }
        }
        let trimmed: Vec<Point3> = points
            .iter()
            .enumerate()
            .filter(|&(sample, _)| {
                sample == 0 || sample + 1 == points.len() || (forward[sample] && backward[sample])
            })
            .map(|(_, point)| *point)
            .collect();
        let curve =
            if trimmed.len() == 2 || (trimmed.len() > 2 && points_are_collinear(&trimmed, scale)) {
                let (first, last) = (
                    trimmed
                        .first()
                        .copied()
                        .ok_or(ShellError::InvalidOutput("empty edge"))?,
                    trimmed
                        .last()
                        .copied()
                        .ok_or(ShellError::InvalidOutput("empty edge"))?,
                );
                C::from(Line(first, last))
            } else {
                let curve = interpolate_inner_edge(&trimmed)?;
                C::from(curve)
            };
        let inner_edge = Edge::try_new(&front_vertex, &back_vertex, curve)
            .map_err(|_| ShellError::InvalidOutput("degenerate inner edge"))?;
        inner_edges.push((canonical_orientation, inner_edge));
    }

    let mut rim_splits: SplitMap<C> = Vec::new();
    let mut rim_specs: Vec<RimWireSpec<C>> = Vec::new();
    for (face_idx, face) in faces.iter().enumerate() {
        let info = face_infos
            .get(face_idx)
            .ok_or(ShellError::InvalidOutput("face info missing"))?;
        if !info.is_open {
            continue;
        }
        let plane_normal = match info.original_surface.try_into_analytic_surface_kind() {
            Some(AnalyticSurfaceKind::Plane(plane)) => Some(plane.normal()),
            _ => None,
        };
        for wire in face.boundaries() {
            let mapped_wire = map_wire(&wire, &edge_records, &inner_edges)?;
            let special = plane_normal.is_some_and(|normal| {
                detect_rim_crossing(&wire, &mapped_wire, normal, scale, &mut rim_splits)
                    == Some(true)
            });
            rim_specs.push(RimWireSpec {
                face_idx,
                wire,
                mapped_wire,
                special,
                plane_normal,
            });
        }
    }
    check_mapped_inner_contacts(&rim_specs, scale)?;
    let split_chains = build_split_chains(rim_splits, scale).map_err(ShellError::InvalidOutput)?;
    let mut new_faces: Vec<Face<Point3, C, S>> = Vec::new();
    // Outer kept faces preserve their original geometry and ids.
    for (face_idx, face) in faces.iter().enumerate() {
        if !face_infos.get(face_idx).is_some_and(|info| !info.is_open) {
            continue;
        }
        let rebuilt = if split_chains.is_empty() {
            face.clone()
        } else {
            rebuild_face(face, &split_chains).map_err(ShellError::InvalidOutput)?
        };
        new_faces.push(rebuilt);
    }
    // Inner kept faces, reversed onto their offset carriers.
    for (face_idx, face) in faces.iter().enumerate() {
        let info = face_infos
            .get(face_idx)
            .ok_or(ShellError::InvalidOutput("face info missing"))?;
        if info.is_open {
            continue;
        }
        let surface = info
            .output_surface
            .clone()
            .ok_or(ShellError::InvalidOutput("offset surface missing"))?;
        let mapped_wires = map_boundaries(face.absolute_boundaries(), &edge_records, &inner_edges)?;
        let mapped_wires: Vec<Wire<Point3, C>> = if split_chains.is_empty() {
            mapped_wires
        } else {
            mapped_wires
                .iter()
                .map(|wire| expand_wire(wire, &split_chains).into())
                .collect()
        };
        let mut inner_face = Face::try_new(mapped_wires, surface)
            .map_err(|_| ShellError::InvalidOutput("invalid inner face"))?;
        if info.orientation {
            inner_face.invert();
        }
        new_faces.push(inner_face);
    }
    // Rim faces: one per boundary wire of each open face, or one per planar
    // symmetric-difference cell when the inner wire crosses the outer wire.
    for spec in &rim_specs {
        let face_idx = spec.face_idx;
        let face = faces
            .get(face_idx)
            .ok_or(ShellError::InvalidOutput("face missing"))?;
        let info = face_infos
            .get(face_idx)
            .ok_or(ShellError::InvalidOutput("face info missing"))?;
        if spec.special {
            let normal = spec
                .plane_normal
                .ok_or(ShellError::InvalidOutput("non-planar rim crossing"))?;
            let rim_faces = build_planar_rim_faces(
                &spec.wire,
                &spec.mapped_wire,
                face.surface(),
                normal,
                info.orientation,
                &split_chains,
                scale,
            )
            .map_err(ShellError::InvalidOutput)?;
            new_faces.extend(rim_faces);
            continue;
        }
        let outward_sign = if info.orientation { 1.0 } else { -1.0 };
        let wire = &spec.wire;
        let mapped_wire = &spec.mapped_wire;
        let mapped_inverse = mapped_wire.inverse();
        let orientation_sign = wire_area_orientation(wire, &info.original_surface, outward_sign)?;
        let mut desired = if orientation_sign >= 0.0 {
            vec![wire.clone(), mapped_inverse]
        } else {
            vec![mapped_inverse, wire.clone()]
        };
        if !info.orientation {
            desired = desired.iter().map(|boundary| boundary.inverse()).collect();
        }
        let mut rim_face = Face::try_new(desired, info.original_surface.clone())
            .map_err(|_| ShellError::InvalidOutput("invalid rim face"))?;
        if !info.orientation {
            rim_face.invert();
        }
        new_faces.push(rim_face);
    }
    if new_faces.is_empty() {
        return Err(ShellError::InvalidOutput("no faces produced"));
    }

    let new_shell: Shell<Point3, C, S> = new_faces.into();
    if new_shell.shell_condition() != ShellCondition::Closed {
        return Err(ShellError::InvalidOutput("resulting shell is not closed"));
    }
    let result = Solid::try_new(vec![new_shell])
        .map_err(|_| ShellError::InvalidOutput("resulting solid is invalid"))?;
    for shell in result.boundaries() {
        shell
            .check_solid_boundary()
            .map_err(|_| ShellError::InvalidOutput("resulting shell is not closed and oriented"))?;
    }
    if !result.is_geometric_consistent() {
        return Err(ShellError::InvalidOutput(
            "resulting solid is not geometrically consistent",
        ));
    }
    let triangulated = result.triangulation_with_options(TessellationOptions {
        tolerance: mesh_tolerance(scale),
        repair_collapsed_poles: false,
        ..Default::default()
    });
    let result_volume = signed_volume_from_triangulated(&triangulated);
    if !result_volume.is_finite() {
        return Err(ShellError::WallTooThick);
    }
    let result_area = surface_area_from_triangulated(&triangulated);
    if !result_area.is_finite() || result_area <= TOLERANCE {
        return Err(ShellError::WallTooThick);
    }
    if !(result_volume > 0.0 && result_volume < original_volume) {
        return Err(ShellError::WallTooThick);
    }
    let out_bounds: BoundingBox<Point3> =
        result.vertex_iter().map(|vertex| vertex.point()).collect();
    let out_extent = if out_bounds.is_empty() {
        1.0e-9
    } else {
        out_bounds.diameter().max(1.0e-9)
    };
    if let Some(defect) = winding_field_defect_from_triangulated(&triangulated, false, out_extent) {
        return Err(ShellError::InvalidOutput(match defect {
            WindingFieldDefect::DoubleCoverOverlap => {
                "DOUBLE_COVER_OVERLAP: output shell self-overlaps"
            }
            WindingFieldDefect::InvertedShell => {
                "INVERTED_SHELL: output shell orientation is inverted"
            }
        }));
    }
    Ok(result)
}

struct FaceInfo<S> {
    is_open: bool,
    orientation: bool,
    offset_distance: f64,
    constraint: PreparedSurface,
    output_surface: Option<S>,
    original_surface: S,
}

struct EdgeRecord<C> {
    canonical: Edge<Point3, C>,
    faces: Vec<usize>,
}

struct RimWireSpec<C> {
    face_idx: usize,
    wire: Wire<Point3, C>,
    mapped_wire: Wire<Point3, C>,
    special: bool,
    plane_normal: Option<Vector3>,
}

enum PreparedSurface {
    Plane {
        plane: Plane,
    },
    Cylinder {
        nurbs: NurbsSurface<Vector4>,
        center: Point3,
        axis: Vector3,
        radius: f64,
        radial_sign: f64,
    },
    Nurbs {
        nurbs: NurbsSurface<Vector4>,
    },
}

impl PreparedSurface {
    fn to_external_surface<S>(&self) -> S
    where
        S: From<Plane> + From<NurbsSurface<Vector4>>,
    {
        match self {
            Self::Plane { plane } => S::from(*plane),
            Self::Cylinder { nurbs, .. } | Self::Nurbs { nurbs } => S::from(nurbs.clone()),
        }
    }

    fn value_and_gradient(
        &self,
        point: Point3,
        hint: &mut Option<(f64, f64)>,
    ) -> ShellResult<(f64, Vector3)> {
        match self {
            Self::Plane { plane } => {
                let normal = plane.normal();
                if !normal.magnitude().is_finite() || normal.magnitude() <= 0.5 {
                    return Err(ShellError::InvalidOutput("degenerate plane normal"));
                }
                let value = normal.dot(point - plane.origin());
                Ok((value, normal))
            }
            Self::Cylinder {
                center,
                axis,
                radius,
                ..
            } => {
                let relative = point - *center;
                let radial = relative - *axis * relative.dot(*axis);
                let length = radial.magnitude();
                if !length.is_finite() || length <= TOLERANCE {
                    return Err(ShellError::WallTooThick);
                }
                Ok((length - *radius, radial / length))
            }
            Self::Nurbs { nurbs } => {
                let parameter = nearest_parameter(nurbs, point, *hint)?;
                hint.replace(parameter);
                let (u, v) = parameter;
                let foot = nurbs.evaluate(u, v);
                let normal = nurbs.normal(u, v);
                if !normal.magnitude().is_finite() || normal.magnitude() <= 0.5 {
                    return Err(ShellError::InvalidOutput("degenerate offset normal"));
                }
                let normal = normal.normalize();
                let value = normal.dot(point - foot);
                Ok((value, normal))
            }
        }
    }
}

fn prepare_constraint<S>(
    surface: &S,
    offset_distance: f64,
    is_open: bool,
) -> ShellResult<PreparedSurface>
where
    S: ShapeOpsSurface,
{
    if is_open {
        if let Some(AnalyticSurfaceKind::Plane(plane)) = surface.try_into_analytic_surface_kind() {
            return Ok(PreparedSurface::Plane { plane });
        }
        let homogeneous = surface
            .try_into_homogeneous_bspline_surface()
            .ok_or(ShellError::UnsupportedSurface)?;
        return Ok(PreparedSurface::Nurbs {
            nurbs: NurbsSurface::new(homogeneous),
        });
    }
    if let Some(kind) = surface.try_into_analytic_surface_kind() {
        match kind {
            AnalyticSurfaceKind::Plane(plane) => {
                let translation = plane.normal() * offset_distance;
                let offset_plane = Plane::new(
                    plane.origin() + translation,
                    plane.origin() + plane.axis_u() + translation,
                    plane.origin() + plane.axis_v() + translation,
                );
                return Ok(PreparedSurface::Plane {
                    plane: offset_plane,
                });
            }
            AnalyticSurfaceKind::HomogeneousExtrusion(extrusion) => {
                if let Some(cylinder) = detect_cylinder(surface, &extrusion) {
                    let radius = cylinder.radius + offset_distance * cylinder.radial_sign;
                    if !radius.is_finite() || radius <= TOLERANCE * 4.0 {
                        return Err(ShellError::WallTooThick);
                    }
                    let scale_factor = radius / cylinder.radius;
                    let homogeneous = surface
                        .try_into_homogeneous_bspline_surface()
                        .ok_or(ShellError::UnsupportedSurface)?;
                    let transformed = scale_cylinder_control_points(
                        homogeneous,
                        cylinder.center,
                        cylinder.axis,
                        scale_factor,
                    )?;
                    return Ok(PreparedSurface::Cylinder {
                        nurbs: NurbsSurface::new(transformed),
                        center: cylinder.center,
                        axis: cylinder.axis,
                        radius,
                        radial_sign: cylinder.radial_sign,
                    });
                }
            }
            _ => {}
        }
    }

    let fitted = fit_offset_surface(surface, offset_distance)?;
    Ok(PreparedSurface::Nurbs { nurbs: fitted })
}

struct CylinderInfo {
    center: Point3,
    axis: Vector3,
    radius: f64,
    radial_sign: f64,
}

fn detect_cylinder<S>(surface: &S, extrusion: &HomogeneousExtrusionSurface) -> Option<CylinderInfo>
where
    S: ShapeOpsSurface,
{
    let vector = extrusion.vector;
    let vector_length = vector.magnitude();
    if !vector_length.is_finite() || vector_length <= TOLERANCE {
        return None;
    }
    let axis = vector / vector_length;
    let (t0, t1) = extrusion.curve_range;
    if !(t0.is_finite() && t1.is_finite()) || (t1 - t0).abs() <= f64::EPSILON {
        return None;
    }
    const CIRCLE_SAMPLES: usize = 7;
    let mut samples = Vec::with_capacity(CIRCLE_SAMPLES);
    for index in 0..CIRCLE_SAMPLES {
        let t = t0 + (t1 - t0) * index as f64 / (CIRCLE_SAMPLES - 1) as f64;
        let homogeneous = extrusion.curve.evaluate(t);
        if !homogeneous.w.is_finite() || homogeneous.w.abs() <= TOLERANCE {
            return None;
        }
        samples.push(homogeneous.to_point());
    }
    let axial_values: Vec<f64> = samples
        .iter()
        .map(|point| point.to_vec().dot(axis))
        .collect();
    let axial_min = axial_values.iter().copied().fold(f64::INFINITY, f64::min);
    let axial_max = axial_values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let axial_mean = 0.5 * (axial_min + axial_max);
    let scale = axial_max.abs().max(axial_min.abs()).max(1.0);
    if (axial_max - axial_min).abs() > 1.0e-5 * scale {
        return None;
    }
    let reference_axis = if axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = axis.cross(reference_axis).normalize();
    let e2 = axis.cross(e1).normalize();
    let projected: Vec<(f64, f64)> = samples
        .iter()
        .map(|point| {
            let vector = point.to_vec();
            (vector.dot(e1), vector.dot(e2))
        })
        .collect();
    let (center_x, center_y) = circle_center(&projected)?;
    let radius = projected
        .iter()
        .map(|&(x, y)| ((x - center_x).powi(2) + (y - center_y).powi(2)).sqrt())
        .sum::<f64>()
        / projected.len() as f64;
    if !radius.is_finite() || radius <= TOLERANCE {
        return None;
    }
    let tolerance = 1.0e-5 * radius.max(1.0);
    if projected.iter().any(|&(x, y)| {
        (((x - center_x).powi(2) + (y - center_y).powi(2)).sqrt() - radius).abs() > tolerance
    }) {
        return None;
    }
    let center = Point3::new(
        e1.x * center_x + e2.x * center_y + axis.x * axial_mean,
        e1.y * center_x + e2.y * center_y + axis.y * axial_mean,
        e1.z * center_x + e2.z * center_y + axis.z * axial_mean,
    );
    let mid_curve = 0.5 * (t0 + t1);
    let (extrusion_start, extrusion_end) = extrusion.extrusion_range;
    let mid_extrusion = 0.5 * (extrusion_start + extrusion_end);
    let (u, v) = match extrusion.curve_axis {
        SurfaceParameterAxis::U => (mid_curve, mid_extrusion),
        SurfaceParameterAxis::V => (mid_extrusion, mid_curve),
    };
    let point = surface.evaluate(u, v);
    let normal = surface.normal(u, v);
    if !normal.magnitude().is_finite() || normal.magnitude() <= 0.5 {
        return None;
    }
    let relative = point - center;
    let radial = relative - axis * relative.dot(axis);
    if radial.magnitude() <= TOLERANCE {
        return None;
    }
    let alignment = normal.normalize().dot(radial.normalize());
    if alignment.abs() < 1.0e-6 {
        return None;
    }
    let radial_sign = if alignment > 0.0 { 1.0 } else { -1.0 };
    Some(CylinderInfo {
        center,
        axis,
        radius,
        radial_sign,
    })
}

fn circle_center(points: &[(f64, f64)]) -> Option<(f64, f64)> {
    for first in 0..points.len() {
        for second in first + 1..points.len() {
            for third in second + 1..points.len() {
                let (ax, ay) = *points.get(first)?;
                let (bx, by) = *points.get(second)?;
                let (cx, cy) = *points.get(third)?;
                let determinant = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
                if determinant.abs() <= 1.0e-12 {
                    continue;
                }
                let a2 = ax * ax + ay * ay;
                let b2 = bx * bx + by * by;
                let c2 = cx * cx + cy * cy;
                let ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / determinant;
                let uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / determinant;
                if ux.is_finite() && uy.is_finite() {
                    return Some((ux, uy));
                }
            }
        }
    }
    None
}

fn scale_cylinder_control_points(
    mut surface: BsplineSurface<Vector4>,
    center: Point3,
    axis: Vector3,
    factor: f64,
) -> ShellResult<BsplineSurface<Vector4>> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(ShellError::WallTooThick);
    }
    surface
        .control_points_mut()
        .try_for_each(|control_point| -> ShellResult<()> {
            let weight = control_point.w;
            if !weight.is_finite() || weight.abs() <= TOLERANCE {
                return Err(ShellError::UnsupportedSurface);
            }
            let point = control_point.to_point();
            let relative = point - center;
            let axial = axis * relative.dot(axis);
            let radial = relative - axial;
            let point = point + radial * (factor - 1.0);
            *control_point =
                Vector4::new(point.x * weight, point.y * weight, point.z * weight, weight);
            Ok(())
        })?;
    Ok(surface)
}

pub(crate) fn fit_offset_surface<S>(
    surface: &S,
    distance: f64,
) -> ShellResult<NurbsSurface<Vector4>>
where
    S: ShapeOpsSurface,
{
    let (u_range, v_range) = surface.try_range_tuple();
    let ((u0, u1), (v0, v1)) = match (u_range, v_range) {
        (Some(u_range), Some(v_range)) => (u_range, v_range),
        _ => return Err(ShellError::UnsupportedSurface),
    };
    const CONTROLS: usize = 13;
    const SAMPLES: usize = 25;
    let degree = 3usize;
    let knot_u = KnotVector::uniform_knot(degree, CONTROLS - degree);
    let knot_v = KnotVector::uniform_knot(degree, CONTROLS - degree);
    let mut samples = Vec::with_capacity(SAMPLES * SAMPLES);
    for i in 0..SAMPLES {
        let u_fraction = i as f64 / (SAMPLES - 1) as f64;
        let u = u0 + (u1 - u0) * u_fraction;
        for j in 0..SAMPLES {
            let v_fraction = j as f64 / (SAMPLES - 1) as f64;
            let v = v0 + (v1 - v0) * v_fraction;
            let point = surface.evaluate(u, v);
            let normal = surface.normal(u, v);
            if !point.x.is_finite()
                || !point.y.is_finite()
                || !point.z.is_finite()
                || !normal.x.is_finite()
                || !normal.y.is_finite()
                || !normal.z.is_finite()
                || normal.magnitude() <= 0.5
            {
                return Err(ShellError::UnsupportedSurface);
            }
            let offset_point = point + normal.normalize() * distance;
            samples.push(((u_fraction, v_fraction), offset_point));
        }
    }
    let fitted = BsplineSurface::least_square((knot_u, knot_v), (degree, degree), &samples)
        .map_err(|_| ShellError::UnsupportedSurface)?;
    let homogeneous = fitted
        .try_into_homogeneous_bspline_surface()
        .ok_or(ShellError::UnsupportedSurface)?;
    Ok(NurbsSurface::new(homogeneous))
}

fn nearest_parameter(
    surface: &NurbsSurface<Vector4>,
    point: Point3,
    hint: Option<(f64, f64)>,
) -> ShellResult<(f64, f64)> {
    if let Some(hint) = hint
        && let Some(found) = surface.search_nearest_parameter(point, hint, 8)
    {
        return Ok(found);
    }
    let hint = coarse_nearest_parameter(surface, point);
    surface
        .search_nearest_parameter(point, hint, 16)
        .or_else(|| surface.search_nearest_parameter(point, None, 32))
        .ok_or(ShellError::InvalidOutput(
            "point projection onto offset surface failed",
        ))
}

fn coarse_nearest_parameter(surface: &NurbsSurface<Vector4>, point: Point3) -> (f64, f64) {
    let (u_range, v_range) = surface.try_range_tuple();
    let ((u0, u1), (v0, v1)) = match (u_range, v_range) {
        (Some(u_range), Some(v_range)) => (u_range, v_range),
        _ => ((0.0, 1.0), (0.0, 1.0)),
    };
    const GRID: usize = 8;
    let mut best = (u0, v0);
    let mut best_distance = f64::INFINITY;
    for i in 0..=GRID {
        let u = u0 + (u1 - u0) * i as f64 / GRID as f64;
        for j in 0..=GRID {
            let v = v0 + (v1 - v0) * j as f64 / GRID as f64;
            let distance = surface.evaluate(u, v).distance2(point);
            if distance < best_distance {
                best_distance = distance;
                best = (u, v);
            }
        }
    }
    best
}

fn initial_guess<S>(point: Point3, face_indices: &[usize], face_infos: &[FaceInfo<S>]) -> Point3 {
    let mut sum = Vector3::zero();
    let mut count = 0usize;
    for &face_idx in face_indices {
        let Some(info) = face_infos.get(face_idx) else {
            continue;
        };
        if info.offset_distance.abs() <= f64::EPSILON {
            continue;
        }
        let offset = match &info.constraint {
            PreparedSurface::Plane { plane } => plane.normal() * info.offset_distance,
            PreparedSurface::Cylinder {
                center,
                axis,
                radial_sign,
                ..
            } => {
                let relative = point - *center;
                let radial = relative - *axis * relative.dot(*axis);
                let length = radial.magnitude();
                if length <= TOLERANCE {
                    continue;
                }
                let natural = radial / length * *radial_sign;
                natural * info.offset_distance
            }
            PreparedSurface::Nurbs { .. } => Vector3::zero(),
        };
        sum += offset;
        count += 1;
    }
    if count == 0 {
        point
    } else {
        point + sum / count as f64
    }
}

fn solve_constraints<S>(
    constraints: &[usize],
    face_infos: &[FaceInfo<S>],
    guess: Point3,
    scale: f64,
    hints: &mut [Option<(f64, f64)>],
) -> ShellResult<Point3> {
    if constraints.is_empty() {
        return Err(ShellError::InvalidOutput("vertex has no incident faces"));
    }
    if hints.len() != constraints.len() {
        return Err(ShellError::InvalidOutput("constraint hint length mismatch"));
    }
    let mut point = guess;
    let tolerance = 1.0e-9 * scale.max(1.0);
    for _iteration in 0..48 {
        let count = constraints.len();
        let mut residuals = Vec::with_capacity(count);
        let mut gradients = Vec::with_capacity(count);
        let mut max_residual = 0.0_f64;
        for (slot, &face_idx) in constraints.iter().enumerate() {
            let info = face_infos
                .get(face_idx)
                .ok_or(ShellError::InvalidOutput("constraint face missing"))?;
            let hint = hints
                .get_mut(slot)
                .ok_or(ShellError::InvalidOutput("constraint hint missing"))?;
            let (value, gradient) = info.constraint.value_and_gradient(point, hint)?;
            if !value.is_finite() || !gradient.magnitude().is_finite() {
                return Err(ShellError::WallTooThick);
            }
            max_residual = max_residual.max(value.abs());
            residuals.push(value);
            gradients.push(gradient);
        }
        if max_residual <= tolerance {
            return Ok(point);
        }
        // Solve min ||dx|| subject to J dx = -f.
        // dx = J^T (J J^T + lambda I)^-1 (-f).
        let mut matrix = vec![vec![0.0; count]; count];
        let mut max_diagonal = 1.0_f64;
        for row in 0..count {
            for column in 0..count {
                let value = gradients[row].dot(gradients[column]);
                matrix[row][column] = value;
                if row == column {
                    max_diagonal = max_diagonal.max(value);
                }
            }
        }
        let regularization = 1.0e-12 * max_diagonal;
        for (index, row) in matrix.iter_mut().enumerate() {
            row[index] += regularization;
            row.push(-residuals[index]);
        }
        gaussian_solve_in_place(&mut matrix)?;
        let multipliers: Vec<f64> = matrix.iter().map(|row| row[count]).collect();
        let mut step = Vector3::zero();
        for (row, multiplier) in gradients.iter().zip(multipliers.iter()) {
            step += *row * *multiplier;
        }
        if !step.x.is_finite() || !step.y.is_finite() || !step.z.is_finite() {
            return Err(ShellError::WallTooThick);
        }
        let step_length = step.magnitude();
        let max_step = scale.max(1.0) * 0.5;
        let step = if step_length > max_step {
            step * (max_step / step_length)
        } else {
            step
        };
        point += step;
        if point.x.is_infinite() || point.y.is_infinite() || point.z.is_infinite() {
            return Err(ShellError::WallTooThick);
        }
    }
    // Re-check residual after the iteration budget.
    let mut points = Vec::with_capacity(constraints.len());
    for (slot, &face_idx) in constraints.iter().enumerate() {
        let info = face_infos
            .get(face_idx)
            .ok_or(ShellError::InvalidOutput("constraint face missing"))?;
        let hint = hints
            .get_mut(slot)
            .ok_or(ShellError::InvalidOutput("constraint hint missing"))?;
        points.push(info.constraint.value_and_gradient(point, hint)?.0.abs());
    }
    if points
        .iter()
        .all(|residual| *residual <= tolerance * 1024.0)
    {
        Ok(point)
    } else {
        Err(ShellError::WallTooThick)
    }
}

fn gaussian_solve_in_place(matrix: &mut [Vec<f64>]) -> ShellResult<()> {
    let size = matrix.len();
    for column in 0..size {
        let mut pivot_row = column;
        let mut pivot_abs = 0.0_f64;
        for row in column..size {
            let value = matrix
                .get(row)
                .and_then(|line| line.get(column))
                .unwrap_or(0.0)
                .abs();
            if value > pivot_abs {
                pivot_abs = value;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= f64::MIN_POSITIVE {
            return Err(ShellError::WallTooThick);
        }
        if pivot_row != column {
            matrix.swap(column, pivot_row);
        }
        let pivot = matrix
            .get(column)
            .and_then(|line| line.get(column))
            .ok_or(ShellError::WallTooThick)?;
        for row in column + 1..size {
            let factor = matrix
                .get(row)
                .and_then(|line| line.get(column))
                .ok_or(ShellError::WallTooThick)?
                / pivot;
            for entry in column..=size {
                let upper = matrix
                    .get(column)
                    .and_then(|line| line.get(entry))
                    .unwrap_or(0.0);
                if let Some(line) = matrix.get_mut(row)
                    && let Some(value) = line.get_mut(entry)
                {
                    *value -= factor * upper;
                }
            }
        }
    }
    for row in (0..size).rev() {
        let mut value = matrix
            .get(row)
            .and_then(|line| line.get(size))
            .ok_or(ShellError::WallTooThick)?;
        for column in row + 1..size {
            let coefficient = matrix
                .get(row)
                .and_then(|line| line.get(column))
                .unwrap_or(0.0);
            let solution = matrix
                .get(column)
                .and_then(|line| line.get(size))
                .unwrap_or(0.0);
            value -= coefficient * solution;
        }
        let diagonal = matrix
            .get(row)
            .and_then(|line| line.get(row))
            .ok_or(ShellError::WallTooThick)?;
        if diagonal.abs() <= f64::MIN_POSITIVE {
            return Err(ShellError::WallTooThick);
        }
        if let Some(line) = matrix.get_mut(row)
            && let Some(entry) = line.get_mut(size)
        {
            *entry = value / diagonal;
        }
    }
    Ok(())
}

fn interpolate_inner_edge(points: &[Point3]) -> ShellResult<NurbsCurve<Vector4>> {
    let count = points.len();
    let degree = 3usize.min(count.saturating_sub(1));
    let lengths: Vec<f64> = points
        .windows(2)
        .map(|window| window[0].distance(window[1]))
        .collect();
    let total: f64 = lengths.iter().sum();
    let parameters: Vec<f64> = if total.is_finite() && total > TOLERANCE {
        std::iter::once(0.0)
            .chain(lengths.iter().scan(0.0, |run, length| {
                *run += length / total;
                Some(*run)
            }))
            .collect()
    } else {
        (0..count)
            .map(|index| index as f64 / (count - 1) as f64)
            .collect()
    };
    let knots: Vec<f64> = std::iter::repeat_n(0.0, degree + 1)
        .chain(
            (1..count - degree)
                .map(|index| parameters[index..index + degree].iter().sum::<f64>() / degree as f64),
        )
        .chain(std::iter::repeat_n(1.0, degree + 1))
        .collect();
    let parameter_points: Vec<(f64, Point3)> =
        parameters.into_iter().zip(points.iter().copied()).collect();
    let interpolated = BsplineCurve::try_interpolate(KnotVector::from(knots), parameter_points)
        .map_err(|_| ShellError::InvalidOutput("edge interpolation failed"))?;
    let homogeneous: BsplineCurve<Vector4> = BsplineCurve::lift_up(interpolated);
    Ok(NurbsCurve::new(homogeneous))
}

fn points_are_collinear(points: &[Point3], scale: f64) -> bool {
    let (Some(first), Some(last)) = (points.first().copied(), points.last().copied()) else {
        return false;
    };
    let chord = last - first;
    let length = chord.magnitude();
    if !length.is_finite() || length <= TOLERANCE {
        return false;
    }
    let direction = chord / length;
    let tolerance = 1.0e-7 * scale.max(1.0);
    points.iter().all(|point| {
        let relative = *point - first;
        let perpendicular = relative - direction * relative.dot(direction);
        perpendicular.magnitude() <= tolerance
    })
}

fn map_boundaries<C>(
    boundaries: &[Wire<Point3, C>],
    edge_records: &[EdgeRecord<C>],
    inner_edges: &[(bool, Edge<Point3, C>)],
) -> ShellResult<Vec<Wire<Point3, C>>>
where
    C: Clone,
{
    boundaries
        .iter()
        .map(|wire| map_wire(wire, edge_records, inner_edges))
        .collect()
}

fn map_wire<C>(
    wire: &Wire<Point3, C>,
    edge_records: &[EdgeRecord<C>],
    inner_edges: &[(bool, Edge<Point3, C>)],
) -> ShellResult<Wire<Point3, C>>
where
    C: Clone,
{
    let mut edges = Vec::with_capacity(wire.len());
    for edge in wire.iter() {
        let record_index = edge_records
            .iter()
            .position(|record| record.canonical.id() == edge.id())
            .ok_or(ShellError::InvalidOutput("edge record not found"))?;
        let (canonical_orientation, inner_edge) = inner_edges
            .get(record_index)
            .ok_or(ShellError::InvalidOutput("inner edge not found"))?;
        let mapped = if edge.orientation() == *canonical_orientation {
            inner_edge.clone()
        } else {
            inner_edge.inverse()
        };
        edges.push(mapped);
    }
    Ok(edges.into())
}

fn wire_area_orientation<C, S>(
    wire: &Wire<Point3, C>,
    surface: &S,
    outward_sign: f64,
) -> ShellResult<f64>
where
    C: ParametricCurve3D + BoundedCurve<Point = Point3> + Invertible,
    S: ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let mut points = Vec::new();
    for edge in wire.iter() {
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        if !(t0.is_finite() && t1.is_finite()) || (t1 - t0).abs() <= f64::EPSILON {
            return Err(ShellError::UnsupportedSurface);
        }
        const SAMPLES: usize = 6;
        for sample in 0..SAMPLES {
            let t = t0 + (t1 - t0) * sample as f64 / SAMPLES as f64;
            points.push(curve.evaluate(t));
        }
    }
    if points.len() < 3 {
        return Err(ShellError::InvalidOutput("degenerate rim wire"));
    }
    let center = points
        .iter()
        .fold(Point3::origin(), |sum, point| sum + point.to_vec())
        / points.len() as f64;
    let mut area_vector = Vector3::zero();
    for index in 0..points.len() {
        let next = (index + 1) % points.len();
        let first = points[index] - center;
        let second = points[next] - center;
        area_vector += first.cross(second);
    }
    let sample_point = points[0];
    let (u, v) = surface
        .search_nearest_parameter(sample_point, None, 64)
        .ok_or(ShellError::InvalidOutput(
            "rim wire does not lie on its carrier",
        ))?;
    let normal = surface.normal(u, v);
    if normal.magnitude() <= 0.5 {
        return Err(ShellError::InvalidOutput("degenerate rim carrier normal"));
    }
    let normal = normal.normalize() * outward_sign;
    Ok(area_vector.dot(normal))
}

struct PlanarWall {
    outward_normal: Vector3,
    origin: Point3,
    vertices: Vec<Point3>,
}

fn check_opposite_planar_walls<C, S>(
    faces: &[Face<Point3, C, S>],
    face_infos: &[FaceInfo<S>],
    thickness: f64,
    scale: f64,
) -> ShellResult<()>
where
    S: ShapeOpsSurface,
{
    let mut walls = Vec::new();
    for (face_idx, face) in faces.iter().enumerate() {
        let Some(info) = face_infos.get(face_idx) else {
            continue;
        };
        if info.is_open {
            continue;
        }
        let Some(kind) = info.original_surface.try_into_analytic_surface_kind() else {
            continue;
        };
        let AnalyticSurfaceKind::Plane(plane) = kind else {
            continue;
        };
        let orientation_sign = if info.orientation { 1.0 } else { -1.0 };
        let outward_normal = plane.normal() * orientation_sign;
        if !outward_normal.magnitude().is_finite() || outward_normal.magnitude() <= 0.5 {
            continue;
        }
        let vertices: Vec<Point3> = face
            .absolute_boundaries()
            .iter()
            .flat_map(|wire| wire.iter())
            .flat_map(|edge| [edge.front().point(), edge.back().point()])
            .collect();
        if vertices.is_empty() {
            continue;
        }
        walls.push(PlanarWall {
            outward_normal: outward_normal.normalize(),
            origin: plane.origin(),
            vertices,
        });
    }
    for first in 0..walls.len() {
        for second in first + 1..walls.len() {
            let (Some(left), Some(right)) = (walls.get(first), walls.get(second)) else {
                continue;
            };
            if left.outward_normal.dot(right.outward_normal) > -1.0 + 1.0e-9 {
                continue;
            }
            let reference = if left.outward_normal.x.abs() < 0.9 {
                Vector3::unit_x()
            } else {
                Vector3::unit_y()
            };
            let axis_u = left.outward_normal.cross(reference).normalize();
            let axis_v = left.outward_normal.cross(axis_u).normalize();
            let gap = (right.origin - left.origin).dot(left.outward_normal).abs();
            if gap <= TOLERANCE * 4.0 {
                continue;
            }
            let (left_min_u, left_max_u, left_min_v, left_max_v) =
                projected_bounds(&left.vertices, axis_u, axis_v);
            let (right_min_u, right_max_u, right_min_v, right_max_v) =
                projected_bounds(&right.vertices, axis_u, axis_v);
            let tolerance = 1.0e-9 * scale.max(1.0);
            if left_max_u < right_min_u - tolerance
                || right_max_u < left_min_u - tolerance
                || left_max_v < right_min_v - tolerance
                || right_max_v < left_min_v - tolerance
            {
                continue;
            }
            if 2.0 * thickness >= gap - tolerance {
                return Err(ShellError::WallTooThick);
            }
        }
    }
    Ok(())
}

fn projected_bounds(points: &[Point3], axis_u: Vector3, axis_v: Vector3) -> (f64, f64, f64, f64) {
    points.iter().fold(
        (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ),
        |(min_u, max_u, min_v, max_v), point| {
            let vector = point.to_vec();
            let u = vector.dot(axis_u);
            let v = vector.dot(axis_v);
            (min_u.min(u), max_u.max(u), min_v.min(v), max_v.max(v))
        },
    )
}

fn solid_scale<C, S>(solid: &Solid<Point3, C, S>) -> f64 {
    let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for vertex in solid.vertex_iter() {
        let point = vertex.point();
        min.x = min.x.min(point.x);
        min.y = min.y.min(point.y);
        min.z = min.z.min(point.z);
        max.x = max.x.max(point.x);
        max.y = max.y.max(point.y);
        max.z = max.z.max(point.z);
    }
    if !(min.x.is_finite() && max.x.is_finite()) {
        return 1.0;
    }
    (max - min).magnitude().max(1.0)
}

fn mesh_tolerance(scale: f64) -> f64 {
    (scale * 1.0e-3).clamp(1.0e-5, 1.0e-2)
}

fn mesh_volume<C, S>(solid: &Solid<Point3, C, S>, scale: f64) -> ShellResult<f64>
where
    C: ParametricCurve3D
        + BoundedCurve<Point = Point3>
        + ParameterDivision1D<Point = Point3>
        + Send
        + Sync,
    S: ParametricSurface3D
        + ParameterDivision2D
        + SearchParameter<SurfaceParameter, Point = Point3>
        + Send
        + Sync,
{
    let tolerance = mesh_tolerance(scale);
    let polygon = solid
        .triangulation_with_options(TessellationOptions {
            tolerance,
            repair_collapsed_poles: false,
            ..Default::default()
        })
        .to_polygon();
    let volume = polygon.volume();
    if !volume.is_finite() {
        return Err(ShellError::InvalidOutput("non-finite tessellated volume"));
    }
    Ok(volume)
}

fn check_mapped_inner_contacts<C>(specs: &[RimWireSpec<C>], scale: f64) -> ShellResult<()>
where
    C: ParametricCurve3D<Point = Point3> + BoundedCurve<Point = Point3>,
{
    let tolerance = 2.0e-5 * scale.max(1.0);
    let tolerance_squared = tolerance * tolerance;
    let wires: Vec<(usize, Vec<(Point3, Point3)>)> = specs
        .iter()
        .map(|spec| {
            (
                spec.face_idx,
                wire_polyline_segments(&spec.mapped_wire, tolerance),
            )
        })
        .collect();
    for first in 0..wires.len() {
        let Some((first_face, first_segments)) = wires.get(first) else {
            continue;
        };
        for second in first + 1..wires.len() {
            let Some((second_face, second_segments)) = wires.get(second) else {
                continue;
            };
            if first_face != second_face {
                continue;
            }
            for &(a0, a1) in first_segments {
                for &(b0, b1) in second_segments {
                    if segment_distance_squared(a0, a1, b0, b1) <= tolerance_squared {
                        return Err(ShellError::WallTooThick);
                    }
                }
            }
        }
    }
    Ok(())
}

fn wire_polyline_segments<C>(wire: &Wire<Point3, C>, linear_tolerance: f64) -> Vec<(Point3, Point3)>
where
    C: ParametricCurve3D<Point = Point3> + BoundedCurve<Point = Point3>,
{
    const NONLINEAR_SAMPLES: usize = 256;
    let mut segments = Vec::new();
    for edge in wire.iter() {
        let curve = edge.curve();
        let (t0, t1) = curve.range_tuple();
        if !(t0.is_finite() && t1.is_finite()) || (t1 - t0).abs() <= f64::EPSILON {
            continue;
        }
        let start = curve.evaluate(t0);
        let end = curve.evaluate(t1);
        let chord = end - start;
        let chord_length_squared = chord.magnitude2();
        let midpoint = curve.evaluate(0.5 * (t0 + t1));
        let straight = if chord_length_squared <= f64::MIN_POSITIVE {
            false
        } else {
            let relative = midpoint - start;
            let projection = chord * (relative.dot(chord) / chord_length_squared);
            (relative - projection).magnitude() <= linear_tolerance
        };
        if straight {
            segments.push((start, end));
            continue;
        }
        let points: Vec<Point3> = (0..=NONLINEAR_SAMPLES)
            .map(|sample| {
                let fraction = sample as f64 / NONLINEAR_SAMPLES as f64;
                curve.evaluate(t0 + (t1 - t0) * fraction)
            })
            .collect();
        segments.extend(points.windows(2).map(|window| (window[0], window[1])));
    }
    segments
}

fn segment_distance_squared(p1: Point3, q1: Point3, p2: Point3, q2: Point3) -> f64 {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let relative = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(relative);
    let (mut s, mut t);
    if a <= f64::MIN_POSITIVE && e <= f64::MIN_POSITIVE {
        let delta = p1 - p2;
        return delta.dot(delta);
    } else if a <= f64::MIN_POSITIVE {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(relative);
        if e <= f64::MIN_POSITIVE {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denominator = a * e - b * b;
            s = if denominator.abs() > f64::MIN_POSITIVE {
                ((b * f - c * e) / denominator).clamp(0.0, 1.0)
            } else {
                0.0
            };
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    let left = p1 + d1 * s;
    let right = p2 + d2 * t;
    let delta = left - right;
    delta.dot(delta)
}
