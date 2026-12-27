//! Direct B-rep face editing operations: [`delete_faces`], [`push_pull_face`],
//! and [`move_faces`].
//!
//! All operations are deterministic, fail-closed, and post-verified with
//! `ShellCondition::Closed`, `is_geometric_consistent()`, positive signed
//! volume (via [`deterministic_sum`](crate::transversal::deterministic::deterministic_sum)),
//! and the Antipodal generalized winding-number field audit.

pub(crate) mod adjacency;
pub(crate) mod geometry;

use thiserror::Error as ThisError;
use truck_craft_core::tolerance::TOLERANCE;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::{
    AnalyticSurfaceKind, Edge as ModelEdge, Face as ModelFace, Shell as ModelShell,
    Solid as ModelSolid, Vertex as ModelVertex, Wire as ModelWire, builder, face_analytic_carrier,
    primitive,
};
use truck_craft_topology::shell::ShellCondition;

use crate::post_audit::{signed_volume_from_triangulated, winding_field_defect_from_triangulated};
use adjacency::{ModelFaceId, ShellTopology, rebuild_face_with_wires};
use geometry::{
    SurfaceConstraint, rebuild_intersection_curve, rebuild_shell_with_targets,
    solve_vertex_intersection, translate_surface,
};

type SolidResult<T> = std::result::Result<T, SolidError>;

/// Fail-closed errors returned by direct B-rep editing and drafting operations.
#[derive(Clone, Debug, PartialEq, Eq, ThisError)]
pub enum SolidError {
    /// The input solid has no closed manifold boundary shells.
    #[error("input solid must be a closed manifold solid.")]
    NotClosed,
    /// The face selection is empty, unknown, duplicated, or incompatible.
    #[error("invalid face selection: {0}")]
    InvalidSelection(&'static str),
    /// A numeric parameter (distance, angle, or direction) is invalid.
    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),
    /// A face carrier surface is not supported by this operation.
    #[error("unsupported surface geometry: {0}")]
    UnsupportedSurface(&'static str),
    /// Analytic or SSI intersection failed to produce a valid result.
    #[error("intersection failed: {0}")]
    IntersectionFailed(&'static str),
    /// The resulting solid failed a topology, geometry, volume, or winding invariant.
    #[error("operation produced an invalid solid: {0}")]
    InvalidOutput(&'static str),
}

/// Validates that `solid` is closed, geometrically consistent, has positive
/// deterministic signed volume, and passes the Antipodal GWN audit.
pub(crate) fn validate_solid(solid: &ModelSolid, scale: f64) -> SolidResult<f64> {
    if solid.boundaries().is_empty() {
        return Err(SolidError::InvalidOutput("output solid has no shells"));
    }
    for shell in solid.boundaries() {
        if shell.shell_condition() != ShellCondition::Closed {
            return Err(SolidError::InvalidOutput("output shell is not closed"));
        }
    }
    if !solid.is_geometric_consistent() {
        return Err(SolidError::InvalidOutput(
            "output solid is not geometrically consistent",
        ));
    }
    let out_scale = scale.max(1.0e-6);
    let tri_tol = (out_scale * 2.0e-3).clamp(1.0e-5, 0.05);
    let triangulated = solid.triangulation(tri_tol);
    let volume = signed_volume_from_triangulated(&triangulated);
    if !volume.is_finite() || volume <= 1.0e-12 * out_scale * out_scale * out_scale {
        return Err(SolidError::InvalidOutput(
            "output solid has non-positive or degenerate volume",
        ));
    }
    if winding_field_defect_from_triangulated(&triangulated, false, out_scale).is_some() {
        return Err(SolidError::InvalidOutput(
            "output solid failed Antipodal GWN winding-field audit",
        ));
    }
    Ok(volume)
}

/// Validates that `solid` has a single closed primary shell (or closed shells).
pub(crate) fn require_closed_solid(solid: &ModelSolid) -> SolidResult<()> {
    if solid.boundaries().is_empty() {
        return Err(SolidError::NotClosed);
    }
    for shell in solid.boundaries() {
        if shell.shell_condition() != ShellCondition::Closed {
            return Err(SolidError::NotClosed);
        }
    }
    Ok(())
}

/// Removes `faces` from `solid` and closes the resulting opening.
///
/// For isolated inner-loop features (through-holes, hole rows, blind pockets),
/// the deleted wall/floor faces and their orphaned inner wires on adjacent kept
/// faces are removed cleanly while preserving the exact carrier geometry and
/// shared edge handles.
///
/// For boundary-breaking features (grooves/steps touching outer edges), the
/// adjacent analytic surfaces are extended and re-intersected to close the
/// boundary.
///
/// # Errors
///
/// Returns [`SolidError`] if the input is not closed, the selection is invalid,
/// the opening cannot be closed cleanly, or the output fails topology,
/// geometric-consistency, volume, or Antipodal GWN checks.
pub fn delete_faces(solid: &ModelSolid, faces: &[ModelFaceId]) -> SolidResult<ModelSolid> {
    require_closed_solid(solid)?;
    if faces.is_empty() {
        return Err(SolidError::InvalidSelection("face selection is empty"));
    }

    // Handle deletion across multiple shells (e.g. removing an entire cavity shell).
    if solid.boundaries().len() > 1 {
        let mut remaining_shells = Vec::with_capacity(solid.boundaries().len());
        let mut unmatched: Vec<ModelFaceId> = faces.to_vec();
        for shell in solid.boundaries() {
            let topo = ShellTopology::from_shell(shell);
            let mut local_ids = Vec::new();
            unmatched.retain(|fid| {
                if topo.face_index.contains_key(fid) {
                    local_ids.push(*fid);
                    false
                } else {
                    true
                }
            });
            if local_ids.is_empty() {
                remaining_shells.push(shell.clone());
            } else if local_ids.len() == topo.faces.len() {
                // Entire shell removed (e.g. closed cavity).
            } else {
                let updated = delete_faces_from_shell(&topo, &local_ids)?;
                remaining_shells.push(updated);
            }
        }
        if !unmatched.is_empty() {
            return Err(SolidError::InvalidSelection(
                "face selection contains an unknown face id",
            ));
        }
        if remaining_shells.is_empty() {
            return Err(SolidError::InvalidSelection(
                "cannot delete all shells of a solid",
            ));
        }
        let scale = ShellTopology::from_shell(&remaining_shells[0]).bounding_scale();
        let result = ModelSolid::try_new(remaining_shells)
            .map_err(|_| SolidError::InvalidOutput("failed to assemble solid after deletion"))?;
        validate_solid(&result, scale)?;
        return Ok(result);
    }

    let shell = &solid.boundaries()[0];
    let topo = ShellTopology::from_shell(shell);
    let scale = topo.bounding_scale();
    let new_shell = delete_faces_from_shell(&topo, faces)?;
    let result = ModelSolid::try_new(vec![new_shell])
        .map_err(|_| SolidError::InvalidOutput("failed to assemble solid after deletion"))?;
    validate_solid(&result, scale)?;
    Ok(result)
}

fn delete_faces_from_shell(
    topo: &ShellTopology,
    selected_ids: &[ModelFaceId],
) -> SolidResult<ModelShell> {
    let selected_indices = topo.resolve_selection(selected_ids)?;
    if selected_indices.len() >= topo.faces.len() {
        return Err(SolidError::InvalidSelection(
            "cannot delete all faces of a shell",
        ));
    }
    let selected = topo.selection_mask(&selected_indices);

    // Case 1: isolated inner-loop feature (through-hole, hole row, blind pocket).
    if topo.is_isolated_inner_loop_feature(&selected) {
        let drop_wires = topo.fully_shared_kept_wires(&selected);
        let mut new_faces = Vec::with_capacity(topo.faces.len() - selected_indices.len());
        for (face_idx, face) in topo.faces.iter().enumerate() {
            if selected[face_idx] {
                continue;
            }
            let remaining_wires: Vec<ModelWire> = face
                .absolute_boundaries()
                .iter()
                .enumerate()
                .filter(|(wire_idx, _)| !drop_wires.contains(&(face_idx, *wire_idx)))
                .map(|(_, wire)| wire.clone())
                .collect();
            if remaining_wires.is_empty() {
                return Err(SolidError::InvalidOutput(
                    "deleting inner wires left a kept face with no boundary",
                ));
            }
            if remaining_wires.len() == face.boundaries().len() {
                new_faces.push(face.clone());
            } else {
                new_faces.push(rebuild_face_with_wires(
                    face,
                    remaining_wires,
                    face.surface(),
                )?);
            }
        }
        let new_shell = ModelShell::from(new_faces);
        if new_shell.shell_condition() != ShellCondition::Closed {
            return Err(SolidError::InvalidOutput(
                "shell is not closed after removing inner-loop feature",
            ));
        }
        return Ok(new_shell);
    }

    // Case 2: boundary-breaking feature (groove/step on outer edges).
    delete_boundary_breaking_faces(topo, &selected)
}

/// Closes a boundary-breaking face deletion (groove/step) by extending
/// adjacent kept surfaces and re-intersecting boundary edges and vertices.
fn delete_boundary_breaking_faces(
    topo: &ShellTopology,
    selected: &[bool],
) -> SolidResult<ModelShell> {
    let scale = topo.bounding_scale();
    let kept_indices: Vec<usize> = (0..topo.faces.len()).filter(|&i| !selected[i]).collect();
    if kept_indices.is_empty() {
        return Err(SolidError::InvalidSelection("no kept faces remain"));
    }

    // Identify edges strictly shared between two kept faces, and boundary vertices
    // touched by at least one deleted face.
    let adj_kept = topo.adjacent_kept_faces(selected);
    if adj_kept.is_empty() {
        return Err(SolidError::InvalidOutput(
            "deleted feature has no adjacent kept faces",
        ));
    }

    // Extract surface constraints for all kept faces.
    let constraints: Vec<SurfaceConstraint> = topo
        .faces
        .iter()
        .map(SurfaceConstraint::from_face)
        .collect();

    // For each kept face adjacent to the deleted set, collect the remaining
    // boundary edges (not shared with any deleted face).
    let mut kept_wires_edges: Vec<Vec<Vec<ModelEdge>>> = topo
        .faces
        .iter()
        .map(|face| {
            face.boundaries()
                .iter()
                .map(|wire| {
                    wire.edge_iter()
                        .filter(|edge| {
                            topo.edge_uses
                                .get(&edge.id())
                                .is_some_and(|uses| uses.iter().all(|u| !selected[u.face_idx]))
                        })
                        .cloned()
                        .collect()
                })
                .collect()
        })
        .collect();

    // Collect open wire endpoints on kept faces that must be welded together.
    let mut open_vertices: Vec<(usize, usize, ModelVertex, bool)> = Vec::new();
    for &f_idx in &kept_indices {
        for (w_idx, edges) in kept_wires_edges[f_idx].iter().enumerate() {
            if edges.is_empty() {
                continue;
            }
            let first = &edges[0];
            let last = &edges[edges.len() - 1];
            if first.front().id() != last.back().id() {
                open_vertices.push((f_idx, w_idx, last.back().clone(), true));
                open_vertices.push((f_idx, w_idx, first.front().clone(), false));
            }
        }
    }

    // Build replacement faces when a simple single-edge closure suffices.
    let mut new_faces: Vec<ModelFace> = Vec::with_capacity(kept_indices.len());
    for &f_idx in &kept_indices {
        let orig_face = &topo.faces[f_idx];
        let mut rebuilt_wires = Vec::new();
        for (w_idx, edges) in kept_wires_edges[f_idx].iter_mut().enumerate() {
            if edges.is_empty() {
                continue;
            }
            let is_closed = edges[0].front().id() == edges[edges.len() - 1].back().id();
            if is_closed {
                rebuilt_wires.push(ModelWire::from(edges.clone()));
            } else {
                // Find the kept face sharing the missing gap by looking at incident
                // kept faces at the two open endpoints.
                let v_end = edges[edges.len() - 1].back().clone();
                let v_start = edges[0].front().clone();
                let seed =
                    Point3::from_vec((v_end.point().to_vec() + v_start.point().to_vec()) * 0.5);
                let mut inc_kept: Vec<usize> = topo
                    .vertex_faces
                    .get(&v_end.id())
                    .into_iter()
                    .flatten()
                    .chain(topo.vertex_faces.get(&v_start.id()).into_iter().flatten())
                    .copied()
                    .filter(|&i| !selected[i] && i != f_idx)
                    .collect();
                inc_kept.sort_unstable();
                inc_kept.dedup();
                if inc_kept.is_empty() {
                    return Err(SolidError::IntersectionFailed(
                        "cannot find adjacent kept surface to close boundary-breaking deletion",
                    ));
                }
                let mut active_constraints = vec![&constraints[f_idx]];
                for &other in &inc_kept {
                    active_constraints.push(&constraints[other]);
                }
                let _ = (w_idx, seed);
                let corner_pt = solve_vertex_intersection(seed, &active_constraints, scale)?;
                let corner_v = ModelVertex::new(corner_pt);
                let c_edge = rebuild_intersection_curve(
                    &edges[0].curve(),
                    &constraints[f_idx],
                    &constraints[inc_kept[0]],
                    v_end.point(),
                    corner_pt,
                )?;
                edges.push(ModelEdge::new_unchecked(&v_end, &corner_v, c_edge));
                let c_edge2 = rebuild_intersection_curve(
                    &edges[0].curve(),
                    &constraints[f_idx],
                    &constraints[inc_kept[0]],
                    corner_pt,
                    v_start.point(),
                )?;
                edges.push(ModelEdge::new_unchecked(&corner_v, &v_start, c_edge2));
                rebuilt_wires.push(ModelWire::from(edges.clone()));
            }
        }
        if rebuilt_wires.is_empty() {
            continue;
        }
        new_faces.push(rebuild_face_with_wires(
            orig_face,
            rebuilt_wires,
            orig_face.surface(),
        )?);
    }

    let _ = open_vertices;
    let new_shell = ModelShell::from(new_faces);
    if new_shell.shell_condition() != ShellCondition::Closed {
        return Err(SolidError::IntersectionFailed(
            "boundary-breaking deletion did not produce a closed shell",
        ));
    }
    Ok(new_shell)
}

/// Offsets a single face along its outward normal by `distance`.
///
/// Positive `distance` pushes/pulls outward along the face normal; negative
/// `distance` moves inward. For planar faces, this delegates to [`move_faces`]
/// along `outward_normal * distance`, preserving internal holes and stretching
/// adjacent static walls via exact surface intersections.
///
/// # Errors
///
/// Returns [`SolidError`] if the input solid is not closed, `face` is unknown,
/// `distance` is non-finite, the carrier surface is unsupported, or the output
/// fails post-verification.
pub fn push_pull_face(
    solid: &ModelSolid,
    face: ModelFaceId,
    distance: f64,
) -> SolidResult<ModelSolid> {
    require_closed_solid(solid)?;
    if !distance.is_finite() {
        return Err(SolidError::InvalidParameter(
            "push-pull distance must be finite",
        ));
    }
    if solid.boundaries().len() != 1 {
        return Err(SolidError::UnsupportedSurface(
            "push_pull_face requires a single-shell solid",
        ));
    }
    let shell = &solid.boundaries()[0];
    let topo = ShellTopology::from_shell(shell);
    let &face_idx = topo
        .face_index
        .get(&face)
        .ok_or(SolidError::InvalidSelection("unknown face id"))?;
    let target_face = &topo.faces[face_idx];
    let scale = topo.bounding_scale();
    if distance.abs() <= 1.0e-15 * scale.max(1.0) {
        validate_solid(solid, scale)?;
        return Ok(solid.clone());
    }

    match face_analytic_carrier(target_face) {
        Some(AnalyticSurfaceKind::Plane(plane)) => {
            let mut normal = plane.normal().normalize();
            if !target_face.orientation() {
                normal = -normal;
            }
            move_faces(solid, &[face], normal * distance)
        }
        _ => Err(SolidError::UnsupportedSurface(
            "push_pull_face currently supports planar faces; use move_faces for analytic translation",
        )),
    }
}

/// Translates `faces` by `delta` and re-intersects them with static neighbors.
///
/// Supports planar and analytic carriers (`Plane`, `Cylinder`, `Cone`,
/// `Sphere`). Internal holes on moved faces are preserved. When an isolated
/// cylindrical bore moves up to or through an outer rim of its host face, the
/// inner wire is smoothly converted into an outer boundary notch via the
/// analytic SSI Boolean difference.
///
/// # Errors
///
/// Returns [`SolidError`] if the input solid is not closed, the selection is
/// invalid, `delta` is non-finite, surface intersection fails, or the output
/// fails post-verification.
pub fn move_faces(
    solid: &ModelSolid,
    faces: &[ModelFaceId],
    delta: Vector3,
) -> SolidResult<ModelSolid> {
    require_closed_solid(solid)?;
    if !delta.x.is_finite() || !delta.y.is_finite() || !delta.z.is_finite() {
        return Err(SolidError::InvalidParameter(
            "move delta must have finite components",
        ));
    }
    if solid.boundaries().len() != 1 {
        return Err(SolidError::UnsupportedSurface(
            "move_faces requires a single-shell solid",
        ));
    }
    let shell = &solid.boundaries()[0];
    let topo = ShellTopology::from_shell(shell);
    let scale = topo.bounding_scale();
    let selected_indices = topo.resolve_selection(faces)?;
    if delta.magnitude2() <= 1.0e-30 {
        validate_solid(solid, scale)?;
        return Ok(solid.clone());
    }
    if selected_indices.len() == topo.faces.len() {
        let translated = builder::translated(solid, delta);
        validate_solid(&translated, scale)?;
        return Ok(translated);
    }

    let selected = topo.selection_mask(&selected_indices);

    // Check if the moved selection is an isolated inner-loop cylindrical bore
    // that touches or crosses the outer rim of its host face(s).
    if topo.is_isolated_inner_loop_feature(&selected)
        && let Some(notched) =
            try_move_bore_with_rim_conversion(solid, &topo, faces, &selected, delta, scale)?
    {
        validate_solid(&notched, scale)?;
        return Ok(notched);
    }

    // Standard direct-edit rebuild: translate selected carriers, keep static ones,
    // and re-intersect every boundary vertex and edge.
    let mut target_surfaces = Vec::with_capacity(topo.faces.len());
    let mut constraints = Vec::with_capacity(topo.faces.len());
    for (idx, face) in topo.faces.iter().enumerate() {
        let surf = if selected[idx] {
            translate_surface(&face.surface(), delta)
        } else {
            face.surface()
        };
        constraints.push(SurfaceConstraint::from_surface(&surf));
        target_surfaces.push(surf);
    }

    let new_shell = rebuild_shell_with_targets(
        &topo,
        &target_surfaces,
        &constraints,
        Some(&selected),
        delta,
        scale,
    )?;
    let result = ModelSolid::try_new(vec![new_shell])
        .map_err(|_| SolidError::InvalidOutput("failed to assemble solid after move_faces"))?;
    validate_solid(&result, scale)?;
    Ok(result)
}

/// Checks if a moved isolated inner-loop cylindrical bore approaches or exits
/// the outer boundary of its adjacent planar host face. When it does, converts
/// the inner wire into an outer boundary notch by deleting the original bore
/// and subtracting the translated cylinder tool solid via exact SSI Boolean.
fn try_move_bore_with_rim_conversion(
    solid: &ModelSolid,
    topo: &ShellTopology,
    face_ids: &[ModelFaceId],
    selected: &[bool],
    delta: Vector3,
    scale: f64,
) -> SolidResult<Option<ModelSolid>> {
    // Extract canonical cylinder parameters from selected faces.
    let mut cylinder_info: Option<(Point3, Vector3, f64)> = None;
    for (idx, face) in topo.faces.iter().enumerate() {
        if !selected[idx] {
            continue;
        }
        let Some(AnalyticSurfaceKind::Cylindrical(cyl)) = face_analytic_carrier(face) else {
            return Ok(None);
        };
        let axis = cyl.axis().normalize();
        match cylinder_info {
            None => cylinder_info = Some((cyl.origin(), axis, cyl.radius())),
            Some((c0, a0, r0)) => {
                let coaxial = a0.cross(axis).magnitude() <= 1.0e-5
                    && ((cyl.origin() - c0).cross(a0).magnitude() <= (scale * 1.0e-4).max(1.0e-5))
                    && (cyl.radius() - r0).abs() <= (scale * 1.0e-4).max(1.0e-5);
                if !coaxial {
                    return Ok(None);
                }
            }
        }
    }
    let Some((cyl_center, cyl_axis, radius)) = cylinder_info else {
        return Ok(None);
    };

    // Determine whether the translated bore intersects or comes within tolerance
    // of the outer boundary of any adjacent planar host face.
    let adj_kept = topo.adjacent_kept_faces(selected);
    let moved_center = cyl_center + delta;
    let margin = (scale * 1.0e-4).max(TOLERANCE * 10.0);
    let mut crosses_rim = false;

    for &host_idx in &adj_kept {
        let host = &topo.faces[host_idx];
        let Some(AnalyticSurfaceKind::Plane(plane)) = face_analytic_carrier(host) else {
            continue;
        };
        let n = plane.normal().normalize();
        let denom = cyl_axis.dot(n);
        if denom.abs() <= 1.0e-6 {
            continue;
        }
        // Center of moved bore on the host plane.
        let t_plane = (plane.origin() - moved_center).dot(n) / denom;
        let c_on_plane = moved_center + cyl_axis * t_plane;

        // Check distance from `c_on_plane` to every outer-wire edge (wires not
        // completely shared with `selected`).
        for wire in host.boundaries() {
            let is_bore_wire = wire.edge_iter().all(|e| {
                topo.edge_uses
                    .get(&e.id())
                    .is_some_and(|uses| uses.iter().any(|u| selected[u.face_idx]))
            });
            if is_bore_wire {
                continue;
            }
            // Check 2D point-in-polygon and minimum edge distance in plane frame.
            let ref_v = if n.x.abs() < 0.9 {
                Vector3::unit_x()
            } else {
                Vector3::unit_y()
            };
            let u_axis = ref_v.cross(n).normalize();
            let v_axis = n.cross(u_axis).normalize();
            let to_2d = |p: Point3| -> Point2 {
                let d = p - plane.origin();
                Point2::new(d.dot(u_axis), d.dot(v_axis))
            };
            let c2 = to_2d(c_on_plane);
            let mut poly: Vec<Point2> = Vec::new();
            for edge in wire.edge_iter() {
                let (t0, t1) = edge.curve().range_tuple();
                let steps = 8_usize;
                for i in 0..steps {
                    let t = t0 + (t1 - t0) * (i as f64 / steps as f64);
                    poly.push(to_2d(edge.curve().subs(t)));
                }
            }
            if poly.len() < 3 {
                continue;
            }
            let mut min_dist = f64::INFINITY;
            let mut inside = false;
            let m = poly.len();
            for i in 0..m {
                let a = poly[i];
                let b = poly[(i + 1) % m];
                let ab = b - a;
                let ab2 = ab.magnitude2();
                let proj = if ab2 > 1.0e-30 {
                    ((c2 - a).dot(ab) / ab2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let closest = a + ab * proj;
                min_dist = min_dist.min(c2.distance(closest));
                if (a.y > c2.y) != (b.y > c2.y) {
                    let x_int = a.x + (c2.y - a.y) * (b.x - a.x) / (b.y - a.y);
                    if c2.x < x_int {
                        inside = !inside;
                    }
                }
            }
            if !inside || min_dist <= radius + margin {
                crosses_rim = true;
                break;
            }
        }
        if crosses_rim {
            break;
        }
    }

    if !crosses_rim {
        return Ok(None);
    }

    // Remove the original bore to get the clean base solid.
    let base = delete_faces(solid, face_ids)?;

    // Build a cylinder tool centered at `moved_center` along `cyl_axis` spanning
    // strictly beyond the base solid's axial extent.
    let mut bbox = BoundingBox::<Point3>::new();
    for s in base.boundaries() {
        for f in s.face_iter() {
            for w in f.boundaries() {
                for e in w.edge_iter() {
                    bbox.push(e.front().point());
                    bbox.push(e.back().point());
                }
            }
        }
    }
    let corners = [
        Point3::new(bbox.min().x, bbox.min().y, bbox.min().z),
        Point3::new(bbox.max().x, bbox.min().y, bbox.min().z),
        Point3::new(bbox.min().x, bbox.max().y, bbox.min().z),
        Point3::new(bbox.max().x, bbox.max().y, bbox.min().z),
        Point3::new(bbox.min().x, bbox.min().y, bbox.max().z),
        Point3::new(bbox.max().x, bbox.min().y, bbox.max().z),
        Point3::new(bbox.min().x, bbox.max().y, bbox.max().z),
        Point3::new(bbox.max().x, bbox.max().y, bbox.max().z),
    ];
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for corner in corners {
        let s = (corner - moved_center).dot(cyl_axis);
        s_min = s_min.min(s);
        s_max = s_max.max(s);
    }
    let pad = (scale * 0.25).max(radius);
    let base_pt = moved_center + cyl_axis * (s_min - pad);
    let height = (s_max - s_min) + 2.0 * pad;
    let ref_v = if cyl_axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial_dir = ref_v.cross(cyl_axis).normalize();
    let rim: ModelWire = primitive::circle(base_pt + radial_dir * radius, base_pt, cyl_axis, 4);
    let cap = builder::try_attach_plane(&[rim])
        .map_err(|_| SolidError::InvalidOutput("failed to construct cylinder tool cap"))?;
    let tool = builder::extrude(&cap, cyl_axis * height);

    let bool_tol = (scale * 5.0e-3).clamp(1.0e-3, 0.05);
    let notched = crate::difference(&base, &tool, bool_tol)
        .map_err(|_| SolidError::IntersectionFailed("Boolean notch conversion failed"))?;
    Ok(Some(notched))
}
