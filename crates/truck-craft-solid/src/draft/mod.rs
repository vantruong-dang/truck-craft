//! General B-rep face drafting (`draft_faces`).
//!
//! Tilts selected planar, coaxial cylindrical/conical, and pull-parallel ruled
//! faces around their intersection with a neutral plane along a pull direction
//! by `angle_rad`. Planar normals rotate analytically around
//! `L = F ∩ neutral_plane` to machine precision (`~1e-15`). Coaxial cylindrical
//! and conical faces are replaced by exact
//! [`RevolutionSurface`](truck_craft_geometry::prelude::RevolutionSurface)
//! cones passing through the intersection circle on `neutral_plane`. Ruled
//! spline/extruded faces whose rulings are parallel to `pull_dir` are replaced
//! by ruled B-spline surfaces pivoted where each ruling meets `neutral_plane`.
//! Non-planar drafts are computed in a
//! [`CanonicalFrame`](truck_craft_geometry::prelude::CanonicalFrame) anchored at
//! the neutral-plane origin and aligned with `pull_dir`, so the result is
//! invariant under rigid motions and uniform scaling.

mod extrusion;

pub use crate::offset::shell_solid_closed_void;

use std::f64::consts::FRAC_PI_2;

use truck_craft_core::tolerance::TOLERANCE;
use truck_craft_geometry::prelude::*;
use truck_craft_modeling::{
    AnalyticSurfaceKind, Curve as ModelCurve, Edge as ModelEdge, Face as ModelFace,
    Shell as ModelShell, Solid as ModelSolid, Surface as ModelSurface, Vertex as ModelVertex,
    builder, face_analytic_carrier,
};
use truck_craft_traits::IncludeCurve;

use crate::direct_edit::SolidError;
use crate::direct_edit::adjacency::{ModelFaceId, ShellTopology};
use crate::direct_edit::geometry::{
    SurfaceConstraint, plane_from_origin_and_normal, rebuild_shell_with_targets,
};
use crate::direct_edit::require_closed_solid;
use crate::post_audit::{AuditFailure, AuditPolicy, UnauditedSolid};

type SolidResult<T> = std::result::Result<T, SolidError>;

/// Local characteristic tolerance used for conical construction checks.
const LOCAL_TOLERANCE: f64 = 1.0e-6;

/// Minimum distance of the new generator angle from horizontal before the
/// draft is rejected as degenerate.
const CONE_ANGLE_MARGIN: f64 = 1.0e-4;

/// Drafts `faces` relative to `neutral_plane` along `pull_dir` by `angle_rad`.
///
/// Positive `angle_rad` tapers outer walls inward as the coordinate along
/// `pull_dir` increases above `neutral_plane` (standard mold-release draft),
/// and expands walls below `neutral_plane`. Inner cylindrical/conical holes
/// expand going up along `pull_dir` so a core pin can withdraw cleanly.
///
/// # Errors
///
/// Returns [`SolidError`] if the solid is not closed, the face selection is
/// empty/invalid, `pull_dir` or `angle_rad` is degenerate, a drafted face has
/// an unsupported surface type or is perpendicular to `pull_dir`, surface
/// intersection fails, or the resulting solid fails the strict post-audit.
pub fn draft_faces(
    solid: &ModelSolid,
    faces: &[ModelFaceId],
    pull_dir: Vector3,
    neutral_plane: Plane,
    angle_rad: f64,
) -> SolidResult<ModelSolid> {
    require_closed_solid(solid)?;
    if solid.boundaries().len() != 1 {
        return Err(SolidError::UnsupportedSurface(
            "draft_faces requires a single-shell solid",
        ));
    }
    if !pull_dir.x.is_finite() || !pull_dir.y.is_finite() || !pull_dir.z.is_finite() {
        return Err(SolidError::InvalidParameter(
            "pull direction must have finite components",
        ));
    }
    let pull_mag = pull_dir.magnitude();
    if pull_mag <= 1.0e-12 {
        return Err(SolidError::InvalidParameter(
            "pull direction must be non-zero",
        ));
    }
    let pull_unit = pull_dir / pull_mag;
    if !angle_rad.is_finite() || angle_rad.abs() >= FRAC_PI_2 - 1.0e-6 {
        return Err(SolidError::InvalidParameter(
            "draft angle must be finite and strictly within (-pi/2, pi/2)",
        ));
    }
    let shell = &solid.boundaries()[0];
    let topo = ShellTopology::from_shell(shell);
    let scale = topo.bounding_scale();
    let selected_indices = topo.resolve_selection(faces)?;
    if angle_rad.abs() <= 1.0e-15 {
        return seal_draft_solid(solid.clone());
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(SolidError::InvalidParameter(
            "draft_faces requires a finite positive solid scale",
        ));
    }
    let mut np_normal = neutral_plane.normal().normalize();
    if np_normal.dot(pull_unit) < 0.0 {
        np_normal = -np_normal;
    }
    let np_origin = neutral_plane.origin();
    let planar_only = selected_indices.iter().all(|&index| {
        topo.faces.get(index).is_some_and(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Plane(_))
            )
        })
    });
    if planar_only {
        return draft_faces_stage(
            solid,
            faces,
            pull_unit,
            np_origin,
            np_normal,
            angle_rad,
            TOLERANCE * 0.5,
        );
    }
    // INVARIANT (WHY): All non-planar draft math runs in the canonical frame
    // whose +Z axis is `pull_unit`, origin is on the neutral plane, and length
    // unit is the solid bounding scale. Normalizing the working solid into
    // that frame makes conical and ruled-spline drafting SE(3)- and
    // scale-invariant; world-space tolerances would drift under rotation and
    // scaling. Guarded by the SE(3) and scale tests in
    // `stage2g_1b_audit_and_draft`.
    let frame = CanonicalFrame::from_axis_origin(np_origin, pull_unit, scale).ok_or(
        SolidError::InvalidParameter("invalid canonical draft frame"),
    )?;
    let canonical_solid = builder::transformed(solid, world_to_canonical_matrix(&frame));
    let canonical_faces: Vec<ModelFace> = canonical_solid
        .boundaries()
        .first()
        .map(|canonical_shell| canonical_shell.face_iter().cloned().collect())
        .unwrap_or_default();
    if canonical_faces.len() != topo.faces.len() {
        return Err(SolidError::InvalidOutput(
            "canonical draft transform changed face count",
        ));
    }
    let canonical_ids: Vec<ModelFaceId> = selected_indices
        .iter()
        .filter_map(|&index| canonical_faces.get(index).map(ModelFace::id))
        .collect();
    if canonical_ids.len() != selected_indices.len() {
        return Err(SolidError::InvalidOutput(
            "canonical draft face mapping failed",
        ));
    }
    let canonical_normal = Vector3::new(
        frame.axis_x().dot(np_normal),
        frame.axis_y().dot(np_normal),
        frame.axis_z().dot(np_normal),
    );
    let canonical_result = draft_faces_stage(
        &canonical_solid,
        &canonical_ids,
        Vector3::unit_z(),
        Point3::origin(),
        canonical_normal,
        angle_rad,
        TOLERANCE * 0.5 / frame.scale(),
    )?;
    let world_result = builder::transformed(&canonical_result, canonical_to_world_matrix(&frame));
    seal_draft_solid(world_result)
}

fn world_to_canonical_matrix(frame: &CanonicalFrame) -> Matrix4 {
    let inv = frame.inv_scale();
    let axis_x = frame.axis_x();
    let axis_y = frame.axis_y();
    let axis_z = frame.axis_z();
    let origin = frame.origin().to_vec();
    let col0 = Vector3::new(axis_x.x, axis_y.x, axis_z.x) * inv;
    let col1 = Vector3::new(axis_x.y, axis_y.y, axis_z.y) * inv;
    let col2 = Vector3::new(axis_x.z, axis_y.z, axis_z.z) * inv;
    let translation =
        Vector3::new(axis_x.dot(origin), axis_y.dot(origin), axis_z.dot(origin)) * -inv;
    Matrix4::from_cols(
        col0.extend(0.0),
        col1.extend(0.0),
        col2.extend(0.0),
        translation.extend(1.0),
    )
}

fn canonical_to_world_matrix(frame: &CanonicalFrame) -> Matrix4 {
    let scale = frame.scale();
    Matrix4::from_cols(
        (frame.axis_x() * scale).extend(0.0),
        (frame.axis_y() * scale).extend(0.0),
        (frame.axis_z() * scale).extend(0.0),
        frame.origin().to_vec().extend(1.0),
    )
}

fn draft_faces_stage(
    solid: &ModelSolid,
    faces: &[ModelFaceId],
    pull_unit: Vector3,
    np_origin: Point3,
    np_normal: Vector3,
    angle_rad: f64,
    accuracy_tol: f64,
) -> SolidResult<ModelSolid> {
    require_closed_solid(solid)?;
    if solid.boundaries().len() != 1 {
        return Err(SolidError::UnsupportedSurface(
            "draft_faces requires a single-shell solid",
        ));
    }
    let shell = &solid.boundaries()[0];
    let topo = ShellTopology::from_shell(shell);
    let scale = topo.bounding_scale();
    let selected_indices = topo.resolve_selection(faces)?;
    if angle_rad.abs() <= 1.0e-15 {
        return seal_draft_solid(solid.clone());
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(SolidError::InvalidParameter(
            "draft_faces requires a finite positive solid scale",
        ));
    }
    let selected = topo.selection_mask(&selected_indices);
    let frame = CanonicalFrame::from_axis_origin(np_origin, pull_unit, scale).ok_or(
        SolidError::InvalidParameter("invalid canonical draft frame"),
    )?;

    let mut target_surfaces = Vec::with_capacity(topo.faces.len());
    let mut constraints = Vec::with_capacity(topo.faces.len());
    let mut coaxial_faces = Vec::new();
    let mut bspline_faces = Vec::new();

    for (idx, face) in topo.faces.iter().enumerate() {
        if !selected[idx] {
            let surf = face.surface();
            constraints.push(SurfaceConstraint::from_surface(&surf));
            target_surfaces.push(surf);
            continue;
        }
        let (surf, constraint) =
            draft_single_face(face, pull_unit, np_origin, np_normal, angle_rad, &frame)?;
        if matches!(surf, ModelSurface::RevolutionSurface(_))
            && matches!(
                &constraint,
                SurfaceConstraint::Cylinder { .. } | SurfaceConstraint::Cone { .. }
            )
        {
            coaxial_faces.push(idx);
        }
        if matches!(surf, ModelSurface::BsplineSurface(_)) {
            bspline_faces.push(idx);
        }
        target_surfaces.push(surf);
        constraints.push(constraint);
    }

    let new_shell = rebuild_shell_with_targets(
        &topo,
        &target_surfaces,
        &constraints,
        None,
        Vector3::zero(),
        scale,
    )?;
    snap_coaxial_vertices(&new_shell, &topo, &coaxial_faces, &constraints, scale)?;
    align_coaxial_surface_seams(&new_shell, &coaxial_faces, scale)?;
    refine_drafted_edges(
        &new_shell,
        &constraints,
        &target_surfaces,
        &bspline_faces,
        accuracy_tol,
    )?;
    let result = ModelSolid::try_new(vec![new_shell])
        .map_err(|_| SolidError::InvalidOutput("failed to assemble drafted solid"))?;
    seal_draft_solid(result)
}

// INVARIANT (WHY): Re-solving rim vertices from their original seeds on the
// drafted coaxial constraint and cap plane removes tangential drift in the
// underdetermined circle intersection, keeping top and bottom rim vertices on
// matching radial rays. Guarded by the SE(3) test in
// `stage2g_1b_audit_and_draft`.
fn snap_coaxial_vertices(
    shell: &ModelShell,
    topology: &ShellTopology,
    coaxial_faces: &[usize],
    constraints: &[SurfaceConstraint],
    scale: f64,
) -> SolidResult<()> {
    if coaxial_faces.is_empty() {
        return Ok(());
    }
    let faces: Vec<ModelFace> = shell.face_iter().cloned().collect();
    let mut seeds: Vec<(ModelVertex, Point3)> = Vec::new();
    for (face_idx, original_face) in topology.faces.iter().enumerate() {
        let Some(result_face) = faces.get(face_idx) else {
            continue;
        };
        let original_wires = original_face.absolute_boundaries();
        let result_wires = result_face.absolute_boundaries();
        for (original_wire, result_wire) in original_wires.iter().zip(result_wires.iter()) {
            for (original_edge, result_edge) in
                original_wire.edge_iter().zip(result_wire.edge_iter())
            {
                for (result_vertex, original_point) in [
                    (result_edge.front().clone(), original_edge.front().point()),
                    (result_edge.back().clone(), original_edge.back().point()),
                ] {
                    let vertex_id = result_vertex.id();
                    if !seeds.iter().any(|(known, _)| known.id() == vertex_id) {
                        seeds.push((result_vertex, original_point));
                    }
                }
            }
        }
    }
    let mut records: Vec<(ModelVertex, Vec<usize>)> = Vec::new();
    for (face_idx, face) in faces.iter().enumerate() {
        for edge in face.edge_iter() {
            for vertex in [edge.front().clone(), edge.back().clone()] {
                let vertex_id = vertex.id();
                if let Some((_, incident)) = records
                    .iter_mut()
                    .find(|(known, _)| known.id() == vertex_id)
                {
                    if !incident.contains(&face_idx) {
                        incident.push(face_idx);
                    }
                } else {
                    records.push((vertex, vec![face_idx]));
                }
            }
        }
    }
    let tolerance = (scale * 1.0e-10).max(1.0e-12);
    for (vertex, incident) in records {
        if !incident
            .iter()
            .any(|face_idx| coaxial_faces.contains(face_idx))
        {
            continue;
        }
        let vertex_id = vertex.id();
        let Some((_, seed)) = seeds.iter().find(|(known, _)| known.id() == vertex_id) else {
            continue;
        };
        let mut active: Vec<&SurfaceConstraint> = Vec::new();
        for &face_idx in &incident {
            let constraint = &constraints[face_idx];
            if !active.iter().any(|known| std::ptr::eq(*known, constraint)) {
                active.push(constraint);
            }
        }
        if active.is_empty() || active.len() > 2 {
            continue;
        }
        let Some(snapped) = project_to_constraints(*seed, &active) else {
            return Err(SolidError::IntersectionFailed(
                "failed to snap drafted coaxial vertex",
            ));
        };
        if snapped.distance(vertex.point()) > tolerance {
            vertex.set_point(snapped);
        }
    }
    Ok(())
}

// INVARIANT (WHY): A full-revolution drafted cone/cylinder surface parameter
// seam must pass through a solved rim vertex, otherwise tessellation emits a
// near-duplicate seam vertex and an open sliver. Re-aligning the generator
// radial to a real result vertex keeps the closed shell mesh watertight under
// arbitrary SE(3) placements. Guarded by the SE(3) test in
// `stage2g_1b_audit_and_draft`.
fn align_coaxial_surface_seams(
    shell: &ModelShell,
    coaxial_faces: &[usize],
    scale: f64,
) -> SolidResult<()> {
    if coaxial_faces.is_empty() {
        return Ok(());
    }
    let faces: Vec<ModelFace> = shell.face_iter().cloned().collect();
    let tolerance = (scale * 1.0e-9).max(1.0e-12);
    for &face_idx in coaxial_faces {
        let Some(face) = faces.get(face_idx) else {
            return Err(SolidError::InvalidOutput(
                "drafted coaxial face missing after rebuild",
            ));
        };
        let ModelSurface::RevolutionSurface(processor) = face.surface() else {
            continue;
        };
        let origin = processor.origin();
        let raw_axis = processor.axis();
        let Some(axis) = normalize_direction(raw_axis) else {
            return Err(SolidError::InvalidOutput(
                "drafted coaxial surface has a degenerate axis",
            ));
        };
        let ModelCurve::Line(line) = processor.entity_curve().clone() else {
            return Err(SolidError::InvalidOutput(
                "drafted coaxial surface has a non-line generator",
            ));
        };
        let mut radial_world: Option<Vector3> = None;
        for wire in face.boundaries() {
            for edge in wire.edge_iter() {
                for point in [edge.absolute_front().point(), edge.absolute_back().point()] {
                    let relative = point - origin;
                    let axial = relative.dot(axis);
                    let radial = relative - axis * axial;
                    let length = radial.magnitude();
                    if length.is_finite() && length > tolerance {
                        radial_world = Some(radial / length);
                        break;
                    }
                }
                if radial_world.is_some() {
                    break;
                }
            }
            if radial_world.is_some() {
                break;
            }
        }
        let radial_world = radial_world.ok_or(SolidError::InvalidOutput(
            "drafted coaxial face has no off-axis result vertex",
        ))?;
        let low_relative = line.0 - origin;
        let high_relative = line.1 - origin;
        let low_axial = low_relative.dot(axis);
        let high_axial = high_relative.dot(axis);
        let low_radius = (low_relative - axis * low_axial).magnitude();
        let high_radius = (high_relative - axis * high_axial).magnitude();
        let new_low = origin + axis * low_axial + radial_world * low_radius;
        let new_high = origin + axis * high_axial + radial_world * high_radius;
        let generator = ModelCurve::Line(Line(new_low, new_high));
        let revolved = RevolutionSurface::by_revolution(generator, origin, raw_axis);
        let mut replacement = Processor::new(revolved);
        if !processor.orientation() {
            replacement.invert();
        }
        face.set_surface(ModelSurface::RevolutionSurface(replacement));
    }
    Ok(())
}

fn project_to_constraints(mut point: Point3, active: &[&SurfaceConstraint]) -> Option<Point3> {
    if active.is_empty() {
        return Some(point);
    }
    for _ in 0..96 {
        let evaluations: Vec<(f64, Vector3)> = active.iter().map(|c| c.eval(point)).collect();
        let max_residual = evaluations
            .iter()
            .map(|(value, _)| value.abs())
            .fold(0.0_f64, f64::max);
        if max_residual <= 1.0e-12 {
            return Some(point);
        }
        let (f0, g0) = evaluations[0];
        if active.len() == 1 {
            let g0_sq = g0.dot(g0);
            if !g0_sq.is_finite() || g0_sq <= 1.0e-20 {
                return None;
            }
            point += g0 * (-f0 / g0_sq);
            continue;
        }
        let (f1, g1) = evaluations[1];
        let m00 = g0.dot(g0);
        let m01 = g0.dot(g1);
        let m11 = g1.dot(g1);
        let det = m00 * m11 - m01 * m01;
        if !det.is_finite() || det.abs() <= 1.0e-20 {
            return None;
        }
        let inv = 1.0 / det;
        let l0 = (-f0 * m11 + f1 * m01) * inv;
        let l1 = (f0 * m01 - f1 * m00) * inv;
        point += g0 * l0 + g1 * l1;
    }
    let final_error = active
        .iter()
        .map(|c| c.eval(point).0.abs())
        .fold(0.0_f64, f64::max);
    (final_error <= 1.0e-11).then_some(point)
}

// INVARIANT (WHY): Generic surface-cap intersection edges are fitted by the
// shared rebuilder from 33 chord-length samples, whose cubic interpolation can
// sit just above the 1e-6 geometric-inclusion tolerance for curved ruled
// faces. Refining only failing edges with 129 projected samples keeps every
// edge on its adjacent drafted carrier without changing well-conditioned edges.
// Guarded by the parameter matrix in `stage2g_1b_audit_and_draft`.
fn edge_surface_deviation(curve: &ModelCurve, surface: &ModelSurface) -> f64 {
    let (t0, t1) = curve.range_tuple();
    if !t0.is_finite() || !t1.is_finite() {
        return f64::INFINITY;
    }
    let mut worst = 0.0_f64;
    for index in 0..=16 {
        let parameter = t0 + (t1 - t0) * index as f64 / 16.0;
        let point = curve.evaluate(parameter);
        let Some((u, v)) = surface.search_nearest_parameter(point, None, 64) else {
            return f64::INFINITY;
        };
        worst = worst.max(surface.evaluate(u, v).distance(point));
    }
    worst
}

fn refine_drafted_edges(
    shell: &ModelShell,
    constraints: &[SurfaceConstraint],
    target_surfaces: &[ModelSurface],
    bspline_faces: &[usize],
    accuracy_tol: f64,
) -> SolidResult<()> {
    let faces: Vec<ModelFace> = shell.face_iter().cloned().collect();
    let mut records: Vec<(ModelEdge, Vec<usize>)> = Vec::new();
    for (face_idx, face) in faces.iter().enumerate() {
        for edge in face.edge_iter() {
            let edge_id = edge.id();
            if let Some((_, incident)) = records.iter_mut().find(|(known, _)| known.id() == edge_id)
            {
                if !incident.contains(&face_idx) {
                    incident.push(face_idx);
                }
            } else {
                records.push((edge, vec![face_idx]));
            }
        }
    }
    for (edge, incident) in records {
        let p0 = edge.absolute_front().point();
        let p1 = edge.absolute_back().point();
        let current = edge.curve();
        let endpoint_mismatch =
            current.front().distance(p0) > 1.0e-9 || current.back().distance(p1) > 1.0e-9;
        let needs_refine = endpoint_mismatch
            || incident.iter().any(|&face_idx| {
                if bspline_faces.contains(&face_idx) {
                    !target_surfaces[face_idx].include(&current)
                        || edge_surface_deviation(&current, &target_surfaces[face_idx])
                            > accuracy_tol
                } else {
                    matches!(target_surfaces[face_idx], ModelSurface::BsplineSurface(_))
                        && !target_surfaces[face_idx].include(&current)
                }
            });
        if !needs_refine {
            continue;
        }
        let mut active: Vec<&SurfaceConstraint> = Vec::new();
        for &face_idx in &incident {
            let constraint = &constraints[face_idx];
            if !active.iter().any(|known| std::ptr::eq(*known, constraint)) {
                active.push(constraint);
            }
        }
        let (t0, t1) = current.range_tuple();
        if !t0.is_finite() || !t1.is_finite() || (t1 - t0).abs() <= f64::EPSILON {
            continue;
        }
        const REFINE_SAMPLES: usize = 129;
        let mut points = Vec::with_capacity(REFINE_SAMPLES);
        points.push(p0);
        for index in 1..REFINE_SAMPLES - 1 {
            let alpha = index as f64 / (REFINE_SAMPLES - 1) as f64;
            let t = t0 + (t1 - t0) * alpha;
            let seed = current.subs(t);
            let projected = project_to_constraints(seed, &active).ok_or(
                SolidError::IntersectionFailed("failed to refine drafted edge curve"),
            )?;
            points.push(projected);
        }
        points.push(p1);
        let mut param_pts: Vec<(f64, Point3)> = Vec::with_capacity(REFINE_SAMPLES);
        let mut accum = 0.0_f64;
        for (index, &point) in points.iter().enumerate() {
            if index > 0 {
                accum += point.distance(points[index - 1]);
            }
            param_pts.push((accum, point));
        }
        let total = accum.max(1.0e-12);
        for (parameter, _) in &mut param_pts {
            *parameter /= total;
        }
        if let Some((last_parameter, _)) = param_pts.last_mut() {
            *last_parameter = 1.0;
        }
        let degree = 3_usize.min(param_pts.len() - 1);
        let mut knots = vec![0.0; degree + 1];
        let interior_count = param_pts.len() - degree - 1;
        for index in 1..=interior_count {
            let sum: f64 = param_pts[index..index + degree]
                .iter()
                .map(|(parameter, _)| *parameter)
                .sum();
            knots.push(sum / degree as f64);
        }
        knots.extend(std::iter::repeat_n(1.0, degree + 1));
        let knot_vector = KnotVector::from(knots);
        let refined = BsplineCurve::try_interpolate(knot_vector, param_pts)
            .map_err(|_| SolidError::IntersectionFailed("failed to refine drafted edge curve"))?;
        edge.set_curve(ModelCurve::BsplineCurve(refined));
    }
    Ok(())
}

// INVARIANT (WHY): Drafted solids must pass the strict kernel-spine audit so
// open boundaries, non-manifold edges, T-junctions, geometric inconsistency,
// or non-positive volume can never leak as a silent wrong result. Guarded by
// `stage2g_1b_audit_and_draft::*`.
fn seal_draft_solid(solid: ModelSolid) -> SolidResult<ModelSolid> {
    UnauditedSolid::new(solid)
        .audit_and_seal(&AuditPolicy::strict())
        .map_err(|failure| {
            SolidError::InvalidOutput(match failure {
                AuditFailure::OpenBoundary(_) => "drafted solid has open boundary edges",
                AuditFailure::NonManifold(_) => "drafted solid has non-manifold edges",
                AuditFailure::TJunction(_) => "drafted solid has T-junction defects",
                AuditFailure::GeometricInconsistent => {
                    "drafted solid is not geometrically consistent"
                }
                // INVARIANT (WHY): Edge-surface drift from a drafted solid
                // must map to a typed solid error instead of leaking as a
                // silent wrong solid. Guarded by
                // `stage2g_3_chaining_acid_audit::chain_c_spline_draft_shell_generalized_3axis`.
                AuditFailure::EdgeSurfaceDeviation { .. } => {
                    "drafted solid edge deviates from adjacent face carriers"
                }
                AuditFailure::NonPositiveVolume(_) => {
                    "drafted solid has non-positive signed volume"
                }
            })
        })
}

fn normalize_direction(vector: Vector3) -> Option<Vector3> {
    let length = vector.magnitude();
    (length.is_finite() && length > 1.0e-15).then(|| vector / length)
}

fn world_dir_to_local(frame: &CanonicalFrame, world: Vector3) -> Option<Vector3> {
    normalize_direction(Vector3::new(
        frame.axis_x().dot(world),
        frame.axis_y().dot(world),
        frame.axis_z().dot(world),
    ))
}

fn local_tolerance(frame: &CanonicalFrame) -> f64 {
    frame
        .to_local_tol((frame.scale() * LOCAL_TOLERANCE).max(1.0e-7))
        .max(LOCAL_TOLERANCE * 0.1)
}

fn draft_single_face(
    face: &ModelFace,
    pull_unit: Vector3,
    np_origin: Point3,
    np_normal: Vector3,
    angle_rad: f64,
    frame: &CanonicalFrame,
) -> SolidResult<(ModelSurface, SurfaceConstraint)> {
    let Some(carrier) = face_analytic_carrier(face) else {
        let surface = face.surface();
        return match &surface {
            ModelSurface::BsplineSurface(_) | ModelSurface::NurbsSurface(_) => {
                extrusion::draft_extrusion_face(face, frame, np_normal, angle_rad)
            }
            _ => Err(SolidError::UnsupportedSurface(
                "draft_faces supports planar, coaxial cylindrical/conical and pull-parallel ruled \
                 faces",
            )),
        };
    };
    match carrier {
        AnalyticSurfaceKind::Plane(plane) => {
            draft_plane_face(face, &plane, pull_unit, np_origin, np_normal, angle_rad)
        }
        AnalyticSurfaceKind::Cylindrical(cyl) => {
            require_coaxial_neutral_plane(pull_unit, np_normal)?;
            draft_coaxial_face(face, CoaxialCarrier::Cylinder(cyl), angle_rad, frame)
        }
        AnalyticSurfaceKind::Conical(cone) => {
            require_coaxial_neutral_plane(pull_unit, np_normal)?;
            draft_coaxial_face(face, CoaxialCarrier::Cone(cone), angle_rad, frame)
        }
        AnalyticSurfaceKind::ConicalRevolution(cone) => {
            require_coaxial_neutral_plane(pull_unit, np_normal)?;
            let cone = Cone::new(cone.apex, cone.axis, cone.half_angle)
                .ok_or(SolidError::UnsupportedSurface(
                    "draft_faces received a degenerate conical revolution face",
                ))?
                .with_height_range(cone.height_range);
            draft_coaxial_face(face, CoaxialCarrier::Cone(cone), angle_rad, frame)
        }
        AnalyticSurfaceKind::HomogeneousExtrusion(_) => {
            extrusion::draft_extrusion_face(face, frame, np_normal, angle_rad)
        }
        AnalyticSurfaceKind::Spherical(_)
        | AnalyticSurfaceKind::SphericalRevolution(_)
        | AnalyticSurfaceKind::Toroidal(_) => Err(SolidError::UnsupportedSurface(
            "draft_faces rejects doubly curved or non-pull-parallel faces",
        )),
    }
}

fn require_coaxial_neutral_plane(pull_unit: Vector3, np_normal: Vector3) -> SolidResult<()> {
    if np_normal.cross(pull_unit).magnitude() > 1.0e-6 {
        return Err(SolidError::InvalidParameter(
            "coaxial cylindrical/conical draft requires neutral plane perpendicular to pull_dir",
        ));
    }
    Ok(())
}

/// Rotates a planar face normal by `angle_rad` around `L = F ∩ neutral_plane`.
fn draft_plane_face(
    face: &ModelFace,
    plane: &Plane,
    pull_unit: Vector3,
    np_origin: Point3,
    np_normal: Vector3,
    angle_rad: f64,
) -> SolidResult<(ModelSurface, SurfaceConstraint)> {
    // Outward unit normal of the face.
    let mut n_out = plane.normal().normalize();
    if !face.orientation() {
        n_out = -n_out;
    }
    let p_face = plane.origin();

    // Direction of the hinge line L = F ∩ neutral_plane.
    let raw_d = n_out.cross(np_normal);
    let d_mag = raw_d.magnitude();
    if d_mag <= 1.0e-12 {
        return Err(SolidError::InvalidParameter(
            "cannot draft a planar face parallel to the neutral plane",
        ));
    }
    let mut d = raw_d / d_mag;
    // Ensure t_up = d × n_out points along +pull_unit.
    let mut t_up = d.cross(n_out);
    if t_up.dot(pull_unit) < 0.0 {
        d = -d;
        t_up = -t_up;
    }

    // Solve point q ∈ F ∩ neutral_plane moving inside F perpendicular to L.
    let v_in_face = n_out.cross(d);
    let denom = v_in_face.dot(np_normal);
    if denom.abs() <= 1.0e-15 {
        return Err(SolidError::InvalidParameter(
            "cannot intersect planar face with neutral plane",
        ));
    }
    let t = (np_origin - p_face).dot(np_normal) / denom;
    let q = p_face + v_in_face * t;

    // Exact rotation of n_out around d by angle_rad.
    let n_draft_out = (n_out * angle_rad.cos() + t_up * angle_rad.sin()).normalize();
    let carrier_normal = if face.orientation() {
        n_draft_out
    } else {
        -n_draft_out
    };
    let drafted_plane = plane_from_origin_and_normal(q, carrier_normal);
    let constraint = SurfaceConstraint::Plane {
        origin: q,
        normal: n_draft_out,
    };
    Ok((ModelSurface::Plane(drafted_plane), constraint))
}

/// Analytic coaxial face carrier adapted into the canonical draft frame.
#[derive(Clone, Copy)]
enum CoaxialCarrier {
    Cylinder(Cylinder),
    Cone(Cone),
}

/// Coaxial profile in canonical local coordinates at the neutral plane.
#[derive(Clone, Copy)]
struct CoaxialProfile {
    center: Point3,
    radius: f64,
}

fn coaxial_profile(carrier: CoaxialCarrier, frame: &CanonicalFrame) -> SolidResult<CoaxialProfile> {
    let pull_unit = frame.axis_z();
    let local_tol = local_tolerance(frame);
    match carrier {
        CoaxialCarrier::Cylinder(cyl) => {
            let axis = cyl.axis().normalize();
            if axis.cross(pull_unit).magnitude() > 1.0e-5 {
                return Err(SolidError::InvalidParameter(
                    "cylindrical face must be coaxial with pull_dir to be drafted",
                ));
            }
            let origin_local = frame.to_local_point(cyl.origin()).0;
            let radius = cyl.radius() * frame.inv_scale();
            if !radius.is_finite() || radius <= local_tol {
                return Err(SolidError::InvalidParameter(
                    "cylindrical face has degenerate radius",
                ));
            }
            Ok(CoaxialProfile {
                center: Point3::new(origin_local.x, origin_local.y, 0.0),
                radius,
            })
        }
        CoaxialCarrier::Cone(cone) => {
            let axis = cone.axis().normalize();
            if axis.cross(pull_unit).magnitude() > 1.0e-5 {
                return Err(SolidError::InvalidParameter(
                    "conical face must be coaxial with pull_dir to be drafted",
                ));
            }
            let apex_local = frame.to_local_point(cone.apex()).0;
            let axis_sign = if frame.axis_z().dot(axis) >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let tan_alpha = cone.half_angle().tan();
            if !tan_alpha.is_finite() || tan_alpha <= 0.0 {
                return Err(SolidError::InvalidParameter(
                    "conical face has a degenerate half-angle",
                ));
            }
            let depth = axis_sign * (0.0 - apex_local.z);
            let radius = depth * tan_alpha;
            if !radius.is_finite() || radius <= local_tol {
                return Err(SolidError::InvalidParameter(
                    "conical face does not cross the neutral plane in a circle",
                ));
            }
            Ok(CoaxialProfile {
                center: Point3::new(apex_local.x, apex_local.y, 0.0),
                radius,
            })
        }
    }
}

// INVARIANT (WHY): Cylindrical and conical faces share one exact conical
// construction in the canonical frame: intersect the coaxial surface with the
// neutral plane, rotate the generator angle by the draft angle with sign taken
// from the outward radial normal, then rebuild an exact revolution cone and
// matching analytic cone constraint. Guarded by the parameter, SE(3), and
// scale tests in `stage2g_1b_audit_and_draft`.
fn coaxial_local_z_range(face: &ModelFace, frame: &CanonicalFrame) -> SolidResult<(f64, f64)> {
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for wire in face.boundaries() {
        for edge in wire.edge_iter() {
            let curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            for parameter in [t0, 0.5 * (t0 + t1), t1] {
                let point = frame.to_local_point(curve.subs(parameter)).0;
                z_min = z_min.min(point.z);
                z_max = z_max.max(point.z);
            }
        }
    }
    if !z_min.is_finite() || !z_max.is_finite() {
        return Err(SolidError::InvalidParameter(
            "coaxial face has an empty axial range",
        ));
    }
    Ok((z_min, z_max))
}

fn draft_coaxial_face(
    face: &ModelFace,
    carrier: CoaxialCarrier,
    angle_rad: f64,
    frame: &CanonicalFrame,
) -> SolidResult<(ModelSurface, SurfaceConstraint)> {
    let local_tol = local_tolerance(frame);
    let (z_min, z_max) = coaxial_local_z_range(face, frame)?;
    if z_min > local_tol || z_max < -local_tol {
        // INVARIANT (WHY): A coaxial face whose finite axial span does not
        // reach the neutral plane has no hinge section in that plane; keeping
        // its original carrier prevents extrapolated draft radii from
        // exploding offset holes that sit wholly on one side of the neutral
        // plane. Guarded by `stage2g_1b_audit_and_draft::draft_cone_frustum_generalized_3axis`
        // and the acid-7 hole-breakout draft chain.
        let surface = face.surface();
        let constraint = SurfaceConstraint::from_surface(&surface);
        return Ok((surface, constraint));
    }
    let profile = coaxial_profile(carrier, frame)?;
    let sample_pt = face
        .boundaries()
        .first()
        .and_then(|wire| wire.edge_iter().next())
        .map(|edge| {
            let (t0, t1) = edge.curve().range_tuple();
            edge.curve().subs(0.5 * (t0 + t1))
        })
        .ok_or(SolidError::InvalidParameter(
            "coaxial face has no boundary sample point",
        ))?;
    let sample_local = frame.to_local_point(sample_pt).0;
    let radial_sample = Vector3::new(
        sample_local.x - profile.center.x,
        sample_local.y - profile.center.y,
        0.0,
    );
    let radial_length = radial_sample.magnitude();
    if !radial_length.is_finite() || radial_length <= local_tol {
        return Err(SolidError::InvalidParameter(
            "coaxial face sample lies on its axis",
        ));
    }
    let radial_unit = radial_sample / radial_length;
    let mut seam_radial: Option<Vector3> = None;
    for wire in face.boundaries() {
        for edge in wire.edge_iter() {
            for point in [edge.front().point(), edge.back().point()] {
                let local_point = frame.to_local_point(point).0;
                let radial = Vector3::new(
                    local_point.x - profile.center.x,
                    local_point.y - profile.center.y,
                    0.0,
                );
                let length = radial.magnitude();
                if length.is_finite() && length > local_tol {
                    seam_radial = Some(radial / length);
                    break;
                }
            }
            if seam_radial.is_some() {
                break;
            }
        }
        if seam_radial.is_some() {
            break;
        }
    }
    let seam_radial = seam_radial.ok_or(SolidError::InvalidParameter(
        "coaxial face has no off-axis boundary vertex",
    ))?;

    let surface = face.surface();
    let (u, v) = surface
        .search_nearest_parameter(sample_pt, None, 32)
        .ok_or(SolidError::IntersectionFailed(
            "failed to sample coaxial face normal",
        ))?;
    let mut normal = surface.normal(u, v);
    if !face.orientation() {
        normal = -normal;
    }
    let normal_local = world_dir_to_local(frame, normal).ok_or(SolidError::InvalidParameter(
        "coaxial face has a degenerate outward normal",
    ))?;
    let outward_sign = if normal_local.dot(radial_unit) >= 0.0 {
        1.0
    } else {
        -1.0
    };

    // INVARIANT (WHY): The draft angle is the face's absolute inclination from
    // the pull direction, not an increment added to the cone's existing taper;
    // `outward_sign` flips the lean for inner coaxial faces so outer walls
    // taper inward upward while holes expand upward for core withdrawal.
    // Finite axial bounds `[z_min, z_max]` then reject only real apex collapse
    // inside the face span. Guarded by
    // `stage2g_1b_audit_and_draft::draft_cone_frustum_generalized_3axis`.
    let generator_angle = -outward_sign * angle_rad;
    if !generator_angle.is_finite() || generator_angle.abs() >= FRAC_PI_2 - CONE_ANGLE_MARGIN {
        return Err(SolidError::InvalidParameter(
            "draft angle tilts coaxial face past horizontal",
        ));
    }
    let new_slope = generator_angle.tan();
    if !new_slope.is_finite() {
        return Err(SolidError::InvalidParameter(
            "draft angle produces a degenerate coaxial slope",
        ));
    }

    let radius_at_min = profile.radius + new_slope * z_min;
    let radius_at_max = profile.radius + new_slope * z_max;
    if radius_at_min.min(radius_at_max) <= local_tol {
        return Err(SolidError::InvalidParameter(
            "draft angle collapses coaxial face to or past its apex",
        ));
    }

    let lower_world = frame.to_world_point(LocalPoint(Point3::new(
        profile.center.x + seam_radial.x * radius_at_min,
        profile.center.y + seam_radial.y * radius_at_min,
        z_min,
    )));
    let upper_world = frame.to_world_point(LocalPoint(Point3::new(
        profile.center.x + seam_radial.x * radius_at_max,
        profile.center.y + seam_radial.y * radius_at_max,
        z_max,
    )));
    if lower_world.distance(upper_world) <= local_tol * frame.scale() {
        return Err(SolidError::InvalidParameter(
            "drafted coaxial face has degenerate generator",
        ));
    }
    let center_world = frame.to_world_point(LocalPoint(profile.center));
    let gen_line = ModelCurve::Line(Line(lower_world, upper_world));
    let mut rev = RevolutionSurface::by_revolution(gen_line, center_world, frame.axis_z());

    let mid_z = 0.5 * (z_min + z_max);
    let mid_r = profile.radius + new_slope * mid_z;
    let test_world = frame.to_world_point(LocalPoint(Point3::new(
        profile.center.x + seam_radial.x * mid_r,
        profile.center.y + seam_radial.y * mid_r,
        mid_z,
    )));
    let (test_u, test_v) = rev.search_nearest_parameter(test_world, None, 32).ok_or(
        SolidError::IntersectionFailed("failed to orient drafted coaxial surface"),
    )?;
    let mut test_normal = rev.normal(test_u, test_v);
    if !face.orientation() {
        test_normal = -test_normal;
    }
    let radial_world = normalize_direction(frame.to_world_vec(LocalVector(seam_radial))).ok_or(
        SolidError::InvalidParameter("coaxial face has a degenerate radial direction"),
    )?;
    if test_normal.dot(radial_world) * outward_sign < 0.0 {
        rev.invert();
    }

    let cone_surf = ModelSurface::RevolutionSurface(Processor::new(rev));
    let constraint = if new_slope.abs() <= 1.0e-12 {
        SurfaceConstraint::Cylinder {
            center: center_world,
            axis: frame.axis_z(),
            radius: profile.radius * frame.scale(),
        }
    } else {
        let apex_z = -profile.radius / new_slope;
        let apex = frame.to_world_point(LocalPoint(Point3::new(
            profile.center.x,
            profile.center.y,
            apex_z,
        )));
        let axis = if new_slope > 0.0 {
            frame.axis_z()
        } else {
            -frame.axis_z()
        };
        SurfaceConstraint::Cone {
            apex,
            axis,
            half_angle: new_slope.abs().atan(),
        }
    };

    Ok((cone_surf, constraint))
}
