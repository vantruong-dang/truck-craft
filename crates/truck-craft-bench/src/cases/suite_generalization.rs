//! Generalization torture matrices for the Stage 2 red-team v3 upgrade.
//!
//! The `gen/*` cases deliberately move beyond canonical axis-aligned
//! single-operator smoke tests: periodic seam crossings audited by the
//! independent `trimmed_oracle`, sub-tolerance cuts, chained operators,
//! rotated/scaled metamorphic checks, SplitMix64 public vs holdout sweeps,
//! analytic STEP entity/facet-budget fidelity, and `ComputeBudget` determinism.

use super::super::check::{
    cuboid, describe_error, record_minimized_repro, record_minimized_repro_if_absent,
    require_watertight_and_si, step_roundtrip_clean, triangle_mesh,
    winding_field_status_with_tolerance,
};
use super::suite_h::planar_face_on_plane;
use super::suite_i::{v011_boolean_tolerance, v011_sphere};
use super::suite_matrix::{HOLDOUT_SEED, SplitMix64};
use super::suite_stage2::{
    build_helix_wire, circle_profile_wire, cylinder_along, face_center, face_outward_normal,
    l_shape_solid, mesh_volume_area, rect_wire_xy, rotated_square_wire, spline_outline_solid,
    square_pyramid, unique_shell_edges,
};
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Command, Stdio};

use crate::brep_measure::{
    face_oracle_loop2d, face_oracle_uv_triangles, measure_brep_solid, periodic_domain_of,
};
use crate::check::{boolean_and as and, boolean_difference as difference, boolean_or as or};
use crate::{BenchCase, GeneralizationCounter, GeneralizationSplit, Suite};
use std::f64::consts::{PI, TAU};
use std::result::Result;
use truck_craft_fillet::{
    ChamferSpec, EdgeConvexity, FilletOptions, chamfer_edges, classify_shell_edge_convexity,
    fillet_edges_with_options, fillet_mixed_convex_concave_corner, fillet_valence_n_vertex,
};
use truck_craft_geometry::nurbs_ssi::{
    GeneralSurfacePatch, SsiBudget, SsiError, SsiScratch, SurfaceDomain,
    intersect_surface_patches_with_budget,
};
use truck_craft_geometry::prelude::{
    AnalyticSurfaceKind, BsplineSurface, Matrix4, Plane, Point3, Torus, Transform,
    TryIntoHomogeneousBsplineSurface, Vector3, Vector4,
};
use truck_craft_geometry::spine::budget::{BudgetError, BudgetGuard, ComputeBudget, ScratchVec};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{
    OffsetSide, ShellSide, delete_faces, draft_faces, drill_hole_to_next_face, extrude_up_to_face,
    move_faces, offset_solid, shell_solid_closed_void, shell_solid_with_side, thicken_surface,
};
use truck_craft_topology::shell::ShellCondition;
use truck_craft_verify::trimmed_oracle::{
    Bezier2D, Containment2D, Loop2D, PeriodicDomain, Point2, audit_periodic_winding,
    audit_trim_mesh_agreement, detect_pcurve_self_intersection, periodic_point_containment,
};
use truck_craft_verify::{
    FailureTriage, MetamorphicTransform, MinimizedRepro, VolumeOperation,
    audit_operation_volume_sign, audit_prismatoid_volume, audit_step_analytic_entities,
    generalized_winding_number, over_faceted_signature, twisted_prismatoid_volume,
};

macro_rules! gen_case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("gen/", $name),
            suite: Suite::Generalization,
            description: $description,
            run: $run,
        }
    };
}

/// Returns the generalization torture matrices and stress cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        gen_case!(
            "periodic_seam_torture",
            "Periodic seam-crossing cuts and radial hole arrays on sphere, torus, cone and revolved ring",
            periodic_seam_torture
        ),
        gen_case!(
            "sub_tolerance_and_edge_probes",
            "Sub-TOLERANCE sphere caps, shallow booleans and edge/angle boundary probes with zero silent-wrong",
            sub_tolerance_and_edge_probes
        ),
        gen_case!(
            "operator_chaining_acid",
            "Five chained multi-operator acid pipelines validated at every intermediate stage",
            operator_chaining_acid
        ),
        gen_case!(
            "metamorphic_3d_and_multiscale",
            "16 Stage 2/C1a operators under canonical, SE(3) axis-(1,2,3) rotation and 0.01x/1x/100x multiscale transforms with isolated Peak RSS",
            metamorphic_3d_and_multiscale
        ),
        gen_case!(
            "holdout_parameter_sweeps",
            "SplitMix64 public_seed vs holdout_seed parameters across eight operator families",
            holdout_parameter_sweeps
        ),
        gen_case!(
            "step_fidelity_and_facet_guard",
            "Analytic STEP entity fidelity and strict B-Rep facet budgets for shafts, pulleys, balls, cone, sphere and torus",
            step_fidelity_and_facet_guard
        ),
        gen_case!(
            "budget_determinism",
            "ComputeBudget fail-closed determinism across RAYON_NUM_THREADS=1 vs 4 on torus seam and cross-holes SSI",
            budget_determinism
        ),
        gen_case!(
            "stress/sphere_1000_subtol_clip",
            "Stress: diameter-1000 sphere clipped by a 2.5e-7 tall cap, isolated under the hard timeout watchdog",
            stress_sphere_1000_subtol_clip
        ),
        gen_case!(
            "stress/multi_hole_24_then_boolean",
            "Stress: hollow ring drilled by 24 radial holes followed by one more Boolean cut, isolated under watchdog",
            stress_multi_hole_24_then_boolean
        ),
        gen_case!(
            "stress/cross_holes_4_then_boolean",
            "Stress: cylinder with 4 crossing through holes followed by one more Boolean cut, isolated under watchdog",
            stress_cross_holes_4_then_boolean
        ),
    ]
}

const GEN_SEED: u64 = HOLDOUT_SEED ^ 0x4745_4e5f_5632_0001;
const PUBLIC_SEED: u64 = HOLDOUT_SEED ^ 0x5055_424c_4943_0001;
const HOLDOUT_SEED_V2: u64 = HOLDOUT_SEED ^ 0x484f_4c44_4f55_5402;
const NON_SILENT_SIGNATURES: [&str; 10] = [
    "SILENT_WRONG_BOUNDARY",
    "NON_GENERAL_HARDCODE",
    "STEP_ENTITY_LOSS",
    "RAM_BLOAT",
    "OVER_FACETED",
    "STEP_INVERTED",
    "PCURVE_SELF_INTERSECTING",
    "PERIODIC_WINDING_MISMATCH",
    "TRIM_MESH_DISAGREEMENT",
    "NON_DETERMINISTIC_BUDGET",
];

fn run_with_repro(
    label: &str,
    seed: u64,
    parameter: &str,
    run: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    match run() {
        Ok(()) => Ok(()),
        Err(message) => {
            let signature = FailureTriage::classify(&message, None).code();
            if NON_SILENT_SIGNATURES.contains(&signature)
                || message
                    .to_ascii_uppercase()
                    .contains("SILENT_WRONG_BOUNDARY")
            {
                let recorded_signature = if NON_SILENT_SIGNATURES.contains(&signature) {
                    signature
                } else {
                    "SILENT_WRONG_BOUNDARY"
                };
                record_minimized_repro_if_absent(MinimizedRepro {
                    parameter: format!("{label}: {parameter}"),
                    seed,
                    signature: recorded_signature.to_owned(),
                    steps: 1,
                });
            }
            Err(message)
        }
    }
}

fn silent(label: &str, detail: impl std::fmt::Display) -> String {
    format!("[SILENT_WRONG_BOUNDARY] {label}: {detail}")
}

fn fail_closed(label: &str, detail: impl std::fmt::Display) -> String {
    format!("{label}: fail-closed: {detail}")
}

fn non_general(label: &str, detail: impl std::fmt::Display) -> String {
    format!("[NON_GENERAL_HARDCODE] {label}: {detail}")
}

fn validate_solid(
    label: &str,
    solid: &Solid,
    mesh_tolerance: f64,
    expected: Option<(f64, f64, f64)>,
) -> Result<(f64, f64), String> {
    if solid.boundaries().is_empty()
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(silent(
            label,
            format!(
                "expected closed shells, got {} shells with non-closed condition",
                solid.boundaries().len()
            ),
        ));
    }
    if !solid.is_geometric_consistent() {
        return Err(silent(label, "solid is not geometrically consistent"));
    }
    require_watertight_and_si(label, solid, mesh_tolerance)
        .map_err(|error| silent(label, error))?;
    let (gwn_clean, gwn_signature) = winding_field_status_with_tolerance(solid, mesh_tolerance);
    if !gwn_clean {
        return Err(silent(
            label,
            format!(
                "GWN field is not clean/pure{}",
                gwn_signature
                    .map(|signature| format!(": {signature}"))
                    .unwrap_or_default()
            ),
        ));
    }
    let (volume, area) =
        mesh_volume_area(solid, mesh_tolerance).map_err(|error| silent(label, error))?;
    if !(volume.is_finite() && volume > 0.0 && area.is_finite() && area > 0.0) {
        return Err(silent(
            label,
            format!("non-positive measures volume={volume:.9} area={area:.9}"),
        ));
    }
    if let Some((expected_volume, expected_area, tolerance)) = expected {
        if (volume - expected_volume).abs() > tolerance * expected_volume.abs().max(1.0) {
            return Err(silent(
                label,
                format!(
                    "volume {volume:.9} against expected {expected_volume:.9} (tol {tolerance:.3e})"
                ),
            ));
        }
        if (area - expected_area).abs() > tolerance * expected_area.abs().max(1.0) {
            return Err(silent(
                label,
                format!("area {area:.9} against expected {expected_area:.9} (tol {tolerance:.3e})"),
            ));
        }
    }
    Ok((volume, area))
}

fn validate_analytic_planar(
    label: &str,
    solid: &Solid,
    expected_volume: f64,
    expected_area: f64,
    relative_tolerance: f64,
) -> Result<(f64, f64), String> {
    if solid.boundaries().is_empty()
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(silent(label, "expected closed shells"));
    }
    if !solid.is_geometric_consistent() {
        return Err(silent(label, "solid is not geometrically consistent"));
    }
    let measured = measure_brep_solid(solid)
        .ok_or_else(|| silent(label, "accepted solid could not be measured analytically"))?;
    if (measured.volume - expected_volume).abs()
        > relative_tolerance * expected_volume.abs().max(1.0e-9)
        || (measured.surface_area - expected_area).abs()
            > relative_tolerance * expected_area.abs().max(1.0e-9)
    {
        return Err(silent(
            label,
            format!(
                "measure volume={:.12} area={:.12} vs analytic {expected_volume:.12}/{expected_area:.12}",
                measured.volume, measured.surface_area
            ),
        ));
    }
    Ok((measured.volume, measured.surface_area))
}

fn validate_step_roundtrip(
    label: &str,
    step_name: &str,
    solid: &Solid,
    mesh_tolerance: f64,
) -> Result<Solid, String> {
    let reloaded = step_roundtrip_clean(step_name, solid)
        .map_err(|error| silent(label, format!("STEP round-trip failed: {error}")))?;
    validate_solid(&format!("{label} (STEP)"), &reloaded, mesh_tolerance, None)?;
    let (volume, _) = mesh_volume_area(solid, mesh_tolerance).map_err(|e| silent(label, e))?;
    let (reloaded_volume, _) =
        mesh_volume_area(&reloaded, mesh_tolerance).map_err(|e| silent(label, e))?;
    if (reloaded_volume - volume).abs() > 0.02 * volume.abs().max(1.0) {
        return Err(silent(
            label,
            format!("STEP reload volume {reloaded_volume:.9} differs from {volume:.9}"),
        ));
    }
    Ok(reloaded)
}

fn edge_midpoint(edge: &Edge) -> Point3 {
    let curve = edge.oriented_curve();
    let (t0, t1) = curve.range_tuple();
    curve.evaluate(0.5 * (t0 + t1))
}

fn torus_x_cap_volume(x0: f64, major: f64, minor: f64) -> f64 {
    let rho_max = major + minor;
    let integrand = |rho: f64| {
        let angle = (x0 / rho).clamp(-1.0, 1.0).acos();
        let vertical = (minor * minor - (rho - major).powi(2)).max(0.0).sqrt();
        4.0 * angle * vertical * rho
    };
    const INTERVALS: usize = 4096;
    let step = (rho_max - x0) / INTERVALS as f64;
    let mut sum = integrand(x0) + integrand(rho_max);
    for index in 1..INTERVALS {
        let weight = if index % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * integrand(x0 + step * index as f64);
    }
    sum * step / 3.0
}

fn random_rotation_matrix(rng: &mut SplitMix64) -> Matrix4 {
    let quaternion = [
        2.0 * rng.unit() - 1.0,
        2.0 * rng.unit() - 1.0,
        2.0 * rng.unit() - 1.0,
        1.5 + rng.unit(),
    ];
    MetamorphicTransform::new([0.0; 3], quaternion, 1.0)
        .matrix()
        .unwrap_or_else(Matrix4::identity)
}

/// Hard SE(3) rotation about axis `(1, 2, 3)` with a rigid translation.
fn se3_axis_123_matrix() -> Matrix4 {
    let pivot = Point3::new(1.0, 2.0, 3.0);
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    Matrix4::from_translation(Vector3::new(3.0, -4.0, 5.0))
        * Matrix4::from_translation(pivot.to_vec())
        * Matrix4::from_axis_angle(axis, Rad(0.73))
        * Matrix4::from_translation(-pivot.to_vec())
}

fn transform_plane(plane: &Plane, matrix: Matrix4) -> Plane {
    let origin = transform_point(matrix, plane.origin());
    let u = matrix.transform_vector(plane.axis_u());
    let v = matrix.transform_vector(plane.axis_v());
    Plane::new(origin, origin + u, origin + v)
}

fn transform_point(matrix: Matrix4, point: Point3) -> Point3 {
    matrix.transform_point(point)
}

fn transform_solid(solid: &Solid, matrix: Matrix4) -> Solid {
    builder::transformed(solid, matrix)
}

fn transform_wire(wire: &Wire, matrix: Matrix4) -> Wire {
    builder::transformed(wire, matrix)
}

fn nearest_edge_to_point(solid: &Solid, target: Point3, tolerance: f64) -> Option<Edge> {
    unique_shell_edges(&solid.boundaries()[0])
        .into_iter()
        .filter_map(|edge| {
            let (front, back) = edge.ends();
            let distance = front
                .point()
                .distance(target)
                .min(back.point().distance(target))
                .min(edge_midpoint(&edge).distance(target));
            (distance <= tolerance).then_some((distance, edge))
        })
        .min_by(|left, right| left.0.total_cmp(&right.0))
        .map(|(_, edge)| edge)
}

fn edges_at_point(shell: &Shell, target: Point3, tolerance: f64) -> Vec<Edge> {
    unique_shell_edges(shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            front.point().distance(target) <= tolerance
                || back.point().distance(target) <= tolerance
        })
        .collect()
}

fn face_centroid(face: &Face) -> Point3 {
    let mut sum = Vector3::zero();
    let mut count = 0usize;
    for vertex in face.vertex_iter() {
        sum += vertex.point().to_vec();
        count += 1;
    }
    if count == 0 {
        face_center(face)
    } else {
        Point3::from_vec(sum / count as f64)
    }
}

fn planar_face_area(face: &Face) -> f64 {
    let mut points = Vec::new();
    for wire in face.boundaries() {
        let mut wire_points = Vec::new();
        for edge in wire.edge_iter() {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for step in 0..32 {
                let parameter = t0 + (t1 - t0) * step as f64 / 32.0;
                wire_points.push(curve.evaluate(parameter));
            }
        }
        points.push(wire_points);
    }
    if points.is_empty() {
        return 0.0;
    }
    let mut sum = Vector3::zero();
    for wire_points in points {
        if wire_points.len() < 3 {
            continue;
        }
        let origin = wire_points[0];
        for index in 1..wire_points.len() - 1 {
            let a = wire_points[index] - origin;
            let b = wire_points[index + 1] - origin;
            sum += a.cross(b);
        }
    }
    0.5 * sum.magnitude()
}

fn find_planar_face_at(solid: &Solid, axis: usize, value: f64) -> Option<(FaceId, f64)> {
    solid.face_iter().find_map(|face| {
        if !matches!(face.surface(), Surface::Plane(_)) {
            return None;
        }
        let all_on_plane = face.vertex_iter().all(|vertex| {
            let point = vertex.point();
            let coordinate = match axis {
                0 => point.x,
                1 => point.y,
                _ => point.z,
            };
            (coordinate - value).abs() <= 1.0e-5 * value.abs().max(1.0)
        });
        all_on_plane.then(|| (face.id(), planar_face_area(face)))
    })
}

/// Per-face periodic oracle audit counters for one accepted solid.
struct PeriodicOracleAudit {
    faces: usize,
    loops: usize,
    triangles: usize,
    self_intersections: usize,
    winding_mismatches: usize,
    mesh_disagreements: usize,
    oracle_refusals: usize,
    failures: Vec<String>,
}

impl PeriodicOracleAudit {
    fn new() -> Self {
        Self {
            faces: 0,
            loops: 0,
            triangles: 0,
            self_intersections: 0,
            winding_mismatches: 0,
            mesh_disagreements: 0,
            oracle_refusals: 0,
            failures: Vec::new(),
        }
    }

    fn counter(&self, label: &str) -> GeneralizationCounter {
        GeneralizationCounter {
            name: label.to_owned(),
            ok: u32::from(self.faces > 0 && self.failures.is_empty()),
            fail_closed: 0,
            bug: u32::from(!self.failures.is_empty()),
            peak_rss_mb: None,
            detail: format!(
                "oracle faces={} loops={} triangles={} SI={} winding_mismatch={} mesh_disagreement={} scope_refusal={}",
                self.faces,
                self.loops,
                self.triangles,
                self.self_intersections,
                self.winding_mismatches,
                self.mesh_disagreements,
                self.oracle_refusals
            ),
        }
    }
}

fn face_scale(face: &Face) -> f64 {
    let mut first = None;
    let mut extent = 0.0_f64;
    for vertex in face.vertex_iter() {
        let point = vertex.point();
        let reference = *first.get_or_insert(point);
        extent = extent.max(point.distance(reference));
    }
    if extent.is_finite() && extent > 0.0 {
        extent
    } else {
        1.0
    }
}

fn loop_signed_area(loop2d: &Loop2D) -> f64 {
    loop2d
        .segments
        .iter()
        .filter_map(|segment| {
            let first = segment.ctrl.first()?;
            let last = segment.ctrl.last()?;
            Some(0.5 * (first.u * last.v - last.u * first.v))
        })
        .sum()
}

fn reverse_loop(loop2d: &Loop2D) -> Loop2D {
    Loop2D {
        segments: loop2d
            .segments
            .iter()
            .rev()
            .map(|segment| Bezier2D {
                ctrl: segment.ctrl.iter().rev().copied().collect(),
                weights: segment
                    .weights
                    .clone()
                    .map(|w| w.into_iter().rev().collect()),
            })
            .collect(),
    }
}

fn fundamental_domain_loop(domain: &PeriodicDomain) -> Option<Loop2D> {
    let (Some(u_period), Some(v_period)) = (domain.u_period(), domain.v_period()) else {
        return None;
    };
    let corners = [
        Point2::new(0.0, 0.0),
        Point2::new(u_period, 0.0),
        Point2::new(u_period, v_period),
        Point2::new(0.0, v_period),
        Point2::new(0.0, 0.0),
    ];
    Some(Loop2D {
        segments: corners
            .windows(2)
            .map(|pair| Bezier2D {
                ctrl: vec![pair[0], pair[1]],
                weights: None,
            })
            .collect(),
    })
}

// INVARIANT (WHY): A periodic face with contractible hole loops on a doubly
// periodic domain covers the complement of those holes, so its trimmed region
// is the fundamental domain minus the oriented hole interiors. Lifting the
// hole loops into this representation keeps `audit_trim_mesh_agreement`
// focused on the actual trimmed region instead of the complement.
// Guarded by `gen/periodic_seam_torture` torus-patch oracle cross-checks.
fn oracle_region_loops(
    domain: &PeriodicDomain,
    loops: &[Loop2D],
    sample: &[[Point2; 3]],
    tolerance: f64,
) -> Vec<Loop2D> {
    if domain.v_period().is_none()
        || !loops.iter().all(|loop2d| {
            matches!(
                audit_periodic_winding(domain, loop2d, tolerance),
                Ok(winding) if winding.wu == 0 && winding.wv == 0
            )
        })
    {
        return loops.to_vec();
    }
    let mut inside = 0usize;
    let mut outside = 0usize;
    for triangle in sample.iter().take(12) {
        let centroid = Point2::new(
            (triangle[0].u + triangle[1].u + triangle[2].u) / 3.0,
            (triangle[0].v + triangle[1].v + triangle[2].v) / 3.0,
        );
        match periodic_point_containment(domain, loops, centroid, tolerance) {
            Ok(Containment2D::Inside(_)) => inside += 1,
            Ok(Containment2D::Outside | Containment2D::OnBoundary) => outside += 1,
            Err(_) => return loops.to_vec(),
        }
    }
    if outside <= inside {
        return loops.to_vec();
    }
    let Some(mut region) = fundamental_domain_loop(domain).map(|outer| vec![outer]) else {
        return loops.to_vec();
    };
    for loop2d in loops {
        region.push(if loop_signed_area(loop2d) > 0.0 {
            reverse_loop(loop2d)
        } else {
            loop2d.clone()
        });
    }
    region
}

// INVARIANT (WHY): A periodic B-Rep face accepted by the core must also have
// simple p-curve trim loops, domain-compatible covering-space winding, and UV
// tessellation triangles that lie inside the trimmed parameter region.
// Guarded by `gen/periodic_seam_torture` and `TrimOracleError::code()` triages.
/// WHAT: Cross-checks every periodic face of an accepted solid with
/// `detect_pcurve_self_intersection`, `audit_periodic_winding`, and
/// `audit_trim_mesh_agreement` on independently reconstructed parameter loops
/// and UV triangles.
/// WHY: Core booleans on spherical, toroidal, and revolved periodic seams must
/// not silently hide self-intersecting p-curves, invalid covering-space winding,
/// or mesh triangles leaking outside the trim region.
/// ROOT CAUSE: Seam unwrapping, periodic lattice shifts, and complement hole
/// orientation can disagree between the core trim path and its tessellation.
/// INVARIANT: `PCURVE_SELF_INTERSECTING`, `PERIODIC_WINDING_MISMATCH`, and
/// `TRIM_MESH_DISAGREEMENT` are reported honestly with a minimized reproducer
/// instead of patching the core; unsupported non-contractible containment is
/// recorded as an oracle scope refusal.
/// GENERALIZATION: Applies to arbitrary SE(3) placements and hole arrays on
/// `Sphere`, `Torus`, and `RevolutionSurface` carriers.
fn audit_periodic_face_oracle(
    solid: &Solid,
    label: &str,
    mesh_tolerance: f64,
    audit: &mut PeriodicOracleAudit,
) {
    for (face_index, face) in solid.face_iter().enumerate() {
        let surface = face.surface();
        let Some(domain) = periodic_domain_of(&surface) else {
            continue;
        };
        audit.faces += 1;
        let scale = face_scale(face);
        let period_scale = domain
            .u_period()
            .into_iter()
            .chain(domain.v_period())
            .max_by(f64::total_cmp)
            .unwrap_or(1.0)
            .max(1.0e-12);
        let flatness_tolerance = 1.0e-6 * period_scale;
        let closure_tolerance = 1.0e-4 * period_scale;
        let Some(loops) = face_oracle_loop2d(face, scale) else {
            continue;
        };
        audit.loops += loops.len();
        for (loop_index, loop2d) in loops.iter().enumerate() {
            let report = detect_pcurve_self_intersection(loop2d, flatness_tolerance);
            if report.has_self_intersection {
                audit.self_intersections += 1;
                audit.failures.push(format!(
                    "[PCURVE_SELF_INTERSECTING] {label}: face {face_index} loop {loop_index} crossing_count={}",
                    report.crossing_count
                ));
            }
            if let Err(error) = audit_periodic_winding(&domain, loop2d, closure_tolerance) {
                audit.winding_mismatches += 1;
                audit.failures.push(format!(
                    "[{}] {label}: face {face_index} loop {loop_index}: {error}",
                    error.code()
                ));
            }
        }
        let Some(triangles) = face_oracle_uv_triangles(face, mesh_tolerance, scale) else {
            continue;
        };
        let stride = (triangles.len() / 96).max(1);
        let sample: Vec<[Point2; 3]> = triangles.iter().step_by(stride).copied().collect();
        let region_loops = oracle_region_loops(&domain, &loops, &sample, closure_tolerance);
        match audit_trim_mesh_agreement(&domain, &region_loops, &sample, closure_tolerance) {
            Ok(report) => audit.triangles += report.checked_triangles,
            Err(error) => {
                let detail = error.to_string();
                if error.code() == "PERIODIC_WINDING_MISMATCH"
                    && detail.contains("non-contractible loop winding is not supported")
                {
                    audit.oracle_refusals += 1;
                } else {
                    audit.mesh_disagreements += 1;
                    audit.failures.push(format!(
                        "[{}] {label}: face {face_index}: {detail}",
                        error.code()
                    ));
                }
            }
        }
    }
}

fn periodic_seam_torture_inner() -> Result<(), String> {
    let mut rng = SplitMix64::new(GEN_SEED);
    let mut oracle = PeriodicOracleAudit::new();
    let rotations: [Matrix4; 2] = [
        random_rotation_matrix(&mut rng),
        random_rotation_matrix(&mut rng),
    ];

    // 1. One-face sphere cap cut through the u=0 meridian seam.
    let radius = 10.0_f64;
    let cap_height = 2.0_f64;
    let expected_cap_volume = 4.0 / 3.0 * PI * radius.powi(3)
        - PI * cap_height * cap_height * (3.0 * radius - cap_height) / 3.0;
    let cut_x = radius - cap_height;
    let disk_radius = (radius * radius - cut_x * cut_x).max(0.0).sqrt();
    let expected_cap_area = 4.0 * PI * radius * radius - 2.0 * PI * radius * cap_height
        + PI * disk_radius * disk_radius;
    for (variant, matrix) in [(0usize, Matrix4::identity()), (1, rotations[0])] {
        let label = format!("gen seam sphere cap variant {variant}");
        let sphere: Solid = primitive::sphere(Point3::origin(), radius);
        let cutter = cuboid(
            [cut_x, -radius - 2.0, -radius - 2.0],
            [radius + 2.0, radius + 2.0, radius + 2.0],
        );
        let sphere = transform_solid(&sphere, matrix);
        let cutter = transform_solid(&cutter, matrix);
        let tolerance = v011_boolean_tolerance(&sphere, &cutter).max(1.0e-4);
        let solid = match difference(&sphere, &cutter, tolerance) {
            Ok(solid) => solid,
            Err(error) if variant > 0 => {
                return Err(non_general(
                    &label,
                    format!(
                        "rotated seam cut refused after canonical success: {}",
                        describe_error(&error)
                    ),
                ));
            }
            Err(error) => return Err(fail_closed(&label, describe_error(&error))),
        };
        validate_solid(
            &label,
            &solid,
            0.05,
            Some((expected_cap_volume, expected_cap_area, 1.5e-2)),
        )?;
        audit_periodic_face_oracle(&solid, &label, 0.05, &mut oracle);
        validate_step_roundtrip(&label, &format!("gen_seam_sphere_{variant}"), &solid, 0.05)?;
    }

    // 2. One-face torus patch cut crossing the +x seam.
    let torus_volume = 2.0 * PI * PI * 10.0 * 4.0;
    let cap_volume = torus_x_cap_volume(11.5, 10.0, 2.0);
    for (variant, matrix) in [(0usize, Matrix4::identity()), (1, rotations[1])] {
        let label = format!("gen seam torus patch variant {variant}");
        let torus: Solid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
        let patch = cuboid([11.5, -5.0, -5.0], [13.0, 5.0, 5.0]);
        let torus = transform_solid(&torus, matrix);
        let patch = transform_solid(&patch, matrix);
        let tolerance = v011_boolean_tolerance(&torus, &patch).max(1.0e-4);
        let solid = match difference(&torus, &patch, tolerance) {
            Ok(solid) => solid,
            Err(error) if variant > 0 => {
                return Err(non_general(
                    &label,
                    format!(
                        "rotated seam cut refused after canonical success: {}",
                        describe_error(&error)
                    ),
                ));
            }
            Err(error) => return Err(fail_closed(&label, describe_error(&error))),
        };
        let (volume, _) = validate_solid(&label, &solid, 0.05, None)?;
        audit_periodic_face_oracle(&solid, &label, 0.05, &mut oracle);
        if (volume - (torus_volume - cap_volume)).abs() > 3.0e-2 * torus_volume {
            return Err(silent(
                &label,
                format!(
                    "torus patch volume {volume:.6} vs expected {:.6}",
                    torus_volume - cap_volume
                ),
            ));
        }
        validate_step_roundtrip(&label, &format!("gen_seam_torus_{variant}"), &solid, 0.05)?;
    }

    // 3. Revolved ring with 1, 6 and 24 radial seam-crossing axial holes.
    let (outer_radius, inner_radius, height) = (20.0_f64, 8.0_f64, 4.0_f64);
    for hole_count in [1usize, 6, 24] {
        let label = format!("gen seam revolved ring {hole_count} holes");
        let outer: Solid = primitive::cone(
            Point3::origin(),
            Vector3::unit_z(),
            outer_radius,
            outer_radius,
            height,
        );
        let inner: Solid = primitive::cone(
            Point3::new(0.0, 0.0, -1.0),
            Vector3::unit_z(),
            inner_radius,
            inner_radius,
            height + 2.0,
        );
        let tolerance = v011_boolean_tolerance(&outer, &inner).max(1.0e-4);
        let mut ring = difference(&outer, &inner, tolerance)
            .map_err(|error| fail_closed(&label, describe_error(&error)))?;
        let hole_radius = if hole_count == 24 { 1.2 } else { 1.5 };
        let hole_ring_radius = 14.0_f64;
        for index in 0..hole_count {
            let angle = TAU * index as f64 / hole_count as f64;
            let center_x = hole_ring_radius * angle.cos();
            let center_y = hole_ring_radius * angle.sin();
            let hole = primitive::cone(
                Point3::new(center_x, center_y, -1.0),
                Vector3::unit_z(),
                hole_radius,
                hole_radius,
                height + 2.0,
            );
            ring = difference(&ring, &hole, 0.05)
                .map_err(|error| fail_closed(&label, describe_error(&error)))?;
        }
        let expected_volume =
            PI * (outer_radius * outer_radius - inner_radius * inner_radius) * height
                - hole_count as f64 * PI * hole_radius * hole_radius * height;
        let expected_area = 2.0 * PI * outer_radius * height
            + 2.0 * PI * inner_radius * height
            + 2.0 * PI * (outer_radius * outer_radius - inner_radius * inner_radius)
            - 2.0 * hole_count as f64 * PI * hole_radius * hole_radius
            + hole_count as f64 * 2.0 * PI * hole_radius * height;
        validate_solid(
            &label,
            &ring,
            0.05,
            Some((expected_volume, expected_area, 8.0e-3)),
        )?;
        audit_periodic_face_oracle(&ring, &label, 0.05, &mut oracle);
        validate_step_roundtrip(&label, &format!("gen_seam_ring_{hole_count}"), &ring, 0.05)?;
    }

    // 4. Rotated concentric ring with 6 seam-crossing holes.
    let ring_label = "gen seam rotated revolved ring 6 holes";
    let outer: Solid = primitive::cone(
        Point3::origin(),
        Vector3::unit_z(),
        outer_radius,
        outer_radius,
        height,
    );
    let inner: Solid = primitive::cone(
        Point3::new(0.0, 0.0, -1.0),
        Vector3::unit_z(),
        inner_radius,
        inner_radius,
        height + 2.0,
    );
    let mut ring = match difference(
        &transform_solid(&outer, rotations[0]),
        &transform_solid(&inner, rotations[0]),
        0.05,
    ) {
        Ok(solid) => solid,
        Err(error) => {
            return Err(non_general(
                ring_label,
                format!(
                    "rotated ring shell refused after canonical success: {}",
                    describe_error(&error)
                ),
            ));
        }
    };
    for index in 0..6usize {
        let angle = TAU * index as f64 / 6.0;
        let hole = primitive::cone(
            Point3::new(14.0 * angle.cos(), 14.0 * angle.sin(), -1.0),
            Vector3::unit_z(),
            1.5,
            1.5,
            height + 2.0,
        );
        ring = difference(&ring, &transform_solid(&hole, rotations[0]), 0.05)
            .map_err(|error| fail_closed(ring_label, describe_error(&error)))?;
    }
    validate_solid(ring_label, &ring, 0.05, None)?;
    audit_periodic_face_oracle(&ring, ring_label, 0.05, &mut oracle);
    validate_step_roundtrip(ring_label, "gen_seam_ring_rotated", &ring, 0.05)?;

    // 5. Cone frustum seam-crossing cutter.
    let label = "gen seam cone frustum";
    let cone: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 2.0, 8.0);
    let cone_volume = PI * 8.0 * (25.0 + 10.0 + 4.0) / 3.0;
    let cutter = cuboid([4.0, -1.0, -1.0], [8.0, 1.0, 9.0]);
    let cone_cut = difference(&cone, &cutter, 0.05)
        .map_err(|error| fail_closed(label, describe_error(&error)))?;
    let (volume, _) = validate_solid(label, &cone_cut, 0.05, None)?;
    if !(volume > 0.0 && volume < cone_volume) {
        return Err(silent(
            label,
            format!("cone cut volume {volume:.6} outside (0, {cone_volume:.6})"),
        ));
    }
    validate_step_roundtrip(label, "gen_seam_cone", &cone_cut, 0.05)?;
    audit_periodic_face_oracle(&cone_cut, label, 0.05, &mut oracle);
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: u32::from(oracle.failures.is_empty()),
        public_total: 1,
        holdout_pass: 0,
        holdout_total: 0,
        ok: u32::from(oracle.failures.is_empty()),
        fail_closed: 0,
        bug: oracle.failures.len() as u32,
        details: vec![oracle.counter("periodic/trimmed_oracle")],
    });
    if let Some(first) = oracle.failures.into_iter().next() {
        Err(first)
    } else {
        Ok(())
    }
}

fn periodic_seam_torture() -> Result<(), String> {
    run_with_repro(
        "gen periodic seam torture",
        GEN_SEED,
        "periodic seam suite",
        periodic_seam_torture_inner,
    )
}

fn sub_tolerance_and_edge_probes_inner() -> Result<(), String> {
    let mut details = Vec::new();
    let mut bugs = Vec::new();

    // 1. Sphere diameter 1000 cap cuts below TOLERANCE = 1e-6.
    let mut cap_ok = 0u32;
    let mut cap_fc = 0u32;
    let mut cap_bug = 0u32;
    let radius = 500.0_f64;
    for scale in [1.0e-4_f64, 1.0e-5, 1.0e-6, 2.5e-7] {
        let label = format!("gen sub-tolerance sphere cap scale {scale:.1e}");
        let height = 1000.0 * scale;
        let z_cut = radius - height;
        let ball = match v011_sphere([0.0, 0.0, 0.0], radius) {
            Ok(solid) => solid,
            Err(_) => {
                cap_fc += 1;
                continue;
            }
        };
        let cap = cuboid([-1000.0, -1000.0, z_cut], [1000.0, 1000.0, 1000.0]);
        let tolerance = v011_boolean_tolerance(&ball, &cap);
        let solid = match difference(&ball, &cap, tolerance) {
            Ok(solid) => solid,
            Err(_) => {
                cap_fc += 1;
                continue;
            }
        };
        let check = (|| -> Result<(), String> {
            let Some((_, cap_area)) = find_planar_face_at(&solid, 2, z_cut) else {
                return Err(silent(
                    &label,
                    format!(
                        "sub-tolerance cap cut returned Ok without the planar cut face at z={z_cut:.9}"
                    ),
                ));
            };
            let expected_cap_area = PI * (radius * radius - z_cut * z_cut);
            if (cap_area - expected_cap_area).abs() > 5.0e-2 * expected_cap_area.max(1.0) {
                return Err(silent(
                    &label,
                    format!(
                        "planar cap area {cap_area:.9} against expected {expected_cap_area:.9}"
                    ),
                ));
            }
            let measured = measure_brep_solid(&solid).ok_or_else(|| {
                silent(
                    &label,
                    "accepted sub-tolerance cut could not be measured analytically",
                )
            })?;
            let expected_volume = 4.0 / 3.0 * PI * radius.powi(3)
                - PI * height * height * (3.0 * radius - height) / 3.0;
            let expected_area = 4.0 * PI * radius * radius - 2.0 * PI * radius * height
                + PI * (radius * radius - z_cut * z_cut);
            if (measured.volume - expected_volume).abs() > 1.0e-3 * measured.volume.max(1.0)
                || (measured.surface_area - expected_area).abs()
                    > 2.0e-2 * measured.surface_area.max(1.0)
            {
                return Err(silent(
                    &label,
                    format!(
                        "measure volume {:.6} area {:.6} vs analytic {:.6}/{:.6}",
                        measured.volume, measured.surface_area, expected_volume, expected_area
                    ),
                ));
            }
            Ok(())
        })();
        match check {
            Ok(()) => cap_ok += 1,
            Err(error) => {
                cap_bug += 1;
                bugs.push(error);
            }
        }
    }
    details.push(GeneralizationCounter {
        name: "sub/sphere_cap".to_owned(),
        ok: cap_ok,
        fail_closed: cap_fc,
        bug: cap_bug,
        peak_rss_mb: None,
        detail: "scales 1e-4, 1e-5, 1e-6, 2.5e-7".to_owned(),
    });

    // 2. Shallow union/difference on a 50-mm cube at scales down to 4e-7.
    let mut shallow_ok = 0u32;
    let mut shallow_fc = 0u32;
    let mut shallow_bug = 0u32;
    for scale in [1.0e-3_f64, 1.0e-5, 4.0e-7] {
        let delta = 50.0 * scale;
        let base = cuboid([0.0, 0.0, 0.0], [50.0, 50.0, 50.0]);
        let shifted = cuboid([delta, 0.0, 0.0], [50.0 + delta, 50.0, 50.0]);
        let tolerance = v011_boolean_tolerance(&base, &shifted)
            .min(delta * 0.25)
            .max(1.0e-9);
        let union_label = format!("gen sub-tolerance shallow union scale {scale:.1e}");
        let union_check = match or(&base, &shifted, tolerance) {
            Err(_) => {
                shallow_fc += 1;
                None
            }
            Ok(union) => {
                let max_x = union
                    .vertex_iter()
                    .map(|vertex| vertex.point().x)
                    .fold(f64::NEG_INFINITY, f64::max);
                let result = if (max_x - (50.0 + delta)).abs() > 1.0e-7_f64.max(delta * 0.05) {
                    Err(silent(
                        &union_label,
                        format!("shallow union swallowed offset {delta:.3e}: max_x={max_x:.12}"),
                    ))
                } else {
                    let expected_volume = 125_000.0 + delta * 2500.0;
                    let expected_area = 15_000.0 + 200.0 * delta;
                    validate_analytic_planar(
                        &union_label,
                        &union,
                        expected_volume,
                        expected_area,
                        1.0e-3,
                    )
                    .map(|_| ())
                };
                Some(result)
            }
        };
        if let Some(result) = union_check {
            match result {
                Ok(()) => shallow_ok += 1,
                Err(error) => {
                    shallow_bug += 1;
                    bugs.push(error);
                }
            }
        }
        let diff_label = format!("gen sub-tolerance shallow difference scale {scale:.1e}");
        match difference(&base, &shifted, tolerance) {
            Err(_) => shallow_fc += 1,
            Ok(cut) => {
                let expected_volume = delta * 50.0 * 50.0;
                let expected_area = 5000.0 + 200.0 * delta;
                let result = validate_analytic_planar(
                    &diff_label,
                    &cut,
                    expected_volume,
                    expected_area,
                    1.0e-3,
                )
                .map(|_| ());
                match result {
                    Ok(()) => shallow_ok += 1,
                    Err(error) => {
                        shallow_bug += 1;
                        bugs.push(error);
                    }
                }
            }
        }
    }
    details.push(GeneralizationCounter {
        name: "sub/shallow_boolean".to_owned(),
        ok: shallow_ok,
        fail_closed: shallow_fc,
        bug: shallow_bug,
        peak_rss_mb: None,
        detail: "union+difference scales 1e-3, 1e-5, 4e-7".to_owned(),
    });

    // 3. Radius ratio boundary probes 0.99 / 1.00 / 1.01 on a shell limit.
    let mut ratio_ok = 0u32;
    let mut ratio_fc = 0u32;
    let mut ratio_bug = 0u32;
    for ratio in [0.99_f64, 1.00, 1.01] {
        let label = format!("gen edge-probe shell radius ratio {ratio:.2}");
        let thickness = ratio * 4.0;
        let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
        let top = match planar_face_on_plane(&block, &label, 2, 6.0) {
            Ok(face) => face,
            Err(_) => {
                ratio_fc += 1;
                continue;
            }
        };
        let chart = shell_solid_with_side(&block, &[top], thickness, ShellSide::Inward);
        let result = match chart {
            Err(_) => {
                ratio_fc += 1;
                continue;
            }
            Ok(shelled) => (|| -> Result<(), String> {
                if ratio >= 1.0 {
                    return Err(silent(
                        &label,
                        "shell at/above limit returned Ok instead of failing closed",
                    ));
                }
                let a = 10.0 - 2.0 * thickness;
                let b = 8.0 - 2.0 * thickness;
                let c = 6.0 - thickness;
                let expected_volume = 480.0 - a * b * c;
                let expected_area = 376.0 + 2.0 * b * c + 2.0 * c * a;
                validate_solid(
                    &label,
                    &shelled,
                    0.02,
                    Some((expected_volume, expected_area, 5.0e-3)),
                )
                .map(|_| ())
            })(),
        };
        match result {
            Ok(()) => ratio_ok += 1,
            Err(error) => {
                ratio_bug += 1;
                bugs.push(error);
            }
        }
    }
    details.push(GeneralizationCounter {
        name: "probe/radius_ratio".to_owned(),
        ok: ratio_ok,
        fail_closed: ratio_fc,
        bug: ratio_bug,
        peak_rss_mb: None,
        detail: "ratios 0.99, 1.00, 1.01".to_owned(),
    });

    // 4. Angle probes 90 +/- 1e-5 on a prism and sub-micron edge distance probes.
    let mut angle_ok = 0u32;
    let mut angle_fc = 0u32;
    let mut angle_bug = 0u32;
    for offset in [-1.0e-5_f64, 0.0, 1.0e-5] {
        let label = format!("gen edge-probe right angle offset {offset:+.1e}");
        let angle = PI * 0.5 + offset;
        let points = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0 * angle.cos(), 10.0 * angle.sin(), 0.0),
        ];
        let vertices = Vertex::from_points(points);
        let wire = Wire::from(vec![
            builder::line(&vertices[0], &vertices[1]),
            builder::line(&vertices[1], &vertices[2]),
            builder::line(&vertices[2], &vertices[0]),
        ]);
        let prism: Solid =
            match profile::solid_from_planar_profile(vec![wire], Vector3::new(0.0, 0.0, 5.0)) {
                Ok(solid) => solid,
                Err(_) => {
                    angle_fc += 1;
                    continue;
                }
            };
        let expected_volume = 0.5 * 100.0 * angle.sin() * 5.0;
        let expected_area = 100.0 * angle.sin() + (20.0 + 20.0 * (0.5 * angle).sin()) * 5.0;
        match validate_solid(
            &label,
            &prism,
            0.02,
            Some((expected_volume, expected_area, 1.0e-3)),
        ) {
            Ok(_) => angle_ok += 1,
            Err(error) => {
                angle_bug += 1;
                bugs.push(error);
            }
        }
    }
    details.push(GeneralizationCounter {
        name: "probe/angle_90eps".to_owned(),
        ok: angle_ok,
        fail_closed: angle_fc,
        bug: angle_bug,
        peak_rss_mb: None,
        detail: "angle 90 deg +/-1e-5".to_owned(),
    });

    let mut edge_ok = 0u32;
    let mut edge_bug = 0u32;
    let cube_mesh = triangle_mesh(&cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]), 0.05);
    for (label, point, expected_inside) in [
        (
            "gen edge-probe +1e-3 outside near face",
            [10.0 + 1.0e-3, 5.0, 5.0],
            false,
        ),
        (
            "gen edge-probe -1e-6 inside near face",
            [10.0 - 1.0e-6, 5.0, 5.0],
            true,
        ),
    ] {
        let winding = generalized_winding_number(&cube_mesh, point);
        let inside = winding.abs() > 0.5;
        if inside != expected_inside || !winding.is_finite() {
            edge_bug += 1;
            bugs.push(silent(
                label,
                format!("winding {winding:.6} does not match expected inside={expected_inside}"),
            ));
        } else {
            edge_ok += 1;
        }
    }
    details.push(GeneralizationCounter {
        name: "probe/edge_distance".to_owned(),
        ok: edge_ok,
        fail_closed: 0,
        bug: edge_bug,
        peak_rss_mb: None,
        detail: "+1e-3 outside, -1e-6 inside".to_owned(),
    });

    let ok: u32 = details.iter().map(|d| d.ok).sum();
    let fail_closed: u32 = details.iter().map(|d| d.fail_closed).sum();
    let bug: u32 = details.iter().map(|d| d.bug).sum();
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok,
        public_total: ok + fail_closed + bug,
        holdout_pass: 0,
        holdout_total: 0,
        ok,
        fail_closed,
        bug,
        details,
    });
    if let Some(error) = bugs.into_iter().next() {
        Err(error)
    } else if fail_closed > 0 {
        Err(format!(
            "UNSUPPORTED/FAIL_CLOSED gen sub_tolerance_and_edge_probes: OK={ok} FAIL_CLOSED={fail_closed} BUG=0"
        ))
    } else {
        Ok(())
    }
}

fn sub_tolerance_and_edge_probes() -> Result<(), String> {
    run_with_repro(
        "gen sub tolerance and edge probes",
        GEN_SEED ^ 0x25,
        "sub-tolerance probe sweep",
        sub_tolerance_and_edge_probes_inner,
    )
}

fn chain_a_fillet_fillet_shell(trace: &mut Vec<String>) -> Result<(), String> {
    let (lx, lz) = (10.0_f64, 10.0_f64);
    let cube = cuboid([0.0, 0.0, 0.0], [lx, lx, lz]);
    let mut shell = cube.boundaries()[0].clone();
    let upright = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            let a = front.point();
            let b = back.point();
            (a.x - lx).abs() < 1.0e-9
                && (b.x - lx).abs() < 1.0e-9
                && (a.y - lx).abs() < 1.0e-9
                && (b.y - lx).abs() < 1.0e-9
        })
        .collect::<Vec<_>>();
    if upright.len() != 1 {
        return Err(fail_closed(
            "chain A upright edge",
            "upright edge not unique",
        ));
    }
    fillet_edges_with_options(
        &mut shell,
        &upright,
        &FilletOptions::constant(1.3).with_allow_curve_approximation(true),
    )
    .map_err(|error| fail_closed("chain A fillet 1", error))?;
    let stage1 = Solid::try_new(vec![shell.clone()])
        .map_err(|error| silent("chain A stage 1", format!("{error:?}")))?;
    let (stage1_volume, _) = validate_solid("chain A stage 1 fillet", &stage1, 0.05, None)?;
    let initial_volume = lx * lx * lz;
    let stage1_audit = audit_operation_volume_sign(
        VolumeOperation::ConvexFillet {
            radius: 1.3,
            edge_length: lz,
        },
        initial_volume,
        stage1_volume,
        stage1.is_geometric_consistent(),
    );
    if !stage1_audit.passed {
        let audit_label = "chain A stage 1 fillet volume";
        if let Some(repro) = stage1_audit.minimized_repro(audit_label, GEN_SEED ^ 0xa1) {
            record_minimized_repro(repro);
        }
        return Err(stage1_audit
            .failure_message(audit_label)
            .unwrap_or_else(|| silent(audit_label, "convex fillet volume audit failed")));
    }
    trace.push("fillet1(R=1.3):ok".to_owned());
    let top_edges = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            (front.point().z - lz).abs() < 1.0e-5 && (back.point().z - lz).abs() < 1.0e-5
        })
        .collect::<Vec<_>>();
    if top_edges.len() < 4 {
        return Err(fail_closed("chain A top loop", "fewer than four top edges"));
    }
    match fillet_edges_with_options(
        &mut shell,
        &top_edges,
        &FilletOptions::constant(1.29)
            .with_allow_curve_approximation(true)
            .with_allow_vertex_blends(true),
    ) {
        Ok(()) => {}
        Err(error) => return Err(fail_closed("chain A fillet 2", error)),
    }
    let stage2 = Solid::try_new(vec![shell])
        .map_err(|error| silent("chain A stage 2", format!("{error:?}")))?;
    let (stage2_volume, _) = validate_solid("chain A stage 2 fillet", &stage2, 0.05, None)?;
    let stage2_audit = audit_operation_volume_sign(
        VolumeOperation::ConvexFillet {
            radius: 1.29,
            edge_length: 4.0 * lx,
        },
        stage1_volume,
        stage2_volume,
        stage2.is_geometric_consistent(),
    );
    if !stage2_audit.passed {
        let audit_label = "chain A stage 2 fillet volume";
        if let Some(repro) = stage2_audit.minimized_repro(audit_label, GEN_SEED ^ 0xa2) {
            record_minimized_repro(repro);
        }
        return Err(stage2_audit
            .failure_message(audit_label)
            .unwrap_or_else(|| silent(audit_label, "top-loop fillet volume audit failed")));
    }
    trace.push("fillet2(top_loop,R=1.29):ok".to_owned());
    let top = planar_face_on_plane(&stage2, "chain A top face", 2, lz)?;
    let shelled = match shell_solid_with_side(&stage2, &[top], 0.8, ShellSide::Inward) {
        Ok(solid) => solid,
        Err(error) => return Err(fail_closed("chain A shell", format!("{error:?}"))),
    };
    let (after_shell, _) = validate_solid("chain A stage 3 shell", &shelled, 0.05, None)?;
    let shell_audit = audit_operation_volume_sign(
        VolumeOperation::BooleanDifference,
        stage2_volume,
        after_shell,
        shelled.is_geometric_consistent(),
    );
    if !shell_audit.passed {
        let audit_label = "chain A stage 3 shell volume";
        if let Some(repro) = shell_audit.minimized_repro(audit_label, GEN_SEED ^ 0xa3) {
            record_minimized_repro(repro);
        }
        return Err(shell_audit.failure_message(audit_label).unwrap_or_else(|| {
            silent(
                audit_label,
                format!("shell volume {after_shell:.6} not below {stage2_volume:.6}"),
            )
        }));
    }
    validate_step_roundtrip("chain A stage 3 shell", "gen_chain_a_shell", &shelled, 0.05)?;
    trace.push("shell+step:ok".to_owned());
    Ok(())
}

fn chain_b_twisted_loft_boolean_fillet(trace: &mut Vec<String>) -> Result<(), String> {
    let side = 40.0_f64;
    let height = 100.0_f64;
    for degrees in [15.0_f64, 30.0, 45.0, 60.0] {
        let label = format!("chain B twisted loft {degrees} deg");
        let twist = degrees.to_radians();
        let solid = loft_sections(
            &[
                LoftSection::Wire(rotated_square_wire(side, 0.0, 0.0)),
                LoftSection::Wire(rotated_square_wire(side, height, twist)),
            ],
            LoftOptions::default(),
        )
        .map_err(|error| fail_closed(&label, format!("loft failed: {error}")))?;
        let expected = twisted_prismatoid_volume(height, side, twist);
        let (volume, _) = validate_solid(&label, &solid, 0.05, None)?;
        let audit = audit_prismatoid_volume(volume, expected);
        if !audit.passed {
            if let Some(repro) = audit.minimized_repro(&label, GEN_SEED ^ 0x42) {
                record_minimized_repro(repro);
            }
            return Err(audit.failure_message(&label).unwrap_or_else(|| {
                format!("twisted loft volume {volume:.6} vs prismatoid {expected:.6}")
            }));
        }
        let mesh = triangle_mesh(&solid, 0.05);
        let inside = generalized_winding_number(&mesh, [0.0, 0.0, 50.0]);
        if !(inside.is_finite() && inside > 0.5) {
            return Err(silent(
                &label,
                format!("interior probe at center has winding {inside:.4}"),
            ));
        }
        trace.push(format!("twist{degrees}deg:ok"));
        if (degrees - 45.0).abs() < 1.0e-6 {
            let (before, _) = (volume, 0.0);
            let drill = cylinder_along(
                Point3::new(0.0, 0.0, -1.0),
                Vector3::unit_z(),
                3.0,
                height + 2.0,
            );
            let drilled = difference(&solid, &drill, 0.05)
                .map_err(|error| fail_closed(&label, describe_error(&error)))?;
            let (drilled_volume, _) =
                validate_solid(&format!("{label} drilled"), &drilled, 0.05, None)?;
            trace.push("boolean_drill_45deg:ok".to_owned());
            if !(drilled_volume > 0.0 && drilled_volume < before) {
                return Err(silent(
                    &label,
                    format!("drilled volume {drilled_volume:.6} not below {before:.6}"),
                ));
            }
            let mut shell = drilled.boundaries()[0].clone();
            let side_edge = unique_shell_edges(&shell).into_iter().find(|edge| {
                let (front, back) = edge.ends();
                (front.point().z - 0.0).abs() < 1.0e-3 && (back.point().z - height).abs() < 1.0e-3
            });
            let edge =
                side_edge.ok_or_else(|| fail_closed(&label, "side edge for fillet not found"))?;
            {
                match fillet_edges_with_options(
                    &mut shell,
                    &[edge],
                    &FilletOptions::constant(1.5).with_allow_curve_approximation(true),
                ) {
                    Ok(()) => {
                        let filleted = Solid::try_new(vec![shell]).map_err(|error| {
                            silent(&label, format!("filleted solid invalid: {error:?}"))
                        })?;
                        let (filleted_volume, _) =
                            validate_solid(&format!("{label} filleted"), &filleted, 0.05, None)?;
                        if !(filleted_volume > 0.0 && filleted_volume < drilled_volume) {
                            return Err(silent(
                                &label,
                                format!(
                                    "fillet volume {filleted_volume:.6} not below {drilled_volume:.6}"
                                ),
                            ));
                        }
                        validate_step_roundtrip(&label, "gen_chain_b_filleted", &filleted, 0.05)?;
                        trace.push("fillet+step:ok".to_owned());
                    }
                    Err(error) => {
                        return Err(fail_closed(&label, format!("fillet refused: {error}")));
                    }
                }
            }
        }
    }
    Ok(())
}

fn chain_c_spline_draft_shell(trace: &mut Vec<String>) -> Result<(), String> {
    let height = 25.0_f64;
    for degrees in [3.0_f64, 6.0, 10.0] {
        let label = format!("chain C spline draft {degrees} deg");
        let body = spline_outline_solid(height);
        let side_faces = body
            .face_iter()
            .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
            .map(|face| face.id())
            .collect::<Vec<_>>();
        if side_faces.len() != 8 {
            return Err(fail_closed(&label, "expected 8 spline side faces"));
        }
        let neutral = Plane::new(
            Point3::origin(),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        );
        let angle = -degrees.to_radians();
        let drafted = draft_faces(&body, &side_faces, Vector3::unit_z(), neutral, angle)
            .map_err(|error| fail_closed(&label, format!("draft failed: {error}")))?;
        let (original_volume, _) =
            mesh_volume_area(&body, 0.05).map_err(|error| silent(&label, error))?;
        let (drafted_volume, _) = validate_solid(&label, &drafted, 0.05, None)?;
        if !(drafted_volume > original_volume * 1.005 && drafted_volume < original_volume * 1.3) {
            return Err(silent(
                &label,
                format!(
                    "drafted volume {drafted_volume:.6} outside expected growth over {original_volume:.6}"
                ),
            ));
        }
        trace.push(format!("draft{degrees}deg:ok"));
        if (degrees - 3.0).abs() < 1.0e-6 {
            let top = find_planar_face_at(&drafted, 2, height)
                .map(|(id, _)| id)
                .ok_or_else(|| silent(&label, "top cap face missing after draft"))?;
            match shell_solid_with_side(&drafted, &[top], 2.0, ShellSide::Inward) {
                Err(error) => {
                    return Err(fail_closed("chain C spline shell", format!("{error:?}")));
                }
                Ok(shelled) => {
                    let (shelled_volume, _) =
                        validate_solid("chain C spline shell", &shelled, 0.05, None)?;
                    if !(shelled_volume > 0.0 && shelled_volume < drafted_volume) {
                        return Err(silent(
                            "chain C spline shell",
                            format!(
                                "shell volume {shelled_volume:.6} not below {drafted_volume:.6}"
                            ),
                        ));
                    }
                    trace.push("shell:ok".to_owned());
                    validate_step_roundtrip(
                        "chain C spline shell",
                        "gen_chain_c_shell",
                        &shelled,
                        0.05,
                    )?;
                    trace.push("step:ok".to_owned());
                }
            }
        }
    }
    Ok(())
}

fn chain_d_helix_sweep_difference_void(trace: &mut Vec<String>) -> Result<(), String> {
    let label = "chain D helix sweep";
    let radius = 4.0_f64;
    let pitch = 3.0_f64;
    let turns = 1.25_f64;
    let (path, tangent, _) = build_helix_wire(radius, pitch, turns, 48);
    let profile = circle_profile_wire(Point3::new(radius, 0.0, 0.0), tangent, 0.5, 4);
    let sweep = match sweep_profile_along_path(
        &profile,
        &path,
        SweepOptions {
            divisions: 24,
            preserve_analytic: false,
            ..SweepOptions::default()
        },
    ) {
        Ok(solid) => solid,
        Err(error) => {
            return Err(fail_closed(label, format!("helix sweep refused: {error}")));
        }
    };
    let (_sweep_volume, _) = validate_solid(label, &sweep, 0.03, None)?;
    trace.push("helix_sweep:ok".to_owned());
    let block = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 5.0, 8.0);
    let drilled = match difference(&block, &sweep, 0.05) {
        Ok(solid) => solid,
        Err(error) => {
            return Err(fail_closed(
                label,
                format!("boolean difference refused: {}", describe_error(&error)),
            ));
        }
    };
    let (drilled_volume, _) = validate_solid(&format!("{label} difference"), &drilled, 0.03, None)?;
    trace.push("boolean_difference:ok".to_owned());
    if !(drilled_volume > 0.0 && drilled_volume < PI * 25.0 * 8.0) {
        return Err(silent(
            label,
            format!("helix difference volume {drilled_volume:.6} outside block bounds"),
        ));
    }
    let voided = match shell_solid_closed_void(&drilled, 0.4) {
        Ok(solid) => solid,
        Err(error) => {
            return Err(fail_closed(
                label,
                format!("closed void refused: {error:?}"),
            ));
        }
    };
    if voided.boundaries().len() != 2 {
        return Err(silent(
            label,
            format!("closed-void shell has {} shells", voided.boundaries().len()),
        ));
    }
    let (void_volume, _) = validate_solid(&format!("{label} closed void"), &voided, 0.03, None)?;
    if !(void_volume > 0.0 && void_volume < drilled_volume) {
        return Err(silent(
            label,
            format!("void volume {void_volume:.6} not below {drilled_volume:.6}"),
        ));
    }
    trace.push("closed_void:ok".to_owned());
    validate_step_roundtrip(label, "gen_chain_d_void", &voided, 0.03)?;
    trace.push("step:ok".to_owned());
    Ok(())
}

fn chain_e_five_holes_direct_edit_fillet_step(trace: &mut Vec<String>) -> Result<(), String> {
    let label = "chain E five holes";
    let (length, width, thickness) = (30.0_f64, 8.0_f64, 4.0_f64);
    let radius = 1.25_f64;
    let centers = [4.0_f64, 9.5, 15.0, 20.5, 26.0];
    let mut plate = cuboid([0.0, 0.0, 0.0], [length, width, thickness]);
    for center in centers {
        let hole = cylinder_along(
            Point3::new(center, 4.0, -1.0),
            Vector3::unit_z(),
            radius,
            thickness + 2.0,
        );
        plate = difference(&plate, &hole, 0.05)
            .map_err(|error| fail_closed(label, describe_error(&error)))?;
    }
    let (mut previous_volume, _) = validate_solid(&format!("{label} drilled"), &plate, 0.05, None)?;
    trace.push("boolean_5holes:ok".to_owned());

    let hole_faces_for = |solid: &Solid, center_x: f64| -> Vec<FaceId> {
        solid.boundaries()[0]
            .face_iter()
            .filter(|face| {
                matches!(
                    face_analytic_carrier(face),
                    Some(AnalyticSurfaceKind::Cylindrical(_))
                ) && face_vertices_x_range(face).is_some_and(|(min, max)| {
                    let mean = 0.5 * (min + max);
                    // mean of full circle vertices is not robust; use cylinder origin via carrier.
                    mean.is_finite() && {
                        let origin = match face_analytic_carrier(face) {
                            Some(AnalyticSurfaceKind::Cylindrical(cylinder)) => cylinder.origin().x,
                            _ => mean,
                        };
                        (origin - center_x).abs() < 0.2
                    }
                })
            })
            .map(|face| face.id())
            .collect()
    };

    let delete_faces_ids: Vec<FaceId> = [9.5_f64, 20.5]
        .into_iter()
        .flat_map(|center| hole_faces_for(&plate, center))
        .collect();
    if delete_faces_ids.is_empty() {
        return Err(fail_closed(label, "could not locate two middle hole faces"));
    }
    let edited = delete_faces(&plate, &delete_faces_ids)
        .map_err(|error| fail_closed(label, format!("delete_faces failed: {error}")))?;
    let (edited_volume, _) = validate_solid(&format!("{label} delete 2"), &edited, 0.05, None)?;
    trace.push("delete_2_holes:ok".to_owned());
    if edited_volume <= previous_volume {
        return Err(silent(
            label,
            format!(
                "deleting two holes did not restore material: {edited_volume:.6} <= {previous_volume:.6}"
            ),
        ));
    }
    let move_ids = hole_faces_for(&edited, 26.0);
    if move_ids.is_empty() {
        return Err(fail_closed(label, "could not locate rim hole face to move"));
    }
    let moved = match move_faces(&edited, &move_ids, Vector3::new(4.0, 0.0, 0.0)) {
        Ok(solid) => solid,
        Err(_) => return Err(fail_closed(label, "move_faces through rim refused")),
    };
    let (moved_volume, _) = validate_solid(&format!("{label} move rim"), &moved, 0.05, None)?;
    trace.push("move_1_through_rim:ok".to_owned());
    let expected_moved_volume = length * width * thickness
        - 2.0 * PI * radius * radius * thickness
        - 0.5 * PI * radius * radius * thickness;
    if (moved_volume - expected_moved_volume).abs() > 2.0e-2 * expected_moved_volume {
        return Err(silent(
            label,
            format!("moved-rim volume {moved_volume:.6} vs expected {expected_moved_volume:.6}"),
        ));
    }
    if moved_volume <= 0.0 {
        return Err(silent(label, "moved-rim volume is non-positive"));
    }
    previous_volume = moved_volume;

    let mut shell = moved.boundaries()[0].clone();
    let top_outer_edge = unique_shell_edges(&shell)
        .into_iter()
        .find(|edge| {
            let (front, back) = edge.ends();
            let a = front.point();
            let b = back.point();
            (a.z - thickness).abs() < 1.0e-5
                && (b.z - thickness).abs() < 1.0e-5
                && a.y.abs() < 1.0e-5
                && b.y.abs() < 1.0e-5
                && a.distance(b) > 10.0
        })
        .ok_or_else(|| fail_closed(label, "top outer edge not found"))?;
    match fillet_edges_with_options(
        &mut shell,
        &[top_outer_edge],
        &FilletOptions::constant(0.5).with_allow_curve_approximation(true),
    ) {
        Ok(()) => {}
        Err(error) => return Err(fail_closed(label, format!("fillet refused: {error}"))),
    }
    let filleted = Solid::try_new(vec![shell])
        .map_err(|error| silent(label, format!("filleted solid invalid: {error:?}")))?;
    let (filleted_volume, _) = validate_solid(&format!("{label} fillet"), &filleted, 0.05, None)?;
    if !(filleted_volume > 0.0 && filleted_volume < previous_volume) {
        return Err(silent(
            label,
            format!("fillet volume {filleted_volume:.6} not below {previous_volume:.6}"),
        ));
    }
    trace.push("fillet:ok".to_owned());
    validate_step_roundtrip(label, "gen_chain_e_filleted", &filleted, 0.05)?;
    trace.push("step:ok".to_owned());
    Ok(())
}

fn face_vertices_x_range(face: &Face) -> Option<(f64, f64)> {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for vertex in face.vertex_iter() {
        let x = vertex.point().x;
        min = min.min(x);
        max = max.max(x);
    }
    min.is_finite().then_some((min, max))
}

type AcidChain = fn(&mut Vec<String>) -> Result<(), String>;

fn operator_chaining_acid_inner() -> Result<(), String> {
    let mut details = Vec::new();
    let mut bugs = Vec::new();
    let mut fail_closed = Vec::new();
    let mut ok_count = 0u32;
    let mut fc_count = 0u32;
    let mut bug_count = 0u32;
    let chains: [(&str, AcidChain); 5] = [
        ("chain A fillet->fillet->shell", chain_a_fillet_fillet_shell),
        (
            "chain B twisted loft->boolean->fillet",
            chain_b_twisted_loft_boolean_fillet,
        ),
        ("chain C spline->draft->shell", chain_c_spline_draft_shell),
        (
            "chain D helix sweep->boolean->closed void",
            chain_d_helix_sweep_difference_void,
        ),
        (
            "chain E 5 holes->delete+move->fillet->STEP",
            chain_e_five_holes_direct_edit_fillet_step,
        ),
    ];
    for (label, chain) in chains {
        let mut trace = Vec::new();
        let outcome = chain(&mut trace);
        let reached = if trace.is_empty() {
            "none".to_owned()
        } else {
            trace.join(", ")
        };
        match outcome {
            Ok(()) => {
                ok_count += 1;
                details.push(GeneralizationCounter {
                    name: label.to_owned(),
                    ok: 1,
                    fail_closed: 0,
                    bug: 0,
                    peak_rss_mb: None,
                    detail: format!("Ok stages=[{reached}]"),
                });
            }
            Err(error) => {
                let code = FailureTriage::classify(&error, None).code();
                let upper = error.to_ascii_uppercase();
                let is_bug = NON_SILENT_SIGNATURES.contains(&code)
                    || upper.contains("SILENT_WRONG_BOUNDARY")
                    || upper.contains("STEP_INVERTED")
                    || matches!(
                        code,
                        "WINDING_JUMP_BROKEN"
                            | "DOUBLE_COVER_OVERLAP"
                            | "INVERTED_SHELL"
                            | "STEP_RT_ORIENTATION"
                            | "STEP_RT_DRIFT"
                            | "DEGENERATE_AXIS_FACE"
                            | "IN_MEM_TRIM_CRACK"
                            | "ORACLE_PANIC"
                    );
                if is_bug {
                    bug_count += 1;
                    let kind = if matches!(
                        code,
                        "SILENT_WRONG_BOUNDARY"
                            | "WINDING_JUMP_BROKEN"
                            | "DOUBLE_COVER_OVERLAP"
                            | "INVERTED_SHELL"
                            | "STEP_INVERTED"
                            | "STEP_RT_ORIENTATION"
                    ) || upper.contains("SILENT_WRONG_BOUNDARY")
                    {
                        "SILENT_WRONG"
                    } else {
                        "BUG"
                    };
                    let detail = format!("{kind}[{code}] stopped_after=[{reached}] error={error}");
                    bugs.push(format!("{label}: {detail}"));
                    details.push(GeneralizationCounter {
                        name: label.to_owned(),
                        ok: 0,
                        fail_closed: 0,
                        bug: 1,
                        peak_rss_mb: None,
                        detail,
                    });
                } else {
                    fc_count += 1;
                    let detail = format!("FAIL_CLOSED stopped_after=[{reached}] error={error}");
                    fail_closed.push(format!("{label}: {detail}"));
                    details.push(GeneralizationCounter {
                        name: label.to_owned(),
                        ok: 0,
                        fail_closed: 1,
                        bug: 0,
                        peak_rss_mb: None,
                        detail,
                    });
                }
            }
        }
    }
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok_count,
        public_total: 5,
        holdout_pass: 0,
        holdout_total: 0,
        ok: ok_count,
        fail_closed: fc_count,
        bug: bug_count,
        details,
    });
    if !bugs.is_empty() {
        Err(bugs.join("; "))
    } else if !fail_closed.is_empty() {
        Err(format!(
            "UNSUPPORTED/FAIL_CLOSED operator chains: {}",
            fail_closed.join("; ")
        ))
    } else {
        Ok(())
    }
}

fn operator_chaining_acid() -> Result<(), String> {
    run_with_repro(
        "gen operator chaining acid",
        GEN_SEED ^ 0x33,
        "chains A-E",
        operator_chaining_acid_inner,
    )
}

fn metamorphic_op_chamfer_edges(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let base = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let solid = transform_solid(
        &base,
        matrix * Matrix4::from_nonuniform_scale(scale, scale, scale),
    );
    let tolerance = 1.0e-6 * scale.max(0.01);
    let edge = nearest_edge_to_point(
        &solid,
        transform_point(
            matrix * Matrix4::from_nonuniform_scale(scale, scale, scale),
            Point3::new(5.0, 0.0, 6.0),
        ),
        tolerance * 100.0,
    )
    .ok_or_else(|| format!("chamfer edge not found at scale {scale}"))?;
    let chamfered = chamfer_edges(&solid, &[edge], ChamferSpec::Symmetric(1.0 * scale))
        .map_err(|error| format!("chamfer failed: {error}"))?;
    metamorphic_solid_volume(&chamfered, scale)
}

fn metamorphic_op_fillet_valence_n_vertex(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let base = square_pyramid();
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&base, full);
    let apex = transform_point(full, Point3::new(0.0, 0.0, 10.0));
    let mut shell = solid.boundaries()[0].clone();
    let edges = edges_at_point(&shell, apex, 1.0e-4 * scale.max(0.01))
        .into_iter()
        .collect::<Vec<_>>();
    if edges.len() != 4 {
        return Err(format!("expected 4 apex edges, got {}", edges.len()));
    }
    fillet_valence_n_vertex(&mut shell, &edges, 0.8 * scale)
        .map_err(|error| format!("valence blend failed: {error}"))?;
    let blended =
        Solid::try_new(vec![shell]).map_err(|error| format!("blended invalid: {error:?}"))?;
    metamorphic_solid_volume(&blended, scale)
}

fn metamorphic_op_fillet_mixed_convex_concave_corner(
    matrix: Matrix4,
    scale: f64,
) -> Result<f64, String> {
    let base = l_shape_solid();
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&base, full);
    let corner = transform_point(full, Point3::new(10.0, 10.0, 10.0));
    let mut shell = solid.boundaries()[0].clone();
    let edges = edges_at_point(&shell, corner, 1.0e-4 * scale.max(0.01))
        .into_iter()
        .collect::<Vec<_>>();
    if edges.len() != 3 {
        return Err(format!("expected 3 corner edges, got {}", edges.len()));
    }
    let convexity = classify_shell_edge_convexity(&shell, &edges[0])
        .map_err(|error| format!("convexity failed: {error}"))?;
    let _ = matches!(
        convexity,
        EdgeConvexity::Convex | EdgeConvexity::Concave | EdgeConvexity::Smooth
    );
    fillet_mixed_convex_concave_corner(&mut shell, &edges, 1.0 * scale)
        .map_err(|error| format!("mixed corner failed: {error}"))?;
    let blended =
        Solid::try_new(vec![shell]).map_err(|error| format!("mixed blend invalid: {error:?}"))?;
    metamorphic_solid_volume(&blended, scale)
}

fn metamorphic_op_sweep_profile_along_path(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let profile = transform_wire(&rect_wire_xy(0.6, 0.6), full);
    let vertices = builder::vertices([(0.0, 0.0, 0.0), (0.0, 0.0, 4.0), (4.0, 0.0, 4.0)]);
    let path = Wire::from(vec![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
    ]);
    let path = transform_wire(&path, full);
    let solid = sweep_profile_along_path(
        &profile,
        &path,
        SweepOptions {
            corner_mode: CornerMode::Round,
            preserve_analytic: true,
            round_radius: Some(0.8 * scale),
            divisions: 16,
            ..SweepOptions::default()
        },
    )
    .map_err(|error| format!("sweep failed: {error}"))?;
    metamorphic_solid_volume(&solid, scale)
}

fn metamorphic_op_loft_sections(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let bottom = transform_wire(&rotated_square_wire(10.0, 0.0, 0.0), full);
    let top = transform_wire(&rotated_square_wire(10.0, 8.0, 0.5), full);
    let solid = loft_sections(
        &[LoftSection::Wire(bottom), LoftSection::Wire(top)],
        LoftOptions::default(),
    )
    .map_err(|error| format!("loft failed: {error}"))?;
    metamorphic_solid_volume(&solid, scale)
}

fn metamorphic_op_sweep_solid_linear(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let base = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&base, full);
    let displacement = full.transform_vector(Vector3::new(3.0, 4.0, 5.0));
    let swept = sweep_solid_linear(&solid, displacement)
        .map_err(|error| format!("sweep_solid_linear failed: {error}"))?;
    metamorphic_solid_volume(&swept, scale)
}

fn metamorphic_op_delete_faces(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 4.0]);
    let hole = cylinder_along(Point3::new(5.0, 4.0, -1.0), Vector3::unit_z(), 1.5, 6.0);
    let drilled =
        difference(&block, &hole, 0.05).map_err(|error| format!("drill failed: {error:?}"))?;
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&drilled, full);
    let target = transform_point(full, Point3::new(5.0, 4.0, 2.0));
    let faces = solid
        .face_iter()
        .filter(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            ) && face_centroid(face).distance(target) <= 5.0 * scale.max(0.01)
        })
        .map(|face| face.id())
        .collect::<Vec<_>>();
    if faces.is_empty() {
        return Err("hole face not found".to_owned());
    }
    let edited =
        delete_faces(&solid, &faces).map_err(|error| format!("delete_faces failed: {error}"))?;
    metamorphic_solid_volume(&edited, scale)
}

fn metamorphic_op_move_faces(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 5.0]);
    let hole = cylinder_along(Point3::new(5.0, 4.0, -1.0), Vector3::unit_z(), 1.5, 7.0);
    let drilled =
        difference(&block, &hole, 0.05).map_err(|error| format!("drill failed: {error:?}"))?;
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&drilled, full);
    let target = transform_point(full, Point3::new(5.0, 4.0, 2.5));
    let faces = solid
        .face_iter()
        .filter(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            ) && face_centroid(face).distance(target) <= 5.0 * scale.max(0.01)
        })
        .map(|face| face.id())
        .collect::<Vec<_>>();
    if faces.is_empty() {
        return Err("bore face not found".to_owned());
    }
    let delta = full.transform_vector(Vector3::new(5.0, 0.0, 0.0));
    let moved =
        move_faces(&solid, &faces, delta).map_err(|error| format!("move_faces failed: {error}"))?;
    metamorphic_solid_volume(&moved, scale)
}

fn metamorphic_op_draft_faces(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let base = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&base, full);
    let side_faces = solid
        .face_iter()
        .filter(|face| {
            face_outward_normal(face).is_some_and(|normal| {
                let transformed_z = full.transform_vector(Vector3::unit_z());
                let unit = transformed_z.normalize();
                normal.dot(unit).abs() < 0.1
            })
        })
        .map(|face| face.id())
        .collect::<Vec<_>>();
    if side_faces.len() != 4 {
        return Err(format!(
            "expected 4 side faces at scale {scale}, got {}",
            side_faces.len()
        ));
    }
    let pull = full.transform_vector(Vector3::unit_z());
    let origin = transform_point(full, Point3::origin());
    let x_axis = transform_point(full, Point3::new(1.0, 0.0, 0.0));
    let y_axis = transform_point(full, Point3::new(0.0, 1.0, 0.0));
    let neutral = Plane::new(origin, x_axis, y_axis);
    let drafted = draft_faces(&solid, &side_faces, pull, neutral, 0.1)
        .map_err(|error| format!("draft_faces failed: {error}"))?;
    metamorphic_solid_volume(&drafted, scale)
}

fn metamorphic_op_offset_solid(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let base = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&base, full);
    let offset = offset_solid(&solid, 1.0 * scale)
        .map_err(|error| format!("offset_solid failed: {error}"))?;
    metamorphic_solid_volume(&offset, scale)
}

fn metamorphic_op_thicken_surface(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let base_radius = 5.0 * scale;
    let equator: Wire = primitive::circle(
        Point3::new(base_radius, 0.0, 0.0),
        Point3::origin(),
        Vector3::unit_z(),
        8,
    );
    let sphere_surface =
        Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), base_radius)));
    let skin = Face::new_unchecked(vec![equator], sphere_surface);
    let transformed_skin = builder::transformed(&skin, matrix);
    let solid = thicken_surface(&transformed_skin, 1.0 * scale, OffsetSide::Outward)
        .map_err(|error| format!("thicken_surface failed: {error}"))?;
    metamorphic_solid_volume(&solid, scale)
}

fn polygon_wire_3d(points: &[Point3]) -> Result<Wire, String> {
    let vertices: Vec<Vertex> = points.iter().map(|&point| builder::vertex(point)).collect();
    let edges: Vec<Edge> = (0..vertices.len())
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % vertices.len()]))
        .collect();
    Ok(Wire::from(edges))
}

fn planar_face_from_points(points: &[Point3]) -> Result<Face, String> {
    let wire = polygon_wire_3d(points)?;
    profile::attach_plane_normalized::<Curve, Surface>(vec![wire])
        .map_err(|error| format!("planar face attach failed: {error:?}"))
}

fn non_planar_face_ids(solid: &Solid) -> Vec<FaceId> {
    solid
        .face_iter()
        .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
        .map(Face::id)
        .collect()
}

fn cylindrical_face_id(solid: &Solid) -> Option<FaceId> {
    solid
        .face_iter()
        .find(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            )
        })
        .map(Face::id)
}

fn u_bracket_solid(
    width: f64,
    back: f64,
    lower: f64,
    gap: f64,
    upper: f64,
    length: f64,
) -> Result<Solid, String> {
    let top = lower + gap + upper;
    let points = [
        Point3::new(0.0, -0.5 * length, 0.0),
        Point3::new(width, -0.5 * length, 0.0),
        Point3::new(width, -0.5 * length, lower),
        Point3::new(back, -0.5 * length, lower),
        Point3::new(back, -0.5 * length, lower + gap),
        Point3::new(width, -0.5 * length, lower + gap),
        Point3::new(width, -0.5 * length, top),
        Point3::new(0.0, -0.5 * length, top),
    ];
    let face = planar_face_from_points(&points)?;
    let mut solid = builder::extrude(&face, Vector3::new(0.0, length, 0.0));
    let (volume, _) = mesh_volume_area(&solid, 0.05)?;
    if volume < 0.0 {
        solid.not();
    }
    Ok(solid)
}

fn metamorphic_op_draft_cone_frustum(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let base: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 7.0, 5.0, 20.0);
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&base, full);
    let faces = non_planar_face_ids(&solid);
    if faces.len() != 1 {
        return Err(format!("expected 1 conical face, got {}", faces.len()));
    }
    let neutral = transform_plane(
        &Plane::new(
            Point3::new(0.0, 0.0, 4.0),
            Point3::new(1.0, 0.0, 4.0),
            Point3::new(0.0, 1.0, 4.0),
        ),
        full,
    );
    let pull = full.transform_vector(Vector3::unit_z());
    let drafted = draft_faces(&solid, &faces, pull, neutral, 3.0_f64.to_radians())
        .map_err(|error| format!("draft_cone_frustum failed: {error}"))?;
    metamorphic_solid_volume(&drafted, scale)
}

fn metamorphic_op_draft_spline_ruled(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let base = spline_outline_solid(10.0);
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&base, full);
    let faces = non_planar_face_ids(&solid);
    if faces.len() != 8 {
        return Err(format!("expected 8 spline faces, got {}", faces.len()));
    }
    let neutral = transform_plane(
        &Plane::new(
            Point3::origin(),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ),
        full,
    );
    let pull = full.transform_vector(Vector3::unit_z());
    let drafted = draft_faces(&solid, &faces, pull, neutral, 3.0_f64.to_radians())
        .map_err(|error| format!("draft_spline_ruled failed: {error}"))?;
    let (volume, _) = mesh_volume_area(&drafted, 0.05 * scale.max(0.01))
        .map_err(|error| format!("solid measure failed: {error}"))?;
    if volume.is_finite() && volume > 0.0 {
        Ok(volume)
    } else {
        Err(format!("non-positive volume {volume}"))
    }
}

fn metamorphic_op_shell_solid_closed_void(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let base = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let solid = transform_solid(&base, full);
    let hollow = shell_solid_closed_void(&solid, 1.0 * scale)
        .map_err(|error| format!("shell_solid_closed_void failed: {error}"))?;
    if hollow.boundaries().len() != 2 {
        return Err(format!(
            "closed void expected 2 shells, got {}",
            hollow.boundaries().len()
        ));
    }
    metamorphic_solid_volume(&hollow, scale)
}

fn metamorphic_op_helix_sweep_general(matrix: Matrix4, scale: f64) -> Result<f64, String> {
    let (path_canonical, tangent_canonical, _) = build_helix_wire(4.0, 3.0, 1.25, 48);
    let profile_canonical =
        circle_profile_wire(Point3::new(4.0, 0.0, 0.0), tangent_canonical, 0.5, 4);
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let path = transform_wire(&path_canonical, full);
    let profile = transform_wire(&profile_canonical, full);
    let swept = sweep_profile_along_path(
        &profile,
        &path,
        SweepOptions {
            divisions: 16,
            preserve_analytic: false,
            ..SweepOptions::default()
        },
    )
    .map_err(|error| format!("helix_sweep_general failed: {error}"))?;
    metamorphic_solid_volume(&swept, scale)
}

fn metamorphic_op_feature_extrude_and_drill_to_face(
    matrix: Matrix4,
    scale: f64,
) -> Result<f64, String> {
    let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
    let profile = planar_face_from_points(&[
        Point3::new(-3.0, -3.0, 15.0),
        Point3::new(3.0, -3.0, 15.0),
        Point3::new(3.0, 3.0, 15.0),
        Point3::new(-3.0, 3.0, 15.0),
    ])?;
    let target: Solid = primitive::cone(
        Point3::new(-20.0, 0.0, 0.0),
        Vector3::unit_x(),
        10.0,
        10.0,
        40.0,
    );
    let moved_target = builder::transformed(&target, full);
    let target_face = cylindrical_face_id(&moved_target)
        .ok_or_else(|| "cylindrical target face missing".to_owned())?;
    let direction = full.transform_vector(-Vector3::unit_z());
    let pad = extrude_up_to_face(
        &builder::transformed(&profile, full),
        direction,
        &moved_target,
        target_face,
    )
    .map_err(|error| format!("extrude_up_to_face failed: {error}"))?;

    let bracket = u_bracket_solid(40.0, 6.0, 6.0, 18.0, 6.0, 20.0)?;
    let drilled = drill_hole_to_next_face(
        &builder::transformed(&bracket, full),
        transform_point(full, Point3::new(28.0, 0.0, 30.0)),
        full.transform_vector(-Vector3::unit_z()),
        4.0 * scale,
    )
    .map_err(|error| format!("drill_hole_to_next_face failed: {error}"))?;
    let pad_volume = metamorphic_solid_volume(&pad, scale)?;
    let drilled_volume = metamorphic_solid_volume(&drilled, scale)?;
    Ok(pad_volume + drilled_volume)
}

type MetamorphicOp = fn(Matrix4, f64) -> Result<f64, String>;

fn metamorphic_operators() -> [(&'static str, u64, Matrix4, MetamorphicOp); 16] {
    let mut rng = SplitMix64::new(GEN_SEED ^ 0x40);
    [
        (
            "chamfer_edges",
            GEN_SEED ^ 0x41,
            random_rotation_matrix(&mut rng),
            metamorphic_op_chamfer_edges,
        ),
        (
            "fillet_valence_n_vertex",
            GEN_SEED ^ 0x42,
            random_rotation_matrix(&mut rng),
            metamorphic_op_fillet_valence_n_vertex,
        ),
        (
            "fillet_mixed_convex_concave_corner",
            GEN_SEED ^ 0x43,
            random_rotation_matrix(&mut rng),
            metamorphic_op_fillet_mixed_convex_concave_corner,
        ),
        (
            "sweep_profile_along_path",
            GEN_SEED ^ 0x44,
            random_rotation_matrix(&mut rng),
            metamorphic_op_sweep_profile_along_path,
        ),
        (
            "loft_sections",
            GEN_SEED ^ 0x45,
            random_rotation_matrix(&mut rng),
            metamorphic_op_loft_sections,
        ),
        (
            "sweep_solid_linear",
            GEN_SEED ^ 0x46,
            random_rotation_matrix(&mut rng),
            metamorphic_op_sweep_solid_linear,
        ),
        (
            "delete_faces",
            GEN_SEED ^ 0x47,
            random_rotation_matrix(&mut rng),
            metamorphic_op_delete_faces,
        ),
        (
            "move_faces",
            GEN_SEED ^ 0x48,
            random_rotation_matrix(&mut rng),
            metamorphic_op_move_faces,
        ),
        (
            "draft_faces",
            GEN_SEED ^ 0x49,
            random_rotation_matrix(&mut rng),
            metamorphic_op_draft_faces,
        ),
        (
            "offset_solid",
            GEN_SEED ^ 0x4a,
            random_rotation_matrix(&mut rng),
            metamorphic_op_offset_solid,
        ),
        (
            "thicken_surface",
            GEN_SEED ^ 0x4b,
            random_rotation_matrix(&mut rng),
            metamorphic_op_thicken_surface,
        ),
        (
            "draft_cone_frustum",
            GEN_SEED ^ 0x4c,
            se3_axis_123_matrix(),
            metamorphic_op_draft_cone_frustum,
        ),
        (
            "draft_spline_ruled",
            GEN_SEED ^ 0x4d,
            se3_axis_123_matrix(),
            metamorphic_op_draft_spline_ruled,
        ),
        (
            "shell_solid_closed_void",
            GEN_SEED ^ 0x4e,
            se3_axis_123_matrix(),
            metamorphic_op_shell_solid_closed_void,
        ),
        (
            "helix_sweep_general",
            GEN_SEED ^ 0x4f,
            se3_axis_123_matrix(),
            metamorphic_op_helix_sweep_general,
        ),
        (
            "feature_extrude_and_drill_to_face",
            GEN_SEED ^ 0x50,
            se3_axis_123_matrix(),
            metamorphic_op_feature_extrude_and_drill_to_face,
        ),
    ]
}

fn run_metamorphic_operator(
    label: &str,
    rotation: Matrix4,
    evaluate: MetamorphicOp,
) -> ProbeOutcome {
    let identity = Matrix4::identity();
    let canonical_volume = match evaluate(identity, 1.0) {
        Ok(volume) => volume,
        Err(error) => return ProbeOutcome::FailClosed(format!("canonical: {error}")),
    };
    if !(canonical_volume.is_finite() && canonical_volume > 0.0) {
        return ProbeOutcome::Bug(non_general(
            label,
            format!("canonical volume {canonical_volume:.9} is non-positive"),
        ));
    }
    let rotated_volume = match evaluate(rotation, 1.0) {
        Ok(volume) => volume,
        Err(error) => {
            return ProbeOutcome::Bug(non_general(
                label,
                format!("rotated failed after canonical Ok: {error}"),
            ));
        }
    };
    if (rotated_volume - canonical_volume).abs() > 2.0e-2 * canonical_volume.abs().max(1.0e-9) {
        return ProbeOutcome::Bug(non_general(
            label,
            format!("canonical volume {canonical_volume:.9} vs rotated {rotated_volume:.9}"),
        ));
    }
    for scale in [0.01_f64, 1.0, 100.0] {
        let scaled_volume = match evaluate(identity, scale) {
            Ok(volume) => volume,
            Err(error) => {
                return ProbeOutcome::Bug(non_general(
                    label,
                    format!("scale {scale} failed after canonical Ok: {error}"),
                ));
            }
        };
        let expected = canonical_volume * scale.powi(3);
        let tolerance = 5.0e-2 * expected.abs().max(1.0e-9);
        if (scaled_volume - expected).abs() > tolerance {
            return ProbeOutcome::Bug(non_general(
                label,
                format!("scale {scale}: volume {scaled_volume:.9} vs expected {expected:.9}"),
            ));
        }
    }
    ProbeOutcome::Ok
}

fn metamorphic_operator_named(name: &str) -> Option<ProbeOutcome> {
    metamorphic_operators()
        .into_iter()
        .find(|(operator, _, _, _)| *operator == name)
        .map(|(operator, _, rotation, evaluate)| {
            run_metamorphic_operator(&format!("metamorphic {operator}"), rotation, evaluate)
        })
}

fn metamorphic_solid_volume(solid: &Solid, scale: f64) -> Result<f64, String> {
    let tolerance = 0.02 * scale.max(0.01);
    let (volume, _) = mesh_volume_area(solid, tolerance)
        .map_err(|error| format!("solid measure failed: {error}"))?;
    if volume.is_finite() && volume > 0.0 {
        Ok(volume)
    } else {
        Err(format!("non-positive volume {volume}"))
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct MetamorphicChildResult {
    outcome_pass: bool,
    detail: String,
    peak_rss_mb: Option<f64>,
}

#[cfg(not(target_arch = "wasm32"))]
fn run_metamorphic_operator_isolated(name: &str) -> MetamorphicChildResult {
    use std::process::{Command, Stdio};
    let Ok(executable) = std::env::current_exe() else {
        return MetamorphicChildResult {
            outcome_pass: false,
            detail: "[SILENT_WRONG_BOUNDARY] could not resolve current worker executable"
                .to_owned(),
            peak_rss_mb: None,
        };
    };
    let output = Command::new(executable)
        .arg("--case-worker")
        .arg("gen/metamorphic_3d_and_multiscale")
        .env("TRUCK_CRAFT_METAMORPHIC_ONLY", name)
        .env("TRUCK_CRAFT_ISOLATE_RSS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output();
    match output {
        Err(error) => MetamorphicChildResult {
            outcome_pass: false,
            detail: format!(
                "[SILENT_WRONG_BOUNDARY] metamorphic child {name} spawn failed: {error}"
            ),
            peak_rss_mb: None,
        },
        Ok(output) => match serde_json::from_slice::<crate::WorkerCaseResult>(&output.stdout) {
            Ok(result) => MetamorphicChildResult {
                outcome_pass: result.outcome == crate::Outcome::Pass,
                detail: result.detail,
                peak_rss_mb: result.peak_rss_mb,
            },
            Err(error) => MetamorphicChildResult {
                outcome_pass: false,
                detail: format!(
                    "[SILENT_WRONG_BOUNDARY] metamorphic child {name} returned invalid JSON: {error}"
                ),
                peak_rss_mb: None,
            },
        },
    }
}

/// WHAT: Runs 16 metamorphic operators in isolated child processes with
/// canonical, hard SE(3) axis-`(1, 2, 3)`, and `0.01x/1x/100x` evaluations,
/// asserting per-operator Peak RSS `< 150 MiB`.
/// WHY: Canonical-axis hardcodes or unbounded scratch memory must not pass as
/// general Stage 2 and C1a operator coverage.
/// ROOT CAUSE: World-space tolerances, fixed axes, or unbudgeted tessellation
/// drift under rigid motion, uniform scaling, and repeated invocation.
/// INVARIANT: A canonical `Err` is fail-closed and never paired with a rotated
/// `Err` as `PASS`; rotated/scaled failure after canonical `Ok` emits
/// `NON_GENERAL_HARDCODE`, and Peak RSS at or above 150 MiB emits `RAM_BLOAT`.
/// GENERALIZATION: Covers all 16 operators including A1 conical draft,
/// 2G-1b spline draft, 2F-1a closed void, 2G-2b helix sweep, and C1a
/// extrude-up-to-face plus drill-to-next-face.
fn metamorphic_3d_and_multiscale_inner() -> Result<(), String> {
    let only = std::env::var("TRUCK_CRAFT_METAMORPHIC_ONLY").ok();
    if let Some(name) = only {
        let outcome = metamorphic_operator_named(&name)
            .ok_or_else(|| format!("unknown metamorphic operator {name}"))?;
        match outcome {
            ProbeOutcome::Ok => return Ok(()),
            ProbeOutcome::FailClosed(reason) => {
                return Err(format!("FAIL_CLOSED_OPERATOR {name}: {reason}"));
            }
            ProbeOutcome::Bug(message) => return Err(message),
        }
    }
    let mut details = Vec::new();
    let mut bugs = Vec::new();
    let mut fail_closed_ops = Vec::new();
    let mut ok_count = 0u32;
    let mut fail_closed_count = 0u32;
    let mut bug_count = 0u32;
    let mut max_peak = 0.0_f64;
    let mut max_peak_operator = String::new();
    for (operator, _, _, _) in metamorphic_operators() {
        #[cfg(not(target_arch = "wasm32"))]
        let (mut outcome, mut detail, peak_rss_mb) = {
            let child = run_metamorphic_operator_isolated(operator);
            if child.outcome_pass {
                (ProbeOutcome::Ok, String::new(), child.peak_rss_mb)
            } else if child.detail.contains("FAIL_CLOSED_OPERATOR") {
                (
                    ProbeOutcome::FailClosed(child.detail.clone()),
                    child.detail,
                    child.peak_rss_mb,
                )
            } else {
                (
                    ProbeOutcome::Bug(child.detail.clone()),
                    child.detail,
                    child.peak_rss_mb,
                )
            }
        };
        #[cfg(target_arch = "wasm32")]
        let (mut outcome, mut detail, peak_rss_mb) = {
            let outcome = metamorphic_operator_named(operator)
                .unwrap_or_else(|| ProbeOutcome::FailClosed("missing operator".to_owned()));
            (outcome.clone(), String::new(), None::<f64>)
        };
        if let Some(peak) = peak_rss_mb
            && peak.is_finite()
            && peak > max_peak
        {
            max_peak = peak;
            max_peak_operator = operator.to_owned();
        }
        if let Some(peak) = peak_rss_mb
            && peak.is_finite()
            && peak >= crate::RAM_BLOAT_THRESHOLD_MB
        {
            detail = format!(
                "[RAM_BLOAT] metamorphic {operator}: Peak RSS {peak:.1} MiB >= {:.0} MiB",
                crate::RAM_BLOAT_THRESHOLD_MB
            );
            outcome = ProbeOutcome::Bug(detail.clone());
        }
        match &outcome {
            ProbeOutcome::Ok => ok_count += 1,
            ProbeOutcome::FailClosed(_) => {
                fail_closed_count += 1;
                fail_closed_ops.push(format!("{operator}: {detail}"));
            }
            ProbeOutcome::Bug(message) => {
                bug_count += 1;
                bugs.push(message.clone());
            }
        }
        let (ok, fc, bug) = match outcome {
            ProbeOutcome::Ok => (1, 0, 0),
            ProbeOutcome::FailClosed(_) => (0, 1, 0),
            ProbeOutcome::Bug(_) => (0, 0, 1),
        };
        let detail = if fc > 0 && !detail.contains("UNSUPPORTED/FAIL_CLOSED") {
            format!("UNSUPPORTED/FAIL_CLOSED {detail}")
        } else {
            detail
        };
        details.push(GeneralizationCounter {
            name: operator.to_owned(),
            ok,
            fail_closed: fc,
            bug,
            peak_rss_mb,
            detail,
        });
    }
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok_count,
        public_total: 16,
        holdout_pass: 0,
        holdout_total: 0,
        ok: ok_count,
        fail_closed: fail_closed_count,
        bug: bug_count,
        details,
    });
    if max_peak >= crate::RAM_BLOAT_THRESHOLD_MB {
        record_minimized_repro(MinimizedRepro {
            parameter: format!("metamorphic operator={max_peak_operator}"),
            seed: GEN_SEED ^ 0x40,
            signature: "RAM_BLOAT".to_owned(),
            steps: 1,
        });
    }
    if !bugs.is_empty() {
        return Err(bugs.into_iter().next().unwrap_or_default());
    }
    if !fail_closed_ops.is_empty() {
        return Err(format!(
            "UNSUPPORTED/FAIL_CLOSED metamorphic operators: {}",
            fail_closed_ops.join("; ")
        ));
    }
    Ok(())
}

fn metamorphic_3d_and_multiscale() -> Result<(), String> {
    let label = "gen metamorphic_3d_and_multiscale";
    run_with_repro(
        label,
        GEN_SEED ^ 0x40,
        "16 operators isolated per-operator SE(3)/multiscale RSS",
        metamorphic_3d_and_multiscale_inner,
    )
}

#[derive(Clone, Debug)]
enum ProbeOutcome {
    Ok,
    FailClosed(String),
    Bug(String),
}

fn probe_aslant(seed: u64, _holdout: bool) -> ProbeOutcome {
    let mut rng = SplitMix64::new(seed);
    let tilt = (5.0 + 30.0 * rng.unit()).to_radians();
    let turn = TAU * rng.unit();
    let radius = 1.0 + 1.0 * rng.unit();
    let axis = Vector3::new(tilt.sin() * turn.cos(), tilt.sin() * turn.sin(), tilt.cos());
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let center = Point3::new(10.0, 10.0, 5.0);
    let length = 2.0 * ((5.0 + radius * tilt.sin()) / tilt.cos() + 1.0);
    let start = center - axis * (0.5 * length);
    let drill = cylinder_along(start, axis, radius, length);
    let tolerance = v011_boolean_tolerance(&block, &drill).min(0.05);
    match difference(&block, &drill, tolerance) {
        Err(error) => ProbeOutcome::FailClosed(describe_error(&error)),
        Ok(solid) => match validate_solid("aslant_drill", &solid, 0.05, None) {
            Ok(_) => ProbeOutcome::Ok,
            Err(error) => ProbeOutcome::Bug(error),
        },
    }
}

fn probe_two_balls(seed: u64, _holdout: bool) -> ProbeOutcome {
    let mut rng = SplitMix64::new(seed);
    let outer_radius = 5.511_f64;
    let inner_radius = 3.317_f64;
    let penetration = 0.05 + 1.5 * rng.unit();
    let distance = outer_radius + inner_radius - penetration;
    let dir = Vector3::new(0.4 + rng.unit(), 0.3 + rng.unit(), 0.2 + rng.unit()).normalize();
    let center = dir * distance;
    let outer: Solid = primitive::sphere(Point3::origin(), outer_radius);
    let inner: Solid = primitive::sphere(Point3::from_vec(center), inner_radius);
    let tolerance = 1.0e-4;
    match and(&outer, &inner, tolerance) {
        Err(error) => ProbeOutcome::FailClosed(describe_error(&error)),
        Ok(solid) => match validate_solid("two_balls", &solid, 0.005, None) {
            Ok(_) => ProbeOutcome::Ok,
            Err(error) => ProbeOutcome::Bug(error),
        },
    }
}

fn probe_curved_fillet(seed: u64, _holdout: bool) -> ProbeOutcome {
    let mut rng = SplitMix64::new(seed);
    let radius = 0.6 + 1.6 * rng.unit();
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let Some(edge) = nearest_edge_to_point(&block, Point3::new(5.0, 0.0, 10.0), 1.0) else {
        return ProbeOutcome::FailClosed("fillet probe edge missing".to_owned());
    };
    match chamfer_or_fillet(&block, edge, radius) {
        Err(error) => ProbeOutcome::FailClosed(error),
        Ok(solid) => match validate_solid("curved_fillet", &solid, 0.05, None) {
            Ok(_) => ProbeOutcome::Ok,
            Err(error) => ProbeOutcome::Bug(error),
        },
    }
}

fn chamfer_or_fillet(block: &Solid, edge: Edge, radius: f64) -> Result<Solid, String> {
    let mut shell = block.boundaries()[0].clone();
    fillet_edges_with_options(
        &mut shell,
        &[edge],
        &FilletOptions::constant(radius).with_allow_curve_approximation(true),
    )
    .map_err(|error| format!("fillet failed: {error}"))?;
    Solid::try_new(vec![shell]).map_err(|error| format!("fillet solid invalid: {error:?}"))
}

fn probe_cone_sphere_chamfer(seed: u64, _holdout: bool) -> ProbeOutcome {
    let mut rng = SplitMix64::new(seed);
    let distance = 0.3 + 0.8 * rng.unit();
    let cone: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 4.0, 1.5, 6.0);
    let Some(rim_edge) = unique_shell_edges(&cone.boundaries()[0])
        .into_iter()
        .find(|edge| {
            let (front, back) = edge.ends();
            (front.point().z - 6.0).abs() < 1.0e-5 && (back.point().z - 6.0).abs() < 1.0e-5
        })
    else {
        return ProbeOutcome::FailClosed("cone rim edge missing".to_owned());
    };
    match chamfer_edges(&cone, &[rim_edge], ChamferSpec::Symmetric(distance)) {
        Err(error) => ProbeOutcome::FailClosed(error.to_string()),
        Ok(solid) => match validate_solid("cone_sphere_chamfer", &solid, 0.03, None) {
            Ok(_) => ProbeOutcome::Ok,
            Err(error) => ProbeOutcome::Bug(error),
        },
    }
}

fn probe_twisted_loft(seed: u64, _holdout: bool) -> ProbeOutcome {
    let mut rng = SplitMix64::new(seed);
    let twist = (10.0 + 70.0 * rng.unit()).to_radians();
    let height = 15.0 + 30.0 * rng.unit();
    let side = 20.0;
    let solid = match loft_sections(
        &[
            LoftSection::Wire(rotated_square_wire(side, 0.0, 0.0)),
            LoftSection::Wire(rotated_square_wire(side, height, twist)),
        ],
        LoftOptions::default(),
    ) {
        Ok(solid) => solid,
        Err(error) => return ProbeOutcome::FailClosed(format!("twisted loft failed: {error}")),
    };
    if let Err(error) = validate_solid("twisted_loft", &solid, 0.05, None) {
        return ProbeOutcome::Bug(error);
    }
    let step = TAU / 4.0;
    let effective_twist = (twist + 0.5 * step).rem_euclid(step) - 0.5 * step;
    let expected = twisted_prismatoid_volume(height, side, effective_twist);
    let volume = match mesh_volume_area(&solid, 0.05) {
        Ok((volume, _)) => volume,
        Err(error) => return ProbeOutcome::Bug(error),
    };
    let audit = audit_prismatoid_volume(volume, expected);
    match audit.failure_message("twisted_loft") {
        Some(message) => ProbeOutcome::Bug(message),
        None => ProbeOutcome::Ok,
    }
}

fn probe_draft_angles(seed: u64, _holdout: bool) -> ProbeOutcome {
    let mut rng = SplitMix64::new(seed);
    let degrees = 1.0 + 9.0 * rng.unit();
    let base = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let side_faces = base
        .face_iter()
        .filter(|face| face_outward_normal(face).is_some_and(|normal| normal.z.abs() < 0.1))
        .map(|face| face.id())
        .collect::<Vec<_>>();
    let neutral = Plane::new(
        Point3::new(0.0, 0.0, 2.0),
        Point3::new(1.0, 0.0, 2.0),
        Point3::new(0.0, 1.0, 2.0),
    );
    match draft_faces(
        &base,
        &side_faces,
        Vector3::unit_z(),
        neutral,
        degrees.to_radians(),
    ) {
        Err(error) => ProbeOutcome::FailClosed(error.to_string()),
        Ok(solid) => match validate_solid("draft_angles", &solid, 0.05, None) {
            Ok(_) => ProbeOutcome::Ok,
            Err(error) => ProbeOutcome::Bug(error),
        },
    }
}

fn probe_offset_vanished(seed: u64, _holdout: bool) -> ProbeOutcome {
    let mut rng = SplitMix64::new(seed);
    let distance = -(0.5 + 5.0 * rng.unit());
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    match offset_solid(&block, distance) {
        Err(error) => ProbeOutcome::FailClosed(error.to_string()),
        Ok(solid) => match validate_solid("offset_vanished", &solid, 0.05, None) {
            Ok(_) => ProbeOutcome::Ok,
            Err(error) => ProbeOutcome::Bug(error),
        },
    }
}

fn probe_direct_edit_rim(seed: u64, _holdout: bool) -> ProbeOutcome {
    let mut rng = SplitMix64::new(seed);
    let radius = 1.0 + 1.0 * rng.unit();
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 5.0]);
    let hole = cylinder_along(Point3::new(5.0, 4.0, -1.0), Vector3::unit_z(), radius, 7.0);
    let drilled = match difference(&block, &hole, 0.05) {
        Ok(solid) => solid,
        Err(error) => return ProbeOutcome::FailClosed(describe_error(&error)),
    };
    let faces = drilled
        .face_iter()
        .filter(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            )
        })
        .map(|face| face.id())
        .collect::<Vec<_>>();
    if faces.is_empty() {
        return ProbeOutcome::FailClosed("drill produced no cylindrical face".to_owned());
    }
    match move_faces(&drilled, &faces, Vector3::new(5.0, 0.0, 0.0)) {
        Err(error) => ProbeOutcome::FailClosed(error.to_string()),
        Ok(solid) => match validate_solid("direct_edit_rim", &solid, 0.05, None) {
            Ok(_) => ProbeOutcome::Ok,
            Err(error) => ProbeOutcome::Bug(error),
        },
    }
}

fn loft_prismatoid_45deg_precision_probe() -> Result<(), String> {
    let label = "loft/prismatoid_45deg_precision";
    let side = 40.0_f64;
    let height = 100.0_f64;
    let twist = 45.0_f64.to_radians();
    let solid = loft_sections(
        &[
            LoftSection::Wire(rotated_square_wire(side, 0.0, 0.0)),
            LoftSection::Wire(rotated_square_wire(side, height, twist)),
        ],
        LoftOptions::default(),
    )
    .map_err(|error| fail_closed(label, format!("loft failed: {error}")))?;
    let (volume, _) = validate_solid(label, &solid, 0.05, None)?;
    let expected = twisted_prismatoid_volume(height, side, twist);
    let audit = audit_prismatoid_volume(volume, expected);
    if !audit.passed {
        if let Some(repro) = audit.minimized_repro(label, GEN_SEED ^ 0x45) {
            record_minimized_repro(repro);
        }
        return Err(audit
            .failure_message(label)
            .unwrap_or_else(|| format!("loft volume {volume:.9} vs prismatoid {expected:.9}")));
    }
    let mesh = triangle_mesh(&solid, 0.05);
    let intersections = truck_craft_verify::self_intersection_count(&mesh, 0.05);
    if intersections != 0 {
        return Err(silent(
            label,
            format!("loft self-intersection count {intersections} != 0"),
        ));
    }
    let probe = generalized_winding_number(&mesh, [0.0, 0.0, 0.5 * height]);
    if !(probe.is_finite() && probe > 0.5) {
        return Err(silent(
            label,
            format!("interior probe at center has winding {probe:.4}"),
        ));
    }
    Ok(())
}

fn holdout_parameter_sweeps_inner() -> Result<(), String> {
    type Probe = fn(u64, bool) -> ProbeOutcome;
    let families: [(&str, Probe); 8] = [
        ("aslant_drill", probe_aslant),
        ("two_balls", probe_two_balls),
        ("curved_fillet", probe_curved_fillet),
        ("cone_sphere_chamfer", probe_cone_sphere_chamfer),
        ("twisted_loft", probe_twisted_loft),
        ("draft_angles", probe_draft_angles),
        ("offset_vanished", probe_offset_vanished),
        ("direct_edit_rim", probe_direct_edit_rim),
    ];
    let mut public_ok_total = 0u32;
    let mut public_fc_total = 0u32;
    let mut public_bug_total = 0u32;
    let mut holdout_ok_total = 0u32;
    let mut holdout_fc_total = 0u32;
    let mut holdout_bug_total = 0u32;
    let mut details = Vec::new();
    let mut failures = Vec::new();
    for (family_index, (family, probe)) in families.iter().enumerate() {
        let mut public_ok = 0u32;
        let mut public_fc = 0u32;
        let mut public_bug = 0u32;
        let mut holdout_ok = 0u32;
        let mut holdout_fc = 0u32;
        let mut holdout_bug = 0u32;
        let mut first_public_fc = String::new();
        let mut first_holdout_fc = String::new();
        for index in 0..8usize {
            let seed = PUBLIC_SEED
                .wrapping_add((family_index as u64) * 0x1000)
                .wrapping_add(index as u64 * 0x11);
            match probe(seed, false) {
                ProbeOutcome::Ok => public_ok += 1,
                ProbeOutcome::FailClosed(reason) => {
                    public_fc += 1;
                    if first_public_fc.is_empty() {
                        first_public_fc = reason;
                    }
                }
                ProbeOutcome::Bug(error) => {
                    public_bug += 1;
                    failures.push(format!("public {family}[{index}]: {error}"));
                }
            }
            let seed = HOLDOUT_SEED_V2
                .wrapping_add((family_index as u64) * 0x1000)
                .wrapping_add(index as u64 * 0x13);
            match probe(seed, true) {
                ProbeOutcome::Ok => holdout_ok += 1,
                ProbeOutcome::FailClosed(reason) => {
                    holdout_fc += 1;
                    if first_holdout_fc.is_empty() {
                        first_holdout_fc = reason;
                    }
                }
                ProbeOutcome::Bug(error) => {
                    holdout_bug += 1;
                    failures.push(format!("holdout {family}[{index}]: {error}"));
                }
            }
        }
        details.push(GeneralizationCounter {
            name: format!("{family}/public"),
            ok: public_ok,
            fail_closed: public_fc,
            bug: public_bug,
            peak_rss_mb: None,
            detail: first_public_fc,
        });
        details.push(GeneralizationCounter {
            name: format!("{family}/holdout"),
            ok: holdout_ok,
            fail_closed: holdout_fc,
            bug: holdout_bug,
            peak_rss_mb: None,
            detail: first_holdout_fc,
        });
        public_ok_total += public_ok;
        public_fc_total += public_fc;
        public_bug_total += public_bug;
        holdout_ok_total += holdout_ok;
        holdout_fc_total += holdout_fc;
        holdout_bug_total += holdout_bug;
    }
    let precision_result = loft_prismatoid_45deg_precision_probe();
    let (precision_ok, precision_bug) = match &precision_result {
        Ok(()) => (1u32, 0u32),
        Err(_) => (0u32, 1u32),
    };
    let precision_detail = match precision_result {
        Ok(()) => "Ok cells=[volume<=1e-4, SI==0, pure GWN, interior probe]".to_owned(),
        Err(error) => {
            failures.push(format!("loft/prismatoid_45deg_precision: {error}"));
            error
        }
    };
    details.push(GeneralizationCounter {
        name: "loft/prismatoid_45deg_precision".to_owned(),
        ok: precision_ok,
        fail_closed: 0,
        bug: precision_bug,
        peak_rss_mb: None,
        detail: precision_detail,
    });
    let public_total = public_ok_total + public_fc_total + public_bug_total;
    let holdout_total = holdout_ok_total + holdout_fc_total + holdout_bug_total;
    let split = GeneralizationSplit {
        public_pass: public_ok_total,
        public_total,
        holdout_pass: holdout_ok_total,
        holdout_total,
        ok: public_ok_total + holdout_ok_total + precision_ok,
        fail_closed: public_fc_total + holdout_fc_total,
        bug: public_bug_total + holdout_bug_total + precision_bug,
        details,
    };
    crate::check::record_generalization_split(split);
    let marker = format!(
        "PUBLIC_OK={public_ok_total} PUBLIC_FAIL_CLOSED={public_fc_total} PUBLIC_BUG={public_bug_total} PUBLIC_PASS={public_ok_total}/{public_total} HOLDOUT_OK={holdout_ok_total} HOLDOUT_FAIL_CLOSED={holdout_fc_total} HOLDOUT_BUG={holdout_bug_total} HOLDOUT_PASS={holdout_ok_total}/{holdout_total}"
    );
    if !failures.is_empty() {
        return Err(format!(
            "[SILENT_WRONG_BOUNDARY] gen holdout parameter sweeps: {marker}; {}",
            failures.join("; ")
        ));
    }
    let public_rate = f64::from(public_ok_total) / f64::from(public_total.max(1));
    let holdout_rate = f64::from(holdout_ok_total) / f64::from(holdout_total.max(1));
    if public_rate - holdout_rate > 0.20 {
        return Err(format!(
            "[NON_GENERAL_HARDCODE] gen holdout parameter sweeps: Public - Holdout = {:.1}% > 20% ({marker})",
            (public_rate - holdout_rate) * 100.0
        ));
    }
    let fail_closed_total = public_fc_total + holdout_fc_total;
    if fail_closed_total > 0 {
        return Err(format!(
            "UNSUPPORTED/FAIL_CLOSED gen holdout parameter sweeps: OK={} FAIL_CLOSED={fail_closed_total} BUG=0 ({marker})",
            public_ok_total + holdout_ok_total
        ));
    }
    Ok(())
}

fn holdout_parameter_sweeps() -> Result<(), String> {
    run_with_repro(
        "gen holdout parameter sweeps",
        HOLDOUT_SEED_V2,
        "8 families x 16 public/holdout probes",
        holdout_parameter_sweeps_inner,
    )
}

fn run_stress_case(
    name: &'static str,
    seed: u64,
    run: fn() -> Result<(), String>,
) -> Result<(), String> {
    let result = run();
    let (ok, fail_closed, bug) = match &result {
        Ok(()) => (1u32, 0u32, 0u32),
        Err(message) if message.to_ascii_lowercase().contains("fail-closed") => (0, 1, 0),
        Err(_) => (0, 0, 1),
    };
    let detail = match &result {
        Ok(()) => "Ok stress probe completed under watchdog".to_owned(),
        Err(message) => message.clone(),
    };
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok,
        public_total: 1,
        holdout_pass: 0,
        holdout_total: 0,
        ok,
        fail_closed,
        bug,
        details: vec![GeneralizationCounter {
            name: name.to_owned(),
            ok,
            fail_closed,
            bug,
            peak_rss_mb: None,
            detail: detail.clone(),
        }],
    });
    if let Err(message) = result {
        if bug > 0 {
            let classified = FailureTriage::classify(&message, None).code();
            let signature = if classified == FailureTriage::Unclassified.code() {
                FailureTriage::SilentWrongBoundary.code()
            } else {
                classified
            };
            record_minimized_repro(MinimizedRepro {
                parameter: format!("{name}: {message}"),
                seed,
                signature: signature.to_owned(),
                steps: 1,
            });
        }
        return Err(message);
    }
    Ok(())
}

fn stress_sphere_1000_subtol_clip_inner() -> Result<(), String> {
    let label = "stress/sphere_1000_subtol_clip";
    let radius = 500.0_f64;
    let height = 1000.0_f64 * 2.5e-7;
    let z_cut = radius - height;
    let ball = v011_sphere([0.0, 0.0, 0.0], radius).map_err(|error| fail_closed(label, error))?;
    let cap = cuboid([-1000.0, -1000.0, z_cut], [1000.0, 1000.0, 1000.0]);
    let tolerance = v011_boolean_tolerance(&ball, &cap).max(1.0e-9);
    let solid = difference(&ball, &cap, tolerance)
        .map_err(|error| fail_closed(label, describe_error(&error)))?;
    let Some((_, cap_area)) = find_planar_face_at(&solid, 2, z_cut) else {
        return Err(silent(
            label,
            format!("sub-tolerance cap cut returned Ok without planar cut face at z={z_cut:.9}"),
        ));
    };
    let expected_cap_area = PI * (radius * radius - z_cut * z_cut);
    if (cap_area - expected_cap_area).abs() > 5.0e-2 * expected_cap_area.max(1.0) {
        return Err(silent(
            label,
            format!("planar cap area {cap_area:.9} against expected {expected_cap_area:.9}"),
        ));
    }
    let measured = measure_brep_solid(&solid)
        .ok_or_else(|| silent(label, "accepted stress sphere clip could not be measured"))?;
    let expected_volume =
        4.0 / 3.0 * PI * radius.powi(3) - PI * height * height * (3.0 * radius - height) / 3.0;
    let expected_area = 4.0 * PI * radius * radius - 2.0 * PI * radius * height
        + PI * (radius * radius - z_cut * z_cut);
    if (measured.volume - expected_volume).abs() > 1.0e-3 * measured.volume.max(1.0)
        || (measured.surface_area - expected_area).abs() > 2.0e-2 * measured.surface_area.max(1.0)
    {
        return Err(silent(
            label,
            format!(
                "measure volume {:.6} area {:.6} vs analytic {expected_volume:.6}/{expected_area:.6}",
                measured.volume, measured.surface_area
            ),
        ));
    }
    Ok(())
}

fn stress_sphere_1000_subtol_clip() -> Result<(), String> {
    run_stress_case(
        "stress/sphere_1000_subtol_clip",
        GEN_SEED ^ 0x9001,
        stress_sphere_1000_subtol_clip_inner,
    )
}

fn stress_multi_hole_24_then_boolean_inner() -> Result<(), String> {
    let label = "stress/multi_hole_24_then_boolean";
    let drum_radius = 50.0_f64;
    let drum_height = 120.0_f64;
    let hole_radius = 3.0_f64;
    let hole_depth = 20.0_f64;
    let hole_count = 24usize;
    let mut solid = cylinder_along(
        Point3::origin(),
        Vector3::unit_z(),
        drum_radius,
        drum_height,
    );
    for index in 0..hole_count {
        let angle = TAU * index as f64 / hole_count as f64;
        let radial = Vector3::new(angle.cos(), angle.sin(), 0.0);
        let start = Point3::new(radial.x * drum_radius, radial.y * drum_radius, 20.0);
        let hole = cylinder_along(start, -radial, hole_radius, hole_depth);
        solid = difference(&solid, &hole, 0.05)
            .map_err(|error| fail_closed(label, describe_error(&error)))?;
    }
    let extra = cylinder_along(
        Point3::new(0.0, 0.0, -1.0),
        Vector3::unit_z(),
        10.0,
        drum_height + 2.0,
    );
    let final_solid = difference(&solid, &extra, 0.05)
        .map_err(|error| fail_closed(label, describe_error(&error)))?;
    validate_solid(label, &final_solid, 0.1, None)?;
    Ok(())
}

fn stress_multi_hole_24_then_boolean() -> Result<(), String> {
    run_stress_case(
        "stress/multi_hole_24_then_boolean",
        GEN_SEED ^ 0x9002,
        stress_multi_hole_24_then_boolean_inner,
    )
}

fn stress_cross_holes_4_then_boolean_inner() -> Result<(), String> {
    let label = "stress/cross_holes_4_then_boolean";
    let body = cylinder_along(Point3::origin(), Vector3::unit_z(), 25.0, 60.0);
    let mut solid = body;
    for index in 0..4usize {
        let angle = std::f64::consts::FRAC_PI_2 * index as f64 + 0.3;
        let hole = cylinder_along(
            Point3::new(0.0, 0.0, 20.0 + 6.0 * index as f64),
            Vector3::new(angle.cos(), angle.sin(), 0.2),
            4.0,
            40.0,
        );
        solid = difference(&solid, &hole, 0.05)
            .map_err(|error| fail_closed(label, describe_error(&error)))?;
    }
    let extra = cylinder_along(Point3::new(0.0, 0.0, -1.0), Vector3::unit_z(), 6.0, 62.0);
    let final_solid = difference(&solid, &extra, 0.05)
        .map_err(|error| fail_closed(label, describe_error(&error)))?;
    validate_solid(label, &final_solid, 0.1, None)?;
    Ok(())
}

fn stress_cross_holes_4_then_boolean() -> Result<(), String> {
    run_stress_case(
        "stress/cross_holes_4_then_boolean",
        GEN_SEED ^ 0x9003,
        stress_cross_holes_4_then_boolean_inner,
    )
}

fn check_fidelity_shape(
    label: &str,
    solid: &Solid,
    face_budget: usize,
    required_entities: &[&str],
    forbid_b_spline: bool,
) -> Result<(), String> {
    let face_count = solid.face_iter().count();
    if face_count > face_budget {
        return Err(format!(
            "[OVER_FACETED] {label}: {face_count} faces exceed budget {face_budget}"
        ));
    }
    if let Some(signature) = over_faceted_signature(face_count, 0, Some(face_budget)) {
        return Err(format!(
            "[{signature}] {label}: face budget {face_budget} violated by {face_count} faces"
        ));
    }
    let safe_name = label.replace([' ', '/', ':'], "_");
    let path = super::suite_g::write_step(&safe_name, solid)
        .map_err(|error| silent(label, format!("STEP export failed: {error}")))?;
    let step_text = std::fs::read_to_string(&path)
        .map_err(|error| silent(label, format!("STEP read failed: {error}")))?;
    audit_step_analytic_entities(&step_text, required_entities)
        .map_err(|error| format!("[STEP_ENTITY_LOSS] {label}: {error}"))?;
    if forbid_b_spline && step_text.to_ascii_uppercase().contains("B_SPLINE_SURFACE") {
        return Err(format!(
            "[STEP_ENTITY_LOSS] {label}: analytic primitive downgraded to B_SPLINE_SURFACE"
        ));
    }
    let report = truck_craft_verify::audit_step_independent_orientation(&step_text)
        .map_err(|error| silent(label, format!("independent STEP audit failed: {error}")))?;
    if !(report.signed_volume.is_finite() && report.signed_volume > 0.0) {
        return Err(silent(
            label,
            "STEP entity audit found non-positive orientation",
        ));
    }
    Ok(())
}

fn step_fidelity_and_facet_guard_inner() -> Result<(), String> {
    // Turned shaft <= 12 faces.
    let profile = Wire::from(vec![
        builder::line(
            &builder::vertex(Point3::new(0.0, 0.0, 0.0)),
            &builder::vertex(Point3::new(4.0, 0.0, 0.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(4.0, 0.0, 0.0)),
            &builder::vertex(Point3::new(4.0, 0.0, 3.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(4.0, 0.0, 3.0)),
            &builder::vertex(Point3::new(2.5, 0.0, 3.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(2.5, 0.0, 3.0)),
            &builder::vertex(Point3::new(2.5, 0.0, 5.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(2.5, 0.0, 5.0)),
            &builder::vertex(Point3::new(1.5, 0.0, 8.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(1.5, 0.0, 8.0)),
            &builder::vertex(Point3::new(1.5, 0.0, 10.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(1.5, 0.0, 10.0)),
            &builder::vertex(Point3::new(0.0, 0.0, 10.0)),
        ),
    ]);
    let shaft: Solid =
        builder::revolve_analytic(&profile, Point3::origin(), Vector3::unit_z(), TAU);
    check_fidelity_shape(
        "gen turned shaft",
        &shaft,
        12,
        &["PLANE", "CYLINDRICAL_SURFACE", "CONICAL_SURFACE", "CIRCLE"],
        true,
    )?;

    // Pulley profile <= 20 faces.
    let pulley_points = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(10.0, 0.0, 0.0),
        Point3::new(10.0, 0.0, 2.0),
        Point3::new(8.0, 0.0, 2.0),
        Point3::new(8.0, 0.0, 5.0),
        Point3::new(10.0, 0.0, 5.0),
        Point3::new(10.0, 0.0, 7.0),
        Point3::new(0.0, 0.0, 7.0),
    ];
    let pulley_wire: Wire = pulley_points
        .windows(2)
        .map(|pair| builder::line(&builder::vertex(pair[0]), &builder::vertex(pair[1])))
        .collect();
    let pulley: Solid =
        builder::revolve_analytic(&pulley_wire, Point3::origin(), Vector3::unit_z(), TAU);
    check_fidelity_shape(
        "gen pulley",
        &pulley,
        20,
        &["PLANE", "CYLINDRICAL_SURFACE", "CIRCLE"],
        true,
    )?;

    // Ring of 12 one-face balls <= 15 faces.
    let balls: Vec<Solid> = (0..12)
        .map(|index| {
            let angle = TAU * index as f64 / 12.0;
            primitive::sphere(Point3::new(3.0 * angle.cos(), 3.0 * angle.sin(), 0.0), 1.0)
        })
        .collect();
    let mut ring = balls[0].clone();
    for ball in &balls[1..] {
        ring = or(&ring, ball, 0.01)
            .map_err(|error| fail_closed("gen ring of balls", describe_error(&error)))?;
    }
    check_fidelity_shape(
        "gen ring of balls",
        &ring,
        15,
        &["SPHERICAL_SURFACE", "CIRCLE"],
        true,
    )?;

    // Cone <= 3 faces.
    let cone: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 2.0, 7.0);
    check_fidelity_shape(
        "gen cone frustum",
        &cone,
        3,
        &["CONICAL_SURFACE", "CIRCLE"],
        true,
    )?;

    // Sphere <= 1 face.
    let sphere: Solid = primitive::sphere(Point3::origin(), 5.0);
    check_fidelity_shape(
        "gen sphere one face",
        &sphere,
        1,
        &["SPHERICAL_SURFACE"],
        true,
    )?;

    // Torus <= 1 face.
    let torus: Solid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
    check_fidelity_shape("gen torus one face", &torus, 1, &["TOROIDAL_SURFACE"], true)?;
    Ok(())
}

fn step_fidelity_and_facet_guard() -> Result<(), String> {
    let result = run_with_repro(
        "gen step fidelity and facet guard",
        GEN_SEED ^ 0x66,
        "shaft/pulley/ring/cone/sphere/torus budgets",
        step_fidelity_and_facet_guard_inner,
    );
    if result.is_ok() {
        crate::check::record_generalization_split(GeneralizationSplit {
            public_pass: 6,
            public_total: 6,
            holdout_pass: 6,
            holdout_total: 6,
            ok: 6,
            fail_closed: 0,
            bug: 0,
            details: Vec::new(),
        });
    }
    result
}

const BUDGET_DETERMINISM_RSS_LIMIT_MB: f64 = 64.0;
const BUDGET_DETERMINISM_ENV: &str = "TRUCK_CRAFT_BUDGET_THREADS";

fn budget_error_code(error: &BudgetError) -> &'static str {
    match error {
        BudgetError::StepsExceeded => "BUDGET_STEPS_EXCEEDED",
        BudgetError::DepthExceeded => "BUDGET_DEPTH_EXCEEDED",
        BudgetError::MemoryExceeded => "BUDGET_MEMORY_EXCEEDED",
        BudgetError::AllocFailed => "BUDGET_ALLOC_FAILED",
    }
}

fn ssi_error_code(error: &SsiError) -> &'static str {
    match error {
        SsiError::InvalidDomain => "SSI_INVALID_DOMAIN",
        SsiError::InvalidTolerance => "SSI_INVALID_TOLERANCE",
        SsiError::UnsupportedSurface => "SSI_UNSUPPORTED_SURFACE",
        SsiError::BudgetExceeded => "SSI_BUDGET_EXCEEDED",
    }
}

fn budget_torus_seam_patches() -> Result<(GeneralSurfacePatch, GeneralSurfacePatch), String> {
    let torus = Torus::new(Point3::origin(), 10.0, 2.0);
    let surface = torus
        .try_into_homogeneous_bspline_surface()
        .ok_or_else(|| "budget torus could not be converted to a homogeneous patch".to_owned())?;
    let (ku, kv) = surface.knot_vectors();
    let domain = SurfaceDomain::new(
        *ku.first()
            .ok_or_else(|| "torus u knots are empty".to_owned())?,
        *ku.last()
            .ok_or_else(|| "torus u knots are empty".to_owned())?,
        *kv.first()
            .ok_or_else(|| "torus v knots are empty".to_owned())?,
        *kv.last()
            .ok_or_else(|| "torus v knots are empty".to_owned())?,
    )
    .map_err(|error| format!("torus SSI domain invalid: {error:?}"))?;
    let patch_a = GeneralSurfacePatch::new(surface.clone(), domain)
        .map_err(|error| format!("torus patch A invalid: {error:?}"))?;
    let matrix = se3_axis_123_matrix();
    let rows = surface
        .control_points()
        .iter()
        .map(|row| {
            row.iter()
                .map(|point| matrix * *point)
                .collect::<Vec<Vector4>>()
        })
        .collect::<Vec<_>>();
    let moved = BsplineSurface::try_new(surface.knot_vectors().clone(), rows)
        .map_err(|error| format!("moved torus patch invalid: {error}"))?;
    let patch_b = GeneralSurfacePatch::new(moved, domain)
        .map_err(|error| format!("torus patch B invalid: {error:?}"))?;
    Ok((patch_a, patch_b))
}

// INVARIANT (WHY): A tight compute budget must halt the torus 3D seam SSI
// and the four-cross-hole scratch loop with one fixed fail-closed error
// variant and leave `ComputeBudget` and every scratch buffer in an identical
// deterministic state after each RAII `BudgetGuard` drop.
// Guarded by `gen/budget_determinism` and `NON_DETERMINISTIC_BUDGET` triage.
/// WHAT: Runs a tight-budget torus seam SSI and a four-cross-hole
/// `ComputeBudget`/`ScratchVec` stress pass, hashing the exact fail-closed
/// error variants, post-guard budget counters, and retained scratch state.
/// WHY: Thread-count-dependent budget accounting or leaking RAII guards would
/// make fail-closed behavior non-reproducible across `RAYON_NUM_THREADS=1` vs
/// `RAYON_NUM_THREADS=4`.
/// ROOT CAUSE: Scratch capacity reuse, `DropGuard` restoration, or unsorted
/// parallel reductions can leak thread-local order into the reported budget
/// state or error code.
/// INVARIANT: Both thread settings produce the identical bit-exact digest of
/// `Err(SsiError::BudgetExceeded)`, `Err(BudgetError::StepsExceeded)`,
/// `Err(BudgetError::DepthExceeded)`, `Err(BudgetError::MemoryExceeded)`,
/// post-guard `depth() == 0`, `used_steps()`/`used_bytes()`, and scratch
/// length/capacity/retained capacity, with no panic and Peak RSS `< 64 MiB`.
/// GENERALIZATION: Applies to every budgeted SSI/Boolean kernel pass under
/// arbitrary `RAYON_NUM_THREADS` settings and repeated deterministic seeds.
fn budget_determinism_probe() -> Result<String, String> {
    let (patch_a, patch_b) = budget_torus_seam_patches()?;
    let tight_ssi = SsiBudget {
        max_subdivision_cells: 8,
        max_depth: 4,
        max_overlap_cells: 16,
        max_boundary_steps: 16,
    };
    let mut ssi_scratch = SsiScratch::new();
    let ssi_code = match intersect_surface_patches_with_budget(
        &patch_a,
        &patch_b,
        1.0e-4,
        tight_ssi,
        &mut ssi_scratch,
    ) {
        Err(error) => ssi_error_code(&error).to_owned(),
        Ok(_) => "SSI_OK".to_owned(),
    };
    let ssi_retained = ssi_scratch.retained_capacity();
    let ssi_empty = u64::from(ssi_scratch.is_empty());
    if ssi_code != "SSI_BUDGET_EXCEEDED" {
        return Err(format!(
            "[NON_DETERMINISTIC_BUDGET] torus seam tight budget did not fail closed with BudgetExceeded: {ssi_code}"
        ));
    }

    let mut budget = ComputeBudget::new(32, 12, 3, 4096);
    let mut scratch = ScratchVec::<u64>::new();
    let mut step_code = "OK".to_owned();
    for hole in 0..4_u64 {
        for sample in 0..8_u64 {
            if let Err(error) = budget.charge_step() {
                step_code = budget_error_code(&error).to_owned();
                break;
            }
            if let Err(error) = scratch.try_reserve(4, &mut budget) {
                step_code = budget_error_code(&error).to_owned();
                break;
            }
            scratch.push(hole.wrapping_mul(100).wrapping_add(sample));
        }
        if step_code != "OK" {
            break;
        }
    }
    if step_code != "BUDGET_STEPS_EXCEEDED" {
        return Err(format!(
            "[NON_DETERMINISTIC_BUDGET] cross-hole step budget did not fail closed with StepsExceeded: {step_code}"
        ));
    }

    let depth_code = {
        let nested = |budget: &mut ComputeBudget| -> Result<String, BudgetError> {
            let mut guard0: BudgetGuard<'_> = budget.enter_depth()?;
            let mut guard1: BudgetGuard<'_> = guard0.enter_depth()?;
            let mut guard2: BudgetGuard<'_> = guard1.enter_depth()?;
            let code = match guard2.enter_depth() {
                Err(error) => budget_error_code(&error).to_owned(),
                Ok(guard3) => {
                    drop(guard3);
                    "OK".to_owned()
                }
            };
            drop(guard2);
            Ok(code)
        };
        nested(&mut budget)
            .map_err(|error| format!("[NON_DETERMINISTIC_BUDGET] depth guard: {error:?}"))?
    };
    if depth_code != "BUDGET_DEPTH_EXCEEDED" || budget.depth() != 0 {
        return Err(format!(
            "[NON_DETERMINISTIC_BUDGET] depth guard did not restore depth=0: code={depth_code} depth={}",
            budget.depth()
        ));
    }

    let memory_code = {
        let mut tight = ComputeBudget::new(4, 64, 2, 32);
        let error = tight.charge_bytes(64);
        match error {
            Err(error) => budget_error_code(&error).to_owned(),
            Ok(()) => "OK".to_owned(),
        }
    };
    if memory_code != "BUDGET_MEMORY_EXCEEDED" {
        return Err(format!(
            "[NON_DETERMINISTIC_BUDGET] memory budget did not fail closed: {memory_code}"
        ));
    }

    let mut mix = GEN_SEED ^ 0xb0d6_0000;
    let words = [
        budget.used_steps() as u64,
        budget.used_bytes() as u64,
        budget.depth() as u64,
        scratch.len() as u64,
        scratch.capacity() as u64,
        scratch.as_slice().first().copied().unwrap_or(0),
        scratch.as_slice().last().copied().unwrap_or(0),
        ssi_retained as u64,
        ssi_empty,
        budget.max_steps as u64,
        budget.max_bytes as u64,
    ];
    for word in words {
        mix = mix
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(word.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    }
    let hash = SplitMix64::new(mix).next_u64();
    Ok(format!(
        "SSI={ssi_code} STEP={step_code} DEPTH={depth_code} MEMORY={memory_code} USED_STEPS={} USED_BYTES={} DEPTH_AFTER={} SCRATCH_LEN={} SCRATCH_CAP={} SSI_RETAINED={ssi_retained} HASH={hash:016x}",
        budget.used_steps(),
        budget.used_bytes(),
        budget.depth(),
        scratch.len(),
        scratch.capacity()
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn budget_determinism_child(threads: &str) -> Result<crate::WorkerCaseResult, String> {
    let executable = std::env::current_exe()
        .map_err(|error| format!("[NON_DETERMINISTIC_BUDGET] current_exe failed: {error}"))?;
    let output = Command::new(executable)
        .arg("--case-worker")
        .arg("gen/budget_determinism")
        .env(BUDGET_DETERMINISM_ENV, threads)
        .env("RAYON_NUM_THREADS", threads)
        .env("TRUCK_CRAFT_ISOLATE_RSS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map_err(|error| format!("[NON_DETERMINISTIC_BUDGET] child spawn failed: {error}"))?;
    serde_json::from_slice::<crate::WorkerCaseResult>(&output.stdout)
        .map_err(|error| format!("[NON_DETERMINISTIC_BUDGET] child JSON invalid: {error}"))
}

fn budget_determinism() -> Result<(), String> {
    if let Ok(threads) = std::env::var(BUDGET_DETERMINISM_ENV) {
        let digest = budget_determinism_probe()?;
        crate::check::record_generalization_split(GeneralizationSplit {
            public_pass: 1,
            public_total: 1,
            holdout_pass: 0,
            holdout_total: 0,
            ok: 1,
            fail_closed: 1,
            bug: 0,
            details: vec![GeneralizationCounter {
                name: format!("budget/rayon_{threads}"),
                ok: 1,
                fail_closed: 1,
                bug: 0,
                peak_rss_mb: crate::peak_rss_mb(),
                detail: digest,
            }],
        });
        return Ok(());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let single = budget_determinism_child("1")?;
        let parallel = budget_determinism_child("4")?;
        let detail_of =
            |result: &crate::WorkerCaseResult| -> Result<(String, Option<f64>), String> {
                if result.outcome != crate::Outcome::Pass {
                    return Err(format!(
                        "[NON_DETERMINISTIC_BUDGET] budget child failed: {}",
                        result.detail
                    ));
                }
                let digest = result
                    .generalization
                    .as_ref()
                    .and_then(|split| split.details.first())
                    .map(|counter| counter.detail.clone())
                    .ok_or_else(|| {
                        "[NON_DETERMINISTIC_BUDGET] budget child did not report a digest".to_owned()
                    })?;
                Ok((digest, result.peak_rss_mb))
            };
        let (digest_single, rss_single) = detail_of(&single)?;
        let (digest_parallel, rss_parallel) = detail_of(&parallel)?;
        let peak_rss = match (rss_single, rss_parallel) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        if digest_single != digest_parallel {
            record_minimized_repro(MinimizedRepro {
                parameter: format!(
                    "gen/budget_determinism: RAYON_NUM_THREADS=1 [{digest_single}] vs 4 [{digest_parallel}]"
                ),
                seed: GEN_SEED ^ 0xb0d6,
                signature: "NON_DETERMINISTIC_BUDGET".to_owned(),
                steps: 1,
            });
            return Err(format!(
                "[NON_DETERMINISTIC_BUDGET] [SILENT_WRONG_BOUNDARY] ComputeBudget digest differs between RAYON_NUM_THREADS=1 and 4: 1=[{digest_single}] 4=[{digest_parallel}]"
            ));
        }
        if let Some(peak) = peak_rss
            && peak >= BUDGET_DETERMINISM_RSS_LIMIT_MB
        {
            record_minimized_repro(MinimizedRepro {
                parameter: "gen/budget_determinism: Peak RSS exceeded 64 MiB".to_owned(),
                seed: GEN_SEED ^ 0xb0d6,
                signature: "RAM_BLOAT".to_owned(),
                steps: 1,
            });
            return Err(format!(
                "[RAM_BLOAT] gen/budget_determinism: Peak RSS {peak:.1} MiB >= {BUDGET_DETERMINISM_RSS_LIMIT_MB:.0} MiB"
            ));
        }
        crate::check::record_generalization_split(GeneralizationSplit {
            public_pass: 2,
            public_total: 2,
            holdout_pass: 0,
            holdout_total: 0,
            ok: 2,
            fail_closed: 2,
            bug: 0,
            details: vec![
                GeneralizationCounter {
                    name: "budget/rayon_1".to_owned(),
                    ok: 1,
                    fail_closed: 1,
                    bug: 0,
                    peak_rss_mb: rss_single,
                    detail: digest_single.clone(),
                },
                GeneralizationCounter {
                    name: "budget/rayon_4".to_owned(),
                    ok: 1,
                    fail_closed: 1,
                    bug: 0,
                    peak_rss_mb: rss_parallel,
                    detail: digest_parallel,
                },
            ],
        });
        Ok(())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let digest = budget_determinism_probe()?;
        crate::check::record_generalization_split(GeneralizationSplit {
            public_pass: 1,
            public_total: 1,
            holdout_pass: 0,
            holdout_total: 0,
            ok: 1,
            fail_closed: 1,
            bug: 0,
            details: vec![GeneralizationCounter {
                name: "budget/wasm".to_owned(),
                ok: 1,
                fail_closed: 1,
                bug: 0,
                peak_rss_mb: None,
                detail: digest,
            }],
        });
        Ok(())
    }
}
