//! Generalization torture matrices for the Stage 2 red-team v3 upgrade.
//!
//! The `gen/*` cases deliberately move beyond canonical axis-aligned
//! single-operator smoke tests: periodic seam crossings audited by the
//! independent `trimmed_oracle`, sub-tolerance cuts, chained operators,
//! rotated/scaled metamorphic checks, SplitMix64 public vs holdout sweeps,
//! analytic STEP entity/facet-budget fidelity, `ComputeBudget` determinism,
//! overlap monotonicity, offset topological events, and long-chain drift.

use super::super::check::{
    cuboid, describe_error, record_minimized_repro, record_minimized_repro_if_absent,
    require_watertight_and_si, step_roundtrip_clean, triangle_mesh,
    winding_field_status_with_tolerance,
};
use super::suite_h::planar_face_on_plane;
use super::suite_i::{v011_boolean_tolerance, v011_sphere};
use super::suite_matrix::{HOLDOUT_SEED, SplitMix64, ssi_bilinear_patch, ssi_plane_patch};
use super::suite_stage2::{
    build_helix_wire, circle_profile_wire, cylinder_along, face_center, face_outward_normal,
    indexed_polyhedron, l_shape_solid, mesh_volume_area, rect_wire_xy, rotated_square_wire,
    spline_outline_solid, square_pyramid, unique_shell_edges,
};
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Command, Stdio};

use crate::brep_measure::{
    face_oracle_loop2d, face_oracle_uv_triangles, measure_brep_solid, periodic_domain_of,
};
use crate::check::{boolean_and as and, boolean_difference as difference, boolean_or as or};
use crate::{BenchCase, GeneralizationCounter, GeneralizationSplit, PhaseTimings, Suite};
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
    AnalyticSurfaceKind, BsplineSurface, KnotVector, Matrix4, Plane, Point2 as SsiPoint2, Point3,
    SsiTopology, Torus, Transform, TryIntoHomogeneousBsplineSurface, Vector3, Vector4,
    extract_bilevel_overlap,
};
use truck_craft_geometry::spine::budget::{BudgetError, BudgetGuard, ComputeBudget, ScratchVec};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{
    AuditPolicy, OffsetSide, ShellSide, UnauditedSolid, delete_faces, draft_faces,
    drill_hole_to_next_face, extrude_up_to_face, move_faces, offset_solid, shell_solid_closed_void,
    shell_solid_with_side, thicken_surface,
};
use truck_craft_topology::shell::ShellCondition;
use truck_craft_verify::trimmed_oracle::{
    Bezier2D, Containment2D, Loop2D, PeriodicDomain, Point2, audit_periodic_winding,
    audit_trim_mesh_agreement, detect_pcurve_self_intersection, periodic_point_containment,
};
use truck_craft_verify::{
    FailureTriage, MetamorphicTransform, MinimizedRepro, STEINER_MINKOWSKI_RELATIVE_TOLERANCE,
    SurfaceFamilyCounts, VolumeOperation, audit_analytic_surface_preservation,
    audit_operation_volume_sign, audit_prismatoid_volume, audit_steiner_minkowski_volume,
    audit_step_analytic_entities, audit_step_independent_orientation, generalized_winding_number,
    over_faceted_signature, self_intersection_count, topo_audit, topo_audit_with_geometry,
    twisted_prismatoid_volume, weld_triangle_mesh,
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
            "Analytic STEP entity fidelity, C1c EDGE_LOOP periodic STEP checks and strict B-Rep facet budgets for shafts, pulleys, balls, cone, sphere and torus",
            step_fidelity_and_facet_guard
        ),
        gen_case!(
            "budget_determinism",
            "ComputeBudget fail-closed determinism across RAYON_NUM_THREADS=1 vs 4 on torus seam and cross-holes SSI",
            budget_determinism
        ),
        gen_case!(
            "overlap_monotonicity_oracle",
            "Bilevel SSI overlap monotonicity O(1e-5) subset O(1e-3) over multi_island, grazing_strip and saddle_tangent scenarios",
            overlap_monotonicity_oracle
        ),
        gen_case!(
            "offset_topological_events",
            "Offset and shell topological events: vanished face, two-hole merge, thin-waist pinch and concave-corner collapse contracts",
            offset_topological_events
        ),
        gen_case!(
            "y_bore_classification_audit",
            "Representative y-bore block/cylinder intersections on X/Y/Z canonical axes plus SplitMix64 SE(3) with SI exact 0, pure Antipodal GWN, audit_and_seal and analytic volume within 1e-4",
            y_bore_classification_audit
        ),
        gen_case!(
            "topological_events_contract",
            "Four draft/shell/offset topological events (top face drafted away, L/T arms closing, opposite walls meeting, cone 6 holes then draft) without short-circuiting",
            topological_events_contract
        ),
        gen_case!(
            "surface_pair_semantics_matrix",
            "6x6 surface-pair semantics matrix (H1..H6 x offset/shell/thicken/chamfer/fillet/draft) with Steiner Minkowski volume and analytic surface-type preservation oracles",
            surface_pair_semantics_matrix
        ),
        gen_case!(
            "long_chain_drift",
            "12-step chained Boolean/fillet/chamfer/direct-edit drift with set-algebra identities, SI exact 0, edge-face deviation and Peak RSS bounds",
            long_chain_drift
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
const NON_SILENT_SIGNATURES: [&str; 13] = [
    "SILENT_WRONG_BOUNDARY",
    "SEMANTIC_OFFSET_MISMATCH",
    "SURFACE_TYPE_DOWNGRADE",
    "NON_GENERAL_HARDCODE",
    "STEP_ENTITY_LOSS",
    "RAM_BLOAT",
    "OVER_FACETED",
    "STEP_INVERTED",
    "TOPO_GENUS_MISMATCH",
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
    let mut loft_ms = 0.0_f64;
    let mut drill_ms = 0.0_f64;
    let mut fillet_ms = 0.0_f64;
    let outcome = (|| -> Result<(), String> {
        for degrees in [15.0_f64, 30.0, 45.0, 60.0] {
            let label = format!("chain B twisted loft {degrees} deg");
            let twist = degrees.to_radians();
            let loft_started = std::time::Instant::now();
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
            loft_ms += loft_started.elapsed().as_secs_f64() * 1000.0;
            trace.push(format!("twist{degrees}deg:ok"));
            if (degrees - 45.0).abs() < 1.0e-6 {
                let (before, _) = (volume, 0.0);
                let drill_started = std::time::Instant::now();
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
                drill_ms += drill_started.elapsed().as_secs_f64() * 1000.0;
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
                    (front.point().z - 0.0).abs() < 1.0e-3
                        && (back.point().z - height).abs() < 1.0e-3
                });
                let edge = side_edge
                    .ok_or_else(|| fail_closed(&label, "side edge for fillet not found"))?;
                let fillet_started = std::time::Instant::now();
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
                        fillet_ms += fillet_started.elapsed().as_secs_f64() * 1000.0;
                        trace.push("fillet+step:ok".to_owned());
                    }
                    Err(error) => {
                        return Err(fail_closed(&label, format!("fillet refused: {error}")));
                    }
                }
            }
        }
        Ok(())
    })();
    let timing_detail =
        format!("timings(loft_ms={loft_ms:.1}, drill_ms={drill_ms:.1}, fillet_ms={fillet_ms:.1})");
    trace.push(timing_detail.clone());
    match outcome {
        Ok(()) => Ok(()),
        Err(error) => Err(format!("{error}; {timing_detail}")),
    }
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

const ACID_CHAIN_ENV: &str = "TRUCK_CRAFT_ACID_CHAIN";
const ACID_CHAIN_TIMEOUT_SECS: u64 = 30;

const ACID_CHAINS: [(&str, &str, AcidChain); 5] = [
    (
        "a",
        "chain A fillet->fillet->shell",
        chain_a_fillet_fillet_shell,
    ),
    (
        "b",
        "chain B twisted loft->boolean->fillet",
        chain_b_twisted_loft_boolean_fillet,
    ),
    (
        "c",
        "chain C spline->draft->shell",
        chain_c_spline_draft_shell,
    ),
    (
        "d",
        "chain D helix sweep->boolean->closed void",
        chain_d_helix_sweep_difference_void,
    ),
    (
        "e",
        "chain E 5 holes->delete+move->fillet->STEP",
        chain_e_five_holes_direct_edit_fillet_step,
    ),
];

fn classify_acid_chain(
    label: &str,
    outcome: Result<(), String>,
    trace: &[String],
    chain_ms: f64,
) -> (u32, u32, u32, String, Option<String>) {
    let reached = if trace.is_empty() {
        "none".to_owned()
    } else {
        trace.join(", ")
    };
    match outcome {
        Ok(()) => (
            1,
            0,
            0,
            format!("Ok stages=[{reached}]; chain_ms={chain_ms:.1}"),
            None,
        ),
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
                let detail = format!(
                    "{kind}[{code}] stopped_after=[{reached}] error={error}; chain_ms={chain_ms:.1}"
                );
                (0, 0, 1, detail.clone(), Some(format!("{label}: {detail}")))
            } else {
                let detail = format!(
                    "FAIL_CLOSED stopped_after=[{reached}] error={error}; chain_ms={chain_ms:.1}"
                );
                (0, 1, 0, detail, None)
            }
        }
    }
}

fn run_acid_chain_worker(key: &str) -> Result<(), String> {
    let Some((_, label, chain)) = ACID_CHAINS
        .iter()
        .find(|(candidate, _, _)| *candidate == key)
    else {
        return Err(format!("unknown acid chain key {key}"));
    };
    let mut trace = Vec::new();
    let chain_started = std::time::Instant::now();
    let outcome = chain(&mut trace);
    let chain_ms = chain_started.elapsed().as_secs_f64() * 1000.0;
    let (ok, fail_closed, bug, detail, bug_message) =
        classify_acid_chain(label, outcome, &trace, chain_ms);
    let peak_rss_mb = crate::peak_rss_mb();
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok,
        public_total: 1,
        holdout_pass: 0,
        holdout_total: 0,
        ok,
        fail_closed,
        bug,
        details: vec![GeneralizationCounter {
            name: (*label).to_owned(),
            ok,
            fail_closed,
            bug,
            peak_rss_mb,
            detail: detail.clone(),
        }],
    });
    if bug > 0 {
        Err(bug_message.unwrap_or(detail))
    } else if fail_closed > 0 {
        Err(detail)
    } else {
        Ok(())
    }
}

#[cfg(target_arch = "wasm32")]
fn acid_evaluation_sync(label: &str, chain: AcidChain) -> AcidChainChildResult {
    let mut trace = Vec::new();
    let chain_started = std::time::Instant::now();
    let outcome = chain(&mut trace);
    let chain_ms = chain_started.elapsed().as_secs_f64() * 1000.0;
    let (ok, fail_closed, bug, detail, _) = classify_acid_chain(label, outcome, &trace, chain_ms);
    AcidChainChildResult {
        ok,
        fail_closed,
        bug,
        detail,
        phase_ms: None,
        peak_rss_mb: None,
    }
}

#[derive(Clone, Debug)]
struct AcidChainChildResult {
    ok: u32,
    fail_closed: u32,
    bug: u32,
    detail: String,
    phase_ms: Option<PhaseTimings>,
    peak_rss_mb: Option<f64>,
}

impl AcidChainChildResult {
    fn bug(detail: String) -> Self {
        Self {
            ok: 0,
            fail_closed: 0,
            bug: 1,
            detail,
            phase_ms: None,
            peak_rss_mb: None,
        }
    }
}

fn format_acid_phase_ms(phase: Option<&PhaseTimings>) -> String {
    let Some(phase) = phase else {
        return "phase_ms=unavailable".to_owned();
    };
    let value = |slot: Option<f64>| {
        slot.map_or_else(
            || "n/a".to_owned(),
            |milliseconds| format!("{milliseconds:.1}"),
        )
    };
    format!(
        "phase_ms=[build={},boolean={},step_rt={},tess={},gwn={}]",
        value(phase.build_ms),
        value(phase.boolean_ms),
        value(phase.step_rt_ms),
        value(phase.tess_ms),
        value(phase.gwn_ms)
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn acid_child_from_worker(label: &str, result: crate::WorkerCaseResult) -> AcidChainChildResult {
    let phase_ms = result.phase_ms;
    let peak_rss_mb = result.peak_rss_mb;
    let Some(split) = result.generalization else {
        return AcidChainChildResult::bug(format!(
            "[SILENT_WRONG_BOUNDARY] acid chain {label} worker returned no split: {}",
            result.detail
        ));
    };
    let Some(counter) = split.details.into_iter().next() else {
        return AcidChainChildResult::bug(format!(
            "[SILENT_WRONG_BOUNDARY] acid chain {label} worker returned no chain detail: {}",
            result.detail
        ));
    };
    AcidChainChildResult {
        ok: counter.ok,
        fail_closed: counter.fail_closed,
        bug: counter.bug,
        detail: counter.detail,
        phase_ms,
        peak_rss_mb,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_acid_chain_child_process(key: &str, label: &str) -> AcidChainChildResult {
    let executable = match std::env::current_exe() {
        Ok(path) => path,
        Err(error) => {
            return AcidChainChildResult::bug(format!(
                "[SILENT_WRONG_BOUNDARY] acid chain {label} could not resolve executable: {error}"
            ));
        }
    };
    // INVARIANT (WHY): Five chain workers run concurrently under the outer
    // 30s case watchdog, so their inner Rayon pools must stay within the
    // machine core count; Chain B receives the largest share because its
    // twisted-loft fillet dominates runtime.
    // Guarded by `gen/operator_chaining_acid` and `RAM_BLOAT`.
    let cores = std::thread::available_parallelism().map_or(1, |value| value.get());
    let (chain_b_threads, other_threads) = if cores >= 12 {
        (4usize, 2usize)
    } else if cores >= 8 {
        (3usize, 1usize)
    } else {
        (1usize, 1usize)
    };
    let threads = if key == "b" {
        chain_b_threads
    } else {
        other_threads
    };
    let mut command = Command::new(executable);
    command
        .arg("--case-worker")
        .arg("gen/operator_chaining_acid")
        .env(ACID_CHAIN_ENV, key)
        .env("RAYON_NUM_THREADS", threads.to_string())
        .env("TRUCK_CRAFT_ISOLATE_RSS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            return AcidChainChildResult::bug(format!(
                "[SILENT_WRONG_BOUNDARY] acid chain {label} spawn failed: {error}"
            ));
        }
    };
    let started = std::time::Instant::now();
    let deadline = started + std::time::Duration::from_secs(ACID_CHAIN_TIMEOUT_SECS);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Ok(None) => {
                let elapsed = started.elapsed();
                let peak_rss_mb = crate::process_peak_rss_mb(child.id());
                let _ = child.kill();
                let _ = child.wait();
                let peak_detail = peak_rss_mb.map_or_else(
                    || "PeakWorkingSet64=unavailable".to_owned(),
                    |value| format!("PeakWorkingSet64={value:.1} MiB"),
                );
                return AcidChainChildResult {
                    ok: 0,
                    fail_closed: 0,
                    bug: 1,
                    detail: format!(
                        "[TIMEOUT_BLOWUP] acid chain {label} exceeded {ACID_CHAIN_TIMEOUT_SECS}.0s timeout: killed after {:.1}s; {peak_detail}",
                        elapsed.as_secs_f64()
                    ),
                    phase_ms: None,
                    peak_rss_mb,
                };
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return AcidChainChildResult::bug(format!(
                    "[SILENT_WRONG_BOUNDARY] acid chain {label} wait failed: {error}"
                ));
            }
        }
    }
    match child.wait_with_output() {
        Ok(output) => match serde_json::from_slice::<crate::WorkerCaseResult>(&output.stdout) {
            Ok(result) => acid_child_from_worker(label, result),
            Err(error) => AcidChainChildResult::bug(format!(
                "[SILENT_WRONG_BOUNDARY] acid chain {label} returned invalid JSON: {error}"
            )),
        },
        Err(error) => AcidChainChildResult::bug(format!(
            "[SILENT_WRONG_BOUNDARY] acid chain {label} output collection failed: {error}"
        )),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_acid_chains_isolated() -> Vec<AcidChainChildResult> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = ACID_CHAINS
            .iter()
            .map(|&(key, label, _)| scope.spawn(move || run_acid_chain_child_process(key, label)))
            .collect();
        handles
            .into_iter()
            .zip(ACID_CHAINS.iter())
            .map(|(handle, &(_, label, _))| match handle.join() {
                Ok(result) => result,
                Err(_) => AcidChainChildResult::bug(format!(
                    "[SILENT_WRONG_BOUNDARY] acid chain {label} child thread panicked"
                )),
            })
            .collect()
    })
}

fn operator_chaining_acid_inner() -> Result<(), String> {
    if let Ok(key) = std::env::var(ACID_CHAIN_ENV) {
        return run_acid_chain_worker(&key);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let children = run_acid_chains_isolated();
    #[cfg(target_arch = "wasm32")]
    let children: Vec<AcidChainChildResult> = ACID_CHAINS
        .iter()
        .map(|&(_, label, chain)| acid_evaluation_sync(label, chain))
        .collect();
    let mut details = Vec::new();
    let mut bugs = Vec::new();
    let mut fail_closed = Vec::new();
    let mut ok_count = 0u32;
    let mut fc_count = 0u32;
    let mut bug_count = 0u32;
    for (&(_key, label, _), child) in ACID_CHAINS.iter().zip(children) {
        let phase_detail = format_acid_phase_ms(child.phase_ms.as_ref());
        let mut detail = format!("{}; {phase_detail}", child.detail);
        let mut ok = child.ok;
        let mut child_fail_closed = child.fail_closed;
        let mut child_bug = child.bug;
        if let Some(peak) = child.peak_rss_mb {
            if peak.is_finite() && peak > crate::RAM_BLOAT_THRESHOLD_MB {
                detail = format!(
                    "[RAM_BLOAT] {label}: PeakWorkingSet64 {peak:.1} MiB > {:.0} MiB; {detail}",
                    crate::RAM_BLOAT_THRESHOLD_MB
                );
                ok = 0;
                child_fail_closed = 0;
                child_bug = 1;
            }
            if peak.is_finite() {
                detail = format!("{detail}; PeakWorkingSet64={peak:.1} MiB");
            }
        }
        ok_count += ok;
        fc_count += child_fail_closed;
        bug_count += child_bug;
        if child_bug > 0 {
            bugs.push(format!("{label}: {detail}"));
        }
        if child_fail_closed > 0 {
            fail_closed.push(format!("{label}: {detail}"));
        }
        details.push(GeneralizationCounter {
            name: (*label).to_owned(),
            ok,
            fail_closed: child_fail_closed,
            bug: child_bug,
            peak_rss_mb: child.peak_rss_mb,
            detail,
        });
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
    // INVARIANT (WHY): `expected` wraps to the minimum-twist branch, so the
    // probe must request `LoftSeamAlignment::MinTwist` instead of the default
    // `PreserveOrder`.
    let solid = match loft_sections(
        &[
            LoftSection::Wire(rotated_square_wire(side, 0.0, 0.0)),
            LoftSection::Wire(rotated_square_wire(side, height, twist)),
        ],
        LoftOptions {
            seam_alignment: LoftSeamAlignment::MinTwist,
            ..LoftOptions::default()
        },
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
    // INVARIANT (WHY): The `45 deg` prismatoid oracle is the minimum-twist
    // branch after L1, so the precision probe must request `MinTwist` rather
    // than relying on the `PreserveOrder` default.
    let solid = loft_sections(
        &[
            LoftSection::Wire(rotated_square_wire(side, 0.0, 0.0)),
            LoftSection::Wire(rotated_square_wire(side, height, twist)),
        ],
        LoftOptions {
            seam_alignment: LoftSeamAlignment::MinTwist,
            ..LoftOptions::default()
        },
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
    match truck_craft_verify::audit_step_independent_orientation(&step_text) {
        Ok(report) => {
            if !(report.signed_volume.is_finite() && report.signed_volume > 0.0) {
                return Err(silent(
                    label,
                    "STEP entity audit found non-positive orientation",
                ));
            }
        }
        Err(error) if error.is_unsupported() => {}
        Err(error) => {
            return Err(silent(
                label,
                format!("independent STEP audit failed: {error}"),
            ));
        }
    }
    Ok(())
}

// INVARIANT (WHY): Closed 0-boundary spherical and toroidal faces exported
// by C1c must produce analytic `SPHERICAL_SURFACE`/`TOROIDAL_SURFACE` faces
// bounded by `CIRCLE` `EDGE_LOOP` wires with zero `VERTEX_LOOP` entities, zero
// `B_SPLINE_SURFACE_WITH_KNOTS` downgrade, positive signed volume matching the
// analytic volume within `1e-4`, and a closed-manifold `topo_audit` genus.
// Guarded by `gen/step_fidelity_and_facet_guard` C1c STEP checks.
/// WHAT: Exports one closed periodic solid to STEP and verifies the C1c
/// periodic-seam contract: analytic entity plus `CIRCLE`/`EDGE_LOOP` presence,
/// zero `VERTEX_LOOP` and B-spline downgrade, independent orientation volume
/// accuracy within `1e-4`, and reloaded `topo_audit` genus parity.
/// WHY: The STEP writer must split closed periodic analytic faces into
/// `EDGE_LOOP`-bounded analytic patches so ISO-10303 mass integration converges
/// on spheres and tori including the horn-torus regime.
/// ROOT CAUSE: A closed 0-boundary face previously serialized as
/// `FACE_BOUND -> VERTEX_LOOP -> POINT_ON_SURFACE(0,0)`, collapsing the
/// boundary at a pole or pinch point and losing analytic mass accuracy.
/// INVARIANT: Entity/wire violations emit `STEP_ENTITY_LOSS`, independent
/// orientation volume violations emit `STEP_INVERTED`, and genus/topology
/// violations emit `TOPO_GENUS_MISMATCH`; independent-parser coverage gaps are
/// recorded honestly as clean fail-closed refusals.
/// GENERALIZATION: Covers sphere, ring torus, and horn torus 0-boundary
/// carriers with their analytic volumes and expected closed genus.
fn check_c1c_periodic_step(
    label: &str,
    solid: &Solid,
    surface_entity: &str,
    expected_volume: f64,
    expected_genus: i32,
) -> Result<(), String> {
    let safe_name = label.replace([' ', '/', ':'], "_");
    let path = super::suite_g::write_step(&safe_name, solid)
        .map_err(|error| silent(label, format!("STEP export failed: {error}")))?;
    let step_text = std::fs::read_to_string(&path)
        .map_err(|error| silent(label, format!("STEP read failed: {error}")))?;
    let upper = step_text.to_ascii_uppercase();
    let mut violations = Vec::new();
    if let Err(error) =
        audit_step_analytic_entities(&step_text, &[surface_entity, "CIRCLE", "EDGE_LOOP"])
    {
        violations.push(format!("[STEP_ENTITY_LOSS] {label}: {error}"));
    }
    let vertex_loops = upper.matches("VERTEX_LOOP").count();
    if vertex_loops != 0 {
        violations.push(format!(
            "[STEP_ENTITY_LOSS] {label}: STEP emitted {vertex_loops} VERTEX_LOOP entities (expected 0)"
        ));
    }
    let b_spline_knots = upper.matches("B_SPLINE_SURFACE_WITH_KNOTS").count();
    if b_spline_knots != 0 {
        violations.push(format!(
            "[STEP_ENTITY_LOSS] {label}: STEP emitted {b_spline_knots} B_SPLINE_SURFACE_WITH_KNOTS entities (expected 0)"
        ));
    }
    let entity_summary = format!(
        "VERTEX_LOOP={vertex_loops}, B_SPLINE_SURFACE_WITH_KNOTS={b_spline_knots}, EDGE_LOOP present, genus={expected_genus}"
    );
    let anatomy_ok = violations.is_empty();
    match crate::step_load::load_step_bodies_clean(&path) {
        Err(error) => violations.push(format!(
            "[TOPO_GENUS_MISMATCH] {label}: STEP reload failed: {error}"
        )),
        Ok(bodies) if bodies.len() != 1 => violations.push(format!(
            "[TOPO_GENUS_MISMATCH] {label}: STEP reload produced {} bodies, expected 1",
            bodies.len()
        )),
        Ok(bodies) => {
            let reloaded = &bodies[0];
            let topo = topo_audit(reloaded.boundaries(), Some(expected_genus));
            if let Some(message) = topo.failure_message(label) {
                violations.push(message);
            } else if !topo.is_closed_manifold() || topo.genus != Some(expected_genus) {
                violations.push(format!(
                    "[TOPO_GENUS_MISMATCH] {label}: reloaded genus {:?} expected {expected_genus} (closed={})",
                    topo.genus,
                    topo.is_closed_manifold()
                ));
            }
        }
    }
    match audit_step_independent_orientation(&step_text) {
        Ok(report) => {
            let volume_tolerance = 1.0e-4 * expected_volume.abs().max(1.0);
            if !(report.signed_volume.is_finite()
                && report.signed_volume > 0.0
                && (report.signed_volume - expected_volume).abs() <= volume_tolerance)
            {
                violations.push(format!(
                    "[STEP_INVERTED] {label}: STEP orientation is inside-out or independent signed volume {:.12e} does not match analytic {expected_volume:.12e} within 1e-4",
                    report.signed_volume
                ));
            }
        }
        Err(error) if error.is_unsupported() => {
            violations.push(format!(
                "fail-closed: {label}: independent STEP audit unsupported: {error}"
            ));
        }
        Err(error) => {
            violations.push(format!("[STEP_INVERTED] {label}: {error}"));
        }
    }
    if violations.is_empty() {
        Ok(())
    } else if anatomy_ok {
        Err(format!(
            "{label} ({entity_summary}): {}",
            violations.join("; ")
        ))
    } else {
        Err(violations.join("; "))
    }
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

    // C1c closed periodic analytic STEP exports: sphere, ring torus and horn torus.
    let c1c_objects: [(&str, Solid, &str, f64, i32); 3] = [
        (
            "c1c_sphere",
            primitive::sphere(Point3::origin(), 5.0),
            "SPHERICAL_SURFACE",
            4.0 / 3.0 * PI * 5.0_f64.powi(3),
            0,
        ),
        (
            "c1c_ring_torus",
            primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0),
            "TOROIDAL_SURFACE",
            2.0 * PI * PI * 10.0 * 2.0_f64.powi(2),
            1,
        ),
        (
            "c1c_horn_torus",
            primitive::torus(Point3::origin(), Vector3::unit_z(), 3.0, 3.0),
            "TOROIDAL_SURFACE",
            2.0 * PI * PI * 3.0 * 3.0_f64.powi(2),
            1,
        ),
    ];
    let mut c1c_details = Vec::new();
    let mut c1c_bugs = Vec::new();
    let mut c1c_fail_closed = Vec::new();
    let (mut c1c_ok, mut c1c_fc, mut c1c_bug) = (0u32, 0u32, 0u32);
    for (name, solid, entity, volume, genus) in &c1c_objects {
        match check_c1c_periodic_step(&format!("gen {name}"), solid, entity, *volume, *genus) {
            Ok(()) => {
                c1c_ok += 1;
                c1c_details.push(GeneralizationCounter {
                    name: (*name).to_owned(),
                    ok: 1,
                    fail_closed: 0,
                    bug: 0,
                    peak_rss_mb: crate::peak_rss_mb(),
                    detail: format!("Ok STEP {entity} EDGE_LOOP; VERTEX_LOOP=0; B_SPLINE_SURFACE_WITH_KNOTS=0; genus={genus}"),
                });
            }
            Err(message) => {
                let upper = message.to_ascii_uppercase();
                let has_bug_tag = upper.contains("[STEP_ENTITY_LOSS]")
                    || upper.contains("[STEP_INVERTED]")
                    || upper.contains("[TOPO_GENUS_MISMATCH]")
                    || upper.contains("[SILENT_WRONG_BOUNDARY]");
                if !has_bug_tag && message.to_ascii_lowercase().contains("fail-closed") {
                    c1c_fc += 1;
                    c1c_fail_closed.push(format!("{name}: {message}"));
                    c1c_details.push(GeneralizationCounter {
                        name: (*name).to_owned(),
                        ok: 0,
                        fail_closed: 1,
                        bug: 0,
                        peak_rss_mb: crate::peak_rss_mb(),
                        detail: message,
                    });
                } else {
                    c1c_bug += 1;
                    c1c_bugs.push(message.clone());
                    c1c_details.push(GeneralizationCounter {
                        name: (*name).to_owned(),
                        ok: 0,
                        fail_closed: 0,
                        bug: 1,
                        peak_rss_mb: crate::peak_rss_mb(),
                        detail: message,
                    });
                }
            }
        }
    }
    let base_ok = 6u32;
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: base_ok + c1c_ok,
        public_total: base_ok + c1c_ok + c1c_fc + c1c_bug,
        holdout_pass: base_ok + c1c_ok,
        holdout_total: base_ok + c1c_ok + c1c_fc + c1c_bug,
        ok: base_ok + c1c_ok,
        fail_closed: c1c_fc,
        bug: c1c_bug,
        details: c1c_details,
    });
    if !c1c_bugs.is_empty() {
        return Err(c1c_bugs.join("; "));
    }
    if !c1c_fail_closed.is_empty() {
        return Err(format!(
            "UNSUPPORTED/FAIL_CLOSED gen step fidelity C1c periodic STEP: OK={} FAIL_CLOSED={c1c_fc} BUG=0; {}",
            base_ok + c1c_ok,
            c1c_fail_closed.join("; ")
        ));
    }
    Ok(())
}

fn step_fidelity_and_facet_guard() -> Result<(), String> {
    run_with_repro(
        "gen step fidelity and facet guard",
        GEN_SEED ^ 0x66,
        "shaft/pulley/ring/cone/sphere/torus budgets + C1c periodic STEP",
        step_fidelity_and_facet_guard_inner,
    )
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

const OVERLAP_EPS_SMALL: f64 = 1.0e-5;
const OVERLAP_EPS_LARGE: f64 = 1.0e-3;
const OVERLAP_GRID_SIDE: usize = 16;

enum ScenarioOutcome {
    Ok(String),
    FailClosed(String),
    Bug(String),
}

type OverlapScenario = fn(u64) -> ScenarioOutcome;
type OffsetScenario = fn() -> ScenarioOutcome;
type ChainStep = fn(&Solid) -> Result<Solid, String>;

fn scenario_detail(outcome: ScenarioOutcome) -> (u32, u32, u32, String, Option<String>) {
    match outcome {
        ScenarioOutcome::Ok(detail) => (1, 0, 0, detail, None),
        ScenarioOutcome::FailClosed(detail) => (0, 1, 0, format!("FAIL_CLOSED {detail}"), None),
        ScenarioOutcome::Bug(message) => (0, 0, 1, message.clone(), Some(message)),
    }
}

fn overlap_band_patch(offset_islands: bool) -> Result<GeneralSurfacePatch, String> {
    const CONTROLS: usize = 13;
    let degree = 3usize;
    let spans = CONTROLS - degree;
    let mut knots = vec![0.0_f64; degree + 1];
    (1..spans).for_each(|index| knots.push(index as f64 / spans as f64));
    knots.extend(std::iter::repeat_n(1.0_f64, degree + 1));
    let knots = KnotVector::from(knots);
    let rows = (0..CONTROLS)
        .map(|row| {
            (0..CONTROLS)
                .map(|column| {
                    let x = row as f64 / (CONTROLS - 1) as f64;
                    let y = column as f64 / (CONTROLS - 1) as f64;
                    let wave = 0.02 * (TAU * x).sin() * (TAU * y).sin();
                    let gap = if offset_islands {
                        let r1 = ((x - 0.25).powi(2) + (y - 0.25).powi(2)).sqrt();
                        let r2 = ((x - 0.75).powi(2) + (y - 0.75).powi(2)).sqrt();
                        let well = (-(r1 / 0.24).powi(4))
                            .exp()
                            .max((-(r2 / 0.24).powi(4)).exp());
                        OVERLAP_EPS_SMALL * (0.25 + 8.0 * (1.0 - well))
                    } else {
                        0.0
                    };
                    Vector4::new(x, y, wave + gap, 1.0)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let surface = BsplineSurface::try_new((knots.clone(), knots), rows)
        .map_err(|error| format!("overlap band patch invalid: {error}"))?;
    let domain = SurfaceDomain::new(0.0, 1.0, 0.0, 1.0)
        .map_err(|error| format!("overlap band domain invalid: {error:?}"))?;
    GeneralSurfacePatch::new(surface, domain)
        .map_err(|error| format!("overlap band patch rejected: {error:?}"))
}

fn overlap_unit_plane() -> Result<GeneralSurfacePatch, String> {
    let domain = SurfaceDomain::new(0.0, 1.0, 0.0, 1.0)
        .map_err(|error| format!("overlap plane domain invalid: {error:?}"))?;
    ssi_plane_patch([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], domain)
}

fn overlap_point_in_loop(point: SsiPoint2, polygon: &[SsiPoint2]) -> bool {
    if polygon.len() < 3 {
        return false;
    }
    let mut inside = false;
    for index in 0..polygon.len() {
        let start = polygon[index];
        let end = polygon[(index + 1) % polygon.len()];
        if (start.y > point.y) != (end.y > point.y) {
            let crossing = start.x + (point.y - start.y) * (end.x - start.x) / (end.y - start.y);
            if point.x < crossing {
                inside = !inside;
            }
        }
    }
    inside
}

fn overlap_cells_from_topology(
    topology: Option<SsiTopology>,
) -> Result<(usize, Vec<bool>), String> {
    let empty = vec![false; OVERLAP_GRID_SIDE * OVERLAP_GRID_SIDE];
    let Some(topology) = topology else {
        return Ok((0, empty));
    };
    let SsiTopology::OverlapRegions {
        boundary_loops,
        same_sense,
    } = topology
    else {
        return Err(format!(
            "overlap extractor returned unexpected topology {topology:?}"
        ));
    };
    if !same_sense {
        return Err("overlap extractor reported same_sense=false for graph surfaces".to_owned());
    }
    let mut polygons = Vec::with_capacity(boundary_loops.len());
    for (index, boundary) in boundary_loops.iter().enumerate() {
        if !boundary.is_closed() {
            return Err(format!("overlap loop {index} is not closed"));
        }
        polygons.push(boundary.uv_a.clone());
    }
    let mut cells = empty;
    for i in 0..OVERLAP_GRID_SIDE {
        for j in 0..OVERLAP_GRID_SIDE {
            let point = SsiPoint2::new(
                (i as f64 + 0.5) / OVERLAP_GRID_SIDE as f64,
                (j as f64 + 0.5) / OVERLAP_GRID_SIDE as f64,
            );
            cells[i * OVERLAP_GRID_SIDE + j] = polygons
                .iter()
                .any(|polygon| overlap_point_in_loop(point, polygon));
        }
    }
    Ok((polygons.len(), cells))
}

// INVARIANT (WHY): Raising an overlap tolerance from eps1 to eps2 must never
// shrink the extracted overlap region; every eps1 member point must remain an
// eps2 member on a deterministic parameter grid.
// Guarded by `gen/overlap_monotonicity_oracle` and `SILENT_WRONG_BOUNDARY`.
/// WHAT: Extracts bilevel SSI overlap regions at `eps1 = 1e-5` and
/// `eps2 = 1e-3` for one scenario, checks loop closure/same-sense and
/// `O_eps1 subset O_eps2` on a 16x16 deterministic `(u, v)` cell grid, and
/// optionally validates a grazing Boolean contact accepted at `eps2`.
/// WHY: An overlap oracle that loses regions between tolerance levels or
/// accepts a touching Boolean with self-intersections/GWN defects is a silent
/// wrong boundary.
/// ROOT CAUSE: Overlap cell confirmation thresholds, boundary-loop stitching,
/// or Boolean contact tolerances can be non-monotone or accept invalid output.
/// INVARIANT: Violations emit `[SILENT_WRONG_BOUNDARY]` with a minimized
/// reproducer; clean extractor/Boolean refusals emit `FailClosed`.
/// GENERALIZATION: Applies to arbitrary graph-surface overlap scenarios across
/// tolerance decades, not one hand-tuned tolerance.
fn overlap_monotonicity_scenario(
    name: &str,
    seed: u64,
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    check_contact_boolean: bool,
) -> ScenarioOutcome {
    let domain = patch_a.domain();
    let mut levels = Vec::new();
    for (tag, eps) in [("1e-5", OVERLAP_EPS_SMALL), ("1e-3", OVERLAP_EPS_LARGE)] {
        let mut scratch = SsiScratch::new();
        let topology = match extract_bilevel_overlap(
            patch_a,
            domain,
            patch_b,
            domain,
            eps,
            SsiBudget::default(),
            &mut scratch,
        ) {
            Ok(topology) => topology,
            Err(error) => {
                return ScenarioOutcome::FailClosed(format!(
                    "{name}: overlap eps={tag} failed closed: {error:?}"
                ));
            }
        };
        let (loops, cells) = match overlap_cells_from_topology(topology) {
            Ok(result) => result,
            Err(detail) => {
                record_minimized_repro(MinimizedRepro {
                    parameter: format!(
                        "overlap_monotonicity_oracle scenario={name} eps={tag} seed={seed:#x}"
                    ),
                    seed,
                    signature: "SILENT_WRONG_BOUNDARY".to_owned(),
                    steps: 1,
                });
                return ScenarioOutcome::Bug(silent(
                    &format!("gen overlap_monotonicity_oracle {name} eps={tag}"),
                    detail,
                ));
            }
        };
        levels.push((tag, loops, cells));
    }
    let (tag1, loops1, cells1) = &levels[0];
    let (tag2, loops2, cells2) = &levels[1];
    for i in 0..OVERLAP_GRID_SIDE {
        for j in 0..OVERLAP_GRID_SIDE {
            let index = i * OVERLAP_GRID_SIDE + j;
            if cells1[index] && !cells2[index] {
                let u = (i as f64 + 0.5) / OVERLAP_GRID_SIDE as f64;
                let v = (j as f64 + 0.5) / OVERLAP_GRID_SIDE as f64;
                record_minimized_repro(MinimizedRepro {
                    parameter: format!(
                        "overlap_monotonicity_oracle scenario={name} uv=({u:.6},{v:.6})"
                    ),
                    seed,
                    signature: "SILENT_WRONG_BOUNDARY".to_owned(),
                    steps: 1,
                });
                return ScenarioOutcome::Bug(silent(
                    &format!("gen overlap_monotonicity_oracle {name}"),
                    format!(
                        "monotonicity O_{tag1} subset O_{tag2} violated at cell ({i},{j}) uv=({u:.6},{v:.6}); loops {loops1} -> {loops2}"
                    ),
                ));
            }
        }
    }
    if check_contact_boolean {
        let left = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let right = cuboid([10.0, 0.0, 0.0], [20.0, 10.0, 10.0]);
        match or(&left, &right, OVERLAP_EPS_LARGE) {
            Err(error) => {
                return ScenarioOutcome::FailClosed(format!(
                    "{name}: grazing Boolean contact refused: {}",
                    describe_error(&error)
                ));
            }
            Ok(touching) => {
                let label = format!("gen overlap_monotonicity_oracle {name} boolean contact");
                if let Err(detail) = validate_solid(&label, &touching, 0.02, None) {
                    record_minimized_repro(MinimizedRepro {
                        parameter: format!(
                            "overlap_monotonicity_oracle scenario={name} boolean_contact"
                        ),
                        seed,
                        signature: "SILENT_WRONG_BOUNDARY".to_owned(),
                        steps: 1,
                    });
                    return ScenarioOutcome::Bug(detail);
                }
            }
        }
    }
    ScenarioOutcome::Ok(format!(
        "Ok O_{tag1} subset O_{tag2}: loops {loops1} -> {loops2}, cells {} -> {}",
        cells1.iter().filter(|c| **c).count(),
        cells2.iter().filter(|c| **c).count()
    ))
}

fn overlap_scenario_multi_island(seed: u64) -> ScenarioOutcome {
    let patch_a = match overlap_band_patch(false) {
        Ok(patch) => patch,
        Err(error) => return ScenarioOutcome::FailClosed(format!("multi_island patch A: {error}")),
    };
    let patch_b = match overlap_band_patch(true) {
        Ok(patch) => patch,
        Err(error) => return ScenarioOutcome::FailClosed(format!("multi_island patch B: {error}")),
    };
    overlap_monotonicity_scenario("multi_island", seed, &patch_a, &patch_b, false)
}

fn overlap_scenario_grazing_strip(seed: u64) -> ScenarioOutcome {
    let patch_a = match overlap_unit_plane() {
        Ok(patch) => patch,
        Err(error) => {
            return ScenarioOutcome::FailClosed(format!("grazing_strip patch A: {error}"));
        }
    };
    let slope = 1.2e-4_f64;
    let patch_b = match ssi_bilinear_patch([
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.0, slope], [1.0, 1.0, slope]],
    ]) {
        Ok(patch) => patch,
        Err(error) => {
            return ScenarioOutcome::FailClosed(format!("grazing_strip patch B: {error}"));
        }
    };
    overlap_monotonicity_scenario("grazing_strip", seed, &patch_a, &patch_b, true)
}

fn overlap_scenario_saddle_tangent(seed: u64) -> ScenarioOutcome {
    let patch_a = match overlap_unit_plane() {
        Ok(patch) => patch,
        Err(error) => {
            return ScenarioOutcome::FailClosed(format!("saddle_tangent patch A: {error}"));
        }
    };
    let c = 1.0e-4_f64;
    let d = 2.0e-6_f64;
    let patch_b = match ssi_bilinear_patch([
        [[0.0, 0.0, 0.25 * c + d], [0.0, 1.0, -0.25 * c + d]],
        [[1.0, 0.0, -0.25 * c + d], [1.0, 1.0, 0.25 * c + d]],
    ]) {
        Ok(patch) => patch,
        Err(error) => {
            return ScenarioOutcome::FailClosed(format!("saddle_tangent patch B: {error}"));
        }
    };
    overlap_monotonicity_scenario("saddle_tangent", seed, &patch_a, &patch_b, false)
}

/// WHAT: Runs the three overlap monotonicity scenarios (`multi_island`,
/// `grazing_strip`, `saddle_tangent`) in an isolated case worker and records
/// per-scenario `Ok / Fail-Closed / Bug` counters and Peak RSS.
/// WHY: Tolerance-monotone overlap extraction is an anti-overfitting contract;
/// a higher tolerance must never drop a previously detected overlap region.
/// ROOT CAUSE: Bilevel overlap cell subdivision and Boolean contact handling
/// can lose confirmed cells or accept self-intersecting touching results.
/// INVARIANT: No `Ok` result may shrink `O_eps1` outside `O_eps2`; violations
/// emit `[SILENT_WRONG_BOUNDARY]` with a minimized reproducer.
/// GENERALIZATION: Covers two-island, linear grazing strip, and bilinear
/// saddle tangency graph-surface pairs over deterministic SplitMix64 seeds.
fn overlap_monotonicity_oracle_inner() -> Result<(), String> {
    let scenarios: [(&str, u64, OverlapScenario); 3] = [
        (
            "multi_island",
            GEN_SEED ^ 0xc101,
            overlap_scenario_multi_island,
        ),
        (
            "grazing_strip",
            GEN_SEED ^ 0xc102,
            overlap_scenario_grazing_strip,
        ),
        (
            "saddle_tangent",
            GEN_SEED ^ 0xc103,
            overlap_scenario_saddle_tangent,
        ),
    ];
    let mut details = Vec::new();
    let mut bugs = Vec::new();
    let mut fail_closed = Vec::new();
    let (mut ok_count, mut fc_count, mut bug_count) = (0u32, 0u32, 0u32);
    for (name, seed, run) in scenarios {
        let (ok, fc, bug, detail, bug_message) = scenario_detail(run(seed));
        ok_count += ok;
        fc_count += fc;
        bug_count += bug;
        if let Some(message) = bug_message {
            bugs.push(message);
        }
        if fc > 0 {
            fail_closed.push(format!("{name}: {detail}"));
        }
        details.push(GeneralizationCounter {
            name: name.to_owned(),
            ok,
            fail_closed: fc,
            bug,
            peak_rss_mb: crate::peak_rss_mb(),
            detail,
        });
    }
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok_count,
        public_total: ok_count + fc_count + bug_count,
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
            "UNSUPPORTED/FAIL_CLOSED gen overlap_monotonicity_oracle: OK={ok_count} FAIL_CLOSED={fc_count} BUG=0; {}",
            fail_closed.join("; ")
        ))
    } else {
        Ok(())
    }
}

/// WHAT: Outer wrapper for `gen/overlap_monotonicity_oracle` with automatic
/// minimized reproducer recording.
/// WHY: A monotonicity violation must be reproducible from a single seed.
/// ROOT CAUSE: Without bounded repro metadata, a tolerance-level overlap loss
/// cannot be minimized for the builder.
/// INVARIANT: Any `[SILENT_WRONG_BOUNDARY]` failure records a minimized repro
/// with the deterministic scenario seed.
/// GENERALIZATION: Applies to all three overlap scenarios and future tolerance
/// pairs.
fn overlap_monotonicity_oracle() -> Result<(), String> {
    run_with_repro(
        "gen overlap_monotonicity_oracle",
        GEN_SEED ^ 0xc100,
        "multi_island/grazing_strip/saddle_tangent O(1e-5) subset O(1e-3)",
        overlap_monotonicity_oracle_inner,
    )
}

// INVARIANT (WHY): Any offset or shell operation that accepts a topology
// event must still produce a closed geometrically consistent solid with exact
// zero self-intersections, clean pure Antipodal GWN, positive measures, and a
// closed-manifold `topo_audit` genus parity.
// Guarded by `gen/offset_topological_events` and `SILENT_WRONG_BOUNDARY`.
fn validate_offset_event_solid(label: &str, solid: &Solid) -> Result<String, String> {
    if solid.boundaries().is_empty()
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(silent(
            label,
            "offset event accepted result without closed shells",
        ));
    }
    if !solid.is_geometric_consistent() {
        return Err(silent(
            label,
            "offset event solid is not geometrically consistent",
        ));
    }
    require_watertight_and_si(label, solid, 0.05).map_err(|error| silent(label, error))?;
    let mesh = triangle_mesh(solid, 0.05);
    let welded = weld_triangle_mesh(&mesh, 0.05 * 0.05);
    let intersections = self_intersection_count(&welded, 0.05);
    if intersections != 0 {
        return Err(silent(
            label,
            format!("SI_EXACT={intersections} != 0 after offset event"),
        ));
    }
    let (gwn_clean, signature) = winding_field_status_with_tolerance(solid, 0.05);
    if !gwn_clean {
        return Err(silent(
            label,
            format!("exact Antipodal GWN not clean/pure: {signature:?}"),
        ));
    }
    let topo = topo_audit(solid.boundaries(), None);
    if topo.euler_characteristic.rem_euclid(2) != 0
        || !topo.is_closed_manifold()
        || topo.genus.is_none()
        || topo.genus_mismatch
    {
        return Err(silent(
            label,
            format!(
                "topo_audit genus parity failed: closed={} genus={:?} chi={} open={} non_manifold={} orientation={} broken={} singular={}",
                topo.is_closed_manifold(),
                topo.genus,
                topo.euler_characteristic,
                topo.open_edges,
                topo.non_manifold_edges,
                topo.orientation_conflicts,
                topo.broken_wires,
                topo.singular_vertices
            ),
        ));
    }
    let (volume, area) = mesh_volume_area(solid, 0.05).map_err(|error| silent(label, error))?;
    if !(volume.is_finite() && volume > 0.0 && area.is_finite() && area > 0.0) {
        return Err(silent(
            label,
            format!("non-positive measures volume={volume:.9} area={area:.9}"),
        ));
    }
    Ok(format!(
        "Ok shells={} genus={:?} volume={volume:.6}",
        solid.boundaries().len(),
        topo.genus
    ))
}

fn offset_event_contract(label: &str, result: Result<Solid, String>) -> ScenarioOutcome {
    match result {
        Err(error) => ScenarioOutcome::FailClosed(format!("{label}: {error}")),
        Ok(solid) => match validate_offset_event_solid(label, &solid) {
            Ok(detail) => ScenarioOutcome::Ok(detail),
            Err(message) => ScenarioOutcome::Bug(message),
        },
    }
}

fn offset_scenario_event_1() -> ScenarioOutcome {
    let label = "gen offset event_1_vanished_face";
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let top = match planar_face_on_plane(&block, label, 2, 6.0) {
        Ok(face) => face,
        Err(error) => return ScenarioOutcome::FailClosed(format!("{label}: {error}")),
    };
    let result = shell_solid_with_side(&block, &[top], 4.0, ShellSide::Inward)
        .map_err(|error| format!("shell_solid_with_side vanished-face: {error}"));
    offset_event_contract(label, result)
}

fn offset_scenario_event_2() -> ScenarioOutcome {
    let label = "gen offset event_2_two_holes_merge";
    let mut plate = cuboid([0.0, 0.0, 0.0], [30.0, 20.0, 4.0]);
    for center_x in [10.0_f64, 20.0] {
        let hole = cylinder_along(
            Point3::new(center_x, 10.0, -1.0),
            Vector3::unit_z(),
            2.0,
            6.0,
        );
        plate = match difference(&plate, &hole, 0.05) {
            Ok(solid) => solid,
            Err(error) => {
                return ScenarioOutcome::FailClosed(format!(
                    "{label}: hole drill refused: {}",
                    describe_error(&error)
                ));
            }
        };
    }
    let result = offset_solid(&plate, -3.2).map_err(|error| format!("offset_solid: {error}"));
    offset_event_contract(label, result)
}

fn offset_scenario_event_3() -> ScenarioOutcome {
    let label = "gen offset event_3_thin_waist_pinch";
    let left = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let right = cuboid([14.0, 0.0, 0.0], [24.0, 10.0, 10.0]);
    let waist = cuboid([9.0, 4.0, 4.0], [15.0, 6.0, 6.0]);
    let joined = match or(&left, &waist, 0.05) {
        Ok(solid) => solid,
        Err(error) => {
            return ScenarioOutcome::FailClosed(format!(
                "{label}: waist union refused: {}",
                describe_error(&error)
            ));
        }
    };
    let dumbbell = match or(&joined, &right, 0.05) {
        Ok(solid) => solid,
        Err(error) => {
            return ScenarioOutcome::FailClosed(format!(
                "{label}: right union refused: {}",
                describe_error(&error)
            ));
        }
    };
    let result = shell_solid_closed_void(&dumbbell, 1.5)
        .map_err(|error| format!("shell_solid_closed_void pinch: {error}"));
    offset_event_contract(label, result)
}

fn offset_scenario_event_4() -> ScenarioOutcome {
    let label = "gen offset event_4_concave_corner_collapse";
    let lshape = l_shape_solid();
    let top = match planar_face_on_plane(&lshape, label, 2, 10.0) {
        Ok(face) => face,
        Err(error) => return ScenarioOutcome::FailClosed(format!("{label}: {error}")),
    };
    let result = shell_solid_with_side(&lshape, &[top], 4.9, ShellSide::Inward)
        .map_err(|error| format!("shell_solid_with_side concave collapse: {error}"));
    offset_event_contract(label, result)
}

// INVARIANT (WHY): All four offset/shell topological events must be attempted
// without short-circuiting and classified separately as accepted `Ok`, clean
// fail-closed refusal, or silent-wrong bug with a minimized reproducer.
// Guarded by `gen/offset_topological_events` and `SILENT_WRONG_BOUNDARY`.
/// WHAT: Runs all four offset/shell topological events (`vanished face`,
/// `two-hole merge`, `thin-waist pinch`, `concave-corner collapse`) without
/// short-circuiting and records per-event `Ok / Fail-Closed / Bug` counters.
/// WHY: A topology event that is accepted must remain a valid solid: zero
/// exact self-intersections, clean pure Antipodal GWN, and closed-manifold
/// `topo_audit` genus parity; a clean kernel refusal is fail-closed rather
/// than a bug.
/// ROOT CAUSE: Vanishing faces, merging holes, pinched waists, and collapsing
/// concave corners can produce invalid shells or self-intersecting meshes if
/// topology updates drift.
/// INVARIANT: Every accepted event output passes SI exact 0, GWN purity, and
/// topo-audit genus parity, else `[SILENT_WRONG_BOUNDARY]` with a minimized
/// reproducer; every clean refusal is counted `FailClosed`.
/// GENERALIZATION: Covers vanished-face, genus-change, shell-splitting, and
/// concave self-intersection events across offset and shell operations.
fn offset_topological_events_inner() -> Result<(), String> {
    let scenarios: [(&str, u64, OffsetScenario); 4] = [
        (
            "event_1_vanished_face",
            GEN_SEED ^ 0xc201,
            offset_scenario_event_1,
        ),
        (
            "event_2_two_holes_merge",
            GEN_SEED ^ 0xc202,
            offset_scenario_event_2,
        ),
        (
            "event_3_thin_waist_pinch",
            GEN_SEED ^ 0xc203,
            offset_scenario_event_3,
        ),
        (
            "event_4_concave_corner_collapse",
            GEN_SEED ^ 0xc204,
            offset_scenario_event_4,
        ),
    ];
    let mut details = Vec::new();
    let mut bugs = Vec::new();
    let mut fail_closed = Vec::new();
    let (mut ok_count, mut fc_count, mut bug_count) = (0u32, 0u32, 0u32);
    for (name, seed, run) in scenarios {
        let (ok, fc, bug, detail, bug_message) = scenario_detail(run());
        ok_count += ok;
        fc_count += fc;
        bug_count += bug;
        if let Some(message) = bug_message {
            record_minimized_repro(MinimizedRepro {
                parameter: format!("offset_topological_events scenario={name}"),
                seed,
                signature: "SILENT_WRONG_BOUNDARY".to_owned(),
                steps: 1,
            });
            bugs.push(message);
        }
        if fc > 0 {
            fail_closed.push(format!("{name}: {detail}"));
        }
        details.push(GeneralizationCounter {
            name: name.to_owned(),
            ok,
            fail_closed: fc,
            bug,
            peak_rss_mb: crate::peak_rss_mb(),
            detail,
        });
    }
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok_count,
        public_total: ok_count + fc_count + bug_count,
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
            "UNSUPPORTED/FAIL_CLOSED gen offset_topological_events: OK={ok_count} FAIL_CLOSED={fc_count} BUG=0; {}",
            fail_closed.join("; ")
        ))
    } else {
        Ok(())
    }
}

/// WHAT: Outer wrapper for `gen/offset_topological_events` with automatic
/// minimized reproducer recording.
/// WHY: Each topology event must fail with a reproducible seed/parameter.
/// ROOT CAUSE: Without event-scoped repro metadata, a collapsed-corner or
/// merged-hole defect cannot be minimized.
/// INVARIANT: Any silent-wrong event records a minimized repro with its
/// deterministic scenario seed.
/// GENERALIZATION: Applies to all four offset/shell topological events.
fn offset_topological_events() -> Result<(), String> {
    run_with_repro(
        "gen offset_topological_events",
        GEN_SEED ^ 0xc200,
        "event_1_vanished_face/event_2_two_holes_merge/event_3_thin_waist_pinch/event_4_concave_corner_collapse",
        offset_topological_events_inner,
    )
}

// INVARIANT (WHY): An accepted `y-bore` result must satisfy strict
// `audit_and_seal`, exact zero self-intersections, clean pure Antipodal GWN,
// and analytic volume error within `1e-4`; any violation is a silent wrong
// boundary rather than `Ok`.
// Guarded by `gen/y_bore_classification_audit` and `SILENT_WRONG_BOUNDARY`.
/// WHAT: Validates an accepted `y-bore` block/cylinder intersection against
/// strict sealing, exact self-intersections, exact Antipodal GWN purity, and
/// the closed-form drilled-block volume at `1e-4`.
/// WHY: The `acid-4/6/10` stage-3 `y-bore` failure class must be locked so a
/// core `Ok` cannot hide a cracked boundary or drifted analytic volume.
/// ROOT CAUSE: Curved block/cylinder intersection classification can drift at
/// near-tangent seams or under rigid rotation, returning an accepted shell
/// with self-intersections, impure winding, or misclassified volume.
/// INVARIANT: Every accepted result passes `UnauditedSolid::audit_and_seal`
/// with `AuditPolicy::strict()`, `SI_EXACT == 0`, clean pure Antipodal GWN,
/// and relative volume error `<= 1e-4`.
/// GENERALIZATION: Applies to arbitrary `y-bore` block/cylinder placements
/// across canonical axes and SE(3) rotations.
fn validate_y_bore_solid(
    label: &str,
    solid: &Solid,
    expected_volume: f64,
) -> Result<String, String> {
    if solid.boundaries().is_empty()
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(silent(
            label,
            "y-bore accepted result without closed shells",
        ));
    }
    if !solid.is_geometric_consistent() {
        return Err(silent(
            label,
            "y-bore solid is not geometrically consistent",
        ));
    }
    let sealed = UnauditedSolid::new(solid.clone())
        .audit_and_seal(&AuditPolicy::strict())
        .map_err(|error| silent(label, format!("audit_and_seal failed: {error}")))?;
    require_watertight_and_si(label, &sealed, 0.05).map_err(|error| silent(label, error))?;
    let mesh = triangle_mesh(&sealed, 0.05);
    let welded = weld_triangle_mesh(&mesh, 0.05 * 0.05);
    let intersections = self_intersection_count(&welded, 0.05);
    if intersections != 0 {
        return Err(silent(
            label,
            format!("SI_EXACT={intersections} != 0 after y-bore"),
        ));
    }
    let (gwn_clean, signature) = winding_field_status_with_tolerance(&sealed, 0.05);
    if !gwn_clean {
        return Err(silent(
            label,
            format!("exact Antipodal GWN not clean/pure: {signature:?}"),
        ));
    }
    let measured = measure_brep_solid(&sealed)
        .ok_or_else(|| silent(label, "analytic B-Rep measure unavailable"))?;
    let relative_error =
        (measured.volume - expected_volume).abs() / expected_volume.abs().max(1.0e-12);
    if !(measured.volume.is_finite() && relative_error <= 1.0e-4) {
        return Err(silent(
            label,
            format!(
                "analytic volume {:.9} vs expected {:.9} rel_err={relative_error:.3e} > 1e-4",
                measured.volume, expected_volume
            ),
        ));
    }
    Ok(format!(
        "Ok SI=0 gwn=pure sealed=true volume={:.6} rel_err={relative_error:.2e}",
        measured.volume
    ))
}

fn y_bore_canonical_block() -> Solid {
    cuboid([0.0, 0.0, 0.0], [40.0, 30.0, 20.0])
}

fn y_bore_cutter(axis: usize) -> (Solid, f64) {
    let radius = 5.0_f64;
    let (origin, direction, length) = match axis {
        0 => (Point3::new(-1.0, 15.0, 10.0), Vector3::unit_x(), 40.0),
        1 => (Point3::new(20.0, -1.0, 10.0), Vector3::unit_y(), 30.0),
        _ => (Point3::new(20.0, 15.0, -1.0), Vector3::unit_z(), 20.0),
    };
    let cutter = cylinder_along(origin, direction, radius, length + 2.0);
    let expected_volume = 40.0 * 30.0 * 20.0 - PI * radius * radius * length;
    (cutter, expected_volume)
}

fn y_bore_scenario(label: &str, axis: usize, matrix: Matrix4) -> ScenarioOutcome {
    let block = y_bore_canonical_block();
    let (cutter, expected_volume) = y_bore_cutter(axis);
    let tolerance = v011_boolean_tolerance(&block, &cutter);
    let transformed_block = transform_solid(&block, matrix);
    let transformed_cutter = transform_solid(&cutter, matrix);
    match difference(&transformed_block, &transformed_cutter, tolerance) {
        Err(error) => ScenarioOutcome::FailClosed(format!("{label}: {}", describe_error(&error))),
        Ok(solid) => match validate_y_bore_solid(label, &solid, expected_volume) {
            Ok(detail) => ScenarioOutcome::Ok(detail),
            Err(message) => ScenarioOutcome::Bug(message),
        },
    }
}

fn y_bore_se3_matrix() -> Matrix4 {
    let mut rng = SplitMix64::new(GEN_SEED ^ 0xd100_0001);
    let rotation = random_rotation_matrix(&mut rng);
    let translation = Vector3::new(
        (rng.unit() - 0.5) * 40.0,
        (rng.unit() - 0.5) * 30.0,
        (rng.unit() - 0.5) * 20.0,
    );
    Matrix4::from_translation(translation) * rotation
}

fn y_bore_scenario_x_axis() -> ScenarioOutcome {
    y_bore_scenario("gen y_bore x_axis", 0, Matrix4::identity())
}

fn y_bore_scenario_y_axis() -> ScenarioOutcome {
    y_bore_scenario("gen y_bore y_axis", 1, Matrix4::identity())
}

fn y_bore_scenario_z_axis() -> ScenarioOutcome {
    y_bore_scenario("gen y_bore z_axis", 2, Matrix4::identity())
}

fn y_bore_scenario_se3() -> ScenarioOutcome {
    y_bore_scenario("gen y_bore se3_splitmix64", 1, y_bore_se3_matrix())
}

type YBoreScenario = fn() -> ScenarioOutcome;

// INVARIANT (WHY): Each `y-bore` probe must be classified separately as
// accepted `Ok`, clean fail-closed `Err`, or silent-wrong `Bug`, and a clean
// refusal must never be counted as `Ok`.
// Guarded by `gen/y_bore_classification_audit` and `SILENT_WRONG_BOUNDARY`.
/// WHAT: Runs representative `y-bore` block/cylinder intersections on the X,
/// Y, Z canonical axes plus one SplitMix64 SE(3) rotation without
/// short-circuiting and records per-scenario `Ok / Fail-Closed / Bug` counts.
/// WHY: The `acid-4/6/10` stage-3 `y-bore` class must be test-driven before
/// the builder changes so a kernel `Ok` cannot silently violate the contract
/// and a clean refusal stays visible as fail-closed.
/// ROOT CAUSE: Curved block/cylinder bore classification can drift near seams,
/// axes, or rotated placements and return an invalid accepted shell.
/// INVARIANT: Accepted results pass strict `audit_and_seal`, `SI_EXACT == 0`,
/// exact Antipodal GWN, and analytic volume error `<= 1e-4`; clean kernel
/// `Err` is `FailClosed`; accepted output violating an invariant records a
/// minimized reproducer and counts as `Bug`.
/// GENERALIZATION: Covers canonical X/Y/Z bores and deterministic SplitMix64
/// SE(3) rotated placements of the same class.
fn y_bore_classification_audit_inner() -> Result<(), String> {
    let scenarios: [(&str, u64, YBoreScenario); 4] = [
        ("x_axis", GEN_SEED ^ 0xd2a1, y_bore_scenario_x_axis),
        ("y_axis", GEN_SEED ^ 0xd2a2, y_bore_scenario_y_axis),
        ("z_axis", GEN_SEED ^ 0xd2a3, y_bore_scenario_z_axis),
        ("se3_splitmix64", GEN_SEED ^ 0xd2a4, y_bore_scenario_se3),
    ];
    let mut details = Vec::new();
    let mut bugs = Vec::new();
    let mut fail_closed = Vec::new();
    let (mut ok_count, mut fc_count, mut bug_count) = (0u32, 0u32, 0u32);
    for (name, seed, run) in scenarios {
        let (ok, fc, bug, detail, bug_message) = scenario_detail(run());
        ok_count += ok;
        fc_count += fc;
        bug_count += bug;
        if let Some(message) = bug_message {
            record_minimized_repro(MinimizedRepro {
                parameter: format!("y_bore_classification_audit scenario={name}"),
                seed,
                signature: "SILENT_WRONG_BOUNDARY".to_owned(),
                steps: 1,
            });
            bugs.push(message);
        }
        if fc > 0 {
            fail_closed.push(format!("{name}: {detail}"));
        }
        details.push(GeneralizationCounter {
            name: format!("y_bore/{name}"),
            ok,
            fail_closed: fc,
            bug,
            peak_rss_mb: crate::peak_rss_mb(),
            detail,
        });
    }
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok_count,
        public_total: ok_count + fc_count + bug_count,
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
            "UNSUPPORTED/FAIL_CLOSED gen y_bore_classification_audit: OK={ok_count} FAIL_CLOSED={fc_count} BUG=0; {}",
            fail_closed.join("; ")
        ))
    } else {
        Ok(())
    }
}

fn y_bore_classification_audit() -> Result<(), String> {
    run_with_repro(
        "gen y_bore_classification_audit",
        GEN_SEED ^ 0xd200,
        "x_axis/y_axis/z_axis/se3_splitmix64 y-bore SI=0 GWN audit_and_seal volume<=1e-4",
        y_bore_classification_audit_inner,
    )
}

// INVARIANT (WHY): Any draft, offset, or shell topological event accepted as
// `Ok` must remain a closed geometrically consistent solid with exact zero
// self-intersections, clean pure Antipodal GWN, positive measures, and a
// closed-manifold `topo_audit` genus parity.
// Guarded by `gen/topological_events_contract` and `SILENT_WRONG_BOUNDARY`.
fn validate_topological_event_solid(label: &str, solid: &Solid) -> Result<String, String> {
    if solid.boundaries().is_empty()
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(silent(
            label,
            "topological event accepted result without closed shells",
        ));
    }
    if !solid.is_geometric_consistent() {
        return Err(silent(
            label,
            "topological event solid is not geometrically consistent",
        ));
    }
    require_watertight_and_si(label, solid, 0.05).map_err(|error| silent(label, error))?;
    let mesh = triangle_mesh(solid, 0.05);
    let welded = weld_triangle_mesh(&mesh, 0.05 * 0.05);
    let intersections = self_intersection_count(&welded, 0.05);
    if intersections != 0 {
        return Err(silent(
            label,
            format!("SI_EXACT={intersections} != 0 after topological event"),
        ));
    }
    let (gwn_clean, signature) = winding_field_status_with_tolerance(solid, 0.05);
    if !gwn_clean {
        return Err(silent(
            label,
            format!("exact Antipodal GWN not clean/pure: {signature:?}"),
        ));
    }
    let topo = topo_audit(solid.boundaries(), None);
    if topo.euler_characteristic.rem_euclid(2) != 0
        || !topo.is_closed_manifold()
        || topo.genus.is_none()
        || topo.genus_mismatch
    {
        return Err(silent(
            label,
            format!(
                "topo_audit genus parity failed: closed={} genus={:?} chi={} open={} non_manifold={} orientation={} broken={} singular={}",
                topo.is_closed_manifold(),
                topo.genus,
                topo.euler_characteristic,
                topo.open_edges,
                topo.non_manifold_edges,
                topo.orientation_conflicts,
                topo.broken_wires,
                topo.singular_vertices
            ),
        ));
    }
    let (volume, area) = mesh_volume_area(solid, 0.05).map_err(|error| silent(label, error))?;
    if !(volume.is_finite() && volume > 0.0 && area.is_finite() && area > 0.0) {
        return Err(silent(
            label,
            format!("non-positive measures volume={volume:.9} area={area:.9}"),
        ));
    }
    Ok(format!(
        "Ok shells={} genus={:?} volume={volume:.6}",
        solid.boundaries().len(),
        topo.genus
    ))
}

fn topology_event_contract(label: &str, result: Result<Solid, String>) -> ScenarioOutcome {
    match result {
        Err(error) => ScenarioOutcome::FailClosed(format!("{label}: {error}")),
        Ok(solid) => match validate_topological_event_solid(label, &solid) {
            Ok(detail) => ScenarioOutcome::Ok(detail),
            Err(message) => ScenarioOutcome::Bug(message),
        },
    }
}

fn topological_scenario_box_top_drafted_away() -> ScenarioOutcome {
    let label = "gen topological_events box_top_drafted_away";
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 6.0]);
    let side_faces: Vec<FaceId> = block
        .face_iter()
        .filter(|face| face_outward_normal(face).is_some_and(|normal| normal.z.abs() < 0.1))
        .map(|face| face.id())
        .collect();
    if side_faces.len() != 4 {
        return ScenarioOutcome::FailClosed(format!(
            "{label}: expected 4 side faces, found {}",
            side_faces.len()
        ));
    }
    let neutral = Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    );
    let angle = (5.0_f64 / 6.0).atan() + 0.02;
    let result = draft_faces(&block, &side_faces, Vector3::unit_z(), neutral, angle)
        .map_err(|error| format!("draft_faces: {error}"));
    topology_event_contract(label, result)
}

fn u_shape_solid() -> Result<Solid, String> {
    let outline = [
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 10.0),
        (12.0, 10.0),
        (12.0, 4.0),
        (8.0, 4.0),
        (8.0, 10.0),
        (0.0, 10.0),
    ];
    let vertices: Vec<Vertex> = outline
        .iter()
        .map(|&(x, y)| builder::vertex(Point3::new(x, y, 0.0)))
        .collect();
    let edges: Vec<Edge> = (0..vertices.len())
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % vertices.len()]))
        .collect();
    let wire: Wire = Wire::from(edges);
    let solid: Solid = profile::solid_from_planar_profile(vec![wire], Vector3::new(0.0, 0.0, 10.0))
        .map_err(|error| format!("u-shape extrusion failed: {error}"))?;
    Ok(solid)
}

fn topological_scenario_arms_close() -> ScenarioOutcome {
    let label = "gen topological_events arms_close";
    let body = match u_shape_solid() {
        Ok(solid) => solid,
        Err(error) => return ScenarioOutcome::FailClosed(format!("{label}: {error}")),
    };
    let slot_faces: Vec<FaceId> = body
        .face_iter()
        .filter(|face| {
            face_outward_normal(face).is_some_and(|normal| normal.x.abs() > 0.9) && {
                let center = face_center(face);
                (center.y - 7.0).abs() < 1.0
                    && ((center.x - 8.0).abs() < 1.0 || (center.x - 12.0).abs() < 1.0)
            }
        })
        .map(|face| face.id())
        .collect();
    if slot_faces.len() != 2 {
        return ScenarioOutcome::FailClosed(format!(
            "{label}: expected 2 slot arm faces, found {}",
            slot_faces.len()
        ));
    }
    let neutral = Plane::new(
        Point3::new(0.0, 0.0, 2.0),
        Point3::new(1.0, 0.0, 2.0),
        Point3::new(0.0, 1.0, 2.0),
    );
    let angle = -(2.0_f64 / 8.0).atan();
    let result = draft_faces(&body, &slot_faces, Vector3::unit_z(), neutral, angle)
        .map_err(|error| format!("draft_faces: {error}"));
    topology_event_contract(label, result)
}

fn topological_scenario_box_walls_meeting() -> ScenarioOutcome {
    let label = "gen topological_events box_walls_meeting";
    let plate = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 2.0]);
    let result = offset_solid(&plate, -1.0).map_err(|error| format!("offset_solid: {error}"));
    topology_event_contract(label, result)
}

fn topological_scenario_cone_6holes_then_draft() -> ScenarioOutcome {
    let label = "gen topological_events cone_6holes_then_draft";
    let cone = primitive::cone(Point3::origin(), Vector3::unit_z(), 60.0, 30.0, 80.0);
    let mut holed = cone;
    for index in 0..6 {
        let angle = TAU * f64::from(index) / 6.0;
        let direction = Vector3::new(angle.cos(), angle.sin(), 0.0);
        let hole = cylinder_along(
            Point3::new(0.0, 0.0, 40.0) + direction * 15.0,
            direction,
            5.0,
            50.0,
        );
        holed = match difference(&holed, &hole, 0.05) {
            Ok(solid) => solid,
            Err(error) => {
                return ScenarioOutcome::FailClosed(format!(
                    "{label}: radial hole {index} refused: {}",
                    describe_error(&error)
                ));
            }
        };
    }
    let conical_faces: Vec<FaceId> = holed
        .face_iter()
        .filter(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Conical(_))
            )
        })
        .map(|face| face.id())
        .collect();
    if conical_faces.is_empty() {
        return ScenarioOutcome::FailClosed(format!("{label}: no conical face after 6 holes"));
    }
    let neutral = Plane::new(
        Point3::new(0.0, 0.0, 40.0),
        Point3::new(1.0, 0.0, 40.0),
        Point3::new(0.0, 1.0, 40.0),
    );
    let result = draft_faces(
        &holed,
        &conical_faces,
        Vector3::unit_z(),
        neutral,
        3.0_f64.to_radians(),
    )
    .map_err(|error| format!("draft_faces: {error}"));
    topology_event_contract(label, result)
}

type TopologyEventScenario = fn() -> ScenarioOutcome;

// INVARIANT (WHY): All four draft/offset/shell topological events must be
// attempted without short-circuiting and classified separately as accepted
// `Ok`, clean fail-closed refusal, or silent-wrong bug with a minimized
// reproducer; a clean refusal must never count as `Ok`.
// Guarded by `gen/topological_events_contract` and `SILENT_WRONG_BOUNDARY`.
/// WHAT: Runs four topological events (`box_top_drafted_away`, `arms_close`,
/// `box_walls_meeting`, `cone_6holes_then_draft`) without short-circuiting
/// and records per-event `Ok / Fail-Closed / Bug` counters.
/// WHY: Draft, offset, and shell topology collapses must stay test-driven so
/// the builder cannot silently accept an invalid shell or mask a refusal as
/// success.
/// ROOT CAUSE: Drafting side faces until a cap vanishes, closing two L/T arms,
/// offsetting opposite walls together, or drafting a hole-studded cone can
/// leave degenerate, open, or self-intersecting topology.
/// INVARIANT: Every `Ok` event passes `SI_EXACT == 0`, exact Antipodal GWN,
/// and `topo_audit` closed-manifold genus parity, else records a
/// `[SILENT_WRONG_BOUNDARY]` minimized reproducer; clean `Err` is `FailClosed`.
/// GENERALIZATION: Covers cap collapse, arm contact, opposite-wall meeting,
/// and multi-hole conical drafting topology events.
fn topological_events_contract_inner() -> Result<(), String> {
    let scenarios: [(&str, u64, TopologyEventScenario); 4] = [
        (
            "box_top_drafted_away",
            GEN_SEED ^ 0xd301,
            topological_scenario_box_top_drafted_away,
        ),
        (
            "arms_close",
            GEN_SEED ^ 0xd302,
            topological_scenario_arms_close,
        ),
        (
            "box_walls_meeting",
            GEN_SEED ^ 0xd303,
            topological_scenario_box_walls_meeting,
        ),
        (
            "cone_6holes_then_draft",
            GEN_SEED ^ 0xd304,
            topological_scenario_cone_6holes_then_draft,
        ),
    ];
    let mut details = Vec::new();
    let mut bugs = Vec::new();
    let mut fail_closed = Vec::new();
    let (mut ok_count, mut fc_count, mut bug_count) = (0u32, 0u32, 0u32);
    for (name, seed, run) in scenarios {
        let (ok, fc, bug, detail, bug_message) = scenario_detail(run());
        ok_count += ok;
        fc_count += fc;
        bug_count += bug;
        if let Some(message) = bug_message {
            record_minimized_repro(MinimizedRepro {
                parameter: format!("topological_events_contract scenario={name}"),
                seed,
                signature: "SILENT_WRONG_BOUNDARY".to_owned(),
                steps: 1,
            });
            bugs.push(message);
        }
        if fc > 0 {
            fail_closed.push(format!("{name}: {detail}"));
        }
        details.push(GeneralizationCounter {
            name: name.to_owned(),
            ok,
            fail_closed: fc,
            bug,
            peak_rss_mb: crate::peak_rss_mb(),
            detail,
        });
    }
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok_count,
        public_total: ok_count + fc_count + bug_count,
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
            "UNSUPPORTED/FAIL_CLOSED gen topological_events_contract: OK={ok_count} FAIL_CLOSED={fc_count} BUG=0; {}",
            fail_closed.join("; ")
        ))
    } else {
        Ok(())
    }
}

fn topological_events_contract() -> Result<(), String> {
    run_with_repro(
        "gen topological_events_contract",
        GEN_SEED ^ 0xd300,
        "box_top_drafted_away/arms_close/box_walls_meeting/cone_6holes_then_draft SI=0 GWN topo_audit",
        topological_events_contract_inner,
    )
}

fn long_chain_pick_edge(solid: &Solid, target: Point3, tolerance: f64) -> Result<Edge, String> {
    nearest_edge_to_point(solid, target, tolerance)
        .ok_or_else(|| format!("no edge near {target:?} within {tolerance}"))
}

fn long_chain_fillet(
    solid: &Solid,
    target: Point3,
    tolerance: f64,
    radius: f64,
) -> Result<Solid, String> {
    let edge = long_chain_pick_edge(solid, target, tolerance)?;
    let mut shell = solid
        .boundaries()
        .first()
        .ok_or_else(|| "solid has no boundary shell".to_owned())?
        .clone();
    fillet_edges_with_options(
        &mut shell,
        &[edge],
        &FilletOptions::constant(radius).with_allow_curve_approximation(true),
    )
    .map_err(|error| format!("fillet refused: {error}"))?;
    Solid::try_new(vec![shell]).map_err(|error| format!("filleted solid invalid: {error:?}"))
}

fn long_chain_chamfer(
    solid: &Solid,
    target: Point3,
    tolerance: f64,
    distance: f64,
) -> Result<Solid, String> {
    let edge = long_chain_pick_edge(solid, target, tolerance)?;
    chamfer_edges(solid, &[edge], ChamferSpec::Symmetric(distance))
        .map_err(|error| format!("chamfer refused: {error}"))
}

fn long_chain_move_planar_face(
    solid: &Solid,
    axis: usize,
    normal_sign: f64,
    coordinate: f64,
    delta: Vector3,
) -> Result<Solid, String> {
    let face = solid
        .face_iter()
        .find(|face| {
            let Some(normal) = face_outward_normal(face) else {
                return false;
            };
            let center = face_center(face);
            let (component, position) = match axis {
                0 => (normal.x, center.x),
                1 => (normal.y, center.y),
                _ => (normal.z, center.z),
            };
            component * normal_sign > 0.9 && (position - coordinate).abs() <= 1.0e-3
        })
        .map(Face::id)
        .ok_or_else(|| {
            format!("planar face axis={axis} sign={normal_sign} coordinate={coordinate} not found")
        })?;
    move_faces(solid, &[face], delta).map_err(|error| format!("move_faces failed: {error}"))
}

fn long_chain_step_01(solid: &Solid) -> Result<Solid, String> {
    or(solid, &cuboid([19.0, 2.0, 0.0], [26.0, 10.0, 8.0]), 0.05)
        .map_err(|error| format!("chain boss_x union: {}", describe_error(&error)))
}

fn long_chain_step_02(solid: &Solid) -> Result<Solid, String> {
    difference(solid, &cuboid([-1.0, -1.0, -1.0], [4.0, 4.0, 9.0]), 0.05)
        .map_err(|error| format!("chain notch difference: {}", describe_error(&error)))
}

fn long_chain_step_03(solid: &Solid) -> Result<Solid, String> {
    long_chain_move_planar_face(solid, 0, -1.0, 0.0, Vector3::new(-0.5, 0.0, 0.0))
}

fn long_chain_step_04(solid: &Solid) -> Result<Solid, String> {
    long_chain_move_planar_face(solid, 0, 1.0, 26.0, Vector3::new(0.5, 0.0, 0.0))
}

fn long_chain_step_05(solid: &Solid) -> Result<Solid, String> {
    long_chain_move_planar_face(solid, 1, -1.0, 2.0, Vector3::new(0.0, -0.3, 0.0))
}

fn long_chain_step_06(solid: &Solid) -> Result<Solid, String> {
    long_chain_move_planar_face(solid, 1, 1.0, 10.0, Vector3::new(0.0, 0.3, 0.0))
}

fn long_chain_step_07(solid: &Solid) -> Result<Solid, String> {
    long_chain_move_planar_face(solid, 1, -1.0, 0.0, Vector3::new(0.0, -0.4, 0.0))
}

fn long_chain_step_08(solid: &Solid) -> Result<Solid, String> {
    long_chain_move_planar_face(solid, 1, 1.0, 12.0, Vector3::new(0.0, 0.4, 0.0))
}

fn long_chain_step_09(solid: &Solid) -> Result<Solid, String> {
    long_chain_move_planar_face(solid, 0, -1.0, -0.5, Vector3::new(-0.3, 0.0, 0.0))
}

fn long_chain_step_10(solid: &Solid) -> Result<Solid, String> {
    long_chain_move_planar_face(solid, 0, 1.0, 26.5, Vector3::new(0.3, 0.0, 0.0))
}

fn long_chain_step_11(solid: &Solid) -> Result<Solid, String> {
    long_chain_fillet(solid, Point3::new(26.8, 10.3, 4.0), 0.6, 1.0)
}

fn long_chain_step_12(solid: &Solid) -> Result<Solid, String> {
    long_chain_chamfer(solid, Point3::new(12.0, -0.4, 8.0), 0.6, 0.6)
}

// INVARIANT (WHY): Every accepted long-chain step must keep exact zero
// self-intersections, clean pure Antipodal GWN, closed-manifold topo audit,
// `max_edge_face_deviation <= 1e-3`, and positive volume; set-algebra identities
// must hold within `1e-4` relative error.
// Guarded by `gen/long_chain_drift` and `SILENT_WRONG_BOUNDARY`.
fn long_chain_step_contract(label: &str, solid: &Solid) -> Result<f64, String> {
    if solid.boundaries().is_empty()
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(silent(label, "long-chain step accepted a non-closed shell"));
    }
    if !solid.is_geometric_consistent() {
        return Err(silent(
            label,
            "long-chain step solid is not geometrically consistent",
        ));
    }
    require_watertight_and_si(label, solid, 0.02).map_err(|error| silent(label, error))?;
    let mesh = triangle_mesh(solid, 0.02);
    let welded = weld_triangle_mesh(&mesh, 0.02 * 0.05);
    let intersections = self_intersection_count(&welded, 0.02);
    if intersections != 0 {
        return Err(silent(
            label,
            format!("SI_EXACT={intersections} != 0 after long-chain step"),
        ));
    }
    let (gwn_clean, signature) = winding_field_status_with_tolerance(solid, 0.02);
    if !gwn_clean {
        return Err(silent(
            label,
            format!("exact Antipodal GWN not clean/pure: {signature:?}"),
        ));
    }
    let topo = topo_audit_with_geometry(solid.boundaries(), None, 8);
    if !topo.is_closed_manifold() {
        return Err(silent(
            label,
            format!(
                "topo_audit not closed manifold: open={} non_manifold={} orientation={} broken={} singular={} genus={:?}",
                topo.open_edges,
                topo.non_manifold_edges,
                topo.orientation_conflicts,
                topo.broken_wires,
                topo.singular_vertices,
                topo.genus
            ),
        ));
    }
    let deviation = topo.max_edge_face_deviation.unwrap_or(f64::INFINITY);
    if !(deviation.is_finite() && deviation <= 1.0e-3) {
        return Err(silent(
            label,
            format!("max_edge_face_deviation={deviation:.3e} exceeds 1e-3"),
        ));
    }
    let (volume, area) = mesh_volume_area(solid, 0.02).map_err(|error| silent(label, error))?;
    if !(volume.is_finite() && volume > 0.0 && area.is_finite() && area > 0.0) {
        return Err(silent(
            label,
            format!("non-positive measures volume={volume:.9} area={area:.9}"),
        ));
    }
    Ok(deviation)
}

fn long_chain_set_algebra(solid: &Solid, probe: &Solid) -> Result<(f64, f64), String> {
    let (base_volume, _) = mesh_volume_area(solid, 0.01)
        .map_err(|error| format!("set-algebra base volume failed: {error}"))?;
    let self_union = or(solid, solid, 0.05)
        .map_err(|error| format!("A union A refused: {}", describe_error(&error)))?;
    let (union_volume, _) = mesh_volume_area(&self_union, 0.01)
        .map_err(|error| format!("set-algebra union volume failed: {error}"))?;
    let relative_union = (union_volume - base_volume).abs() / base_volume.abs().max(1.0e-12);
    let outer = difference(solid, probe, 0.05)
        .map_err(|error| format!("A minus B refused: {}", describe_error(&error)))?;
    let inner = and(solid, probe, 0.05)
        .map_err(|error| format!("A intersect B refused: {}", describe_error(&error)))?;
    let recombined = or(&outer, &inner, 0.05).map_err(|error| {
        format!(
            "(A minus B) union (A intersect B) refused: {}",
            describe_error(&error)
        )
    })?;
    let (recombined_volume, _) = mesh_volume_area(&recombined, 0.01)
        .map_err(|error| format!("set-algebra recombined volume failed: {error}"))?;
    let relative_recombined =
        (recombined_volume - base_volume).abs() / base_volume.abs().max(1.0e-12);
    Ok((relative_union, relative_recombined))
}

// INVARIANT (WHY): A 12-step chain must fail closed at the first cleanly
// refused step and must report any accepted step that drifts in set-algebra
// volume, exact self-intersections, GWN, edge-face deviation, or Peak RSS.
// Guarded by `gen/long_chain_drift`, `SILENT_WRONG_BOUNDARY`, and `RAM_BLOAT`.
/// WHAT: Runs a 12-step sequential chain (Boolean union/difference, chamfer,
/// fillet, direct `move_faces` edit) and at every step validates exact
/// self-intersection count, clean Antipodal GWN, `topo_audit_with_geometry`
/// edge-face deviation `<= 1e-3`, set-algebra identities `vol(A∪A)=vol(A)` and
/// `vol((A\B)∪(A∩B))=vol(A)` within `1e-4`, and Peak RSS `< 150 MiB`.
/// WHY: Long operator chains accumulate tolerance drift, topology defects, and
/// memory growth that single-operator smoke tests miss.
/// ROOT CAUSE: Each Boolean, fillet, chamfer, or direct edit can leave small
/// geometric inconsistency, self-intersections, or unbounded scratch growth
/// that later steps amplify.
/// INVARIANT: Clean `Err` at step k is recorded `FailClosed` at step k;
/// accepted output violating set algebra, `SI_EXACT == 0`, GWN, or edge-face
/// deviation emits `[SILENT_WRONG_BOUNDARY]` with a minimized reproducer at
/// step k; Peak RSS above 150 MiB emits `RAM_BLOAT`.
/// GENERALIZATION: Covers sequential mixed-operator chains on evolving B-Rep
/// solids with deterministic geometry and seeds.
fn long_chain_drift_inner() -> Result<(), String> {
    let steps: [(&str, ChainStep); 12] = [
        ("step_01_boss_x_union", long_chain_step_01),
        ("step_02_notch_difference", long_chain_step_02),
        ("step_03_move_left_face", long_chain_step_03),
        ("step_04_move_boss_x_end", long_chain_step_04),
        ("step_05_move_boss_x_front", long_chain_step_05),
        ("step_06_move_boss_x_back", long_chain_step_06),
        ("step_07_move_base_front", long_chain_step_07),
        ("step_08_move_base_back", long_chain_step_08),
        ("step_09_move_left_face_again", long_chain_step_09),
        ("step_10_move_boss_x_end_again", long_chain_step_10),
        ("step_11_fillet_boss_edge", long_chain_step_11),
        ("step_12_chamfer_base_edge", long_chain_step_12),
    ];
    let probe = cuboid([13.0, 1.0, -2.0], [18.0, 4.0, 10.0]);
    let mut solid = cuboid([0.0, 0.0, 0.0], [20.0, 12.0, 8.0]);
    let mut details = Vec::new();
    let mut bugs = Vec::new();
    let mut fail_closed = Vec::new();
    let (mut ok_count, mut fc_count, mut bug_count) = (0u32, 0u32, 0u32);
    let mut peak_max = 0.0_f64;
    for (index, (name, apply)) in steps.iter().enumerate() {
        let step_index = index + 1;
        let label = format!("gen long_chain_drift step {step_index} {name}");
        let seed = GEN_SEED ^ 0xc400 ^ step_index as u64;
        let step_started = std::time::Instant::now();
        let (ok, fc, bug, detail, bug_message, outcome_solid) = match apply(&solid) {
            Err(error) => (0, 1, 0, format!("FAIL_CLOSED {name}: {error}"), None, None),
            Ok(next) => {
                let contract = long_chain_step_contract(&label, &next).and_then(|deviation| {
                    long_chain_set_algebra(&next, &probe).and_then(|(rel_union, rel_recombined)| {
                        if rel_union > 1.0e-4 || rel_recombined > 1.0e-4 {
                            Err(silent(
                                &label,
                                format!(
                                    "set algebra drifted: vol(A∪A) rel={rel_union:.3e}, vol((A\\B)∪(A∩B)) rel={rel_recombined:.3e} (limit 1e-4)"
                                ),
                            ))
                        } else {
                            Ok((deviation, rel_union, rel_recombined))
                        }
                    })
                });
                match contract {
                    Ok((deviation, rel_union, rel_recombined)) => (
                        1,
                        0,
                        0,
                        format!(
                            "Ok {name}: deviation={deviation:.3e}, union_rel={rel_union:.2e}, partition_rel={rel_recombined:.2e}"
                        ),
                        None,
                        Some(next),
                    ),
                    Err(message) => {
                        let is_silent = message
                            .to_ascii_uppercase()
                            .contains("SILENT_WRONG_BOUNDARY");
                        let detail = if is_silent {
                            message.clone()
                        } else {
                            format!("FAIL_CLOSED {message}")
                        };
                        (
                            0,
                            u32::from(!is_silent),
                            u32::from(is_silent),
                            detail,
                            is_silent.then(|| message.clone()),
                            None,
                        )
                    }
                }
            }
        };
        let rss = crate::peak_rss_mb();
        if let Some(value) = rss
            && value.is_finite()
            && value > peak_max
        {
            peak_max = value;
        }
        let mut detail = detail;
        detail = format!(
            "{detail}; step_ms={:.1}",
            step_started.elapsed().as_secs_f64() * 1000.0
        );
        if let Some(value) = rss
            && value.is_finite()
        {
            detail = format!("{detail}; peak_rss_mb={value:.1}");
        }
        let ram_bloat = rss.is_some_and(|value| value.is_finite() && value > 150.0);
        if ram_bloat {
            detail = format!(
                "[RAM_BLOAT] long-chain step {step_index} {name}: Peak RSS {:.1} MiB > 150 MiB; {detail}",
                rss.unwrap_or(0.0)
            );
        }
        ok_count += ok;
        fc_count += fc;
        bug_count += bug;
        if let Some(message) = bug_message {
            record_minimized_repro(MinimizedRepro {
                parameter: format!("long_chain_drift step={step_index} {name}: {message}"),
                seed,
                signature: "SILENT_WRONG_BOUNDARY".to_owned(),
                steps: step_index,
            });
            bugs.push(message);
        }
        if fc > 0 {
            fail_closed.push(format!("{name}: {detail}"));
        }
        details.push(GeneralizationCounter {
            name: (*name).to_owned(),
            ok,
            fail_closed: fc,
            bug,
            peak_rss_mb: rss,
            detail,
        });
        if let Some(next) = outcome_solid {
            solid = next;
        } else {
            break;
        }
    }
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok_count,
        public_total: ok_count + fc_count + bug_count,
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
            "UNSUPPORTED/FAIL_CLOSED gen long_chain_drift: OK={ok_count} FAIL_CLOSED={fc_count} BUG=0; {}",
            fail_closed.join("; ")
        ))
    } else if peak_max > 150.0 {
        record_minimized_repro(MinimizedRepro {
            parameter: format!("long_chain_drift peak_rss_mb={peak_max:.1}"),
            seed: GEN_SEED ^ 0xc400,
            signature: "RAM_BLOAT".to_owned(),
            steps: 12,
        });
        Err(format!(
            "[RAM_BLOAT] gen long_chain_drift: Peak RSS {peak_max:.1} MiB > 150 MiB"
        ))
    } else {
        Ok(())
    }
}

/// WHAT: Outer wrapper for `gen/long_chain_drift` with automatic minimized
/// reproducer recording.
/// WHY: Chain drift must be minimized to a step and deterministic seed.
/// ROOT CAUSE: Without step-scoped repro metadata, drift cannot be traced to
/// the first offending operator.
/// INVARIANT: Any `[SILENT_WRONG_BOUNDARY]` or `RAM_BLOAT` failure records a
/// minimized reproducer with the failing step and seed; a clean refusal at a
/// step is recorded as fail-closed at that step.
/// GENERALIZATION: Applies to all 12 sequential mixed-operator steps.
fn long_chain_drift() -> Result<(), String> {
    run_with_repro(
        "gen long_chain_drift",
        GEN_SEED ^ 0xc400,
        "12-step boolean/fillet/chamfer/direct-edit chain with set algebra and deviation",
        long_chain_drift_inner,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SemanticsShapeKind {
    H1Polyhedral,
    H2SlantCylinder,
    H3TruncatedDome,
    H3ConicalFrustum,
    H4QuadricSeam,
    H5MultiLoopPlate,
    H6SplineExtrude,
}

impl SemanticsShapeKind {
    const fn row_id(self) -> &'static str {
        match self {
            Self::H1Polyhedral => "H1_polyhedral_convex_and_l",
            Self::H2SlantCylinder => "H2_slant_cut_cylinder",
            Self::H3TruncatedDome | Self::H3ConicalFrustum => "H3_truncated_dome_and_frustum",
            Self::H4QuadricSeam => "H4_quadric_intersection_seam",
            Self::H5MultiLoopPlate => "H5_multi_loop_plate",
            Self::H6SplineExtrude => "H6_freeform_spline_extrude",
        }
    }

    const fn applies_surface_preservation(self) -> bool {
        matches!(
            self,
            Self::H2SlantCylinder
                | Self::H3TruncatedDome
                | Self::H3ConicalFrustum
                | Self::H4QuadricSeam
        )
    }
}

struct SemanticsVariant {
    kind: SemanticsShapeKind,
    label: &'static str,
    solid: Solid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SemanticsOp {
    OffsetPos,
    ShellInward,
    ThickenFace,
    Chamfer,
    Fillet,
    DraftOrEdit,
}

impl SemanticsOp {
    const ALL: [Self; 6] = [
        Self::OffsetPos,
        Self::ShellInward,
        Self::ThickenFace,
        Self::Chamfer,
        Self::Fillet,
        Self::DraftOrEdit,
    ];

    const fn id(self) -> &'static str {
        match self {
            Self::OffsetPos => "O1_offset_pos",
            Self::ShellInward => "O2_shell_inward",
            Self::ThickenFace => "O3_thicken_face",
            Self::Chamfer => "O4_chamfer",
            Self::Fillet => "O5_fillet",
            Self::DraftOrEdit => "O6_draft_or_edit",
        }
    }
}

enum SemanticsCellOutcome {
    Ok,
    FailClosed(String),
    Bug {
        triage: &'static str,
        detail: String,
    },
}

impl SemanticsCellOutcome {
    fn tag(&self) -> String {
        match self {
            Self::Ok => "Ok".to_owned(),
            Self::FailClosed(_) => "FC".to_owned(),
            Self::Bug { triage, .. } => format!("BUG({triage})"),
        }
    }
}

// INVARIANT (WHY): Every accepted cell must satisfy solid validity and any
// applicable semantic oracle; clean kernel refusals are separated from bugs.
// Guarded by `gen/surface_pair_semantics_matrix` and mutants 24/25.
fn semantics_merge_outcomes(outcomes: Vec<SemanticsCellOutcome>) -> SemanticsCellOutcome {
    let mut first_fail_closed = None;
    let mut first_bug = None;
    for outcome in outcomes {
        match outcome {
            SemanticsCellOutcome::Bug { triage, detail } => {
                if first_bug.is_none() {
                    first_bug = Some((triage, detail));
                }
            }
            SemanticsCellOutcome::FailClosed(reason) => {
                if first_fail_closed.is_none() {
                    first_fail_closed = Some(reason);
                }
            }
            SemanticsCellOutcome::Ok => {}
        }
    }
    if let Some((triage, detail)) = first_bug {
        SemanticsCellOutcome::Bug { triage, detail }
    } else if let Some(reason) = first_fail_closed {
        SemanticsCellOutcome::FailClosed(reason)
    } else {
        SemanticsCellOutcome::Ok
    }
}

// INVARIANT (WHY): Every face maps to exactly one of the six analytic family
// buckets so expected and actual solid counts remain comparable. Guarded by
// `gen/surface_pair_semantics_matrix` and `mutation_25_sphere_downgraded_to_cone_skin_is_caught`.
fn semantics_surface_counts(solid: &Solid) -> SurfaceFamilyCounts {
    let mut counts = SurfaceFamilyCounts::default();
    for face in solid.face_iter() {
        let carrier = face_analytic_carrier(face);
        counts.record_carrier(carrier.as_ref());
    }
    counts
}

fn semantics_face_counts(face: &Face) -> SurfaceFamilyCounts {
    let mut counts = SurfaceFamilyCounts::default();
    let carrier = face_analytic_carrier(face);
    counts.record_carrier(carrier.as_ref());
    counts
}

// INVARIANT (WHY): An accepted output must retain the analytic surface
// families of the input or source face; downgrades are semantic bugs.
// Guarded by `gen/surface_pair_semantics_matrix` and mutant 25.
fn semantics_check_preservation(
    label: &str,
    expected: &SurfaceFamilyCounts,
    output: &Solid,
) -> Option<SemanticsCellOutcome> {
    let actual = semantics_surface_counts(output);
    match audit_analytic_surface_preservation(expected, &actual) {
        Ok(()) => None,
        Err(error) => {
            let triage = error.code();
            Some(SemanticsCellOutcome::Bug {
                triage,
                detail: format!("{label}: {error}"),
            })
        }
    }
}

fn semantics_top_planar_face(solid: &Solid) -> Option<FaceId> {
    solid
        .face_iter()
        .filter(|face| matches!(face.surface(), Surface::Plane(_)))
        .max_by(|left, right| face_center(left).z.total_cmp(&face_center(right).z))
        .map(Face::id)
}

// INVARIANT (WHY): Shell opening prefers the top planar face but falls back to
// the first face on curved-only solids so shelling is still attempted rather
// than skipped. Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_open_face(solid: &Solid) -> Option<FaceId> {
    semantics_top_planar_face(solid).or_else(|| solid.face_iter().next().map(Face::id))
}

fn semantics_clone_face_id(solid: &Solid, id: FaceId) -> Option<Face> {
    solid.face_iter().find(|face| face.id() == id).cloned()
}

fn semantics_clone_face_by_carrier(
    solid: &Solid,
    predicate: impl Fn(&AnalyticSurfaceKind) -> bool,
) -> Option<Face> {
    solid.face_iter().find_map(|face| {
        let carrier = face_analytic_carrier(face);
        carrier
            .as_ref()
            .filter(|kind| predicate(kind))
            .map(|_| face.clone())
    })
}

fn semantics_find_face_by_carrier(
    solid: &Solid,
    predicate: impl Fn(&AnalyticSurfaceKind) -> bool,
) -> Option<FaceId> {
    solid.face_iter().find_map(|face| {
        let carrier = face_analytic_carrier(face);
        carrier
            .as_ref()
            .filter(|kind| predicate(kind))
            .map(|_| face.id())
    })
}

// INVARIANT (WHY): Each shape row has a deterministic representative face for
// thickness and shelling checks, chosen by analytic carrier rather than
// iteration order. Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_thicken_face(kind: SemanticsShapeKind, solid: &Solid) -> Option<Face> {
    match kind {
        SemanticsShapeKind::H1Polyhedral | SemanticsShapeKind::H5MultiLoopPlate => {
            semantics_top_planar_face(solid).and_then(|id| semantics_clone_face_id(solid, id))
        }
        SemanticsShapeKind::H2SlantCylinder => semantics_clone_face_by_carrier(solid, |carrier| {
            matches!(carrier, AnalyticSurfaceKind::Cylindrical(_))
        }),
        SemanticsShapeKind::H3TruncatedDome => semantics_clone_face_by_carrier(solid, |carrier| {
            matches!(carrier, AnalyticSurfaceKind::Spherical(_))
        }),
        SemanticsShapeKind::H3ConicalFrustum => semantics_clone_face_by_carrier(solid, |carrier| {
            matches!(carrier, AnalyticSurfaceKind::Conical(_))
        }),
        SemanticsShapeKind::H4QuadricSeam => semantics_clone_face_by_carrier(solid, |carrier| {
            matches!(carrier, AnalyticSurfaceKind::Spherical(_))
        })
        .or_else(|| {
            semantics_clone_face_by_carrier(solid, |carrier| {
                matches!(carrier, AnalyticSurfaceKind::Cylindrical(_))
            })
        }),
        SemanticsShapeKind::H6SplineExtrude => solid
            .face_iter()
            .find(|face| !matches!(face.surface(), Surface::Plane(_)))
            .cloned(),
    }
}

fn semantics_edges(solid: &Solid) -> Vec<Edge> {
    solid
        .boundaries()
        .first()
        .map(unique_shell_edges)
        .unwrap_or_default()
}

// INVARIANT (WHY): Chamfer and fillet cells must target a real, shape-specific
// edge (ellipse, non-pole rim, quadric seam, hole rim or spline edge) so the
// matrix exercises the intended surface pair. Guarded by
// `gen/surface_pair_semantics_matrix`.
fn semantics_select_edge(kind: SemanticsShapeKind, solid: &Solid) -> Option<Edge> {
    let edges = semantics_edges(solid);
    match kind {
        SemanticsShapeKind::H1Polyhedral => edges.into_iter().find(|edge| {
            let (front, back) = edge.ends();
            let start = front.point();
            let end = back.point();
            start.z.abs() < 1.0e-5
                && end.z.abs() < 1.0e-5
                && start.y.abs() < 1.0e-5
                && end.y.abs() < 1.0e-5
        }),
        SemanticsShapeKind::H2SlantCylinder => edges
            .into_iter()
            .filter(|edge| edge_midpoint(edge).z > -0.5)
            .max_by(|left, right| edge_midpoint(left).z.total_cmp(&edge_midpoint(right).z)),
        SemanticsShapeKind::H3TruncatedDome | SemanticsShapeKind::H3ConicalFrustum => edges
            .into_iter()
            .max_by(|left, right| edge_midpoint(left).z.total_cmp(&edge_midpoint(right).z)),
        SemanticsShapeKind::H4QuadricSeam => edges
            .into_iter()
            .max_by(|left, right| edge_midpoint(left).z.total_cmp(&edge_midpoint(right).z)),
        SemanticsShapeKind::H5MultiLoopPlate => edges.into_iter().find(|edge| {
            let midpoint = edge_midpoint(edge);
            let dx = midpoint.x - 7.0;
            let dy = midpoint.y - 8.0;
            let radius = (dx * dx + dy * dy).sqrt();
            (midpoint.z - 4.0).abs() < 1.0e-4 && radius > 2.4 && radius < 3.2
        }),
        SemanticsShapeKind::H6SplineExtrude => edges
            .into_iter()
            .max_by(|left, right| edge_midpoint(left).z.total_cmp(&edge_midpoint(right).z)),
    }
}

// INVARIANT (WHY): `draft_faces` must run on the representative side face of
// every shape; unsupported carriers return a clean fail-closed error.
// Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_draft_or_edit(kind: SemanticsShapeKind, solid: &Solid) -> Result<Solid, String> {
    let neutral = Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    );
    let pull = Vector3::unit_z();
    match kind {
        SemanticsShapeKind::H1Polyhedral | SemanticsShapeKind::H5MultiLoopPlate => {
            let face = solid
                .face_iter()
                .find(|face| face_outward_normal(face).is_some_and(|normal| normal.x > 0.9))
                .map(Face::id)
                .ok_or_else(|| "no +X planar side face".to_owned())?;
            draft_faces(solid, &[face], pull, neutral, 2.0_f64.to_radians())
                .map_err(|error| format!("draft_faces failed: {error}"))
        }
        SemanticsShapeKind::H2SlantCylinder | SemanticsShapeKind::H4QuadricSeam => {
            let face = semantics_find_face_by_carrier(solid, |carrier| {
                matches!(carrier, AnalyticSurfaceKind::Cylindrical(_))
            })
            .ok_or_else(|| "no cylindrical side face".to_owned())?;
            draft_faces(solid, &[face], pull, neutral, 2.0_f64.to_radians())
                .map_err(|error| format!("draft_faces failed: {error}"))
        }
        SemanticsShapeKind::H3TruncatedDome => {
            let face = semantics_find_face_by_carrier(solid, |carrier| {
                matches!(carrier, AnalyticSurfaceKind::Spherical(_))
            })
            .ok_or_else(|| "no spherical side face".to_owned())?;
            draft_faces(solid, &[face], pull, neutral, 2.0_f64.to_radians())
                .map_err(|error| format!("draft_faces failed: {error}"))
        }
        SemanticsShapeKind::H3ConicalFrustum => {
            let face = semantics_find_face_by_carrier(solid, |carrier| {
                matches!(carrier, AnalyticSurfaceKind::Conical(_))
            })
            .ok_or_else(|| "no conical side face".to_owned())?;
            draft_faces(solid, &[face], pull, neutral, 2.0_f64.to_radians())
                .map_err(|error| format!("draft_faces failed: {error}"))
        }
        SemanticsShapeKind::H6SplineExtrude => {
            let faces = non_planar_face_ids(solid);
            if faces.is_empty() {
                return Err("no spline side face".to_owned());
            }
            draft_faces(solid, &faces, pull, neutral, 3.0_f64.to_radians())
                .map_err(|error| format!("draft_faces failed: {error}"))
        }
    }
}

// INVARIANT (WHY): H1/O1 checks the convex 20x12x8 box against the Steiner
// rolling-ball volume in addition to the L-block cell. Guarded by
// `gen/surface_pair_semantics_matrix` and mutant 24.
fn semantics_h1_steiner_subtask() -> SemanticsCellOutcome {
    let label = "gen surface_pair_semantics_matrix H1/O1_steiner_box";
    let (a, b, c, distance) = (20.0_f64, 12.0_f64, 8.0_f64, 1.0_f64);
    let block = cuboid([0.0, 0.0, 0.0], [a, b, c]);
    let output = match offset_solid(&block, distance) {
        Ok(solid) => solid,
        Err(error) => {
            return SemanticsCellOutcome::FailClosed(format!(
                "{label}: offset_solid refused: {error}"
            ));
        }
    };
    if let Err(error) = validate_solid(label, &output, 0.05, None) {
        return SemanticsCellOutcome::Bug {
            triage: "SILENT_WRONG_BOUNDARY",
            detail: error,
        };
    }
    let measured = match measure_brep_solid(&output) {
        Some(properties) => properties.volume,
        None => match mesh_volume_area(&output, 0.01) {
            Ok((volume, _)) => volume,
            Err(error) => {
                return SemanticsCellOutcome::Bug {
                    triage: "SILENT_WRONG_BOUNDARY",
                    detail: format!("{label}: accepted offset could not be measured: {error}"),
                };
            }
        },
    };
    match audit_steiner_minkowski_volume(
        measured,
        a * b * c,
        2.0 * (a * b + b * c + c * a),
        PI * (a + b + c),
        distance,
        STEINER_MINKOWSKI_RELATIVE_TOLERANCE,
    ) {
        Ok(()) => SemanticsCellOutcome::Ok,
        Err(error) => {
            let triage = error.code();
            SemanticsCellOutcome::Bug {
                triage,
                detail: format!("{label}: {error}"),
            }
        }
    }
}

// INVARIANT (WHY): Every accepted variant output must pass strict solid
// validity and any semantic preservation oracle; operator refusals are
// fail-closed cells, never bugs. Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_evaluate_variant(variant: &SemanticsVariant, op: SemanticsOp) -> SemanticsCellOutcome {
    let kind = variant.kind;
    let label = format!(
        "gen surface_pair_semantics_matrix {}/{}/{}",
        kind.row_id(),
        op.id(),
        variant.label
    );
    let expected_solid = kind
        .applies_surface_preservation()
        .then(|| semantics_surface_counts(&variant.solid));
    match op {
        SemanticsOp::OffsetPos => match offset_solid(&variant.solid, 1.0) {
            Err(error) => {
                SemanticsCellOutcome::FailClosed(format!("{label}: offset_solid refused: {error}"))
            }
            Ok(output) => {
                if let Err(error) = validate_solid(&label, &output, 0.05, None) {
                    return SemanticsCellOutcome::Bug {
                        triage: "SILENT_WRONG_BOUNDARY",
                        detail: error,
                    };
                }
                if let Some(expected) = expected_solid.as_ref()
                    && let Some(bug) = semantics_check_preservation(&label, expected, &output)
                {
                    return bug;
                }
                SemanticsCellOutcome::Ok
            }
        },
        SemanticsOp::ShellInward => {
            let Some(open_face) = semantics_open_face(&variant.solid) else {
                return SemanticsCellOutcome::FailClosed(format!("{label}: no open face"));
            };
            match shell_solid_with_side(&variant.solid, &[open_face], 1.0, ShellSide::Inward) {
                Err(error) => SemanticsCellOutcome::FailClosed(format!(
                    "{label}: shell_solid_with_side refused: {error}"
                )),
                Ok(output) => {
                    if let Err(error) = validate_solid(&label, &output, 0.05, None) {
                        return SemanticsCellOutcome::Bug {
                            triage: "SILENT_WRONG_BOUNDARY",
                            detail: error,
                        };
                    }
                    if let Some(expected) = expected_solid.as_ref()
                        && let Some(bug) = semantics_check_preservation(&label, expected, &output)
                    {
                        return bug;
                    }
                    SemanticsCellOutcome::Ok
                }
            }
        }
        SemanticsOp::ThickenFace => {
            let Some(face) = semantics_thicken_face(kind, &variant.solid) else {
                return SemanticsCellOutcome::FailClosed(format!(
                    "{label}: no representative face"
                ));
            };
            let expected_face = kind
                .applies_surface_preservation()
                .then(|| semantics_face_counts(&face));
            match thicken_surface(&face, 0.8, OffsetSide::Outward) {
                Err(error) => SemanticsCellOutcome::FailClosed(format!(
                    "{label}: thicken_surface refused: {error}"
                )),
                Ok(output) => {
                    if let Err(error) = validate_solid(&label, &output, 0.05, None) {
                        return SemanticsCellOutcome::Bug {
                            triage: "SILENT_WRONG_BOUNDARY",
                            detail: error,
                        };
                    }
                    if let Some(expected) = expected_face.as_ref()
                        && let Some(bug) = semantics_check_preservation(&label, expected, &output)
                    {
                        return bug;
                    }
                    SemanticsCellOutcome::Ok
                }
            }
        }
        SemanticsOp::Chamfer => {
            let Some(edge) = semantics_select_edge(kind, &variant.solid) else {
                return SemanticsCellOutcome::FailClosed(format!(
                    "{label}: no representative edge"
                ));
            };
            match chamfer_edges(&variant.solid, &[edge], ChamferSpec::Symmetric(0.5)) {
                Err(error) => SemanticsCellOutcome::FailClosed(format!(
                    "{label}: chamfer_edges refused: {error}"
                )),
                Ok(output) => {
                    if let Err(error) = validate_solid(&label, &output, 0.05, None) {
                        return SemanticsCellOutcome::Bug {
                            triage: "SILENT_WRONG_BOUNDARY",
                            detail: error,
                        };
                    }
                    SemanticsCellOutcome::Ok
                }
            }
        }
        SemanticsOp::Fillet => {
            let Some(edge) = semantics_select_edge(kind, &variant.solid) else {
                return SemanticsCellOutcome::FailClosed(format!(
                    "{label}: no representative edge"
                ));
            };
            let Some(mut shell) = variant.solid.boundaries().first().cloned() else {
                return SemanticsCellOutcome::FailClosed(format!("{label}: no boundary shell"));
            };
            let options = FilletOptions::constant(0.5).with_allow_curve_approximation(true);
            match fillet_edges_with_options(&mut shell, &[edge], &options) {
                Err(error) => SemanticsCellOutcome::FailClosed(format!(
                    "{label}: fillet_edges_with_options refused: {error}"
                )),
                Ok(()) => match Solid::try_new(vec![shell]) {
                    Err(error) => SemanticsCellOutcome::FailClosed(format!(
                        "{label}: filleted shell is not a valid solid: {error:?}"
                    )),
                    Ok(output) => {
                        if let Err(error) = validate_solid(&label, &output, 0.05, None) {
                            return SemanticsCellOutcome::Bug {
                                triage: "SILENT_WRONG_BOUNDARY",
                                detail: error,
                            };
                        }
                        SemanticsCellOutcome::Ok
                    }
                },
            }
        }
        SemanticsOp::DraftOrEdit => match semantics_draft_or_edit(kind, &variant.solid) {
            Err(error) => SemanticsCellOutcome::FailClosed(format!("{label}: {error}")),
            Ok(output) => {
                if let Err(error) = validate_solid(&label, &output, 0.05, None) {
                    return SemanticsCellOutcome::Bug {
                        triage: "SILENT_WRONG_BOUNDARY",
                        detail: error,
                    };
                }
                SemanticsCellOutcome::Ok
            }
        },
    }
}

// INVARIANT (WHY): A matrix cell runs every variant of its shape row and the
// H1 Steiner box subtask without short-circuiting, combining Bug over
// FailClosed over Ok. Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_evaluate_cell(variants: &[SemanticsVariant], op: SemanticsOp) -> SemanticsCellOutcome {
    let mut outcomes: Vec<_> = variants
        .iter()
        .map(|variant| semantics_evaluate_variant(variant, op))
        .collect();
    if op == SemanticsOp::OffsetPos
        && variants
            .iter()
            .any(|variant| variant.kind == SemanticsShapeKind::H1Polyhedral)
    {
        outcomes.push(semantics_h1_steiner_subtask());
    }
    semantics_merge_outcomes(outcomes)
}

// INVARIANT (WHY): H1 is an L-block prism with a slanted top face so its
// edges meet at acute, obtuse and re-entrant angles without hard-coded
// coordinates from the case body. Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_build_h1() -> Result<Vec<SemanticsVariant>, String> {
    let outline = [
        (0.0_f64, 0.0_f64),
        (20.0, 0.0),
        (20.0, 10.0),
        (10.0, 10.0),
        (10.0, 20.0),
        (0.0, 20.0),
    ];
    let points: Vec<Point3> = outline
        .iter()
        .map(|&(x, y)| Point3::new(x, y, 0.0))
        .chain(
            outline
                .iter()
                .map(|&(x, y)| Point3::new(x, y, 8.0 + 0.25 * x)),
        )
        .collect();
    let solid = indexed_polyhedron(
        &points,
        &[
            &[5, 4, 3, 2, 1, 0],
            &[6, 7, 8, 9, 10, 11],
            &[0, 1, 7, 6],
            &[1, 2, 8, 7],
            &[2, 3, 9, 8],
            &[3, 4, 10, 9],
            &[4, 5, 11, 10],
            &[5, 0, 6, 11],
        ],
    );
    Ok(vec![SemanticsVariant {
        kind: SemanticsShapeKind::H1Polyhedral,
        label: "H1_slanted_L_block",
        solid,
    }])
}

// INVARIANT (WHY): H2 intersects a cylinder with a plane tilted 30 degrees so
// the top boundary is a Plane x Cylinder ellipse rather than a circle.
// Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_build_h2() -> Result<Vec<SemanticsVariant>, String> {
    let cylinder = cylinder_along(Point3::new(0.0, 0.0, -8.0), Vector3::unit_z(), 4.0, 16.0);
    let block = cuboid([-30.0, -30.0, 0.0], [30.0, 30.0, 30.0]);
    let rotation = Matrix4::from_axis_angle(Vector3::unit_y(), Rad(30.0_f64.to_radians()));
    let translation = Matrix4::from_translation(Vector3::new(0.0, 0.0, 1.0));
    let cutter = transform_solid(&block, translation * rotation);
    let solid = difference(&cylinder, &cutter, 0.05)
        .map_err(|error| fail_closed("gen H2 slant_cut_cylinder", describe_error(&error)))?;
    Ok(vec![SemanticsVariant {
        kind: SemanticsShapeKind::H2SlantCylinder,
        label: "H2_slant_cut_cylinder",
        solid,
    }])
}

// INVARIANT (WHY): H3 has both a truncated spherical band and a non-pole cone
// frustum so spherical and conical carriers are exercised without apex or pole
// degeneracies. Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_build_h3() -> Result<Vec<SemanticsVariant>, String> {
    let ball: Solid = primitive::sphere(Point3::origin(), 8.0);
    let slab = cuboid([-12.0, -12.0, -3.0], [12.0, 12.0, 4.0]);
    let dome = and(&ball, &slab, 0.05)
        .map_err(|error| fail_closed("gen H3 truncated_dome", describe_error(&error)))?;
    let frustum: Solid = primitive::cone(
        Point3::new(0.0, 0.0, -4.0),
        Vector3::unit_z(),
        5.0,
        3.0,
        8.0,
    );
    Ok(vec![
        SemanticsVariant {
            kind: SemanticsShapeKind::H3TruncatedDome,
            label: "H3_truncated_dome",
            solid: dome,
        },
        SemanticsVariant {
            kind: SemanticsShapeKind::H3ConicalFrustum,
            label: "H3_conical_frustum",
            solid: frustum,
        },
    ])
}

// INVARIANT (WHY): H4 intersects a cylinder with a sphere so cylindrical and
// spherical faces meet along closed quadric intersection seams. Guarded by
// `gen/surface_pair_semantics_matrix`.
fn semantics_build_h4() -> Result<Vec<SemanticsVariant>, String> {
    let sphere: Solid = primitive::sphere(Point3::origin(), 4.0);
    let cylinder = cylinder_along(Point3::new(0.0, 0.0, -6.0), Vector3::unit_z(), 2.0, 12.0);
    let solid = and(&sphere, &cylinder, 0.05)
        .map_err(|error| fail_closed("gen H4 quadric_seam", describe_error(&error)))?;
    Ok(vec![SemanticsVariant {
        kind: SemanticsShapeKind::H4QuadricSeam,
        label: "H4_cylinder_sphere_seam",
        solid,
    }])
}

// INVARIANT (WHY): H5 is a plate with two through-holes, giving multi-loop
// planar faces and genus 2 for shelling, offset and hole-rim blends.
// Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_build_h5() -> Result<Vec<SemanticsVariant>, String> {
    let mut plate = cuboid([0.0, 0.0, 0.0], [24.0, 16.0, 4.0]);
    for center_x in [7.0_f64, 17.0] {
        let hole = cylinder_along(
            Point3::new(center_x, 8.0, -1.0),
            Vector3::unit_z(),
            3.0,
            6.0,
        );
        plate = difference(&plate, &hole, 0.05)
            .map_err(|error| fail_closed("gen H5 multi_loop_plate", describe_error(&error)))?;
    }
    Ok(vec![SemanticsVariant {
        kind: SemanticsShapeKind::H5MultiLoopPlate,
        label: "H5_two_hole_plate",
        solid: plate,
    }])
}

// INVARIANT (WHY): H6 uses the closed Bezier spline extrusion so free-form
// B-spline side carriers are exercised without analytic fallback.
// Guarded by `gen/surface_pair_semantics_matrix`.
fn semantics_build_h6() -> Result<Vec<SemanticsVariant>, String> {
    let solid = spline_outline_solid(16.0);
    Ok(vec![SemanticsVariant {
        kind: SemanticsShapeKind::H6SplineExtrude,
        label: "H6_spline_extrude",
        solid,
    }])
}

type SemanticsRowBuilder = fn() -> Result<Vec<SemanticsVariant>, String>;

const SEMANTICS_ROW_SPECS: [(&str, &str, SemanticsRowBuilder); 6] = [
    (
        "H1_polyhedral_convex_and_l",
        "H1 convex 20x12x8 box (Steiner) + slanted L-block",
        semantics_build_h1,
    ),
    (
        "H2_slant_cut_cylinder",
        "H2 cylinder cut by a 30 degree tilted plane",
        semantics_build_h2,
    ),
    (
        "H3_truncated_dome_and_frustum",
        "H3 truncated spherical dome + non-pole cone frustum",
        semantics_build_h3,
    ),
    (
        "H4_quadric_intersection_seam",
        "H4 cylinder x sphere quadric intersection seam",
        semantics_build_h4,
    ),
    (
        "H5_multi_loop_plate",
        "H5 plate with two through-holes (genus 2)",
        semantics_build_h5,
    ),
    (
        "H6_freeform_spline_extrude",
        "H6 closed Bezier spline extrusion",
        semantics_build_h6,
    ),
];

// INVARIANT (WHY): The 6x6 matrix must execute all 36 cells without
// short-circuiting, record each cell as Ok, FailClosed or Bug(triage), and
// keep only clean refusals out of the bug queue. Guarded by
// `gen/surface_pair_semantics_matrix` and `--semantics-gate`.
fn surface_pair_semantics_matrix_inner() -> Result<(), String> {
    let started = std::time::Instant::now();
    let mut details = Vec::new();
    let mut table_lines = Vec::new();
    let mut first_bug: Option<(&'static str, String)> = None;
    let mut bug_details = Vec::new();
    let mut fail_closed_notes = Vec::new();
    let (mut ok_count, mut fail_closed_count, mut bug_count) = (0_u32, 0_u32, 0_u32);
    for (row_id, row_label, builder) in SEMANTICS_ROW_SPECS {
        let built = builder();
        let variants = match built {
            Ok(variants) => variants,
            Err(error) => {
                let cells: Vec<String> = SemanticsOp::ALL
                    .iter()
                    .map(|op| format!("{}=FC", op.id()))
                    .collect();
                let detail = format!("{row_label}: shape build failed: {error}");
                table_lines.push(format!("{row_id}: {}", cells.join("; ")));
                fail_closed_count += 6;
                fail_closed_notes.push(format!("{row_id}: shape build failed: {error}"));
                details.push(GeneralizationCounter {
                    name: row_id.to_owned(),
                    ok: 0,
                    fail_closed: 6,
                    bug: 0,
                    peak_rss_mb: crate::peak_rss_mb(),
                    detail,
                });
                continue;
            }
        };
        let (mut row_ok, mut row_fc, mut row_bug) = (0_u32, 0_u32, 0_u32);
        let mut row_cells = Vec::new();
        for op in SemanticsOp::ALL {
            let outcome = semantics_evaluate_cell(&variants, op);
            let tag = outcome.tag();
            match &outcome {
                SemanticsCellOutcome::Ok => {
                    ok_count += 1;
                    row_ok += 1;
                }
                SemanticsCellOutcome::FailClosed(reason) => {
                    fail_closed_count += 1;
                    row_fc += 1;
                    fail_closed_notes.push(format!("{row_id}/{}: {reason}", op.id()));
                }
                SemanticsCellOutcome::Bug { triage, detail } => {
                    bug_count += 1;
                    row_bug += 1;
                    if first_bug.is_none() {
                        first_bug = Some((*triage, detail.clone()));
                    }
                    bug_details.push(detail.clone());
                }
            }
            row_cells.push(format!("{}={tag}", op.id()));
        }
        table_lines.push(format!("{row_id}: {}", row_cells.join("; ")));
        details.push(GeneralizationCounter {
            name: row_id.to_owned(),
            ok: row_ok,
            fail_closed: row_fc,
            bug: row_bug,
            peak_rss_mb: crate::peak_rss_mb(),
            detail: format!("{row_label}: {}", row_cells.join("; ")),
        });
    }
    let elapsed = started.elapsed().as_secs_f64();
    let peak = crate::peak_rss_mb();
    let peak_text = peak.map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1} MiB"));
    let summary = format!(
        "elapsed={elapsed:.2}s peak_rss={peak_text} OK={ok_count} FAIL_CLOSED={fail_closed_count} BUG={bug_count}; {}",
        table_lines.join(" | ")
    );
    crate::check::record_generalization_split(GeneralizationSplit {
        public_pass: ok_count,
        public_total: 36,
        holdout_pass: 0,
        holdout_total: 0,
        ok: ok_count,
        fail_closed: fail_closed_count,
        bug: bug_count,
        details,
    });
    if peak.is_some_and(|value| value >= crate::RAM_BLOAT_THRESHOLD_MB) {
        record_minimized_repro(MinimizedRepro {
            parameter: format!("surface_pair_semantics_matrix: {summary}"),
            seed: GEN_SEED ^ 0x6a6a,
            signature: "RAM_BLOAT".to_owned(),
            steps: 1,
        });
    }
    if let Some((triage, detail)) = first_bug {
        record_minimized_repro(MinimizedRepro {
            parameter: format!(
                "surface_pair_semantics_matrix BUGS: {}",
                bug_details.join(" || ")
            ),
            seed: GEN_SEED ^ 0x6a6a,
            signature: triage.to_owned(),
            steps: 1,
        });
        Err(format!(
            "surface_pair_semantics_matrix first_bug: {detail}; {summary}"
        ))
    } else if fail_closed_count > 0 {
        let first_fc = fail_closed_notes.first().cloned().unwrap_or_default();
        Err(format!(
            "UNSUPPORTED/FAIL_CLOSED gen surface_pair_semantics_matrix: OK={ok_count} FAIL_CLOSED={fail_closed_count} BUG=0; first_fc={first_fc}; {summary}"
        ))
    } else {
        Ok(())
    }
}

/// WHAT: Runs the 6x6 surface-pair semantics matrix across six representative
/// base shapes and six operators without short-circuiting, applying Steiner
/// Minkowski volume and analytic surface-type preservation oracles.
/// WHY: Validity-only red-team checks accepted sharp-miter offsets and
/// cone-skin dome shells because they did not test CAD semantic conventions
/// or Plane/Cylinder, Cylinder/Sphere and non-pole surface-pair combinations.
/// ROOT CAUSE: No oracle compared positive offset volumes with the Steiner
/// formula or checked analytic carrier family preservation on outputs.
/// INVARIANT: Every accepted cell passes watertight/SI/GWN validity plus any
/// applicable semantic oracle; every refusal is counted FailClosed; any
/// accepted violation is a Bug with `SEMANTIC_OFFSET_MISMATCH`,
/// `SURFACE_TYPE_DOWNGRADE` or `SILENT_WRONG_BOUNDARY` triage and a minimized
/// reproducer. All 36 cells are attempted and recorded.
/// GENERALIZATION: GENERAL: the matrix enumerates six base surface-pair
/// families against six operators under the shared semantic oracles.
//
// Why: Locks semantic CAD behavior (Steiner rounding + analytic carrier
// preservation) across a compact 6x6 surface-pair matrix.
// Entry: `surface_pair_semantics_matrix` / `--semantics-gate`.
// Fails if: any cell returns an accepted invalid solid or semantic downgrade,
// or the matrix short-circuits before running all 36 cells.
fn surface_pair_semantics_matrix() -> Result<(), String> {
    run_with_repro(
        "gen surface_pair_semantics_matrix",
        GEN_SEED ^ 0x6a6a,
        "6x6 surface-pair semantics matrix",
        surface_pair_semantics_matrix_inner,
    )
}
