//! Shared invariant checks and solid constructors for benchmark cases.

use crate::brep_measure::audit_solid_measurements;
use std::cell::RefCell;
use std::result::Result;
use std::time::Instant;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::ShapeOpsError;
use truck_craft_topology::shell::ShellCondition;
use truck_craft_verify::{
    AntipodalWindingReport, BoundaryCandidate, FailureTriage, MeasurementReference,
    STEP_MEASUREMENT_TOLERANCE, TriangleMesh, WatertightnessReport, antipodal_winding_report,
    audit_winding_purity, scale_relative_tolerance, self_intersection_count,
    shared_edge_watertightness, verify_shells_with_geometry, weld_triangle_mesh,
};

use crate::PhaseTimings;

/// Cheap structural metrics captured from the audited output solid of one case.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CaseMetrics {
    /// Number of B-Rep faces on the audited solid.
    pub output_face_count: usize,
    /// Number of tessellation triangles on the audited solid, when measured.
    pub output_triangle_count: Option<usize>,
    /// Number of faces carrying at least one zero-region boundary loop.
    pub zero_area_face_count: usize,
}

/// Case phase bucket accumulated on the worker thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseKind {
    /// Building the input solids.
    Build,
    /// Boolean operations.
    Boolean,
    /// STEP export or clean re-import.
    StepRt,
    /// Tessellation and triangulation.
    Tess,
    /// Antipodal generalized-winding probes.
    Gwn,
}

#[derive(Clone, Copy, Debug, Default)]
struct PhaseAccumulator {
    build_ms: Option<f64>,
    boolean_ms: Option<f64>,
    step_rt_ms: Option<f64>,
    tess_ms: Option<f64>,
    gwn_ms: Option<f64>,
}

impl PhaseAccumulator {
    fn add(&mut self, kind: PhaseKind, elapsed_ms: f64) {
        if !elapsed_ms.is_finite() {
            return;
        }
        let slot = match kind {
            PhaseKind::Build => &mut self.build_ms,
            PhaseKind::Boolean => &mut self.boolean_ms,
            PhaseKind::StepRt => &mut self.step_rt_ms,
            PhaseKind::Tess => &mut self.tess_ms,
            PhaseKind::Gwn => &mut self.gwn_ms,
        };
        *slot = Some(slot.unwrap_or(0.0) + elapsed_ms);
    }

    fn into_timings(self) -> Option<PhaseTimings> {
        (self.build_ms.is_some()
            || self.boolean_ms.is_some()
            || self.step_rt_ms.is_some()
            || self.tess_ms.is_some()
            || self.gwn_ms.is_some())
        .then_some(PhaseTimings {
            build_ms: self.build_ms,
            boolean_ms: self.boolean_ms,
            step_rt_ms: self.step_rt_ms,
            tess_ms: self.tess_ms,
            gwn_ms: self.gwn_ms,
        })
    }
}

thread_local! {
    static CASE_METRICS: RefCell<Option<CaseMetrics>> = const { RefCell::new(None) };
    static MINIMIZED_REPRO: RefCell<Option<truck_craft_verify::MinimizedRepro>> =
        const { RefCell::new(None) };
    static GENERALIZATION_SPLIT: RefCell<Option<crate::GeneralizationSplit>> =
        const { RefCell::new(None) };
    static CASE_PHASES: RefCell<PhaseAccumulator> =
        const { RefCell::new(PhaseAccumulator {
            build_ms: None,
            boolean_ms: None,
            step_rt_ms: None,
            tess_ms: None,
            gwn_ms: None,
        }) };
}

/// Clears metrics and phase timers collected for the previous case on this thread.
pub fn reset_case_metrics() {
    CASE_METRICS.with(|slot| *slot.borrow_mut() = None);
    CASE_PHASES.with(|slot| *slot.borrow_mut() = PhaseAccumulator::default());
    MINIMIZED_REPRO.with(|slot| *slot.borrow_mut() = None);
    GENERALIZATION_SPLIT.with(|slot| *slot.borrow_mut() = None);
}

/// Stores the public/holdout split collected by a generalization case.
pub(crate) fn record_generalization_split(split: crate::GeneralizationSplit) {
    GENERALIZATION_SPLIT.with(|slot| *slot.borrow_mut() = Some(split));
}

/// Takes the public/holdout split collected by the case that just ran.
pub(crate) fn take_generalization_split() -> Option<crate::GeneralizationSplit> {
    GENERALIZATION_SPLIT.with(|slot| slot.borrow_mut().take())
}

/// Stores the bounded auto-minimized reproducer produced by a matrix case.
pub(crate) fn record_minimized_repro(repro: truck_craft_verify::MinimizedRepro) {
    MINIMIZED_REPRO.with(|slot| *slot.borrow_mut() = Some(repro));
}

/// Stores a minimized reproducer only when the case has not recorded a more
/// specific probe yet.
pub(crate) fn record_minimized_repro_if_absent(repro: truck_craft_verify::MinimizedRepro) {
    MINIMIZED_REPRO.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(repro);
        }
    });
}

/// Takes the minimized reproducer collected by the case that just ran.
pub(crate) fn take_minimized_repro() -> Option<truck_craft_verify::MinimizedRepro> {
    MINIMIZED_REPRO.with(|slot| slot.borrow_mut().take())
}

/// Takes the optional phase breakdown collected by the case that just ran.
pub fn take_case_phases() -> Option<PhaseTimings> {
    CASE_PHASES.with(|slot| slot.borrow_mut().into_timings())
}

/// Times one case phase and adds its elapsed milliseconds on drop.
///
/// Returning the guard's result through `run` keeps the phase recorded even
/// when the timed closure returns early or panics.
pub(crate) fn time_phase<T>(kind: PhaseKind, run: impl FnOnce() -> T) -> T {
    struct PhaseGuard {
        kind: PhaseKind,
        started: Instant,
    }
    impl Drop for PhaseGuard {
        fn drop(&mut self) {
            let elapsed_ms = self.started.elapsed().as_secs_f64() * 1_000.0;
            CASE_PHASES.with(|slot| slot.borrow_mut().add(self.kind, elapsed_ms));
        }
    }
    let _guard = PhaseGuard {
        kind,
        started: Instant::now(),
    };
    run()
}

/// Takes the metrics collected by the case that just ran.
pub fn take_case_metrics() -> Option<CaseMetrics> {
    CASE_METRICS.with(|slot| slot.borrow_mut().take())
}

/// Peeks at the most recent metrics without consuming them.
pub(crate) fn current_case_metrics() -> Option<CaseMetrics> {
    CASE_METRICS.with(|slot| *slot.borrow())
}

/// Checks an unexpected face/triangle explosion against analytic expectation.
pub(crate) fn over_faceted_signature(
    face_count: usize,
    triangle_count: usize,
    expected_faces: Option<usize>,
) -> Option<&'static str> {
    let ratio_blown = face_count > 0 && triangle_count > face_count.saturating_mul(4096);
    let count_blown = expected_faces.is_some_and(|expected| {
        expected > 0 && face_count > expected.saturating_mul(4).max(expected.saturating_add(16))
    });
    (ratio_blown || count_blown).then_some(FailureTriage::OverFaceted.code())
}

/// Records metrics from one audited solid, overwriting earlier snapshots.
pub fn record_solid_metrics(solid: &Solid, triangle_count: usize) {
    let face_count = solid.face_iter().count();
    let zero_area_face_count = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        truck_craft_verify::zero_area_face_count(solid.boundaries(), 8)
    }))
    .unwrap_or(0);
    CASE_METRICS.with(|slot| {
        *slot.borrow_mut() = Some(CaseMetrics {
            output_face_count: face_count,
            output_triangle_count: Some(triangle_count),
            zero_area_face_count,
        });
    });
}

/// Records an already-counted snapshot, normally from STEP reload audits.
pub(crate) fn record_solid_metrics_parts(
    output_face_count: usize,
    output_triangle_count: Option<usize>,
    zero_area_face_count: usize,
) {
    CASE_METRICS.with(|slot| {
        *slot.borrow_mut() = Some(CaseMetrics {
            output_face_count,
            output_triangle_count,
            zero_area_face_count,
        });
    });
}

/// Boolean tolerance used by planar cases.
pub const PLANAR_TOL: f64 = 0.05;

/// Timed wrapper around intersection Boolean operations.
pub fn boolean_and(left: &Solid, right: &Solid, tolerance: f64) -> Result<Solid, ShapeOpsError> {
    time_phase(PhaseKind::Boolean, || {
        truck_craft_solid::and(left, right, tolerance)
    })
}

/// Timed wrapper around union Boolean operations.
pub fn boolean_or(left: &Solid, right: &Solid, tolerance: f64) -> Result<Solid, ShapeOpsError> {
    time_phase(PhaseKind::Boolean, || {
        truck_craft_solid::or(left, right, tolerance)
    })
}

/// Timed wrapper around difference Boolean operations.
pub fn boolean_difference(
    left: &Solid,
    right: &Solid,
    tolerance: f64,
) -> Result<Solid, ShapeOpsError> {
    time_phase(PhaseKind::Boolean, || {
        truck_craft_solid::difference(left, right, tolerance)
    })
}

/// Creates an axis-aligned box from two opposite corners.
pub fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    time_phase(PhaseKind::Build, || {
        primitive::cuboid(BoundingBox::from_iter([
            Point3::new(min[0], min[1], min[2]),
            Point3::new(max[0], max[1], max[2]),
        ]))
    })
}

/// Creates a sphere by revolving a meridian half circle around Z.
///
/// The revolved shell can come out inward-oriented; the tessellated signed
/// volume decides, and every face is flipped when it is negative, so callers
/// always get an outward-oriented solid.
pub fn sphere(center: Point3, radius: f64, divisions: usize) -> Result<Solid, String> {
    time_phase(PhaseKind::Build, || sphere_inner(center, radius, divisions))
}

fn sphere_inner(center: Point3, radius: f64, divisions: usize) -> Result<Solid, String> {
    let north = builder::vertex(center + Vector3::unit_z() * radius);
    let south = builder::vertex(center - Vector3::unit_z() * radius);
    let arc: Edge = builder::circle_arc(&north, &south, Vector3::unit_x());
    let wire: Wire = vec![arc].into();
    let mut shell: Shell = builder::revolve_wire(
        &wire,
        center,
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        divisions,
    );
    let mut solid = Solid::try_new(vec![shell.clone()])
        .map_err(|error| format!("sphere solid is invalid: {error:?}"))?;
    if solid.triangulation(0.01).to_polygon().volume() < 0.0 {
        shell.iter_mut().for_each(|face| {
            face.invert();
        });
        solid = Solid::try_new(vec![shell])
            .map_err(|error| format!("inverted sphere solid is invalid: {error:?}"))?;
    }
    Ok(solid)
}

/// Creates a Z-aligned cylinder starting at `z0`.
pub fn cylinder_z(
    cx: f64,
    cy: f64,
    z0: f64,
    radius: f64,
    height: f64,
    division: usize,
) -> Result<Solid, String> {
    time_phase(PhaseKind::Build, || {
        let origin = Point3::new(cx, cy, z0);
        let rim: Wire = primitive::circle(
            Point3::new(cx + radius, cy, z0),
            origin,
            Vector3::unit_z(),
            division,
        );
        let base = builder::try_attach_plane(&[rim])
            .map_err(|error| format!("failed to attach planar cap to Z cylinder: {error:?}"))?;
        Ok(builder::extrude(&base, Vector3::unit_z() * height))
    })
}

/// Creates an X-aligned cylinder starting at `x0`.
pub fn cylinder_x(
    x0: f64,
    cy: f64,
    cz: f64,
    radius: f64,
    height: f64,
    division: usize,
) -> Result<Solid, String> {
    time_phase(PhaseKind::Build, || {
        let origin = Point3::new(x0, cy, cz);
        let rim: Wire = primitive::circle(
            Point3::new(x0, cy + radius, cz),
            origin,
            Vector3::unit_x(),
            division,
        );
        let base = builder::try_attach_plane(&[rim])
            .map_err(|error| format!("failed to attach planar cap to X cylinder: {error:?}"))?;
        Ok(builder::extrude(&base, Vector3::unit_x() * height))
    })
}

/// Checks topology, orientation, non-emptiness and tessellation volume.
pub fn assert_valid_solid(
    label: &str,
    solid: &Solid,
    expected_volume: f64,
    relative_volume_tolerance: f64,
    mesh_tolerance: f64,
) -> Result<(), String> {
    let volume = verified_volume(label, solid, mesh_tolerance)?;
    let allowed = relative_volume_tolerance * expected_volume.abs().max(1.0);
    if (volume - expected_volume).abs() > allowed {
        return Err(format!(
            "{label}: tessellated volume {volume:.9}, expected {expected_volume:.9} (allowed delta {allowed:.3e})"
        ));
    }
    Ok(())
}

/// Result of the topology, orientation and geometry checks on one solid.
pub struct SolidAudit {
    /// Tessellated mesh volume.
    pub volume: f64,
    /// Whether every edge's curve endpoints match its vertices.
    pub geometrically_consistent: bool,
}

/// Runs the topology, orientation, geometry and non-emptiness checks and
/// reports the tessellated volume plus the geometric consistency flag.
pub fn audit_solid(label: &str, solid: &Solid, mesh_tolerance: f64) -> Result<SolidAudit, String> {
    // Checked last in `verified_volume`, but cheap enough to sample here.
    let geometrically_consistent = solid.is_geometric_consistent();
    if solid.boundaries().is_empty() {
        return Err(format!(
            "{label}: boolean returned a solid with no boundary shells"
        ));
    }
    let topology = truck_craft_verify::topo_audit(solid.boundaries(), None);
    if let Some(message) = topology.failure_message(label) {
        return Err(message);
    }
    let mesh = time_phase(PhaseKind::Tess, || {
        solid.triangulation(mesh_tolerance).to_polygon()
    });
    let triangles = mesh.faces().triangle_iter().count();
    record_solid_metrics(solid, triangles);
    let triangle_mesh = TriangleMesh {
        vertices: mesh
            .positions()
            .iter()
            .map(|point| [point.x, point.y, point.z])
            .collect(),
        triangles: mesh
            .faces()
            .triangle_iter()
            .map(|triangle| triangle.map(|vertex| vertex.pos))
            .collect(),
    };
    verify_shells_with_geometry(solid.boundaries(), &triangle_mesh, mesh_tolerance)
        .map_err(|error| {
            format!(
                "{label}: TCB geometric verification failed: {error} (max_edge_face_deviation={:.3e}, max_vertex_edge_deviation={:.3e}, self_intersection_count={})",
                error
                    .receipt
                    .max_edge_face_deviation
                    .unwrap_or(f64::INFINITY),
                error
                    .receipt
                    .max_vertex_edge_deviation
                    .unwrap_or(f64::INFINITY),
                error.receipt.self_intersection_count.unwrap_or(usize::MAX)
            )
        })?;
    for (index, shell) in solid.boundaries().iter().enumerate() {
        let condition = shell.shell_condition();
        if condition != ShellCondition::Closed {
            return Err(format!(
                "{label}: shell {index} is {condition:?}, expected Closed"
            ));
        }
    }
    if triangles == 0 {
        return Err(format!("{label}: tessellation produced no triangles"));
    }
    let volume = mesh.volume();
    if !volume.is_finite() {
        return Err(format!(
            "{label}: tessellated volume is not finite ({volume})"
        ));
    }
    Ok(SolidAudit {
        volume,
        geometrically_consistent,
    })
}

/// Runs the topology, orientation, geometry and non-emptiness checks and
/// returns the tessellated mesh volume.
pub fn verified_volume(label: &str, solid: &Solid, mesh_tolerance: f64) -> Result<f64, String> {
    if !solid.is_geometric_consistent() {
        return Err(format!("{label}: geometric consistency check failed"));
    }
    Ok(audit_solid(label, solid, mesh_tolerance)?.volume)
}

/// Tessellates a solid into the position-indexed triangle mesh used by the
/// winding and watertightness checks.
pub fn triangle_mesh(solid: &Solid, tolerance: f64) -> TriangleMesh {
    let polygon = time_phase(PhaseKind::Tess, || {
        solid.triangulation(tolerance).to_polygon()
    });
    TriangleMesh {
        vertices: polygon
            .positions()
            .iter()
            .map(|point| [point.x, point.y, point.z])
            .collect(),
        triangles: polygon
            .faces()
            .triangle_iter()
            .map(|triangle| triangle.map(|vertex| vertex.pos))
            .collect(),
    }
}

/// Runs the Antipodal winding probes on a tessellated solid.
///
/// The caller's chord tolerance is capped by the scale-relative tolerance of
/// the solid, so a small part is not probed on a coarse absolute mesh.
/// Fails when the winding field is non-integer (open shell), negative
/// (flipped shell) or larger than one (nested shells).
pub fn audit_winding(
    label: &str,
    solid: &Solid,
    tolerance: f64,
) -> Result<AntipodalWindingReport, String> {
    let tolerance = tolerance.min(scale_relative_tolerance(solid_extent(solid)));
    let mesh = triangle_mesh(solid, tolerance);
    let report = time_phase(PhaseKind::Gwn, || antipodal_winding_report(&mesh, 0.0, 256));
    if !report.is_consistent(0.05) {
        return Err(format!(
            "{label}: Antipodal GWN check failed at chord {tolerance:.3e}: {report:?}"
        ));
    }
    let purity = audit_winding_purity(&mesh, 0x4757_4e50_5552_4954);
    if let Some(signature) = purity.primary_signature() {
        return Err(format!(
            "[{}] {label}: winding purity audit failed: {purity:?}",
            signature.code()
        ));
    }
    Ok(report)
}

/// Bounding-box diagonal of a solid, from its boundary vertices.
pub fn solid_extent(solid: &Solid) -> f64 {
    let (min, max) = solid.vertex_iter().fold(
        ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        |(min, max), vertex| {
            let point = vertex.point();
            let coordinates = [point.x, point.y, point.z];
            (
                std::array::from_fn(|axis| min[axis].min(coordinates[axis])),
                std::array::from_fn(|axis| max[axis].max(coordinates[axis])),
            )
        },
    );
    (0..3)
        .map(|axis| (max[axis] - min[axis]).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Complete independent audit used by the vertex-blend cases.
pub struct VertexBlendAudit {
    /// TCB volume and geometric-consistency flag.
    pub solid: SolidAudit,
    /// Antipodal winding probes on the tessellated solid.
    pub winding: AntipodalWindingReport,
    /// Shared-edge watertightness of the tessellated solid.
    pub watertightness: WatertightnessReport,
    /// Non-adjacent mesh triangle intersections.
    pub self_intersections: usize,
    /// Number of tessellation triangles.
    pub triangles: usize,
}

/// Runs TCB, Antipodal GWN, shared-edge watertightness and SI on a solid.
pub fn audit_vertex_blend(
    label: &str,
    solid: &Solid,
    mesh_tolerance: f64,
) -> Result<VertexBlendAudit, String> {
    let mesh_tolerance = mesh_tolerance.min(scale_relative_tolerance(solid_extent(solid)));
    let solid_audit = audit_solid(label, solid, mesh_tolerance)?;
    let raw_mesh = triangle_mesh(solid, mesh_tolerance);
    let mesh = weld_triangle_mesh(&raw_mesh, mesh_tolerance * 0.05);
    let winding = time_phase(PhaseKind::Gwn, || antipodal_winding_report(&mesh, 0.0, 256));
    if !winding.is_consistent(0.05) {
        return Err(format!("{label}: Antipodal GWN failed: {winding:?}"));
    }
    let watertightness = shared_edge_watertightness(&mesh, mesh_tolerance);
    if !watertightness.is_watertight() {
        return Err(format!(
            "{label}: shared-edge watertightness failed: {watertightness:?}"
        ));
    }
    let self_intersections = self_intersection_count(&mesh, mesh_tolerance);
    if self_intersections > 0 {
        return Err(format!(
            "{label}: {self_intersections} self-intersecting triangle pairs"
        ));
    }
    Ok(VertexBlendAudit {
        solid: solid_audit,
        winding,
        watertightness,
        self_intersections,
        triangles: mesh.triangles.len(),
    })
}

/// Returns each edge of a shell once, in shell iteration order.
pub fn unique_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known| known.id() == edge.id()) {
            edges.push(edge);
        }
        edges
    })
}

/// Maps a boolean error into a short failure string.
pub fn describe_error(error: &ShapeOpsError) -> String {
    error.to_string()
}

/// Runs `task` under a wall-clock budget, returning an error if it does not
/// finish in time.
///
/// Native builds run the task on a worker thread so a stalled kernel call
/// cannot hold a case past the budget; a timed-out thread is abandoned and
/// ends when the case worker process exits. WebAssembly targets run the task
/// inline because they have no threads.
#[cfg(not(target_arch = "wasm32"))]
pub fn with_time_budget<T, E, F>(
    label: &str,
    budget: std::time::Duration,
    task: F,
) -> Result<T, String>
where
    F: FnOnce() -> Result<T, E> + Send + 'static,
    T: Send + 'static,
    E: std::fmt::Display + Send + 'static,
{
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("bench-budget".to_owned())
        .spawn(move || {
            let _ = sender.send(task().map_err(|error| error.to_string()));
        })
        .map_err(|error| format!("{label}: could not spawn budgeted task: {error}"))?;
    match receiver.recv_timeout(budget) {
        Ok(result) => result,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err(format!(
            "{label}: exceeded the {:.1} s work budget",
            budget.as_secs_f64()
        )),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            Err(format!("{label}: budgeted task exited without a result"))
        }
    }
}

/// Runs `task` inline on WebAssembly, which has no threads.
#[cfg(target_arch = "wasm32")]
pub fn with_time_budget<T, E, F>(
    label: &str,
    _budget: std::time::Duration,
    task: F,
) -> Result<T, String>
where
    F: FnOnce() -> Result<T, E>,
    E: std::fmt::Display,
{
    task().map_err(|error| format!("{label}: {error}"))
}

/// Writes one solid to STEP and re-imports it without the healing sweep.
pub(crate) fn step_roundtrip_clean(name: &str, solid: &Solid) -> Result<Solid, String> {
    let path = crate::cases::suite_g::write_step(name, solid)?;
    let step_text = std::fs::read_to_string(&path)
        .map_err(|error| format!("{name}: could not read exported STEP: {error}"))?;
    match truck_craft_verify::audit_step_independent_orientation(&step_text) {
        Ok(_) => {}
        Err(error) if error.is_unsupported() => {}
        Err(error) => {
            return Err(format!(
                "{name}: independent STEP orientation audit failed: {error}"
            ));
        }
    }
    let bodies = crate::step_load::load_step_bodies_clean(&path)?;
    if bodies.len() != 1 {
        return Err(format!(
            "{name}: STEP reload produced {} bodies, expected 1",
            bodies.len()
        ));
    }
    bodies
        .into_iter()
        .next()
        .ok_or_else(|| format!("{name}: STEP reload produced no body"))
}

/// Checks that the scale-relative Antipodal winding probes are clean and non-negative.
pub(crate) fn winding_field_status(solid: &Solid) -> (bool, Option<&'static str>) {
    let tolerance = 0.01_f64.min(scale_relative_tolerance(solid_extent(solid)));
    winding_field_status_with_tolerance(solid, tolerance)
}

/// Like [`winding_field_status`], with an explicit tessellation chord tolerance.
pub(crate) fn winding_field_status_with_tolerance(
    solid: &Solid,
    tolerance: f64,
) -> (bool, Option<&'static str>) {
    let raw = triangle_mesh(solid, tolerance);
    // Weld seam vertices so the triangle 2-chain cancels across face seams.
    let mesh = weld_triangle_mesh(&raw, tolerance * 0.05);
    let report = time_phase(PhaseKind::Gwn, || antipodal_winding_report(&mesh, 0.0, 256));
    let base_clean =
        report.is_consistent(0.05) && report.min_winding >= -0.05 && report.sampled_faces > 0;
    let purity = audit_winding_purity(&mesh, 0x4757_4e50_5552_4954);
    if let Some(signature) = purity.primary_signature() {
        return (false, Some(signature.code()));
    }
    if base_clean && purity.passed() {
        (true, None)
    } else {
        (false, Some(FailureTriage::WindingJumpBroken.code()))
    }
}

pub(crate) fn antipodal_is_clean(solid: &Solid) -> bool {
    winding_field_status(solid).0
}

/// Requires shared-edge watertightness 0/0/0 and zero self-intersections.
pub(crate) fn require_watertight_and_si(
    label: &str,
    solid: &Solid,
    tolerance: f64,
) -> Result<(), String> {
    let mesh = triangle_mesh(solid, tolerance);
    let welded = weld_triangle_mesh(&mesh, tolerance * 0.05);
    let water = shared_edge_watertightness(&welded, tolerance);
    if !water.is_watertight() {
        return Err(format!("{label}: watertightness failed: {water:?}"));
    }
    let intersections = self_intersection_count(&welded, tolerance);
    if intersections != 0 {
        return Err(format!("{label}: self-intersection count {intersections}"));
    }
    Ok(())
}

fn format_measurement_failure(
    label: &str,
    stage: &str,
    audit: &truck_craft_verify::MeasurementAudit,
) -> String {
    let measured = audit.measured.map_or_else(
        || "unmeasured".to_owned(),
        |measured| {
            format!(
                "volume={:.12}, area={:.12}",
                measured.volume, measured.surface_area
            )
        },
    );
    format!(
        "{label}: {stage} measurement audit failed at relative tolerance {:.0e} ({measured}): {}",
        audit.tolerance,
        audit.failures.join("; ")
    )
}

/// Runs the 1e-6 measurement audit on the solid and its clean STEP reload, plus GWN.
pub(crate) fn verify_step_reload_audit(
    label: &str,
    name: &str,
    solid: &Solid,
    reference: &MeasurementReference,
    tolerance: f64,
) -> Result<(), String> {
    let original = audit_solid_measurements(solid, reference, tolerance);
    if !original.passed {
        return Err(format_measurement_failure(label, "in-memory", &original));
    }
    if original
        .measured
        .is_some_and(|measured| !(measured.volume.is_finite() && measured.volume > 0.0))
    {
        return Err(format!("{label}: in-memory signed_volume is not positive"));
    }
    if !antipodal_is_clean(solid) {
        return Err(format!("{label}: in-memory antipodal-gwn is not clean"));
    }
    let reloaded = step_roundtrip_clean(name, solid)?;
    let audit = audit_solid_measurements(&reloaded, reference, tolerance);
    if !audit.passed {
        return Err(format_measurement_failure(label, "STEP reload", &audit));
    }
    if audit
        .measured
        .is_some_and(|measured| !(measured.volume.is_finite() && measured.volume > 0.0))
    {
        return Err(format!(
            "{label}: STEP reload signed_volume is not positive"
        ));
    }
    if !antipodal_is_clean(&reloaded) {
        return Err(format!("{label}: STEP reload antipodal-gwn is not clean"));
    }
    Ok(())
}

/// Measures a clean STEP reload as a fail-closed sweep candidate.
///
/// A STEP export/reload error is returned as `Err` (the caller may map it to
/// a silent-wrong candidate when the in-memory build returned `Ok`).
pub(crate) fn step_reload_boundary_candidate(
    label: &str,
    name: &str,
    solid: &Solid,
    expected: (f64, f64),
) -> Result<(BoundaryCandidate, (f64, f64)), String> {
    let reloaded =
        step_roundtrip_clean(name, solid).map_err(|error| format!("{label}: {error}"))?;
    let reference = MeasurementReference {
        volume: Some(expected.0),
        surface_area: Some(expected.1),
        centroid: None,
    };
    let audit = audit_solid_measurements(&reloaded, &reference, STEP_MEASUREMENT_TOLERANCE);
    let (gwn_clean, gwn_signature) = winding_field_status(&reloaded);
    let over_faceted = current_case_metrics().and_then(|metrics| {
        over_faceted_signature(
            metrics.output_face_count,
            metrics.output_triangle_count.unwrap_or(0),
            None,
        )
    });
    let candidate = audit.measured.map_or_else(
        || BoundaryCandidate::new(f64::NAN, f64::NAN, false),
        |measured| {
            let signature = over_faceted.or(gwn_signature);
            BoundaryCandidate::new(
                measured.volume,
                measured.surface_area,
                audit.zero_region_face_loops == 0 && gwn_clean && signature.is_none(),
            )
            .with_failure_signature(signature)
        },
    );
    Ok((candidate, expected))
}

/// Like [`step_reload_boundary_candidate`], with an explicit mesh tolerance
/// for the reloaded watertightness, self-intersection and winding-purity
/// checks so thin-wall cases are audited at a chord compatible with the gap.
pub(crate) fn step_reload_boundary_candidate_with_mesh_tolerance(
    label: &str,
    name: &str,
    solid: &Solid,
    expected: (f64, f64),
    mesh_tolerance: f64,
    expected_faces: Option<usize>,
) -> Result<(BoundaryCandidate, (f64, f64)), String> {
    let reloaded =
        step_roundtrip_clean(name, solid).map_err(|error| format!("{label}: {error}"))?;
    let reference = MeasurementReference {
        volume: Some(expected.0),
        surface_area: Some(expected.1),
        centroid: None,
    };
    let audit = audit_solid_measurements(&reloaded, &reference, STEP_MEASUREMENT_TOLERANCE);
    let (gwn_clean, gwn_signature) = winding_field_status_with_tolerance(&reloaded, mesh_tolerance);
    let watertight_signature = require_watertight_and_si(label, &reloaded, mesh_tolerance)
        .err()
        .map(|_| FailureTriage::SilentWrongBoundary.code());
    let over_faceted = current_case_metrics().and_then(|metrics| {
        over_faceted_signature(
            metrics.output_face_count,
            metrics.output_triangle_count.unwrap_or(0),
            expected_faces,
        )
    });
    let candidate = audit.measured.map_or_else(
        || BoundaryCandidate::new(f64::NAN, f64::NAN, false),
        |measured| {
            let signature = over_faceted.or(gwn_signature).or(watertight_signature);
            BoundaryCandidate::new(
                measured.volume,
                measured.surface_area,
                audit.zero_region_face_loops == 0 && gwn_clean && signature.is_none(),
            )
            .with_failure_signature(signature)
        },
    );
    Ok((candidate, expected))
}

/// Measures an in-memory solid as a fail-closed sweep candidate.
pub(crate) fn solid_boundary_candidate(
    solid: &Solid,
    expected: (f64, f64),
) -> (BoundaryCandidate, (f64, f64)) {
    solid_boundary_candidate_with_expectation(solid, expected, None)
}

/// Like [`solid_boundary_candidate`], with an optional analytic face budget.
pub(crate) fn solid_boundary_candidate_with_expectation(
    solid: &Solid,
    expected: (f64, f64),
    expected_faces: Option<usize>,
) -> (BoundaryCandidate, (f64, f64)) {
    let reference = MeasurementReference {
        volume: Some(expected.0),
        surface_area: Some(expected.1),
        centroid: None,
    };
    let audit = audit_solid_measurements(solid, &reference, STEP_MEASUREMENT_TOLERANCE);
    let (gwn_clean, gwn_signature) = winding_field_status(solid);
    let over_faceted = current_case_metrics().and_then(|metrics| {
        over_faceted_signature(
            metrics.output_face_count,
            metrics.output_triangle_count.unwrap_or(0),
            expected_faces,
        )
    });
    let candidate = audit.measured.map_or_else(
        || BoundaryCandidate::new(f64::NAN, f64::NAN, false),
        |measured| {
            let signature = over_faceted.or(gwn_signature);
            BoundaryCandidate::new(
                measured.volume,
                measured.surface_area,
                audit.zero_region_face_loops == 0 && gwn_clean && signature.is_none(),
            )
            .with_failure_signature(signature)
        },
    );
    (candidate, expected)
}

/// Returns a skip result with a stable reason.
pub fn skip(reason: &str) -> Result<(), String> {
    Err(format!("SKIP: {reason}"))
}

/// Marker used by cases that need an external corpus.
pub fn external_corpus_skip(name: &str) -> Result<(), String> {
    skip(&format!(
        "{name} is not fetched; run the corpus fetch script before enabling this case"
    ))
}
