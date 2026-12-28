//! Mutation sanity checks proving the verification oracles reject broken outputs.

use truck_craft_geometry::prelude::{Line, Plane, Point3};
use truck_craft_topology::{Edge, Face, Shell, Vertex, wire};
use truck_craft_verify::{
    BoundaryCandidate, FailureTriage, METAMORPHIC_EULER_DEGREES, MeasurementReference,
    MetamorphicTransform, STEP_MEASUREMENT_TOLERANCE, TriangleMesh, antipodal_winding_report,
    audit_fail_closed_sweep, audit_fillet_c1_tangency, audit_measurements,
    audit_step_independent_orientation, audit_winding_purity, measure_triangle_mesh,
    shared_edge_watertightness, unmatched_triangle_edge_count, zero_area_face_count,
};

fn cube_mesh() -> TriangleMesh {
    TriangleMesh {
        vertices: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        triangles: vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
    }
}

fn reference_from(mesh: &TriangleMesh) -> MeasurementReference {
    let measured = measure_triangle_mesh(mesh).expect("valid cube mesh");
    MeasurementReference {
        volume: Some(measured.volume),
        surface_area: Some(measured.surface_area),
        centroid: Some(measured.centroid),
    }
}

#[test]
fn mutation_01_flipped_face_is_caught_by_gwn_and_signed_volume() {
    let base = cube_mesh();
    let base_measured = measure_triangle_mesh(&base).expect("base measured");
    let mut mutant = base.clone();
    mutant.triangles[0].swap(1, 2);
    let mutant_measured = measure_triangle_mesh(&mutant).expect("mutant measured");
    let report = antipodal_winding_report(&mutant, 0.0, 256);
    let caught = !report.is_consistent(0.05)
        || mutant_measured.volume.to_bits() != base_measured.volume.to_bits();
    assert!(
        caught,
        "flipped face was not caught: report={report:?}, base={base_measured:?}, mutant={mutant_measured:?}"
    );
    assert!(!report.is_consistent(0.05), "GWN must reject flipped face");
    assert_ne!(
        mutant_measured.volume.to_bits(),
        base_measured.volume.to_bits(),
        "signed volume must change"
    );
}

#[test]
fn mutation_02_vertex_shift_1e5_is_caught_by_measurement_audit() {
    let base = cube_mesh();
    let reference = reference_from(&base);
    let mut mutant = base.clone();
    mutant.vertices[6][0] += 1.0e-5;
    let measured = measure_triangle_mesh(&mutant).expect("mutant measured");
    let audit = audit_measurements(&measured, &reference, STEP_MEASUREMENT_TOLERANCE);
    assert!(!audit.passed, "1e-5 vertex shift was not caught: {audit:?}");
    assert!(
        audit
            .volume_relative_error
            .is_some_and(|error| error > STEP_MEASUREMENT_TOLERANCE)
            || audit
                .surface_area_relative_error
                .is_some_and(|error| error > STEP_MEASUREMENT_TOLERANCE),
        "volume or area relative error must exceed 1e-6"
    );
}

#[test]
fn mutation_03_measure_scaled_by_10001_is_caught() {
    let base = cube_mesh();
    let reference = reference_from(&base);
    let measured = measure_triangle_mesh(&base).expect("base measured");
    let mutant = truck_craft_verify::MeasuredProperties {
        volume: measured.volume * 1.0001,
        surface_area: measured.surface_area * 1.0001,
        centroid: measured.centroid,
    };
    let audit = audit_measurements(&mutant, &reference, STEP_MEASUREMENT_TOLERANCE);
    assert!(!audit.passed, "1.0001 measure scaling was not caught");
    assert!(audit.volume_relative_error.expect("volume error") > STEP_MEASUREMENT_TOLERANCE);
    assert!(audit.surface_area_relative_error.expect("area error") > STEP_MEASUREMENT_TOLERANCE);
}

#[test]
fn mutation_04_zero_area_face_is_caught_by_zero_area_count_and_triage() {
    let points = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(2.0, 0.0, 0.0),
    ];
    let vertices = Vertex::from_points(points);
    let edges = [
        Edge::new(&vertices[0], &vertices[1], Line(points[0], points[1])),
        Edge::new(&vertices[1], &vertices[2], Line(points[1], points[2])),
        Edge::new(&vertices[2], &vertices[0], Line(points[2], points[0])),
    ];
    let face = Face::new(vec![wire![&edges[0], &edges[1], &edges[2]]], ());
    let shell: truck_craft_topology::Shell<Point3, Line<Point3>, ()> = vec![face].into();
    let count = zero_area_face_count(&[shell], 8);
    assert_eq!(count, 1, "degenerate face count must be 1");
    let triage = FailureTriage::classify("zero-region face loop", Some(count));
    assert_eq!(triage, FailureTriage::DegenerateAxisFace);
}

#[test]
fn mutation_05_negative_signed_volume_is_caught_by_sweep() {
    let report = audit_fail_closed_sweep(&[1.0], 1.0e-6, |_| {
        Ok((BoundaryCandidate::new(-1.0, 6.0, true), (1.0, 6.0)))
    })
    .expect("sweep");
    assert!(!report.passed());
    assert_eq!(report.silent_wrong(), 1);
    let message = report
        .failure_message("mutant")
        .expect("silent wrong message");
    assert!(message.starts_with("[SILENT_WRONG_BOUNDARY] "));
    assert_eq!(
        FailureTriage::classify(&message, None),
        FailureTriage::SilentWrongBoundary
    );
}

#[test]
fn mutation_06_scale_rigid_violation_is_caught_by_metamorphic_helper() {
    let base = cube_mesh();
    let transform = MetamorphicTransform::from_euler_degrees(
        [13.0, -7.0, 22.0],
        METAMORPHIC_EULER_DEGREES,
        2.0,
    )
    .expect("valid transform");
    let moved = transform.apply_mesh(&base).expect("moved mesh");
    let valid_error = transform
        .scale_rigid_invariant_error(&base, &moved)
        .expect("valid invariant error");
    assert!(
        valid_error <= 1.0e-12,
        "clean transform should be invariant, got {valid_error}"
    );
    let mut mutant = moved.clone();
    mutant.vertices[6][0] += 0.05;
    let mutant_error = transform
        .scale_rigid_invariant_error(&base, &mutant)
        .expect("mutant invariant error");
    assert!(
        mutant_error > 1.0e-4,
        "metamorphic helper failed to reject mutant: {mutant_error}"
    );
}

#[test]
fn mutation_07_doubled_shell_is_caught_as_double_cover_overlap() {
    let base = cube_mesh();
    let valid = audit_winding_purity(&base, 0x4d55_5441_4e54_3037);
    assert!(valid.passed(), "clean cube purity must pass: {valid:?}");
    let mut mutant = base.clone();
    let duplicated = mutant.triangles.clone();
    mutant.triangles.extend(duplicated);
    let report = audit_winding_purity(&mutant, 0x4d55_5441_4e54_3037);
    assert!(!report.passed(), "doubled shell was not caught: {report:?}");
    assert!(
        report.double_cover_samples > 0,
        "doubled shell must report DOUBLE_COVER_OVERLAP: {report:?}"
    );
    assert_eq!(
        report.primary_signature(),
        Some(FailureTriage::DoubleCoverOverlap)
    );
}

#[test]
fn mutation_08_all_faces_flipped_is_caught_as_inverted_shell() {
    let base = cube_mesh();
    let mut mutant = base.clone();
    mutant
        .triangles
        .iter_mut()
        .for_each(|triangle| triangle.swap(1, 2));
    let report = audit_winding_purity(&mutant, 0x4d55_5441_4e54_3038);
    assert!(
        !report.passed(),
        "inverted shell was not caught: {report:?}"
    );
    assert!(
        report.inverted_samples > 0,
        "inverted shell must report INVERTED_SHELL: {report:?}"
    );
    assert_eq!(
        report.primary_signature(),
        Some(FailureTriage::InvertedShell)
    );
}

#[test]
fn mutation_09_broken_fillet_tangency_is_caught() {
    fn strip_shell(tilt: f64) -> Shell<Point3, Line<Point3>, Plane> {
        let points = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 10.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0, 10.0, tilt),
            Point3::new(10.0, 0.0, tilt),
        ];
        let vertices = Vertex::from_points(points);
        let shared = Edge::new(&vertices[0], &vertices[1], Line(points[0], points[1]));
        let edge =
            |a: usize, b: usize| Edge::new(&vertices[a], &vertices[b], Line(points[a], points[b]));
        let face0 = Face::new(
            vec![wire![&shared, &edge(1, 2), &edge(2, 3), &edge(3, 0),]],
            Plane::new(points[0], points[1], points[2]),
        );
        let face1 = Face::new(
            vec![wire![&shared, &edge(1, 4), &edge(4, 5), &edge(5, 0),]],
            Plane::new(points[0], points[1], points[4]),
        );
        vec![face0, face1].into()
    }

    let clean = strip_shell(0.0);
    let clean_report =
        audit_fillet_c1_tangency(std::slice::from_ref(&clean), 8, 0.035, |_: &Plane| true);
    assert!(
        clean_report.passed(),
        "tangent strip must pass C1 audit: {clean_report:?}"
    );
    let broken = strip_shell(4.0);
    let report =
        audit_fillet_c1_tangency(std::slice::from_ref(&broken), 8, 0.035, |_: &Plane| true);
    assert!(
        !report.passed(),
        "broken-angle fillet face was not caught: {report:?}"
    );
    assert_eq!(report.edges, 1);
    assert!(report.violating_edges > 0, "{report:?}");
    assert!(report.max_angle_radians > 0.1, "{report:?}");
}

#[test]
fn mutation_10_unwelded_periodic_seam_is_caught() {
    let base = cube_mesh();
    assert!(
        shared_edge_watertightness(&base, 1.0e-9).is_watertight(),
        "clean cube must be watertight"
    );
    let mut mutant = base.clone();
    let seam = [[1, 2, 6, 5], [8, 9, 10, 11]];
    let mut remap = [0usize; 12];
    remap
        .iter_mut()
        .enumerate()
        .for_each(|(index, slot)| *slot = index);
    seam[0]
        .iter()
        .zip(seam[1].iter())
        .for_each(|(&old, &new)| remap[old] = new);
    let seam_vertices = [
        base.vertices[1],
        base.vertices[2],
        base.vertices[6],
        base.vertices[5],
    ];
    mutant.vertices.extend(seam_vertices);
    for triangle in mutant.triangles.iter_mut().skip(6).take(2) {
        triangle
            .iter_mut()
            .for_each(|vertex| *vertex = remap[*vertex]);
    }
    let report = shared_edge_watertightness(&mutant, 1.0e-9);
    assert!(
        !report.is_watertight(),
        "unwelded seam must be open: {report:?}"
    );
    assert!(
        report.open_boundary_edges >= 4,
        "seam must expose open boundary edges: {report:?}"
    );
    assert!(unmatched_triangle_edge_count(&mutant) > 0);
}

const CUBE_STEP_TEXT: &str = include_str!("cube_step_fixture.txt");

fn flip_step_entity_boolean(
    step_text: &str,
    entity_kind: &str,
    from: &str,
    to: &str,
) -> (String, usize) {
    let marker = format!("= {entity_kind}(");
    let mut changed = 0usize;
    let rewritten = step_text
        .lines()
        .map(|line| {
            if line.contains(&marker) && line.contains(from) {
                changed += 1;
                line.replace(from, to)
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    (rewritten, changed)
}

#[test]
fn mutation_11_flipped_step_orientation_is_caught_independently() {
    let clean = audit_step_independent_orientation(CUBE_STEP_TEXT)
        .expect("clean exported cube STEP must pass independent orientation audit");
    assert!(
        (clean.signed_volume - 1.0).abs() < 1.0e-9,
        "clean cube signed volume must be 1, got {}",
        clean.signed_volume
    );
    assert_eq!(clean.faces, 6);
    assert_eq!(clean.shells, 1);

    let (flipped_same_sense, same_sense_flips) =
        flip_step_entity_boolean(CUBE_STEP_TEXT, "ADVANCED_FACE", ".T.", ".F.");
    assert_eq!(same_sense_flips, 6);
    let error = audit_step_independent_orientation(&flipped_same_sense)
        .expect_err("flipped ADVANCED_FACE same_sense flags must be rejected");
    let message = error.to_string();
    assert!(
        message.contains("STEP_INVERTED") || message.contains("inside-out"),
        "flipped same_sense error must carry an inverted signature: {message}"
    );
    assert_eq!(
        FailureTriage::classify(&message, None),
        FailureTriage::StepInverted
    );

    let (flipped_bounds, bound_flips) =
        flip_step_entity_boolean(CUBE_STEP_TEXT, "FACE_BOUND", ".T.", ".F.");
    assert_eq!(bound_flips, 6);
    let error = audit_step_independent_orientation(&flipped_bounds)
        .expect_err("flipped FACE_BOUND orientation flags must be rejected");
    let message = error.to_string();
    assert!(
        message.contains("STEP_INVERTED") || message.contains("inside-out"),
        "flipped FACE_BOUND error must carry an inverted signature: {message}"
    );
    assert_eq!(
        FailureTriage::classify(&message, None),
        FailureTriage::StepInverted
    );
}
