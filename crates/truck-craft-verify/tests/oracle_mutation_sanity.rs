//! Mutation sanity checks proving the verification oracles reject broken outputs.

use truck_craft_geometry::prelude::{Line, Plane, Point3};
use truck_craft_topology::{Edge, Face, Shell, Vertex, wire};
use truck_craft_verify::trimmed_oracle::{
    Bezier2D, Containment2D, Loop2D, PeriodicDomain, Point2, TrimOracleError,
    audit_trim_mesh_agreement, bao_winding_number, detect_pcurve_self_intersection,
};
use truck_craft_verify::{
    BoundaryCandidate, FailureTriage, METAMORPHIC_EULER_DEGREES, MeasurementReference,
    MetamorphicTransform, SI_EXACT, STEP_MEASUREMENT_TOLERANCE, SemanticOracleError,
    SurfaceFamilyCounts, TriangleMesh, VolumeOperation, antipodal_winding_report,
    audit_analytic_surface_preservation, audit_fail_closed_sweep, audit_fillet_c1_tangency,
    audit_measurements, audit_operation_volume_sign, audit_prismatoid_volume,
    audit_steiner_minkowski_volume, audit_step_analytic_entities,
    audit_step_independent_orientation, audit_winding_purity, boundary_solid_angle_residual,
    exact_ray_winding, generalized_winding_number, measure_triangle_mesh, over_faceted_signature,
    self_intersection_count, shared_edge_watertightness, topo_audit, twisted_prismatoid_volume,
    unmatched_triangle_edge_count, winding_components, zero_area_face_count,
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

fn twisted_square_tower_mesh(twist_radians: f64) -> TriangleMesh {
    let half = 20.0_f64;
    let height = 100.0_f64;
    let base = [(-half, -half), (half, -half), (half, half), (-half, half)];
    let mut vertices = Vec::with_capacity(8);
    for (x, y) in base {
        vertices.push([x, y, 0.0]);
    }
    let (sin, cos) = twist_radians.sin_cos();
    for (x, y) in base {
        vertices.push([x * cos - y * sin, x * sin + y * cos, height]);
    }
    let mut triangles = vec![[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]];
    for index in 0..4 {
        let next = (index + 1) % 4;
        let bottom = [index, next];
        let top = [4 + index, 4 + next];
        triangles.push([bottom[0] as usize, bottom[1] as usize, top[1] as usize]);
        triangles.push([bottom[0] as usize, top[1] as usize, top[0] as usize]);
    }
    TriangleMesh {
        vertices,
        triangles,
    }
}

#[test]
fn mutation_12_twisted_loft_wrong_correspondence() {
    // mutant_twisted_loft_wrong_correspondence: shifting the top-section
    // cyclic correspondence by one vertex changes the effective twist from
    // 10.5 deg to -79.5 deg, inflating the volume by roughly 13% and moving
    // interior material away from the reference probe.
    let twist = 10.5_f64.to_radians();
    let correct = twisted_square_tower_mesh(twist);
    let wrong = twisted_square_tower_mesh(twist - std::f64::consts::FRAC_PI_2);
    let correct_measured = measure_triangle_mesh(&correct).expect("correct tower measures");
    let wrong_measured = measure_triangle_mesh(&wrong).expect("wrong tower measures");
    let ratio = wrong_measured.volume / correct_measured.volume;
    assert!(
        (1.10..=1.16).contains(&ratio),
        "wrong correspondence volume ratio {ratio:.4} is not near +13%"
    );
    let reference = MeasurementReference {
        volume: Some(correct_measured.volume),
        surface_area: Some(correct_measured.surface_area),
        centroid: Some(correct_measured.centroid),
    };
    let audit = audit_measurements(&wrong_measured, &reference, STEP_MEASUREMENT_TOLERANCE);
    assert!(
        !audit.passed,
        "wrong twisted-loft correspondence must fail the 1e-6 measurement oracle"
    );
    let mut probe_flipped = false;
    for x in -25..=25 {
        for y in -25..=25 {
            let probe = [f64::from(x), f64::from(y), 50.0];
            let w_correct = generalized_winding_number(&correct, probe);
            let w_wrong = generalized_winding_number(&wrong, probe);
            if (w_correct.round() - w_wrong.round()).abs() > 0.5 {
                probe_flipped = true;
                break;
            }
        }
        if probe_flipped {
            break;
        }
    }
    assert!(
        probe_flipped,
        "wrong twisted-loft correspondence must flip at least one interior/exterior probe"
    );
}

fn unit_sphere_mesh(divisions_u: usize, divisions_v: usize) -> TriangleMesh {
    let mut vertices = Vec::new();
    for iv in 0..=divisions_v {
        let v =
            -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * iv as f64 / divisions_v as f64;
        for iu in 0..divisions_u {
            let u = std::f64::consts::TAU * iu as f64 / divisions_u as f64;
            vertices.push([v.cos() * u.cos(), v.cos() * u.sin(), v.sin()]);
        }
    }
    let mut triangles = Vec::new();
    for iv in 0..divisions_v {
        for iu in 0..divisions_u {
            let next_u = (iu + 1) % divisions_u;
            let a = iv * divisions_u + iu;
            let b = iv * divisions_u + next_u;
            let c = (iv + 1) * divisions_u + iu;
            let d = (iv + 1) * divisions_u + next_u;
            triangles.push([a, b, c]);
            triangles.push([b, d, c]);
        }
    }
    TriangleMesh {
        vertices,
        triangles,
    }
}

#[test]
fn mutation_13_single_flipped_subface_small_delta() {
    // mutant_single_flipped_subface_small_delta: flip one small subface of a
    // curved grid while keeping the triangle count identical.
    let base = unit_sphere_mesh(24, 12);
    let base_measured = measure_triangle_mesh(&base).expect("base sphere measures");
    let mut mutant = base.clone();
    let flip_index = mutant.triangles.len() / 2;
    mutant.triangles[flip_index].swap(1, 2);
    assert_eq!(mutant.triangles.len(), base.triangles.len());
    let mutant_measured = measure_triangle_mesh(&mutant).expect("mutant sphere measures");
    let relative_delta =
        (mutant_measured.volume - base_measured.volume).abs() / base_measured.volume;
    assert!(
        (1.0e-3..=2.0e-2).contains(&relative_delta),
        "single-subface flip delta {relative_delta:.4} is not a small sub-percent perturbation"
    );
    let reference = MeasurementReference {
        volume: Some(base_measured.volume),
        surface_area: Some(base_measured.surface_area),
        centroid: Some(base_measured.centroid),
    };
    let audit = audit_measurements(&mutant_measured, &reference, STEP_MEASUREMENT_TOLERANCE);
    assert!(
        !audit.passed,
        "a single flipped subface must fail the measurement oracle"
    );
    let purity = audit_winding_purity(&mutant, 0x5355_4246_4143_4531);
    assert!(
        !purity.passed(),
        "a single flipped subface must fail GWN purity: {purity:?}"
    );
}

#[test]
fn mutation_14_over_faceted_sphere() {
    // mutant_over_faceted_sphere: a single spherical face shattered into 60
    // sub-faces must trip the OVER_FACETED signature.
    let signature = over_faceted_signature(60, 120, Some(1));
    assert_eq!(
        signature,
        Some(FailureTriage::OverFaceted.code()),
        "60 sub-faces for a 1-face sphere must be rejected"
    );
    assert_eq!(
        FailureTriage::classify("[OVER_FACETED] 60 faces for expected 1", None),
        FailureTriage::OverFaceted
    );
    assert_eq!(over_faceted_signature(1, 120, Some(1)), None);
}

const SPHERE_STEP_SNIPPET: &str =
    "ISO-10303-21;\nDATA;\n#1 = SPHERICAL_SURFACE('', #2, 5.0);\nENDSEC;\nEND-ISO-10303-21;\n";

#[test]
fn mutation_15_step_analytic_downgrade() {
    // mutant_step_analytic_downgrade: keep analytic sphere entity in the
    // clean STEP, then replace it with a B-spline surface and require the
    // STEP_ENTITY_LOSS guard.
    let clean_entities = audit_step_analytic_entities(SPHERE_STEP_SNIPPET, &["SPHERICAL_SURFACE"])
        .expect("clean analytic sphere STEP must keep SPHERICAL_SURFACE");
    assert_eq!(clean_entities.counts.get("SPHERICAL_SURFACE"), Some(&1));
    let downgraded =
        SPHERE_STEP_SNIPPET.replace("SPHERICAL_SURFACE", "B_SPLINE_SURFACE_WITH_KNOTS");
    let error = audit_step_analytic_entities(&downgraded, &["SPHERICAL_SURFACE"])
        .expect_err("downgraded B-spline sphere must raise STEP_ENTITY_LOSS");
    assert!(
        error.contains("STEP_ENTITY_LOSS"),
        "downgrade error must carry STEP_ENTITY_LOSS: {error}"
    );
    assert_eq!(
        FailureTriage::classify(&error, None),
        FailureTriage::StepEntityLoss
    );
}

/// WHY: A twisted 45-degree loft can pass loose 2--3% checks while carrying a
/// +0.022% silent volume drift that `cad-acid-tests` flags as WRONG RESULT.
/// ROOT CAUSE: The generalized loft/holdout oracle accepted a 2e-2 relative
/// volume envelope instead of the closed-form prismatoid `1e-4` envelope.
/// INVARIANT: Any prismatoid volume above `1e-4` relative error must fail with
/// `SILENT_WRONG_BOUNDARY`, never return Ok.
/// GENERALIZATION: Applies to every square-to-square twisted prismatoid with a
/// closed-form `h * s^2 * (2 + cos(theta)) / 3` volume.
#[test]
fn mutation_16_twisted_loft_subtle_volume_drift_is_caught() {
    let twist = 45.0_f64.to_radians();
    let expected = twisted_prismatoid_volume(100.0, 40.0, twist);
    let clean = audit_prismatoid_volume(expected, expected);
    assert!(
        clean.passed,
        "clean prismatoid must pass 1e-4 audit: {clean:?}"
    );

    let drifted_volume = expected * 1.00022;
    let drifted = audit_prismatoid_volume(drifted_volume, expected);
    assert!(
        !drifted.passed,
        "+0.022% volume drift was not caught at 1e-4: {drifted:?}"
    );
    let message = drifted
        .failure_message("loft/prismatoid_45deg_precision")
        .expect("failure message");
    assert!(message.starts_with("[SILENT_WRONG_BOUNDARY] "), "{message}");
    assert_eq!(
        FailureTriage::classify(&message, None),
        FailureTriage::SilentWrongBoundary
    );
    let repro = drifted
        .minimized_repro("loft/prismatoid_45deg_precision", 0x1616)
        .expect("minimized repro");
    assert_eq!(repro.signature, "SILENT_WRONG_BOUNDARY");
    assert_eq!(repro.seed, 0x1616);
}

/// WHY: A convex edge fillet that reports a positive volume gain or removes
/// far more than the radius-based geometric bound is silently wrong even when
/// the shell closes cleanly.
/// ROOT CAUSE: Structural audits checked shell closedness/GWN but did not
/// verify the sign or magnitude of `V_after - V_before` per operator class.
/// INVARIANT: `audit_operation_volume_sign` must reject inconsistent solids,
/// wrong signs and deltas beyond `radius^2 * edge_length`.
/// GENERALIZATION: Every convex/concave fillet, chamfer and Boolean operator
/// with known operand volumes is checked by sign and geometric envelope.
#[test]
fn mutation_17_fillet_wrong_volume_sign_is_caught() {
    let operation = VolumeOperation::ConvexFillet {
        radius: 1.0,
        edge_length: 10.0,
    };
    let clean = audit_operation_volume_sign(operation, 1000.0, 996.0, true);
    assert!(clean.passed, "clean convex fillet must pass: {clean:?}");

    let wrong_sign = audit_operation_volume_sign(operation, 1000.0, 1001.0, true);
    assert!(
        !wrong_sign.passed,
        "convex fillet volume gain was not caught: {wrong_sign:?}"
    );
    let message = wrong_sign
        .failure_message("mutation_17_fillet")
        .expect("failure message");
    assert!(message.starts_with("[SILENT_WRONG_BOUNDARY] "), "{message}");
    assert!(message.contains("vol_delta=+1.000000"), "{message}");
    assert_eq!(
        FailureTriage::classify(&message, None),
        FailureTriage::SilentWrongBoundary
    );

    let excessive = audit_operation_volume_sign(operation, 1000.0, 900.0, true);
    assert!(
        !excessive.passed,
        "convex fillet beyond radius bound was not caught: {excessive:?}"
    );
    let inconsistent = audit_operation_volume_sign(operation, 1000.0, 996.0, false);
    assert!(!inconsistent.passed, "inconsistent solid must fail closed");
}

/// WHY: Near-coplanar and grazing triangle pairs can be misclassified by a
/// floating-point narrow phase, hiding a self-intersection that corrupts every
/// downstream solid measure.
/// ROOT CAUSE: The old triangle-intersection narrow phase used slack-based
/// orientation tests that lose the exact sign when coordinates cancel.
/// INVARIANT: `SI_EXACT` must be true and `self_intersection_count` must count
/// coplanar overlap, grazing contact and straddling crossing exactly, while
/// clean disjoint triangles stay at zero.
/// GENERALIZATION: Applies to every non-adjacent triangle pair regardless of
/// orientation, scale or coplanarity.
#[test]
fn mutation_19_si_exact_grazing_coplanar_is_caught() {
    const {
        assert!(
            SI_EXACT,
            "exact self-intersection narrow phase must be enabled"
        )
    };
    let coplanar = TriangleMesh {
        vertices: vec![
            [0.1, 0.1, 0.0],
            [0.7, 0.1, 0.0],
            [0.1, 0.7, 0.0],
            [0.2, 0.2, 0.0],
            [0.8, 0.2, 0.0],
            [0.2, 0.8, 0.0],
        ],
        triangles: vec![[0, 1, 2], [3, 4, 5]],
    };
    assert_eq!(
        self_intersection_count(&coplanar, 1.0e-12),
        1,
        "coplanar overlap must be counted exactly"
    );

    let grazing = TriangleMesh {
        vertices: vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 2.0, 0.0],
        ],
        triangles: vec![[0, 1, 2], [3, 4, 5]],
    };
    assert_eq!(
        self_intersection_count(&grazing, 1.0e-12),
        1,
        "grazing point contact must be counted exactly"
    );

    let disjoint = TriangleMesh {
        vertices: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        triangles: vec![[0, 1, 2], [3, 4, 5]],
    };
    assert_eq!(
        self_intersection_count(&disjoint, 1.0e-12),
        0,
        "disjoint triangles must stay clean"
    );
}

/// WHY: A ray through a vertex, edge or coplanar face is where naive
/// generalized winding numbers return NaN or a wrong half-integer and fake an
/// open shell, while an actual missing face must still be reported.
/// ROOT CAUSE: A fixed ray hits shared mesh edges and vertices exactly; without
/// symbolic perturbation and canonical welded keys, both hit tests and the
/// boundary line integral are ambiguous.
/// INVARIANT: `winding_components` must split every probe into an exact
/// integer `exact_ray_winding` plus a boundary residual that is zero for a
/// closed welded shell and nonzero when a face is removed.
/// GENERALIZATION: Every closed or open triangle mesh and every probe on a
/// face, edge, vertex or ray degeneracy is classified symbolically.
#[test]
fn mutation_20_exact_gwn_boundary_ray_degeneracy_is_caught() {
    let clean = cube_mesh();

    let interior = winding_components(&clean, [0.25, 0.25, 0.5]);
    assert_eq!(interior.exact_ray_winding, 1);
    assert!(
        interior.boundary_solid_angle_residual.abs() < 1.0e-12,
        "closed cube must have zero boundary residual: {interior:?}"
    );
    assert!((interior.winding() - 1.0).abs() < 1.0e-12);

    let corner_inside = winding_components(&clean, [0.0, 0.0, 0.5]);
    assert_eq!(corner_inside.exact_ray_winding, 1);
    let outside_edge = winding_components(&clean, [1.0, 0.0, 0.5]);
    assert_eq!(outside_edge.exact_ray_winding, 0);
    let top_face = winding_components(&clean, [0.25, 0.25, 1.0]);
    assert_eq!(
        top_face.exact_ray_winding, 0,
        "symbolic epsilon perturbs a top-face probe outside"
    );
    let bottom_face = winding_components(&clean, [0.25, 0.25, 0.0]);
    assert_eq!(
        bottom_face.exact_ray_winding, 1,
        "symbolic epsilon perturbs a bottom-face probe inside"
    );

    let mut welded = clean.clone();
    let seam_vertices = [
        clean.vertices[1],
        clean.vertices[2],
        clean.vertices[6],
        clean.vertices[5],
    ];
    welded.vertices.extend(seam_vertices);
    let remap = [8, 9, 10, 11];
    for triangle in welded.triangles.iter_mut().skip(6).take(2) {
        for vertex in triangle.iter_mut() {
            *vertex = match *vertex {
                1 => remap[0],
                2 => remap[1],
                6 => remap[2],
                5 => remap[3],
                other => other,
            };
        }
    }
    let welded_probe = winding_components(&welded, [0.75, 0.25, 0.75]);
    assert_eq!(welded_probe.exact_ray_winding, 1);
    assert!(
        welded_probe.boundary_solid_angle_residual.abs() < 1.0e-12,
        "duplicate seam vertices must weld to zero boundary: {welded_probe:?}"
    );

    let mut open = clean.clone();
    open.triangles.remove(2);
    let open_probe = winding_components(&open, [0.75, 0.25, 0.75]);
    assert_eq!(open_probe.exact_ray_winding, 0);
    assert!(
        open_probe.boundary_solid_angle_residual.is_finite()
            && open_probe.boundary_solid_angle_residual.abs() > 1.0e-3,
        "removed face must leave a detectable boundary residual: {open_probe:?}"
    );
    assert!(
        (open_probe.winding() - open_probe.winding().round()).abs() > 0.05,
        "open shell must not read as an exact integer: {open_probe:?}"
    );
    assert_eq!(exact_ray_winding(&open, [0.75, 0.25, 0.75]), 0);
    assert_eq!(
        boundary_solid_angle_residual(&open, [0.75, 0.25, 0.75]),
        open_probe.boundary_solid_angle_residual
    );
}

/// WHY: A shell with a dropped or extra handle can remain closed and oriented
/// while representing the wrong solid; only Euler-Poincare genus exposes the
/// topology error without meshing.
/// ROOT CAUSE: Existing shell checks tested closedness and orientation but
/// did not derive genus or compare it against an expected genus.
/// INVARIANT: `topo_audit` must return `Some(1)` for a closed torus, reject it
/// against `expected_genus = Some(0)` with `TOPO_GENUS_MISMATCH`, and report
/// open edges for a removed face.
/// GENERALIZATION: Every closed oriented manifold shell gets an exact
/// `V - E + sum(2 - loops)` characteristic and derived total genus.
#[test]
fn mutation_21_topo_audit_genus_mismatch_is_caught() {
    let rings_u = 4_usize;
    let rings_v = 4_usize;
    let vertices = Vertex::from_points(vec![(); rings_u * rings_v]);
    let horizontal: Vec<Vec<Edge<(), ()>>> = (0..rings_v)
        .map(|v| {
            (0..rings_u)
                .map(|u| {
                    let next = (u + 1) % rings_u;
                    Edge::new(
                        &vertices[v * rings_u + u],
                        &vertices[v * rings_u + next],
                        (),
                    )
                })
                .collect()
        })
        .collect();
    let vertical: Vec<Vec<Edge<(), ()>>> = (0..rings_v)
        .map(|v| {
            (0..rings_u)
                .map(|u| {
                    let next = (v + 1) % rings_v;
                    Edge::new(
                        &vertices[v * rings_u + u],
                        &vertices[next * rings_u + u],
                        (),
                    )
                })
                .collect()
        })
        .collect();
    let faces: Vec<Face<(), (), ()>> = (0..rings_v)
        .flat_map(|v| {
            let next_v = (v + 1) % rings_v;
            let horizontal = &horizontal;
            let vertical = &vertical;
            (0..rings_u).map(move |u| {
                let next_u = (u + 1) % rings_u;
                let boundary = wire![
                    &horizontal[v][u],
                    &vertical[v][next_u],
                    &horizontal[next_v][u].inverse(),
                    &vertical[v][u].inverse()
                ];
                Face::new(vec![boundary], ())
            })
        })
        .collect();
    let torus: Shell<(), (), ()> = faces.into();

    let clean = topo_audit(std::slice::from_ref(&torus), Some(1));
    assert!(clean.passed(1.0e-6), "genus-1 torus must pass: {clean:?}");
    assert_eq!(clean.genus, Some(1));

    let mismatch = topo_audit(std::slice::from_ref(&torus), Some(0));
    assert!(mismatch.genus_mismatch);
    assert!(!mismatch.passed(1.0e-6));
    assert_eq!(mismatch.genus, Some(1));
    assert_eq!(mismatch.euler_characteristic, 0);
    assert_eq!(
        mismatch.primary_signature(),
        Some(FailureTriage::TopoGenusMismatch)
    );
    let message = match mismatch.failure_message("mutation_21_torus") {
        Some(message) => message,
        None => panic!("genus mismatch must produce a failure message"),
    };
    assert!(message.starts_with("[TOPO_GENUS_MISMATCH] "), "{message}");
    assert_eq!(
        FailureTriage::classify(&message, None),
        FailureTriage::TopoGenusMismatch
    );

    let mut open_faces: Vec<Face<(), (), ()>> = torus.face_iter().cloned().collect();
    open_faces.pop();
    let open: Shell<(), (), ()> = open_faces.into();
    let open_report = topo_audit(std::slice::from_ref(&open), None);
    assert_eq!(open_report.open_edges, 4, "{open_report:?}");
    assert!(!open_report.passed(1.0e-6));
}

/// WHAT: A closed figure-eight p-curve built from rational quadratic arcs is
/// detected as self-intersecting at its center while winding is `+1` on the
/// left wing, `-1` on the right wing, and `0` outside.
/// WHY: A self-intersecting trim loop is an invalid p-curve that must be
/// rejected, while its winding field must remain mathematically exact.
/// ROOT CAUSE: A 2D oracle without exact segment intersection tests or without
/// Bao ellipse-bound winding cannot detect the crossing or classify both wings.
/// INVARIANT: `detect_pcurve_self_intersection` reports
/// `has_self_intersection == true` with `crossing_count >= 1`, and
/// `bao_winding_number` returns `Inside(1)`, `Inside(-1)`, `Outside`.
/// GENERALIZATION: GENERAL: applies to every self-intersecting closed 2D
/// Bezier trim loop.
#[test]
fn mutation_22_pcurve_self_intersect_figure8() {
    // mutant_pcurve_self_intersect_figure8: two tangent rational Bezier
    // circles traversed with opposite orientations, crossing at the origin.
    let weight = std::f64::consts::FRAC_1_SQRT_2;
    let arc = |start: Point2, control: Point2, end: Point2| Bezier2D {
        ctrl: vec![start, control, end],
        weights: Some(vec![1.0, weight, 1.0]),
    };
    let point = Point2::new;
    let loop2d = Loop2D {
        segments: vec![
            arc(point(0.0, 0.0), point(0.0, 1.0), point(-1.0, 1.0)),
            arc(point(-1.0, 1.0), point(-2.0, 1.0), point(-2.0, 0.0)),
            arc(point(-2.0, 0.0), point(-2.0, -1.0), point(-1.0, -1.0)),
            arc(point(-1.0, -1.0), point(0.0, -1.0), point(0.0, 0.0)),
            arc(point(0.0, 0.0), point(0.0, 1.0), point(1.0, 1.0)),
            arc(point(1.0, 1.0), point(2.0, 1.0), point(2.0, 0.0)),
            arc(point(2.0, 0.0), point(2.0, -1.0), point(1.0, -1.0)),
            arc(point(1.0, -1.0), point(0.0, -1.0), point(0.0, 0.0)),
        ],
    };
    let report = detect_pcurve_self_intersection(&loop2d, 1.0e-4);
    assert!(
        report.has_self_intersection,
        "figure-eight p-curve must self-intersect: {report:?}"
    );
    assert!(report.crossing_count >= 1, "{report:?}");
    let crossing = match report.first_crossing {
        Some(point) => point,
        None => panic!("self-intersection must expose a crossing point"),
    };
    assert!(
        (crossing.u * crossing.u + crossing.v * crossing.v).sqrt() < 1.0e-6,
        "crossing must be at the figure-eight center: {report:?}"
    );
    assert_eq!(
        bao_winding_number(point(-1.0, 0.0), &loop2d, 1.0e-9),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        bao_winding_number(point(1.0, 0.0), &loop2d, 1.0e-9),
        Ok(Containment2D::Inside(-1))
    );
    assert_eq!(
        bao_winding_number(point(0.0, 2.0), &loop2d, 1.0e-9),
        Ok(Containment2D::Outside)
    );
}

/// WHAT: A cylindrical UV mesh around a seam-crossing hole with one triangle
/// leaking into the hole is caught by `audit_trim_mesh_agreement`.
/// WHY: A mesh that fills part of a trim hole must be rejected even when the
/// hole boundary and triangle wrap across the periodic seam.
/// ROOT CAUSE: A verifier that checks only the outer periodic loop or evaluates
/// triangles in unwrapped coordinates alone accepts the leaked triangle.
/// INVARIANT: `audit_trim_mesh_agreement` returns
/// `Err(TrimOracleError::TrimMeshDisagreement { leaked_triangles, .. })` with
/// `leaked_triangles >= 1` and `first_leaked_index == 20`.
/// GENERALIZATION: GENERAL: applies to every periodic UV mesh whose triangles
/// leak into a seam-crossing hole or outside the trimmed domain.
#[test]
fn mutation_23_trim_mesh_leak_is_caught() {
    // mutant_trim_mesh_seam_hole_leak: one triangle inside a cylindrical hole
    // whose boundary crosses the u = 2*pi seam.
    let tau = std::f64::consts::TAU;
    let point = Point2::new;
    let line = |start: Point2, end: Point2| Bezier2D {
        ctrl: vec![start, end],
        weights: None,
    };
    let outer = Loop2D {
        segments: vec![
            line(point(tau - 1.0, 0.0), point(tau, 0.0)),
            line(point(0.0, 0.0), point(1.0, 0.0)),
            line(point(1.0, 0.0), point(1.0, 1.0)),
            line(point(1.0, 1.0), point(0.0, 1.0)),
            line(point(tau, 1.0), point(tau - 1.0, 1.0)),
            line(point(tau - 1.0, 1.0), point(tau - 1.0, 0.0)),
        ],
    };
    let hole = Loop2D {
        segments: vec![
            line(point(tau - 0.4, 0.3), point(tau - 0.4, 0.7)),
            line(point(tau - 0.4, 0.7), point(tau, 0.7)),
            line(point(0.0, 0.7), point(0.4, 0.7)),
            line(point(0.4, 0.7), point(0.4, 0.3)),
            line(point(0.4, 0.3), point(0.0, 0.3)),
            line(point(tau, 0.3), point(tau - 0.4, 0.3)),
        ],
    };
    let left_u = [tau - 1.0, tau - 0.4, tau];
    let right_u = [0.0, 0.4, 1.0];
    let v_lines = [0.0, 0.3, 0.7, 1.0];
    let mut triangles = Vec::new();
    for (side, u_lines) in [left_u, right_u].iter().enumerate() {
        for i in 0..2 {
            for j in 0..3 {
                let in_hole = (side == 0 && i == 1 && j == 1) || (side == 1 && i == 0 && j == 1);
                if in_hole {
                    continue;
                }
                let x0 = u_lines[i];
                let x1 = u_lines[i + 1];
                let y0 = v_lines[j];
                let y1 = v_lines[j + 1];
                triangles.push([point(x0, y0), point(x1, y0), point(x1, y1)]);
                triangles.push([point(x0, y0), point(x1, y1), point(x0, y1)]);
            }
        }
    }
    assert_eq!(triangles.len(), 20);
    triangles.push([
        point(tau - 0.35, 0.35),
        point(tau - 0.1, 0.35),
        point(tau - 0.35, 0.6),
    ]);
    let domain = PeriodicDomain::Cylindrical { u_period: tau };
    let loops = vec![outer, hole];
    let result = audit_trim_mesh_agreement(&domain, &loops, &triangles, 1.0e-9);
    match result {
        Err(TrimOracleError::TrimMeshDisagreement {
            leaked_triangles,
            first_leaked_index,
        }) => {
            assert!(leaked_triangles >= 1, "{leaked_triangles}");
            assert_eq!(first_leaked_index, 20);
        }
        other => panic!("trim-mesh leak must be caught, got {other:?}"),
    }
}

/// WHAT: A sharp-miter box offset volume `(a + 2d)(b + 2d)(c + 2d)` is rejected
/// by the Steiner Minkowski volume oracle, while the rounded Steiner volume
/// passes.
/// WHY: A box offset that keeps sharp corners is topologically valid yet
/// violates the CAD Minkowski rolling-ball convention.
/// ROOT CAUSE: Validity-only checks never compare the positive offset volume
/// against the Steiner formula `V0 + A0*d + M0*d^2 + (4/3)*PI*d^3`.
/// INVARIANT: `audit_steiner_minkowski_volume` returns
/// `Err(SemanticOffsetMismatch { .. })` for the sharp-miter box and `Ok(())`
/// for the exact rounded volume.
/// GENERALIZATION: GENERAL: applies to every convex positive offset audited
/// with its intrinsic volumes.
//
// Why: Locks the semantic offset oracle against sharp-miter volumes that pass
// topology and winding checks.
// Entry: `audit_steiner_minkowski_volume`.
// Fails if: a sharp-miter box offset returns `Ok(())` or the rounded volume is
// rejected.
#[test]
fn mutation_24_sharp_offset_box_caught_by_steiner() {
    let (a, b, c, d) = (20.0_f64, 12.0_f64, 8.0_f64, 1.0_f64);
    let v0 = a * b * c;
    let a0 = 2.0 * (a * b + b * c + c * a);
    let m0 = std::f64::consts::PI * (a + b + c);
    let rounded = v0 + a0 * d + m0 * d * d + (4.0 / 3.0) * std::f64::consts::PI * d * d * d;
    assert_eq!(
        audit_steiner_minkowski_volume(rounded, v0, a0, m0, d, 1.0e-3),
        Ok(())
    );
    let sharp_miter = (a + 2.0 * d) * (b + 2.0 * d) * (c + 2.0 * d);
    assert!(sharp_miter > rounded);
    let error = audit_steiner_minkowski_volume(sharp_miter, v0, a0, m0, d, 1.0e-3)
        .expect_err("sharp-miter box offset must fail the Steiner oracle");
    match &error {
        SemanticOracleError::SemanticOffsetMismatch {
            measured_vol,
            expected,
            rel_err,
        } => {
            assert_eq!(*measured_vol, sharp_miter);
            assert!((expected - rounded).abs() < 1.0e-9);
            assert!(*rel_err > 1.0e-3, "rel_err={rel_err}");
        }
        other => panic!("expected SemanticOffsetMismatch, got {other:?}"),
    }
    assert_eq!(error.code(), "SEMANTIC_OFFSET_MISMATCH");
    assert_eq!(
        FailureTriage::classify(&error.to_string(), None),
        FailureTriage::SemanticOffsetMismatch
    );
}

/// WHAT: A spherical shell face downgraded to a conical or B-spline carrier is
/// rejected by the analytic surface preservation oracle.
/// WHY: A dome shell that swaps its spherical carrier for a cone skin remains
/// closed and oriented but violates CAD surface-type semantics.
/// ROOT CAUSE: No oracle compared output analytic surface-family counts
/// against the input carriers.
/// INVARIANT: Expected spherical count 1 against actual spherical count 0
/// returns `Err(SurfaceTypeDowngrade { family: "Spherical", .. })`, while a
/// preserved spherical carrier returns `Ok(())`.
/// GENERALIZATION: GENERAL: applies to every operator output whose analytic
/// surface families must be preserved.
//
// Why: Locks the analytic surface-type oracle against cone-skin or B-spline
// downgrades that remain valid shells.
// Entry: `audit_analytic_surface_preservation`.
// Fails if: a lost spherical carrier returns `Ok(())` or a preserved carrier
// is rejected.
#[test]
fn mutation_25_sphere_downgraded_to_cone_skin_is_caught() {
    let expected = SurfaceFamilyCounts {
        spherical: 1,
        ..SurfaceFamilyCounts::default()
    };
    let preserved = SurfaceFamilyCounts {
        spherical: 1,
        planar: 1,
        ..SurfaceFamilyCounts::default()
    };
    assert_eq!(
        audit_analytic_surface_preservation(&expected, &preserved),
        Ok(())
    );
    for downgraded in [
        SurfaceFamilyCounts {
            conical: 1,
            ..SurfaceFamilyCounts::default()
        },
        SurfaceFamilyCounts {
            bspline: 1,
            ..SurfaceFamilyCounts::default()
        },
    ] {
        let error = audit_analytic_surface_preservation(&expected, &downgraded)
            .expect_err("downgraded spherical face must fail the surface oracle");
        match &error {
            SemanticOracleError::SurfaceTypeDowngrade {
                family,
                expected: expected_count,
                actual,
            } => {
                assert_eq!(*family, "Spherical");
                assert_eq!(*expected_count, 1);
                assert_eq!(*actual, 0);
            }
            other => panic!("expected SurfaceTypeDowngrade, got {other:?}"),
        }
        assert_eq!(error.code(), "SURFACE_TYPE_DOWNGRADE");
        assert_eq!(
            FailureTriage::classify(&error.to_string(), None),
            FailureTriage::SurfaceTypeDowngrade
        );
    }
}
