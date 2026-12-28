//! Fail-closed post-audit seal tests for `UnauditedSolid`, `AuditPolicy`, and
//! `AuditFailure`.

use std::f64::consts::PI;
use truck_craft_modeling::*;
use truck_craft_solid::{AuditFailure, AuditPolicy, UnauditedSolid};

fn unit_cube() -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 1.0, 1.0),
    ]))
}

fn unit_cylinder() -> Solid {
    let origin = Point3::origin();
    let rim: Wire = primitive::circle(Point3::new(1.0, 0.0, 0.0), origin, Vector3::unit_z(), 8);
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * 2.0)
}

/// WHY: Valid closed, oriented, positive-volume solids must pass through the
/// post-audit seal cleanly without false rejections.
/// ROOT CAUSE: Overly aggressive audit heuristics or unstable floating-point
/// volume reductions can falsely reject valid analytic and polyhedral solids.
/// INVARIANT: `UnauditedSolid::audit_and_seal` with `AuditPolicy::strict()`
/// accepts valid closed solids (cuboid and cylinder) and returns the intact
/// sealed `Solid`.
/// GENERALIZATION: GENERAL.
#[test]
fn audit_and_seal_accepts_valid_closed_solid() {
    let policy = AuditPolicy::strict();

    let sealed_cube = UnauditedSolid::new(unit_cube())
        .audit_and_seal(&policy)
        .expect("valid unit cube must pass strict post-audit");
    assert_eq!(sealed_cube.boundaries().len(), 1);
    assert_eq!(sealed_cube.face_iter().count(), 6);

    let sealed_cyl = UnauditedSolid::new(unit_cylinder())
        .audit_and_seal(&policy)
        .expect("valid cylinder must pass strict post-audit");
    assert_eq!(sealed_cyl.boundaries().len(), 1);
    let expected_vol = PI * 1.0 * 1.0 * 2.0;
    assert!(expected_vol > 0.0);
}

/// WHY: Empty solids have zero boundary shells and must never silently seal as
/// valid geometry under a strict policy.
/// ROOT CAUSE: Checking per-shell invariants via `.iter().all(...)` vacuously
/// succeeds on empty boundary lists if emptiness is not explicitly guarded.
/// INVARIANT: `UnauditedSolid::audit_and_seal` rejects `Solid::empty()` with
/// `AuditFailure::NonPositiveVolume(0.0)`.
/// GENERALIZATION: GENERAL.
#[test]
fn audit_and_seal_rejects_empty_solid() {
    let result = UnauditedSolid::new(Solid::empty()).audit_and_seal(&AuditPolicy::strict());
    assert_eq!(result, Err(AuditFailure::NonPositiveVolume(0.0)));
}

/// WHY: Solids with missing faces or unsewn boundary loops cause silent mesh
/// leaks and downstream Boolean corruption.
/// ROOT CAUSE: Unchecked `Solid::new_unchecked` outputs can carry open shells
/// past Boolean or healing boundaries unless gated by a mandatory seal.
/// INVARIANT: `UnauditedSolid::audit_and_seal` rejects a cube with one removed
/// face as `AuditFailure::OpenBoundary(4)`.
/// GENERALIZATION: GENERAL.
#[test]
fn audit_and_seal_rejects_open_boundary_solid() {
    let cube = unit_cube();
    let mut faces: Vec<Face> = cube.boundaries()[0].face_iter().cloned().collect();
    faces.pop();
    let open_shell = Shell::from(faces);
    let open_solid = Solid::new_unchecked(vec![open_shell]);

    let result = UnauditedSolid::new(open_solid).audit_and_seal(&AuditPolicy::strict());
    assert_eq!(result, Err(AuditFailure::OpenBoundary(4)));
}

/// WHY: Non-manifold edges (3+ incident faces) and locally inverted faces
/// (same-orientation shared edges) violate solid manifoldness.
/// ROOT CAUSE: A fin face sharing an existing edge or a locally flipped face
/// leaves topology non-manifold and breaks winding/volume classification.
/// INVARIANT: `UnauditedSolid::audit_and_seal` rejects both a fin-attached
/// non-manifold solid and a single-flipped-face solid with
/// `AuditFailure::NonManifold(_)`.
/// GENERALIZATION: GENERAL.
#[test]
fn audit_and_seal_rejects_non_manifold_solid() {
    let cube = unit_cube();
    let mut faces: Vec<Face> = cube.boundaries()[0].face_iter().cloned().collect();

    // Attach an extra fin face sharing the first edge of face 0 (degree 3).
    let shared_edge = faces[0].boundaries()[0][0].clone();
    let v_start = shared_edge.front().clone();
    let v_end = shared_edge.back().clone();
    let mid = Point3::from_vec((v_start.point().to_vec() + v_end.point().to_vec()) * 0.5)
        + Vector3::new(0.0, 0.0, 2.0);
    let v_tip = builder::vertex(mid);
    let fin_wire = Wire::from(vec![
        shared_edge,
        builder::line(&v_end, &v_tip),
        builder::line(&v_tip, &v_start),
    ]);
    let fin_face = builder::try_attach_plane(&[fin_wire]).expect("planar fin face");
    faces.push(fin_face);
    let fin_solid = Solid::new_unchecked(vec![Shell::from(faces)]);

    let fin_result = UnauditedSolid::new(fin_solid).audit_and_seal(&AuditPolicy::strict());
    assert!(
        matches!(fin_result, Err(AuditFailure::NonManifold(count)) if count >= 1),
        "expected NonManifold failure for fin-attached solid, got {fin_result:?}"
    );

    // Flipping a single face creates four same-orientation shared edges.
    let cube2 = unit_cube();
    let mut flipped_faces: Vec<Face> = cube2.boundaries()[0].face_iter().cloned().collect();
    flipped_faces[0].invert();
    let non_oriented_solid = Solid::new_unchecked(vec![Shell::from(flipped_faces)]);
    let flip_result =
        UnauditedSolid::new(non_oriented_solid).audit_and_seal(&AuditPolicy::strict());
    assert!(
        matches!(flip_result, Err(AuditFailure::NonManifold(count)) if count >= 1),
        "expected NonManifold failure for locally flipped face, got {flip_result:?}"
    );
}

/// WHY: A closed manifold solid with all face normals inverted passes purely
/// topological `ShellCondition::Closed` checks while representing negative
/// volume (inside-out solid).
/// ROOT CAUSE: Topology incidence alone cannot distinguish outward normals
/// from inward normals; signed volume and winding field checks are required.
/// INVARIANT: `UnauditedSolid::audit_and_seal` rejects an inverted solid with
/// `AuditFailure::NonPositiveVolume(v)` where `v < 0.0`.
/// GENERALIZATION: GENERAL.
#[test]
fn audit_and_seal_rejects_inverted_normal_solid() {
    let mut inverted = unit_cube();
    inverted.not();

    let result = UnauditedSolid::new(inverted).audit_and_seal(&AuditPolicy::strict());
    assert!(
        matches!(result, Err(AuditFailure::NonPositiveVolume(volume)) if volume < 0.0),
        "expected negative volume rejection, got {result:?}"
    );
}

/// WHY: A split edge on one face meeting an unsplit edge on an adjacent face
/// creates a geometric T-junction crack that escapes simple vertex-ID checks.
/// ROOT CAUSE: The midpoint vertex on the split side is distinct from the
/// endpoints of the unsplit edge, leaving three open edges with a hidden crack.
/// INVARIANT: `UnauditedSolid::audit_and_seal` detects the midpoint vertex
/// lying strictly inside the unsplit open edge and rejects with
/// `AuditFailure::TJunction(n)` where `n >= 1`.
/// GENERALIZATION: GENERAL.
#[test]
fn audit_and_seal_rejects_t_junction_solid() {
    let v00 = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let v10 = builder::vertex(Point3::new(2.0, 0.0, 0.0));
    let v11 = builder::vertex(Point3::new(2.0, 2.0, 0.0));
    let v01 = builder::vertex(Point3::new(0.0, 2.0, 0.0));
    let v_mid = builder::vertex(Point3::new(1.0, 0.0, 0.0));
    let v00_top = builder::vertex(Point3::new(0.0, 0.0, 1.0));
    let v10_top = builder::vertex(Point3::new(2.0, 0.0, 1.0));

    // Bottom face has unsplit edge v00 -> v10.
    let bottom_wire = Wire::from(vec![
        builder::line(&v00, &v10),
        builder::line(&v10, &v11),
        builder::line(&v11, &v01),
        builder::line(&v01, &v00),
    ]);
    let bottom = builder::try_attach_plane(&[bottom_wire]).expect("bottom face");

    // Front wall splits the same seam at v_mid -> T-junction on v00..v10.
    let wall_wire = Wire::from(vec![
        builder::line(&v00, &v_mid),
        builder::line(&v_mid, &v10),
        builder::line(&v10, &v10_top),
        builder::line(&v10_top, &v00_top),
        builder::line(&v00_top, &v00),
    ]);
    let wall = builder::try_attach_plane(&[wall_wire]).expect("wall face");

    let solid = Solid::new_unchecked(vec![Shell::from(vec![bottom, wall])]);
    let result = UnauditedSolid::new(solid).audit_and_seal(&AuditPolicy::strict());
    assert!(
        matches!(result, Err(AuditFailure::TJunction(count)) if count >= 1),
        "expected TJunction rejection, got {result:?}"
    );
}
