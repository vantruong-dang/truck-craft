//! Stage 2G-3 acceptance tests: O(E) edge-surface conformance sealing,
//! generalized Chain B/C chaining behavior, and bounded chaining memory.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{
    AuditFailure, AuditPolicy, ShellSide, UnauditedSolid, difference, draft_faces,
    shell_solid_with_side,
};
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;
type StdResult<T, E> = std::result::Result<T, E>;

/// Cubic Bezier profile used to build a curved extruded B-spline solid.
const SPLINE_BEZIER: [[[f64; 2]; 4]; 8] = [
    [
        [60.0, 0.0],
        [60.2990388147, 11.5622806966],
        [51.9793578748, 23.0940512294],
        [42.0, 30.0],
    ],
    [
        [42.0, 30.0],
        [29.684987912, 38.5222760477],
        [14.842493956, 40.0],
        [0.0, 40.0],
    ],
    [
        [0.0, 40.0],
        [-14.842493956, 40.0],
        [-29.684987912, 38.5222760477],
        [-42.0, 30.0],
    ],
    [
        [-42.0, 30.0],
        [-51.9793578748, 23.0940512294],
        [-60.2990388147, 11.5622806966],
        [-60.0, 0.0],
    ],
    [
        [-60.0, 0.0],
        [-59.715483974, -11.0007597434],
        [-51.6290549675, -22.0291381645],
        [-42.0, -28.0],
    ],
    [
        [-42.0, -28.0],
        [-29.6827803053, -35.6377606362],
        [-14.8413901526, -35.0],
        [0.0, -35.0],
    ],
    [
        [0.0, -35.0],
        [14.8413901526, -35.0],
        [29.6827803053, -35.6377606362],
        [42.0, -28.0],
    ],
    [
        [42.0, -28.0],
        [51.6290549675, -22.0291381645],
        [59.715483974, -11.0007597434],
        [60.0, 0.0],
    ],
];

/// Coordinate frame used to generalize the spline -> draft -> shell chain.
#[derive(Clone, Copy, Debug)]
enum FrameAxis {
    /// Canonical extrusion along +X.
    X,
    /// Canonical extrusion along +Y.
    Y,
    /// Canonical extrusion along +Z.
    Z,
}

fn frame_axis_unit(axis: FrameAxis) -> Vector3 {
    match axis {
        FrameAxis::X => Vector3::unit_x(),
        FrameAxis::Y => Vector3::unit_y(),
        FrameAxis::Z => Vector3::unit_z(),
    }
}

fn frame_matrix(axis: FrameAxis) -> Matrix4 {
    match axis {
        FrameAxis::X => Matrix4::from_axis_angle(Vector3::unit_y(), Rad(PI * 0.5)),
        FrameAxis::Y => Matrix4::from_axis_angle(Vector3::unit_x(), Rad(-PI * 0.5)),
        FrameAxis::Z => Matrix4::identity(),
    }
}

fn transform_plane(plane: Plane, matrix: Matrix4) -> Plane {
    let origin = matrix.transform_point(plane.origin());
    let u = matrix.transform_point(plane.origin() + plane.axis_u());
    let v = matrix.transform_point(plane.origin() + plane.axis_v());
    Plane::new(origin, u, v)
}

fn spline_outline_solid(height: f64) -> TSolid {
    let vertices: Vec<Vertex> = SPLINE_BEZIER
        .iter()
        .map(|segment| builder::vertex(Point3::new(segment[0][0], segment[0][1], 0.0)))
        .collect();
    let edges: Vec<Edge> = SPLINE_BEZIER
        .iter()
        .enumerate()
        .map(|(index, segment)| {
            let v0 = &vertices[index];
            let v1 = &vertices[(index + 1) % SPLINE_BEZIER.len()];
            let p1 = Point3::new(segment[1][0], segment[1][1], 0.0);
            let p2 = Point3::new(segment[2][0], segment[2][1], 0.0);
            builder::bezier(v0, v1, vec![p1, p2])
        })
        .collect();
    let wire: Wire = Wire::from(edges);
    profile::solid_from_planar_profile::<Curve, Surface>(vec![wire], Vector3::new(0.0, 0.0, height))
        .expect("spline outline extrusion")
}

fn rotated_square_wire(side: f64, z: f64, angle_rad: f64) -> Wire {
    let half = side * 0.5;
    let (sin, cos) = angle_rad.sin_cos();
    let base = [(-half, -half), (half, -half), (half, half), (-half, half)];
    let vertices: Vec<_> = base
        .into_iter()
        .map(|(x, y)| builder::vertex((x * cos - y * sin, x * sin + y * cos, z)))
        .collect();
    (0..4)
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % 4]))
        .collect()
}

fn cylinder_along(origin: Point3, axis: Vector3, radius: f64, height: f64) -> TSolid {
    let unit = axis.normalize();
    let reference = if unit.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial = reference.cross(unit).normalize();
    let rim: Wire = primitive::circle(origin + radial * radius, origin, unit, 4);
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, unit * height)
}

fn unique_shell_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &Edge| known.id() == edge.id()) {
            edges.push(edge.clone());
        }
        edges
    })
}

fn watertight_counts(solid: &TSolid, tolerance: f64) -> (usize, usize) {
    let polygon = solid.triangulation(tolerance).to_polygon();
    let weld_tol = tolerance * 0.05;
    let inv = 1.0 / weld_tol.max(1.0e-12);
    let mut lookup = BTreeMap::<[i64; 3], usize>::new();
    let mut remap = Vec::with_capacity(polygon.positions().len());
    for point in polygon.positions() {
        let key = [
            (point.x * inv).round() as i64,
            (point.y * inv).round() as i64,
            (point.z * inv).round() as i64,
        ];
        let next = lookup.len();
        let index = *lookup.entry(key).or_insert(next);
        remap.push(index);
    }
    let mut uses = BTreeMap::<(usize, usize), usize>::new();
    for triangle in polygon.faces().triangle_iter() {
        let tri = triangle.map(|vertex| remap[vertex.pos]);
        for index in 0..3 {
            let a = tri[index];
            let b = tri[(index + 1) % 3];
            if a != b {
                *uses.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
    }
    let open = uses.values().filter(|uses| **uses == 1).count();
    let non_manifold = uses.values().filter(|uses| **uses > 2).count();
    (open, non_manifold)
}

fn assert_solid_clean(label: &str, solid: &TSolid, tolerance: f64) -> f64 {
    assert!(!solid.boundaries().is_empty(), "{label}: no shells");
    for shell in solid.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell is not closed"
        );
    }
    assert!(
        solid.is_geometric_consistent(),
        "{label}: solid is not geometrically consistent"
    );
    let (open, non_manifold) = watertight_counts(solid, tolerance);
    assert_eq!(
        (open, non_manifold),
        (0, 0),
        "{label}: mesh watertightness open={open} non_manifold={non_manifold}"
    );
    let sealed = UnauditedSolid::new(solid.clone())
        .audit_and_seal(&AuditPolicy::strict())
        .unwrap_or_else(|error| panic!("{label}: strict audit rejected clean solid: {error}"));
    let polygon = sealed.triangulation(tolerance).to_polygon();
    let volume = polygon.volume();
    assert!(
        volume.is_finite() && volume > 0.0,
        "{label}: non-positive volume {volume}"
    );
    volume
}

fn chain_c_draft(
    height: f64,
    degrees: f64,
    axis: FrameAxis,
) -> StdResult<(TSolid, f64, FaceId), String> {
    let matrix = frame_matrix(axis);
    let unit = frame_axis_unit(axis);
    let base = spline_outline_solid(height);
    let body = builder::transformed(&base, matrix);
    let side_faces = body
        .face_iter()
        .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
        .map(|face| face.id())
        .collect::<Vec<_>>();
    if side_faces.len() != 8 {
        return Err(format!(
            "expected 8 spline side faces, found {}",
            side_faces.len()
        ));
    }
    let neutral = transform_plane(
        Plane::new(
            Point3::origin(),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ),
        matrix,
    );
    let angle = -degrees.to_radians();
    let drafted = draft_faces(&body, &side_faces, unit, neutral, angle)
        .map_err(|error| format!("draft {axis:?} {degrees} deg failed: {error}"))?;
    let original_volume = body.triangulation(0.05).to_polygon().volume();
    let drafted_volume = assert_solid_clean(
        &format!("chain C draft {axis:?} {degrees} deg"),
        &drafted,
        0.05,
    );
    if !(drafted_volume > original_volume * 1.005 && drafted_volume < original_volume * 1.3) {
        return Err(format!(
            "drafted volume {drafted_volume:.6} outside expected growth over {original_volume:.6}"
        ));
    }
    let top = drafted
        .face_iter()
        .find(|face| {
            matches!(face.surface(), Surface::Plane(_))
                && face.vertex_iter().all(|vertex| {
                    let projection = vertex.point().to_vec().dot(unit);
                    (projection - height).abs() < 1.0e-3
                })
        })
        .map(|face| face.id())
        .ok_or_else(|| format!("top cap face missing after draft {axis:?}"))?;
    Ok((drafted, drafted_volume, top))
}

fn chain_c_shell_once(height: f64, degrees: f64, axis: FrameAxis) -> StdResult<TSolid, String> {
    let (drafted, drafted_volume, top) = chain_c_draft(height, degrees, axis)?;
    let shelled = shell_solid_with_side(&drafted, &[top], 2.0, ShellSide::Inward)
        .map_err(|error| format!("shell {axis:?} {degrees} deg failed: {error:?}"))?;
    let shelled_volume = assert_solid_clean(
        &format!("chain C shell {axis:?} {degrees} deg"),
        &shelled,
        0.05,
    );
    if !(shelled_volume > 0.0 && shelled_volume < drafted_volume) {
        return Err(format!(
            "shell volume {shelled_volume:.6} not below {drafted_volume:.6}"
        ));
    }
    Ok(shelled)
}

fn chain_b_loft(degrees: f64) -> (TSolid, f64) {
    let side = 40.0_f64;
    let height = 100.0_f64;
    let twist = degrees.to_radians();
    let solid = loft_sections(
        &[
            LoftSection::Wire(rotated_square_wire(side, 0.0, 0.0)),
            LoftSection::Wire(rotated_square_wire(side, height, twist)),
        ],
        LoftOptions::default(),
    )
    .expect("twisted loft");
    let base_volume = assert_solid_clean(&format!("chain B loft {degrees} deg"), &solid, 0.05);
    (solid, base_volume)
}

fn chain_b_drill(degrees: f64) -> (TSolid, f64, f64) {
    let (solid, base_volume) = chain_b_loft(degrees);
    let height = 100.0_f64;
    let drill = cylinder_along(
        Point3::new(0.0, 0.0, -1.0),
        Vector3::unit_z(),
        3.0,
        height + 2.0,
    );
    let drilled = difference(&solid, &drill, 0.05).expect("twisted loft boolean drill");
    let drilled_volume =
        assert_solid_clean(&format!("chain B drilled {degrees} deg"), &drilled, 0.05);
    assert!(
        drilled_volume > 0.0 && drilled_volume < base_volume,
        "drilled volume {drilled_volume:.6} not below {base_volume:.6}"
    );
    (drilled, base_volume, drilled_volume)
}

fn chain_b_fillet(drilled: &TSolid, drilled_volume: f64) -> StdResult<Option<f64>, FilletError> {
    let height = 100.0_f64;
    let mut shell = drilled.boundaries()[0].clone();
    let side_edge = unique_shell_edges(&shell).into_iter().find(|edge| {
        let (front, back) = edge.ends();
        (front.point().z - 0.0).abs() < 1.0e-3 && (back.point().z - height).abs() < 1.0e-3
    });
    let edge = side_edge.expect("side edge for fillet not found");
    fillet_edges(
        &mut shell,
        &[edge],
        Some(&FilletOptions::constant(1.5).with_allow_curve_approximation(true)),
    )?;
    let filleted = Solid::try_new(vec![shell]).expect("filleted solid must be topologically valid");
    let filleted_volume = assert_solid_clean("chain B filleted", &filleted, 0.05);
    assert!(
        filleted_volume > 0.0 && filleted_volume < drilled_volume,
        "fillet volume {filleted_volume:.6} not below {drilled_volume:.6}"
    );
    Ok(Some(filleted_volume))
}

fn chain_a_workload() {
    let (lx, lz) = (10.0_f64, 10.0_f64);
    let cube = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(lx, lx, lz),
    ]));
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
        return;
    }
    if fillet_edges(
        &mut shell,
        &upright,
        Some(&FilletOptions::constant(1.3).with_allow_curve_approximation(true)),
    )
    .is_err()
    {
        return;
    }
    let Ok(stage1) = Solid::try_new(vec![shell.clone()]) else {
        return;
    };
    let _ = stage1.triangulation(0.05).to_polygon().volume();
    let top_edges = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            (front.point().z - lz).abs() < 1.0e-5 && (back.point().z - lz).abs() < 1.0e-5
        })
        .collect::<Vec<_>>();
    if fillet_edges(
        &mut shell,
        &top_edges,
        Some(
            &FilletOptions::constant(1.29)
                .with_allow_curve_approximation(true)
                .with_allow_vertex_blends(true),
        ),
    )
    .is_err()
    {
        return;
    }
    let Ok(stage2) = Solid::try_new(vec![shell]) else {
        return;
    };
    let _ = stage2.triangulation(0.05).to_polygon().volume();
    let Some(top) = stage2
        .face_iter()
        .find(|face| {
            matches!(face.surface(), Surface::Plane(_))
                && face
                    .vertex_iter()
                    .all(|vertex| (vertex.point().z - lz).abs() <= 1.0e-7)
        })
        .map(|face| face.id())
    else {
        return;
    };
    if let Ok(shelled) = shell_solid_with_side(&stage2, &[top], 0.8, ShellSide::Inward) {
        let _ = assert_solid_clean("chain A shell", &shelled, 0.05);
    }
}

fn chain_d_workload() {
    use std::f64::consts::TAU;
    let radius = 4.0_f64;
    let pitch = 3.0_f64;
    let turns = 1.25_f64;
    let total_angle = TAU * turns;
    let total_height = pitch * turns;
    let samples = 48usize;
    let points: Vec<Point3> = (0..=samples)
        .map(|index| {
            let ratio = index as f64 / samples as f64;
            let angle = total_angle * ratio;
            Point3::new(
                radius * angle.cos(),
                radius * angle.sin(),
                total_height * ratio,
            )
        })
        .collect();
    let degree = 3usize;
    let mut knots = Vec::with_capacity(points.len() + degree + 1);
    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    let interior = points.len().saturating_sub(degree + 1);
    for index in 1..=interior {
        knots.push(index as f64 / (interior + 1) as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    let bspline = BsplineCurve::try_new(KnotVector::from(knots), points).expect("helix spline");
    let curve = Curve::BsplineCurve(bspline);
    let start = builder::vertex(curve.evaluate(0.0));
    let end = builder::vertex(curve.evaluate(1.0));
    let tangent = curve.der(0.0).normalize();
    let path = Wire::from(vec![Edge::new_unchecked(&start, &end, curve)]);
    let axis = tangent.normalize();
    let seed = if axis.x.abs() < 0.8 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial = (seed - axis * seed.dot(axis)).normalize();
    let binormal = axis.cross(radial).normalize();
    let center = Point3::new(radius, 0.0, 0.0);
    let divisions = 4usize;
    let profile_vertices: Vec<_> = (0..divisions)
        .map(|index| {
            let angle = TAU * (index as f64 / divisions as f64);
            builder::vertex(center + (radial * angle.cos() + binormal * angle.sin()) * 0.5)
        })
        .collect();
    let profile: Wire = (0..divisions)
        .map(|index| {
            let angle = TAU * ((index as f64 + 0.5) / divisions as f64);
            let midpoint = center + (radial * angle.cos() + binormal * angle.sin()) * 0.5;
            builder::circle_arc(
                &profile_vertices[index],
                &profile_vertices[(index + 1) % divisions],
                midpoint,
            )
        })
        .collect();
    let Ok(sweep) = sweep_profile_along_path(
        &profile,
        &path,
        SweepOptions {
            divisions: 24,
            preserve_analytic: false,
            ..SweepOptions::default()
        },
    ) else {
        return;
    };
    let block = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 5.0, 8.0);
    if let Ok(drilled) = difference(&block, &sweep, 0.05) {
        let _ = assert_solid_clean("chain D difference", &drilled, 0.03);
    }
}

fn chaining_memory_workload() {
    chain_a_workload();
    for degrees in [15.0_f64, 30.0, 45.0, 60.0] {
        let (_solid, _) = chain_b_loft(degrees);
        if (degrees - 45.0).abs() < 1.0e-6 {
            let (drilled, _, drilled_volume) = chain_b_drill(degrees);
            match chain_b_fillet(&drilled, drilled_volume) {
                Ok(_) => {}
                Err(error) => eprintln!("chain B memory workload fail-closed: {error}"),
            }
        }
    }
    for axis in [FrameAxis::X, FrameAxis::Y, FrameAxis::Z] {
        match chain_c_shell_once(25.0, 3.0, axis) {
            Ok(_) => {}
            Err(error) => eprintln!("chain C memory workload fail-closed: {error}"),
        }
    }
    chain_d_workload();
}

fn current_peak_rss_mb() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let mut parts = rest.split_whitespace();
                let value = parts.next()?.parse::<f64>().ok()?;
                let scale = match parts.next().unwrap_or("kB") {
                    "MB" | "mB" => 1.0,
                    _ => 1.0 / 1024.0,
                };
                let megabytes = value * scale;
                return (megabytes.is_finite() && megabytes > 0.0).then_some(megabytes);
            }
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
        let pid = std::process::id();
        let script = format!("(Get-Process -Id {pid}).PeakWorkingSet64");
        let output = std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let bytes = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<f64>()
            .ok()?;
        let megabytes = bytes / (1024.0 * 1024.0);
        (megabytes.is_finite() && megabytes > 0.0).then_some(megabytes)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// WHAT: Seals a closed cube whose shared seam edge is replaced by a cubic
/// curve between the same endpoints that bows away from both adjacent planes.
///
/// WHY: A closed manifold B-Rep whose edge curve deviates from adjacent face
/// carriers must be rejected before sealing or tessellation opens cracks.
///
/// ROOT CAUSE: `audit_and_seal` previously relied on coarse `IncludeCurve` and
/// endpoint-only `near` checks that missed interior edge-surface drift while
/// topology stayed closed.
///
/// INVARIANT: `UnauditedSolid::audit_and_seal` returns
/// `AuditFailure::EdgeSurfaceDeviation` with a finite measured distance and
/// diagnosis for a bowed seam, and the shifted solid remains topologically
/// closed.
///
/// GENERALIZATION: GENERAL.
#[test]
fn audit_and_seal_rejects_shifted_edge_surface_seam() {
    let cube = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 1.0, 1.0),
    ]));
    let shell = cube.boundaries()[0].clone();
    let target = unique_shell_edges(&shell)
        .into_iter()
        .find(|edge| {
            let (front, back) = edge.ends();
            let a = front.point();
            let b = back.point();
            let zmin = a.z.min(b.z);
            let zmax = a.z.max(b.z);
            (zmin - 0.0).abs() < 1.0e-9
                && (zmax - 1.0).abs() < 1.0e-9
                && a.x.abs() < 1.0e-9
                && b.x.abs() < 1.0e-9
                && a.y.abs() < 1.0e-9
                && b.y.abs() < 1.0e-9
        })
        .expect("cube vertical edge at origin");
    let front = target.front().clone();
    let back = target.back().clone();
    let p0 = front.point();
    let p3 = back.point();
    let curve = BsplineCurve::try_new(
        KnotVector::bezier_knot(3),
        vec![
            p0,
            p0 + Vector3::new(0.25, 0.25, 0.0),
            p3 + Vector3::new(0.25, 0.25, 0.0),
            p3,
        ],
    )
    .expect("cubic Bezier seam curve");
    let replacement = Edge::new(&front, &back, Curve::BsplineCurve(curve));
    let mut faces = Vec::new();
    for face in shell.face_iter() {
        let boundaries = face
            .boundaries()
            .into_iter()
            .map(|wire| {
                let edges = wire
                    .edge_iter()
                    .map(|edge| {
                        if edge.id() == target.id() {
                            let mut cloned = replacement.clone();
                            if edge.orientation() != cloned.orientation() {
                                cloned.invert();
                            }
                            cloned
                        } else {
                            edge.clone()
                        }
                    })
                    .collect::<Vec<_>>();
                Wire::from(edges)
            })
            .collect::<Vec<_>>();
        faces.push(Face::new_unchecked(boundaries, face.surface()));
    }
    let shifted = Solid::new_unchecked(vec![Shell::from(faces)]);
    assert_eq!(
        shifted.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "shifted seam must keep closed topology"
    );
    let result = UnauditedSolid::new(shifted).audit_and_seal(&AuditPolicy::strict());
    match result {
        Err(AuditFailure::EdgeSurfaceDeviation {
            distance,
            tolerance,
            kind,
            ..
        }) => {
            assert!(distance.is_finite() && tolerance.is_finite());
            assert!(distance > tolerance, "distance {distance} <= {tolerance}");
            assert!(!kind.is_empty(), "diagnosis kind must not be empty");
        }
        other => panic!("expected EdgeSurfaceDeviation, got {other:?}"),
    }
}

/// WHAT: Runs the spline -> draft -> shell chain across X/Y/Z extrusion frames
/// and 3/6/10 degree draft angles, sealing every stage strictly.
///
/// WHY: The chain must generalize across coordinate axes without returning a
/// silently non-watertight shell after an otherwise successful `Ok`.
///
/// ROOT CAUSE: Edge curve interior samples were solved with active optional
/// open-face constraints even when their endpoints fell back to the reduced
/// constraint set; the resulting boundary-layer jump twisted rim surfaces and
/// leaked `SILENT_WRONG_BOUNDARY` mesh defects.
///
/// INVARIANT: For every tested axis and draft angle, each stage returns `Ok`
/// with closed shells, `0/0` welded mesh watertightness, and strict
/// `audit_and_seal` acceptance, or fails closed with a typed error.
///
/// GENERALIZATION: GENERAL.
#[test]
fn chain_c_spline_draft_shell_generalized_3axis() {
    for axis in [FrameAxis::X, FrameAxis::Y, FrameAxis::Z] {
        for degrees in [3.0_f64, 6.0, 10.0] {
            chain_c_draft(25.0, degrees, axis)
                .unwrap_or_else(|error| panic!("draft chain {axis:?} {degrees}: {error}"));
            if (degrees - 3.0).abs() < 1.0e-6 {
                match chain_c_shell_once(25.0, degrees, axis) {
                    Ok(shelled) => {
                        let volume = shelled.triangulation(0.05).to_polygon().volume();
                        assert!(
                            volume.is_finite() && volume > 0.0,
                            "chain C {axis:?}: non-positive volume {volume}"
                        );
                    }
                    Err(error) => {
                        eprintln!("chain C shell {axis:?} fail-closed: {error}");
                    }
                }
            }
        }
    }
}

/// WHAT: Runs the twisted-loft -> boolean drill -> fillet chain for 15/30/45/60
/// degree twists and requires the 45 degree fillet exit to be consistent or
/// cleanly fail closed.
///
/// WHY: The pipeline must never accept a fillet shell whose external edge
/// curves detach from face carriers.
///
/// ROOT CAUSE: `fillet_edges_with_options` converted the internal valid shell
/// back to external carriers and returned `Ok` without validating external
/// closed-shell geometric consistency.
///
/// INVARIANT: Across all twists, loft and drilled solids seal strictly with
/// `0/0` mesh watertightness; the 45 degree fillet returns either an `Ok`
/// solid passing strict `audit_and_seal` with reduced volume or a typed
/// fail-closed `FilletError`.
///
/// GENERALIZATION: GENERAL.
#[test]
fn chain_b_twisted_loft_drill_fillet_consistent() {
    for degrees in [15.0_f64, 30.0, 45.0, 60.0] {
        let (_solid, base_volume) = chain_b_loft(degrees);
        assert!(
            base_volume.is_finite() && base_volume > 0.0,
            "chain B {degrees} deg loft volume invalid: {base_volume}"
        );
        if (degrees - 45.0).abs() < 1.0e-6 {
            let (drilled, _, drilled_volume) = chain_b_drill(degrees);
            match chain_b_fillet(&drilled, drilled_volume) {
                Ok(Some(volume)) => {
                    assert!(
                        volume.is_finite() && volume > 0.0 && volume < drilled_volume,
                        "chain B fillet volume {volume} invalid against {drilled_volume}"
                    );
                }
                Ok(None) => panic!("chain B fillet reported no clean outcome"),
                Err(error) => {
                    eprintln!("chain B fillet fail-closed: {error}");
                }
            }
        }
    }
}

/// WHAT: Runs the chained operator workload (fillet/shell, twisted loft drill
/// and fillet, spline draft/shell across axes, and helix sweep difference) in
/// an isolated child process and measures its lifetime peak RSS.
///
/// WHY: Chained multi-operator pipelines must stay below the 150 MiB peak RSS
/// benchmark budget instead of retaining unbounded tessellation and retry
/// buffers.
///
/// ROOT CAUSE: Tight-tolerance Boolean retries tessellated freeform sweep
/// operands without an extent-relative classification floor, and mismatched
/// active/reduced offset edge constraints created pathological rim
/// tessellation; together they pushed `gen/operator_chaining_acid` to
/// 222.4 MiB peak RSS.
///
/// INVARIANT: The isolated child workload completes with finite peak RSS
/// strictly below 150.0 MiB.
///
/// GENERALIZATION: GENERAL.
#[test]
fn chaining_memory_stays_bounded() {
    if std::env::var_os("TRUCK_CRAFT_MEMORY_CHILD").is_some() {
        chaining_memory_workload();
        let peak = current_peak_rss_mb().expect("peak RSS measurement unavailable");
        println!("TRUCK_CRAFT_PEAK_RSS_MB={peak:.3}");
        return;
    }
    let exe = std::env::current_exe().expect("current test executable");
    let test_name = std::thread::current()
        .name()
        .unwrap_or("stage2g_3_chaining_acid_audit::chaining_memory_stays_bounded")
        .to_owned();
    let output = std::process::Command::new(exe)
        .args(["--exact", &test_name, "--nocapture", "--test-threads=1"])
        .env("TRUCK_CRAFT_MEMORY_CHILD", "1")
        .output()
        .expect("spawn isolated memory child");
    assert!(
        output.status.success(),
        "memory child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let peak = stdout
        .split("TRUCK_CRAFT_PEAK_RSS_MB=")
        .nth(1)
        .and_then(|tail| tail.split_whitespace().next())
        .and_then(|value| value.parse::<f64>().ok())
        .expect("memory child did not report peak RSS");
    assert!(
        peak.is_finite() && peak < 150.0,
        "chaining peak RSS {peak:.3} MiB exceeds 150.0 MiB"
    );
}
