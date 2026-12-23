//! Suite H: multi-edge fillet, shelling/thickening and scale stress.
//!
//! Fillet and shelling cases audit their results with the full TCB, Antipodal
//! GWN, shared-edge watertightness and self-intersection stack, plus wall
//! thickness and STEP round-trip checks for shelling.
use super::super::check::{
    PLANAR_TOL, assert_valid_solid, audit_solid, audit_vertex_blend, cuboid, cylinder_z,
    describe_error, sphere, unique_edges, verify_step_reload_audit,
};
use crate::check::{boolean_and as and, boolean_difference as difference, boolean_or as or};
use crate::shelling_audit::{
    ShellingAudit, ShellingAuditOptions, audit_shelled, step_roundtrip, top_open_face,
};
use crate::{BenchCase, Suite};
use std::f64::consts::PI;
use std::panic::AssertUnwindSafe;
use std::result::Result;
use std::time::Instant;
use truck_craft_geometry::prelude::{InnerSpace, Point3, Vector3};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{ShellError, shell_solid};
use truck_craft_topology::FaceId;
use truck_craft_verify::{
    BoundaryCandidate, MeasurementReference, STEP_MEASUREMENT_TOLERANCE, audit_fail_closed_sweep,
};

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("h/", $name),
            suite: Suite::H,
            description: $description,
            run: $run,
        }
    };
}

/// Returns all Suite H cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "fillet_box_3edge_corner",
            "three edges meeting at one cube corner: simultaneous VertexJunction blend",
            fillet_box_3edge_corner
        ),
        case!(
            "fillet_boolean_hole_edge",
            "cylinder hole through a plate, then fillet the circular hole rim",
            fillet_boolean_hole_edge
        ),
        case!(
            "fillet_near_overflow",
            "single top edge of a plate, radius swept to the overflow boundary",
            fillet_near_overflow
        ),
        case!(
            "fillet_steinmetz_tee",
            "two perpendicular cylinders: union, then fillet a curved intersection edge",
            fillet_steinmetz_tee
        ),
        case!(
            "shelling_box_hollow",
            "hollow out a closed box by removing one face (shelling unimplemented)",
            shelling_box_hollow
        ),
        case!(
            "shelling_curved_spline",
            "hollow out a curved cylinder block (shelling unimplemented)",
            shelling_curved_spline
        ),
        case!(
            "fillet_box_3edge_unequal_radii",
            "three-edge cube corner with radii (5, 5, 10) in one command",
            fillet_box_3edge_unequal_radii
        ),
        case!(
            "fillet_box_3edge_unequal_3_5_8",
            "three-edge cube corner with three distinct radii (3, 5, 8) in one command",
            fillet_box_3edge_unequal_3_5_8
        ),
        case!(
            "fillet_box_3edge_radius_overflow",
            "three-edge corner radius exceeding the edge length must fail closed",
            fillet_box_3edge_radius_overflow
        ),
        case!(
            "fillet_prism_60deg_3edge_corner",
            "triangular prism 60-degree corner: non-orthogonal three-edge vertex blend",
            fillet_prism_60deg_3edge_corner
        ),
        case!(
            "fillet_lshape_mixed_convex_concave",
            "L-shaped prism reentrant corner: two convex edges and one concave edge",
            fillet_lshape_mixed_convex_concave
        ),
        case!(
            "fillet_box_short_edge_setback_collision",
            "two three-edge corners whose setback sum exceeds the short connecting edge",
            fillet_box_short_edge_setback_collision
        ),
        case!(
            "fillet_box_all_12_edges",
            "all 12 box edges filleted at eight simultaneous corners (equal and per-axis radii)",
            fillet_box_all_12_edges
        ),
        case!(
            "shelling_block_with_through_hole",
            "hollow a block with a through hole, top face removed",
            shelling_block_with_through_hole
        ),
        case!(
            "shelling_near_overflow",
            "hollow a block with near half-height wall thickness",
            shelling_near_overflow
        ),
        case!(
            "fillet_pyramid_apex_4edge_vertex",
            "square pyramid apex with four converging edges: four-edge vertex blend",
            fillet_pyramid_apex_4edge_vertex
        ),
        case!(
            "shelling_sharp_corner_overflow",
            "hollow a sharp-cornered block past the offset self-intersection limit",
            shelling_sharp_corner_overflow
        ),
        case!(
            "shelling_nurbs_curved",
            "hollow a curved NURBS block",
            shelling_nurbs_curved
        ),
        case!(
            "plate_grid_holes_64",
            "plate with 64 sequential holes: O(n^2) stress and timing mark",
            plate_grid_holes_64
        ),
        case!(
            "shell_adjacent_and_opposite_open",
            "brep-bench shell repro: box open at top+front and at opposite top+bottom with exact volume/area",
            shell_adjacent_and_opposite_open
        ),
        case!(
            "shell_sphere_cone_open",
            "brep-bench shell repro: hemisphere open at its base and cone open at its base with analytic measures",
            shell_sphere_cone_open
        ),
        case!(
            "shell_thickness_boundary_sweep",
            "shelling thickness boundary sweep at 0.01, 0.5, 0.99 and 1.01 of the limit (fail-closed)",
            shelling_thickness_boundary_sweep
        ),
    ]
}

pub(crate) fn planar_face_on_plane(
    solid: &Solid,
    label: &str,
    axis: usize,
    value: f64,
) -> Result<FaceId<Surface>, String> {
    solid
        .face_iter()
        .find(|face| {
            matches!(face.surface(), Surface::Plane(_))
                && face.vertex_iter().all(|vertex| {
                    let point = vertex.point();
                    let coordinate = match axis {
                        0 => point.x,
                        1 => point.y,
                        _ => point.z,
                    };
                    (coordinate - value).abs() <= 1.0e-7
                })
        })
        .map(|face| face.id())
        .ok_or_else(|| format!("{label}: no planar face lies on axis {axis} = {value}"))
}

fn verify_shell_measure(
    label: &str,
    name: &str,
    source: &Solid,
    open_faces: &[FaceId<Surface>],
    thickness: f64,
    reference: MeasurementReference,
) -> Result<(), String> {
    let shelled = shell_solid(source, open_faces, thickness)
        .map_err(|error| format!("{label}: shell_solid failed: {error}"))?;
    verify_step_reload_audit(
        label,
        name,
        &shelled,
        &reference,
        STEP_MEASUREMENT_TOLERANCE,
    )
}

fn shell_adjacent_and_opposite_open() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let top = planar_face_on_plane(&block, "box top", 2, 6.0)?;
    let front = planar_face_on_plane(&block, "box front", 1, 0.0)?;
    let bottom = planar_face_on_plane(&block, "box bottom", 2, 0.0)?;
    // Adjacent open faces top+front leave u=2 walls across x and v=1
    // across y: cavity a = 10-2t = 8, b = 8-t = 7, c = 6-t = 5.
    // V = 480 - 8*7*5 = 200; A = 2(80+48+60) + 2(7*5) = 446.
    verify_shell_measure(
        "shell box open top and front",
        "h_shell_open_top_front",
        &block,
        &[top, front],
        1.0,
        MeasurementReference {
            volume: Some(200.0),
            surface_area: Some(446.0),
            centroid: None,
        },
    )?;
    // Opposite open faces top/bottom leave four side walls with rims at both ends:
    // V = 480 - 8*6*6 = 192; A = 2(10*6 + 8*6) + 2(8*6 + 6*6) + 2(80 - 48) = 448.
    verify_shell_measure(
        "shell box open top and bottom",
        "h_shell_open_top_bottom",
        &block,
        &[top, bottom],
        1.0,
        MeasurementReference {
            volume: Some(192.0),
            surface_area: Some(448.0),
            centroid: None,
        },
    )
}

pub(crate) fn open_cone_solid(radius: f64, height: f64, division: usize) -> Result<Solid, String> {
    let apex = builder::vertex(Point3::new(0.0, 0.0, height));
    let rim = builder::vertex(Point3::new(radius, 0.0, 0.0));
    let base_axis = builder::vertex(Point3::origin());
    let wire: Wire = vec![builder::line(&apex, &rim), builder::line(&rim, &base_axis)].into();
    let mut shell: Shell = builder::revolve_wire(
        &wire,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        division,
    );
    let mut solid = Solid::try_new(vec![shell.clone()])
        .map_err(|error| format!("open cone shell is invalid: {error:?}"))?;
    if solid.triangulation(0.01).to_polygon().volume() < 0.0 {
        shell.iter_mut().for_each(|face| {
            face.invert();
        });
        solid = Solid::try_new(vec![shell])
            .map_err(|error| format!("inverted open cone shell is invalid: {error:?}"))?;
    }
    Ok(solid)
}

fn shell_sphere_cone_open() -> Result<(), String> {
    let radius = 5.0_f64;
    let thickness = 1.0_f64;
    let height = radius;
    let inner = radius - thickness;
    let inner_height = (height - thickness).min(2.0 * inner);
    // hemisphere-open: outer cap minus inner spherical cap; flat annular rim area.
    let hemisphere_volume = PI * height * height * (3.0 * radius - height) / 3.0
        - PI * inner_height * inner_height * (3.0 * inner - inner_height) / 3.0;
    let hemisphere_area = 2.0 * PI * radius * height
        + 2.0 * PI * inner * inner_height
        + PI * (height * (2.0 * radius - height) - inner_height * (2.0 * inner - inner_height));
    let ball = sphere(Point3::origin(), radius, 16)?;
    let lower_half_space = cuboid([-6.0, -6.0, -6.0], [6.0, 6.0, 0.0]);
    let hemisphere = and(&ball, &lower_half_space, PLANAR_TOL)
        .map_err(|error| format!("hemisphere-open cut refused: {}", describe_error(&error)))?;
    let flat = planar_face_on_plane(&hemisphere, "hemisphere flat face", 2, 0.0)?;
    verify_shell_measure(
        "shell hemisphere open at base",
        "h_shell_hemisphere_open",
        &hemisphere,
        &[flat],
        thickness,
        MeasurementReference {
            volume: Some(hemisphere_volume),
            surface_area: Some(hemisphere_area),
            centroid: None,
        },
    )?;

    // cone-open-base: outer cone R=6,H=8,L=10; inward normal offset 1 gives
    // inner cone r = R - t/cos(alpha) = 4.75 and h = H - t/sin(alpha) = 19/3,
    // with slant 95/12; solid volume/area are outer minus inner plus base rim.
    let cone_radius = 6.0_f64;
    let cone_height = 8.0_f64;
    let slant = (cone_radius * cone_radius + cone_height * cone_height).sqrt();
    let cos_alpha = cone_height / slant;
    let sin_alpha = cone_radius / slant;
    let inner_radius = cone_radius - thickness / cos_alpha;
    let inner_height = cone_height - thickness / sin_alpha;
    let inner_slant = (inner_radius * inner_radius + inner_height * inner_height).sqrt();
    let cone_volume = PI * cone_radius * cone_radius * cone_height / 3.0
        - PI * inner_radius * inner_radius * inner_height / 3.0;
    let cone_area = PI * cone_radius * slant
        + PI * inner_radius * inner_slant
        + PI * (cone_radius * cone_radius - inner_radius * inner_radius);
    let cone = open_cone_solid(cone_radius, cone_height, 16)?;
    let base = planar_face_on_plane(&cone, "cone base face", 2, 0.0)?;
    verify_shell_measure(
        "shell cone open at base",
        "h_shell_cone_open",
        &cone,
        &[base],
        thickness,
        MeasurementReference {
            volume: Some(cone_volume),
            surface_area: Some(cone_area),
            centroid: None,
        },
    )
}

fn shelling_thickness_boundary_sweep() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let top = planar_face_on_plane(&block, "sweep box top", 2, 6.0)?;
    let limit = 4.0_f64;
    let points = [0.01 * limit, 0.5 * limit, 0.99 * limit, 1.01 * limit];
    let report = audit_fail_closed_sweep(&points, 1.0e-6, |thickness| {
        let a = 10.0 - 2.0 * thickness;
        let b = 8.0 - 2.0 * thickness;
        let c = 6.0 - thickness;
        let expected_volume = 480.0 - a * b * c;
        let expected_area = 376.0 + 2.0 * b * c + 2.0 * c * a;
        let expected = (expected_volume, expected_area);
        let shelled = match shell_solid(&block, &[top], thickness) {
            Ok(shelled) => shelled,
            Err(error) => {
                return Err(format!(
                    "thickness={thickness}: shell_solid refused: {error}"
                ));
            }
        };
        let name = format!(
            "h_shell_thickness_sweep_{}",
            (thickness * 1000.0).round() as i64
        );
        match crate::check::step_reload_boundary_candidate(
            &format!("shell thickness sweep t={thickness}"),
            &name,
            &shelled,
            expected,
        ) {
            Ok(candidate) => Ok(candidate),
            Err(_) => Ok((BoundaryCandidate::new(f64::NAN, f64::NAN, false), expected)),
        }
    })?;
    report.into_result("shell thickness boundary sweep")
}

/// Fillets three cube edges that meet at one vertex with equal radius and runs
/// the full TCB + Antipodal GWN + shared-edge watertightness audit.
fn fillet_box_3edge_corner() -> Result<(), String> {
    let cube = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let shell = cube.boundaries()[0].clone();
    let corner = Point3::new(0.0, 0.0, 0.0);
    let edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|e| {
            let (a, b) = (e.front().point(), e.back().point());
            (a - corner).magnitude() < 1.0e-9 || (b - corner).magnitude() < 1.0e-9
        })
        .collect();
    if edges.len() != 3 {
        return Err(format!(
            "expected 3 edges at cube corner, found {}",
            edges.len()
        ));
    }
    let mut shell = shell;
    match fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(1.0))) {
        Ok(()) => {
            let result =
                Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))?;
            let audit = audit_vertex_blend("3-edge corner fillet", &result, 0.01)?;
            let expected = 1000.0 - 3.0 * 10.0 * (1.0 - PI / 4.0);
            if (audit.solid.volume - expected).abs() > 5.0e-3 * expected {
                return Err(format!(
                    "3-edge corner fillet: volume {:.6}, expected {expected:.6}",
                    audit.solid.volume
                ));
            }
            Ok(())
        }
        Err(error) => Err(format!(
            "FAIL (vertex blend unsupported): 3-edge corner fillet refused: {error}"
        )),
    }
}

/// Drills a cylinder hole through a plate, then fillets the circular rim.
fn fillet_boolean_hole_edge() -> Result<(), String> {
    let plate = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let drill = cylinder_z(10.0, 10.0, -1.0, 3.0, 12.0, 8)?;
    let drilled = difference(&plate, &drill, PLANAR_TOL)
        .map_err(|error| format!("hole drill failed: {}", describe_error(&error)))?;
    let shell = drilled.boundaries()[0].clone();
    let center = Point3::new(10.0, 10.0, 10.0);
    let rim: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|e| {
            let (a, b) = (e.front().point(), e.back().point());
            (a.z - 10.0).abs() < 1e-6
                && (b.z - 10.0).abs() < 1e-6
                && (a - center).magnitude() < 4.0
                && (b - center).magnitude() < 4.0
        })
        .collect();
    if rim.is_empty() {
        return Err("no rim edges found on the drilled hole".to_owned());
    }
    let fillet_radius = 0.5;
    let rim_length = 2.0 * PI * 3.0;
    let mut shell = shell;
    fillet_edges(
        &mut shell,
        &rim,
        Some(&FilletOptions::constant(fillet_radius)),
    )
    .map_err(|error| format!("hole rim fillet failed: {error:?}"))?;
    let result = Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))?;
    let expected =
        4000.0 - PI * 9.0 * 10.0 - rim_length * fillet_radius * fillet_radius * (1.0 - PI / 4.0);
    assert_valid_solid(
        "drilled plate with filleted hole rim",
        &result,
        expected,
        2.0e-2,
        0.01,
    )
}

/// Sweeps a single top-edge fillet radius up to and past the overflow boundary.
fn fillet_near_overflow() -> Result<(), String> {
    let plate = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let shell = plate.boundaries()[0].clone();
    let top_edge: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|e| {
            let (a, b) = (e.front().point(), e.back().point());
            (a.y - 20.0).abs() < 1e-9
                && (b.y - 20.0).abs() < 1e-9
                && (a.z - 10.0).abs() < 1e-9
                && (b.z - 10.0).abs() < 1e-9
        })
        .collect();
    if top_edge.is_empty() {
        return Err("no top edge found".to_owned());
    }
    let plate_volume = 4000.0;
    let edge_length = 20.0;
    // Radii below, at, and above the overflow limit (plate height = 10 mm).
    // The sweep runs every radius and reports the whole record so a refusal,
    // silent no-op or invariant failure is never hidden behind the first stop.
    let mut findings = Vec::new();
    let mut failed = false;
    for radius in [9.5, 9.9, 9.99, 10.0, 10.01, 10.5] {
        let mut shell = shell.clone();
        match fillet_edges(
            &mut shell,
            &top_edge,
            Some(&FilletOptions::constant(radius)),
        ) {
            Ok(()) => {
                let result = match Solid::try_new(vec![shell]) {
                    Ok(result) => result,
                    Err(error) => {
                        findings.push(format!("r={radius}: try_new {error:?}"));
                        failed = true;
                        continue;
                    }
                };
                let expected = plate_volume - edge_length * radius * radius * (1.0 - PI / 4.0);
                let volume = mesh_volume(&result);
                let faces = result.face_iter().count();
                let audit = audit_solid(&format!("near overflow radius {radius}"), &result, 0.01);
                if radius < 10.0 {
                    match audit {
                        Ok(report) => {
                            if (report.volume - expected).abs() > 2.0e-2 * expected {
                                findings.push(format!(
                                    "r={radius}: volume {:.3} expected {expected:.3}",
                                    report.volume
                                ));
                                failed = true;
                            } else if !report.geometrically_consistent {
                                findings.push(format!(
                                    "r={radius}: Ok, closed, TCB-valid, volume {:.3} (expected {expected:.3}), faces={faces}, but fails is_geometric_consistent",
                                    report.volume
                                ));
                                failed = true;
                            } else {
                                findings
                                    .push(format!("r={radius}: OK volume {:.3}", report.volume));
                            }
                        }
                        Err(error) => {
                            findings.push(format!("r={radius}: {error}"));
                            failed = true;
                        }
                    }
                } else if (volume - plate_volume).abs() < 1.0e-6 {
                    findings.push(format!(
                        "r={radius}: SILENT NO-OP (Ok but volume unchanged at {volume:.3}, faces={faces})"
                    ));
                    failed = true;
                } else {
                    findings.push(format!(
                        "r={radius}: Ok volume {volume:.3} faces={faces} consistent={}",
                        result.is_geometric_consistent()
                    ));
                }
            }
            Err(error) => {
                if radius < 10.0 {
                    findings.push(format!("r={radius}: unexpected refusal ({error})"));
                    failed = true;
                } else {
                    findings.push(format!("r={radius}: refused ({error})"));
                }
            }
        }
    }
    if failed {
        Err(format!("near-overflow sweep: {}", findings.join("; ")))
    } else {
        Ok(())
    }
}

/// Unions two perpendicular cylinders (Steinmetz tee) then fillets one curved
/// intersection edge. Curved intersection edges meet at vertices, so this
/// exercises the open-chain path against non-planar junction geometry.
fn fillet_steinmetz_tee() -> Result<(), String> {
    let vertical = cylinder_z(0.0, 0.0, 0.0, 2.0, 10.0, 8)?;
    let horizontal = cylinder_x(-5.0, 0.0, 5.0, 2.0, 10.0, 8)?;
    let tee = or(&vertical, &horizontal, PLANAR_TOL)
        .map_err(|error| format!("tee union failed: {}", describe_error(&error)))?;
    let shell = tee.boundaries()[0].clone();
    let near_vertical = |p: Point3| (p.x * p.x + p.y * p.y - 4.0).abs() < 1e-3;
    let near_horizontal = |p: Point3| (p.y * p.y + (p.z - 5.0) * (p.z - 5.0) - 4.0).abs() < 1e-3;
    let curved: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|e| {
            let (t0, t1) = e.curve().range_tuple();
            let samples: Vec<Point3> = (0..=8)
                .map(|i| e.curve().subs(t0 + (t1 - t0) * i as f64 / 8.0))
                .collect();
            samples.len() >= 2
                && samples
                    .iter()
                    .all(|&p| near_vertical(p) && near_horizontal(p))
        })
        .collect();
    if curved.is_empty() {
        return Err("tee: no curved intersection edges found".to_owned());
    }
    let expected = 2.0 * PI * 4.0 * 10.0 - 16.0 * 8.0 / 3.0;
    let mut attempts = Vec::new();
    // Single curved edge.
    {
        let mut shell = shell.clone();
        match fillet_edges(
            &mut shell,
            std::slice::from_ref(&curved[0]),
            Some(&FilletOptions::constant(0.4)),
        ) {
            Ok(()) => match Solid::try_new(vec![shell]) {
                Ok(result) => {
                    return assert_valid_solid(
                        "steinmetz tee single-edge fillet",
                        &result,
                        expected,
                        2.0e-2,
                        0.01,
                    );
                }
                Err(error) => attempts.push(format!("single edge: try_new {error:?}")),
            },
            Err(error) => attempts.push(format!("single edge: {error}")),
        }
    }
    // Full curved loop (all curved intersection edges at once).
    {
        let mut shell = shell.clone();
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
            fillet_edges(&mut shell, &curved, Some(&FilletOptions::constant(0.4)))
        }));
        match outcome {
            Ok(Ok(())) => match Solid::try_new(vec![shell]) {
                Ok(result) => {
                    return assert_valid_solid(
                        "steinmetz tee loop fillet",
                        &result,
                        expected,
                        2.0e-2,
                        0.01,
                    );
                }
                Err(error) => attempts.push(format!(
                    "full curved loop ({} edges): try_new {error:?}",
                    curved.len()
                )),
            },
            Ok(Err(error)) => attempts.push(format!(
                "full curved loop ({} edges): {error}",
                curved.len()
            )),
            Err(payload) => {
                let detail = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| {
                        payload
                            .downcast_ref::<&str>()
                            .map(|text| (*text).to_owned())
                    })
                    .unwrap_or_else(|| "non-string panic payload".to_owned());
                attempts.push(format!(
                    "full curved loop ({} edges) panicked: {}",
                    curved.len(),
                    detail.lines().next().unwrap_or("")
                ));
            }
        }
    }
    Err(format!("tee fillet refused: {}", attempts.join("; ")))
}

/// Shelling a closed box by removing one face.
///
/// SolidCraft 0.68.0 reference: box 20x20x10, thickness 1.5 inside, top face
/// removed -> closed=true volume=1543.5 mm^3, V=16 E=24 F=11,
/// timeline Box 10.29 ms + Shell 103.71 ms.
fn shelling_box_hollow() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let open = [top_open_face(&block, 5.0)?];
    finish_shelling_case(
        &ShellingSpec {
            label: "hollow box 20x20x10 t=1.5",
            oracle_name: "h_shelling_box_hollow",
            thickness: 1.5,
            expected_volume: Some(1543.5),
            volume_tolerance: 2.0e-3,
            min_allowed: 1.5 * 0.99,
            mesh_tolerance: 0.01,
            wall_tolerance: 0.01,
        },
        &block,
        &open,
    )
    .map(|_| ())
}

/// Shelling a curved cylinder block.
///
/// SolidCraft 0.68.0 reference: cylinder r=8 h=20, thickness 1.5 inside, top
/// face removed -> closed=true volume=1565.691 mm^3, V=4 E=6 F=5,
/// timeline Cylinder 32.33 ms + Shell 248.21 ms.
fn shelling_curved_spline() -> Result<(), String> {
    let block = cylinder_z(0.0, 0.0, 0.0, 8.0, 20.0, 8)?;
    let open = [top_open_face(&block, 10.0)?];
    let expected = PI * (8.0_f64.powi(2) * 20.0 - 6.5_f64.powi(2) * 18.5);
    finish_shelling_case(
        &ShellingSpec {
            label: "hollow cylinder r=8 h=20 t=1.5",
            oracle_name: "h_shelling_curved_spline",
            thickness: 1.5,
            expected_volume: Some(expected),
            volume_tolerance: 5.0e-3,
            min_allowed: 1.5 * 0.99,
            mesh_tolerance: 0.01,
            wall_tolerance: 0.01,
        },
        &block,
        &open,
    )
    .map(|_| ())
}

fn corner_edges_at(shell: &Shell, corner: Point3) -> Vec<Edge> {
    unique_edges(shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a - corner).magnitude() < 1.0e-9 || (b - corner).magnitude() < 1.0e-9
        })
        .collect()
}

/// Builds a closed polyhedron from indexed planar faces.
fn indexed_polyhedron(points: &[Point3], face_indices: &[&[usize]]) -> Result<Solid, String> {
    let vertices = Vertex::from_points(points);
    let mut edge_map: std::collections::BTreeMap<(usize, usize), Edge> =
        std::collections::BTreeMap::new();
    let mut faces = Vec::with_capacity(face_indices.len());
    for indices in face_indices {
        let mut oriented = Vec::with_capacity(indices.len());
        for position in 0..indices.len() {
            let a = indices[position];
            let b = indices[(position + 1) % indices.len()];
            let key = (a.min(b), a.max(b));
            let edge = edge_map
                .entry(key)
                .or_insert_with(|| builder::line::<Curve>(&vertices[key.0], &vertices[key.1]));
            oriented.push(if a < b { edge.clone() } else { edge.inverse() });
        }
        let wire: Wire = oriented.into();
        let mut plane = None;
        for window in indices.windows(3) {
            let candidate = Plane::new(points[window[0]], points[window[1]], points[window[2]]);
            if candidate.normal().magnitude() > 1.0e-9 {
                plane = Some(candidate);
                break;
            }
        }
        let plane = plane.ok_or_else(|| "degenerate planar face".to_owned())?;
        faces.push(Face::new(vec![wire], plane.into()));
    }
    Solid::try_new(vec![faces.into()]).map_err(|error| format!("polyhedron invalid: {error:?}"))
}

fn edges_at_point(shell: &Shell, point: Point3) -> Vec<Edge> {
    unique_edges(shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a - point).magnitude() < 1.0e-9 || (b - point).magnitude() < 1.0e-9
        })
        .collect()
}

pub(crate) fn filleted_box_corner(radii: &[f64]) -> Result<Solid, String> {
    let block = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]);
    let mut shell = block
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "vertex blend source has no shell".to_owned())?;
    let edges = corner_edges_at(&shell, Point3::new(100.0, 100.0, 100.0));
    if edges.len() != 3 {
        return Err(format!(
            "expected 3 edges at the 100 mm cube corner, found {}",
            edges.len()
        ));
    }
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(radii.to_vec()),
        ..Default::default()
    };
    fillet_edges(&mut shell, &edges, Some(&options))
        .map_err(|error| format!("three-edge vertex blend failed: {error}"))?;
    Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))
}

/// Fillets a cube corner with radii (5, 5, 10) in a single command.
///
/// SolidCraft 0.68.0 reference on a 100 mm cube: two top edges filleted
/// together at r=5 and the vertical corner edge at r=10 gives
/// volume=996813.411 mm^3, V/E/F=14/22/10 (Box 10.88 ms, TopBothR5 89.85 ms,
/// VerticalR10 121.13 ms). Three distinct radii in one corner are not
/// reachable through SolidCraft's single-radius fillet command either.
fn fillet_box_3edge_unequal_radii() -> Result<(), String> {
    let result = filleted_box_corner(&[5.0, 5.0, 10.0])?;
    let audit = audit_vertex_blend("3-edge unequal-radius fillet (5,5,10)", &result, 0.01)?;
    let reference = 996_813.411_473_705_8;
    if (audit.solid.volume - reference).abs() > 5.0e-3 * reference {
        return Err(format!(
            "3-edge (5,5,10) fillet: volume {:.6}, SolidCraft reference {reference:.6}",
            audit.solid.volume
        ));
    }
    Ok(())
}

/// Fillets a cube corner with three distinct radii (3, 5, 8) in one command.
///
/// Runs the complete TCB + Antipodal GWN + shared-edge watertightness +
/// self-intersection audit, repeats the build for a bit-exact volume/face
/// check, and round-trips the solid through STEP and re-audits the reloaded
/// solid.
fn fillet_box_3edge_unequal_3_5_8() -> Result<(), String> {
    let result = filleted_box_corner(&[3.0, 5.0, 8.0])?;
    let audit = audit_vertex_blend("3-edge unequal-radius fillet (3,5,8)", &result, 0.01)?;
    if !audit.solid.volume.is_finite() || audit.solid.volume <= 0.0 {
        return Err(format!(
            "3-edge (3,5,8) fillet: non-positive volume {}",
            audit.solid.volume
        ));
    }
    let repeat = filleted_box_corner(&[3.0, 5.0, 8.0])?;
    let repeat_volume = repeat.triangulation(0.01).to_polygon().volume();
    if repeat_volume.to_bits() != audit.solid.volume.to_bits()
        || repeat.face_iter().count() != result.face_iter().count()
    {
        return Err(format!(
            "3-edge (3,5,8) fillet is not deterministic: volume bits {:.9} vs {:.9}",
            repeat_volume, audit.solid.volume
        ));
    }
    let path = super::suite_g::write_step("g_fillet_box_3edge_unequal_3_5_8", &result)?;
    let reloaded = crate::step_load::load_step_bodies(&path)?;
    let reloaded = reloaded
        .first()
        .ok_or_else(|| "re-imported (3,5,8) STEP has no bodies".to_owned())?;
    let reloaded_audit = audit_vertex_blend(
        "re-imported 3-edge unequal-radius fillet (3,5,8)",
        reloaded,
        0.01,
    )?;
    let relative = (reloaded_audit.solid.volume - audit.solid.volume).abs()
        / audit.solid.volume.abs().max(f64::MIN_POSITIVE);
    if relative > 1.0e-4 {
        return Err(format!(
            "re-imported (3,5,8) STEP volume {:.6} differs from original {:.6} by {:.3e}",
            reloaded_audit.solid.volume, audit.solid.volume, relative
        ));
    }
    Ok(())
}

/// A corner radius past the edge limit must return an error and leave the
/// shell untouched, never an open shell.
fn fillet_box_3edge_radius_overflow() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]);
    let shell = block
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "overflow source has no shell".to_owned())?;
    let edges = corner_edges_at(&shell, Point3::new(100.0, 100.0, 100.0));
    if edges.len() != 3 {
        return Err(format!("expected 3 corner edges, found {}", edges.len()));
    }
    let mut attempt = shell.clone();
    let options = FilletOptions::constant(60.0);
    match fillet_edges(&mut attempt, &edges, Some(&options)) {
        Err(FilletError::DegenerateEdge) => {
            if attempt.len() != shell.len()
                || attempt.shell_condition() != truck_craft_topology::shell::ShellCondition::Closed
            {
                return Err(
                    "overflow refusal mutated the shell instead of leaving it closed".to_owned(),
                );
            }
            Ok(())
        }
        Err(other) => Err(format!(
            "overflow expected DegenerateEdge refusal, got {other}"
        )),
        Ok(()) => {
            Err("radius past the edge limit returned Ok instead of failing closed".to_owned())
        }
    }
}

/// Triangular prism with a 60-degree base corner at the selected vertex.
///
/// SolidCraft 0.68.0 reference: base triangle (0,0)-(10,0)-(5,5*sqrt3),
/// height 10, r=1 at the 60-degree corner gives volume=422.321820 mm^3,
/// V=11 E=18 F=9. The Builder kernel refuses non-orthogonal three-edge
/// corners fail-closed.
fn fillet_prism_60deg_3edge_corner() -> Result<(), String> {
    let height = 5.0_f64 * 3.0_f64.sqrt();
    let points = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(10.0, 0.0, 0.0),
        Point3::new(5.0, height, 0.0),
        Point3::new(0.0, 0.0, 10.0),
        Point3::new(10.0, 0.0, 10.0),
        Point3::new(5.0, height, 10.0),
    ];
    let solid = indexed_polyhedron(
        &points,
        &[
            &[0, 2, 1],
            &[3, 4, 5],
            &[0, 1, 4, 3],
            &[1, 2, 5, 4],
            &[2, 0, 3, 5],
        ],
    )?;
    let mut shell = solid.boundaries()[0].clone();
    let corner = Point3::new(0.0, 0.0, 0.0);
    let edges = edges_at_point(&shell, corner);
    if edges.len() != 3 {
        return Err(format!(
            "60-degree prism: expected 3 edges at corner, found {}",
            edges.len()
        ));
    }
    match fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(1.0))) {
        Ok(()) => {
            let result = Solid::try_new(vec![shell])
                .map_err(|error| format!("60-degree prism try_new: {error:?}"))?;
            audit_vertex_blend("60-degree prism corner", &result, 0.01)?;
            Ok(())
        }
        Err(error) => Err(format!(
            "60-degree prism non-orthogonal corner refused fail-closed: {error}"
        )),
    }
}

/// L-shaped prism with a reentrant top corner: two convex top edges and one
/// concave vertical edge meet at one vertex.
///
/// SolidCraft 0.68.0 reference: L outline 20x20 with a 10x10 notch, height 10,
/// r=1 at the reentrant top corner gives volume=2997.870793 mm^3,
/// V=18 E=28 F=12.
fn fillet_lshape_mixed_convex_concave() -> Result<(), String> {
    let outline = [
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 10.0),
        (10.0, 10.0),
        (10.0, 20.0),
        (0.0, 20.0),
    ];
    let mut points = Vec::new();
    for z in [0.0, 10.0] {
        for (x, y) in outline {
            points.push(Point3::new(x, y, z));
        }
    }
    let bottom = [5, 4, 3, 2, 1, 0];
    let top = [6, 7, 8, 9, 10, 11];
    let side_ab = [0, 1, 7, 6];
    let side_bc = [1, 2, 8, 7];
    let side_cd = [2, 3, 9, 8];
    let side_de = [3, 4, 10, 9];
    let side_ef = [4, 5, 11, 10];
    let side_fa = [5, 0, 6, 11];
    let solid = indexed_polyhedron(
        &points,
        &[
            &bottom, &top, &side_ab, &side_bc, &side_cd, &side_de, &side_ef, &side_fa,
        ],
    )?;
    let mut shell = solid.boundaries()[0].clone();
    let corner = Point3::new(10.0, 10.0, 10.0);
    let edges = edges_at_point(&shell, corner);
    if edges.len() != 3 {
        return Err(format!(
            "L-shape: expected 3 edges at reentrant corner, found {}",
            edges.len()
        ));
    }
    match fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(1.0))) {
        Ok(()) => {
            let result = Solid::try_new(vec![shell])
                .map_err(|error| format!("L-shape try_new: {error:?}"))?;
            audit_vertex_blend("L-shape mixed corner", &result, 0.01)?;
            Ok(())
        }
        Err(error) => Err(format!(
            "L-shape mixed convex/concave corner refused fail-closed: {error}"
        )),
    }
}

/// Two three-edge corners connected by a short edge where the two setback
/// stations (S_A = S_B = 1.01 * 5 = 5.05) exceed the edge length 10.05.
///
/// SolidCraft 0.68.0 reference with a single equal radius 5 on the five
/// incident edges of a 10.05 x 20 x 20 block succeeds: volume=3578.728687 mm^3,
/// V=16 E=27 F=13. The Builder mismatch here is the unequal-mode station
/// margin, so the blend must fail closed without mutating the shell.
fn fillet_box_short_edge_setback_collision() -> Result<(), String> {
    let length = 10.05;
    let block = cuboid([0.0, 0.0, 0.0], [length, 20.0, 20.0]);
    let shell = block.boundaries()[0].clone();
    let first = Point3::new(0.0, 0.0, 0.0);
    let second = Point3::new(length, 0.0, 0.0);
    let mut edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            let at = |point: Point3| {
                (a - point).magnitude() < 1.0e-9 || (b - point).magnitude() < 1.0e-9
            };
            at(first) || at(second)
        })
        .collect();
    edges.sort_by(|left, right| {
        let key = |edge: &Edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            [
                (a.x + b.x).to_bits(),
                (a.y + b.y).to_bits(),
                (a.z + b.z).to_bits(),
            ]
        };
        key(left).cmp(&key(right))
    });
    if edges.len() != 5 {
        return Err(format!(
            "short-edge collision: expected 5 edges around two corners, found {}",
            edges.len()
        ));
    }
    // Radii (5, 5, 4.9, ...) force unequal mode with station 1.01 * 5 = 5.05
    // at both ends; 5.05 + 5.05 = 10.1 > 10.05 while 2 * 5 < 10.05.
    let radii = [5.0, 5.0, 5.0, 4.9, 4.9];
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(radii.to_vec()),
        ..Default::default()
    };
    let mut attempt = shell.clone();
    match fillet_edges(&mut attempt, &edges, Some(&options)) {
        Err(_) => {
            if attempt.len() != shell.len() || attempt.shell_condition() != ShellCondition::Closed {
                return Err(
                    "short-edge collision refusal mutated the shell instead of leaving it closed"
                        .to_owned(),
                );
            }
            Ok(())
        }
        Ok(()) => {
            let result = Solid::try_new(vec![attempt])
                .map_err(|error| format!("short-edge collision try_new: {error:?}"))?;
            audit_vertex_blend("short-edge setback collision", &result, 0.01)?;
            Err("short-edge setback collision returned Ok instead of failing closed".to_owned())
        }
    }
}

/// Fillets all 12 box edges at eight simultaneous corners.
///
/// Runs once with equal radius 5 (SolidCraft 0.68.0 reference:
/// volume=993729.349187 mm^3, V=24 E=48 F=26) and once with per-axis radii
/// (r_x, r_y, r_z) = (3, 5, 8) assigned to x/y/z edges. Both runs audit
/// TCB + GWN + watertightness when the kernel accepts them.
fn fillet_box_all_12_edges() -> Result<(), String> {
    let mut failures = Vec::new();

    let block = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]);
    let shell = block.boundaries()[0].clone();
    let edges = unique_edges(&shell);
    if edges.len() != 12 {
        return Err(format!(
            "all-12 box: expected 12 edges, found {}",
            edges.len()
        ));
    }
    let mut equal = shell.clone();
    match fillet_edges(&mut equal, &edges, Some(&FilletOptions::constant(5.0))) {
        Ok(()) => match Solid::try_new(vec![equal]) {
            Ok(result) => {
                let audit = audit_vertex_blend("all-12 equal-radius box", &result, 0.01)?;
                let inner = 90.0_f64;
                let expected = inner.powi(3)
                    + 6.0 * inner.powi(2) * 5.0
                    + 3.0 * inner * PI * 25.0
                    + 4.0 / 3.0 * PI * 125.0;
                if (audit.solid.volume - expected).abs() > 2.0e-3 * expected {
                    failures.push(format!(
                        "equal-radius all-12 volume {:.3} vs rounded-cube analytic {expected:.3}",
                        audit.solid.volume
                    ));
                }
            }
            Err(error) => failures.push(format!("equal-radius try_new: {error:?}")),
        },
        Err(error) => failures.push(format!("equal-radius refused: {error}")),
    }

    let radii: Vec<f64> = edges
        .iter()
        .map(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            let delta = b - a;
            if delta.x.abs() > delta.y.abs() && delta.x.abs() > delta.z.abs() {
                3.0
            } else if delta.y.abs() > delta.z.abs() {
                5.0
            } else {
                8.0
            }
        })
        .collect();
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(radii),
        ..Default::default()
    };
    let mut per_axis = shell;
    match fillet_edges(&mut per_axis, &edges, Some(&options)) {
        Ok(()) => match Solid::try_new(vec![per_axis]) {
            Ok(result) => {
                audit_vertex_blend("all-12 per-axis-radius box", &result, 0.01)?;
            }
            Err(error) => failures.push(format!("per-axis try_new: {error:?}")),
        },
        Err(error) => failures.push(format!("per-axis refused: {error}")),
    }

    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// Shelling a block that has a through hole, with the top face removed.
///
/// SolidCraft 0.68.0 reference on a 60 x 40 x 20 block with a 12 mm through
/// hole and a 2 mm shell: volume=13069.168 mm^3, V/E/F=20/30/14, closed
/// (Box 165.06 ms, Hole 81.11 ms, Shell 288.07 ms).
fn shelling_block_with_through_hole() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [60.0, 40.0, 20.0]);
    let drill = cylinder_z(30.0, 20.0, -1.0, 6.0, 22.0, 16)?;
    let drilled = difference(&block, &drill, PLANAR_TOL)
        .map_err(|error| format!("through-hole block failed: {}", describe_error(&error)))?;
    let open = [top_open_face(&drilled, 15.0)?];
    finish_shelling_case(
        &ShellingSpec {
            label: "hollow drilled block 60x40x20 t=2",
            oracle_name: "h_shelling_block_with_through_hole",
            thickness: 2.0,
            expected_volume: Some(13_069.168),
            volume_tolerance: 5.0e-3,
            min_allowed: 2.0 * 0.99,
            mesh_tolerance: 0.01,
            wall_tolerance: 0.01,
        },
        &drilled,
        &open,
    )
    .map(|_| ())
}

/// Shelling with a wall thickness close to half the block height.
///
/// SolidCraft 0.68.0 reference on a 40 x 30 x 20 block, 9.9 mm shell, top face
/// removed: closed=true volume=21918.996 mm^3, V/E/F=16/24/11 (Box 163.08 ms,
/// Shell 88.44 ms) with no self-intersection report.
fn shelling_near_overflow() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]);
    let open = [top_open_face(&block, 10.0)?];
    finish_shelling_case(
        &ShellingSpec {
            label: "hollow block 40x30x20 t=9.9",
            oracle_name: "h_shelling_near_overflow",
            thickness: 9.9,
            expected_volume: Some(21_918.996),
            volume_tolerance: 5.0e-3,
            min_allowed: 9.9 * 0.99,
            mesh_tolerance: 0.01,
            wall_tolerance: 0.01,
        },
        &block,
        &open,
    )
    .map(|_| ())
}

/// 64 sequential holes through a plate: O(n^2) stress and timing mark.
fn plate_grid_holes_64() -> Result<(), String> {
    let mut solid = cuboid([0.0, 0.0, 0.0], [80.0, 50.0, 2.0]);
    let radius = 0.3;
    let division = 8usize;
    let xs = [8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0];
    let ys = [6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0];
    let budget = std::time::Duration::from_secs(40);
    let started = Instant::now();
    let mut drilled = 0usize;
    for x in xs {
        for y in ys {
            let drill = cylinder_z(x, y, -0.1, radius, 2.2, division)?;
            solid = difference(&solid, &drill, PLANAR_TOL).map_err(|error| {
                format!(
                    "hole {} at ({x}, {y}) failed after {:?}: {}",
                    drilled + 1,
                    started.elapsed(),
                    describe_error(&error)
                )
            })?;
            drilled += 1;
            if started.elapsed() > budget && drilled < 64 {
                let elapsed = started.elapsed();
                return Err(format!(
                    "64-hole plate: {drilled}/64 holes took {elapsed:?} (budget {} s, avg {:.1} ms/hole): quadratic Boolean slowdown",
                    budget.as_secs(),
                    elapsed.as_secs_f64() * 1000.0 / drilled as f64
                ));
            }
        }
    }
    let polygon_area = 0.5 * division as f64 * radius * radius * (2.0 * PI / division as f64).sin();
    let expected = 80.0 * 50.0 * 2.0 - 64.0 * polygon_area * 2.0;
    assert_valid_solid("64-hole plate", &solid, expected, 5.0e-3, 0.001)
}

/// Fillets the four lateral edges that meet at the apex of a square pyramid.
///
/// Four edges at one vertex is the D.2 vertex-blend case the current backend
/// rejects; an `Ok` result is still audited against the pyramid volume.
fn fillet_pyramid_apex_4edge_vertex() -> Result<(), String> {
    let corners = Vertex::from_points([
        Point3::new(-5.0, -5.0, 0.0),
        Point3::new(5.0, -5.0, 0.0),
        Point3::new(5.0, 5.0, 0.0),
        Point3::new(-5.0, 5.0, 0.0),
    ]);
    let apex = builder::vertex(Point3::new(0.0, 0.0, 10.0));
    let base_edges: Vec<Edge> = (0..4)
        .map(|index| builder::line(&corners[index], &corners[(index + 1) % 4]))
        .collect();
    let lateral_edges: Vec<Edge> = (0..4)
        .map(|index| builder::line(&corners[index], &apex))
        .collect();
    let mut faces: Vec<Face> = (0..4)
        .map(|index| {
            let wire: Wire = wire![
                base_edges[index].clone(),
                lateral_edges[(index + 1) % 4].clone(),
                lateral_edges[index].inverse(),
            ];
            let plane = Plane::new(
                corners[index].point(),
                corners[(index + 1) % 4].point(),
                apex.point(),
            );
            Face::new(vec![wire], plane.into())
        })
        .collect();
    let base_wire: Wire = wire![
        base_edges[0].clone(),
        base_edges[1].clone(),
        base_edges[2].clone(),
        base_edges[3].clone(),
    ];
    let mut base = Face::new(
        vec![base_wire],
        Plane::new(corners[0].point(), corners[1].point(), corners[2].point()).into(),
    );
    base.invert();
    faces.push(base);
    let pyramid = Solid::try_new(vec![faces.into()])
        .map_err(|error| format!("square pyramid is invalid: {error:?}"))?;
    let shell = pyramid
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "square pyramid has no shell".to_owned())?;
    let apex_point = apex.point();
    let apex_edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a - apex_point).magnitude() < 1.0e-9 || (b - apex_point).magnitude() < 1.0e-9
        })
        .collect();
    if apex_edges.len() != 4 {
        return Err(format!(
            "expected 4 edges at the pyramid apex, found {}",
            apex_edges.len()
        ));
    }
    let mut shell = shell;
    match fillet_edges(&mut shell, &apex_edges, Some(&FilletOptions::constant(1.0))) {
        Ok(()) => {
            let result =
                Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))?;
            let audit = audit_solid("four-edge pyramid apex fillet", &result, 0.01)?;
            let original = 100.0 * 10.0 / 3.0;
            if audit.volume >= original || audit.volume <= 0.5 * original {
                Err(format!(
                    "four-edge pyramid apex fillet: volume {:.6}, expected between {:.3} and {original:.3}",
                    audit.volume,
                    0.5 * original
                ))
            } else {
                Ok(())
            }
        }
        Err(error) => Err(format!(
            "FAIL (vertex blend unsupported): 4-edge pyramid apex fillet refused: {error}"
        )),
    }
}

/// Shelling a sharp-cornered block where the inward offset runs out of room.
///
/// SolidCraft 0.68.0 reference on a 40 x 30 x 20 block, top face removed:
/// thickness 14.9 mm gives closed=true volume=23989.596 mm^3, V/E/F=16/24/11;
/// thickness 15.1 mm is refused fail-closed with "the wall may be too thick:
/// no room for a cavity could be shown inside the body".
fn shelling_sharp_corner_overflow() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]);
    let open = [top_open_face(&block, 10.0)?];
    finish_shelling_case(
        &ShellingSpec {
            label: "hollow block 40x30x20 t=14.9",
            oracle_name: "h_shelling_sharp_corner_overflow",
            thickness: 14.9,
            expected_volume: Some(23_989.596),
            volume_tolerance: 5.0e-3,
            min_allowed: 14.9 * 0.99,
            mesh_tolerance: 0.01,
            wall_tolerance: 0.01,
        },
        &block,
        &open,
    )?;
    match shell_solid(&block, &open, 15.1) {
        Err(ShellError::WallTooThick) => Ok(()),
        Err(error) => Err(format!(
            "15.1 mm wall must fail with WallTooThick, got {error}"
        )),
        Ok(_) => Err("15.1 mm wall unexpectedly succeeded instead of WallTooThick".to_owned()),
    }
}

/// Shelling a curved NURBS block.
///
/// SolidCraft 0.68.0 documents that shelling refuses bodies with lofted or
/// swept faces ("offset: only bodies with planes, cylinders, cones, spheres and
/// tori"); Builder shells the wavy block, so its STEP is still exported for the
/// antipodal GWN oracle and Gmsh order 2, while the independent watertightness
/// and wall-thickness audits report whatever defects remain.
fn shelling_nurbs_curved() -> Result<(), String> {
    let block = crate::cases::suite_i::wavy_block([0.0, 0.0, 0.0], 20.0, 0.5, 10.0)?;
    let open = [top_open_face(&block, 9.0)?];
    finish_shelling_case(
        &ShellingSpec {
            label: "hollow wavy NURBS block t=0.5",
            oracle_name: "h_shelling_nurbs_curved",
            thickness: 0.5,
            expected_volume: None,
            volume_tolerance: 5.0e-3,
            min_allowed: 0.5 * 0.99,
            mesh_tolerance: 0.005,
            wall_tolerance: 0.005,
        },
        &block,
        &open,
    )
    .map(|_| ())
}

struct ShellingSpec<'a> {
    label: &'a str,
    oracle_name: &'a str,
    thickness: f64,
    expected_volume: Option<f64>,
    volume_tolerance: f64,
    min_allowed: f64,
    mesh_tolerance: f64,
    wall_tolerance: f64,
}

fn finish_shelling_case(
    spec: &ShellingSpec,
    source: &Solid,
    open_faces: &[FaceId<Surface>],
) -> Result<ShellingAudit, String> {
    let shelled = shell_solid(source, open_faces, spec.thickness)
        .map_err(|error| format!("{}: shell_solid failed: {error}", spec.label))?;
    // Export before auditing so a shelling finding still leaves its STEP file
    // available to the external oracles for cross-checking.
    crate::cases::suite_g::write_step(spec.oracle_name, &shelled)?;
    let audit = audit_shelled(
        spec.label,
        source,
        &shelled,
        &ShellingAuditOptions {
            target_thickness: spec.thickness,
            min_allowed: spec.min_allowed,
            mesh_tolerance: spec.mesh_tolerance,
            wall_tolerance: spec.wall_tolerance,
            max_samples: 512,
        },
    )?;
    let wall_summary = format!(
        "volume={:.6}, wall samples={} min={:.6} max={:.6} mean={:.6} p99_error={:.3e} thin={}",
        audit.volume,
        audit.wall.samples,
        audit.wall.min_thickness,
        audit.wall.max_thickness,
        audit.wall.mean_thickness,
        audit.wall.p99_error,
        audit.wall.thin_samples
    );
    if !audit.geometrically_consistent
        || !audit.gwn_consistent
        || audit.gwn_flipped != 0
        || audit.gwn_open != 0
        || audit.gwn_nested != 0
        || !audit.watertight
        || audit.self_intersections != 0
        || audit.faces == 0
        || audit.outer_triangles == 0
        || audit.inner_triangles == 0
    {
        return Err(format!(
            "{}: shelled audit failed (consistent={}, gwn={}/{}/{}/{} int_defect={:.3e} pair_jump={:.3e}, watertight={:?}, si={}, faces={}, outer_tris={}, inner_tris={}); {wall_summary}",
            spec.label,
            audit.geometrically_consistent,
            audit.gwn_consistent,
            audit.gwn_flipped,
            audit.gwn_open,
            audit.gwn_nested,
            audit.winding_integer_defect,
            audit.winding_pair_jump_defect,
            audit.watertightness,
            audit.self_intersections,
            audit.faces,
            audit.outer_triangles,
            audit.inner_triangles
        ));
    }
    if let Some(expected) = spec.expected_volume {
        let allowed = spec.volume_tolerance * expected.abs().max(1.0);
        if (audit.volume - expected).abs() > allowed {
            return Err(format!(
                "{}: volume {:.6}, expected {expected:.6} (allowed {allowed:.3e}); wall min={:.6} max={:.6} mean={:.6} p99_error={:.3e}",
                spec.label,
                audit.volume,
                audit.wall.min_thickness,
                audit.wall.max_thickness,
                audit.wall.mean_thickness,
                audit.wall.p99_error
            ));
        }
    }
    if !audit.wall.is_acceptable() {
        return Err(format!(
            "{}: wall thickness rejected (target={}, min_allowed={}): samples={}, min={:.6}, max={:.6}, mean={:.6}, p99_error={:.3e}, thin_samples={}",
            spec.label,
            spec.thickness,
            spec.min_allowed,
            audit.wall.samples,
            audit.wall.min_thickness,
            audit.wall.max_thickness,
            audit.wall.mean_thickness,
            audit.wall.p99_error,
            audit.wall.thin_samples
        ));
    }
    let step = step_roundtrip(
        spec.label,
        spec.oracle_name,
        &shelled,
        audit.volume,
        spec.mesh_tolerance,
    )?;
    if !step.path.is_file()
        || !step.volume.is_finite()
        || step.relative_volume_delta > 5.0e-4
        || !step.gwn_consistent
        || !step.watertight
        || step.self_intersections != 0
    {
        return Err(format!(
            "{}: STEP round-trip audit failed (path={}, volume={:.6}, delta={:.3e}, gwn={}, watertight={}, si={})",
            spec.label,
            step.path.display(),
            step.volume,
            step.relative_volume_delta,
            step.gwn_consistent,
            step.watertight,
            step.self_intersections
        ));
    }
    Ok(audit)
}

fn mesh_volume(solid: &Solid) -> f64 {
    solid.triangulation(0.01).to_polygon().volume()
}

fn cylinder_x(
    x0: f64,
    cy: f64,
    cz: f64,
    radius: f64,
    height: f64,
    division: usize,
) -> Result<Solid, String> {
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
}
