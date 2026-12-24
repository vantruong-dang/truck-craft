//! Suite I: research adversarial NURBS and curved Boolean probes.
//!
//! Every case is a real attempt, derived from the 2025--2026 B-Rep/NURBS
//! literature. A probe that the Builder kernel cannot handle yet is reported
//! as an honest `FAIL` with its measurements; nothing here silently skips.
//!
//! - `nurbs_partial_overlap_islands`: Overlap Region SSI (SIGGRAPH Asia 2025).
//! - `nurbs_small_loop_tangency`: Small Loops and Tangent Intersections (TOG 2026).
//! - `boolean_boundary_crossing_trim`: Hybrid Boolean (SIGGRAPH 2025), slides 29--30.
//! - `boolean_4sphere_singular_point`: Hybrid Boolean (SIGGRAPH 2025), slide 37.
//! - `curved_grid_boolean_stress`: combined NURBS/curved Boolean stress.
//! - `viviani_common`, `ice_cream_cone`, `small_cylinder_raised_a_hundredth_common`,
//!   `box_pocket_rounded_then_cut`: tangent-contact probes adapted from
//!   `bmander/brep-bench`.

use super::super::check::{
    PLANAR_TOL, audit_solid, audit_vertex_blend, audit_winding, cuboid, cylinder_z, describe_error,
    sphere, triangle_mesh, unique_edges, with_time_budget,
};
use crate::brep_measure::audit_solid_measurements;
use crate::check::{boolean_and as and, boolean_difference as difference, boolean_or as or};
use crate::step_load::load_step_bodies_clean;
use crate::{BenchCase, Suite};
use std::f64::consts::{PI, TAU};
use std::result::Result;
use std::time::{Duration, Instant};
use truck_craft_geometry::prelude::{
    BsplineSurface, GeneralSurfacePatch, InnerSpace, KnotVector, Plane, Point3, Rad, Sphere,
    SsiSurfaceSource, SurfaceDomain, Vector3, Vector4, intersect_surface_patches,
};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::shell_solid;
use truck_craft_verify::{
    BoundaryCandidate, MeasurementReference, STEP_MEASUREMENT_TOLERANCE, antipodal_winding_report,
    audit_fail_closed_sweep, self_intersection_count, shared_edge_watertightness,
};

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("i/", $name),
            suite: Suite::I,
            description: $description,
            run: $run,
        }
    };
}

/// Returns all Suite I cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "nurbs_partial_overlap_islands",
            "two NURBS patches coincident on separated islands and apart between them",
            nurbs_partial_overlap_islands
        ),
        case!(
            "nurbs_small_loop_tangency",
            "sphere and plane nearly tangent: one tiny closed SSI loop",
            nurbs_small_loop_tangency
        ),
        case!(
            "boolean_boundary_crossing_trim",
            "cylinder cutting a NURBS block right at its trimmed side boundary",
            boolean_boundary_crossing_trim
        ),
        case!(
            "boolean_4sphere_singular_point",
            "four spheres meeting at one common singular contact point",
            boolean_4sphere_singular_point
        ),
        case!(
            "curved_grid_boolean_stress",
            "four cylinders and two spheres subtracted from a wavy NURBS block",
            curved_grid_boolean_stress
        ),
        case!(
            "tess_near_touching_boundaries",
            "JCDE tessellation: two hole boundaries 0.01 mm apart on one face",
            tess_near_touching_boundaries
        ),
        case!(
            "tess_endpoint_tangent_opposite_curvature",
            "JCDE tessellation: shared endpoints with near-equal tangent and opposite curvature",
            tess_endpoint_tangent_opposite_curvature
        ),
        case!(
            "tess_non_monotone_boundary",
            "JCDE tessellation: boundary curve whose parameter is not monotone",
            tess_non_monotone_boundary
        ),
        case!(
            "viviani_common",
            "brep-bench: sphere r=10 common with tangent cylinder r=5 (Viviani solid)",
            viviani_common
        ),
        case!(
            "ice_cream_cone",
            "brep-bench: ball r=15 union with a cone tangent along its rim",
            ice_cream_cone
        ),
        case!(
            "small_cylinder_raised_a_hundredth_common",
            "brep-bench: two 0.75 um-scale cylinders raised by 1% of their height",
            small_cylinder_raised_a_hundredth_common
        ),
        case!(
            "box_pocket_rounded_then_cut",
            "brep-bench: rounded-corner pocket then through cut preserves cylinder faces",
            box_pocket_rounded_then_cut
        ),
        case!(
            "v011_boxes_common",
            "brep-bench repro: two 10-cubes overlapping at a corner, common intersection",
            v011_boxes_common
        ),
        case!(
            "v011_boxes_cut",
            "brep-bench repro: shifted 10-cube difference",
            v011_boxes_cut
        ),
        case!(
            "v011_boxes_union",
            "brep-bench repro: shifted 10-cube union",
            v011_boxes_union
        ),
        case!(
            "v011_hemisphere",
            "brep-bench repro: sphere r=5 minus lower half-space",
            v011_hemisphere
        ),
        case!(
            "v011_half_torus",
            "brep-bench repro: torus R=10 r=2 minus x<=0 half-space",
            v011_half_torus
        ),
        case!(
            "v011_cone_frustum",
            "brep-bench repro: revolved line-profile cone frustum r=5..2 h=6",
            v011_cone_frustum
        ),
        case!(
            "v011_box_minus_through_cylinder",
            "brep-bench repro: 10-cube drilled by r=3 through cylinder (1.3e-5 STEP drift)",
            v011_box_minus_through_cylinder
        ),
        case!(
            "v011_acid6_sphere_r500",
            "acid-6 repro: sphere R=500 cut 0.00025 below its pole",
            v011_acid6_sphere_r500
        ),
        case!(
            "v011_acid7_revolved_cone",
            "acid-7 repro: revolved cone frustum r=100..40 h=200",
            v011_acid7_revolved_cone
        ),
        case!(
            "brep410_l_block_open_step_sharp",
            "brep-bench PR #410 repro: L-block shelled 1 inward open at its step (1e-6 exact measure)",
            brep410_l_block_open_step_sharp
        ),
        case!(
            "brep410_plate_cross_drilled",
            "brep-bench PR #410 repro: plate with two z-holes and cross bore (1e-6 exact measure)",
            brep410_plate_cross_drilled
        ),
        case!(
            "brep410_steinmetz_union",
            "brep-bench PR #410 repro: union of two perpendicular r=5 L=30 cylinders (1e-6 exact measure)",
            brep410_steinmetz_union
        ),
        case!(
            "brep410_fillet_box_all_edges",
            "brep-bench PR #410 repro: 10-cube with all 12 edges rounded r=1 (1e-6 exact measure)",
            brep410_fillet_box_all_edges
        ),
        case!(
            "brep410_elliptic_hole",
            "brep-bench PR #410 repro: 24x16x8 block with an elliptic through hole (1e-6 exact measure)",
            brep410_elliptic_hole
        ),
        case!(
            "brep410_aslant_drill_turn90",
            "brep-bench holdout repro: 10-cube drilled aslant at tilt 18 deg, turn 90/89.99991/90.00009 deg (1e-6 STEP measure + GWN)",
            brep410_aslant_drill_turn90
        ),
        case!(
            "brep410_two_balls_common_tiny",
            "brep-bench holdout repro: two-balls common at two thin-lens probes (1e-6 STEP measure, orientation and boundary sweep)",
            brep410_two_balls_common_tiny
        ),
    ]
}

/// Number of control points per direction minus one for the wavy patches.
const WAVY_DIVISIONS: usize = 5;

/// Degree of the wavy patches in both directions.
const WAVY_DEGREE: usize = 3;

/// Builds a wavy B-spline face whose boundary is the flat rectangle at
/// `origin.z` and whose interior waves by `amplitude`.
fn wavy_face(
    origin: [f64; 3],
    size: f64,
    amplitude: f64,
) -> Result<(Face, BsplineSurface<Point3>), String> {
    let count = WAVY_DIVISIONS + 1;
    let mut knots = vec![0.0; WAVY_DEGREE + 1];
    (1..count - WAVY_DEGREE).for_each(|index| {
        knots.push(index as f64 / (count - WAVY_DEGREE) as f64);
    });
    knots.extend(std::iter::repeat_n(1.0, WAVY_DEGREE + 1));
    let knots = KnotVector::from(knots);
    let rows = (0..count)
        .map(|row| {
            (0..count)
                .map(|column| {
                    let u = row as f64 / WAVY_DIVISIONS as f64;
                    let v = column as f64 / WAVY_DIVISIONS as f64;
                    Point3::new(
                        origin[0] + size * u,
                        origin[1] + size * v,
                        origin[2] + amplitude * (TAU * u).sin() * (TAU * v).sin(),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let surface = BsplineSurface::try_new((knots.clone(), knots), rows)
        .map_err(|error| format!("wavy B-spline surface is invalid: {error}"))?;
    let wire = rectangle_wire(origin, size);
    Ok((Face::new(vec![wire], surface.clone().into()), surface))
}

/// Counter-clockwise rectangle wire in the plane `z = origin.z`.
fn rectangle_wire(origin: [f64; 3], size: f64) -> Wire {
    let vertices = builder::vertices([
        Point3::new(origin[0], origin[1], origin[2]),
        Point3::new(origin[0] + size, origin[1], origin[2]),
        Point3::new(origin[0] + size, origin[1] + size, origin[2]),
        Point3::new(origin[0], origin[1] + size, origin[2]),
    ]);
    wire![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
        builder::line(&vertices[2], &vertices[3]),
        builder::line(&vertices[3], &vertices[0]),
    ]
}

/// Extrudes a wavy face; the result has identical wavy caps `height` apart, so
/// its volume is exactly `size^2 * height`.
pub(crate) fn wavy_block(
    origin: [f64; 3],
    size: f64,
    amplitude: f64,
    height: f64,
) -> Result<Solid, String> {
    let (face, _) = wavy_face(origin, size, amplitude)?;
    Ok(builder::extrude(&face, Vector3::unit_z() * height))
}

/// Two NURBS patches that coincide on the first and last knot span while
/// being separated in between: two overlap islands with a gap between them.
fn nurbs_partial_overlap_islands() -> Result<(), String> {
    let control_count = 9usize;
    let knot_u = KnotVector::from(vec![
        0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0, 7.0,
    ]);
    let knot_v = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
    let rows = |lifted: bool| {
        (0..control_count)
            .map(|row| {
                (0..2)
                    .map(|column| {
                        let lift = lifted && (3..6).contains(&row);
                        Vector4::new(row as f64, column as f64, if lift { 0.5 } else { 0.0 }, 1.0)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let surface_a = BsplineSurface::try_new((knot_u.clone(), knot_v.clone()), rows(false))
        .map_err(|error| format!("island patch A is invalid: {error}"))?;
    let surface_b = BsplineSurface::try_new((knot_u, knot_v), rows(true))
        .map_err(|error| format!("island patch B is invalid: {error}"))?;
    let domain = SurfaceDomain::new(0.0, 7.0, 0.0, 1.0)
        .map_err(|error| format!("island domain is invalid: {error}"))?;
    let patch_a = GeneralSurfacePatch::new(surface_a, domain)
        .map_err(|error| format!("island patch A rejected: {error}"))?;
    let patch_b = GeneralSurfacePatch::new(surface_b, domain)
        .map_err(|error| format!("island patch B rejected: {error}"))?;
    let result = intersect_surface_patches(&patch_a, &patch_b, 1.0e-7)
        .map_err(|error| format!("partial-overlap SSI failed: {error}"))?;
    let finite = result
        .branches
        .iter()
        .flat_map(|branch| &branch.points)
        .all(|point| point.x.is_finite() && point.y.is_finite() && point.z.is_finite());
    if !result.has_coincident_region {
        return Err(format!(
            "partial-overlap SSI missed the coincident islands: branches={}, singular={}, isolated={}, finite={finite}",
            result.branches.len(),
            result.singular_points.len(),
            result.isolated_points.len()
        ));
    }
    if !finite {
        return Err("partial-overlap SSI returned a non-finite branch sample".to_owned());
    }
    Ok(())
}

/// Sphere and plane almost tangent: the intersection is one very small
/// closed loop whose radius follows from the offset.
fn nurbs_small_loop_tangency() -> Result<(), String> {
    let radius = 1.0;
    let offset = 1.0e-4;
    let sphere = Sphere::new(Point3::origin(), radius);
    let plane_origin = Point3::new(radius - offset, 0.0, 0.0);
    let plane = Plane::new(
        plane_origin,
        plane_origin + Vector3::unit_y(),
        plane_origin + Vector3::unit_z(),
    );
    let sphere_domain = SurfaceDomain::new(0.0, 1.0, 0.0, 1.0)
        .map_err(|error| format!("sphere domain is invalid: {error}"))?;
    let plane_domain = SurfaceDomain::new(-0.05, 0.05, -0.05, 0.05)
        .map_err(|error| format!("plane domain is invalid: {error}"))?;
    let sphere_patch = sphere
        .to_ssi_patch(sphere_domain)
        .map_err(|error| format!("sphere patch rejected: {error}"))?;
    let plane_patch = plane
        .to_ssi_patch(plane_domain)
        .map_err(|error| format!("plane patch rejected: {error}"))?;
    let result = intersect_surface_patches(&sphere_patch, &plane_patch, 1.0e-7)
        .map_err(|error| format!("tangent small-loop SSI failed: {error}"))?;
    if result.branches.len() != 1 {
        return Err(format!(
            "tangent small-loop SSI returned {} branches, expected 1 (singular={}, isolated={})",
            result.branches.len(),
            result.singular_points.len(),
            result.isolated_points.len()
        ));
    }
    let branch = &result.branches[0];
    if !branch.closed {
        return Err("tangent small-loop SSI returned an open branch".to_owned());
    }
    let expected_radius = (radius * radius - (radius - offset) * (radius - offset)).sqrt();
    let max_deviation = branch
        .points
        .iter()
        .map(|point| {
            (point.x - (radius - offset))
                .abs()
                .max(((point.y * point.y + point.z * point.z).sqrt() - expected_radius).abs())
        })
        .fold(0.0_f64, f64::max);
    if max_deviation > 1.0e-3 {
        return Err(format!(
            "tangent small-loop SSI branch deviates {max_deviation:.3e} mm from the expected circle (r={expected_radius:.3e}, {} samples)",
            branch.points.len()
        ));
    }
    Ok(())
}

/// Cuts a cylinder through a wavy NURBS block with its axis so close to the
/// side boundary that the intersection curve crosses the trim edge.
fn boolean_boundary_crossing_trim() -> Result<(), String> {
    let size = 10.0;
    let height = 10.0;
    let amplitude = 0.5;
    let block = wavy_block([0.0, 0.0, 0.0], size, amplitude, height)?;
    let radius = 1.5;
    let center = (size - 0.5, size / 2.0);
    let drill = cylinder_z(center.0, center.1, -1.0, radius, height + 2.0, 16)?;
    let result = difference(&block, &drill, PLANAR_TOL)
        .map_err(|error| format!("boundary-crossing cut failed: {}", describe_error(&error)))?;
    let audit = audit_solid("boundary-crossing NURBS cut", &result, 0.01)?;
    // Area of the drill footprint inside the square, by a deterministic grid.
    let removed_area = circle_square_overlap(center, radius, size, 512);
    let expected = (size * size - removed_area) * height;
    let allowed = 0.01 * expected;
    if (audit.volume - expected).abs() > allowed {
        return Err(format!(
            "boundary-crossing NURBS cut: volume {:.6}, expected {expected:.6} (removed area {removed_area:.6})",
            audit.volume
        ));
    }
    audit_winding("boundary-crossing NURBS cut", &result, 0.01).map(|_| ())
}

/// Area of a circle inside `[0, size]^2`, by midpoint integration.
fn circle_square_overlap(center: (f64, f64), radius: f64, size: f64, divisions: usize) -> f64 {
    let low = (center.0 - radius).max(0.0);
    let high = (center.0 + radius).min(size);
    let low_y = (center.1 - radius).max(0.0);
    let high_y = (center.1 + radius).min(size);
    let step_x = (high - low) / divisions as f64;
    let step_y = (high_y - low_y) / divisions as f64;
    let cell = step_x * step_y;
    (0..divisions)
        .map(|i| {
            let x = low + (i as f64 + 0.5) * step_x;
            (0..divisions)
                .filter(|j| {
                    let y = low_y + (*j as f64 + 0.5) * step_y;
                    (x - center.0).powi(2) + (y - center.1).powi(2) <= radius * radius
                })
                .count()
        })
        .sum::<usize>() as f64
        * cell
}

/// Four equal spheres that all pass through the origin, arranged on the
/// vertices of a tetrahedron so the origin is a shared singular contact.
fn boolean_4sphere_singular_point() -> Result<(), String> {
    let radius = 2.0;
    let directions = [
        Vector3::new(1.0, 1.0, 1.0).normalize(),
        Vector3::new(1.0, -1.0, -1.0).normalize(),
        Vector3::new(-1.0, 1.0, -1.0).normalize(),
        Vector3::new(-1.0, -1.0, 1.0).normalize(),
    ];
    let centers: Vec<Point3> = directions
        .iter()
        .map(|direction| Point3::origin() + *direction * radius)
        .collect();
    let spheres = centers
        .iter()
        .map(|center| sphere(*center, radius, 8))
        .collect::<Result<Vec<_>, String>>()?;
    let mut union = spheres[0].clone();
    for sphere in &spheres[1..] {
        union = or(&union, sphere, PLANAR_TOL).map_err(|error| {
            format!(
                "four-sphere union at the singular contact failed: {}",
                describe_error(&error)
            )
        })?;
    }
    let audit = audit_solid("four-sphere singular union", &union, 0.01)?;
    let reference = union_of_spheres_volume(&centers, radius, 96);
    let allowed = 0.02 * reference;
    if (audit.volume - reference).abs() > allowed {
        return Err(format!(
            "four-sphere singular union: volume {:.6}, grid reference {reference:.6}",
            audit.volume
        ));
    }
    audit_winding("four-sphere singular union", &union, 0.01).map(|_| ())
}

/// Deterministic midpoint-grid volume of a union of equal spheres.
fn union_of_spheres_volume(centers: &[Point3], radius: f64, divisions: usize) -> f64 {
    let min = centers.iter().fold(
        Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        |min, center| {
            Point3::new(
                min.x.min(center.x - radius),
                min.y.min(center.y - radius),
                min.z.min(center.z - radius),
            )
        },
    );
    let max = centers.iter().fold(
        Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        |max, center| {
            Point3::new(
                max.x.max(center.x + radius),
                max.y.max(center.y + radius),
                max.z.max(center.z + radius),
            )
        },
    );
    let step = [
        (max.x - min.x) / divisions as f64,
        (max.y - min.y) / divisions as f64,
        (max.z - min.z) / divisions as f64,
    ];
    let cell = step[0] * step[1] * step[2];
    let radius_squared = radius * radius;
    (0..divisions)
        .map(|i| {
            (0..divisions)
                .map(|j| {
                    (0..divisions)
                        .filter(|k| {
                            let point = Point3::new(
                                min.x + (i as f64 + 0.5) * step[0],
                                min.y + (j as f64 + 0.5) * step[1],
                                min.z + (*k as f64 + 0.5) * step[2],
                            );
                            centers
                                .iter()
                                .any(|center| (point - *center).magnitude2() <= radius_squared)
                        })
                        .count()
                })
                .sum::<usize>()
        })
        .sum::<usize>() as f64
        * cell
}

/// Subtracts four cylinders and two spheres from a wavy NURBS block under a
/// time budget and checks the result with the Antipodal winding probes.
fn curved_grid_boolean_stress() -> Result<(), String> {
    let size = 20.0;
    let height = 12.0;
    let mut solid = wavy_block([0.0, 0.0, 0.0], size, 0.6, height)?;
    let block_volume = size * size * height;
    let mut removed = 0.0;
    let budget = std::time::Duration::from_secs(60);
    let started = Instant::now();
    let cylinders = [(4.0, 4.0), (16.0, 4.0), (4.0, 16.0), (16.0, 16.0)];
    for (index, (x, y)) in cylinders.into_iter().enumerate() {
        let drill = cylinder_z(x, y, -1.0, 1.2, height + 2.0, 16)?;
        solid = difference(&solid, &drill, PLANAR_TOL).map_err(|error| {
            format!(
                "curved-grid cylinder {index} failed after {:?}: {}",
                started.elapsed(),
                describe_error(&error)
            )
        })?;
        removed += std::f64::consts::PI * 1.2 * 1.2 * height;
        if started.elapsed() > budget {
            return Err(format!(
                "curved-grid stress exceeded {budget:?} after {} tools",
                index + 1
            ));
        }
    }
    let sphere_radius = 1.5;
    for (index, (x, y)) in [(10.0, 6.0), (10.0, 14.0)].into_iter().enumerate() {
        let cutter = sphere(Point3::new(x, y, height / 2.0), sphere_radius, 8)?;
        solid = difference(&solid, &cutter, PLANAR_TOL).map_err(|error| {
            format!(
                "curved-grid sphere {index} failed after {:?}: {}",
                started.elapsed(),
                describe_error(&error)
            )
        })?;
        removed += 4.0 / 3.0 * std::f64::consts::PI * sphere_radius.powi(3);
        if started.elapsed() > budget {
            return Err(format!(
                "curved-grid stress exceeded {budget:?} after {} tools",
                index + 5
            ));
        }
    }
    let audit = audit_solid("curved-grid NURBS stress", &solid, 0.01)?;
    let expected = block_volume - removed;
    let allowed = 0.02 * expected;
    if (audit.volume - expected).abs() > allowed {
        return Err(format!(
            "curved-grid NURBS stress: volume {:.6}, expected {expected:.6} ({:.1} s)",
            audit.volume,
            started.elapsed().as_secs_f64()
        ));
    }
    audit_winding("curved-grid NURBS stress", &solid, 0.01).map(|_| ())
}

/// Runs the `SI == 0` tessellation gate on one solid.
fn tessellation_gate(label: &str, solid: &Solid, chord: f64) -> Result<(), String> {
    let mesh = triangle_mesh(solid, chord);
    let intersections = self_intersection_count(&mesh, chord);
    if intersections == 0 {
        Ok(())
    } else {
        Err(format!(
            "{label}: tessellation has {intersections} self-intersecting triangle pairs at chord {chord} (watertightness {:?})",
            shared_edge_watertightness(&mesh, chord)
        ))
    }
}

/// JCDE 2025/2026 case: a plate whose two hole boundaries nearly touch.
fn tess_near_touching_boundaries() -> Result<(), String> {
    let outer = rectangle_wire([0.0, 0.0, 0.0], 10.0);
    let hole = |center: f64| -> Wire {
        primitive::circle(
            Point3::new(center + 1.0, 5.0, 0.0),
            Point3::new(center, 5.0, 0.0),
            Vector3::unit_z(),
            24,
        )
        .inverse()
    };
    let face = Face::new(
        vec![outer, hole(4.0), hole(6.01)],
        Plane::new(
            Point3::origin(),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        )
        .into(),
    );
    let solid: Solid = builder::extrude(&face, Vector3::unit_z() * 2.0);
    tessellation_gate("near-touching hole boundaries", &solid, 0.002)
}

/// JCDE 2025/2026 case: two arcs share their endpoints, with nearly equal
/// tangents there but curvature of opposite sign.
fn tess_endpoint_tangent_opposite_curvature() -> Result<(), String> {
    let start = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let end = builder::vertex(Point3::new(10.0, 0.0, 0.0));
    let upper: Edge = builder::circle_arc(&start, &end, Point3::new(5.0, 2.0, 0.0));
    let lower: Edge = builder::circle_arc(&end, &start, Point3::new(5.0, 1.0, 0.0));
    let wire: Wire = wire![upper, lower];
    let face = builder::try_attach_plane(&[wire])
        .map_err(|error| format!("endpoint-tangent crescent was rejected: {error:?}"))?;
    let solid: Solid = builder::extrude(&face, Vector3::unit_z());
    tessellation_gate("endpoint-tangent crescent", &solid, 0.005)
}

/// JCDE 2025/2026 case: a boundary B-spline whose parameter is not monotone.
fn tess_non_monotone_boundary() -> Result<(), String> {
    let start = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let end = builder::vertex(Point3::new(10.0, 0.0, 0.0));
    let wiggly: Edge = builder::bezier(
        &start,
        &end,
        vec![Point3::new(8.0, 3.0, 0.0), Point3::new(3.0, -3.0, 0.0)],
    );
    let back: Edge = builder::line(&end, &start);
    let wire: Wire = wire![wiggly, back];
    let face = Face::new(
        vec![wire],
        Plane::new(
            Point3::origin(),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        )
        .into(),
    );
    let solid: Solid = builder::extrude(&face, Vector3::unit_z());
    tessellation_gate("non-monotone boundary", &solid, 0.01)
}

/// Runs the curved-grid scaling probe for the `--scaling` CLI switch.
///
/// Each row separates the Boolean cost (kernel SSI, classification and shell
/// assembly), the TCB audit (tessellation included) and the Antipodal GWN
/// probes. The split between SSI, classification and shell construction is
/// internal to the kernel and not observable from this harness.
pub fn scaling_table() -> String {
    let mut table = String::from(
        "| N | tools | Boolean ms | TCB+tessellation ms | Antipodal GWN ms | total ms | faces | outcome |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n",
    );
    for grid in [2usize, 4, 8] {
        let row = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scaling_row(grid)))
            .unwrap_or_else(|_| format!("| {grid} | - | - | - | - | - | - | panicked |\n"));
        table.push_str(&row);
    }
    table
}

fn scaling_row(n: usize) -> String {
    let started = Instant::now();
    let size = 20.0;
    let height = 12.0;
    let mut solid = match wavy_block([0.0, 0.0, 0.0], size, 0.6, height) {
        Ok(solid) => solid,
        Err(error) => {
            return format!("| {n} | 0 | - | - | - | - | - | build failed: {error} |\n");
        }
    };
    let boolean_started = Instant::now();
    let side = ((n as f64).sqrt().ceil() as usize).max(1);
    let mut tools = 0;
    'grid: for i in 0..side {
        for j in 0..side {
            if tools == n {
                break 'grid;
            }
            let x = 4.0 + (size - 8.0) * i as f64 / (side.saturating_sub(1)).max(1) as f64;
            let y = 4.0 + (size - 8.0) * j as f64 / (side.saturating_sub(1)).max(1) as f64;
            let drill = match cylinder_z(x, y, -1.0, 1.0, height + 2.0, 16) {
                Ok(drill) => drill,
                Err(error) => {
                    return format!(
                        "| {n} | {tools} | - | - | - | - | - | drill failed: {error} |\n"
                    );
                }
            };
            match difference(&solid, &drill, PLANAR_TOL) {
                Ok(next) => {
                    solid = next;
                    tools += 1;
                }
                Err(error) => {
                    let boolean_ms = boolean_started.elapsed().as_secs_f64() * 1000.0;
                    return format!(
                        "| {n} | {tools} | {boolean_ms:.1} | - | - | - | - | boolean failed: {} |\n",
                        describe_error(&error)
                    );
                }
            }
        }
    }
    let boolean_ms = boolean_started.elapsed().as_secs_f64() * 1000.0;
    let audit_started = Instant::now();
    let audit = match audit_solid(&format!("scaling N={n}"), &solid, 0.01) {
        Ok(audit) => audit,
        Err(error) => {
            return format!(
                "| {n} | {tools} | {boolean_ms:.1} | - | - | - | - | audit failed: {error} |\n"
            );
        }
    };
    let faces = solid.face_iter().count();
    let audit_ms = audit_started.elapsed().as_secs_f64() * 1000.0;
    let mesh = triangle_mesh(&solid, 0.01);
    let gwn_started = Instant::now();
    let report = antipodal_winding_report(&mesh, 0.0, 256);
    let gwn_ms = gwn_started.elapsed().as_secs_f64() * 1000.0;
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    format!(
        "| {n} | {tools} | {boolean_ms:.1} | {audit_ms:.1} | {gwn_ms:.1} | {total_ms:.1} | {faces} | volume {:.3}, GWN {} |\n",
        audit.volume,
        if report.is_consistent(0.05) {
            "consistent"
        } else {
            "INCONSISTENT"
        }
    )
}

/// Sphere whose poles lie on the y axis and whose meridian seams avoid the
/// positive x axis, as `brep-bench` prescribes for tangent-contact probes.
fn rotated_sphere(radius: f64, divisions: usize) -> Result<Solid, String> {
    let sphere = sphere(Point3::origin(), radius, divisions)?;
    let poles_on_y = builder::rotated(
        &sphere,
        Point3::origin(),
        Vector3::unit_x(),
        Rad(std::f64::consts::FRAC_PI_2),
    );
    Ok(builder::rotated(
        &poles_on_y,
        Point3::origin(),
        Vector3::unit_y(),
        Rad(PI / 12.0),
    ))
}

/// Z-aligned cylinder whose seam starts at an explicit point on the base rim.
fn seam_cylinder_z(
    axis_x: f64,
    axis_y: f64,
    seam_x: f64,
    seam_y: f64,
    z0: f64,
    height: f64,
    division: usize,
) -> Result<Solid, String> {
    let center = Point3::new(axis_x, axis_y, z0);
    let start = Point3::new(seam_x, seam_y, z0);
    let rim: Wire = primitive::circle(start, center, Vector3::unit_z(), division);
    let base = builder::try_attach_plane(&[rim])
        .map_err(|error| format!("failed to attach planar cap to seam cylinder: {error:?}"))?;
    Ok(builder::extrude(&base, Vector3::unit_z() * height))
}

/// Exact solid cone built by revolving the triangle `(apex, rim, base axis)`
/// around the z axis and orienting the closed shell outward.
fn cone_solid(radius: f64, z_base: f64, apex_z: f64, division: usize) -> Result<Solid, String> {
    let apex = builder::vertex(Point3::new(0.0, 0.0, apex_z));
    let rim_point = builder::vertex(Point3::new(radius, 0.0, z_base));
    let base_axis = builder::vertex(Point3::new(0.0, 0.0, z_base));
    let wire: Wire = vec![
        builder::line(&apex, &rim_point),
        builder::line(&rim_point, &base_axis),
    ]
    .into();
    let mut shell: Shell = builder::revolve_wire(
        &wire,
        Point3::new(0.0, 0.0, z_base),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        division,
    );
    let mut solid = Solid::try_new(vec![shell.clone()])
        .map_err(|error| format!("cone shell is invalid: {error:?}"))?;
    if solid.triangulation(0.01).to_polygon().volume() < 0.0 {
        shell.iter_mut().for_each(|face| {
            face.invert();
        });
        solid = Solid::try_new(vec![shell])
            .map_err(|error| format!("inverted cone shell is invalid: {error:?}"))?;
    }
    Ok(solid)
}

fn require_relative_volume(
    label: &str,
    actual: f64,
    expected: f64,
    relative_tolerance: f64,
) -> Result<(), String> {
    let allowed = relative_tolerance * expected.abs().max(1.0);
    if (actual - expected).abs() > allowed {
        return Err(format!(
            "{label}: volume {actual:.9}, expected {expected:.9} (allowed {allowed:.3e})"
        ));
    }
    Ok(())
}

/// `brep-bench` Viviani common: the ball of radius 10 centred on the origin
/// intersected with the cylinder `(x - 5)^2 + y^2 <= 5^2`, `|z| <= 12`.
///
/// In polar coordinates about the origin the cylinder disk is
/// `0 <= r <= R cos(theta)`, `|theta| <= pi/2`, with `R = 10`. Integrating the
/// ball height gives
///
/// `integral_{-pi/2}^{pi/2} integral_0^{R cos theta} 2 sqrt(R^2 - r^2) r dr dtheta`
/// `= (2 R^3 / 3) integral_{-pi/2}^{pi/2} (1 - |sin theta|^3) dtheta`
/// `= (2 R^3 / 3) (pi - 4/3)`.
///
/// For `R = 10` this is `(2000/3) (pi - 4/3) ≈ 1205.5062`, half of the
/// `(4000/3) (pi - 4/3)` prefactor quoted in the first draft formula because
/// the cylinder disk only covers one side of the ball centre.
fn viviani_common() -> Result<(), String> {
    let divisions = 12;
    let ball = rotated_sphere(10.0, divisions)?;
    let cylinder = seam_cylinder_z(5.0, 0.0, 0.0, 0.0, -12.0, 24.0, divisions)?;
    let result = and(&ball, &cylinder, PLANAR_TOL)
        .map_err(|error| format!("viviani common failed: {}", describe_error(&error)))?;
    let audit = audit_vertex_blend("viviani common", &result, 0.01)?;
    let expected = 2.0 * 10.0_f64.powi(3) / 3.0 * (PI - 4.0 / 3.0);
    require_relative_volume("viviani common", audit.solid.volume, expected, 5.0e-3)
}

/// `brep-bench` ice-cream cone: the ball of radius 15 centred on the origin
/// unioned with a cone of base radius 12 at `z = -9` and apex `(0, 0, -25)`.
///
/// The cone side is tangent to the ball along the base rim circle, and the
/// ball's lower cap of height `h = 6` lies inside the cone, so
/// `V = (16/3) pi rho^2 + (4/3) pi R^3 - (pi h^2 / 3)(3R - h)`
/// `= 768 pi + 4500 pi - 468 pi = 4800 pi ≈ 15079.6447`.
/// Four exact revolution patches per body keep the tangent-circle Boolean
/// probe fast; any remaining run uses a bounded work budget so a stalled SSI
/// march fails closed instead of hanging the suite.
fn ice_cream_cone() -> Result<(), String> {
    let divisions = 4;
    let ball = rotated_sphere(15.0, divisions)?;
    let cone = cone_solid(12.0, -9.0, -25.0, divisions)?;
    let expected = 4800.0 * PI;
    let result = with_time_budget("ice_cream_cone", Duration::from_secs(20), move || {
        or(&ball, &cone, PLANAR_TOL)
    })?;
    let audit = audit_vertex_blend("ice cream cone", &result, 0.01)?;
    require_relative_volume("ice cream cone", audit.solid.volume, expected, 5.0e-3)
}

/// `brep-bench` small cylinder raised a hundredth: two cylinders of radius
/// `r = 0.00075` and height `h = 0.0015`, the copy lifted by `t = 0.000015`.
/// Their common part is the cylinder of height `h - t`, with volume
/// `pi r^2 (h - t) ≈ 2.6242116e-9`.
fn small_cylinder_raised_a_hundredth_common() -> Result<(), String> {
    let radius = 0.00075;
    let height = 0.0015;
    let lift = 0.000015;
    let lower = cylinder_z(0.0, 0.0, 0.0, radius, height, 64)?;
    let raised = cylinder_z(0.0, 0.0, lift, radius, height, 64)?;
    let common = and(&lower, &raised, 1.0e-6)
        .map_err(|error| format!("small-cylinder common failed: {}", describe_error(&error)))?;
    let audit = audit_vertex_blend("small cylinder common", &common, 2.0e-6)?;
    let expected = PI * radius * radius * (height - lift);
    require_relative_volume(
        "small cylinder common",
        audit.solid.volume,
        expected,
        5.0e-3,
    )
}

/// Counts how many requested vertical cylinder axes are still represented by
/// at least one non-planar face whose boundary vertices all lie on the
/// cylinder of `radius` over `[z_min, z_max]`.
fn preserved_corner_cylinders(
    solid: &Solid,
    radius: f64,
    axes: &[(f64, f64)],
    z_min: f64,
    z_max: f64,
) -> usize {
    let mut preserved = vec![false; axes.len()];
    for face in solid.face_iter() {
        if matches!(face.surface(), Surface::Plane(_)) {
            continue;
        }
        let points: Vec<Point3> = face
            .edge_iter()
            .flat_map(|edge| {
                let curve = edge.curve();
                let (start, end) = curve.range_tuple();
                [curve.evaluate(start), curve.evaluate(end)]
            })
            .collect();
        if points.len() < 4 {
            continue;
        }
        let low_z = points
            .iter()
            .map(|point| point.z)
            .fold(f64::INFINITY, f64::min);
        let high_z = points
            .iter()
            .map(|point| point.z)
            .fold(f64::NEG_INFINITY, f64::max);
        if (low_z - z_min).abs() > 1.0e-6 || (high_z - z_max).abs() > 1.0e-6 {
            continue;
        }
        axes.iter()
            .zip(preserved.iter_mut())
            .for_each(|(&(center_x, center_y), flag)| {
                if !*flag {
                    let on_cylinder = points.iter().all(|point| {
                        let radial =
                            ((point.x - center_x).powi(2) + (point.y - center_y).powi(2)).sqrt();
                        (radial - radius).abs() < 1.0e-6
                    });
                    if on_cylinder {
                        *flag = true;
                    }
                }
            });
    }
    preserved.iter().filter(|flag| **flag).count()
}

/// `brep-bench` style rounded pocket then through cut: round the four vertical
/// edges of a 20 x 20 x 17 tool with radius 3, cut a blind pocket 12 deep into
/// a 40 x 40 x 20 block, then drill a radius-5 hole through the pocket floor.
/// All four cylindrical corner faces must survive the second Boolean, and the
/// removed volume is `12 * (400 - 36 (1 - pi/4)) + 200 pi`.
fn box_pocket_rounded_then_cut() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [40.0, 40.0, 20.0]);
    let mut tool = cuboid([10.0, 10.0, 8.0], [30.0, 30.0, 25.0])
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "rounded pocket tool has no shell".to_owned())?;
    let vertical_edges: Vec<Edge> = unique_edges(&tool)
        .into_iter()
        .filter(|edge| {
            let (start, end) = (edge.front().point(), edge.back().point());
            (start.x - end.x).abs() < 1.0e-9 && (start.y - end.y).abs() < 1.0e-9
        })
        .collect();
    if vertical_edges.len() != 4 {
        return Err(format!(
            "rounded pocket tool: expected 4 vertical edges, found {}",
            vertical_edges.len()
        ));
    }
    fillet_edges(
        &mut tool,
        &vertical_edges,
        Some(&FilletOptions::constant(3.0)),
    )
    .map_err(|error| format!("rounded pocket tool fillet failed: {error}"))?;
    let tool = Solid::try_new(vec![tool])
        .map_err(|error| format!("rounded pocket tool invalid: {error:?}"))?;
    let pocketed = difference(&block, &tool, PLANAR_TOL)
        .map_err(|error| format!("rounded pocket cut failed: {}", describe_error(&error)))?;
    let pocketed_audit = audit_vertex_blend("rounded pocket", &pocketed, 0.01)?;
    let corner_removal = 4.0 * 9.0 * (1.0 - PI / 4.0);
    let pocket_removed = 12.0 * (400.0 - corner_removal);
    let volume_after_pocket = 32_000.0 - pocket_removed;
    require_relative_volume(
        "rounded pocket",
        pocketed_audit.solid.volume,
        volume_after_pocket,
        5.0e-3,
    )?;
    let axes = [(13.0, 13.0), (27.0, 13.0), (27.0, 27.0), (13.0, 27.0)];
    let preserved_before = preserved_corner_cylinders(&pocketed, 3.0, &axes, 8.0, 20.0);
    if preserved_before != axes.len() {
        return Err(format!(
            "rounded pocket: only {preserved_before}/{} cylindrical corner faces preserved",
            axes.len()
        ));
    }

    let drill = cylinder_z(20.0, 20.0, -1.0, 5.0, 22.0, 16)?;
    let cut = difference(&pocketed, &drill, PLANAR_TOL).map_err(|error| {
        format!(
            "pocket floor through cut failed: {}",
            describe_error(&error)
        )
    })?;
    let cut_audit = audit_vertex_blend("rounded pocket with through cut", &cut, 0.01)?;
    let volume_after_cut = volume_after_pocket - PI * 25.0 * 8.0;
    require_relative_volume(
        "rounded pocket with through cut",
        cut_audit.solid.volume,
        volume_after_cut,
        5.0e-3,
    )?;
    let preserved_after = preserved_corner_cylinders(&cut, 3.0, &axes, 8.0, 20.0);
    if preserved_after != preserved_before {
        return Err(format!(
            "pocket floor through cut: cylindrical corners dropped from {preserved_before} to {preserved_after}"
        ));
    }
    Ok(())
}
pub(crate) fn v011_boolean_tolerance(a: &Solid, b: &Solid) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in a
        .vertex_iter()
        .chain(b.vertex_iter())
        .map(|vertex| vertex.point())
    {
        min[0] = min[0].min(point.x);
        min[1] = min[1].min(point.y);
        min[2] = min[2].min(point.z);
        max[0] = max[0].max(point.x);
        max[1] = max[1].max(point.y);
        max[2] = max[2].max(point.z);
    }
    let diagonal =
        ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt();
    (1.0e-5 * diagonal).clamp(1.0e-6, 0.05)
}

pub(crate) fn v011_sphere(origin: [f64; 3], radius: f64) -> Result<Solid, String> {
    let center = Point3::new(origin[0], origin[1], origin[2]);
    let vertex = builder::vertex(Point3::new(origin[0], origin[1] + radius, origin[2]));
    let wire: Wire = builder::revolve(
        &vertex,
        center,
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let shell: Shell = builder::revolve_wire(
        &wire,
        center,
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        4,
    );
    Solid::try_new(vec![shell]).map_err(|error| format!("sphere r={radius} is invalid: {error:?}"))
}

pub(crate) fn v011_torus(center: [f64; 3], major: f64, minor: f64) -> Result<Solid, String> {
    let origin = Point3::new(center[0], center[1], center[2]);
    let vertex = builder::vertex(Point3::new(center[0] + major, center[1], center[2] + minor));
    let wire: Wire = builder::revolve(
        &vertex,
        Point3::new(center[0] + major, center[1], center[2]),
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        2,
    );
    let shell: Shell = builder::revolve_wire(
        &wire,
        origin,
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        4,
    );
    Solid::try_new(vec![shell]).map_err(|error| format!("torus is invalid: {error:?}"))
}

pub(crate) fn v011_cylinder(
    origin: [f64; 3],
    axis: [f64; 3],
    radius: f64,
    height: f64,
) -> Result<Solid, String> {
    let axis = Vector3::new(axis[0], axis[1], axis[2]).normalize();
    let candidate = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    let radial = axis.cross(candidate).normalize();
    let origin = Point3::new(origin[0], origin[1], origin[2]);
    let start = origin + radial * radius;
    let wire: Wire = primitive::circle(start, origin, axis, 2);
    let face =
        builder::try_attach_plane(&[wire]).map_err(|error| format!("cylinder base: {error:?}"))?;
    Ok(builder::extrude(&face, axis * height))
}

fn v011_cone_frustum_z(r0: f64, r1: f64, height: f64) -> Solid {
    let a = builder::vertex(Point3::new(r0, 0.0, 0.0));
    let b = builder::vertex(Point3::new(r1, 0.0, height));
    let c = builder::vertex(Point3::new(0.0, 0.0, height));
    let d = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let wire: Wire = vec![
        builder::line(&a, &b),
        builder::line(&b, &c),
        builder::line(&c, &d),
        builder::line(&d, &a),
    ]
    .into();
    let shell: Shell = builder::revolve_wire(
        &wire,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        4,
    );
    let mut solid = Solid::new(vec![shell]);
    solid.not();
    solid
}

fn v011_verify_step_reload(
    name: &str,
    solid: &Solid,
    reference: MeasurementReference,
) -> Result<(), String> {
    let path = super::suite_g::write_step(&format!("v011_{name}"), solid)?;
    let bodies = load_step_bodies_clean(&path)?;
    if bodies.len() != 1 {
        return Err(format!(
            "{name}: STEP reload produced {} bodies, expected 1",
            bodies.len()
        ));
    }
    let audit = audit_solid_measurements(&bodies[0], &reference, STEP_MEASUREMENT_TOLERANCE);
    if audit.passed {
        Ok(())
    } else {
        Err(format!(
            "{name}: STEP reload measurement audit failed at relative tolerance {:.0e}: {}",
            audit.tolerance,
            audit.failures.join("; ")
        ))
    }
}

fn v011_boxes_common() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([5.0, 5.0, 0.0], [15.0, 15.0, 10.0]);
    let tolerance = v011_boolean_tolerance(&a, &b);
    let solid = and(&a, &b, tolerance).map_err(|error| {
        format!(
            "boxes-common: boolean intersection refused: {}",
            describe_error(&error)
        )
    })?;
    v011_verify_step_reload(
        "boxes_common",
        &solid,
        MeasurementReference {
            volume: Some(250.0),
            surface_area: Some(250.0),
            centroid: Some([7.5, 7.5, 5.0]),
        },
    )
}

fn v011_boxes_cut() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([5.0, 5.0, 0.0], [15.0, 15.0, 10.0]);
    let tolerance = v011_boolean_tolerance(&a, &b);
    let solid = difference(&a, &b, tolerance).map_err(|error| {
        format!(
            "boxes-cut: boolean difference refused: {}",
            describe_error(&error)
        )
    })?;
    let centroid_xy = 25.0 / 6.0;
    v011_verify_step_reload(
        "boxes_cut",
        &solid,
        MeasurementReference {
            volume: Some(750.0),
            surface_area: Some(550.0),
            centroid: Some([centroid_xy, centroid_xy, 5.0]),
        },
    )
}

fn v011_boxes_union() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([5.0, 5.0, 0.0], [15.0, 15.0, 10.0]);
    let tolerance = v011_boolean_tolerance(&a, &b);
    let solid = or(&a, &b, tolerance).map_err(|error| {
        format!(
            "boxes-union: boolean union refused: {}",
            describe_error(&error)
        )
    })?;
    v011_verify_step_reload(
        "boxes_union",
        &solid,
        MeasurementReference {
            volume: Some(1750.0),
            surface_area: Some(950.0),
            centroid: Some([7.5, 7.5, 5.0]),
        },
    )
}

fn v011_hemisphere() -> Result<(), String> {
    let ball = v011_sphere([0.0, 0.0, 0.0], 5.0)?;
    let below = cuboid([-10.0, -10.0, -10.0], [10.0, 10.0, 0.0]);
    let tolerance = v011_boolean_tolerance(&ball, &below);
    let solid = difference(&ball, &below, tolerance).map_err(|error| {
        format!(
            "hemisphere: boolean difference refused: {}",
            describe_error(&error)
        )
    })?;
    v011_verify_step_reload(
        "hemisphere",
        &solid,
        MeasurementReference {
            volume: Some(2.0 / 3.0 * PI * 125.0),
            surface_area: Some(75.0 * PI),
            centroid: Some([0.0, 0.0, 3.0 * 5.0 / 8.0]),
        },
    )
}

fn v011_half_torus() -> Result<(), String> {
    let ring = v011_torus([0.0, 0.0, 0.0], 10.0, 2.0)?;
    let half = cuboid([-20.0, -20.0, -10.0], [0.0, 20.0, 10.0]);
    let tolerance = v011_boolean_tolerance(&ring, &half);
    let solid = difference(&ring, &half, tolerance).map_err(|error| {
        format!(
            "half-torus: boolean difference refused: {}",
            describe_error(&error)
        )
    })?;
    let major = 10.0;
    let minor = 2.0;
    let centroid_x = (2.0 * major * major + 0.5 * minor * minor) / (PI * major);
    v011_verify_step_reload(
        "half_torus",
        &solid,
        MeasurementReference {
            volume: Some(PI * PI * major * minor * minor),
            surface_area: Some(40.0 * PI * PI + 8.0 * PI),
            centroid: Some([centroid_x, 0.0, 0.0]),
        },
    )
}

fn v011_cone_frustum() -> Result<(), String> {
    let solid = v011_cone_frustum_z(5.0, 2.0, 6.0);
    let reference = MeasurementReference {
        volume: Some(PI * 6.0 / 3.0 * (25.0 + 10.0 + 4.0)),
        surface_area: Some(PI * 7.0 * 45.0_f64.sqrt() + PI * 29.0),
        centroid: Some([0.0, 0.0, 6.0 * 57.0 / 156.0]),
    };
    v011_verify_step_reload("cone_frustum", &solid, reference)
}

fn v011_box_minus_through_cylinder() -> Result<(), String> {
    let cube = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let drill = v011_cylinder([5.0, 5.0, -1.0], [0.0, 0.0, 1.0], 3.0, 12.0)?;
    let tolerance = v011_boolean_tolerance(&cube, &drill);
    let solid = difference(&cube, &drill, tolerance).map_err(|error| {
        format!(
            "box-minus-through-cylinder: boolean difference refused: {}",
            describe_error(&error)
        )
    })?;
    let reference = MeasurementReference {
        volume: Some(1000.0 - 90.0 * PI),
        surface_area: Some(600.0 + 42.0 * PI),
        centroid: Some([5.0, 5.0, 5.0]),
    };
    v011_verify_step_reload("box_minus_through_cylinder", &solid, reference).map_err(
        |error| {
            format!(
                "box-minus-through-cylinder: STEP read-back zero-region face loops cause the brep-bench 1.3e-5 volume/area drift: {error}"
            )
        },
    )
}

fn v011_acid6_sphere_r500() -> Result<(), String> {
    let ball = v011_sphere([0.0, 0.0, 0.0], 500.0)?;
    let cap = cuboid([-1000.0, -1000.0, 499.99975], [1000.0, 1000.0, 1000.0]);
    let tolerance = v011_boolean_tolerance(&ball, &cap);
    let solid = difference(&ball, &cap, tolerance).map_err(|error| {
        format!(
            "acid-6 sphere R=500 pole cut refused: {}",
            describe_error(&error)
        )
    })?;
    v011_verify_step_reload(
        "acid6_sphere_r500",
        &solid,
        MeasurementReference {
            volume: Some(4.0 / 3.0 * PI * 500.0_f64.powi(3)),
            surface_area: Some(4.0 * PI * 500.0 * 500.0),
            centroid: Some([0.0, 0.0, 0.0]),
        },
    )
}

fn v011_acid7_revolved_cone() -> Result<(), String> {
    let solid = v011_cone_frustum_z(100.0, 40.0, 200.0);
    let slant = (200.0_f64.powi(2) + 60.0_f64.powi(2)).sqrt();
    let reference = MeasurementReference {
        volume: Some(PI * 200.0 / 3.0 * (10000.0 + 4000.0 + 1600.0)),
        surface_area: Some(PI * 140.0 * slant + PI * (10000.0 + 1600.0)),
        centroid: Some([0.0, 0.0, 200.0 * 22800.0 / 62400.0]),
    };
    v011_verify_step_reload("acid7_revolved_cone", &solid, reference)
}

fn brep410_verify_step_reload(
    label: &str,
    name: &str,
    solid: &Solid,
    reference: MeasurementReference,
) -> Result<(), String> {
    let path = super::suite_g::write_step(&format!("brep410_{name}"), solid)?;
    let bodies = load_step_bodies_clean(&path)?;
    if bodies.len() != 1 {
        return Err(format!(
            "{label}: STEP reload produced {} bodies, expected 1",
            bodies.len()
        ));
    }
    let audit = audit_solid_measurements(&bodies[0], &reference, STEP_MEASUREMENT_TOLERANCE);
    if audit.passed {
        Ok(())
    } else {
        let measured = audit.measured.map_or_else(
            || "unmeasured".to_owned(),
            |measured| {
                format!(
                    "volume={:.12}, area={:.12}",
                    measured.volume, measured.surface_area
                )
            },
        );
        Err(format!(
            "{label}: STEP reload measurement audit failed at relative tolerance {:.0e} ({measured}; expected volume={:.12}, area={:.12}): {}",
            audit.tolerance,
            reference.volume.unwrap_or_default(),
            reference.surface_area.unwrap_or_default(),
            audit.failures.join("; ")
        ))
    }
}

fn brep410_l_block_open_step_sharp() -> Result<(), String> {
    let points = [
        [0.0, 0.0],
        [20.0, 0.0],
        [20.0, 20.0],
        [15.0, 20.0],
        [15.0, 5.0],
        [0.0, 5.0],
    ];
    let vertices: Vec<Vertex> = points
        .iter()
        .map(|point| builder::vertex(Point3::new(point[0], point[1], 0.0)))
        .collect();
    let edges: Vec<Edge> = (0..vertices.len())
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % vertices.len()]))
        .collect();
    let wire: Wire = Wire::from(edges);
    let native: Solid =
        profile::solid_from_planar_profile(vec![wire], Vector3::new(0.0, 0.0, 20.0))
            .map_err(|error| format!("l-block extrusion failed: {error}"))?;
    let step = native
        .boundaries()
        .first()
        .and_then(|shell| {
            shell
                .face_iter()
                .find(|face| {
                    face.vertex_iter()
                        .all(|vertex| (vertex.point().y - 5.0).abs() < 1.0e-6)
                })
                .map(|face| face.id())
        })
        .ok_or_else(|| "l-block: no face at y=5 found".to_owned())?;
    let shelled = shell_solid(&native, &[step], 1.0)
        .map_err(|error| format!("l-block: shell_solid refused: {error}"))?;
    brep410_verify_step_reload(
        "brep410 l-block",
        "l_block_open_step_sharp",
        &shelled,
        MeasurementReference {
            volume: Some(1448.0),
            surface_area: Some(2970.0),
            centroid: None,
        },
    )
}

fn brep410_plate_cross_drilled() -> Result<(), String> {
    let mut plate = cuboid([0.0, 0.0, 0.0], [14.0, 8.0, 4.0]);
    let first_hole = v011_cylinder([3.5, 4.0, -1.0], [0.0, 0.0, 1.0], 1.25, 6.0)?;
    let tolerance = v011_boolean_tolerance(&plate, &first_hole);
    plate = difference(&plate, &first_hole, tolerance)
        .map_err(|error| format!("plate first hole refused: {}", describe_error(&error)))?;
    let second_hole = v011_cylinder([10.5, 4.0, -1.0], [0.0, 0.0, 1.0], 1.25, 6.0)?;
    let tolerance = v011_boolean_tolerance(&plate, &second_hole);
    plate = difference(&plate, &second_hole, tolerance)
        .map_err(|error| format!("plate second hole refused: {}", describe_error(&error)))?;
    let bore = v011_cylinder([-1.0, 4.5, 2.0], [1.0, 0.0, 0.0], 1.4, 16.0)?;
    let tolerance = v011_boolean_tolerance(&plate, &bore);
    let solid = difference(&plate, &bore, tolerance)
        .map_err(|error| format!("plate cross bore refused: {}", describe_error(&error)))?;
    brep410_verify_step_reload(
        "brep410 plate cross-drilled",
        "plate_cross_drilled",
        &solid,
        MeasurementReference {
            volume: Some(343.842_328_308_811_2),
            surface_area: Some(501.599_810_538_018),
            centroid: None,
        },
    )
}

fn brep410_steinmetz_union() -> Result<(), String> {
    let along_x = v011_cylinder([-15.0, 0.0, 0.0], [1.0, 0.0, 0.0], 5.0, 30.0)?;
    let along_y = v011_cylinder([0.0, -15.0, 0.0], [0.0, 1.0, 0.0], 5.0, 30.0)?;
    let tolerance = v011_boolean_tolerance(&along_x, &along_y);
    let solid = or(&along_x, &along_y, tolerance)
        .map_err(|error| format!("steinmetz union refused: {}", describe_error(&error)))?;
    brep410_verify_step_reload(
        "brep410 steinmetz union",
        "steinmetz_union",
        &solid,
        MeasurementReference {
            volume: Some(4045.722313718023),
            surface_area: Some(1799.114857512855),
            centroid: None,
        },
    )
}

fn brep410_fillet_box_all_edges() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let mut shell = block
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "fillet box: cube has no boundary shell".to_owned())?;
    let edges = unique_edges(&shell);
    if edges.len() != 12 {
        return Err(format!(
            "fillet box: expected 12 edges, found {}",
            edges.len()
        ));
    }
    fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(1.0)))
        .map_err(|error| format!("fillet box: fillet_edges failed: {error}"))?;
    let solid = Solid::try_new(vec![shell])
        .map_err(|error| format!("fillet box: filleted solid invalid: {error:?}"))?;
    brep410_verify_step_reload(
        "brep410 fillet box",
        "fillet_box_all_edges",
        &solid,
        MeasurementReference {
            volume: Some(975.5870138909414),
            surface_area: Some(547.3628179866693),
            centroid: None,
        },
    )
}

fn brep410_elliptic_hole() -> Result<(), String> {
    let block = cuboid([-12.0, -8.0, 0.0], [12.0, 8.0, 8.0]);
    let round = v011_cylinder([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 1.0, 10.0)?;
    let elliptic = builder::scaled(&round, Point3::origin(), Vector3::new(6.0, 3.0, 1.0));
    let tolerance = v011_boolean_tolerance(&block, &elliptic);
    let solid = difference(&block, &elliptic, tolerance)
        .map_err(|error| format!("elliptic hole refused: {}", describe_error(&error)))?;
    brep410_verify_step_reload(
        "brep410 elliptic hole",
        "elliptic_hole",
        &solid,
        MeasurementReference {
            volume: Some(2619.61065788307),
            surface_area: Some(1527.4254217639116),
            centroid: None,
        },
    )
}

fn brep410_aslant_drill_turn90() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let tilt_deg = 18.0_f64;
    let tilt = tilt_deg.to_radians();
    let radius = 1.926_118_566_f64;
    let height = 10.0_f64;
    let length = 2.0 * ((height / 2.0 + radius * tilt.sin()) / tilt.cos() + 1.0);
    let center = [5.0_f64, 5.0, height / 2.0];
    let cos_tilt = tilt.cos();
    let expected_volume = 1000.0 - PI * radius * radius * height / cos_tilt;
    let expected_area =
        600.0 - 2.0 * PI * radius * radius / cos_tilt + 2.0 * PI * radius * height / cos_tilt;
    for (probe_index, turn_deg) in [90.0_f64, 89.999_91, 90.000_09].into_iter().enumerate() {
        let turn = turn_deg.to_radians();
        let axis = [tilt.sin() * turn.cos(), tilt.sin() * turn.sin(), tilt.cos()];
        let origin = [
            center[0] - axis[0] * length / 2.0,
            center[1] - axis[1] * length / 2.0,
            center[2] - axis[2] * length / 2.0,
        ];
        let drill = v011_cylinder(origin, axis, radius, length)
            .map_err(|error| format!("aslant drill turn {turn_deg:.5} cylinder failed: {error}"))?;
        let tolerance = v011_boolean_tolerance(&block, &drill);
        let solid = difference(&block, &drill, tolerance).map_err(|error| {
            format!(
                "aslant drill turn {turn_deg:.5}: Boolean cut refused: {}",
                describe_error(&error)
            )
        })?;
        crate::check::verify_step_reload_audit(
            &format!("brep410 aslant drill turn {turn_deg:.5}"),
            &format!("brep410_aslant_drill_turn90_{probe_index}"),
            &solid,
            &MeasurementReference {
                volume: Some(expected_volume),
                surface_area: Some(expected_area),
                centroid: None,
            },
            STEP_MEASUREMENT_TOLERANCE,
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct TwoBallsProbe {
    x: f64,
    y: f64,
    z: f64,
}

const TWO_BALLS_PROBES: [TwoBallsProbe; 2] = [
    TwoBallsProbe {
        x: -8.810_344,
        y: 0.249_710_436_1,
        z: 0.191_082_142_2,
    },
    TwoBallsProbe {
        x: 4.231,
        y: 7.748_030_903,
        z: 0.005_933_128_256,
    },
];

fn two_balls_expected(probe: TwoBallsProbe) -> (f64, f64) {
    let outer_radius = 5.511_f64;
    let inner_radius = 3.317_f64;
    let distance = (probe.x * probe.x + probe.y * probe.y + probe.z * probe.z).sqrt();
    let t = (distance * distance + outer_radius * outer_radius - inner_radius * inner_radius)
        / (2.0 * distance.max(1.0e-12));
    let h1 = (outer_radius - t).clamp(0.0, 2.0 * outer_radius);
    let h2 = (inner_radius - (distance - t)).clamp(0.0, 2.0 * inner_radius);
    let volume = PI * h1 * h1 * (3.0 * outer_radius - h1) / 3.0
        + PI * h2 * h2 * (3.0 * inner_radius - h2) / 3.0;
    let area = 2.0 * PI * outer_radius * h1 + 2.0 * PI * inner_radius * h2;
    (volume, area)
}

fn brep410_two_balls_common_tiny() -> Result<(), String> {
    let outer = v011_sphere([0.0, 0.0, 0.0], 5.511)?;
    let parameters: Vec<f64> = TWO_BALLS_PROBES.iter().map(|probe| probe.x).collect();
    let report = audit_fail_closed_sweep(&parameters, 1.0e-6, |x| {
        let (probe_index, probe) = TWO_BALLS_PROBES
            .iter()
            .copied()
            .enumerate()
            .find(|(_, probe)| probe.x.to_bits() == x.to_bits())
            .ok_or_else(|| format!("unknown two-balls probe x={x}"))?;
        let expected = two_balls_expected(probe);
        let inner = v011_sphere([probe.x, probe.y, probe.z], 3.317)?;
        let tolerance = v011_boolean_tolerance(&outer, &inner);
        let solid = match and(&outer, &inner, tolerance) {
            Ok(solid) => solid,
            Err(error) => {
                let reason = format!(
                    "two-balls probe {probe_index} intersection refused: {}",
                    describe_error(&error)
                );
                if probe_index == 0 {
                    // The orientation probe must build a solid and survive
                    // STEP reload; a refusal is not enough for acceptance.
                    return Ok((BoundaryCandidate::new(f64::NAN, f64::NAN, false), expected));
                }
                return Err(reason);
            }
        };
        match crate::check::step_reload_boundary_candidate(
            &format!("brep410 two-balls probe {probe_index}"),
            &format!("brep410_two_balls_probe_{probe_index}"),
            &solid,
            expected,
        ) {
            Ok(candidate) => Ok(candidate),
            Err(_) => Ok((BoundaryCandidate::new(f64::NAN, f64::NAN, false), expected)),
        }
    })?;
    report.into_result("brep410 two-balls common tiny")
}
