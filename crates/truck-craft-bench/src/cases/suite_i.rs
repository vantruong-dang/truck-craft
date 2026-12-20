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

use super::super::check::{PLANAR_TOL, audit_solid, cylinder_z, describe_error};
use crate::{BenchCase, Suite};
use monstertruck_geometry::prelude::{
    BsplineSurface, GeneralSurfacePatch, InnerSpace, KnotVector, Plane, Point3, Sphere,
    SsiSurfaceSource, SurfaceDomain, Vector3, Vector4, intersect_surface_patches,
};
use monstertruck_meshing::prelude::*;
use monstertruck_modeling::*;
use monstertruck_solid::{difference, or};
use std::f64::consts::TAU;
use std::result::Result;
use std::time::Instant;
use truck_craft_verify::{TriangleMesh, antipodal_winding_report};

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
fn wavy_block(origin: [f64; 3], size: f64, amplitude: f64, height: f64) -> Result<Solid, String> {
    let (face, _) = wavy_face(origin, size, amplitude)?;
    Ok(builder::extrude(&face, Vector3::unit_z() * height))
}

/// Builds a sphere by revolving a meridian half circle.
fn sphere_solid(center: Point3, radius: f64, divisions: usize) -> Result<Solid, String> {
    let north = builder::vertex(center + Vector3::unit_z() * radius);
    let south = builder::vertex(center - Vector3::unit_z() * radius);
    let arc: Edge = builder::circle_arc(&north, &south, Vector3::unit_x());
    let wire: Wire = vec![arc].into();
    let shell: Shell = builder::revolve_wire(
        &wire,
        center,
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        divisions,
    );
    Solid::try_new(vec![shell]).map_err(|error| format!("sphere solid is invalid: {error:?}"))
}

/// Tessellates a solid into a position-indexed triangle mesh.
fn triangle_mesh(solid: &Solid, tolerance: f64) -> TriangleMesh {
    let polygon = solid.triangulation(tolerance).to_polygon();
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

/// Fails when the Antipodal winding probes see a non-integer, flipped or
/// nested field on the tessellated solid.
fn assert_winding_consistent(label: &str, solid: &Solid, tolerance: f64) -> Result<(), String> {
    let report = antipodal_winding_report(&triangle_mesh(solid, tolerance), 0.0, 256);
    if report.is_consistent(0.05) {
        Ok(())
    } else {
        Err(format!("{label}: Antipodal GWN check failed: {report:?}"))
    }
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
    assert_winding_consistent("boundary-crossing NURBS cut", &result, 0.01)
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
        .map(|center| sphere_solid(*center, radius, 8))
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
    assert_winding_consistent("four-sphere singular union", &union, 0.01)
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
        let cutter = sphere_solid(Point3::new(x, y, height / 2.0), sphere_radius, 8)?;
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
    assert_winding_consistent("curved-grid NURBS stress", &solid, 0.01)
}
