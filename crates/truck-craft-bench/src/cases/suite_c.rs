//! Suite C: stress, near-miss and timing regressions.

use super::super::check::{PLANAR_TOL, assert_valid_solid, cuboid, cylinder_z, describe_error};
use crate::BenchCase;
use crate::Suite;
use monstertruck_modeling::{
    BoundedCurve, FilletOptions, InnerSpace, ParametricCurve, Vector3, fillet_edges,
};
use monstertruck_solid::{difference, or};
use std::f64::consts::PI;
use std::result::Result;
use truck_craft_solid::{difference, or};

/// Returns all Suite C cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        BenchCase {
            id: "c/plate_grid_holes_16",
            suite: Suite::C,
            description: "16 sequential small holes through a large plate",
            run: plate_grid_holes,
        },
        BenchCase {
            id: "c/near_miss_gap_1e4",
            suite: Suite::C,
            description: "two cubes separated by a 1e-4 mm gap",
            run: || near_miss_gap(1.0e-4),
        },
        BenchCase {
            id: "c/near_miss_gap_5e4",
            suite: Suite::C,
            description: "two cubes separated by a 5e-4 mm gap",
            run: || near_miss_gap(5.0e-4),
        },
        BenchCase {
            id: "c/near_miss_gap_1e3",
            suite: Suite::C,
            description: "two cubes separated by a 1e-3 mm gap",
            run: || near_miss_gap(1.0e-3),
        },
        BenchCase {
            id: "c/near_miss_overlap_1e4",
            suite: Suite::C,
            description: "two cubes overlapping by 1e-4 mm",
            run: || near_miss_overlap(1.0e-4),
        },
        BenchCase {
            id: "c/cylinder_cross_seam",
            suite: Suite::C,
            description: "box subtraction crossing the Z cylinder seam",
            run: cylinder_cross_seam,
        },
        BenchCase {
            id: "c/near_miss_unit_gap_0",
            suite: Suite::C,
            description: "requested/represented gap 0/0 mm; caller tolerance 0.05",
            run: || near_miss_gap_sweep(0.0),
        },
        BenchCase {
            id: "c/near_miss_unit_gap_2e16",
            suite: Suite::C,
            description: "requested/represented gap 2e-16/2.220446049250313e-16 mm; caller tolerance 0.05",
            run: || near_miss_gap_sweep(2.0e-16),
        },
        BenchCase {
            id: "c/near_miss_unit_gap_1e8",
            suite: Suite::C,
            description: "requested/represented gap 1e-8/9.99999993922529e-9 mm; caller tolerance 0.05",
            run: || near_miss_gap_sweep(1.0e-8),
        },
        BenchCase {
            id: "c/near_miss_unit_gap_1e5",
            suite: Suite::C,
            description: "requested/represented gap 1e-5/1.0000000000065512e-5 mm; caller tolerance 0.05",
            run: || near_miss_gap_sweep(1.0e-5),
        },
        BenchCase {
            id: "c/near_miss_unit_gap_1e4",
            suite: Suite::C,
            description: "requested/represented gap 1e-4/9.999999999998899e-5 mm; caller tolerance 0.05",
            run: || near_miss_gap_sweep(1.0e-4),
        },
        BenchCase {
            id: "c/near_miss_unit_gap_5e4",
            suite: Suite::C,
            description: "requested/represented gap 5e-4/4.999999999999449e-4 mm; caller tolerance 0.05",
            run: || near_miss_gap_sweep(5.0e-4),
        },
        BenchCase {
            id: "c/near_miss_unit_gap_1e3",
            suite: Suite::C,
            description: "requested/represented gap 1e-3/9.999999999998899e-4 mm; caller tolerance 0.05",
            run: || near_miss_gap_sweep(1.0e-3),
        },
        BenchCase {
            id: "c/near_miss_unit_gap_1e2",
            suite: Suite::C,
            description: "requested/represented gap 1e-2/1.0000000000000009e-2 mm; caller tolerance 0.05",
            run: || near_miss_gap_sweep(1.0e-2),
        },
        BenchCase {
            id: "c/fillet_constant_radius_circularity",
            suite: Suite::C,
            description: "constant-radius fillet end arcs stay within 1e-6 mm",
            run: fillet_constant_radius_circularity,
        },
    ]
}

fn plate_grid_holes() -> Result<(), String> {
    let mut solid = cuboid([0.0, 0.0, 0.0], [80.0, 50.0, 2.0]);
    let radius = 0.4;
    let xs = [16.0, 32.0, 48.0, 64.0];
    let ys = [10.0, 20.0, 30.0, 40.0];
    for x in xs {
        for y in ys {
            let drill = cylinder_z(x, y, -0.1, radius, 2.2, 8)?;
            solid = difference(&solid, &drill, PLANAR_TOL).map_err(|error| {
                format!("hole at ({x}, {y}) failed: {}", describe_error(&error))
            })?;
        }
    }
    let hole_volume = 16.0 * PI * radius * radius * 2.0;
    let expected = 80.0 * 50.0 * 2.0 - hole_volume;
    let relative_tolerance = 0.02 * hole_volume / expected;
    assert_valid_solid(
        "16-hole plate",
        &solid,
        expected,
        relative_tolerance,
        0.0005,
    )
}

fn near_miss_gap(gap: f64) -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([10.0 + gap, 0.0, 0.0], [20.0 + gap, 10.0, 10.0]);
    let result = or(&a, &b, PLANAR_TOL).map_err(|error| {
        format!(
            "near-miss gap {gap:e} union failed: {}",
            describe_error(&error)
        )
    })?;
    assert_valid_solid(
        &format!("near-miss gap {gap:e}"),
        &result,
        2000.0,
        1.0e-6,
        0.01,
    )
}

fn near_miss_overlap(overlap: f64) -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([10.0 - overlap, 0.0, 0.0], [20.0 - overlap, 10.0, 10.0]);
    let expected = 2000.0 - 100.0 * overlap;
    let result = or(&a, &b, PLANAR_TOL).map_err(|error| {
        format!(
            "near-miss overlap {overlap:e} union failed: {}",
            describe_error(&error)
        )
    })?;
    // Allow the kernel's own merge tolerance to absorb the sliver.
    assert_valid_solid(
        &format!("near-miss overlap {overlap:e}"),
        &result,
        expected,
        1.0e-5,
        0.01,
    )
}

fn cylinder_cross_seam() -> Result<(), String> {
    let cylinder = cylinder_z(0.0, 0.0, 0.0, 5.0, 10.0, 8)?;
    let tool = cuboid([0.0, -2.0, 3.0], [10.0, 2.0, 7.0]);
    let half_chord_integral = 2.0 * 21.0_f64.sqrt() + 25.0 * 0.4_f64.asin();
    let removed = 4.0 * half_chord_integral;
    let expected = PI * 25.0 * 10.0 - removed;
    let result = difference(&cylinder, &tool, PLANAR_TOL)
        .map_err(|error| format!("cylinder seam cut failed: {}", describe_error(&error)))?;
    assert_valid_solid("cylinder seam cut", &result, expected, 5.0e-3, 0.01)
}

fn near_miss_gap_sweep(requested_gap: f64) -> Result<(), String> {
    let right_min = 1.0 + requested_gap;
    let measured_gap = right_min - 1.0;
    let left = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let right = cuboid([right_min, 0.0, 0.0], [right_min + 1.0, 1.0, 1.0]);
    let result = or(&left, &right, PLANAR_TOL).map_err(|error| {
        format!(
            "gap requested {requested_gap:.3e}, represented {measured_gap:.3e}: {}",
            describe_error(&error)
        )
    })?;
    assert_valid_solid(
        &format!("gap requested {requested_gap:.3e}, represented {measured_gap:.3e}"),
        &result,
        2.0,
        1.0e-5,
        0.001,
    )?;
    let expected_shells = usize::from(measured_gap > 0.0) + 1;
    let actual_shells = result.boundaries().len();
    if actual_shells != expected_shells {
        Err(format!(
            "gap requested {requested_gap:.3e}, represented {measured_gap:.3e}: got {actual_shells} shells, expected {expected_shells}"
        ))
    } else {
        Ok(())
    }
}

fn fillet_constant_radius_circularity() -> Result<(), String> {
    let radius = 0.2;
    let cube = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let mut shell = cube
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "fillet source cube has no shell".to_owned())?;
    let source_edge = shell
        .edge_iter()
        .next()
        .ok_or_else(|| "fillet source cube has no edges".to_owned())?;
    let (start, end) = source_edge.ends();
    let axis = (end.point() - start.point()).normalize();
    fillet_edges(
        &mut shell,
        std::slice::from_ref(&source_edge),
        Some(&FilletOptions::constant(radius)),
    )
    .map_err(|error| format!("constant-radius fillet failed: {error}"))?;
    let arc_deviations: Vec<_> = shell
        .edge_iter()
        .filter_map(|edge| circular_arc_radial_deviation(&edge, start.point(), axis, radius))
        .collect();
    let max_deviation = arc_deviations
        .iter()
        .copied()
        .reduce(f64::max)
        .ok_or_else(|| "fillet produced no measurable quarter-circle end edges".to_owned())?;
    if max_deviation > 1.0e-6 {
        Err(format!(
            "constant radius {radius:.6} mm has max end-arc radial deviation {max_deviation:.9e} mm, allowed 1.000e-6 mm"
        ))
    } else {
        Ok(())
    }
}

fn circular_arc_radial_deviation(
    edge: &monstertruck_modeling::Edge,
    axis_origin: monstertruck_modeling::Point3,
    axis: Vector3,
    radius: f64,
) -> Option<f64> {
    let (front, back) = edge.ends();
    let p0 = front.point();
    let p1 = back.point();
    let axial0 = (p0 - axis_origin).dot(axis);
    let axial1 = (p1 - axis_origin).dot(axis);
    if (axial1 - axial0).abs() > 1.0e-6 {
        return None;
    }
    let curve = edge.curve();
    let (t0, t1) = curve.range_tuple();
    let samples: Vec<_> = (0..=32)
        .map(|index| t0 + (t1 - t0) * index as f64 / 32.0)
        .map(|parameter| curve.evaluate(parameter))
        .collect();
    let approximate_length: f64 = samples
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).magnitude())
        .sum();
    if !(1.2 * radius..=1.9 * radius).contains(&approximate_length) {
        return None;
    }
    let chord = p1 - p0;
    let chord_length = chord.magnitude();
    if chord_length <= f64::EPSILON || chord_length > 2.0 * radius {
        return None;
    }
    let chord_direction = chord / chord_length;
    let perpendicular = axis.cross(chord_direction).normalize();
    let midpoint = p0 + chord * 0.5;
    let center_offset = (radius * radius - chord_length * chord_length * 0.25).sqrt();
    [
        midpoint + perpendicular * center_offset,
        midpoint - perpendicular * center_offset,
    ]
    .into_iter()
    .map(|center| {
        samples
            .iter()
            .map(|point| ((*point - center).magnitude() - radius).abs())
            .fold(0.0, f64::max)
    })
    .reduce(f64::min)
}
