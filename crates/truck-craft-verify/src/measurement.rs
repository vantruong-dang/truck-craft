//! `brep-bench`-style measurement audit for exported STEP/tessellated solids.
//!
//! The audit compares measured volume, surface area and centroid against
//! analytic references at relative tolerance `1e-6`, matching the public
//! `brep-bench` harness rule, and detects degenerate boundary loops that
//! enclose no region on their face carrier.

use std::fmt::Debug;

use serde::Serialize;
use truck_craft_geometry::prelude::{
    BoundedCurve, InnerSpace, Invertible, ParametricCurve, Point3,
};
use truck_craft_topology::Shell;

use crate::TriangleMesh;

/// Relative tolerance used by the `brep-bench` harness for exact measures.
pub const STEP_MEASUREMENT_TOLERANCE: f64 = 1.0e-6;

/// Analytic target measures for one solid. Any field may be omitted when no
/// closed-form reference exists.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeasurementReference {
    /// Analytic volume.
    pub volume: Option<f64>,
    /// Analytic surface area.
    pub surface_area: Option<f64>,
    /// Analytic center of mass.
    pub centroid: Option<[f64; 3]>,
}

/// Measured solid properties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredProperties {
    /// Signed volume (positive for an outward-oriented closed mesh).
    pub volume: f64,
    /// Total surface area.
    pub surface_area: f64,
    /// Volume centroid.
    pub centroid: [f64; 3],
}

/// One boundary loop whose enclosed area vanishes relative to its perimeter.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ZeroRegionLoop {
    /// Face index in shell-major face order.
    pub face_index: usize,
    /// Boundary wire index inside the face.
    pub wire_index: usize,
    /// Sampled loop area magnitude.
    pub area: f64,
    /// Sampled loop perimeter.
    pub perimeter: f64,
}

/// Result of comparing measured properties against analytic references.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasurementAudit {
    /// Measured properties, when the mesh had usable geometry.
    pub measured: Option<MeasuredProperties>,
    /// Relative tolerance applied to every checked measure.
    pub tolerance: f64,
    /// Relative volume error, when both measured and reference exist.
    pub volume_relative_error: Option<f64>,
    /// Relative surface-area error, when both exist.
    pub surface_area_relative_error: Option<f64>,
    /// Centroid error divided by the solid's `cbrt(volume)`, matching the
    /// `brep-bench` harness when no inertia tensor is available.
    pub centroid_relative_error: Option<f64>,
    /// Number of zero-region face loops found on the B-Rep, when checked.
    pub zero_region_face_loops: usize,
    /// Human-readable failure reasons; empty on success.
    pub failures: Vec<String>,
    /// Whether every supplied reference and loop check passed.
    pub passed: bool,
}

/// Samples every boundary loop of every face and flags loops whose area is
/// negligible against `perimeter^2` (a zero-region face loop).
pub fn zero_region_face_loops<C, S>(
    shells: &[Shell<Point3, C, S>],
    divisions: usize,
) -> Vec<ZeroRegionLoop>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3> + Invertible,
{
    let divisions = divisions.max(1);
    let mut loops = Vec::new();
    let mut face_index = 0usize;
    for shell in shells {
        for face in shell.face_iter() {
            for (wire_index, wire) in face.boundaries().iter().enumerate() {
                let mut points = Vec::new();
                for edge in wire.iter() {
                    let curve = edge.oriented_curve();
                    let (start, end) = curve.range_tuple();
                    for step in 0..divisions {
                        let t = start + (end - start) * step as f64 / divisions as f64;
                        points.push(curve.evaluate(t));
                    }
                }
                if points.len() < 3 {
                    loops.push(ZeroRegionLoop {
                        face_index,
                        wire_index,
                        area: 0.0,
                        perimeter: 0.0,
                    });
                    continue;
                }
                let mut normal = [0.0_f64; 3];
                let mut perimeter = 0.0_f64;
                for index in 0..points.len() {
                    let a = points[index];
                    let b = points[(index + 1) % points.len()];
                    normal[0] += a.y * b.z - a.z * b.y;
                    normal[1] += a.z * b.x - a.x * b.z;
                    normal[2] += a.x * b.y - a.y * b.x;
                    perimeter += (b - a).magnitude();
                }
                let area = 0.5
                    * (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                        .sqrt();
                if !(area.is_finite()
                    && perimeter.is_finite()
                    && perimeter > 0.0
                    && area > 1.0e-12 * perimeter * perimeter)
                {
                    loops.push(ZeroRegionLoop {
                        face_index,
                        wire_index,
                        area,
                        perimeter,
                    });
                }
            }
            face_index += 1;
        }
    }
    loops
}

/// Counts faces that carry at least one zero-region boundary loop.
pub fn zero_area_face_count<C, S>(shells: &[Shell<Point3, C, S>], divisions: usize) -> usize
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3> + Invertible,
{
    let mut faces = std::collections::BTreeSet::new();
    for loop_info in zero_region_face_loops(shells, divisions) {
        faces.insert(loop_info.face_index);
    }
    faces.len()
}

/// Measures volume, surface area and volume centroid of a triangle mesh in a
/// translation-stable frame.
pub fn measure_triangle_mesh(mesh: &TriangleMesh) -> Option<MeasuredProperties> {
    if mesh.vertices.is_empty() || mesh.triangles.is_empty() {
        return None;
    }
    let count = mesh.vertices.len() as f64;
    let center = mesh.vertices.iter().fold([0.0_f64; 3], |sum, point| {
        [
            sum[0] + point[0] / count,
            sum[1] + point[1] / count,
            sum[2] + point[2] / count,
        ]
    });
    let shifted = |index: usize| {
        let point = mesh.vertices[index];
        [
            point[0] - center[0],
            point[1] - center[1],
            point[2] - center[2],
        ]
    };
    let mut volume = 0.0_f64;
    let mut area = 0.0_f64;
    let mut moment = [0.0_f64; 3];
    for triangle in &mesh.triangles {
        let [a, b, c] = triangle.map(shifted);
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        area += 0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        // Signed tetrahedron (origin, a, b, c) in the shifted frame.
        let determinant = a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
        let tetra_volume = determinant / 6.0;
        volume += tetra_volume;
        for axis in 0..3 {
            moment[axis] += tetra_volume * (a[axis] + b[axis] + c[axis]) / 4.0;
        }
    }
    if !(volume.is_finite() && area.is_finite() && volume.abs() > f64::MIN_POSITIVE) {
        return None;
    }
    let centroid = [
        center[0] + moment[0] / volume,
        center[1] + moment[1] / volume,
        center[2] + moment[2] / volume,
    ];
    Some(MeasuredProperties {
        volume,
        surface_area: area,
        centroid,
    })
}

fn relative_error(measured: f64, reference: f64) -> f64 {
    (measured - reference).abs() / reference.abs().max(f64::MIN_POSITIVE)
}

fn exceeds_tolerance(error: f64, tolerance: f64) -> bool {
    error.is_nan() || error > tolerance
}

/// Audits already-measured properties against analytic references at the
/// supplied relative tolerance.
pub fn audit_measurements(
    measured: &MeasuredProperties,
    reference: &MeasurementReference,
    tolerance: f64,
) -> MeasurementAudit {
    let tolerance_valid = tolerance.is_finite() && tolerance > 0.0;
    let mut failures = Vec::new();
    if !tolerance_valid {
        failures.push(format!("tolerance {tolerance} must be finite and positive"));
    }
    if !(measured.volume.is_finite()
        && measured.surface_area.is_finite()
        && measured.centroid.iter().all(|value| value.is_finite()))
    {
        failures.push("measured properties are not finite".to_owned());
    }
    let volume_relative_error = reference
        .volume
        .map(|expected| relative_error(measured.volume, expected));
    if let Some(error) = volume_relative_error
        && exceeds_tolerance(error, tolerance)
    {
        failures.push(format!(
            "volume {:.12} against {:.12} (relative error {error:.3e} > {tolerance:.3e})",
            measured.volume,
            reference.volume.unwrap_or_default()
        ));
    }
    let surface_area_relative_error = reference
        .surface_area
        .map(|expected| relative_error(measured.surface_area, expected));
    if let Some(error) = surface_area_relative_error
        && exceeds_tolerance(error, tolerance)
    {
        failures.push(format!(
            "surface area {:.12} against {:.12} (relative error {error:.3e} > {tolerance:.3e})",
            measured.surface_area,
            reference.surface_area.unwrap_or_default()
        ));
    }
    let centroid_relative_error = reference.centroid.map(|expected| {
        let distance = ((measured.centroid[0] - expected[0]).powi(2)
            + (measured.centroid[1] - expected[1]).powi(2)
            + (measured.centroid[2] - expected[2]).powi(2))
        .sqrt();
        let scale = reference
            .volume
            .unwrap_or(measured.volume)
            .abs()
            .max(f64::MIN_POSITIVE)
            .cbrt();
        distance / scale
    });
    if let Some(error) = centroid_relative_error
        && exceeds_tolerance(error, tolerance)
    {
        failures.push(format!(
            "centroid {:?} against {:?} (relative error {error:.3e} > {tolerance:.3e})",
            measured.centroid,
            reference.centroid.unwrap_or_default()
        ));
    }
    MeasurementAudit {
        measured: Some(*measured),
        tolerance,
        volume_relative_error,
        surface_area_relative_error,
        centroid_relative_error,
        zero_region_face_loops: 0,
        passed: failures.is_empty(),
        failures,
    }
}

/// Audits measured properties against analytic references and also flags any
/// zero-region face loop on the supplying B-Rep shells.
pub fn audit_brep_measurements<C, S>(
    shells: &[Shell<Point3, C, S>],
    measured: &MeasuredProperties,
    reference: &MeasurementReference,
    tolerance: f64,
    loop_divisions: usize,
) -> MeasurementAudit
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3> + Invertible + Clone + Debug,
{
    let mut audit = audit_measurements(measured, reference, tolerance);
    let loops = zero_region_face_loops(shells, loop_divisions);
    audit.zero_region_face_loops = loops.len();
    for loop_info in &loops {
        audit.failures.push(format!(
            "zero-region face loop: face {} wire {} (area {:.3e}, perimeter {:.3e})",
            loop_info.face_index, loop_info.wire_index, loop_info.area, loop_info.perimeter
        ));
    }
    audit.passed = audit.failures.is_empty();
    audit
}

/// Measures a triangle mesh and audits it against analytic references.
pub fn audit_step_measurements(
    mesh: &TriangleMesh,
    reference: &MeasurementReference,
    tolerance: f64,
) -> MeasurementAudit {
    match measure_triangle_mesh(mesh) {
        Some(measured) => audit_measurements(&measured, reference, tolerance),
        None => MeasurementAudit {
            measured: None,
            tolerance,
            volume_relative_error: None,
            surface_area_relative_error: None,
            centroid_relative_error: None,
            zero_region_face_loops: 0,
            failures: vec!["mesh could not be measured".to_owned()],
            passed: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use truck_craft_geometry::prelude::Line;
    use truck_craft_topology::{Edge, Face, Vertex, wire};

    fn tetrahedron_mesh(offset: [f64; 3]) -> TriangleMesh {
        let vertices = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        .map(|point| {
            [
                point[0] + offset[0],
                point[1] + offset[1],
                point[2] + offset[2],
            ]
        });
        TriangleMesh {
            vertices: vertices.to_vec(),
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        }
    }

    #[test]
    fn measures_tetrahedron_and_translation_invariantly() {
        let base = measure_triangle_mesh(&tetrahedron_mesh([0.0; 3])).expect("measured");
        assert!((base.volume - 1.0 / 6.0).abs() < 1.0e-12);
        assert!((base.surface_area - (3.0 + 3.0_f64.sqrt()) / 2.0).abs() < 1.0e-12);
        assert!((base.centroid[0] - 0.25).abs() < 1.0e-12);
        assert!((base.centroid[1] - 0.25).abs() < 1.0e-12);
        assert!((base.centroid[2] - 0.25).abs() < 1.0e-12);
        let offset = [1234.5, -678.9, 42.25];
        let moved = measure_triangle_mesh(&tetrahedron_mesh(offset)).expect("measured");
        let reference = MeasurementReference {
            volume: Some(1.0 / 6.0),
            surface_area: Some((3.0 + 3.0_f64.sqrt()) / 2.0),
            centroid: Some([0.25 + offset[0], 0.25 + offset[1], 0.25 + offset[2]]),
        };
        let audit = audit_measurements(&moved, &reference, STEP_MEASUREMENT_TOLERANCE);
        assert!(audit.passed, "{:?}", audit.failures);
        assert!(audit.volume_relative_error.unwrap() < 1.0e-12);
        assert!(audit.surface_area_relative_error.unwrap() < 1.0e-12);
        assert!(audit.centroid_relative_error.unwrap() < 1.0e-12);
    }

    #[test]
    fn rejects_drift_above_one_part_per_million() {
        let measured = MeasuredProperties {
            volume: 717.266123,
            surface_area: 731.952569,
            centroid: [5.0, 5.0, 5.0],
        };
        let reference = MeasurementReference {
            volume: Some(717.256661),
            surface_area: Some(731.946891),
            centroid: Some([5.0, 5.0, 5.0]),
        };
        let failed = audit_measurements(&measured, &reference, STEP_MEASUREMENT_TOLERANCE);
        assert!(!failed.passed);
        assert!(failed.volume_relative_error.unwrap() > STEP_MEASUREMENT_TOLERANCE);
        assert!(failed.surface_area_relative_error.unwrap() > STEP_MEASUREMENT_TOLERANCE);

        let close = MeasuredProperties {
            volume: 717.256661 * (1.0 + 5.0e-7),
            surface_area: 731.946891 * (1.0 - 5.0e-7),
            centroid: [5.0, 5.0, 5.0],
        };
        let passed = audit_measurements(&close, &reference, STEP_MEASUREMENT_TOLERANCE);
        assert!(passed.passed, "{:?}", passed.failures);
    }

    #[test]
    fn detects_zero_region_face_loop() {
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
        let shell: Shell<Point3, Line<Point3>, ()> = vec![face].into();
        let loops = zero_region_face_loops(&[shell], 8);
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].face_index, 0);
        assert_eq!(loops[0].wire_index, 0);
        assert_eq!(loops[0].area, 0.0);
    }
}
