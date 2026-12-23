//! Deterministic rigid and uniform-scale transforms for metamorphic checks.

use truck_craft_geometry::prelude::{Matrix3, Matrix4, Point3, Transform, Vector3};

use crate::geometry::TriangleMesh;

/// Fixed translation applied by the standard metamorphic probe.
pub const METAMORPHIC_TRANSLATION: [f64; 3] = [1234.5, -678.9, 42.25];

/// Fixed normalized quaternion, stored as `[x, y, z, w]`.
///
/// This is a 120 degree rotation about the body diagonal `(1, -1, 1)`; none
/// of its axes are aligned with a coordinate axis and its norm is one.
pub const METAMORPHIC_QUATERNION: [f64; 4] = [0.5, -0.5, 0.5, 0.5];

/// Uniform scales probed by the standard metamorphic harness.
pub const METAMORPHIC_SCALES: [f64; 3] = [0.01, 1.0, 100.0];

/// Non-axis-aligned Euler angles (degrees, applied X then Y then Z).
pub const METAMORPHIC_EULER_DEGREES: [f64; 3] = [37.0, 53.0, 19.0];

/// Hamilton product of two quaternions stored as `[x, y, z, w]`.
fn quaternion_mul(left: [f64; 4], right: [f64; 4]) -> [f64; 4] {
    let [lx, ly, lz, lw] = left;
    let [rx, ry, rz, rw] = right;
    [
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ]
}

/// One deterministic translation, quaternion rotation and uniform scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetamorphicTransform {
    /// Translation applied after rotation and scaling.
    pub translation: [f64; 3],
    /// Quaternion stored as `[x, y, z, w]`; normalized before use.
    pub rotation: [f64; 4],
    /// Positive uniform scale factor.
    pub scale: f64,
}

impl MetamorphicTransform {
    /// Creates a transform from its raw components.
    pub const fn new(translation: [f64; 3], rotation: [f64; 4], scale: f64) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
    }

    /// Creates the standard rigid-plus-uniform-scale probe for one scale.
    pub const fn standard(scale: f64) -> Self {
        Self {
            translation: METAMORPHIC_TRANSLATION,
            rotation: METAMORPHIC_QUATERNION,
            scale,
        }
    }

    /// Creates a transform from X-then-Y-then-Z Euler degrees.
    ///
    /// Returns `None` when an angle or the scale is not finite, or the scale
    /// is not positive.
    pub fn from_euler_degrees(
        translation: [f64; 3],
        rotation_degrees: [f64; 3],
        scale: f64,
    ) -> Option<Self> {
        if !rotation_degrees.iter().all(|angle| angle.is_finite())
            || !scale.is_finite()
            || scale <= 0.0
            || !translation.iter().all(|value| value.is_finite())
        {
            return None;
        }
        let [rx, ry, rz] = rotation_degrees.map(f64::to_radians);
        let qx = [(rx * 0.5).sin(), 0.0, 0.0, (rx * 0.5).cos()];
        let qy = [0.0, (ry * 0.5).sin(), 0.0, (ry * 0.5).cos()];
        let qz = [0.0, 0.0, (rz * 0.5).sin(), (rz * 0.5).cos()];
        let rotation = quaternion_mul(quaternion_mul(qz, qy), qx);
        Some(Self {
            translation,
            rotation,
            scale,
        })
    }

    /// Returns the unit quaternion, or `None` when the stored rotation is not
    /// finite or has zero length.
    pub fn normalized_quaternion(&self) -> Option<[f64; 4]> {
        let [x, y, z, w] = self.rotation;
        let norm = (x * x + y * y + z * z + w * w).sqrt();
        if !(norm.is_finite() && norm > 0.0) || !self.scale.is_finite() || self.scale <= 0.0 {
            return None;
        }
        Some([x / norm, y / norm, z / norm, w / norm])
    }

    /// Returns the scale-then-rotate-then-translate matrix, or `None` for an
    /// invalid quaternion or non-positive scale.
    pub fn matrix(&self) -> Option<Matrix4> {
        let [x, y, z, w] = self.normalized_quaternion()?;
        let rotation = Matrix3::from_cols(
            Vector3::new(
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y + z * w),
                2.0 * (x * z - y * w),
            ),
            Vector3::new(
                2.0 * (x * y - z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z + x * w),
            ),
            Vector3::new(
                2.0 * (x * z + y * w),
                2.0 * (y * z - x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
        );
        let translation = Matrix4::from_translation(Vector3::new(
            self.translation[0],
            self.translation[1],
            self.translation[2],
        ));
        let scale = Matrix4::from_nonuniform_scale(self.scale, self.scale, self.scale);
        Some(translation * Matrix4::from(rotation) * scale)
    }

    /// Maps one point through the transform.
    pub fn apply_point(&self, point: [f64; 3]) -> Option<[f64; 3]> {
        let matrix = self.matrix()?;
        let transformed = matrix.transform_point(Point3::new(point[0], point[1], point[2]));
        Some([transformed.x, transformed.y, transformed.z])
    }

    /// Returns the largest relative violation of volume, area or centroid
    /// invariance between a base mesh and its transformed copy.
    ///
    /// The scale checks compare against `scale^3` for volume and `scale^2`
    /// for area; the centroid must match the transformed base centroid within
    /// a characteristic length normalized distance.
    pub fn scale_rigid_invariant_error(
        &self,
        base: &TriangleMesh,
        transformed: &TriangleMesh,
    ) -> Option<f64> {
        let base_measure = crate::measure_triangle_mesh(base)?;
        let moved_measure = crate::measure_triangle_mesh(transformed)?;
        let expected_volume = base_measure.volume * self.scale.powi(3);
        let expected_area = base_measure.surface_area * self.scale * self.scale;
        if !(expected_volume.is_finite()
            && expected_volume.abs() > f64::MIN_POSITIVE
            && expected_area.is_finite()
            && expected_area.abs() > f64::MIN_POSITIVE)
        {
            return None;
        }
        let volume_error = (moved_measure.volume - expected_volume).abs() / expected_volume.abs();
        let area_error = (moved_measure.surface_area - expected_area).abs() / expected_area.abs();
        let expected_centroid = self.apply_point(base_measure.centroid)?;
        let moved_centroid = moved_measure.centroid;
        let centroid_distance = ((moved_centroid[0] - expected_centroid[0]).powi(2)
            + (moved_centroid[1] - expected_centroid[1]).powi(2)
            + (moved_centroid[2] - expected_centroid[2]).powi(2))
        .sqrt();
        let (min, max) = base.vertices.iter().fold(
            ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |(mut min, mut max), point| {
                for axis in 0..3 {
                    min[axis] = min[axis].min(point[axis]);
                    max[axis] = max[axis].max(point[axis]);
                }
                (min, max)
            },
        );
        let extent =
            ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2))
                .sqrt()
                * self.scale;
        let centroid_error = if extent.is_finite() && extent > 0.0 {
            centroid_distance / extent
        } else {
            f64::INFINITY
        };
        Some(volume_error.max(area_error).max(centroid_error))
    }

    /// Maps every vertex of a triangle mesh through the transform while
    /// preserving the triangle indices.
    pub fn apply_mesh(&self, mesh: &TriangleMesh) -> Option<TriangleMesh> {
        let matrix = self.matrix()?;
        let vertices = mesh
            .vertices
            .iter()
            .map(|&[x, y, z]| {
                let point = matrix.transform_point(Point3::new(x, y, z));
                [point.x, point.y, point.z]
            })
            .collect();
        Some(TriangleMesh {
            vertices,
            triangles: mesh.triangles.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_cube_mesh() -> TriangleMesh {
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

    fn mesh_volume(mesh: &TriangleMesh) -> f64 {
        let count = mesh.vertices.len() as f64;
        let center = mesh.vertices.iter().fold([0.0; 3], |sum, point| {
            [
                sum[0] + point[0] / count,
                sum[1] + point[1] / count,
                sum[2] + point[2] / count,
            ]
        });
        mesh.triangles
            .iter()
            .map(|triangle| {
                let [p, q, r] = triangle.map(|index| {
                    let point = mesh.vertices[index];
                    [
                        point[0] - center[0],
                        point[1] - center[1],
                        point[2] - center[2],
                    ]
                });
                let det = (q[1] - p[1]) * (r[2] - p[2]) - (r[1] - p[1]) * (q[2] - p[2]);
                (p[0] + q[0] + r[0]) * det / 6.0
            })
            .sum()
    }

    #[test]
    fn standard_quaternion_is_normalized_and_not_axis_aligned() {
        assert_eq!(METAMORPHIC_QUATERNION, [0.5, -0.5, 0.5, 0.5]);
        let norm = METAMORPHIC_QUATERNION
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1.0e-15);
        let transform = MetamorphicTransform::standard(1.0);
        assert_eq!(
            transform.normalized_quaternion(),
            Some(METAMORPHIC_QUATERNION)
        );
        assert_eq!(
            transform.apply_point([0.0, 0.0, 0.0]),
            Some(METAMORPHIC_TRANSLATION)
        );
        assert_eq!(MetamorphicTransform::standard(0.0).matrix(), None);
        assert_eq!(
            MetamorphicTransform::new([0.0; 3], [0.0; 4], 1.0).matrix(),
            None
        );
    }

    #[test]
    fn euler_degrees_build_an_unnormalized_but_half_turn_free_transform() {
        let identity = MetamorphicTransform::from_euler_degrees([0.0; 3], [0.0; 3], 1.0)
            .expect("identity Euler transform");
        assert_eq!(identity.apply_point([1.0, 2.0, 3.0]), Some([1.0, 2.0, 3.0]));
        let quarter_z = MetamorphicTransform::from_euler_degrees([0.0; 3], [0.0, 0.0, 90.0], 1.0)
            .expect("90 degree Z transform");
        let mapped = quarter_z.apply_point([1.0, 0.0, 0.0]).expect("mapped");
        assert!(mapped[0].abs() < 1.0e-12);
        assert!((mapped[1] - 1.0).abs() < 1.0e-12);
        assert!(mapped[2].abs() < 1.0e-12);
        let arbitrary = MetamorphicTransform::from_euler_degrees(
            [10.0, -2.0, 3.0],
            METAMORPHIC_EULER_DEGREES,
            2.0,
        )
        .expect("arbitrary Euler transform");
        let matrix = arbitrary.matrix().expect("matrix");
        let origin = matrix.transform_point(Point3::new(0.0, 0.0, 0.0));
        assert!((origin.x - 10.0).abs() < 1.0e-12);
        assert!((origin.y + 2.0).abs() < 1.0e-12);
        assert!((origin.z - 3.0).abs() < 1.0e-12);
        assert!(MetamorphicTransform::from_euler_degrees([0.0; 3], [0.0; 3], 0.0).is_none());
        assert!(
            MetamorphicTransform::from_euler_degrees([0.0; 3], [f64::NAN, 0.0, 0.0], 1.0).is_none()
        );
    }

    #[test]
    fn mesh_volume_scales_by_the_cube_of_uniform_scale() {
        let cube = unit_cube_mesh();
        let base_volume = mesh_volume(&cube);
        assert!((base_volume - 1.0).abs() < 1.0e-12);
        for scale in METAMORPHIC_SCALES {
            let transform = MetamorphicTransform::standard(scale);
            let transformed = transform.apply_mesh(&cube).expect("valid transform");
            let volume = mesh_volume(&transformed);
            assert!(
                ((volume / scale.powi(3)) - base_volume).abs() < 1.0e-9,
                "scale {scale}: {volume} / {scale}^3 != {base_volume}"
            );
        }
    }
}
