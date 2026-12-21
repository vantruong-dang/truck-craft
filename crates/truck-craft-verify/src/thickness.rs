//! Independent wall-thickness audit for hollow/shelled bodies.
//!
//! Samples points on the inner shell and measures the shortest distance to the
//! outer shell, catching local thin spots that a total-volume check cannot see.

use crate::TriangleMesh;

/// Distribution of wall thickness measured from the inner shell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallThicknessReport {
    /// Number of sampled inner-shell points.
    pub samples: usize,
    /// Smallest measured wall thickness.
    pub min_thickness: f64,
    /// Largest measured wall thickness.
    pub max_thickness: f64,
    /// Mean measured wall thickness.
    pub mean_thickness: f64,
    /// 99th percentile of the relative deviation from `target_thickness`.
    pub p99_error: f64,
    /// Minimum allowed wall thickness supplied by the caller.
    pub min_allowed: f64,
    /// Samples whose measured thickness is below `min_allowed`.
    pub thin_samples: usize,
}

impl WallThicknessReport {
    /// Whether the audit found at least one sample and no point thinner than
    /// `min_allowed`.
    pub fn is_acceptable(&self) -> bool {
        self.samples > 0
            && self.min_thickness.is_finite()
            && self.min_thickness >= self.min_allowed
            && self.thin_samples == 0
    }
}

/// Samples the inner triangle mesh and measures the shortest distance to the
/// outer triangle mesh.
///
/// Each sampled point is an inner triangle centroid; at most `max_samples`
/// triangles are visited with a deterministic stride. `p99_error` is the 99th
/// percentile of `|thickness - target| / target` (or absolute deviation when
/// `target_thickness <= 0`). A non-positive `max_samples` is treated as 1.
pub fn audit_wall_thickness(
    outer: &TriangleMesh,
    inner: &TriangleMesh,
    target_thickness: f64,
    min_allowed: f64,
    max_samples: usize,
) -> WallThicknessReport {
    let invalid = WallThicknessReport {
        samples: 0,
        min_thickness: f64::NAN,
        max_thickness: f64::NAN,
        mean_thickness: f64::NAN,
        p99_error: f64::NAN,
        min_allowed,
        thin_samples: 0,
    };
    if outer.triangles.is_empty() || inner.triangles.is_empty() {
        return invalid;
    }
    let stride = inner.triangles.len().div_ceil(max_samples.max(1)).max(1);
    let mut thicknesses = Vec::new();
    for triangle in inner.triangles.iter().step_by(stride) {
        let (Some(a), Some(b), Some(c)) = (
            inner.vertices.get(triangle[0]),
            inner.vertices.get(triangle[1]),
            inner.vertices.get(triangle[2]),
        ) else {
            return invalid;
        };
        let centroid = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        let mut nearest = f64::INFINITY;
        for outer_triangle in &outer.triangles {
            let (Some(oa), Some(ob), Some(oc)) = (
                outer.vertices.get(outer_triangle[0]),
                outer.vertices.get(outer_triangle[1]),
                outer.vertices.get(outer_triangle[2]),
            ) else {
                return invalid;
            };
            nearest = nearest.min(point_triangle_distance(centroid, *oa, *ob, *oc));
        }
        if nearest.is_finite() {
            thicknesses.push(nearest);
        }
    }
    if thicknesses.is_empty() {
        return invalid;
    }
    let samples = thicknesses.len();
    let min_thickness = thicknesses.iter().copied().fold(f64::INFINITY, f64::min);
    let max_thickness = thicknesses
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_thickness = thicknesses.iter().sum::<f64>() / samples as f64;
    let mut errors: Vec<f64> = thicknesses
        .iter()
        .map(|thickness| {
            let delta = (thickness - target_thickness).abs();
            if target_thickness.is_finite() && target_thickness > 0.0 {
                delta / target_thickness
            } else {
                delta
            }
        })
        .collect();
    errors.sort_by(f64::total_cmp);
    let index = ((0.99 * samples as f64).ceil() as usize)
        .saturating_sub(1)
        .min(samples - 1);
    let p99_error = errors[index];
    let thin_samples = thicknesses
        .iter()
        .filter(|thickness| **thickness < min_allowed)
        .count();
    WallThicknessReport {
        samples,
        min_thickness,
        max_thickness,
        mean_thickness,
        p99_error,
        min_allowed,
        thin_samples,
    }
}

fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn segment_distance(point: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = subtract(b, a);
    let length_squared = dot(ab, ab);
    let t = if length_squared > 0.0 {
        (dot(subtract(point, a), ab) / length_squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
    let delta = subtract(point, closest);
    dot(delta, delta).sqrt()
}

/// Shortest distance from `point` to triangle `(a, b, c)`.
fn point_triangle_distance(point: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = subtract(b, a);
    let ac = subtract(c, a);
    let ap = subtract(point, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dot(ap, ap).sqrt();
    }
    let bp = subtract(point, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dot(bp, bp).sqrt();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let closest = [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
        let delta = subtract(point, closest);
        return dot(delta, delta).sqrt();
    }
    let cp = subtract(point, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dot(cp, cp).sqrt();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let closest = [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
        let delta = subtract(point, closest);
        return dot(delta, delta).sqrt();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = subtract(c, b);
        let closest = [b[0] + bc[0] * w, b[1] + bc[1] * w, b[2] + bc[2] * w];
        let delta = subtract(point, closest);
        return dot(delta, delta).sqrt();
    }
    let denom = va + vb + vc;
    if !(denom.is_finite() && denom.abs() > f64::MIN_POSITIVE) {
        return segment_distance(point, a, b)
            .min(segment_distance(point, b, c))
            .min(segment_distance(point, c, a));
    }
    let v = vb / denom;
    let w = vc / denom;
    let closest = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    let delta = subtract(point, closest);
    dot(delta, delta).sqrt()
}
