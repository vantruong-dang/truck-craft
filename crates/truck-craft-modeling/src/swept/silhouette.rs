//! Analytical silhouette/grazing condition `<N(u, v), d> = 0` for primitive surfaces.

use crate::{InnerSpace, Point3, Vector3};
use std::f64::consts::PI;

/// Classification of a planar face relative to the unit sweep direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceFacing {
    /// Outward normal points opposite to sweep direction (`N.dot(d) < -tol`); keep at `t = 0`.
    Back,
    /// Outward normal points along sweep direction (`N.dot(d) > tol`); shift to `t = 1`.
    Front,
    /// Outward normal is perpendicular to sweep direction (`|N.dot(d)| <= tol`).
    Grazing,
}

/// Exact silhouette/grazing description for an analytic surface swept linearly along `unit_dir`.
#[derive(Debug, Clone)]
pub enum SilhouetteResult {
    /// Constant-normal plane classified as `Back`, `Front`, or `Grazing`.
    Plane(FaceFacing),
    /// Right circular cylinder whose silhouette is either the whole cylinder (if parallel to
    /// displacement) or two exact straight ruling lines at angles `theta0` and `theta1`.
    Cylinder {
        /// Whether the cylinder axis is parallel to the displacement vector.
        axis_parallel: bool,
        /// Angles (in radians) around the cylinder cross-section where `<N, d> = 0`.
        ruling_angles: Option<(f64, f64)>,
    },
    /// Sphere whose exact silhouette is a great circle in the plane through `center` with
    /// normal `unit_dir`.
    Sphere {
        /// Center of the sphere.
        center: Point3,
        /// Radius of the sphere.
        radius: f64,
        /// Normal to the great-circle plane (equals `unit_dir`).
        plane_normal: Vector3,
    },
    /// Right circular cone with 0, 1, or 2 straight ruling lines where `<N, d> = 0`.
    Cone {
        /// Angles (in radians) around the cone cross-section where `<N, d> = 0`.
        ruling_angles: Vec<f64>,
    },
    /// Torus silhouette curve samples `(u, v)` satisfying `<N(u, v), d> = 0`.
    Torus {
        /// Sampled `(u, v)` angles solving `cos(v)*(rad(u).dot(d)) + sin(v)*(axis.dot(d)) = 0`.
        curve_samples: Vec<(f64, f64)>,
    },
}

/// Classifies a constant-normal plane face against `unit_dir`.
#[inline]
pub fn plane_facing(normal: Vector3, unit_dir: Vector3, tol: f64) -> FaceFacing {
    let d = normal.dot(unit_dir);
    if d < -tol {
        FaceFacing::Back
    } else if d > tol {
        FaceFacing::Front
    } else {
        FaceFacing::Grazing
    }
}

/// Computes an orthonormal basis `(u_axis, v_axis)` perpendicular to unit `axis`.
pub fn ortho_basis(axis: Vector3) -> (Vector3, Vector3) {
    let a = axis.normalize();
    let seed = if a.x.abs() < 0.8 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u = (seed - a * seed.dot(a)).normalize();
    let v = a.cross(u).normalize();
    (u, v)
}

/// Exact silhouette ruling lines `<N(theta), unit_dir> = 0` for a cylinder with unit `axis`.
pub fn cylinder_silhouette(axis: Vector3, unit_dir: Vector3, tol: f64) -> SilhouetteResult {
    let a = axis.normalize();
    let (u, v) = ortho_basis(a);
    let du = u.dot(unit_dir);
    let dv = v.dot(unit_dir);
    let perp_mag = (du * du + dv * dv).sqrt();
    if perp_mag <= tol {
        return SilhouetteResult::Cylinder {
            axis_parallel: true,
            ruling_angles: None,
        };
    }
    // Solve `cos(theta) * du + sin(theta) * dv = 0`.
    let theta0 = (-du).atan2(dv);
    let theta1 = theta0 + PI;
    SilhouetteResult::Cylinder {
        axis_parallel: false,
        ruling_angles: Some((theta0, theta1)),
    }
}

/// Exact silhouette great circle `<N, unit_dir> = 0` for a sphere.
pub fn sphere_silhouette(center: Point3, radius: f64, unit_dir: Vector3) -> SilhouetteResult {
    SilhouetteResult::Sphere {
        center,
        radius,
        plane_normal: unit_dir.normalize(),
    }
}

/// Exact silhouette ruling lines `<N(theta), unit_dir> = 0` for a cone with unit `axis`
/// and half-angle `half_angle` (in `(0, PI/2)`).
pub fn cone_silhouette(
    axis: Vector3,
    half_angle: f64,
    unit_dir: Vector3,
    tol: f64,
) -> SilhouetteResult {
    let a = axis.normalize();
    let (u, v) = ortho_basis(a);
    let du = u.dot(unit_dir);
    let dv = v.dot(unit_dir);
    let da = a.dot(unit_dir);
    // Outward cone normal: `cos(alpha) * (cos(t)*u + sin(t)*v) + sin(alpha) * a`.
    // Wait: `<N, d> = 0` => `cos(t)*du + sin(t)*dv = -tan(alpha)*da`.
    let amp = (du * du + dv * dv).sqrt();
    let rhs = -half_angle.tan() * da;
    if amp <= tol {
        return SilhouetteResult::Cone {
            ruling_angles: Vec::new(),
        };
    }
    let ratio = rhs / amp;
    if ratio.abs() > 1.0 + tol {
        return SilhouetteResult::Cone {
            ruling_angles: Vec::new(),
        };
    }
    let phi = dv.atan2(du);
    let clamped = ratio.clamp(-1.0, 1.0);
    let delta = clamped.acos();
    if delta <= tol {
        SilhouetteResult::Cone {
            ruling_angles: vec![phi],
        }
    } else {
        SilhouetteResult::Cone {
            ruling_angles: vec![phi - delta, phi + delta],
        }
    }
}

/// Samples exact torus silhouette curves solving `<N(u, v), unit_dir> = 0`.
pub fn torus_silhouette(axis: Vector3, unit_dir: Vector3, u_samples: usize) -> SilhouetteResult {
    let a = axis.normalize();
    let (ux, vy) = ortho_basis(a);
    let da = a.dot(unit_dir);
    let n = u_samples.max(16);
    let mut curve_samples = Vec::with_capacity(n * 2);
    for i in 0..n {
        let u = (i as f64 / n as f64) * 2.0 * PI;
        let rad = ux * u.cos() + vy * u.sin();
        let dr = rad.dot(unit_dir);
        let v0 = (-dr).atan2(da);
        curve_samples.push((u, v0));
        curve_samples.push((u, v0 + PI));
    }
    SilhouetteResult::Torus { curve_samples }
}
