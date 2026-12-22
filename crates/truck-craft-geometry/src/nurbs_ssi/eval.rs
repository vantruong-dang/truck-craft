//! Global evaluator and periodic/domain metadata for NURBS surface patches.

use super::bezier::SurfaceJet;
use super::{SsiError, SsiResult, SurfaceDomain};
use crate::prelude::*;

/// A NURBS surface restricted to a trimmed parameter rectangle.
#[derive(Clone, Debug)]
pub(crate) struct PreparedSurface {
    pub(crate) surface: BsplineSurface<Vector4>,
    pub(crate) degree_u: usize,
    pub(crate) degree_v: usize,
    pub(crate) domain: SurfaceDomain,
    pub(crate) periodic_u: bool,
    pub(crate) periodic_v: bool,
    pub(crate) scale: f64,
}

impl PreparedSurface {
    pub(crate) fn new(surface: &BsplineSurface<Vector4>, domain: SurfaceDomain) -> SsiResult<Self> {
        let degree_u = surface.udegree();
        let degree_v = surface.vdegree();
        if degree_u == 0 || degree_v == 0 {
            return Err(SsiError::UnsupportedSurface);
        }
        let periodic_u = is_periodic(surface, domain, true, degree_u, degree_v);
        let periodic_v = is_periodic(surface, domain, false, degree_u, degree_v);
        let scale = surface_scale(surface, domain);
        Ok(Self {
            surface: surface.clone(),
            degree_u,
            degree_v,
            domain,
            periodic_u,
            periodic_v,
            scale,
        })
    }

    pub(crate) fn evaluate(&self, parameter: Point2) -> SurfaceJet {
        let (u, v) = self.wrap(parameter);
        evaluate_bspline(&self.surface, self.degree_u, self.degree_v, u, v, true)
    }

    pub(crate) fn evaluate_first(&self, parameter: Point2) -> SurfaceJet {
        let (u, v) = self.wrap(parameter);
        evaluate_bspline(&self.surface, self.degree_u, self.degree_v, u, v, false)
    }

    pub(crate) fn point_at(&self, parameter: Point2) -> Point3 {
        let (u, v) = self.wrap(parameter);
        let knots_u = self.surface.knot_vector_u();
        let knots_v = self.surface.knot_vector_v();
        let Ok(bu) = knots_u.try_bspline_basis_functions(self.degree_u, 0, u) else {
            return Point3::origin();
        };
        let Ok(bv) = knots_v.try_bspline_basis_functions(self.degree_v, 0, v) else {
            return Point3::origin();
        };
        combine(self.surface.control_points(), &bu, &bv).to_point()
    }

    #[inline]
    pub(crate) fn wrap(&self, parameter: Point2) -> (f64, f64) {
        let (u0, u1) = self.domain.u;
        let (v0, v1) = self.domain.v;
        let u = if self.periodic_u && u1 > u0 {
            let period = u1 - u0;
            u0 + (parameter.x - u0).rem_euclid(period)
        } else {
            parameter.x
        };
        let v = if self.periodic_v && v1 > v0 {
            let period = v1 - v0;
            v0 + (parameter.y - v0).rem_euclid(period)
        } else {
            parameter.y
        };
        (u, v)
    }

    pub(crate) fn clamp(&self, parameter: Point2) -> Point2 {
        let (u0, u1) = self.domain.u;
        let (v0, v1) = self.domain.v;
        let u = if self.periodic_u && u1 > u0 {
            let period = u1 - u0;
            u0 + (parameter.x - u0).rem_euclid(period)
        } else {
            parameter.x.clamp(u0, u1)
        };
        let v = if self.periodic_v && v1 > v0 {
            let period = v1 - v0;
            v0 + (parameter.y - v0).rem_euclid(period)
        } else {
            parameter.y.clamp(v0, v1)
        };
        Point2::new(u, v)
    }

    pub(crate) fn on_boundary(&self, parameter: Point2, tolerance: f64) -> bool {
        let (u0, u1) = self.domain.u;
        let (v0, v1) = self.domain.v;
        (!self.periodic_u && (parameter.x <= u0 + tolerance || parameter.x >= u1 - tolerance))
            || (!self.periodic_v
                && (parameter.y <= v0 + tolerance || parameter.y >= v1 - tolerance))
    }

    pub(crate) fn boundary_is_point(&self, along_u: bool, upper: bool) -> bool {
        let samples = 16;
        let mut bounds = BoundingBox::<Point3>::new();
        for index in 0..=samples {
            let t = index as f64 / samples as f64;
            let point = if along_u {
                let u = if upper {
                    self.domain.u.1
                } else {
                    self.domain.u.0
                };
                let v = self.domain.v.0 + (self.domain.v.1 - self.domain.v.0) * t;
                self.point_at(Point2::new(u, v))
            } else {
                let v = if upper {
                    self.domain.v.1
                } else {
                    self.domain.v.0
                };
                let u = self.domain.u.0 + (self.domain.u.1 - self.domain.u.0) * t;
                self.point_at(Point2::new(u, v))
            };
            bounds.push(point);
        }
        !bounds.is_empty() && bounds.diameter() <= self.scale * 1.0e-8
    }
}

fn combine(ctrl: &[Vec<Vector4>], basis_u: &BasisWindow, basis_v: &BasisWindow) -> Vector4 {
    let i0 = basis_u.start_index();
    let j0 = basis_v.start_index();
    let mut acc = Vector4::zero();
    for (di, &wu) in basis_u.values().iter().enumerate() {
        let row = &ctrl[i0 + di];
        for (dj, &wv) in basis_v.values().iter().enumerate() {
            acc += row[j0 + dj] * (wu * wv);
        }
    }
    acc
}

fn evaluate_bspline(
    surface: &BsplineSurface<Vector4>,
    degree_u: usize,
    degree_v: usize,
    u: f64,
    v: f64,
    second_order: bool,
) -> SurfaceJet {
    let ctrl = surface.control_points();
    let knots_u = surface.knot_vector_u();
    let knots_v = surface.knot_vector_v();
    let Ok(bu0) = knots_u.try_bspline_basis_functions(degree_u, 0, u) else {
        return zero_jet();
    };
    let Ok(bv0) = knots_v.try_bspline_basis_functions(degree_v, 0, v) else {
        return zero_jet();
    };
    let h = combine(ctrl, &bu0, &bv0);
    let w = h.w;
    if w.abs() <= f64::MIN_POSITIVE {
        return zero_jet();
    }
    let point = h.to_point();
    let pv = point.to_vec();
    let h_u = if degree_u >= 1 {
        let Ok(bu1) = knots_u.try_bspline_basis_functions(degree_u, 1, u) else {
            return zero_jet();
        };
        combine(ctrl, &bu1, &bv0)
    } else {
        Vector4::zero()
    };
    let h_v = if degree_v >= 1 {
        let Ok(bv1) = knots_v.try_bspline_basis_functions(degree_v, 1, v) else {
            return zero_jet();
        };
        combine(ctrl, &bu0, &bv1)
    } else {
        Vector4::zero()
    };
    let du = (xyz(h_u) - pv * h_u.w) / w;
    let dv = (xyz(h_v) - pv * h_v.w) / w;
    if !second_order {
        return SurfaceJet {
            point,
            du,
            dv,
            duu: Vector3::zero(),
            duv: Vector3::zero(),
            dvv: Vector3::zero(),
        };
    }
    let h_uu = if degree_u >= 2 {
        let Ok(bu2) = knots_u.try_bspline_basis_functions(degree_u, 2, u) else {
            return zero_jet();
        };
        combine(ctrl, &bu2, &bv0)
    } else {
        Vector4::zero()
    };
    let h_uv = if degree_u >= 1 && degree_v >= 1 {
        let (Ok(bu1), Ok(bv1)) = (
            knots_u.try_bspline_basis_functions(degree_u, 1, u),
            knots_v.try_bspline_basis_functions(degree_v, 1, v),
        ) else {
            return zero_jet();
        };
        combine(ctrl, &bu1, &bv1)
    } else {
        Vector4::zero()
    };
    let h_vv = if degree_v >= 2 {
        let Ok(bv2) = knots_v.try_bspline_basis_functions(degree_v, 2, v) else {
            return zero_jet();
        };
        combine(ctrl, &bu0, &bv2)
    } else {
        Vector4::zero()
    };
    let duu = (xyz(h_uu) - pv * h_uu.w - du * (2.0 * h_u.w)) / w;
    let duv = (xyz(h_uv) - pv * h_uv.w - du * h_v.w - dv * h_u.w) / w;
    let dvv = (xyz(h_vv) - pv * h_vv.w - dv * (2.0 * h_v.w)) / w;
    SurfaceJet {
        point,
        du,
        dv,
        duu,
        duv,
        dvv,
    }
}

fn zero_jet() -> SurfaceJet {
    SurfaceJet {
        point: Point3::origin(),
        du: Vector3::zero(),
        dv: Vector3::zero(),
        duu: Vector3::zero(),
        duv: Vector3::zero(),
        dvv: Vector3::zero(),
    }
}

fn xyz(v: Vector4) -> Vector3 {
    Vector3::new(v.x, v.y, v.z)
}

fn is_periodic(
    surface: &BsplineSurface<Vector4>,
    domain: SurfaceDomain,
    along_u: bool,
    degree_u: usize,
    degree_v: usize,
) -> bool {
    let (a, b) = if along_u {
        (domain.u.0, domain.u.1)
    } else {
        (domain.v.0, domain.v.1)
    };
    if !a.is_finite() || !b.is_finite() || b <= a {
        return false;
    }
    let full_range = if along_u {
        surface.knot_vector_u()[0] == a
            && surface.knot_vector_u()[surface.knot_vector_u().len() - 1] == b
    } else {
        surface.knot_vector_v()[0] == a
            && surface.knot_vector_v()[surface.knot_vector_v().len() - 1] == b
    };
    if !full_range {
        return false;
    }
    let (u0, u1) = domain.u;
    let (v0, v1) = domain.v;
    let sample_count = 9;
    (0..=sample_count).all(|index| {
        let t = index as f64 / sample_count as f64;
        let (left, right) = if along_u {
            (
                evaluate_bspline(surface, degree_u, degree_v, a, v0 + (v1 - v0) * t, false).point,
                evaluate_bspline(surface, degree_u, degree_v, b, v0 + (v1 - v0) * t, false).point,
            )
        } else {
            (
                evaluate_bspline(surface, degree_u, degree_v, u0 + (u1 - u0) * t, a, false).point,
                evaluate_bspline(surface, degree_u, degree_v, u0 + (u1 - u0) * t, b, false).point,
            )
        };
        left.distance(right) <= 1.0e-9 * (1.0 + left.to_vec().magnitude())
    })
}

fn surface_scale(surface: &BsplineSurface<Vector4>, domain: SurfaceDomain) -> f64 {
    let (u0, u1) = domain.u;
    let (v0, v1) = domain.v;
    let degree_u = surface.udegree();
    let degree_v = surface.vdegree();
    let mut bbox = BoundingBox::new();
    let samples = 12;
    for i in 0..=samples {
        for j in 0..=samples {
            let u = u0 + (u1 - u0) * i as f64 / samples as f64;
            let v = v0 + (v1 - v0) * j as f64 / samples as f64;
            let point = evaluate_bspline(surface, degree_u, degree_v, u, v, false).point;
            if point.x.is_finite() && point.y.is_finite() && point.z.is_finite() {
                bbox.push(point);
            }
        }
    }
    let diagonal = if bbox.is_empty() {
        0.0
    } else {
        bbox.diameter()
    };
    let center = bbox.center().to_vec().magnitude();
    diagonal.max(center * 0.1).max(1.0e-6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bspline_conversion::TryIntoHomogeneousBsplineSurface;

    #[test]
    fn prepared_evaluation_matches_nurbs_surface_derivatives() {
        let surface = Sphere::new(Point3::new(1.0, -2.0, 0.5), 2.5)
            .try_into_homogeneous_bspline_surface()
            .unwrap();
        let domain = SurfaceDomain::full(&surface).unwrap();
        let prepared = PreparedSurface::new(&surface, domain).unwrap();
        let nurbs = NurbsSurface::new(surface);
        for &(u, v) in &[(0.13, 0.27), (0.49, 0.71), (0.81, 0.05), (0.03, 0.95)] {
            let got = prepared.evaluate(Point2::new(u, v));
            let point = ParametricSurface::evaluate(&nurbs, u, v);
            let du = ParametricSurface::derivative_u(&nurbs, u, v);
            let dv = ParametricSurface::derivative_v(&nurbs, u, v);
            let duu = ParametricSurface::derivative_uu(&nurbs, u, v);
            let duv = ParametricSurface::derivative_uv(&nurbs, u, v);
            let dvv = ParametricSurface::derivative_vv(&nurbs, u, v);
            assert!(got.point.distance(point) < 1.0e-12);
            assert!(
                (got.du - du).magnitude() < 1.0e-9,
                "du {:?} vs {:?}",
                got.du,
                du
            );
            assert!((got.dv - dv).magnitude() < 1.0e-9);
            assert!(
                (got.duu - duu).magnitude() < 1.0e-8,
                "duu {:?} vs {:?}",
                got.duu,
                duu
            );
            assert!((got.duv - duv).magnitude() < 1.0e-8);
            assert!((got.dvv - dvv).magnitude() < 1.0e-8);
        }
    }
}
