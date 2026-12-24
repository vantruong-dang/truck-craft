//! Analytic exact fast-path for coincident canonical surface pairs.

use crate::analytic_ssi::{CanonicalSurface, Cone, Cylinder, Torus as AnalyticTorus};
use crate::nurbs_ssi::SurfaceDomain;
use crate::prelude::*;
use crate::ssi_topology::{OverlapLoop, SsiTopology, SurfaceJet2};
use std::f64::consts::TAU;

const ANGLE_EPS: f64 = 1.0e-12;
const ARC_SAMPLES: usize = 64;

fn orthonormal_basis(axis: Vector3) -> (Vector3, Vector3) {
    let helper = if axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = axis.cross(helper).normalize();
    let e2 = axis.cross(e1);
    (e1, e2)
}

fn canonical_scale(a: CanonicalSurface, b: CanonicalSurface) -> f64 {
    let s = |surf: CanonicalSurface| match surf {
        CanonicalSurface::Plane(p) => p.origin().to_vec().magnitude(),
        CanonicalSurface::Cylinder(c) => c.origin().to_vec().magnitude().max(c.radius()),
        CanonicalSurface::Sphere(sp) => sp.center().to_vec().magnitude().max(sp.radius()),
        CanonicalSurface::Cone(co) => co.apex().to_vec().magnitude(),
        CanonicalSurface::Torus(t) => t
            .center()
            .to_vec()
            .magnitude()
            .max(t.major_radius() + t.minor_radius()),
    };
    s(a).max(s(b)).max(1.0)
}

fn distance_tol(a: CanonicalSurface, b: CanonicalSurface, tolerance: f64) -> f64 {
    let scale = canonical_scale(a, b);
    tolerance.max(1.0e-12 * scale)
}

/// Returns whether two canonical surfaces lie on the same geometric locus
/// within `tolerance`.
pub fn are_coincident_canonical(a: CanonicalSurface, b: CanonicalSurface, tolerance: f64) -> bool {
    let tol = distance_tol(a, b, tolerance);
    match (a, b) {
        (CanonicalSurface::Plane(pa), CanonicalSurface::Plane(pb)) => {
            pa.normal().cross(pb.normal()).magnitude() <= ANGLE_EPS
                && (pb.origin() - pa.origin()).dot(pa.normal()).abs() <= tol
        }
        (CanonicalSurface::Cylinder(ca), CanonicalSurface::Cylinder(cb)) => {
            if ca.axis().cross(cb.axis()).magnitude() > ANGLE_EPS {
                return false;
            }
            if (ca.radius() - cb.radius()).abs() > tol {
                return false;
            }
            let delta = cb.origin() - ca.origin();
            let radial = delta - ca.axis() * delta.dot(ca.axis());
            radial.magnitude() <= tol
        }
        (CanonicalSurface::Sphere(sa), CanonicalSurface::Sphere(sb)) => {
            sa.center().distance(sb.center()) <= tol && (sa.radius() - sb.radius()).abs() <= tol
        }
        (CanonicalSurface::Cone(ca), CanonicalSurface::Cone(cb)) => {
            ca.apex().distance(cb.apex()) <= tol
                && ca.axis().dot(cb.axis()) >= 1.0 - ANGLE_EPS
                && (ca.half_angle() - cb.half_angle()).abs() <= ANGLE_EPS
        }
        (CanonicalSurface::Torus(ta), CanonicalSurface::Torus(tb)) => {
            ta.center().distance(tb.center()) <= tol
                && ta.axis().cross(tb.axis()).magnitude() <= ANGLE_EPS
                && (ta.major_radius() - tb.major_radius()).abs() <= tol
                && (ta.minor_radius() - tb.minor_radius()).abs() <= tol
        }
        _ => false,
    }
}

/// Computes exact 2D overlap loops for coincident canonical surface pairs.
///
/// Returns `None` when the surfaces are not coincident canonical siblings.
/// Returns `Some(SsiTopology::Disjoint)` when the supporting surfaces coincide
/// but the supplied parameter domains do not overlap with positive area.
pub fn try_analytic_overlap(
    a: CanonicalSurface,
    domain_a: SurfaceDomain,
    b: CanonicalSurface,
    domain_b: SurfaceDomain,
    tolerance: f64,
) -> Option<SsiTopology> {
    if !are_coincident_canonical(a, b, tolerance) {
        return None;
    }
    let tol = distance_tol(a, b, tolerance);
    let topology = match (a, b) {
        (CanonicalSurface::Plane(pa), CanonicalSurface::Plane(pb)) => {
            plane_plane_overlap(pa, domain_a, pb, domain_b, tol)
        }
        (CanonicalSurface::Cylinder(ca), CanonicalSurface::Cylinder(cb)) => {
            cylinder_cylinder_overlap(ca, domain_a, cb, domain_b, tol)
        }
        (CanonicalSurface::Sphere(sa), CanonicalSurface::Sphere(sb)) => {
            sphere_sphere_overlap(sa, domain_a, sb, domain_b)
        }
        (CanonicalSurface::Cone(ca), CanonicalSurface::Cone(cb)) => {
            cone_cone_overlap(ca, domain_a, cb, domain_b)
        }
        (CanonicalSurface::Torus(ta), CanonicalSurface::Torus(tb)) => {
            torus_torus_overlap(ta, domain_a, tb, domain_b)
        }
        _ => return None,
    };
    Some(topology)
}

fn plane_plane_overlap(
    pa: Plane,
    domain_a: SurfaceDomain,
    pb: Plane,
    domain_b: SurfaceDomain,
    tol: f64,
) -> SsiTopology {
    let corners_b = [
        pb.evaluate(domain_b.u.0, domain_b.v.0),
        pb.evaluate(domain_b.u.1, domain_b.v.0),
        pb.evaluate(domain_b.u.1, domain_b.v.1),
        pb.evaluate(domain_b.u.0, domain_b.v.1),
    ];
    let poly_b: Vec<Point2> = corners_b
        .iter()
        .map(|p| {
            let param = pa.parameter(*p);
            Point2::new(param.x, param.y)
        })
        .collect();
    let clipped = clip_polygon_to_rect(&poly_b, domain_a);
    let area = polygon_area_2d(&clipped).abs();
    if clipped.len() < 3 || area <= tol * tol {
        return SsiTopology::Disjoint;
    }
    let mut points = Vec::with_capacity(clipped.len() + 1);
    let mut uv_a = Vec::with_capacity(clipped.len() + 1);
    let mut uv_b = Vec::with_capacity(clipped.len() + 1);
    for uv in &clipped {
        let p = pa.evaluate(uv.x, uv.y);
        let b_param = pb.parameter(p);
        points.push(p);
        uv_a.push(*uv);
        uv_b.push(Point2::new(b_param.x, b_param.y));
    }
    if let (Some(&p0), Some(&a0), Some(&b0)) = (points.first(), uv_a.first(), uv_b.first()) {
        points.push(p0);
        uv_a.push(a0);
        uv_b.push(b0);
    }
    let same_sense = pa.normal().dot(pb.normal()) > 0.0;
    SsiTopology::OverlapRegions {
        boundary_loops: vec![OverlapLoop { points, uv_a, uv_b }],
        same_sense,
    }
}

fn cylinder_cylinder_overlap(
    ca: Cylinder,
    domain_a: SurfaceDomain,
    cb: Cylinder,
    domain_b: SurfaceDomain,
    tol: f64,
) -> SsiTopology {
    let ax_a = ca.axis();
    let ax_b = cb.axis();
    let axis_sign = if ax_a.dot(ax_b) >= 0.0 { 1.0 } else { -1.0 };
    let z_offset = (cb.origin() - ca.origin()).dot(ax_a);
    let zb0 = z_offset + axis_sign * domain_b.v.0;
    let zb1 = z_offset + axis_sign * domain_b.v.1;
    let z_lo = domain_a.v.0.max(zb0.min(zb1));
    let z_hi = domain_a.v.1.min(zb0.max(zb1));
    if z_hi <= z_lo + tol {
        return SsiTopology::Disjoint;
    }

    let (ea1, ea2) = orthonormal_basis(ax_a);
    let (eb1, eb2) = orthonormal_basis(ax_b);
    let map_u_to_a = |ub: f64| -> f64 {
        let radial = eb1 * ub.cos() + eb2 * ub.sin();
        radial.dot(ea2).atan2(radial.dot(ea1))
    };
    let map_point_to_b = |p: Point3| -> Point2 {
        let off = p - cb.origin();
        let vb = off.dot(ax_b);
        let radial = off - ax_b * vb;
        let ub = radial.dot(eb2).atan2(radial.dot(eb1));
        Point2::new(ub, vb)
    };
    let eval_a = |u: f64, v: f64| -> Point3 {
        let radial = ea1 * u.cos() + ea2 * u.sin();
        ca.origin() + ax_a * v + radial * ca.radius()
    };

    let ua_span = (domain_a.u.1 - domain_a.u.0).min(TAU);
    let ub_span = (domain_b.u.1 - domain_b.u.0).min(TAU);
    let b_mid_in_a = map_u_to_a(0.5 * (domain_b.u.0 + domain_b.u.1));
    let b_half = 0.5 * ub_span;
    let intervals = intersect_periodic_intervals(
        (domain_a.u.0, domain_a.u.0 + ua_span),
        (b_mid_in_a - b_half, b_mid_in_a + b_half),
    );
    if intervals.is_empty() {
        return SsiTopology::Disjoint;
    }

    let mut boundary_loops = Vec::new();
    let full_circle = intervals.iter().map(|(lo, hi)| hi - lo).sum::<f64>() >= TAU - 1.0e-9;
    if full_circle {
        for z in [z_lo, z_hi] {
            let mut points = Vec::with_capacity(ARC_SAMPLES + 1);
            let mut uv_a = Vec::with_capacity(ARC_SAMPLES + 1);
            let mut uv_b = Vec::with_capacity(ARC_SAMPLES + 1);
            for i in 0..=ARC_SAMPLES {
                let u = domain_a.u.0 + TAU * (i as f64 / ARC_SAMPLES as f64);
                let p = eval_a(u, z);
                points.push(p);
                uv_a.push(Point2::new(u, z));
                uv_b.push(map_point_to_b(p));
            }
            boundary_loops.push(OverlapLoop { points, uv_a, uv_b });
        }
    } else {
        for (u_lo, u_hi) in intervals {
            if u_hi <= u_lo + 1.0e-12 {
                continue;
            }
            boundary_loops.push(rect_uv_loop(u_lo, u_hi, z_lo, z_hi, eval_a, map_point_to_b));
        }
    }
    if boundary_loops.is_empty() {
        return SsiTopology::Disjoint;
    }
    let u_mid = domain_a.u.0 + 0.5 * ua_span;
    let v_mid = 0.5 * (z_lo + z_hi);
    let Ok(jet_a) = CanonicalSurface::Cylinder(ca).eval_jet2(u_mid, v_mid);
    let b_uv = map_point_to_b(jet_a.point);
    let Ok(jet_b) = CanonicalSurface::Cylinder(cb).eval_jet2(b_uv.x, b_uv.y);
    let same_sense = jet_a.du.cross(jet_a.dv).dot(jet_b.du.cross(jet_b.dv)) > 0.0;
    SsiTopology::OverlapRegions {
        boundary_loops,
        same_sense,
    }
}

fn sphere_sphere_overlap(
    sa: Sphere,
    domain_a: SurfaceDomain,
    sb: Sphere,
    domain_b: SurfaceDomain,
) -> SsiTopology {
    let u_lo = domain_a.u.0.max(domain_b.u.0);
    let u_hi = domain_a.u.1.min(domain_b.u.1);
    if u_hi <= u_lo + 1.0e-12 {
        return SsiTopology::Disjoint;
    }
    let intervals = intersect_periodic_intervals(domain_a.v, domain_b.v);
    if intervals.is_empty() {
        return SsiTopology::Disjoint;
    }
    let eval_a = |u: f64, v: f64| sa.evaluate(u, v);
    let map_b = |p: Point3| {
        let param = sb.search_parameter(p, None, 32).unwrap_or((0.0, 0.0));
        Point2::new(param.0, param.1)
    };
    let mut boundary_loops = Vec::new();
    for (v_lo, v_hi) in intervals {
        if v_hi <= v_lo + 1.0e-12 {
            continue;
        }
        boundary_loops.push(rect_uv_loop(u_lo, u_hi, v_lo, v_hi, eval_a, map_b));
    }
    if boundary_loops.is_empty() {
        SsiTopology::Disjoint
    } else {
        SsiTopology::OverlapRegions {
            boundary_loops,
            same_sense: true,
        }
    }
}

fn cone_cone_overlap(
    ca: Cone,
    domain_a: SurfaceDomain,
    cb: Cone,
    domain_b: SurfaceDomain,
) -> SsiTopology {
    let mut v_lo = domain_a.v.0.max(domain_b.v.0);
    let mut v_hi = domain_a.v.1.min(domain_b.v.1);
    if let Some((h0, h1)) = ca.height_range() {
        v_lo = v_lo.max(h0);
        v_hi = v_hi.min(h1);
    }
    if let Some((h0, h1)) = cb.height_range() {
        v_lo = v_lo.max(h0);
        v_hi = v_hi.min(h1);
    }
    if v_hi <= v_lo + 1.0e-12 {
        return SsiTopology::Disjoint;
    }
    let intervals = intersect_periodic_intervals(domain_a.u, domain_b.u);
    if intervals.is_empty() {
        return SsiTopology::Disjoint;
    }
    let (e1, e2) = orthonormal_basis(ca.axis());
    let slope = ca.half_angle().tan();
    let eval_a = |u: f64, v: f64| {
        let radial = e1 * u.cos() + e2 * u.sin();
        ca.apex() + ca.axis() * v + radial * (slope * v)
    };
    let map_b = |p: Point3| {
        let off = p - cb.apex();
        let v = off.dot(cb.axis());
        let radial = off - cb.axis() * v;
        let u = radial.dot(e2).atan2(radial.dot(e1));
        Point2::new(u, v)
    };
    let mut boundary_loops = Vec::new();
    for (u_lo, u_hi) in intervals {
        if u_hi <= u_lo + 1.0e-12 {
            continue;
        }
        boundary_loops.push(rect_uv_loop(u_lo, u_hi, v_lo, v_hi, eval_a, map_b));
    }
    if boundary_loops.is_empty() {
        SsiTopology::Disjoint
    } else {
        SsiTopology::OverlapRegions {
            boundary_loops,
            same_sense: true,
        }
    }
}

fn torus_torus_overlap(
    ta: AnalyticTorus,
    domain_a: SurfaceDomain,
    tb: AnalyticTorus,
    domain_b: SurfaceDomain,
) -> SsiTopology {
    let u_intervals = intersect_periodic_intervals(domain_a.u, domain_b.u);
    let v_intervals = intersect_periodic_intervals(domain_a.v, domain_b.v);
    if u_intervals.is_empty() || v_intervals.is_empty() {
        return SsiTopology::Disjoint;
    }
    let (e1, e2) = orthonormal_basis(ta.axis());
    let eval_a = |u: f64, v: f64| {
        let radial = e1 * u.cos() + e2 * u.sin();
        let ring = ta.major_radius() + ta.minor_radius() * v.cos();
        ta.center() + radial * ring + ta.axis() * (ta.minor_radius() * v.sin())
    };
    let map_b = |p: Point3| {
        let off = p - tb.center();
        let axial = off.dot(tb.axis());
        let radial = off - tb.axis() * axial;
        let u = radial.dot(e2).atan2(radial.dot(e1));
        let v = axial.atan2(radial.magnitude() - tb.major_radius());
        Point2::new(u, v)
    };
    let mut boundary_loops = Vec::new();
    for (u_lo, u_hi) in u_intervals {
        for &(v_lo, v_hi) in &v_intervals {
            if u_hi <= u_lo + 1.0e-12 || v_hi <= v_lo + 1.0e-12 {
                continue;
            }
            boundary_loops.push(rect_uv_loop(u_lo, u_hi, v_lo, v_hi, eval_a, map_b));
        }
    }
    if boundary_loops.is_empty() {
        SsiTopology::Disjoint
    } else {
        SsiTopology::OverlapRegions {
            boundary_loops,
            same_sense: ta.axis().dot(tb.axis()) > 0.0,
        }
    }
}

fn rect_uv_loop(
    u_lo: f64,
    u_hi: f64,
    v_lo: f64,
    v_hi: f64,
    eval_a: impl Fn(f64, f64) -> Point3,
    map_b: impl Fn(Point3) -> Point2,
) -> OverlapLoop {
    let steps = 16_usize;
    let mut points = Vec::with_capacity(steps * 4 + 1);
    let mut uv_a = Vec::with_capacity(steps * 4 + 1);
    let mut uv_b = Vec::with_capacity(steps * 4 + 1);
    let mut push = |u: f64, v: f64| {
        let p = eval_a(u, v);
        points.push(p);
        uv_a.push(Point2::new(u, v));
        uv_b.push(map_b(p));
    };
    for i in 0..steps {
        push(u_lo + (u_hi - u_lo) * (i as f64 / steps as f64), v_lo);
    }
    for i in 0..steps {
        push(u_hi, v_lo + (v_hi - v_lo) * (i as f64 / steps as f64));
    }
    for i in 0..steps {
        push(u_hi - (u_hi - u_lo) * (i as f64 / steps as f64), v_hi);
    }
    for i in 0..steps {
        push(u_lo, v_hi - (v_hi - v_lo) * (i as f64 / steps as f64));
    }
    if let (Some(&p0), Some(&a0), Some(&b0)) = (points.first(), uv_a.first(), uv_b.first()) {
        points.push(p0);
        uv_a.push(a0);
        uv_b.push(b0);
    }
    OverlapLoop { points, uv_a, uv_b }
}

fn intersect_periodic_intervals(a: (f64, f64), b: (f64, f64)) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for shift in [-TAU, 0.0, TAU] {
        let lo = a.0.max(b.0 + shift);
        let hi = a.1.min(b.1 + shift);
        if hi > lo + 1.0e-12 {
            out.push((lo, hi));
        }
    }
    out.sort_by(|l, r| l.0.total_cmp(&r.0).then_with(|| l.1.total_cmp(&r.1)));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (lo, hi) in out {
        if let Some(last) = merged.last_mut()
            && lo <= last.1 + 1.0e-12
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    merged
}

fn clip_polygon_to_rect(poly: &[Point2], rect: SurfaceDomain) -> Vec<Point2> {
    let mut output = poly.to_vec();
    let edges = [
        (0usize, rect.u.0, true),
        (0usize, rect.u.1, false),
        (1usize, rect.v.0, true),
        (1usize, rect.v.1, false),
    ];
    for (axis, limit, keep_ge) in edges {
        if output.is_empty() {
            break;
        }
        let input = output;
        output = Vec::with_capacity(input.len() + 2);
        let inside = |p: Point2| {
            let v = if axis == 0 { p.x } else { p.y };
            if keep_ge { v >= limit } else { v <= limit }
        };
        let intersect = |a: Point2, b: Point2| -> Point2 {
            let va = if axis == 0 { a.x } else { a.y };
            let vb = if axis == 0 { b.x } else { b.y };
            let denom = vb - va;
            let t = if denom.abs() <= 1.0e-30 {
                0.5
            } else {
                ((limit - va) / denom).clamp(0.0, 1.0)
            };
            Point2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
        };
        for i in 0..input.len() {
            let prev = input[(i + input.len() - 1) % input.len()];
            let curr = input[i];
            match (inside(prev), inside(curr)) {
                (true, true) => output.push(curr),
                (true, false) => output.push(intersect(prev, curr)),
                (false, true) => {
                    output.push(intersect(prev, curr));
                    output.push(curr);
                }
                (false, false) => {}
            }
        }
    }
    output
}

fn polygon_area_2d(poly: &[Point2]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}
