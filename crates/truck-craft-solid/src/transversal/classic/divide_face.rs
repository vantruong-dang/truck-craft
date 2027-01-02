//! Classic (0.3.2) face division.
//!
//! Ported verbatim from the published 0.3.2 crate's `transversal::divide_face`:
//! projects each loop's edges into the face parameter domain, splits the face
//! into positively oriented pre-faces with their contained holes, and tags each
//! with its `and`/`or`/`unknown` status.

#![allow(clippy::many_single_char_names)]

use super::faces_classification::FacesClassification;
use super::loops_store::*;
use rustc_hash::FxHashMap as HashMap;
use std::ops::Deref;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_topology::*;

enum BoundaryPolyline<P> {
    Exact(Vec<Point2>),
    Projected(PolylineCurve<P>),
}

fn shift_parameter_near(
    mut parameter: Point2,
    reference: Point2,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> Point2 {
    if let Some(period) = period_u {
        parameter.x += ((reference.x - parameter.x) / period).round() * period;
    }
    if let Some(period) = period_v {
        parameter.y += ((reference.y - parameter.y) / period).round() * period;
    }
    parameter
}

fn create_parameter_boundary<C, S>(
    surface: &S,
    wire: &Wire<Point3, C>,
    polys: &mut HashMap<EdgeId<C>, BoundaryPolyline<Point3>>,
    tol: f64,
) -> Option<PolylineCurve<Point2>>
where
    C: BoundedCurve<Point = Point3> + ParameterDivision1D<Point = Point3> + ParameterBoundary2D<S>,
    S: Clone + ParametricSurface3D + SearchParameter<SurfaceParameter, Point = Point3>,
{
    let pt = wire.front_vertex().unwrap().point();
    let first: Point2 = surface.search_parameter(pt, None, 100)?.into();
    let period_u = surface.period_u();
    let period_v = surface.period_v();
    let vec = wire.edge_iter().try_fold(vec![first], |mut vec, edge| {
        let boundary = polys.entry(edge.id()).or_insert_with(|| {
            let exact_tol = tol.max(TOLERANCE * 10.0);
            let verified_exact = edge.with_curve(|curve| {
                let points = curve.parameter_boundary_2d(surface, tol)?;
                if points.len() < 2 {
                    return None;
                }
                let (t0, t1) = curve.range_tuple();
                let first_uv = points[0];
                let last_uv = points[points.len() - 1];
                let ok = surface
                    .evaluate(first_uv.x, first_uv.y)
                    .distance(curve.evaluate(t0))
                    <= exact_tol
                    && surface
                        .evaluate(last_uv.x, last_uv.y)
                        .distance(curve.evaluate(t1))
                        <= exact_tol;
                ok.then_some(points)
            });
            match verified_exact {
                Some(points) => BoundaryPolyline::Exact(points),
                None => {
                    let div = edge
                        .with_curve(|curve| curve.parameter_division(curve.range_tuple(), tol).1);
                    BoundaryPolyline::Projected(PolylineCurve(div))
                }
            }
        });
        match boundary {
            BoundaryPolyline::Exact(points) => {
                let mut previous = *vec.last().unwrap();
                let oriented: Vec<Point2> = match edge.orientation() {
                    true => points.iter().skip(1).copied().collect(),
                    false => points.iter().rev().skip(1).copied().collect(),
                };
                for point in oriented {
                    let parameter = shift_parameter_near(point, previous, period_u, period_v);
                    previous = parameter;
                    vec.push(parameter);
                }
            }
            BoundaryPolyline::Projected(poly) => {
                let mut p = *vec.last().unwrap();
                let closure = |q: &Point3| -> Option<Point2> {
                    let raw: Point2 = surface.search_parameter(*q, Some(p.into()), 100)?.into();
                    p = shift_parameter_near(raw, p, period_u, period_v);
                    Some(p)
                };
                let add: Option<Vec<Point2>> = match edge.orientation() {
                    true => poly.iter().skip(1).map(closure).collect(),
                    false => poly.iter().rev().skip(1).map(closure).collect(),
                };
                vec.append(&mut add?);
            }
        }
        Some(vec)
    })?;
    Some(PolylineCurve(vec))
}

fn project_wire_uv_nearest<C, S>(
    surface: &S,
    wire: &Wire<Point3, C>,
    tol: f64,
) -> Option<PolylineCurve<Point2>>
where
    C: BoundedCurve<Point = Point3> + ParameterDivision1D<Point = Point3> + ParameterBoundary2D<S>,
    S: Clone + ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let first_pt = wire.front_vertex()?.point();
    let first: Point2 = surface
        .search_nearest_parameter(first_pt, None, 100)?
        .into();
    let period_u = surface.period_u();
    let period_v = surface.period_v();
    let mut vec = vec![first];
    for edge in wire.edge_iter() {
        let mut p = *vec.last()?;
        let div = edge.with_curve(|curve| {
            let pts = curve.parameter_division(curve.range_tuple(), tol).1;
            if pts.len() >= 2 {
                pts
            } else {
                let (t0, t1) = curve.range_tuple();
                vec![curve.evaluate(t0), curve.evaluate(t1)]
            }
        });
        let iter: Box<dyn Iterator<Item = Point3>> = if edge.orientation() {
            Box::new(div.into_iter().skip(1))
        } else {
            Box::new(div.into_iter().rev().skip(1))
        };
        for q in iter {
            let raw: Point2 = surface
                .search_nearest_parameter(q, Some(p.into()), 100)
                .or_else(|| surface.search_nearest_parameter(q, None, 100))?
                .into();
            p = shift_parameter_near(raw, p, period_u, period_v);
            vec.push(p);
        }
    }
    Some(PolylineCurve(vec))
}

/// Extends `bounds` with interior-verified surface samples for closed/periodic
/// analytic carriers (such as uncut or trimmed 1-face spheres and tori) whose
/// boundary vertices can cluster on a tiny cut flat (e.g. a Ø1 flat on a Ø1000
/// sphere) while the kept surface spans the full carrier diameter.
///
/// For tiny trimmed caps (such as a micro-cap near a pole), coarse interior
/// grid samples fall outside the cap's UV trim, so `bounds` stays tight to the
/// cap's boundary vertices without inflating micro-cap tolerances.
// INVARIANT (WHY): Trimmed large-radius periodic analytic faces (such as a
// Ø1000 sphere clipped just below its pole, including off-axis SE(3) rotated
// placements) own vertices only on the small cut circle; testing a
// deterministic UV grid against the face's UV trim via
// `search_nearest_parameter` recovers the true kept extent for
// `shell_classification_tolerance`, `solid_geometric_bounds`, and
// `boolean_scale_invariant_once` without inflating micro-caps. Guarded by
// `stage2g_4a_acid3_acid6_timeouts::large_sphere_high_ratio_cut_3axis_matrix`
// and `stage2f_1b_boolean_seam::root_b_acid6_sphere_1000_micro_cap_clip`.
pub(crate) fn extend_trimmed_analytic_bounds<C, S>(
    face: &Face<Point3, C, S>,
    bounds: &mut BoundingBox<Point3>,
) where
    C: BoundedCurve<Point = Point3> + ParameterDivision1D<Point = Point3> + ParameterBoundary2D<S>,
    S: Clone
        + ParametricSurface3D
        + TryIntoAnalyticSurfaceKind
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let surface = face.surface();
    let is_closed_analytic = matches!(
        surface.try_into_analytic_surface_kind(),
        Some(
            AnalyticSurfaceKind::Spherical(_)
                | AnalyticSurfaceKind::SphericalRevolution(_)
                | AnalyticSurfaceKind::Toroidal(_)
        )
    );
    let has_edges = face.edge_iter().next().is_some();
    if has_edges && !is_closed_analytic {
        return;
    }
    let (u_range, v_range) = surface.parameter_range();
    let pick = |bound: std::ops::Bound<f64>| match bound {
        std::ops::Bound::Included(value) | std::ops::Bound::Excluded(value) => value,
        std::ops::Bound::Unbounded => 0.0,
    };
    let (u0, u1) = (pick(u_range.0), pick(u_range.1));
    let (v0, v1) = (pick(v_range.0), pick(v_range.1));
    if !(u0.is_finite() && u1.is_finite() && v0.is_finite() && v1.is_finite() && u1 > u0 && v1 > v0)
    {
        return;
    }
    let u_fracs = [0.02, 0.25, 0.5, 0.75, 0.98];
    let v_fracs = [0.0, 0.25, 0.5, 0.75];
    if !has_edges {
        for &fu in &u_fracs {
            let u = u0 + (u1 - u0) * fu;
            for &fv in &v_fracs {
                let v = v0 + (v1 - v0) * fv;
                let pt = surface.evaluate(u, v);
                if pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite() {
                    bounds.push(pt);
                }
            }
        }
        return;
    }

    let vertex_bounds: BoundingBox<Point3> = face.vertex_iter().map(|v| v.point()).collect();
    let boundary_tol = if vertex_bounds.is_empty() {
        TOLERANCE * 10.0
    } else {
        (vertex_bounds.diameter() * 1.0e-2).max(TOLERANCE * 10.0)
    };
    let polygons: Vec<(PolylineCurve<Point2>, f64)> = face
        .boundaries()
        .iter()
        .filter_map(|wire| {
            let poly = project_wire_uv_nearest(&surface, wire, boundary_tol)?;
            let area = poly.area();
            Some((poly, area))
        })
        .collect();
    if polygons.is_empty() {
        return;
    }
    let period_u = surface.period_u();
    let period_v = surface.period_v();
    let ori_sign = if face.orientation() { 1 } else { -1 };
    let windings: Vec<(i32, i32)> = polygons
        .iter()
        .map(|(poly, _)| {
            let (wu, wv) = parameter_winding(poly, period_u, period_v);
            (wu * ori_sign, wv * ori_sign)
        })
        .collect();
    let any_u = windings.iter().any(|&(wu, _)| wu != 0);
    let any_v = windings.iter().any(|&(_, wv)| wv != 0);
    let winding_mode = (any_u ^ any_v)
        && windings.iter().all(|&(wu, wv)| {
            let w = if any_v { wv } else { wu };
            w.abs() <= 1
        });
    let complement_mode = !winding_mode
        && (period_u.is_some() || period_v.is_some())
        && polygons.iter().all(|(_, area)| *area < 0.0);
    let outer_index = polygons
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.abs().total_cmp(&b.1.1.abs()))
        .map(|(idx, _)| idx);

    let contains_uv = |point: Point2| -> bool {
        if winding_mode {
            let winding_axis = usize::from(any_v);
            let stacking_axis = 1 - winding_axis;
            let winding_period = if winding_axis == 0 {
                period_u
            } else {
                period_v
            };
            let stacking_period = if stacking_axis == 0 {
                period_u
            } else {
                period_v
            };
            if let (Some(period), None) = (winding_period, stacking_period) {
                return polygons
                    .iter()
                    .zip(windings.iter())
                    .all(|((poly, _), &(wu, wv))| {
                        let w = if winding_axis == 0 { wu } else { wv };
                        if w == 0 {
                            !include_periodic(poly, point, period_u, period_v)
                        } else {
                            let below = cylinder_below_winding_loop(
                                poly,
                                w * ori_sign,
                                point,
                                winding_axis,
                                stacking_axis,
                                period,
                            );
                            let is_lower = is_lower_winding_boundary(winding_axis, w);
                            if is_lower { !below } else { below }
                        }
                    });
            }
        }
        if complement_mode {
            return !polygons
                .iter()
                .any(|(poly, _)| include_periodic(poly, point, period_u, period_v));
        }
        let Some(outer_idx) = outer_index else {
            return false;
        };
        include_periodic(&polygons[outer_idx].0, point, period_u, period_v)
            && polygons.iter().enumerate().all(|(idx, (poly, _))| {
                idx == outer_idx || !include_periodic(poly, point, period_u, period_v)
            })
    };

    for &fu in &u_fracs {
        let u = u0 + (u1 - u0) * fu;
        for &fv in &v_fracs {
            let v = v0 + (v1 - v0) * fv;
            if contains_uv(Point2::new(u, v)) {
                let pt = surface.evaluate(u, v);
                if pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite() {
                    bounds.push(pt);
                }
            }
        }
    }
    // Also test the 6 world-axis extrema on spherical carriers so SE(3)
    // rotated spheres recover their exact world-space diameter `2 * radius`
    // without shrinking under off-axis rotation.
    if let Some((center, radius)) = match surface.try_into_analytic_surface_kind() {
        Some(AnalyticSurfaceKind::Spherical(sphere)) => Some((sphere.center(), sphere.radius())),
        Some(AnalyticSurfaceKind::SphericalRevolution(sphere)) => {
            Some((sphere.center, sphere.radius))
        }
        _ => None,
    } {
        for dir in [
            Vector3::unit_x(),
            -Vector3::unit_x(),
            Vector3::unit_y(),
            -Vector3::unit_y(),
            Vector3::unit_z(),
            -Vector3::unit_z(),
        ] {
            let candidate = center + dir * radius;
            if let Some(uv) = surface.search_nearest_parameter(candidate, None, 16)
                && contains_uv(Point2::new(uv.0, uv.1))
            {
                bounds.push(candidate);
            }
        }
    }
}

/// Computes conservative 3D surface-aware bounds over `faces`, combining
/// boundary vertices with interior-verified samples on closed/periodic analytic
/// carriers.
// INVARIANT (WHY): Consolidates surface-aware bounds into one SSOT helper used
// across `coplanar::imprint`, `coplanar::tolerance_layers`, `audit`,
// `and_inner`, and `shell_classification_tolerance` so vertex-less or trimmed
// closed analytic faces (spheres, tori) never collapse to empty or under-sized
// broad-phase bounds. Guarded by
// `stage3a_boolean_deep_cuts::multi_component_sphere_cut_preserves_all_solids`.
pub(crate) fn faces_geometric_bounds<'a, C, S>(
    faces: impl IntoIterator<Item = &'a Face<Point3, C, S>>,
) -> BoundingBox<Point3>
where
    C: 'a
        + BoundedCurve<Point = Point3>
        + ParameterDivision1D<Point = Point3>
        + ParameterBoundary2D<S>,
    S: 'a
        + Clone
        + ParametricSurface3D
        + TryIntoAnalyticSurfaceKind
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let mut bounds = BoundingBox::<Point3>::new();
    for face in faces {
        for vertex in face.vertex_iter() {
            bounds.push(vertex.point());
        }
        extend_trimmed_analytic_bounds(face, &mut bounds);
    }
    bounds
}

/// Computes a conservative SE(3)-invariant outer AABB covering the true surface
/// geometry of `faces` (never a vertex-only lower bound).
// INVARIANT (WHY): Audit AABB must be a conservative outer bound of the true
// surface geometry, never a vertex-only lower bound. Guarded by
// `wave1a_p0_guards::steinmetz_two_vertex_cylinders_se3_multiscale`.
pub(crate) fn faces_conservative_outer_bounds<'a, C, S>(
    faces: impl IntoIterator<Item = &'a Face<Point3, C, S>>,
) -> BoundingBox<Point3>
where
    C: 'a
        + BoundedCurve<Point = Point3>
        + ParameterDivision1D<Point = Point3>
        + ParameterBoundary2D<S>
        + TryIntoHomogeneousBsplineCurve,
    S: 'a
        + Clone
        + ParametricSurface3D
        + TryIntoAnalyticSurfaceKind
        + TryIntoBsplineSurface
        + TryIntoHomogeneousBsplineSurface
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let push_finite = |bounds: &mut BoundingBox<Point3>, pt: Point3| {
        if pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite() {
            bounds.push(pt);
        }
    };
    let push_homog = |bounds: &mut BoundingBox<Point3>, cp: Vector4| {
        if cp.w.is_finite() && cp.w.abs() > TOLERANCE {
            let pt = Point3::new(cp.x / cp.w, cp.y / cp.w, cp.z / cp.w);
            push_finite(bounds, pt);
        }
    };
    let radial_extents = |axis: Vector3, r: f64| -> Vector3 {
        Vector3::new(
            r * (1.0 - axis.x * axis.x).max(0.0).sqrt(),
            r * (1.0 - axis.y * axis.y).max(0.0).sqrt(),
            r * (1.0 - axis.z * axis.z).max(0.0).sqrt(),
        )
    };
    let push_axis_tube = |bounds: &mut BoundingBox<Point3>,
                          origin: Point3,
                          axis: Vector3,
                          h_range: (f64, f64),
                          r: f64| {
        let a_len = axis.magnitude();
        if !(a_len.is_finite() && a_len > TOLERANCE && r.is_finite() && r >= 0.0) {
            return;
        }
        let a = axis / a_len;
        let ext = radial_extents(a, r);
        for h in [h_range.0, h_range.1] {
            if h.is_finite() {
                let center = origin + a * h;
                push_finite(bounds, center + ext);
                push_finite(bounds, center - ext);
            }
        }
    };
    let face_axis_span =
        |face: &Face<Point3, C, S>, origin: Point3, axis: Vector3| -> Option<(f64, f64)> {
            let a_len = axis.magnitude();
            if !(a_len.is_finite() && a_len > TOLERANCE) {
                return None;
            }
            let a = axis / a_len;
            let mut h_min = f64::INFINITY;
            let mut h_max = f64::NEG_INFINITY;
            let mut consider = |pt: Point3| {
                if pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite() {
                    let h = (pt - origin).dot(a);
                    if h.is_finite() {
                        h_min = h_min.min(h);
                        h_max = h_max.max(h);
                    }
                }
            };
            for vertex in face.vertex_iter() {
                consider(vertex.point());
            }
            for edge in face.edge_iter() {
                let (t0, t1) = edge.with_curve(|c| c.range_tuple());
                if t0.is_finite() && t1.is_finite() {
                    consider(edge.with_curve(|c| c.evaluate(0.5 * (t0 + t1))));
                }
            }
            (h_min.is_finite() && h_max.is_finite()).then_some((h_min, h_max))
        };

    let mut bounds = BoundingBox::<Point3>::new();
    for face in faces {
        for vertex in face.vertex_iter() {
            push_finite(&mut bounds, vertex.point());
        }
        for edge in face.edge_iter() {
            if let Some(curve) = edge.with_curve(|c| c.try_into_homogeneous_bspline_curve()) {
                for &cp in curve.control_points() {
                    push_homog(&mut bounds, cp);
                }
            }
        }
        let surface = face.surface();
        match surface.try_into_analytic_surface_kind() {
            Some(AnalyticSurfaceKind::Plane(_)) => {}
            Some(AnalyticSurfaceKind::Cylindrical(cyl)) => {
                if let Some(span) = face_axis_span(face, cyl.origin(), cyl.axis()) {
                    push_axis_tube(&mut bounds, cyl.origin(), cyl.axis(), span, cyl.radius());
                }
            }
            Some(AnalyticSurfaceKind::Conical(cone)) => {
                let span =
                    face_axis_span(face, cone.apex(), cone.axis()).or_else(|| cone.height_range());
                if let Some((h_min, h_max)) = span {
                    let r_max = h_min.abs().max(h_max.abs()) * cone.half_angle().tan().abs();
                    push_axis_tube(&mut bounds, cone.apex(), cone.axis(), (h_min, h_max), r_max);
                }
            }
            Some(AnalyticSurfaceKind::ConicalRevolution(cone)) => {
                let span = face_axis_span(face, cone.apex, cone.axis).or(Some(cone.height_range));
                if let Some((h_min, h_max)) = span {
                    let r_max = h_min.abs().max(h_max.abs()) * cone.half_angle.tan().abs();
                    push_axis_tube(&mut bounds, cone.apex, cone.axis, (h_min, h_max), r_max);
                }
            }
            Some(AnalyticSurfaceKind::HomogeneousExtrusion(ext)) => {
                for &cp in ext.curve.control_points() {
                    if cp.w.is_finite() && cp.w.abs() > TOLERANCE {
                        let base = Point3::new(cp.x / cp.w, cp.y / cp.w, cp.z / cp.w);
                        push_finite(&mut bounds, base + ext.vector * ext.extrusion_range.0);
                        push_finite(&mut bounds, base + ext.vector * ext.extrusion_range.1);
                    }
                }
            }
            Some(AnalyticSurfaceKind::Spherical(sphere)) => {
                let r = sphere.radius();
                if r.is_finite() && r >= 0.0 {
                    let ext = Vector3::new(r, r, r);
                    push_finite(&mut bounds, sphere.center() + ext);
                    push_finite(&mut bounds, sphere.center() - ext);
                }
            }
            Some(AnalyticSurfaceKind::SphericalRevolution(sphere)) => {
                let r = sphere.radius;
                if r.is_finite() && r >= 0.0 {
                    let ext = Vector3::new(r, r, r);
                    push_finite(&mut bounds, sphere.center + ext);
                    push_finite(&mut bounds, sphere.center - ext);
                }
            }
            Some(AnalyticSurfaceKind::Toroidal(torus)) => {
                let a_len = torus.axis.magnitude();
                if a_len.is_finite()
                    && a_len > TOLERANCE
                    && torus.major_radius.is_finite()
                    && torus.minor_radius.is_finite()
                {
                    let a = torus.axis / a_len;
                    let rr = torus.major_radius + torus.minor_radius;
                    let r = torus.minor_radius;
                    let ext = Vector3::new(
                        rr * (1.0 - a.x * a.x).max(0.0).sqrt() + r * a.x.abs(),
                        rr * (1.0 - a.y * a.y).max(0.0).sqrt() + r * a.y.abs(),
                        rr * (1.0 - a.z * a.z).max(0.0).sqrt() + r * a.z.abs(),
                    );
                    push_finite(&mut bounds, torus.center + ext);
                    push_finite(&mut bounds, torus.center - ext);
                }
            }
            None => {
                if let Some(nurbs) = surface.try_into_homogeneous_bspline_surface() {
                    for row in nurbs.control_points() {
                        for &cp in row {
                            push_homog(&mut bounds, cp);
                        }
                    }
                } else if let Some(bspline) = surface.try_into_bspline_surface() {
                    for row in bspline.control_points() {
                        for &cp in row {
                            push_finite(&mut bounds, cp);
                        }
                    }
                } else {
                    extend_trimmed_analytic_bounds(face, &mut bounds);
                }
            }
        }
    }
    bounds
}
/// parameter domain: a point inside the largest wire's polygon and outside
/// every other wire's polygon.
///
/// This is the probe the ray/winding classification needs for a face that has
/// been divided: such a face has a fresh id, so no triangulation is cached for
/// it, and a boundary vertex would be exactly on the surface being tested.
pub(super) fn face_interior_point<C, S>(face: &Face<Point3, C, S>, tol: f64) -> Option<Point3>
where
    C: BoundedCurve<Point = Point3> + ParameterDivision1D<Point = Point3> + ParameterBoundary2D<S>,
    S: Clone + ParametricSurface3D + SearchParameter<SurfaceParameter, Point = Point3>,
{
    let surface = face.surface();
    if face.edge_iter().next().is_none() {
        let (u_range, v_range) = surface.parameter_range();
        let pick = |bound: std::ops::Bound<f64>| match bound {
            std::ops::Bound::Included(value) | std::ops::Bound::Excluded(value) => value,
            std::ops::Bound::Unbounded => 0.0,
        };
        let u = 0.5 * (pick(u_range.0) + pick(u_range.1));
        let v = 0.5 * (pick(v_range.0) + pick(v_range.1));
        return Some(surface.evaluate(u, v));
    }
    let mut map = HashMap::default();
    let polygons: Vec<(PolylineCurve<Point2>, f64)> = face
        .boundaries()
        .iter()
        .filter_map(|wire| {
            let poly = create_parameter_boundary(&surface, wire, &mut map, tol)?;
            let area = poly.area();
            Some((poly, area))
        })
        .collect();
    let period_u = surface.period_u();
    let period_v = surface.period_v();
    if (period_u.is_some() || period_v.is_some()) && !polygons.is_empty() {
        let ori_sign = if face.orientation() { 1 } else { -1 };
        let windings: Vec<(i32, i32)> = polygons
            .iter()
            .map(|(poly, _)| {
                let (wu, wv) = parameter_winding(poly, period_u, period_v);
                (wu * ori_sign, wv * ori_sign)
            })
            .collect();
        let any_u = windings.iter().any(|&(wu, _)| wu != 0);
        let any_v = windings.iter().any(|&(_, wv)| wv != 0);
        if (any_u ^ any_v)
            && windings.iter().all(|&(wu, wv)| {
                let w = if any_v { wv } else { wu };
                w.abs() <= 1
            })
        {
            let winding_axis = usize::from(any_v);
            let stacking_axis = 1 - winding_axis;
            let winding_period = if winding_axis == 0 {
                period_u
            } else {
                period_v
            };
            let stacking_period = if stacking_axis == 0 {
                period_u
            } else {
                period_v
            };
            if let (Some(period), None) = (winding_period, stacking_period) {
                let (u_range, v_range) = surface.parameter_range();
                let pick = |bound: std::ops::Bound<f64>| match bound {
                    std::ops::Bound::Included(value) | std::ops::Bound::Excluded(value) => value,
                    std::ops::Bound::Unbounded => 0.0,
                };
                let (u0, u1) = (pick(u_range.0), pick(u_range.1));
                let (v0, v1) = (pick(v_range.0), pick(v_range.1));
                let inside_winding = |point: Point2| -> bool {
                    polygons
                        .iter()
                        .zip(windings.iter())
                        .all(|((poly, _), &(wu, wv))| {
                            let w = if winding_axis == 0 { wu } else { wv };
                            if w == 0 {
                                !include_periodic(poly, point, period_u, period_v)
                            } else {
                                let below = cylinder_below_winding_loop(
                                    poly,
                                    w * ori_sign,
                                    point,
                                    winding_axis,
                                    stacking_axis,
                                    period,
                                );
                                let is_lower = is_lower_winding_boundary(winding_axis, w);
                                if is_lower { !below } else { below }
                            }
                        })
                };
                // INVARIANT (WHY): Winding caps and bands on periodic 1-face
                // surfaces (such as cut spheres) cannot use closed 2D polygon
                // containment; sample the parameter chart against exact
                // cylinder-side parity so probes always land inside the true
                // cap or band. Guarded by
                // `sphere_chain_halfcut_generalized_3axis`.
                for grid in [8usize, 24usize] {
                    if let Some(candidate) = (0..grid)
                        .flat_map(|i| {
                            (0..grid).map(move |j| {
                                Point2::new(
                                    u0 + (u1 - u0) * (i as f64 + 0.5) / grid as f64,
                                    v0 + (v1 - v0) * (j as f64 + 0.5) / grid as f64,
                                )
                            })
                        })
                        .find(|point| inside_winding(*point))
                    {
                        return Some(surface.evaluate(candidate.x, candidate.y));
                    }
                }
            }
        }
    }
    if (period_u.is_some() || period_v.is_some())
        && !polygons.is_empty()
        && polygons.iter().all(|(_, area)| *area < 0.0)
    {
        let (u_range, v_range) = surface.parameter_range();
        let pick = |bound: std::ops::Bound<f64>| match bound {
            std::ops::Bound::Included(value) | std::ops::Bound::Excluded(value) => value,
            std::ops::Bound::Unbounded => 0.0,
        };
        let (u0, u1) = (pick(u_range.0), pick(u_range.1));
        let (v0, v1) = (pick(v_range.0), pick(v_range.1));
        const GRID: usize = 8;
        let candidate = (0..GRID)
            .flat_map(|i| {
                (0..GRID).map(move |j| {
                    Point2::new(
                        u0 + (u1 - u0) * (i as f64 + 0.5) / GRID as f64,
                        v0 + (v1 - v0) * (j as f64 + 0.5) / GRID as f64,
                    )
                })
            })
            .find(|point| {
                !polygons
                    .iter()
                    .any(|(poly, _)| include_periodic(poly, *point, period_u, period_v))
            })?;
        return Some(surface.evaluate(candidate.x, candidate.y));
    }
    let (outer_index, (outer, outer_area)) = polygons
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.abs().total_cmp(&b.1.1.abs()))?;
    let side = if *outer_area >= 0.0 { 1.0 } else { -1.0 };
    let inside = |point: Point2| {
        outer.include(point)
            && polygons
                .iter()
                .enumerate()
                .all(|(index, (poly, _))| index == outer_index || !poly.include(point))
    };
    let (sum_x, sum_y, count) = outer.iter().fold((0.0, 0.0, 0usize), |acc, point| {
        (acc.0 + point.x, acc.1 + point.y, acc.2 + 1)
    });
    let centroid = Point2::new(sum_x / count as f64, sum_y / count as f64);
    if inside(centroid) {
        return Some(surface.evaluate(centroid.x, centroid.y));
    }
    outer
        .windows(2)
        .flat_map(|pair| {
            let along = pair[1] - pair[0];
            let length = along.magnitude();
            let normal = Vector2::new(-along.y, along.x) / length.max(f64::MIN_POSITIVE) * side;
            let middle = pair[0] + along * 0.5;
            [0.5, 0.25, 0.1, 0.05]
                .into_iter()
                .map(move |fraction| middle + normal * (length * fraction))
        })
        .find(|point| inside(*point))
        .map(|point| surface.evaluate(point.x, point.y))
}

/// Point-in-polygon test that also tries the periodic images of `point`.
///
/// Different boundary wires of the same face can be unwrapped onto different
/// branches of a periodic parameter domain (`u = -pi/2` versus `u = 3 pi/2`),
/// so a probe taken from one wire may miss the polygon of another by exactly
/// one period.
fn include_periodic(
    poly: &PolylineCurve<Point2>,
    point: Point2,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> bool {
    let shifts = |period: Option<f64>| match period {
        Some(period) => vec![-period, 0.0, period],
        None => vec![0.0],
    };
    shifts(period_u).into_iter().any(|du| {
        shifts(period_v)
            .into_iter()
            .any(|dv| poly.include(Point2::new(point.x + du, point.y + dv)))
    })
}

fn beside(poly: &PolylineCurve<Point2>) -> Point2 {
    poly.windows(2)
        .map(|pair| (pair[0], pair[1] - pair[0]))
        .max_by(|a, b| a.1.magnitude2().total_cmp(&b.1.magnitude2()))
        .map_or_else(
            || poly.front(),
            |(start, along)| start + along * 0.5 + Vector2::new(-along.y, along.x) * 1.0e-3,
        )
}

struct ClosedLoopChunk<'a, C> {
    poly: PolylineCurve<Point2>,
    wire: &'a BoundaryWire<Point3, C>,
    winding_u: i32,
    winding_v: i32,
    area: f64,
}

fn parameter_winding(
    poly: &PolylineCurve<Point2>,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> (i32, i32) {
    let (Some(first), Some(last)) = (poly.first().copied(), poly.last().copied()) else {
        return (0, 0);
    };
    let winding = |delta: f64, period: Option<f64>| match period {
        Some(period) if period > 0.0 => (delta / period).round() as i32,
        _ => 0,
    };
    (
        winding(last.x - first.x, period_u),
        winding(last.y - first.y, period_v),
    )
}

fn closed_loop_parameters<C, S>(
    surface: &S,
    wire: &Wire<Point3, C>,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> Option<PolylineCurve<Point2>>
where
    C: BoundedCurve<Point = Point3>,
    S: ParametricSurface3D<Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    const SAMPLES_PER_EDGE: usize = 32;
    let mut points: Vec<Point2> = Vec::new();
    let mut hint: Option<Point2> = None;
    for edge in wire.edge_iter() {
        let (t0, t1) = edge.with_curve(|curve| curve.range_tuple());
        let (start, end) = if edge.orientation() {
            (t0, t1)
        } else {
            (t1, t0)
        };
        let first_sample = usize::from(!points.is_empty());
        for index in first_sample..=SAMPLES_PER_EDGE {
            let parameter = start + (end - start) * index as f64 / SAMPLES_PER_EDGE as f64;
            let world = edge.with_curve(|curve| curve.evaluate(parameter));
            let hint_pair = hint.map(|point| (point.x, point.y));
            let raw: Point2 = surface
                .search_nearest_parameter(world, hint_pair, 100)?
                .into();
            let parameter = match hint {
                Some(previous) => shift_parameter_near(raw, previous, period_u, period_v),
                None => raw,
            };
            hint = Some(parameter);
            if points
                .last()
                .is_none_or(|previous| previous.distance(parameter) > 1.0e-12)
            {
                points.push(parameter);
            }
        }
    }
    (points.len() >= 2).then_some(PolylineCurve(points))
}

fn world_polyline<S>(poly: &PolylineCurve<Point2>, surface: &S) -> Vec<Point3>
where
    S: ParametricSurface3D<Point = Point3>,
{
    poly.iter()
        .map(|point| surface.evaluate(point.x, point.y))
        .collect()
}

fn point_to_polyline_distance(point: Point3, polyline: &[Point3]) -> f64 {
    if polyline.len() < 2 {
        return polyline
            .first()
            .map_or(f64::INFINITY, |first| first.distance(point));
    }
    polyline
        .windows(2)
        .map(|pair| {
            let along = pair[1] - pair[0];
            let t =
                ((point - pair[0]).dot(along) / along.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
            (pair[0] + along * t).distance(point)
        })
        .fold(f64::INFINITY, f64::min)
}

fn same_loop_geometry<S>(
    poly0: &PolylineCurve<Point2>,
    poly1: &PolylineCurve<Point2>,
    surface: &S,
    tolerance: f64,
) -> bool
where
    S: ParametricSurface3D<Point = Point3>,
{
    let points0 = world_polyline(poly0, surface);
    let points1 = world_polyline(poly1, surface);
    if points0.len() < 2 || points1.len() < 2 {
        return false;
    }
    let sample = |points: &[Point3]| -> Vec<Point3> {
        let n = points.len();
        if n <= 16 {
            points.to_vec()
        } else {
            (0..=16).map(|index| points[index * (n - 1) / 16]).collect()
        }
    };
    sample(&points0)
        .into_iter()
        .all(|point| point_to_polyline_distance(point, &points1) <= tolerance)
        && sample(&points1)
            .into_iter()
            .all(|point| point_to_polyline_distance(point, &points0) <= tolerance)
}

fn combined_status(statuses: impl IntoIterator<Item = ShapesOpStatus>) -> ShapesOpStatus {
    let mut result: Option<ShapesOpStatus> = None;
    for status in statuses {
        if status == ShapesOpStatus::Unknown {
            continue;
        }
        match result {
            None => result = Some(status),
            Some(known) if known != status => return ShapesOpStatus::Unknown,
            Some(_) => {}
        }
    }
    result.unwrap_or(ShapesOpStatus::Unknown)
}

fn closed_face_part<C, S>(
    face: &Face<Point3, C, S>,
    wires: Vec<Wire<Point3, C>>,
    status: ShapesOpStatus,
) -> Option<(Face<Point3, C, S>, ShapesOpStatus)>
where
    C: Clone,
    S: Clone,
{
    if wires
        .iter()
        .any(|wire| wire.is_empty() || !wire.is_closed() || !wire.is_simple())
    {
        return None;
    }
    let mut new_face = Face::new_unchecked(wires, face.surface());
    if !face.orientation() {
        new_face.invert();
    }
    Some((new_face, status))
}

/// Whether a winding boundary loop (`|w| == 1`) bounds a face region from
/// below along the non-periodic stacking axis (interior lies toward larger
/// stacking coordinates).
///
/// In a right-handed `(u, v)` chart, moving along `+u` has its left interior
/// toward `+v` (`winding_axis == 0 => lower iff w > 0`), whereas moving along
/// `+v` has its left interior toward `-u` (`winding_axis == 1 => lower iff w < 0`).
fn is_lower_winding_boundary(winding_axis: usize, winding: i32) -> bool {
    (winding_axis == 0) == (winding > 0)
}

/// Tests whether `query` lies on the lower-`stacking_axis` side of a periodic
/// loop `poly` that wraps once (`|winding| == 1`) around `winding_axis` with
/// period `period`.
///
/// Uses exact ray-crossing parity along `-stacking_axis` across periodic tiles
/// of `poly`, so oblique or notched winding loops are classified without
/// assuming constant stacking coordinates.
fn cylinder_below_winding_loop(
    poly: &PolylineCurve<Point2>,
    winding: i32,
    query: Point2,
    winding_axis: usize,
    stacking_axis: usize,
    period: f64,
) -> bool {
    let n = poly.len();
    if n < 2 || winding == 0 || !period.is_finite() || period <= 0.0 {
        return false;
    }
    let first = poly[0];
    let closed_last = {
        let mut pt = first;
        pt[winding_axis] = first[winding_axis] + f64::from(winding) * period;
        pt
    };
    let mut min_w = closed_last[winding_axis];
    let mut max_w = closed_last[winding_axis];
    for &p in poly.iter().take(n - 1) {
        min_w = min_w.min(p[winding_axis]);
        max_w = max_w.max(p[winding_axis]);
    }
    let qw = query[winding_axis];
    let qs = query[stacking_axis];
    let m_min = ((qw - max_w) / period).floor() as i32 - 1;
    let m_max = ((qw - min_w) / period).ceil() as i32 + 1;
    let mut crossings = 0usize;
    for m in m_min..=m_max {
        let shift = f64::from(m) * period;
        for index in 0..n - 1 {
            let a = poly[index];
            let b = if index + 1 == n - 1 {
                closed_last
            } else {
                poly[index + 1]
            };
            let aw = a[winding_axis] + shift;
            let bw = b[winding_axis] + shift;
            if (aw > qw) != (bw > qw) {
                let t = (qw - aw) / (bw - aw);
                let s_cross = a[stacking_axis] + t * (b[stacking_axis] - a[stacking_axis]);
                if s_cross < qs {
                    crossings += 1;
                }
            }
        }
    }
    crossings.is_multiple_of(2)
}

/// Divides a closed or periodic-complement face along intersection loops.
///
/// Contractible loops split the face into positive caps (with any nested
/// negative holes attached) and a complementary face carrying the remaining
/// negative holes. Non-contractible loops that wrap a periodic axis split the
/// face into polar caps and/or bands along the stacking axis, preserving
/// triple-intersection notches where an existing hole crossed the cut as well
/// as untouched contractible holes in each region.
fn divide_closed_face<C, S>(
    face: &Face<Point3, C, S>,
    loops: &Loops<Point3, C>,
    tol: f64,
) -> Option<Vec<FaceWithShapesOpStatus<C, S>>>
where
    C: BoundedCurve<Point = Point3> + ParameterDivision1D<Point = Point3> + ParameterBoundary2D<S>,
    S: Clone
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>
        + ParametricSurface3D,
{
    let surface = face.surface();
    let surface_ref = &surface;
    let period_u = surface_ref.period_u();
    let period_v = surface_ref.period_v();
    let chunks: Vec<ClosedLoopChunk<'_, C>> = loops
        .iter()
        .filter_map(|wire| {
            let poly = closed_loop_parameters(surface_ref, wire, period_u, period_v)?;
            let (winding_u, winding_v) = parameter_winding(&poly, period_u, period_v);
            Some(ClosedLoopChunk {
                area: poly.area(),
                poly,
                wire,
                winding_u,
                winding_v,
            })
        })
        .collect();
    if chunks.is_empty() {
        return Some(vec![(face.clone(), ShapesOpStatus::Unknown)]);
    }
    let scale_at = |at: Point2| {
        surface_ref
            .uder(at.x, at.y)
            .cross(surface_ref.vder(at.x, at.y))
            .magnitude()
    };
    let area_tolerance = (tol * 1.0e-3).max(TOLERANCE).powi(2);
    let negligible = |area: f64, at: Point2| (area * scale_at(at)).abs() < area_tolerance;
    let has_winding = chunks
        .iter()
        .any(|chunk| chunk.winding_u != 0 || chunk.winding_v != 0);
    if !has_winding {
        if chunks
            .iter()
            .any(|chunk| match (chunk.poly.first(), chunk.poly.last()) {
                (Some(&front), Some(&back)) => front.distance(back) > tol.max(TOLERANCE),
                _ => true,
            })
        {
            return None;
        }
        let mut positive: Vec<Vec<&ClosedLoopChunk<'_, C>>> = chunks
            .iter()
            .filter(|chunk| chunk.area > 0.0 && !negligible(chunk.area, chunk.poly.front()))
            .map(|chunk| vec![chunk])
            .collect();
        let negative: Vec<&ClosedLoopChunk<'_, C>> = chunks
            .iter()
            .filter(|chunk| chunk.area < 0.0 && !negligible(chunk.area, chunk.poly.front()))
            .collect();
        if positive.is_empty() && negative.is_empty() {
            return Some(vec![(face.clone(), ShapesOpStatus::Unknown)]);
        }
        let mut complement_holes: Vec<&ClosedLoopChunk<'_, C>> = Vec::new();
        for chunk in negative {
            let pt = beside(&chunk.poly);
            let containing: Vec<usize> = (0..positive.len())
                .filter(|&i| {
                    !positive[i].is_empty()
                        && include_periodic(&positive[i][0].poly, pt, period_u, period_v)
                })
                .collect();
            let is_inverse = |i: usize| negligible(positive[i][0].area + chunk.area, pt);
            let parent = containing
                .iter()
                .copied()
                .filter(|&i| !is_inverse(i))
                .min_by(|&a, &b| positive[a][0].area.total_cmp(&positive[b][0].area));
            match (parent, containing.first()) {
                (Some(i), _) => positive[i].push(chunk),
                (None, Some(&i)) => positive[i].clear(),
                (None, None) => complement_holes.push(chunk),
            }
        }
        let mut parts =
            Vec::with_capacity(positive.len() + usize::from(!complement_holes.is_empty()));
        for cap in positive.into_iter().filter(|cap| !cap.is_empty()) {
            let wires = cap.iter().map(|chunk| chunk.wire.deref().clone()).collect();
            let status = combined_status(cap.iter().map(|chunk| chunk.wire.status()));
            parts.push(closed_face_part(face, wires, status)?);
        }
        if !complement_holes.is_empty() {
            let wires = complement_holes
                .iter()
                .map(|chunk| chunk.wire.deref().clone())
                .collect();
            let status = combined_status(complement_holes.iter().map(|chunk| chunk.wire.status()));
            parts.push(closed_face_part(face, wires, status)?);
        }
        return Some(parts);
    }
    let any_u = chunks.iter().any(|chunk| chunk.winding_u != 0);
    let any_v = chunks.iter().any(|chunk| chunk.winding_v != 0);
    if any_u && any_v {
        return None;
    }
    let winding_axis = usize::from(any_v);
    let winding_of = |chunk: &ClosedLoopChunk<'_, C>| match winding_axis {
        0 => chunk.winding_u,
        _ => chunk.winding_v,
    };
    let winding_period = if winding_axis == 0 {
        period_u
    } else {
        period_v
    }?;
    let stacking_axis = 1 - winding_axis;
    let stacking_period = if stacking_axis == 0 {
        period_u
    } else {
        period_v
    };
    let mean_stack = |poly: &PolylineCurve<Point2>| -> f64 {
        poly.iter().map(|point| point[stacking_axis]).sum::<f64>() / poly.len().max(1) as f64
    };
    if stacking_period.is_none() {
        // INVARIANT (WHY): A plane cutting a periodic 1-face complement sphere
        // across existing sphere-sphere hole loops splits each hole at the
        // triple-intersection vertices into two distinct winding loops (north
        // and south notched boundaries) that do not share identical 3D
        // geometry, optionally alongside untouched contractible holes. Pair
        // winding regions by exact chart orientation (`lowers`/`uppers`) and
        // assign contractible holes by cylinder-side parity instead of
        // requiring `same_loop_geometry`. Guarded by
        // `sphere_chain_halfcut_generalized_3axis`.
        let mut lowers: Vec<(f64, usize)> = Vec::new();
        let mut uppers: Vec<(f64, usize)> = Vec::new();
        let mut positive_caps: Vec<Vec<usize>> = Vec::new();
        let mut negative_holes: Vec<usize> = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            let w = winding_of(chunk);
            if w != 0 {
                if w.abs() != 1 {
                    return None;
                }
                let level = mean_stack(&chunk.poly);
                if is_lower_winding_boundary(winding_axis, w) {
                    lowers.push((level, index));
                } else {
                    uppers.push((level, index));
                }
            } else {
                match (chunk.poly.first(), chunk.poly.last()) {
                    (Some(&front), Some(&back)) if front.distance(back) <= tol.max(TOLERANCE) => {}
                    _ => return None,
                }
                if negligible(chunk.area, chunk.poly.front()) {
                    continue;
                }
                if chunk.area > 0.0 {
                    positive_caps.push(vec![index]);
                } else {
                    negative_holes.push(index);
                }
            }
        }
        if lowers.len() != uppers.len() || lowers.is_empty() {
            return None;
        }
        lowers.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
        uppers.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
        let scale = world_polyline(&chunks[uppers[0].1].poly, surface_ref)
            .first()
            .map_or(1.0, |point| 1.0 + point.to_vec().magnitude());
        let geometry_tolerance = (tol * 1.0e-2).max(TOLERANCE * 100.0) * scale.max(1.0);
        struct WindingRegion {
            lower: Option<usize>,
            upper: Option<usize>,
            wires: Vec<usize>,
        }
        let count = uppers.len();
        let mut regions: Vec<WindingRegion> = Vec::with_capacity(count + 1);
        regions.push(WindingRegion {
            lower: None,
            upper: Some(uppers[0].1),
            wires: vec![uppers[0].1],
        });
        for k in 0..count.saturating_sub(1) {
            let lower_idx = lowers[k].1;
            let upper_idx = uppers[k + 1].1;
            if same_loop_geometry(
                &chunks[lower_idx].poly,
                &chunks[upper_idx].poly,
                surface_ref,
                geometry_tolerance,
            ) {
                continue;
            }
            regions.push(WindingRegion {
                lower: Some(lower_idx),
                upper: Some(upper_idx),
                wires: vec![lower_idx, upper_idx],
            });
        }
        regions.push(WindingRegion {
            lower: Some(lowers[count - 1].1),
            upper: None,
            wires: vec![lowers[count - 1].1],
        });
        for hole_idx in negative_holes {
            let hole = &chunks[hole_idx];
            let pt = beside(&hole.poly);
            let containing: Vec<usize> = (0..positive_caps.len())
                .filter(|&i| {
                    !positive_caps[i].is_empty()
                        && include_periodic(
                            &chunks[positive_caps[i][0]].poly,
                            pt,
                            period_u,
                            period_v,
                        )
                })
                .collect();
            let is_inverse =
                |i: usize| negligible(chunks[positive_caps[i][0]].area + hole.area, pt);
            let parent_cap = containing
                .iter()
                .copied()
                .filter(|&i| !is_inverse(i))
                .min_by(|&a, &b| {
                    chunks[positive_caps[a][0]]
                        .area
                        .total_cmp(&chunks[positive_caps[b][0]].area)
                });
            match (parent_cap, containing.first()) {
                (Some(i), _) => positive_caps[i].push(hole_idx),
                (None, Some(&i)) => positive_caps[i].clear(),
                (None, None) => {
                    let target = regions.iter_mut().find(|region| {
                        let below_upper = region.upper.is_none_or(|idx| {
                            cylinder_below_winding_loop(
                                &chunks[idx].poly,
                                winding_of(&chunks[idx]),
                                pt,
                                winding_axis,
                                stacking_axis,
                                winding_period,
                            )
                        });
                        let above_lower = region.lower.is_none_or(|idx| {
                            !cylinder_below_winding_loop(
                                &chunks[idx].poly,
                                winding_of(&chunks[idx]),
                                pt,
                                winding_axis,
                                stacking_axis,
                                winding_period,
                            )
                        });
                        below_upper && above_lower
                    });
                    target?.wires.push(hole_idx);
                }
            }
        }
        let mut parts: Vec<FaceWithShapesOpStatus<C, S>> =
            Vec::with_capacity(regions.len() + positive_caps.len());
        for region in regions {
            let wires = region
                .wires
                .iter()
                .map(|&idx| chunks[idx].wire.deref().clone())
                .collect();
            let status = combined_status(region.wires.iter().map(|&idx| chunks[idx].wire.status()));
            parts.push(closed_face_part(face, wires, status)?);
        }
        for cap in positive_caps.into_iter().filter(|cap| !cap.is_empty()) {
            let wires = cap
                .iter()
                .map(|&idx| chunks[idx].wire.deref().clone())
                .collect();
            let status = combined_status(cap.iter().map(|&idx| chunks[idx].wire.status()));
            parts.push(closed_face_part(face, wires, status)?);
        }
        return Some(parts);
    }
    if chunks
        .iter()
        .any(|chunk| chunk.winding_u == 0 && chunk.winding_v == 0)
    {
        return None;
    }
    if chunks.iter().any(|chunk| winding_of(chunk).abs() != 1) {
        return None;
    }
    let positive: Vec<usize> = (0..chunks.len())
        .filter(|&index| winding_of(&chunks[index]) > 0)
        .collect();
    let negative: Vec<usize> = (0..chunks.len())
        .filter(|&index| winding_of(&chunks[index]) < 0)
        .collect();
    if positive.len() != negative.len() {
        return None;
    }
    let scale = world_polyline(&chunks[0].poly, surface_ref)
        .first()
        .map_or(1.0, |point| 1.0 + point.to_vec().magnitude());
    let geometry_tolerance = (tol * 1.0e-2).max(TOLERANCE * 100.0) * scale.max(1.0);
    let mut used = vec![false; chunks.len()];
    let mut bands: Vec<(f64, usize, usize)> = Vec::with_capacity(positive.len());
    for &positive_index in &positive {
        let negative_index = negative.iter().copied().find(|&candidate| {
            !used[candidate]
                && same_loop_geometry(
                    &chunks[positive_index].poly,
                    &chunks[candidate].poly,
                    surface_ref,
                    geometry_tolerance,
                )
        });
        let negative_index = negative_index?;
        used[positive_index] = true;
        used[negative_index] = true;
        let average = mean_stack(&chunks[positive_index].poly);
        let level = match stacking_period {
            Some(period) if period > 0.0 => average.rem_euclid(period),
            _ => average,
        };
        bands.push((level, positive_index, negative_index));
    }
    if used.iter().any(|used| !used) {
        return None;
    }
    bands.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
    if bands
        .windows(2)
        .any(|pair| (pair[1].0 - pair[0].0).abs() <= TOLERANCE)
    {
        return None;
    }
    let wire_of = |index: usize| chunks[index].wire.deref().clone();
    let status_of = |index: usize| chunks[index].wire.status();
    let mut parts = Vec::new();
    let count = bands.len();
    for index in 0..count {
        let next = (index + 1) % count;
        let (_, positive_index, _) = bands[index];
        let (_, _, negative_index) = bands[next];
        let wires = vec![wire_of(positive_index), wire_of(negative_index)];
        let status = combined_status([status_of(positive_index), status_of(negative_index)]);
        parts.push(closed_face_part(face, wires, status)?);
    }
    Some(parts)
}

#[derive(Clone, Debug)]
struct WireChunk<'a, C> {
    poly: PolylineCurve<Point2>,
    wire: &'a BoundaryWire<Point3, C>,
}

type RawLoopChunk<'a, C> = (PolylineCurve<Point2>, &'a BoundaryWire<Point3, C>, i32, i32);

type FaceWithShapesOpStatus<C, S> = (Face<Point3, C, S>, ShapesOpStatus);
fn divide_one_face<C, S>(
    face: &Face<Point3, C, S>,
    loops: &Loops<Point3, C>,
    tol: f64,
) -> Option<Vec<FaceWithShapesOpStatus<C, S>>>
where
    C: BoundedCurve<Point = Point3> + ParameterDivision1D<Point = Point3> + ParameterBoundary2D<S>,
    S: Clone
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>
        + ParametricSurface3D,
{
    let (mut pre_faces, mut negative_wires) = (Vec::new(), Vec::new());
    let mut map = HashMap::default();
    let surface = face.surface();
    let surface_ref = &surface;
    if face.edge_iter().next().is_none() {
        return divide_closed_face(face, loops, tol);
    }
    let (period_u, period_v) = (surface_ref.period_u(), surface_ref.period_v());
    let periodic = period_u.is_some() || period_v.is_some();
    let is_complement_face = periodic
        && !face.absolute_boundaries().is_empty()
        && face.absolute_boundaries().iter().all(|wire| {
            closed_loop_parameters(surface_ref, wire, period_u, period_v).is_some_and(|poly| {
                let (winding_u, winding_v) = parameter_winding(&poly, period_u, period_v);
                winding_u == 0 && winding_v == 0 && poly.area() < 0.0
            })
        });
    let scale = |at: Point2| {
        surface
            .uder(at.x, at.y)
            .cross(surface.vder(at.x, at.y))
            .magnitude()
    };
    let area_tolerance = (tol * 1.0e-3).max(TOLERANCE).powi(2);
    let negligible = |area: f64, at: Point2| (area * scale(at)).abs() < area_tolerance;
    if is_complement_face {
        return divide_closed_face(face, loops, tol);
    }
    let mut raw_chunks: Vec<RawLoopChunk<'_, C>> = Vec::with_capacity(loops.len());
    loops.iter().try_for_each(|wire| {
        let poly = if periodic {
            closed_loop_parameters(surface_ref, wire, period_u, period_v)
                .or_else(|| create_parameter_boundary(surface_ref, wire, &mut map, tol))?
        } else {
            create_parameter_boundary(surface_ref, wire, &mut map, tol)?
        };
        let (wu, wv) = if periodic {
            parameter_winding(&poly, period_u, period_v)
        } else {
            (0, 0)
        };
        raw_chunks.push((poly, wire, wu, wv));
        Some(())
    })?;
    if periodic && raw_chunks.iter().any(|(_, _, wu, wv)| *wu != 0 || *wv != 0) {
        return divide_periodic_band_face(face, raw_chunks, period_u, period_v, area_tolerance);
    }
    for (poly, wire, _, _) in raw_chunks {
        let area = poly.area();
        if negligible(area, poly.front()) {
            continue;
        }
        match area > 0.0 {
            true => pre_faces.push(vec![WireChunk { poly, wire }]),
            false => negative_wires.push(WireChunk { poly, wire }),
        }
    }
    let (period_u, period_v) = (surface_ref.period_u(), surface_ref.period_v());
    negative_wires.into_iter().try_for_each(|chunk| {
        let pt = beside(&chunk.poly);
        let chunk_area = chunk.poly.area();
        let containing: Vec<usize> = (0..pre_faces.len())
            .filter(|&i| {
                !pre_faces[i].is_empty()
                    && include_periodic(&pre_faces[i][0].poly, pt, period_u, period_v)
            })
            .collect();
        let is_inverse = |i: usize| negligible(pre_faces[i][0].poly.area() + chunk_area, pt);
        let parent = containing
            .iter()
            .copied()
            .filter(|&i| !is_inverse(i))
            .min_by(|&a, &b| {
                pre_faces[a][0]
                    .poly
                    .area()
                    .total_cmp(&pre_faces[b][0].poly.area())
            });
        match (parent, containing.first()) {
            (Some(i), _) => pre_faces[i].push(chunk),
            // If the sum of areas is zero, the face is canceled.
            // This happens when an intersection loop exactly matches the face boundary.
            (None, Some(&i)) => pre_faces[i].clear(),
            (None, None) => {}
        }
        Some(())
    })?;
    let vec: Vec<_> = pre_faces
        .into_iter()
        .filter(|pre_face| !pre_face.is_empty())
        .map(|pre_face| {
            let op = pre_face
                .iter()
                .find(|chunk| chunk.wire.status() != ShapesOpStatus::Unknown);
            let status = match op {
                Some(chunk) => chunk.wire.status(),
                None => ShapesOpStatus::Unknown,
            };
            let wires: Vec<Wire<Point3, C>> = pre_face
                .into_iter()
                .map(|chunk| chunk.wire.deref().clone())
                .collect();
            if wires
                .iter()
                .any(|wire| wire.is_empty() || !wire.is_closed() || !wire.is_simple())
            {
                return None;
            }
            // Distinct loops may meet at an isolated singular vertex while each
            // individual loop stays simple; `Face::try_new` rejects that even
            // though the downstream sew/singular-vertex split restores manifold
            // topology.
            let mut new_face = Face::new_unchecked(wires, surface_ref.clone());
            if !face.orientation() {
                new_face.invert();
            }
            Some((new_face, status))
        })
        .collect::<Option<Vec<_>>>()?;
    Some(vec)
}

/// Divides a periodic face (such as a cylinder or cone band) that has at least
/// one winding boundary loop, optionally together with contractible hole/cap
/// loops cut into the band interior.
fn divide_periodic_band_face<C, S>(
    face: &Face<Point3, C, S>,
    raw_chunks: Vec<RawLoopChunk<'_, C>>,
    period_u: Option<f64>,
    period_v: Option<f64>,
    area_tolerance: f64,
) -> Option<Vec<FaceWithShapesOpStatus<C, S>>>
where
    C: Clone,
    S: Clone + ParametricSurface3D,
{
    let surface = face.surface();
    let any_u = raw_chunks.iter().any(|(_, _, wu, _)| *wu != 0);
    let any_v = raw_chunks.iter().any(|(_, _, _, wv)| *wv != 0);
    if any_u && any_v {
        return None;
    }
    let winding_axis = usize::from(any_v);
    let stacking_axis = 1 - winding_axis;
    let stacking_period = if stacking_axis == 0 {
        period_u
    } else {
        period_v
    };
    if stacking_period.is_some() {
        return None;
    }
    let mean_stack = |poly: &PolylineCurve<Point2>| -> f64 {
        let n = poly.len().max(1) as f64;
        poly.iter().map(|p| p[stacking_axis]).sum::<f64>() / n
    };
    let scale = |at: Point2| {
        surface
            .uder(at.x, at.y)
            .cross(surface.vder(at.x, at.y))
            .magnitude()
    };
    let negligible = |area: f64, at: Point2| (area * scale(at)).abs() < area_tolerance;

    // Determine which winding sign sits at the lower stacking coordinate:
    // on a standard `(u, v)` chart, `winding_axis == 0` has `+1` at lower `v`
    // and `winding_axis == 1` has `-1` at lower `u`, but an inverted processor
    // can flip the sign. Detect it directly from the extrema when unambiguous.
    let mut pos_w: Vec<(f64, PolylineCurve<Point2>, &BoundaryWire<Point3, C>)> = Vec::new();
    let mut neg_w: Vec<(f64, PolylineCurve<Point2>, &BoundaryWire<Point3, C>)> = Vec::new();
    let mut positive_caps: Vec<Vec<WireChunk<'_, C>>> = Vec::new();
    let mut negative_holes: Vec<WireChunk<'_, C>> = Vec::new();

    for (poly, wire, wu, wv) in raw_chunks {
        let w = if winding_axis == 0 { wu } else { wv };
        if w != 0 {
            if w.abs() != 1 {
                return None;
            }
            let level = mean_stack(&poly);
            if w > 0 {
                pos_w.push((level, poly, wire));
            } else {
                neg_w.push((level, poly, wire));
            }
        } else {
            let area = poly.area();
            if negligible(area, poly.front()) {
                continue;
            }
            if area > 0.0 {
                positive_caps.push(vec![WireChunk { poly, wire }]);
            } else {
                negative_holes.push(WireChunk { poly, wire });
            }
        }
    }

    pos_w.sort_by(|a, b| a.0.total_cmp(&b.0));
    neg_w.sort_by(|a, b| a.0.total_cmp(&b.0));

    struct Band<'a, C> {
        low: f64,
        high: f64,
        wires: Vec<&'a BoundaryWire<Point3, C>>,
    }
    let level_tol = TOLERANCE;
    let mut bands: Vec<Band<'_, C>> = Vec::with_capacity(pos_w.len().max(neg_w.len()));

    // INVARIANT (WHY): A pole-bounded periodic face (such as a spherical cap
    // produced by splitting a sphere with a slab in `acid-6` / multi-component
    // Booleans) carries one unpaired wrapping boundary whose opposite side
    // closes at the carrier pole, so `|pos_w.len() - neg_w.len()| == 1` when
    // cut again. Peel the extreme wire facing the pole into a 1-wire polar-cap
    // region and pair the remaining equal-count wrapping loops into bands.
    // Guarded by
    // `stage3a_boolean_deep_cuts::multi_component_sphere_cut_preserves_all_solids`.
    let winding_diff = pos_w.len() as isize - neg_w.len() as isize;
    if winding_diff.abs() > 1 || (pos_w.is_empty() && neg_w.is_empty()) {
        return None;
    }
    if winding_diff != 0 {
        let unpaired_is_pos = winding_diff > 0;
        let faces_upper = (winding_axis == 0) == unpaired_is_pos;
        let polar = if unpaired_is_pos {
            if faces_upper {
                pos_w.pop()
            } else {
                Some(pos_w.remove(0))
            }
        } else if faces_upper {
            neg_w.pop()
        } else {
            Some(neg_w.remove(0))
        };
        let (polar_level, _, polar_wire) = polar?;
        let (low, high) = if faces_upper {
            (polar_level, f64::INFINITY)
        } else {
            (f64::NEG_INFINITY, polar_level)
        };
        bands.push(Band {
            low,
            high,
            wires: vec![polar_wire],
        });
    }

    if !pos_w.is_empty() {
        let (lowers, uppers) = if pos_w[0].0 <= neg_w[0].0 {
            (pos_w, neg_w)
        } else {
            (neg_w, pos_w)
        };
        for ((low_level, _, low_wire), (high_level, _, high_wire)) in lowers.into_iter().zip(uppers)
        {
            if high_level < low_level - level_tol {
                return None;
            }
            if high_level - low_level <= level_tol {
                // Degenerate zero-height band (e.g. intersection coincident with boundary).
                continue;
            }
            bands.push(Band {
                low: low_level,
                high: high_level,
                wires: vec![low_wire, high_wire],
            });
        }
    }

    // Assign each contractible negative hole either to the smallest containing
    // positive cap (if nested inside a cap) or to the band spanning its stacking coordinate.
    for hole in negative_holes {
        let pt = beside(&hole.poly);
        let hole_area = hole.poly.area();
        let containing: Vec<usize> = (0..positive_caps.len())
            .filter(|&i| {
                !positive_caps[i].is_empty()
                    && include_periodic(&positive_caps[i][0].poly, pt, period_u, period_v)
            })
            .collect();
        let is_inverse = |i: usize| negligible(positive_caps[i][0].poly.area() + hole_area, pt);
        let parent_cap = containing
            .iter()
            .copied()
            .filter(|&i| !is_inverse(i))
            .min_by(|&a, &b| {
                positive_caps[a][0]
                    .poly
                    .area()
                    .total_cmp(&positive_caps[b][0].poly.area())
            });
        match (parent_cap, containing.first()) {
            (Some(i), _) => positive_caps[i].push(hole),
            (None, Some(&i)) => positive_caps[i].clear(),
            (None, None) => {
                let s = mean_stack(&hole.poly);
                if let Some(band) = bands
                    .iter_mut()
                    .find(|band| s >= band.low - level_tol && s <= band.high + level_tol)
                {
                    band.wires.push(hole.wire);
                }
            }
        }
    }

    let mut parts: Vec<FaceWithShapesOpStatus<C, S>> =
        Vec::with_capacity(bands.len() + positive_caps.len());
    for band in bands {
        let status = combined_status(band.wires.iter().map(|w| w.status()));
        let wires: Vec<Wire<Point3, C>> =
            band.wires.into_iter().map(|w| w.deref().clone()).collect();
        parts.push(closed_face_part(face, wires, status)?);
    }
    for cap in positive_caps.into_iter().filter(|cap| !cap.is_empty()) {
        let status = combined_status(cap.iter().map(|chunk| chunk.wire.status()));
        let wires: Vec<Wire<Point3, C>> = cap
            .into_iter()
            .map(|chunk| chunk.wire.deref().clone())
            .collect();
        parts.push(closed_face_part(face, wires, status)?);
    }
    Some(parts)
}

pub(super) fn divide_faces<C, S>(
    shell: &Shell<Point3, C, S>,
    loops_store: &LoopsStore<Point3, C>,
    tol: f64,
    force_division: bool,
) -> Option<FacesClassification<Point3, C, S>>
where
    C: BoundedCurve<Point = Point3>
        + ParameterDivision1D<Point = Point3>
        + ParameterBoundary2D<S>
        + Send
        + Sync,
    S: Clone
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>
        + ParametricSurface3D
        + Send
        + Sync,
{
    let mut res = FacesClassification::<Point3, C, S>::default();
    let divide = |(face, loops): (&Face<Point3, C, S>, &Loops<Point3, C>)| -> Option<Vec<FaceWithShapesOpStatus<C, S>>> {
        let only_original_boundary = {
            let original: Vec<_> = face.edge_iter().map(|edge| edge.id()).collect();
            loops
                .iter()
                .flat_map(|wire| wire.edge_iter())
                .all(|edge| original.iter().any(|original| *original == edge.id()))
        };
        if (!force_division
            && loops
                .iter()
                .all(|wire| wire.status() == ShapesOpStatus::Unknown))
            || (force_division && only_original_boundary)
        {
            // INVARIANT (WHY): When a neighboring face splits a shared
            // boundary edge via `swap_edge_into_wire`, an untouched face whose
            // loops still carry `Unknown` status must inherit the split wires
            // instead of returning stale `face.clone()`, preventing open
            // T-junctions on adjacent caps (e.g. `acid-10` coplanar cylinder
            // caps). Guarded by
            // `stage3a_boolean_deep_cuts::micro_penetration_union_general`.
            if !only_original_boundary
                && loops.len() == face.absolute_boundaries().len()
                && loops
                    .iter()
                    .all(|wire| !wire.is_empty() && wire.is_closed() && wire.is_simple())
            {
                let wires: Vec<Wire<Point3, C>> =
                    loops.iter().map(|wire| wire.deref().clone()).collect();
                let mut rebuilt = Face::new_unchecked(wires, face.surface());
                if !face.orientation() {
                    rebuilt.invert();
                }
                Some(vec![(rebuilt, ShapesOpStatus::Unknown)])
            } else {
                Some(vec![(face.clone(), ShapesOpStatus::Unknown)])
            }
        } else {
            match divide_one_face(face, loops, tol) {
                Some(divided) if !divided.is_empty() => Some(divided),
                // A force-division retry is a geometric classification pass:
                // dropping a whole face because its parameter-domain split
                // produced no positive loop (for example a revolved sphere
                // face bordering a degenerate pole) would silently open the
                // output shell. Keep such a face whole for the winding vote.
                Some(_) | None if force_division => {
                    Some(vec![(face.clone(), ShapesOpStatus::Unknown)])
                }
                Some(_) => None,
                None => None,
            }
        }
    };
    let pairs: Vec<_> = shell.iter().zip(loops_store.iter()).collect();
    #[cfg(not(target_arch = "wasm32"))]
    let divided: Vec<_> = {
        use rayon::prelude::*;
        pairs
            .into_par_iter()
            .map(|(face, loops)| {
                let original_id = face.id();
                divide((face, loops)).map(|parts| (original_id, parts))
            })
            .collect::<Option<Vec<_>>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let divided: Vec<_> = pairs
        .into_iter()
        .map(|(face, loops)| {
            let original_id = face.id();
            divide((face, loops)).map(|parts| (original_id, parts))
        })
        .collect::<Option<Vec<_>>>()?;
    divided.into_iter().for_each(|(original_id, parts)| {
        let single_rebuilt = parts.len() == 1;
        for (face, status) in parts {
            if single_rebuilt {
                res.push_rebuilt(face, original_id, status);
            } else {
                res.push(face, status);
            }
        }
    });
    Some(res)
}
