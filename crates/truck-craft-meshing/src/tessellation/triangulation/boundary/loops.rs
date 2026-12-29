//! `PolyBoundary`: assembling projected pieces into closed, consistently
//! wound parameter-space loops, testing point inclusion, cutting isoparametric
//! curves, and feeding the constrained Delaunay triangulation.
//!
//! Split out of the module file so the source stays readable; the module path
//! is unchanged.

use super::*;
use mesh::spade_round;
use std::mem;

const ISOPARAM_BOUNDARY_SEARCH_ITERATIONS: usize = 32;

#[derive(Debug, Clone)]
pub(in crate::tessellation::triangulation) struct PolyBoundary {
    pub(in crate::tessellation::triangulation) loops: Vec<Vec<SurfacePoint>>,
    /// UV-space axis-aligned bounding box for cheap rejection in `include()`.
    pub(in crate::tessellation::triangulation) uv_min: Point2,
    pub(in crate::tessellation::triangulation) uv_max: Point2,
}

impl Default for PolyBoundary {
    fn default() -> Self {
        Self {
            loops: Vec::new(),
            uv_min: Point2::new(f64::INFINITY, f64::INFINITY),
            uv_max: Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }
}

fn loop_signed_area(curve: &[SurfacePoint]) -> f64 {
    curve
        .iter()
        .circular_tuple_windows()
        .fold(0.0, |sum, (p, q)| sum + (q.x + p.x) * (q.y - p.y))
}

fn loop_orientation(curve: &[SurfacePoint]) -> bool {
    loop_signed_area(curve) > 0.0
}

fn normalize_closed_loop_winding(closed: &mut [Vec<SurfacePoint>]) {
    let outer_index = closed
        .iter()
        .enumerate()
        .max_by(|(_, lhs), (_, rhs)| {
            loop_signed_area(lhs)
                .abs()
                .total_cmp(&loop_signed_area(rhs).abs())
        })
        .map(|(index, _)| index);
    if let Some(outer_index) = outer_index {
        closed.iter_mut().enumerate().for_each(|(index, curve)| {
            let should_be_positive = index == outer_index;
            if loop_orientation(curve) != should_be_positive {
                curve.reverse();
            }
        });
    }
}

fn open_pair_connector_score(
    p0: SurfacePoint,
    p1: SurfacePoint,
    q0: SurfacePoint,
    q1: SurfacePoint,
) -> f64 {
    let p1q0 = p1.uv - q0.uv;
    let q1p0 = q1.uv - p0.uv;
    p1q0.x * p1q0.x + p1q0.y * p1q0.y + q1p0.x * q1p0.x + q1p0.y * q1p0.y
}

pub(in crate::tessellation::triangulation) fn boundary_segment_parameter(
    point: Point2,
    front: Point2,
    back: Point2,
) -> Option<f64> {
    let segment = back - front;
    let denom = segment.dot(segment);
    if denom.so_small() {
        None
    } else {
        let offset = point - front;
        let parameter = offset.dot(segment) / denom;
        let projected = front + segment * parameter;
        (parameter > 0.0 && parameter < 1.0 && projected.distance(point) <= 1.0e-9)
            .then_some(parameter)
    }
}

fn push_isoparam_uv(curve: &mut Vec<Point2>, uv: Point2) {
    if curve.last().is_none_or(|previous| !previous.near(&uv)) {
        curve.push(uv);
    }
}

fn push_finished_isoparam_curve(curves: &mut Vec<Vec<Point2>>, curve: &mut Vec<Point2>) {
    if curve.len() >= 2 {
        curves.push(mem::take(curve));
    } else {
        curve.clear();
    }
}

fn add_direct_cdt_constraint(
    triangulation: &mut Cdt,
    added_constraints: &mut usize,
    skipped_constraints: &mut usize,
    front: FixedVertexHandle,
    back: FixedVertexHandle,
) -> bool {
    if front == back || !triangulation.can_add_constraint(front, back) {
        *skipped_constraints += 1;
        false
    } else {
        let constraints = triangulation.add_constraint_and_split(front, back, |point| point);
        if constraints.is_empty() {
            *skipped_constraints += 1;
            false
        } else {
            *added_constraints += constraints.len();
            true
        }
    }
}

impl PolyBoundary {
    pub(in crate::tessellation::triangulation) fn new(
        pieces: Vec<PolyBoundaryPiece>,
        surface: &impl PreMeshableSurface,
        tolerance: f64,
    ) -> Self {
        let (mut closed, mut open) = (Vec::new(), Vec::new());
        pieces.into_iter().for_each(|PolyBoundaryPiece(mut vec)| {
            compact_periodic_closed_loop(&mut vec, surface);
            if let Some((axis, period)) = periodic_axis_full_span(&vec, surface) {
                open.push(open_periodic_closed_loop(vec, surface, axis, period));
            } else {
                match vec[0].uv.distance(vec[vec.len() - 1].uv) < 1.0e-3 {
                    true => {
                        vec.pop();
                        closed.push(vec)
                    }
                    false => open.push(vec),
                }
            }
        });
        open.retain(|curve| curve.len() >= 2);
        closed.retain(|curve| curve.len() >= 2);
        let mut point_cache = HashMap::<UvKey, Point3>::default();
        match open.len() {
            1 => {
                // SAFETY: open.len() == 1 was matched above.
                let mut curve = open.pop().unwrap();
                if let Some((axis, _)) = periodic_open_axis_full_span(&curve, surface)
                    && let Some(singular_curve) = close_open_periodic_curve_to_singular(
                        curve.clone(),
                        surface,
                        axis,
                        tolerance,
                        &mut point_cache,
                    )
                {
                    closed.push(singular_curve);
                } else if let (Some((u0, u1)), Some((v0, v1))) = surface.try_range_tuple() {
                    let p = curve[0];
                    let q = curve[curve.len() - 1];
                    if p.x < q.x - TOLERANCE {
                        normalize_range(&mut curve, 0, (u0, u1));
                        let p = curve[0];
                        let q = curve[curve.len() - 1];
                        let x = surface_point_with_cache(
                            surface,
                            Point2::new(u0, v1),
                            &mut point_cache,
                        );
                        let y = surface_point_with_cache(
                            surface,
                            Point2::new(u1, v1),
                            &mut point_cache,
                        );
                        let vec0 = polyline_on_surface(surface, q, y, tolerance, &mut point_cache);
                        let vec1 = polyline_on_surface(surface, y, x, tolerance, &mut point_cache);
                        let vec2 = polyline_on_surface(surface, x, p, tolerance, &mut point_cache);
                        closed.push(connect_edges([vec0, vec1, vec2, curve]));
                    } else if q.x < p.x - TOLERANCE {
                        normalize_range(&mut curve, 0, (u0, u1));
                        let p = curve[0];
                        let q = curve[curve.len() - 1];
                        let x = surface_point_with_cache(
                            surface,
                            Point2::new(u1, v0),
                            &mut point_cache,
                        );
                        let y = surface_point_with_cache(
                            surface,
                            Point2::new(u0, v0),
                            &mut point_cache,
                        );
                        let vec0 = polyline_on_surface(surface, q, y, tolerance, &mut point_cache);
                        let vec1 = polyline_on_surface(surface, y, x, tolerance, &mut point_cache);
                        let vec2 = polyline_on_surface(surface, x, p, tolerance, &mut point_cache);
                        closed.push(connect_edges([vec0, vec1, vec2, curve]));
                    } else if p.y < q.y - TOLERANCE {
                        normalize_range(&mut curve, 1, (v0, v1));
                        let p = curve[0];
                        let q = curve[curve.len() - 1];
                        let x = surface_point_with_cache(
                            surface,
                            Point2::new(u0, v0),
                            &mut point_cache,
                        );
                        let y = surface_point_with_cache(
                            surface,
                            Point2::new(u0, v1),
                            &mut point_cache,
                        );
                        let vec0 = polyline_on_surface(surface, q, y, tolerance, &mut point_cache);
                        let vec1 = polyline_on_surface(surface, y, x, tolerance, &mut point_cache);
                        let vec2 = polyline_on_surface(surface, x, p, tolerance, &mut point_cache);
                        closed.push(connect_edges([vec0, vec1, vec2, curve]));
                    } else if q.y < p.y - TOLERANCE {
                        normalize_range(&mut curve, 1, (v0, v1));
                        let p = curve[0];
                        let q = curve[curve.len() - 1];
                        let x = surface_point_with_cache(
                            surface,
                            Point2::new(u1, v1),
                            &mut point_cache,
                        );
                        let y = surface_point_with_cache(
                            surface,
                            Point2::new(u1, v0),
                            &mut point_cache,
                        );
                        let vec0 = polyline_on_surface(surface, q, y, tolerance, &mut point_cache);
                        let vec1 = polyline_on_surface(surface, y, x, tolerance, &mut point_cache);
                        let vec2 = polyline_on_surface(surface, x, p, tolerance, &mut point_cache);
                        closed.push(connect_edges([vec0, vec1, vec2, curve]));
                    }
                }
            }
            2 => {
                // SAFETY: open.len() == 2 was matched above.
                let mut curve1 = open.pop().unwrap();
                let mut curve0 = open.pop().unwrap();
                fn end_pts<T: Copy>(vec: &[T]) -> (T, T) {
                    (vec[0], vec[vec.len() - 1])
                }
                let full_period_pair_aligned =
                    align_full_period_open_pair(&mut curve0, &mut curve1, surface);
                let ((p0, p1), (q0, q1)) = (end_pts(&curve0), end_pts(&curve1));
                if !full_period_pair_aligned && !p0.x.near(&p1.x) && !q0.x.near(&q1.x) {
                    if let Some(period) = surface.period_u() {
                        align_periodic_open_pair(&curve0, &mut curve1, 0, period);
                    } else if let (Some(urange), _) = surface.try_range_tuple() {
                        normalize_range(&mut curve0, 0, urange);
                        normalize_range(&mut curve1, 0, urange);
                    }
                } else if !full_period_pair_aligned && !p0.y.near(&p1.y) && !q0.y.near(&q1.y) {
                    if let Some(period) = surface.period_v() {
                        align_periodic_open_pair(&curve0, &mut curve1, 1, period);
                    } else if let (_, Some(vrange)) = surface.try_range_tuple() {
                        normalize_range(&mut curve0, 1, vrange);
                        normalize_range(&mut curve1, 1, vrange);
                    }
                }
                let ((p0, p1), (q0, q1)) = (end_pts(&curve0), end_pts(&curve1));
                let current_score = open_pair_connector_score(p0, p1, q0, q1);
                let reversed_score = open_pair_connector_score(p0, p1, q1, q0);
                if reversed_score + TOLERANCE < current_score {
                    curve1.reverse();
                }
                let ((p0, p1), (q0, q1)) = (end_pts(&curve0), end_pts(&curve1));
                let vec0 = polyline_on_surface(surface, p1, q0, tolerance, &mut point_cache);
                let vec1 = polyline_on_surface(surface, q1, p0, tolerance, &mut point_cache);
                closed.push(connect_edges([curve0, vec0, curve1, vec1]));
            }
            _ => {}
        }
        let complement_domain = open.is_empty()
            && surface.supports_periodic_complement_boundary()
            && (surface.period_u().is_some() || surface.period_v().is_some())
            && !closed.is_empty()
            && closed.iter().all(|curve| !loop_orientation(curve));
        if closed.len() == 1 && !loop_orientation(&closed[0]) && !complement_domain {
            closed[0].reverse();
        }
        let (mut urange, mut vrange) = surface.try_range_tuple();
        if complement_domain {
            for axis in 0..2 {
                let (period, range) = if axis == 0 {
                    (surface.period_u(), &mut urange)
                } else {
                    (surface.period_v(), &mut vrange)
                };
                let Some(period) = period.filter(|period| *period > 0.0) else {
                    continue;
                };
                let Some((base, _)) = *range else {
                    continue;
                };
                let epsilon = 1.0e-9 * period;
                let coordinate = |point: SurfacePoint, axis: usize| -> f64 {
                    if axis == 0 { point.uv.x } else { point.uv.y }
                };
                let mut intervals: Vec<(f64, f64)> = Vec::new();
                let mut full_span = false;
                for curve in &closed {
                    let min = curve
                        .iter()
                        .map(|point| coordinate(*point, axis))
                        .fold(f64::INFINITY, f64::min);
                    let max = curve
                        .iter()
                        .map(|point| coordinate(*point, axis))
                        .fold(f64::NEG_INFINITY, f64::max);
                    if !min.is_finite() || !max.is_finite() {
                        continue;
                    }
                    let width = max - min;
                    if width >= period - epsilon {
                        full_span = true;
                        break;
                    }
                    let start = (min - base).rem_euclid(period);
                    let end = start + width;
                    if end <= period {
                        intervals.push((start, end));
                    } else {
                        intervals.push((start, period));
                        intervals.push((0.0, end - period));
                    }
                }
                if full_span || intervals.is_empty() {
                    continue;
                }
                intervals.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
                let mut merged: Vec<(f64, f64)> = Vec::new();
                for (start, end) in intervals {
                    if let Some(last) = merged.last_mut()
                        && start <= last.1 + epsilon
                    {
                        last.1 = last.1.max(end);
                        continue;
                    }
                    merged.push((start, end));
                }
                let first_start = merged.first().map_or(0.0, |interval| interval.0);
                let last_end = merged.last().map_or(period, |interval| interval.1);
                let mut best_gap = 0.0_f64;
                let mut seam_offset: Option<f64> = None;
                for pair in merged.windows(2) {
                    let gap = pair[1].0 - pair[0].1;
                    if gap > best_gap {
                        best_gap = gap;
                        seam_offset = Some(pair[0].1 + 0.5 * gap);
                    }
                }
                let wrap_gap = first_start + period - last_end;
                if wrap_gap > best_gap {
                    best_gap = wrap_gap;
                    seam_offset = Some((last_end + 0.5 * wrap_gap).rem_euclid(period));
                }
                if best_gap <= epsilon {
                    continue;
                }
                let Some(offset) = seam_offset else {
                    continue;
                };
                let seam = base + offset;
                for curve in closed.iter_mut() {
                    let min = curve
                        .iter()
                        .map(|point| coordinate(*point, axis))
                        .fold(f64::INFINITY, f64::min);
                    if !min.is_finite() {
                        continue;
                    }
                    let shift = ((seam - min) / period).ceil() * period;
                    for point in curve.iter_mut() {
                        if axis == 0 {
                            point.uv.x += shift;
                        } else {
                            point.uv.y += shift;
                        }
                    }
                }
                *range = Some((seam, seam + period));
            }
        }
        // INVARIANT (WHY): A closed boundary loop that collapses to zero UV
        // area at coarse tessellation tolerance (e.g. a Ø1 planar cap sampled
        // at `tol >= 0.5` on a Ø1000 clip plane) must not be treated as a
        // negative-area hole that synthesizes the full `(u0, u1) x (v0, v1)`
        // carrier rectangle. Only untrimmed faces, periodic complement
        // domains, or genuinely negatively-oriented hole loops add the outer
        // parameter frame. Guarded by
        // `stage2g_4a_acid3_acid6_timeouts::large_sphere_high_ratio_cut_3axis_matrix`.
        let needs_outer_domain_frame = closed.is_empty()
            || complement_domain
            || closed
                .iter()
                .any(|curve| loop_signed_area(curve) < -TOLERANCE * TOLERANCE);
        if needs_outer_domain_frame
            && !closed.iter().any(|curve| loop_orientation(curve))
            && let (Some((u0, u1)), Some((v0, v1))) = (urange, vrange)
        {
            let p = [
                surface_point_with_cache(surface, Point2::new(u0, v0), &mut point_cache),
                surface_point_with_cache(surface, Point2::new(u1, v0), &mut point_cache),
                surface_point_with_cache(surface, Point2::new(u1, v1), &mut point_cache),
                surface_point_with_cache(surface, Point2::new(u0, v1), &mut point_cache),
            ];
            let vec0 = polyline_on_surface(surface, p[0], p[1], tolerance, &mut point_cache);
            let vec1 = polyline_on_surface(surface, p[1], p[2], tolerance, &mut point_cache);
            let vec2 = polyline_on_surface(surface, p[2], p[3], tolerance, &mut point_cache);
            let vec3 = polyline_on_surface(surface, p[3], p[0], tolerance, &mut point_cache);
            closed.push(connect_edges([vec0, vec1, vec2, vec3]));
        }
        normalize_closed_loop_winding(&mut closed);
        let (mut uv_min, mut uv_max) = (
            Point2::new(f64::INFINITY, f64::INFINITY),
            Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
        );
        for pt in closed.iter().flatten() {
            uv_min.x = f64::min(uv_min.x, pt.x);
            uv_min.y = f64::min(uv_min.y, pt.y);
            uv_max.x = f64::max(uv_max.x, pt.x);
            uv_max.y = f64::max(uv_max.y, pt.y);
        }
        Self {
            loops: closed,
            uv_min,
            uv_max,
        }
    }

    /// Whether `c` is included in the domain with boundary = `self`.
    pub(in crate::tessellation::triangulation) fn include(&self, c: Point2) -> bool {
        // AABB early reject.
        if c.x < self.uv_min.x || c.x > self.uv_max.x || c.y < self.uv_min.y || c.y > self.uv_max.y
        {
            return false;
        }
        let mut counter = 0_i32;
        for curve in &self.loops {
            let Some(mut p0) = curve.last().map(|point| point.uv) else {
                continue;
            };
            for point in curve {
                let p1 = point.uv;
                if p0.y <= c.y {
                    if p1.y > c.y {
                        let is_left = (p1.x - p0.x) * (c.y - p0.y) - (c.x - p0.x) * (p1.y - p0.y);
                        if is_left > 0.0 {
                            counter += 1;
                        }
                    }
                } else if p1.y <= c.y {
                    let is_left = (p1.x - p0.x) * (c.y - p0.y) - (c.x - p0.x) * (p1.y - p0.y);
                    if is_left < 0.0 {
                        counter -= 1;
                    }
                }
                p0 = p1;
            }
        }
        counter > 0
    }

    pub(in crate::tessellation::triangulation) fn isoparametric_curves<S: PreMeshableSurface>(
        &self,
        surface: &S,
        options: IsoparametricCurveOptions,
    ) -> Vec<Vec<Point3>> {
        if self.loops.is_empty()
            || options.samples_per_direction == 0
            || options.segments_per_curve == 0
            || self.uv_min.x >= self.uv_max.x
            || self.uv_min.y >= self.uv_max.y
        {
            Vec::new()
        } else {
            (0..=1)
                .flat_map(|axis| {
                    self.isoparametric_axis_values(axis, options.samples_per_direction)
                        .into_iter()
                        .flat_map(move |axis_value| {
                            self.isoparametric_uv_curves(
                                axis,
                                axis_value,
                                options.segments_per_curve,
                            )
                            .into_iter()
                            .map(|curve| {
                                curve
                                    .into_iter()
                                    .map(|uv| surface.evaluate(uv.x, uv.y))
                                    .collect::<Vec<_>>()
                            })
                        })
                })
                .collect()
        }
    }

    fn isoparametric_axis_values(&self, axis: usize, count: usize) -> Vec<f64> {
        let (min, max) = match axis {
            0 => (self.uv_min.x, self.uv_max.x),
            _ => (self.uv_min.y, self.uv_max.y),
        };
        (0..count)
            .map(|index| {
                let parameter = (index + 1) as f64 / (count + 1) as f64;
                min + (max - min) * parameter
            })
            .collect()
    }

    fn isoparametric_uv_curves(
        &self,
        constant_axis: usize,
        constant_value: f64,
        segments: usize,
    ) -> Vec<Vec<Point2>> {
        let variable_axis = 1 - constant_axis;
        let (min, max) = match variable_axis {
            0 => (self.uv_min.x, self.uv_max.x),
            _ => (self.uv_min.y, self.uv_max.y),
        };
        let samples = (0..=segments)
            .map(|index| {
                let parameter = index as f64 / segments as f64;
                let variable_value = min + (max - min) * parameter;
                match constant_axis {
                    0 => Point2::new(constant_value, variable_value),
                    _ => Point2::new(variable_value, constant_value),
                }
            })
            .collect::<Vec<_>>();
        self.trim_uv_samples(samples)
    }

    fn trim_uv_samples(&self, samples: Vec<Point2>) -> Vec<Vec<Point2>> {
        let (_, mut curves, mut current) = samples.into_iter().fold(
            (
                None::<(Point2, bool)>,
                Vec::<Vec<Point2>>::new(),
                Vec::<Point2>::new(),
            ),
            |(previous, mut curves, mut current), uv| {
                let included = self.include(uv);
                if let Some((previous_uv, previous_included)) = previous
                    && previous_included != included
                {
                    let crossing =
                        self.isoparametric_boundary_crossing(previous_uv, uv, previous_included);
                    push_isoparam_uv(&mut current, crossing);
                    if previous_included {
                        push_finished_isoparam_curve(&mut curves, &mut current);
                    }
                    if included {
                        push_isoparam_uv(&mut current, crossing);
                    }
                }
                if included {
                    push_isoparam_uv(&mut current, uv);
                }
                (Some((uv, included)), curves, current)
            },
        );
        push_finished_isoparam_curve(&mut curves, &mut current);
        curves
    }

    fn isoparametric_boundary_crossing(
        &self,
        front: Point2,
        back: Point2,
        front_included: bool,
    ) -> Point2 {
        let (mut included, mut excluded) = match front_included {
            true => (front, back),
            false => (back, front),
        };
        (0..ISOPARAM_BOUNDARY_SEARCH_ITERATIONS).for_each(|_| {
            let middle = Point2::new(
                (included.x + excluded.x) * 0.5,
                (included.y + excluded.y) * 0.5,
            );
            if self.include(middle) {
                included = middle;
            } else {
                excluded = middle;
            }
        });
        Point2::new(
            (included.x + excluded.x) * 0.5,
            (included.y + excluded.y) * 0.5,
        )
    }

    /// Inserts points and adds constraint into triangulation.
    pub(in crate::tessellation::triangulation) fn insert_to(
        &self,
        triangulation: &mut Cdt,
        boundary_map: &mut HashMap<FixedVertexHandle, Point3>,
    ) -> (usize, usize, usize) {
        let poly2tri: Vec<_> = self
            .loops
            .iter()
            .flatten()
            .map(|pt| {
                let p = [spade_round(pt.x), spade_round(pt.y)];
                match triangulation.insert(SPoint2::from(p)) {
                    Err(_) => None,
                    Ok(idx) => {
                        boundary_map.insert(idx, pt.point);
                        Some(idx)
                    }
                }
            })
            .collect();
        let mut split_x = triangulation
            .vertices()
            .map(|vertex| {
                let point = vertex.position();
                (vertex.fix(), Point2::new(point.x, point.y))
            })
            .collect::<Vec<_>>();
        let mut split_y = split_x.clone();
        split_x.sort_by(|lhs, rhs| lhs.1.x.total_cmp(&rhs.1.x));
        split_y.sort_by(|lhs, rhs| lhs.1.y.total_cmp(&rhs.1.y));
        let mut chain = Vec::<(f64, FixedVertexHandle)>::new();
        let mut handles = Vec::<FixedVertexHandle>::new();
        let mut counter = 0;
        let mut added_constraints = 0usize;
        let mut skipped_constraints = 0usize;
        let mut add_constraint = |front: FixedVertexHandle, back: FixedVertexHandle| {
            if front == back {
                false
            } else {
                let front_point = triangulation.vertex(front).position();
                let back_point = triangulation.vertex(back).position();
                let front_point = Point2::new(front_point.x, front_point.y);
                let back_point = Point2::new(back_point.x, back_point.y);
                let (ax, ay) = (front_point.x, front_point.y);
                let (bx, by) = (back_point.x, back_point.y);
                let use_y = (ax - bx).abs() < (ay - by).abs();
                let min = if use_y { ay.min(by) } else { ax.min(bx) };
                let max = if use_y { ay.max(by) } else { ax.max(bx) };
                let margin = 1.0e-8;
                let (min_x, max_x) = (ax.min(bx) - margin, ax.max(bx) + margin);
                let (min_y, max_y) = (ay.min(by) - margin, ay.max(by) + margin);
                let sorted = if use_y { &split_y } else { &split_x };
                let range_start = sorted.partition_point(|vertex| {
                    let coord = if use_y { vertex.1.y } else { vertex.1.x };
                    coord < min - margin
                });
                let range_end = sorted.partition_point(|vertex| {
                    let coord = if use_y { vertex.1.y } else { vertex.1.x };
                    coord <= max + margin
                });
                chain.clear();
                sorted[range_start..range_end]
                    .iter()
                    .for_each(|&(handle, point)| {
                        if point.x < min_x || point.x > max_x || point.y < min_y || point.y > max_y
                        {
                            return;
                        }
                        if handle == front || handle == back {
                            return;
                        }
                        if let Some(parameter) =
                            boundary_segment_parameter(point, front_point, back_point)
                        {
                            chain.push((parameter, handle));
                        }
                    });
                chain.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
                handles.clear();
                handles.push(front);
                handles.extend(chain.iter().map(|&(_, handle)| handle));
                handles.push(back);
                let mut handled = false;
                handles.windows(2).for_each(|window| {
                    if window[0] != window[1] {
                        handled = true;
                        add_direct_cdt_constraint(
                            triangulation,
                            &mut added_constraints,
                            &mut skipped_constraints,
                            window[0],
                            window[1],
                        );
                    }
                });
                handled
            }
        };
        self.loops.iter().map(Vec::len).for_each(|len| {
            let range = counter..counter + len;
            counter += len;
            let mut prev: Option<usize> = None;
            range.circular_tuple_windows().for_each(|(i, j)| {
                let Some(vj) = poly2tri[j] else { return };
                if let Some(p) = prev {
                    let Some(v) = poly2tri[p] else { return };
                    if add_constraint(v, vj) {
                        prev = None;
                    }
                } else {
                    let Some(vi) = poly2tri[i] else { return };
                    if !add_constraint(vi, vj) {
                        prev = Some(i);
                    }
                }
            });
        });
        (boundary_map.len(), added_constraints, skipped_constraints)
    }
}
