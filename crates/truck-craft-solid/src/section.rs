//! Planar section extraction for solids.

use std::borrow::Borrow;

use truck_craft_core::tolerance::TOLERANCE;
use truck_craft_geometry::prelude::*;
use truck_craft_modeling::{
    AnalyticCurveKind, Curve as ModelCurve, Surface as ModelSurface, edge_analytic_curve,
};
use truck_craft_topology::Solid as TopologySolid;

use crate::transversal::{ShapeOpsError, plane_cut};

type MSolid = TopologySolid<Point3, ModelCurve, ModelSurface>;

fn model_solid_bounds(solid: &MSolid) -> BoundingBox<Point3> {
    solid.vertex_iter().map(|vertex| vertex.point()).collect()
}

fn point_near(a: Point3, b: Point3, tol: f64) -> bool {
    a.distance(b) <= tol
}

fn circles_match(a: &AnalyticCircle, b: &AnalyticCircle, tol: f64) -> bool {
    if !point_near(a.center, b.center, tol) {
        return false;
    }
    if (a.radius - b.radius).abs() > tol {
        return false;
    }
    let parallel = a.axis.dot(b.axis).abs() >= 1.0 - 1.0e-5;
    if !parallel {
        return false;
    }
    if a.closed && b.closed {
        return true;
    }
    (point_near(a.start_point(), b.start_point(), tol)
        && point_near(a.end_point(), b.end_point(), tol))
        || (point_near(a.start_point(), b.end_point(), tol)
            && point_near(a.end_point(), b.start_point(), tol))
}

fn kinds_match(a: &AnalyticCurveKind, b: &AnalyticCurveKind, tol: f64) -> bool {
    match (a, b) {
        (AnalyticCurveKind::Line(left), AnalyticCurveKind::Line(right)) => {
            let ls = left.0;
            let le = left.1;
            let rs = right.0;
            let re = right.1;
            (point_near(ls, rs, tol) && point_near(le, re, tol))
                || (point_near(ls, re, tol) && point_near(le, rs, tol))
        }
        (AnalyticCurveKind::Circle(left), AnalyticCurveKind::Circle(right))
        | (AnalyticCurveKind::Arc(left), AnalyticCurveKind::Arc(right))
        | (AnalyticCurveKind::Circle(left), AnalyticCurveKind::Arc(right))
        | (AnalyticCurveKind::Arc(left), AnalyticCurveKind::Circle(right)) => {
            circles_match(left, right, tol)
        }
        (AnalyticCurveKind::Ellipse(left), AnalyticCurveKind::Ellipse(right)) => {
            point_near(left.center, right.center, tol)
                && (left.major_radius - right.major_radius).abs() <= tol
                && (left.minor_radius - right.minor_radius).abs() <= tol
                && left.axis.cross(right.axis).magnitude() <= 1.0e-5
        }
        (AnalyticCurveKind::BSpline(left), AnalyticCurveKind::BSpline(right)) => {
            left.control_points().len() == right.control_points().len()
                && left
                    .control_points()
                    .iter()
                    .zip(right.control_points().iter())
                    .all(|(p, q)| point_near(*p, *q, tol))
        }
        _ => false,
    }
}

struct CircleGroup {
    center: Point3,
    axis: Vector3,
    radius: f64,
    x_direction: Vector3,
    y_direction: Vector3,
    intervals: Vec<(f64, f64)>,
    full: bool,
}

impl CircleGroup {
    fn new(circle: &AnalyticCircle, normal: Vector3, x_axis: Vector3, y_axis: Vector3) -> Self {
        Self {
            center: circle.center,
            axis: normal,
            radius: circle.radius,
            x_direction: x_axis,
            y_direction: y_axis,
            intervals: Vec::new(),
            full: false,
        }
    }

    fn add(&mut self, circle: &AnalyticCircle) {
        if circle.closed {
            self.full = true;
            return;
        }
        let sweep = (circle.end_angle - circle.start_angle).abs();
        let start = *circle;
        let angle_of = |point: Point3| -> f64 {
            let relative = point - self.center;
            let mut angle = relative
                .dot(self.y_direction)
                .atan2(relative.dot(self.x_direction));
            if angle < 0.0 {
                angle += std::f64::consts::TAU;
            }
            angle
        };
        let start_angle = angle_of(start.start_point());
        if circle.axis.dot(self.axis) >= 0.0 {
            let end_angle = start_angle + sweep;
            self.push_wrapped(start_angle, end_angle);
        } else {
            let begin = start_angle - sweep;
            self.push_wrapped(begin, start_angle);
        }
    }

    fn push_wrapped(&mut self, begin: f64, end: f64) {
        let tau = std::f64::consts::TAU;
        if end - begin >= tau - 1.0e-7 {
            self.full = true;
            return;
        }
        let mut start = begin.rem_euclid(tau);
        let length = end - begin;
        let finish = start + length;
        if finish <= tau {
            self.intervals.push((start, finish));
        } else {
            self.intervals.push((start, tau));
            start = 0.0;
            self.intervals.push((start, finish - tau));
        }
    }

    fn into_curves(self) -> Vec<AnalyticCurveKind> {
        let tau = std::f64::consts::TAU;
        if self.full {
            return vec![AnalyticCurveKind::Circle(AnalyticCircle {
                center: self.center,
                axis: self.axis,
                radius: self.radius,
                x_direction: self.x_direction,
                y_direction: self.y_direction,
                start_angle: 0.0,
                end_angle: tau,
                closed: true,
            })];
        }
        let mut intervals = self.intervals;
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f64, f64)> = Vec::new();
        for (start, end) in intervals {
            if let Some(last) = merged.last_mut()
                && start <= last.1 + 1.0e-6
            {
                last.1 = last.1.max(end);
                continue;
            }
            merged.push((start, end));
        }
        if merged
            .first()
            .zip(merged.last())
            .is_some_and(|(first, last)| first.0 <= 1.0e-6 && (last.1 - tau).abs() <= 1.0e-6)
        {
            return vec![AnalyticCurveKind::Circle(AnalyticCircle {
                center: self.center,
                axis: self.axis,
                radius: self.radius,
                x_direction: self.x_direction,
                y_direction: self.y_direction,
                start_angle: 0.0,
                end_angle: tau,
                closed: true,
            })];
        }
        let mut total = 0.0_f64;
        for &(start, end) in &merged {
            total += end - start;
        }
        if (total - tau).abs() <= 1.0e-5 {
            return vec![AnalyticCurveKind::Circle(AnalyticCircle {
                center: self.center,
                axis: self.axis,
                radius: self.radius,
                x_direction: self.x_direction,
                y_direction: self.y_direction,
                start_angle: 0.0,
                end_angle: tau,
                closed: true,
            })];
        }
        merged
            .into_iter()
            .filter(|(start, end)| end - start > 1.0e-9)
            .map(|(start, end)| {
                AnalyticCurveKind::Arc(AnalyticCircle {
                    center: self.center,
                    axis: self.axis,
                    radius: self.radius,
                    x_direction: self.x_direction,
                    y_direction: self.y_direction,
                    start_angle: start,
                    end_angle: end,
                    closed: false,
                })
            })
            .collect()
    }
}

/// Intersects a solid with a plane and returns the section curves.
///
/// The section faces produced by the plane cut are read directly from the
/// boolean result: shared seam edges between split section faces are discarded,
/// circular pieces on the same supporting circle are merged, and duplicated
/// curves are removed.
pub fn section_solid_by_plane<P>(
    solid: &MSolid,
    plane: P,
) -> std::result::Result<Vec<AnalyticCurveKind>, ShapeOpsError>
where
    P: Borrow<Plane>,
{
    let plane = *plane.borrow();
    let bounds = model_solid_bounds(solid);
    if bounds.is_empty() {
        return Ok(Vec::new());
    }
    let extent = bounds.diameter().max(1.0);
    let tol = (extent * 1.0e-5).max(TOLERANCE);
    let normal = plane.normal().normalize();
    let origin = plane.origin();
    let helper = if normal.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let x_axis = normal.cross(helper).normalize();
    let y_axis = normal.cross(x_axis).normalize();
    let clip_to_world = Matrix4::from_cols(
        x_axis.extend(0.0),
        y_axis.extend(0.0),
        normal.extend(0.0),
        origin.to_homogeneous(),
    );
    let world_to_clip = clip_to_world
        .invert()
        .ok_or(ShapeOpsError::NonInvertibleClipTransform)?;
    let cut = match plane_cut(solid, world_to_clip, true, tol) {
        Ok(cut) => cut,
        Err(first) => plane_cut(solid, world_to_clip, false, tol).map_err(|_| first)?,
    };
    let mut edge_counts = std::collections::HashMap::new();
    for face in &cut.section {
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                *edge_counts.entry(edge.id()).or_insert(0usize) += 1;
            }
        }
    }
    let dedup_tol = tol * 10.0;
    let mut curves: Vec<AnalyticCurveKind> = Vec::new();
    let mut circle_groups: Vec<CircleGroup> = Vec::new();
    for face in &cut.section {
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                if edge_counts.get(&edge.id()).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let Some(kind) = edge_analytic_curve(edge) else {
                    continue;
                };
                match kind {
                    AnalyticCurveKind::Circle(circle) => {
                        if let Some(group) = circle_groups.iter_mut().find(|group| {
                            point_near(group.center, circle.center, dedup_tol)
                                && (group.radius - circle.radius).abs() <= dedup_tol
                                && group.axis.dot(circle.axis).abs() >= 1.0 - 1.0e-5
                        }) {
                            group.add(&circle);
                        } else {
                            let mut group = CircleGroup::new(&circle, normal, x_axis, y_axis);
                            group.add(&circle);
                            circle_groups.push(group);
                        }
                    }
                    AnalyticCurveKind::Arc(circle) => {
                        if let Some(group) = circle_groups.iter_mut().find(|group| {
                            point_near(group.center, circle.center, dedup_tol)
                                && (group.radius - circle.radius).abs() <= dedup_tol
                                && group.axis.dot(circle.axis).abs() >= 1.0 - 1.0e-5
                        }) {
                            group.add(&circle);
                        } else {
                            let mut group = CircleGroup::new(&circle, normal, x_axis, y_axis);
                            group.add(&circle);
                            circle_groups.push(group);
                        }
                    }
                    other => {
                        if curves
                            .iter()
                            .any(|known| kinds_match(known, &other, dedup_tol))
                        {
                            continue;
                        }
                        curves.push(other);
                    }
                }
            }
        }
    }
    for group in circle_groups {
        for curve in group.into_curves() {
            if curves
                .iter()
                .any(|known| kinds_match(known, &curve, dedup_tol))
            {
                continue;
            }
            curves.push(curve);
        }
    }
    Ok(curves)
}
