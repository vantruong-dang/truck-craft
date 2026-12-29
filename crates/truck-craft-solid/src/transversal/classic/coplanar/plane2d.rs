//! The 2D picture of faces lying on one plane: a frame, outlines, and point tests.

use truck_craft_geometry::prelude::*;
use truck_craft_topology::*;

use super::PlaneOf;

pub(super) struct Frame {
    origin: Point3,
    u: Vector3,
    v: Vector3,
}

impl Frame {
    pub(super) fn new(plane: PlaneOf) -> Frame {
        let n = plane.normal;
        let helper = if n.x.abs() < 0.9 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let u = n.cross(helper).normalize();
        Frame {
            origin: plane.origin,
            u,
            v: n.cross(u),
        }
    }

    pub(super) fn flat(&self, p: Point3) -> Point2 {
        let d = p - self.origin;
        Point2::new(d.dot(self.u), d.dot(self.v))
    }

    pub(super) fn flat_vec(&self, v: Vector3) -> Vector2 {
        Vector2::new(v.dot(self.u), v.dot(self.v))
    }

    pub(super) fn lift(&self, p: Point2) -> Point3 {
        self.origin + self.u * p.x + self.v * p.y
    }
}

const COPLANAR_SAMPLE_REL_TOL: f64 = 5.0e-5;
const MICRO_ARC_SUBDIVISION_COUNT: usize = 4;
const INTERIOR_PROBES_MAX_EDGES: usize = 16;
const INTERIOR_RAY_MIN_HIT: f64 = 1.0e-15;
const INTERIOR_TOL_MARGIN_FACTOR: f64 = 4.0;

pub(super) fn samples<C>(curve: &C, tol: f64) -> Vec<(f64, Point3)>
where
    C: BoundedCurve
        + ParameterDivision1D<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let (t0, t1) = curve.range_tuple();
    let p0 = curve.evaluate(t0);
    let p1 = curve.evaluate(t1);
    let pm = curve.evaluate((t0 + t1) * 0.5);
    let scale = p0.distance(p1).max(p0.distance(pm)).max(TOLERANCE);
    let division_tol = tol.max(COPLANAR_SAMPLE_REL_TOL * scale).max(TOLERANCE);
    let (params, points) = curve.parameter_division(curve.range_tuple(), division_tol);
    // INVARIANT (WHY): When a curved micro-arc has sagitta smaller than
    // `division_tol` (for example a `2e-5` circular segment scaled by `0.01x`),
    // `parameter_division` collapses it to 2 endpoints and zeros out the lens
    // area. Retain intermediate curve samples whenever the midpoint deviates
    // from the chord beyond `tol`. Guarded by
    // `stage3a_boolean_deep_cuts::micro_penetration_union_general`.
    if params.len() <= 2 {
        let chord_mid = p0.midpoint(p1);
        if pm.distance(chord_mid) > tol {
            return (0..=MICRO_ARC_SUBDIVISION_COUNT)
                .map(|index| {
                    let t = t0 + (t1 - t0) * (index as f64 / MICRO_ARC_SUBDIVISION_COUNT as f64);
                    (t, curve.evaluate(t))
                })
                .collect();
        }
    }
    params.into_iter().zip(points).collect()
}

pub(super) fn cross2(a: Vector2, b: Vector2) -> f64 {
    a.x * b.y - a.y * b.x
}

pub(in super::super) fn segment_distance(p: Point2, a: Point2, b: Point2) -> f64 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

pub(in super::super) fn crossing(
    a0: Point2,
    a1: Point2,
    b0: Point2,
    b1: Point2,
) -> Option<(f64, f64)> {
    let (da, db) = (a1 - a0, b1 - b0);
    let denom = cross2(da, db);
    if denom.abs() < 1.0e-14 * da.magnitude() * db.magnitude() {
        return None;
    }
    let w = b0 - a0;
    let s = cross2(w, db) / denom;
    let t = cross2(w, da) / denom;
    ((0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t)).then_some((s, t))
}

pub(in super::super) fn polygon_area(points: &[Point2]) -> f64 {
    let n = points.len();
    (0..n)
        .map(|i| cross2(points[i].to_vec(), points[(i + 1) % n].to_vec()))
        .sum::<f64>()
        / 2.0
}

pub(in super::super) fn inside(polygons: &[Vec<Point2>], p: Point2) -> bool {
    let mut odd = false;
    for polygon in polygons {
        let n = polygon.len();
        for i in 0..n {
            let (a, b) = (polygon[i], polygon[(i + 1) % n]);
            if (a.y > p.y) != (b.y > p.y) {
                let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
                if x > p.x {
                    odd = !odd;
                }
            }
        }
    }
    odd
}

pub(in super::super) fn on_outline(polygons: &[Vec<Point2>], p: Point2, tol: f64) -> bool {
    polygons.iter().any(|polygon| {
        let n = polygon.len();
        (0..n).any(|i| segment_distance(p, polygon[i], polygon[(i + 1) % n]) < tol)
    })
}

pub(super) fn oriented_points<C>(edge: &Edge<Point3, C>, tol: f64) -> Vec<Point3>
where
    C: Clone
        + BoundedCurve
        + ParameterDivision1D<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let mut points: Vec<Point3> = samples(&edge.curve(), tol)
        .into_iter()
        .map(|(_, p)| p)
        .collect();
    if !edge.orientation() {
        points.reverse();
    }
    points
}

pub(super) fn outline<C, S>(face: &Face<Point3, C, S>, frame: &Frame, tol: f64) -> Vec<Vec<Point2>>
where
    C: Clone
        + BoundedCurve
        + ParameterDivision1D<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    face.boundaries()
        .iter()
        .map(|wire| {
            wire.edge_iter()
                .flat_map(|edge| {
                    let points = oriented_points(edge, tol);
                    let keep = points.len().saturating_sub(1);
                    points.into_iter().take(keep).collect::<Vec<_>>()
                })
                .map(|p| frame.flat(p))
                .collect()
        })
        .collect()
}

/// Nearest positive distance along ray `origin + dir * t` (`t > 0`) to any
/// polygon segment, used to normalize interior probes by the true local strip
/// thickness rather than a fixed fraction of edge length.
fn nearest_ray_hit(polygons: &[Vec<Point2>], origin: Point2, dir: Vector2) -> Option<f64> {
    let mut best: Option<f64> = None;
    for polygon in polygons {
        let n = polygon.len();
        for i in 0..n {
            let a = polygon[i];
            let b = polygon[(i + 1) % n];
            let seg = b - a;
            let denom = cross2(dir, seg);
            if denom.abs() <= 1.0e-15 * seg.magnitude() {
                continue;
            }
            let w = a - origin;
            let t = cross2(w, seg) / denom;
            let u = cross2(w, dir) / denom;
            if t > INTERIOR_RAY_MIN_HIT && (0.0..=1.0).contains(&u) {
                best = Some(best.map_or(t, |known| known.min(t)));
            }
        }
    }
    best
}

pub(in super::super) fn interior_point(polygons: &[Vec<Point2>], tol: f64) -> Option<Point2> {
    let mut candidates: Vec<(f64, Point2, Vector2)> = polygons
        .iter()
        .flat_map(|polygon| {
            let n = polygon.len();
            (0..n).map(move |i| {
                let (a, b) = (polygon[i], polygon[(i + 1) % n]);
                ((b - a).magnitude(), a + (b - a) * 0.5, b - a)
            })
        })
        .collect();
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    candidates
        .into_iter()
        .take(INTERIOR_PROBES_MAX_EDGES)
        .find_map(|(length, middle, along)| {
            if length < tol {
                return None;
            }
            let left = Vector2::new(-along.y, along.x).normalize();
            // INVARIANT (WHY): Ultra-thin strips and circular lenses (such as
            // a `2e-5` micro-penetration across a `0.04` chord in `acid-10`)
            // have aspect ratio below `1e-3`, so fixed fractions of edge length
            // overshoot the entire region. Probe at half the exact ray-measured
            // local strip thickness first so any non-degenerate lens/strip
            // succeeds at every scale. Guarded by
            // `stage3a_boolean_deep_cuts::micro_penetration_union_general`.
            for dir in [left, -left] {
                if let Some(hit) = nearest_ray_hit(polygons, middle, dir) {
                    let probe = middle + dir * (0.5 * hit);
                    if inside(polygons, probe) && !on_outline(polygons, probe, tol) {
                        return Some(probe);
                    }
                }
            }
            [1.0e-3, -1.0e-3, 1.0e-2, -1.0e-2, 1.0e-1, -1.0e-1]
                .into_iter()
                .map(|k: f64| {
                    middle
                        + left
                            * k.signum()
                            * (length * k.abs()).max(tol * INTERIOR_TOL_MARGIN_FACTOR)
                })
                .find(|p| inside(polygons, *p) && !on_outline(polygons, *p, tol))
        })
}
