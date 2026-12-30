//! Splits planar faces that contain inner boundary wires into disk-like faces.
//!
//! `truck-craft-verify` evaluates the Euler characteristic `V - E + F` on the
//! face list and therefore expects every face to be a topological disk. A
//! Boolean result can legitimately contain a planar face with holes (for
//! example the top face of a plate after stacking a smaller centred block).
//! Those faces are valid B-rep faces, but their non-contractible 2-cells make
//! the raw cell count overstate the Euler characteristic. Splitting each such
//! face along two seam edges per hole produces ordinary disk faces while
//! keeping the exact boundary curves and the shared edge identities.

use super::super::integrate::{ShapeOpsCurve, ShapeOpsError, ShapeOpsSurface};
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;
use truck_craft_topology::*;

type ClassicResult<T> = std::result::Result<T, ShapeOpsError>;

const PLANAR_SPLIT_TOLERANCE: f64 = 1.0e-6;

#[derive(Clone)]
struct Region<C> {
    outer: Vec<Edge<Point3, C>>,
    holes: Vec<Vec<Edge<Point3, C>>>,
}

struct Frame2 {
    origin: Point3,
    u: Vector3,
    v: Vector3,
}

impl Frame2 {
    fn from_normal(origin: Point3, normal: Vector3) -> Self {
        let normal = normal.normalize();
        let helper = if normal.x.abs() < 0.9 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let u = normal.cross(helper).normalize();
        let v = normal.cross(u);
        Self { origin, u, v }
    }

    fn flat(&self, point: Point3) -> Point2 {
        let delta = point - self.origin;
        Point2::new(delta.dot(self.u), delta.dot(self.v))
    }
}

fn cycle_vertices<C: Clone>(cycle: &[Edge<Point3, C>]) -> Vec<Vertex<Point3>> {
    cycle.iter().map(|edge| edge.front().clone()).collect()
}

fn valid_cycle<C>(cycle: &[Edge<Point3, C>]) -> bool {
    if cycle.len() < 2 {
        return false;
    }
    cycle
        .iter()
        .zip(cycle.iter().cycle().skip(1).take(cycle.len()))
        .all(|(a, b)| a.back().id() == b.front().id())
}

fn edge_points<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    edge: &Edge<Point3, C>,
    frame: &Frame2,
    tol: f64,
) -> Vec<Point2> {
    let curve = edge.oriented_curve();
    let (_, points) = curve.parameter_division(curve.range_tuple(), tol);
    points.into_iter().map(|p| frame.flat(p)).collect()
}

fn cycle_polygon<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    cycle: &[Edge<Point3, C>],
    frame: &Frame2,
    tol: f64,
) -> Vec<Point2> {
    cycle
        .iter()
        .flat_map(|edge| {
            let mut points = edge_points(edge, frame, tol);
            points.pop();
            points
        })
        .collect()
}

fn cross2(a: Vector2, b: Vector2) -> f64 {
    a.x * b.y - a.y * b.x
}

fn segment_distance(p: Point2, a: Point2, b: Point2) -> f64 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

/// True when two open segments cross at an interior point (not merely share
/// an endpoint).
fn segments_cross(a0: Point2, a1: Point2, b0: Point2, b1: Point2) -> bool {
    segments_cross_clearance(a0, a1, b0, b1, 0.0)
}

fn segments_cross_clearance(
    a0: Point2,
    a1: Point2,
    b0: Point2,
    b1: Point2,
    clearance: f64,
) -> bool {
    let da = a1 - a0;
    let db = b1 - b0;
    let denom = cross2(da, db);
    let scale = da.magnitude() * db.magnitude();
    if denom.abs() <= 1.0e-12 * scale.max(1.0e-12) {
        return false;
    }
    let w = b0 - a0;
    let s = cross2(w, db) / denom;
    let t = cross2(w, da) / denom;
    if s > 1.0e-9 && s < 1.0 - 1.0e-9 && t > 1.0e-9 && t < 1.0 - 1.0e-9 {
        let point = a0 + da * s;
        point.distance(a0) > clearance
            && point.distance(a1) > clearance
            && point.distance(b0) > clearance
            && point.distance(b1) > clearance
    } else {
        false
    }
}

fn point_in_polygon(polygon: &[Point2], point: Point2) -> bool {
    if polygon.len() < 3 {
        return false;
    }
    let n = polygon.len();
    let mut inside = false;
    (0..n).for_each(|i| {
        let a = polygon[i];
        let b = polygon[(i + 1) % n];
        if (a.y > point.y) != (b.y > point.y) {
            let x = a.x + (point.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if x > point.x {
                inside = !inside;
            }
        }
    });
    inside
}

fn point_on_segments(segments: &[(Point2, Point2)], point: Point2, tol: f64) -> bool {
    segments
        .iter()
        .any(|&(a, b)| segment_distance(point, a, b) <= tol)
}

fn seam_edge<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    front: &Vertex<Point3>,
    back: &Vertex<Point3>,
    surface: &S,
) -> Option<Edge<Point3, C>> {
    let p0 = front.point();
    let p1 = back.point();
    if p0.distance(p1) <= TOLERANCE {
        return None;
    }
    let bspline = BsplineCurve::new(KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]), vec![p0, p1]);
    let curve = SurfaceCurve::with_boundaries(
        surface.clone(),
        surface.clone(),
        bspline,
        None::<ParameterCurve<BoundaryCurve2D, S>>,
        None::<ParameterCurve<BoundaryCurve2D, S>>,
    );
    Edge::try_new(front, back, curve.into()).ok()
}

fn point_uv<S: ShapeOpsSurface>(surface: &S, point: Point3) -> Option<Point2> {
    surface
        .search_parameter(point, None, 100)
        .or_else(|| surface.search_nearest_parameter(point, None, 100))
        .map(Point2::from)
}

fn wrap_period(delta: f64, period: f64) -> f64 {
    let mut value = delta % period;
    if value > period * 0.5 {
        value -= period;
    } else if value < -period * 0.5 {
        value += period;
    }
    value
}

fn loop_wraps_period<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    wire: &Wire<Point3, C>,
    surface: &S,
    periodic_u: bool,
    period: f64,
) -> Option<bool> {
    let mut previous: Option<f64> = None;
    let mut total = 0.0;
    for edge in wire.edge_iter() {
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        for index in 0..=8 {
            let t = t0 + (t1 - t0) * index as f64 / 8.0;
            let uv = point_uv(surface, curve.subs(t))?;
            let value = if periodic_u { uv.x } else { uv.y };
            if let Some(previous) = previous {
                total += wrap_period(value - previous, period);
            }
            previous = Some(value);
        }
    }
    Some((total.abs() - period).abs() <= period * 0.25)
}

fn surface_seam_edge<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    surface: &S,
    from: &Vertex<Point3>,
    to: &Vertex<Point3>,
    uv_from: Point2,
    uv_to: Point2,
    periodic: Option<(bool, f64)>,
) -> Option<Edge<Point3, C>> {
    // On ruled analytic surfaces (cylinders, cones), a meridian seam is a
    // straight 3D line; using an exact degree-1 B-spline avoids parameter-curve
    // projection misses in downstream Booleans.
    let p0 = from.point();
    let p1 = to.point();
    if p0.distance(p1) > TOLERANCE {
        let mid = p0 + (p1 - p0) * 0.5;
        if surface
            .search_nearest_parameter(
                mid,
                Some(((uv_from.x + uv_to.x) * 0.5, (uv_from.y + uv_to.y) * 0.5)),
                32,
            )
            .is_some_and(|(u, v)| surface.evaluate(u, v).distance(mid) <= 1.0e-4)
            && let Some(edge) = seam_edge::<C, S>(from, to, surface)
        {
            return Some(edge);
        }
    }
    let mut uv_to = uv_to;
    if let Some((periodic_u, period)) = periodic {
        if periodic_u {
            uv_to.x = uv_from.x + wrap_period(uv_to.x - uv_from.x, period);
        } else {
            uv_to.y = uv_from.y + wrap_period(uv_to.y - uv_from.y, period);
        }
    }
    let curve = C::try_from(ParameterCurve::new(Line(uv_from, uv_to), surface.clone())).ok()?;
    Edge::try_new(from, to, curve).ok()
}

#[derive(Clone, Copy)]
struct TubeSeamPair {
    outer: usize,
    hole: usize,
}

/// Finds two clean periodic coordinates `(p_a, p_b)` inside the largest free
/// angular gap outside `hole_spans`, so a periodic tube with holes can always
/// be cut into two disk-like faces without crossing any hole.
fn free_periodic_seam_angles(hole_spans: &[(f64, f64, f64)], period: f64) -> Option<(f64, f64)> {
    let pad = period * 0.02;
    let mut intervals: Vec<(f64, f64)> = Vec::new();
    for &(lo, hi, _) in hole_spans {
        let a = (lo - pad).rem_euclid(period);
        let b = (hi + pad).rem_euclid(period);
        if hi - lo + 2.0 * pad >= period * 0.98 {
            return None;
        }
        if a <= b {
            intervals.push((a, b));
        } else {
            intervals.push((a, period));
            intervals.push((0.0, b));
        }
    }
    if intervals.is_empty() {
        return Some((0.0, period * 0.5));
    }
    intervals.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (a, b) in intervals {
        if let Some(last) = merged.last_mut()
            && a <= last.1
        {
            last.1 = last.1.max(b);
        } else {
            merged.push((a, b));
        }
    }
    let mut best_gap: Option<(f64, f64, f64)> = None;
    for pair in merged.windows(2) {
        let start = pair[0].1;
        let end = pair[1].0;
        let len = end - start;
        if best_gap.is_none_or(|(_, _, best_len)| len > best_len) {
            best_gap = Some((start, end, len));
        }
    }
    // Also check wrap-around gap from last.1 to first.0 + period.
    if let (Some(first), Some(last)) = (merged.first(), merged.last()) {
        let start = last.1;
        let end = first.0 + period;
        let len = end - start;
        if best_gap.is_none_or(|(_, _, best_len)| len > best_len) {
            best_gap = Some((start, end, len));
        }
    }
    let (start, _end, len) = best_gap?;
    if len < period * 0.08 {
        return None;
    }
    let p_a = (start + len / 3.0).rem_euclid(period);
    let p_b = (start + 2.0 * len / 3.0).rem_euclid(period);
    Some((p_a, p_b))
}

/// Inserts split vertices along a ring edge cycle, projecting every split
/// vertex onto both incident carrier surfaces (`surface` and the adjacent face
/// sharing that edge) so curved intersections on large radii (`R = 500`) keep
/// exact geometric consistency (`<= TOLERANCE`).
fn project_split_point_on_surfaces<S: ShapeOpsSurface>(
    surface0: &S,
    surface1: Option<&S>,
    raw_pt: Point3,
) -> Point3 {
    // INVARIANT (WHY): Splitting a curved periodic ring edge (such as a Ø1000
    // sphere latitude circle in `acid-6` / multi-component Booleans) at an
    // interior chord parameter `t` can deviate `2e-5..5e-5` from the exact
    // analytic carriers; projecting onto only one carrier moves the vertex off
    // the adjacent planar/curved cap. Project onto the intersection of both
    // incident surfaces (alternating Newton onto `surface0` and `surface1`) so
    // both `Edge::is_geometric_consistent` and `Face::is_geometric_consistent`
    // hold to `< 1e-12`. Guarded by
    // `stage3a_boolean_deep_cuts::multi_component_sphere_cut_preserves_all_solids`.
    const SPLIT_PROJ_EPS: f64 = 1.0e-12;
    let project_one = |s: &S, p: Point3| -> Option<(Point3, Vector3)> {
        let (u, v) = s.search_nearest_parameter(p, None, 100)?;
        Some((s.evaluate(u, v), s.normal(u, v)))
    };
    let mut pt = raw_pt;
    match surface1 {
        Some(s1) => {
            for _ in 0..8 {
                let Some((q0, n0_raw)) = project_one(surface0, pt) else {
                    break;
                };
                let Some((q1, n1_raw)) = project_one(s1, pt) else {
                    break;
                };
                if q0.distance(pt) <= SPLIT_PROJ_EPS && q1.distance(pt) <= SPLIT_PROJ_EPS {
                    break;
                }
                let l0 = n0_raw.magnitude();
                let l1 = n1_raw.magnitude();
                if l0 <= 1.0e-12 || l1 <= 1.0e-12 {
                    break;
                }
                let n0 = n0_raw / l0;
                let n1 = n1_raw / l1;
                let c = n0.dot(n1);
                let det = 1.0 - c * c;
                if det <= 1.0e-8 {
                    pt = q0.midpoint(q1);
                    break;
                }
                let r0 = (q0 - pt).dot(n0);
                let r1 = (q1 - pt).dot(n1);
                let alpha = (r0 - c * r1) / det;
                let beta = (r1 - c * r0) / det;
                let step = n0 * alpha + n1 * beta;
                if !step.x.is_finite() || !step.y.is_finite() || !step.z.is_finite() {
                    break;
                }
                pt += step;
            }
        }
        None => {
            if let Some((q0, _)) = project_one(surface0, pt) {
                pt = q0;
            }
        }
    }
    if pt.distance(raw_pt) <= TOLERANCE * 200.0 {
        pt
    } else {
        raw_pt
    }
}

fn split_curve_at_surface_point<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    curve: &mut C,
    t: f64,
    from_pt: Point3,
    back_pt: Point3,
    surface: &S,
    other_surface: Option<&S>,
) -> (C, Vertex<Point3>) {
    let mut tail = curve.cut(t);
    let raw_pt = curve.back();
    let exact_pt = project_split_point_on_surfaces(surface, other_surface, raw_pt);
    if exact_pt.distance(raw_pt) > 1.0e-12 {
        curve.snap_endpoints(from_pt, exact_pt);
        tail.snap_endpoints(exact_pt, back_pt);
    }
    (tail, Vertex::new(exact_pt))
}

#[allow(clippy::too_many_arguments)]
fn insert_ring_split_vertices<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    edges: &[Edge<Point3, C>],
    face_id: FaceId<S>,
    surface: &S,
    edge_surfaces: &HashMap<EdgeId<C>, Vec<(FaceId<S>, S)>>,
    periodic_u: bool,
    period: f64,
    target_angles: &[f64],
    edge_splits: &mut HashMap<EdgeId<C>, Vec<Edge<Point3, C>>>,
) -> Option<Vec<Edge<Point3, C>>> {
    let periodic_coord = |uv: Point2| if periodic_u { uv.x } else { uv.y };
    let other_coord = |uv: Point2| if periodic_u { uv.y } else { uv.x };
    let first_uv = point_uv(surface, edges.first()?.front().point())?;
    let ring_other = other_coord(first_uv);
    let mut result: Vec<Edge<Point3, C>> = Vec::with_capacity(edges.len() + target_angles.len());
    for edge in edges {
        let abs_curve = edge.curve();
        let (t0, t1) = abs_curve.range_tuple();
        let mut hits: Vec<(f64, Point3)> = Vec::new();
        for &angle in target_angles {
            let pt = if periodic_u {
                surface.evaluate(angle, ring_other)
            } else {
                surface.evaluate(ring_other, angle)
            };
            if pt.distance(edge.absolute_front().point()) <= TOLERANCE * 100.0
                || pt.distance(edge.absolute_back().point()) <= TOLERANCE * 100.0
            {
                continue;
            }
            if let Some(t) = abs_curve.search_nearest_parameter(pt, None, 100)
                && t > t0 + TOLERANCE
                && t < t1 - TOLERANCE
                && abs_curve.subs(t).distance(pt) <= TOLERANCE * 100.0
                && !hits
                    .iter()
                    .any(|(_, known)| known.distance(pt) <= TOLERANCE * 100.0)
            {
                let uv = point_uv(surface, abs_curve.subs(t))?;
                if wrap_period(periodic_coord(uv) - angle, period).abs() <= period * 0.01 {
                    hits.push((t, abs_curve.subs(t)));
                }
            }
        }
        if hits.is_empty() {
            result.push(edge.clone());
            continue;
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut rest = abs_curve;
        let mut from = edge.absolute_front().clone();
        let mut pieces: Vec<Edge<Point3, C>> = Vec::with_capacity(hits.len() + 1);
        for (_, pt) in hits {
            let t = rest.search_nearest_parameter(pt, None, 100)?;
            let (rt0, rt1) = rest.range_tuple();
            if t <= rt0 || t >= rt1 {
                continue;
            }
            let other_surface = edge_surfaces
                .get(&edge.id())
                .and_then(|list| list.iter().find(|(fid, _)| *fid != face_id).map(|(_, s)| s));
            let (tail, v) = split_curve_at_surface_point(
                &mut rest,
                t,
                from.point(),
                edge.absolute_back().point(),
                surface,
                other_surface,
            );
            let piece = Edge::try_new(&from, &v, rest).ok()?;
            pieces.push(piece);
            from = v;
            rest = tail;
        }
        let last = Edge::try_new(&from, edge.absolute_back(), rest).ok()?;
        pieces.push(last);
        if pieces.len() >= 2 {
            edge_splits.insert(edge.id(), pieces.clone());
            if edge.orientation() {
                result.extend(pieces);
            } else {
                result.extend(pieces.into_iter().rev().map(|e| e.inverse()));
            }
        } else {
            result.push(edge.clone());
        }
    }
    Some(result)
}

fn split_periodic_tube_face<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
    wires: &[Wire<Point3, C>],
    surface: &S,
    edge_surfaces: &HashMap<EdgeId<C>, Vec<(FaceId<S>, S)>>,
    tol: f64,
    edge_splits: &mut HashMap<EdgeId<C>, Vec<Edge<Point3, C>>>,
) -> Option<Vec<Face<Point3, C, S>>> {
    if wires.len() < 2 {
        return None;
    }
    let periodic = surface
        .period_u()
        .map(|period| (true, period))
        .or_else(|| surface.period_v().map(|period| (false, period)))?;
    let (periodic_u, period) = periodic;
    if period <= 0.0 || !period.is_finite() {
        return None;
    }
    let mut ring_wires: Vec<&Wire<Point3, C>> = Vec::with_capacity(2);
    let mut hole_wires: Vec<&Wire<Point3, C>> = Vec::new();
    for wire in wires {
        if loop_wraps_period::<C, S>(wire, surface, periodic_u, period)? {
            ring_wires.push(wire);
        } else {
            hole_wires.push(wire);
        }
    }
    if ring_wires.len() != 2 {
        return None;
    }
    let loops: Vec<Vec<Edge<Point3, C>>> = ring_wires
        .iter()
        .map(|wire| wire.iter().cloned().collect())
        .collect();
    if loops
        .iter()
        .any(|edges| edges.len() < 2 || !valid_cycle(edges))
    {
        return None;
    }
    let uvs: Vec<Vec<Point2>> = loops
        .iter()
        .map(|edges| {
            edges
                .iter()
                .map(|edge| point_uv(surface, edge.front().point()))
                .collect::<Option<Vec<_>>>()
        })
        .collect::<Option<Vec<_>>>()?;
    let periodic_coord = |uv: Point2| if periodic_u { uv.x } else { uv.y };
    let other_coord = |uv: Point2| if periodic_u { uv.y } else { uv.x };
    // Compute each contractible hole's unwrapped periodic interval so seam
    // cuts avoid crossing any hole.
    let hole_spans: Vec<(f64, f64, f64)> = hole_wires
        .iter()
        .map(|wire| {
            let mut prev: Option<f64> = None;
            let mut min_p = f64::INFINITY;
            let mut max_p = f64::NEG_INFINITY;
            for edge in wire.edge_iter() {
                let curve = edge.oriented_curve();
                let (t0, t1) = curve.range_tuple();
                for k in 0..=8 {
                    let t = t0 + (t1 - t0) * (k as f64 / 8.0);
                    let uv = point_uv(surface, curve.subs(t))?;
                    let raw = periodic_coord(uv);
                    let val = match prev {
                        Some(p) => p + wrap_period(raw - p, period),
                        None => raw,
                    };
                    prev = Some(val);
                    min_p = min_p.min(val);
                    max_p = max_p.max(val);
                }
            }
            let mid = 0.5 * (min_p + max_p);
            Some((min_p, max_p, mid))
        })
        .collect::<Option<Vec<_>>>()?;
    let seam_hits_hole = |p_seam: f64| -> bool {
        let pad = period * 0.01;
        hole_spans.iter().any(|&(lo, hi, mid)| {
            let shifted = mid + wrap_period(p_seam - mid, period);
            shifted >= lo - pad && shifted <= hi + pad
        })
    };
    // When a periodic tube carries a single contractible hole, cut it along
    // three UV meridians (one opposite seam + two seams from the hole's
    // lowest/highest axial vertices to the two rings) into two zero-hole
    // topological disks so UV triangulation never wraps a hole across `0 / 2pi`.
    if hole_wires.len() == 1
        && let Some(disks) = split_punctured_tube_into_two_disks(
            face,
            &loops,
            hole_wires[0],
            &hole_spans,
            surface,
            edge_surfaces,
            periodic_u,
            period,
            edge_splits,
        )
    {
        return Some(disks);
    }
    let find_best_seams = |loops: &[Vec<Edge<Point3, C>>],
                           uvs: &[Vec<Point2>]|
     -> Option<(TubeSeamPair, TubeSeamPair)> {
        let seam_grazes_ring_vertex = |p_seam: f64, o_lo: f64, o_hi: f64| -> bool {
            let pad = period * 0.015;
            uvs.iter().any(|ring| {
                ring.iter().any(|&uv| {
                    let o = other_coord(uv);
                    o > o_lo + tol
                        && o < o_hi - tol
                        && wrap_period(periodic_coord(uv) - p_seam, period).abs() <= pad
                })
            })
        };
        let candidates: Vec<(usize, usize, f64)> = (0..loops[0].len())
            .flat_map(|i| {
                (0..loops[1].len()).filter_map(move |j| {
                    let a = uvs[0][i];
                    let b = uvs[1][j];
                    let oa = other_coord(a);
                    let ob = other_coord(b);
                    let other_delta = (oa - ob).abs();
                    if other_delta <= tol {
                        return None;
                    }
                    let delta = wrap_period(periodic_coord(a) - periodic_coord(b), period).abs();
                    let mid_p = periodic_coord(a)
                        + 0.5 * wrap_period(periodic_coord(b) - periodic_coord(a), period);
                    if seam_hits_hole(mid_p)
                        || seam_grazes_ring_vertex(mid_p, oa.min(ob), oa.max(ob))
                    {
                        return None;
                    }
                    Some((i, j, delta))
                })
            })
            .collect();
        let mut best: Option<(TubeSeamPair, TubeSeamPair, f64)> = None;
        for &(i0, j0, score0) in &candidates {
            for &(i1, j1, score1) in &candidates {
                if i0 == i1 || j0 == j1 {
                    continue;
                }
                let sep = wrap_period(
                    periodic_coord(uvs[0][i0]) - periodic_coord(uvs[0][i1]),
                    period,
                )
                .abs();
                if sep < period * 0.05 {
                    continue;
                }
                let score = score0 + score1 - sep;
                if best.is_none_or(|(_, _, known)| score < known) {
                    best = Some((
                        TubeSeamPair {
                            outer: i0,
                            hole: j0,
                        },
                        TubeSeamPair {
                            outer: i1,
                            hole: j1,
                        },
                        score,
                    ));
                }
            }
        }
        best.map(|(a, b, _)| (a, b))
    };
    let mut loops = loops;
    let mut uvs = uvs;
    let aligned_seams = |loops: &[Vec<Edge<Point3, C>>],
                         uvs: &[Vec<Point2>]|
     -> Option<(TubeSeamPair, TubeSeamPair)> {
        let seams = find_best_seams(loops, uvs)?;
        let d0 = wrap_period(
            periodic_coord(uvs[0][seams.0.outer]) - periodic_coord(uvs[1][seams.0.hole]),
            period,
        )
        .abs();
        let d1 = wrap_period(
            periodic_coord(uvs[0][seams.1.outer]) - periodic_coord(uvs[1][seams.1.hole]),
            period,
        )
        .abs();
        (d0 <= 1.0e-5 && d1 <= 1.0e-5).then_some(seams)
    };
    let best_seams = match aligned_seams(&loops, &uvs) {
        Some(seams) => seams,
        None => {
            // Pick two clean seam angles (either avoiding any notched/repeated-u
            // vertices when there are no holes, or in the largest free gap
            // outside all holes) and split both rings at those exact angles so
            // the meridian seams have zero periodic twist (exact straight lines
            // on cylinders and cones).
            let angles = if hole_spans.is_empty() && loops[0].len() >= 2 {
                let mut notch_spans: Vec<(f64, f64, f64)> = Vec::new();
                for ring_uvs in &uvs {
                    if ring_uvs.len() > 2 {
                        for i in 0..ring_uvs.len() {
                            let pi = periodic_coord(ring_uvs[i]).rem_euclid(period);
                            let oi = other_coord(ring_uvs[i]);
                            for uv_j in ring_uvs.iter().skip(i + 1) {
                                let pj = periodic_coord(*uv_j).rem_euclid(period);
                                let oj = other_coord(*uv_j);
                                if wrap_period(pi - pj, period).abs() <= period * 0.02
                                    && (oi - oj).abs() > tol
                                {
                                    let lo = pi - period * 0.03;
                                    let hi = pi + period * 0.03;
                                    notch_spans.push((lo, hi, pi));
                                }
                            }
                        }
                    }
                }
                // INVARIANT (WHY): Avoid placing meridian seam cuts through
                // repeated-periodic-coordinate vertices of a notched ring so
                // the split creates clean disk cells instead of degenerate
                // zero-span seams. Guarded by
                // `stage2f_1b_boolean_seam::root_a_acid1_acid11_revolve_ring_seam_notch`.
                if !notch_spans.is_empty() {
                    free_periodic_seam_angles(&notch_spans, period)
                } else {
                    // Prefer angles from the ring with more vertices (e.g. an
                    // already-split shared ring) so shared boundaries are never
                    // re-split at different angles.
                    let ref_uvs = if loops[1].len() > loops[0].len() {
                        &uvs[1]
                    } else {
                        &uvs[0]
                    };
                    let p0 = periodic_coord(ref_uvs[0]).rem_euclid(period);
                    let p1 = (p0 + 0.5 * period).rem_euclid(period);
                    Some((p0, p1))
                }
            } else {
                free_periodic_seam_angles(&hole_spans, period)
            };
            let split_attempt = angles.and_then(|(p_a, p_b)| {
                let mut local_splits: HashMap<EdgeId<C>, Vec<Edge<Point3, C>>> = HashMap::default();
                let ring0 = insert_ring_split_vertices(
                    &loops[0],
                    face.id(),
                    surface,
                    edge_surfaces,
                    periodic_u,
                    period,
                    &[p_a, p_b],
                    &mut local_splits,
                )?;
                let ring1 = insert_ring_split_vertices(
                    &loops[1],
                    face.id(),
                    surface,
                    edge_surfaces,
                    periodic_u,
                    period,
                    &[p_a, p_b],
                    &mut local_splits,
                )?;
                let new_loops = vec![ring0, ring1];
                let new_uvs = new_loops
                    .iter()
                    .map(|edges| {
                        edges
                            .iter()
                            .map(|edge| point_uv(surface, edge.front().point()))
                            .collect::<Option<Vec<_>>>()
                    })
                    .collect::<Option<Vec<_>>>()?;
                let seams = find_best_seams(&new_loops, &new_uvs)?;
                Some((new_loops, new_uvs, seams, local_splits))
            });
            match split_attempt {
                Some((new_loops, new_uvs, seams, local_splits)) => {
                    loops = new_loops;
                    uvs = new_uvs;
                    edge_splits.extend(local_splits);
                    seams
                }
                None => find_best_seams(&loops, &uvs)?,
            }
        }
    };
    let (
        TubeSeamPair {
            outer: i0,
            hole: j0,
        },
        TubeSeamPair {
            outer: i1,
            hole: j1,
        },
    ) = best_seams;
    let seam_a = surface_seam_edge::<C, S>(
        surface,
        loops[0][i0].front(),
        loops[1][j0].front(),
        uvs[0][i0],
        uvs[1][j0],
        Some((periodic_u, period)),
    )?;
    let seam_b = surface_seam_edge::<C, S>(
        surface,
        loops[0][i1].front(),
        loops[1][j1].front(),
        uvs[0][i1],
        uvs[1][j1],
        Some((periodic_u, period)),
    )?;
    let cycle_a = arc(&loops[0], i0, i1)
        .into_iter()
        .chain(std::iter::once(seam_b.clone()))
        .chain(arc(&loops[1], j1, j0))
        .chain(std::iter::once(seam_a.inverse()))
        .collect::<Vec<_>>();
    let cycle_b = arc(&loops[0], i1, i0)
        .into_iter()
        .chain(std::iter::once(seam_a))
        .chain(arc(&loops[1], j0, j1))
        .chain(std::iter::once(seam_b.inverse()))
        .collect::<Vec<_>>();
    if !valid_cycle(&cycle_a) || !valid_cycle(&cycle_b) {
        return None;
    }
    let mut holes_a: Vec<Wire<Point3, C>> = Vec::new();
    let mut holes_b: Vec<Wire<Point3, C>> = Vec::new();
    if !hole_wires.is_empty() {
        // Check which arc (`cycle_a` vs `cycle_b`) spans each hole's periodic midpoint.
        let p0 = periodic_coord(uvs[0][i0]).rem_euclid(period);
        let p1 = periodic_coord(uvs[0][i1]).rem_euclid(period);
        // Compute midpoint of `arc(&loops[0], i0, i1)` in periodic coordinate.
        let arc_a_sample = {
            let e = &loops[0][i0];
            let c = e.oriented_curve();
            let (t0, t1) = c.range_tuple();
            let uv = point_uv(surface, c.subs(0.5 * (t0 + t1)))?;
            periodic_coord(uv).rem_euclid(period)
        };
        let in_ccw_arc = |start: f64, end: f64, val: f64| -> bool {
            let span = (end - start).rem_euclid(period);
            let offset = (val - start).rem_euclid(period);
            offset <= span
        };
        let a_is_ccw = in_ccw_arc(p0, p1, arc_a_sample);
        for (wire, &(_, _, mid)) in hole_wires.iter().zip(hole_spans.iter()) {
            let m = mid.rem_euclid(period);
            let in_a = if a_is_ccw {
                in_ccw_arc(p0, p1, m)
            } else {
                in_ccw_arc(p1, p0, m)
            };
            if in_a {
                holes_a.push((*wire).clone());
            } else {
                holes_b.push((*wire).clone());
            }
        }
    }
    let surface = face.surface();
    let make_face = |outer: Vec<Edge<Point3, C>>, holes: Vec<Wire<Point3, C>>| {
        let mut all_wires = Vec::with_capacity(1 + holes.len());
        all_wires.push(outer.into_iter().collect());
        all_wires.extend(holes);
        let mut f = Face::new_unchecked(all_wires, surface.clone());
        if !face.orientation() {
            f.invert();
        }
        f
    };
    Some(vec![
        make_face(cycle_a, holes_a),
        make_face(cycle_b, holes_b),
    ])
}

/// Splits a periodic tube with one contractible hole into two single-wire
/// zero-hole disk faces using three UV meridian seams.
#[allow(clippy::too_many_arguments)]
fn split_punctured_tube_into_two_disks<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
    rings: &[Vec<Edge<Point3, C>>],
    hole_wire: &Wire<Point3, C>,
    hole_spans: &[(f64, f64, f64)],
    surface: &S,
    edge_surfaces: &HashMap<EdgeId<C>, Vec<(FaceId<S>, S)>>,
    periodic_u: bool,
    period: f64,
    edge_splits: &mut HashMap<EdgeId<C>, Vec<Edge<Point3, C>>>,
) -> Option<Vec<Face<Point3, C, S>>> {
    let periodic_coord = |uv: Point2| if periodic_u { uv.x } else { uv.y };
    let other_coord = |uv: Point2| if periodic_u { uv.y } else { uv.x };
    let (p_a, p_b) = free_periodic_seam_angles(hole_spans, period)?;
    let p_opp = (p_a + 0.5 * wrap_period(p_b - p_a, period)).rem_euclid(period);

    // Ensure the hole wire has at least two vertices (split single-edge closed loop at midpoint).
    let hole_edges_raw: Vec<Edge<Point3, C>> = hole_wire.iter().cloned().collect();
    if hole_edges_raw.is_empty() {
        return None;
    }
    let hole_edges: Vec<Edge<Point3, C>> = if hole_edges_raw.len() == 1 {
        let edge = &hole_edges_raw[0];
        let mut curve = edge.curve();
        let (t0, t1) = curve.range_tuple();
        let mid_t = 0.5 * (t0 + t1);
        let (tail, mid_v) = split_curve_at_surface_point(
            &mut curve,
            mid_t,
            edge.absolute_front().point(),
            edge.absolute_back().point(),
            surface,
            None,
        );
        let e0 = Edge::try_new(edge.absolute_front(), &mid_v, curve).ok()?;
        let e1 = Edge::try_new(&mid_v, edge.absolute_back(), tail).ok()?;
        let pieces = vec![e0, e1];
        edge_splits.insert(edge.id(), pieces.clone());
        if edge.orientation() {
            pieces
        } else {
            pieces.into_iter().rev().map(|e| e.inverse()).collect()
        }
    } else {
        hole_edges_raw
    };
    if !valid_cycle(&hole_edges) {
        return None;
    }

    let hole_uvs: Vec<Point2> = hole_edges
        .iter()
        .map(|e| point_uv(surface, e.front().point()))
        .collect::<Option<Vec<_>>>()?;
    let r0_other = other_coord(point_uv(surface, rings[0][0].front().point())?);
    let r1_other = other_coord(point_uv(surface, rings[1][0].front().point())?);

    // Pick hole vertex closest to ring0 and hole vertex closest to ring1.
    let (h0_idx, _) = hole_uvs.iter().enumerate().min_by(|a, b| {
        (other_coord(*a.1) - r0_other)
            .abs()
            .total_cmp(&(other_coord(*b.1) - r0_other).abs())
    })?;
    let (h1_idx, _) = hole_uvs
        .iter()
        .enumerate()
        .filter(|&(idx, _)| idx != h0_idx)
        .min_by(|a, b| {
            (other_coord(*a.1) - r1_other)
                .abs()
                .total_cmp(&(other_coord(*b.1) - r1_other).abs())
        })?;

    let p_h0 = periodic_coord(hole_uvs[h0_idx]).rem_euclid(period);
    let p_h1 = periodic_coord(hole_uvs[h1_idx]).rem_euclid(period);
    let mut local_splits: HashMap<EdgeId<C>, Vec<Edge<Point3, C>>> = HashMap::default();
    let ring0 = insert_ring_split_vertices(
        &rings[0],
        face.id(),
        surface,
        edge_surfaces,
        periodic_u,
        period,
        &[p_opp, p_h0],
        &mut local_splits,
    )?;
    let ring1 = insert_ring_split_vertices(
        &rings[1],
        face.id(),
        surface,
        edge_surfaces,
        periodic_u,
        period,
        &[p_opp, p_h1],
        &mut local_splits,
    )?;
    let uvs0: Vec<Point2> = ring0
        .iter()
        .map(|e| point_uv(surface, e.front().point()))
        .collect::<Option<Vec<_>>>()?;
    let uvs1: Vec<Point2> = ring1
        .iter()
        .map(|e| point_uv(surface, e.front().point()))
        .collect::<Option<Vec<_>>>()?;

    let nearest_idx = |uvs: &[Point2], target_p: f64| -> Option<usize> {
        uvs.iter()
            .enumerate()
            .min_by(|a, b| {
                wrap_period(periodic_coord(*a.1) - target_p, period)
                    .abs()
                    .total_cmp(&wrap_period(periodic_coord(*b.1) - target_p, period).abs())
            })
            .map(|(i, _)| i)
    };
    let r0_opp = nearest_idx(&uvs0, p_opp)?;
    let r0_h0 = nearest_idx(&uvs0, p_h0)?;
    let r1_opp = nearest_idx(&uvs1, p_opp)?;
    let r1_h1 = nearest_idx(&uvs1, p_h1)?;
    if r0_opp == r0_h0 || r1_opp == r1_h1 {
        return None;
    }

    let seam_opp = surface_seam_edge::<C, S>(
        surface,
        ring0[r0_opp].front(),
        ring1[r1_opp].front(),
        uvs0[r0_opp],
        uvs1[r1_opp],
        Some((periodic_u, period)),
    )?;
    let seam_h0 = surface_seam_edge::<C, S>(
        surface,
        ring0[r0_h0].front(),
        hole_edges[h0_idx].front(),
        uvs0[r0_h0],
        hole_uvs[h0_idx],
        Some((periodic_u, period)),
    )?;
    let seam_h1 = surface_seam_edge::<C, S>(
        surface,
        hole_edges[h1_idx].front(),
        ring1[r1_h1].front(),
        hole_uvs[h1_idx],
        uvs1[r1_h1],
        Some((periodic_u, period)),
    )?;

    type EdgeCycle<C> = Vec<Edge<Point3, C>>;
    // Build two zero-hole cycles; try both hole arc assignments and keep the valid pair.
    let build_pair = |swap_hole: bool| -> Option<(EdgeCycle<C>, EdgeCycle<C>)> {
        let (hole_a, hole_b) = if swap_hole {
            (
                arc(&hole_edges, h1_idx, h0_idx)
                    .into_iter()
                    .rev()
                    .map(|e| e.inverse())
                    .collect::<Vec<_>>(),
                arc(&hole_edges, h0_idx, h1_idx)
                    .into_iter()
                    .rev()
                    .map(|e| e.inverse())
                    .collect::<Vec<_>>(),
            )
        } else {
            (
                arc(&hole_edges, h0_idx, h1_idx),
                arc(&hole_edges, h1_idx, h0_idx),
            )
        };
        let cycle_a: Vec<Edge<Point3, C>> = arc(&ring0, r0_opp, r0_h0)
            .into_iter()
            .chain(std::iter::once(seam_h0.clone()))
            .chain(hole_a)
            .chain(std::iter::once(seam_h1.clone()))
            .chain(arc(&ring1, r1_h1, r1_opp))
            .chain(std::iter::once(seam_opp.inverse()))
            .collect();
        let cycle_b: Vec<Edge<Point3, C>> = arc(&ring0, r0_h0, r0_opp)
            .into_iter()
            .chain(std::iter::once(seam_opp.clone()))
            .chain(arc(&ring1, r1_opp, r1_h1))
            .chain(std::iter::once(seam_h1.inverse()))
            .chain(hole_b)
            .chain(std::iter::once(seam_h0.inverse()))
            .collect();
        (valid_cycle(&cycle_a) && valid_cycle(&cycle_b)).then_some((cycle_a, cycle_b))
    };
    let (cycle_a, cycle_b) = build_pair(false)?;
    edge_splits.extend(local_splits);
    let surf = face.surface();
    Some(vec![
        region_face(
            Region {
                outer: cycle_a,
                holes: Vec::new(),
            },
            surf.clone(),
            face.orientation(),
        ),
        region_face(
            Region {
                outer: cycle_b,
                holes: Vec::new(),
            },
            surf,
            face.orientation(),
        ),
    ])
}

fn arc<C: Clone>(edges: &[Edge<Point3, C>], start: usize, end: usize) -> Vec<Edge<Point3, C>> {
    let n = edges.len();
    let mut result = Vec::new();
    let mut i = start % n;
    while i != end % n {
        result.push(edges[i].clone());
        i = (i + 1) % n;
    }
    result
}

fn choose_seams<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    region: &Region<C>,
    hole_index: usize,
    frame: &Frame2,
    tol: f64,
) -> Option<(usize, usize, usize, usize)> {
    let hole = &region.holes[hole_index];
    let outer_vertices = cycle_vertices(&region.outer);
    let hole_vertices = cycle_vertices(hole);
    if outer_vertices.len() < 2 || hole_vertices.len() < 2 {
        return None;
    }
    let outer_points: Vec<Point2> = outer_vertices
        .iter()
        .map(|v| frame.flat(v.point()))
        .collect();
    let hole_points: Vec<Point2> = hole_vertices
        .iter()
        .map(|v| frame.flat(v.point()))
        .collect();
    let outer_polygon = cycle_polygon(&region.outer, frame, tol);
    let hole_polygons: Vec<Vec<Point2>> = region
        .holes
        .iter()
        .map(|cycle| cycle_polygon(cycle, frame, tol))
        .collect();
    let mut boundary_segments_list: Vec<(Point2, Point2)> = Vec::new();
    for polygon in std::iter::once(&outer_polygon).chain(hole_polygons.iter()) {
        polygon.iter().enumerate().for_each(|(i, &a)| {
            let b = polygon[(i + 1) % polygon.len()];
            boundary_segments_list.push((a, b));
        });
    }
    let in_material = |p: Point2| -> bool {
        point_in_polygon(&outer_polygon, p)
            && !hole_polygons.iter().any(|hole| point_in_polygon(hole, p))
    };
    // The seam must stay inside the face material and must not cross boundary
    // curves. (Checking only straight-segment crossings misses a seam passing
    // exactly through an existing boundary vertex; the material probes catch
    // that case as well.)
    let seam_ok = |s0: Point2, s1: Point2| -> bool {
        if s0.distance(s1) <= tol {
            return false;
        }
        if [0.05, 0.25, 0.5, 0.75, 0.95].iter().any(|&t| {
            let probe = s0 + (s1 - s0) * t;
            if !in_material(probe) {
                return true;
            }
            boundary_segments_list
                .iter()
                .any(|&(a, b)| segment_distance(probe, a, b) <= tol)
        }) {
            return false;
        }
        boundary_segments_list
            .iter()
            .all(|&(a, b)| !segments_cross_clearance(s0, s1, a, b, tol * 4.0))
    };
    let mut valid_seams: Vec<(f64, usize, usize)> = Vec::new();
    for (oi, &a0) in outer_points.iter().enumerate() {
        for (hi, &a1) in hole_points.iter().enumerate() {
            if seam_ok(a0, a1) {
                valid_seams.push((a0.distance(a1), oi, hi));
            }
        }
    }
    valid_seams.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });
    for idx_a in 0..valid_seams.len() {
        let (_, oi, hi) = valid_seams[idx_a];
        let a0 = outer_points[oi];
        let a1 = hole_points[hi];
        for &(_, oj, hj) in valid_seams.iter().skip(idx_a + 1) {
            if oi == oj || hi == hj {
                continue;
            }
            let b0 = outer_points[oj];
            let b1 = hole_points[hj];
            if !segments_cross(a0, a1, b0, b1) {
                return Some((oi, oj, hi, hj));
            }
        }
    }
    None
}

fn split_region<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    region: Region<C>,
    surface: &S,
    frame: &Frame2,
    tol: f64,
) -> Option<Vec<Region<C>>> {
    if region.holes.is_empty() {
        return valid_cycle(&region.outer).then_some(vec![region]);
    }
    if !valid_cycle(&region.outer) || region.holes.iter().any(|hole| !valid_cycle(hole)) {
        return None;
    }
    let (hole_index, (oi, oj, hi, hj)) = (0..region.holes.len()).find_map(|hole_index| {
        choose_seams(&region, hole_index, frame, tol).map(|seams| (hole_index, seams))
    })?;
    let hole = &region.holes[hole_index];
    let seam_a = seam_edge::<C, S>(region.outer[oi].front(), hole[hi].front(), surface)?;
    let seam_b = seam_edge::<C, S>(region.outer[oj].front(), hole[hj].front(), surface)?;
    let cycle_a = arc(&region.outer, oi, oj)
        .into_iter()
        .chain(std::iter::once(seam_b.clone()))
        .chain(arc(hole, hj, hi))
        .chain(std::iter::once(seam_a.inverse()))
        .collect::<Vec<_>>();
    let cycle_b = arc(&region.outer, oj, oi)
        .into_iter()
        .chain(std::iter::once(seam_a.clone()))
        .chain(arc(hole, hi, hj))
        .chain(std::iter::once(seam_b.inverse()))
        .collect::<Vec<_>>();
    let polygon_a = cycle_polygon(&cycle_a, frame, tol);
    let polygon_b = cycle_polygon(&cycle_b, frame, tol);
    if polygon_a.len() < 3 || polygon_b.len() < 3 {
        return None;
    }
    let mut a = Region {
        outer: cycle_a,
        holes: Vec::new(),
    };
    let mut b = Region {
        outer: cycle_b,
        holes: Vec::new(),
    };
    for (index, other) in region.holes.iter().enumerate() {
        if index == hole_index {
            continue;
        }
        let polygon = cycle_polygon(other, frame, tol);
        if polygon.len() < 3 {
            return None;
        }
        let centroid = polygon
            .iter()
            .fold(Vector2::new(0.0, 0.0), |sum, p| sum + p.to_vec())
            / polygon.len() as f64;
        let point = Point2::new(centroid.x, centroid.y);
        if point_on_segments(
            &polygon_a
                .iter()
                .zip(polygon_a.iter().cycle().skip(1))
                .map(|(a, b)| (*a, *b))
                .collect::<Vec<_>>(),
            point,
            tol,
        ) || point_on_segments(
            &polygon_b
                .iter()
                .zip(polygon_b.iter().cycle().skip(1))
                .map(|(a, b)| (*a, *b))
                .collect::<Vec<_>>(),
            point,
            tol,
        ) {
            return None;
        }
        if point_in_polygon(&polygon_a, point) {
            a.holes.push(other.clone());
        } else if point_in_polygon(&polygon_b, point) {
            b.holes.push(other.clone());
        } else {
            return None;
        }
    }
    let mut result = split_region(a, surface, frame, tol)?;
    result.extend(split_region(b, surface, frame, tol)?);
    Some(result)
}

fn region_face<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    region: Region<C>,
    surface: S,
    orientation: bool,
) -> Face<Point3, C, S> {
    let wire: Wire<Point3, C> = region.outer.into_iter().collect();
    let mut face = Face::new_unchecked(vec![wire], surface);
    if !orientation {
        face.invert();
    }
    face
}

/// Unwraps a closed edge cycle into continuous 2D `(u, v)` samples on a
/// periodic surface, returning both the sampled polygon and each vertex's
/// unwrapped `(u, v)` coordinate.
fn unwrap_periodic_cycle<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    edges: &[Edge<Point3, C>],
    surface: &S,
    periodic_u: bool,
    period: f64,
    reference_p: Option<f64>,
) -> Option<(Vec<Point2>, Vec<Point2>)> {
    let periodic_coord = |uv: Point2| if periodic_u { uv.x } else { uv.y };
    let set_periodic = |mut uv: Point2, value: f64| {
        if periodic_u {
            uv.x = value;
        } else {
            uv.y = value;
        }
        uv
    };
    let mut poly: Vec<Point2> = Vec::with_capacity(edges.len() * 8);
    let mut vertex_uvs: Vec<Point2> = Vec::with_capacity(edges.len());
    let mut prev_p: Option<f64> = None;
    for edge in edges {
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        for step in 0..8 {
            let t = t0 + (t1 - t0) * (step as f64 / 8.0);
            let raw = point_uv(surface, curve.subs(t))?;
            let p = match prev_p {
                Some(prev) => prev + wrap_period(periodic_coord(raw) - prev, period),
                None => periodic_coord(raw),
            };
            prev_p = Some(p);
            let uv = set_periodic(raw, p);
            if step == 0 {
                vertex_uvs.push(uv);
            }
            poly.push(uv);
        }
    }
    if let Some(ref_p) = reference_p
        && !poly.is_empty()
    {
        let mean_p = poly.iter().map(|&uv| periodic_coord(uv)).sum::<f64>() / poly.len() as f64;
        let shift = ((ref_p - mean_p) / period).round() * period;
        if shift != 0.0 {
            for uv in &mut poly {
                *uv = set_periodic(*uv, periodic_coord(*uv) + shift);
            }
            for uv in &mut vertex_uvs {
                *uv = set_periodic(*uv, periodic_coord(*uv) + shift);
            }
        }
    }
    Some((poly, vertex_uvs))
}

fn polygon_signed_area_2d(poly: &[Point2]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    (0..n)
        .map(|i| cross2(poly[i].to_vec(), poly[(i + 1) % n].to_vec()))
        .sum::<f64>()
        * 0.5
}

struct MeridianCycleHit {
    edge_index: usize,
    split: Option<(f64, Point3)>,
    uv: Point2,
}

/// Finds and inserts (or reuses) a vertex on `outer` directly along the
/// meridian `periodic == target_p` above (`want_above == true`) or below
/// (`want_above == false`) `ref_other`.
#[allow(clippy::too_many_arguments)]
fn find_or_split_meridian_on_cycle<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    outer: &[Edge<Point3, C>],
    outer_vertex_uvs: &[Point2],
    surface: &S,
    periodic_u: bool,
    period: f64,
    target_p: f64,
    ref_other: f64,
    want_above: bool,
) -> Option<MeridianCycleHit> {
    let periodic_coord = |uv: Point2| if periodic_u { uv.x } else { uv.y };
    let other_coord = |uv: Point2| if periodic_u { uv.y } else { uv.x };
    let make_uv = |p: f64, o: f64| {
        if periodic_u {
            Point2::new(p, o)
        } else {
            Point2::new(o, p)
        }
    };
    let mut best: Option<(f64, MeridianCycleHit)> = None;
    for (ei, edge) in outer.iter().enumerate() {
        let uv_start = outer_vertex_uvs[ei];
        let uv_end_raw = outer_vertex_uvs[(ei + 1) % outer.len()];
        let p0 = periodic_coord(uv_start);
        let p1 = p0 + wrap_period(periodic_coord(uv_end_raw) - p0, period);
        let o0 = other_coord(uv_start);
        let o1 = other_coord(uv_end_raw);
        let lo = p0.min(p1);
        let hi = p0.max(p1);
        let shifted_p = 0.5 * (lo + hi) + wrap_period(target_p - 0.5 * (lo + hi), period);
        if shifted_p < lo - 1.0e-5 || shifted_p > hi + 1.0e-5 {
            continue;
        }
        let span = p1 - p0;
        if span.abs() <= 1.0e-6 {
            continue;
        }
        let frac = ((shifted_p - p0) / span).clamp(0.0, 1.0);
        let est_other = o0 + (o1 - o0) * frac;
        let gap = if want_above {
            est_other - ref_other
        } else {
            ref_other - est_other
        };
        if gap <= 1.0e-6 {
            continue;
        }
        let target_uv = make_uv(shifted_p, est_other);
        let target_pt = surface.evaluate(target_uv.x, target_uv.y);
        // Reuse existing vertex if the meridian hits an endpoint.
        if target_pt.distance(edge.front().point()) <= TOLERANCE * 100.0 {
            if best.as_ref().is_none_or(|b| gap < b.0) {
                best = Some((
                    gap,
                    MeridianCycleHit {
                        edge_index: ei,
                        split: None,
                        uv: uv_start,
                    },
                ));
            }
            continue;
        }
        if target_pt.distance(edge.back().point()) <= TOLERANCE * 100.0 {
            let next_i = (ei + 1) % outer.len();
            if best.as_ref().is_none_or(|b| gap < b.0) {
                best = Some((
                    gap,
                    MeridianCycleHit {
                        edge_index: next_i,
                        split: None,
                        uv: outer_vertex_uvs[next_i],
                    },
                ));
            }
            continue;
        }
        let abs_curve = edge.curve();
        let (ct0, ct1) = abs_curve.range_tuple();
        let hint = if edge.orientation() {
            ct0 + (ct1 - ct0) * frac
        } else {
            ct1 - (ct1 - ct0) * frac
        };
        let t = abs_curve
            .search_nearest_parameter(target_pt, Some(hint), 100)
            .or_else(|| abs_curve.search_nearest_parameter(target_pt, None, 100))?;
        if t <= ct0 + TOLERANCE || t >= ct1 - TOLERANCE {
            continue;
        }
        let on_curve = abs_curve.subs(t);
        let actual_uv = point_uv(surface, on_curve)?;
        if wrap_period(periodic_coord(actual_uv) - target_p, period).abs() > period * 0.01 {
            continue;
        }
        let actual_other = other_coord(actual_uv);
        let actual_gap = if want_above {
            actual_other - ref_other
        } else {
            ref_other - actual_other
        };
        if actual_gap <= 1.0e-6 {
            continue;
        }
        let actual_unwrapped = make_uv(shifted_p, actual_other);
        if best.as_ref().is_none_or(|b| actual_gap < b.0) {
            best = Some((
                actual_gap,
                MeridianCycleHit {
                    edge_index: ei,
                    split: Some((t, on_curve)),
                    uv: actual_unwrapped,
                },
            ));
        }
    }
    best.map(|(_, hit)| hit)
}

/// Recursively splits a non-wrapping periodic curved disk region with inner
/// contractible holes along exact vertical meridian seams into zero-hole disk
/// regions.
fn split_curved_disk_region<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    region: Region<C>,
    surface: &S,
    periodic_u: bool,
    period: f64,
    edge_splits: &mut HashMap<EdgeId<C>, Vec<Edge<Point3, C>>>,
) -> Option<Vec<Region<C>>> {
    if region.holes.is_empty() {
        return valid_cycle(&region.outer).then_some(vec![region]);
    }
    if !valid_cycle(&region.outer) || region.holes.iter().any(|h| !valid_cycle(h)) {
        return None;
    }
    let periodic_coord = |uv: Point2| if periodic_u { uv.x } else { uv.y };
    let other_coord = |uv: Point2| if periodic_u { uv.y } else { uv.x };
    let (outer_poly, outer_vuvs) =
        unwrap_periodic_cycle(&region.outer, surface, periodic_u, period, None)?;
    let outer_p_center = outer_poly.iter().map(|&uv| periodic_coord(uv)).sum::<f64>()
        / outer_poly.len().max(1) as f64;
    let hole_unwrapped: Vec<(Vec<Point2>, Vec<Point2>)> = region
        .holes
        .iter()
        .map(|h| unwrap_periodic_cycle(h, surface, periodic_u, period, Some(outer_p_center)))
        .collect::<Option<Vec<_>>>()?;

    for hole_idx in 0..region.holes.len() {
        let mut hole = region.holes[hole_idx].clone();
        let mut local_splits: HashMap<EdgeId<C>, Vec<Edge<Point3, C>>> = HashMap::default();
        if hole.len() == 1 {
            let edge = &hole[0];
            let mut curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            let mid_t = 0.5 * (t0 + t1);
            let (tail, mid_v) = split_curve_at_surface_point(
                &mut curve,
                mid_t,
                edge.absolute_front().point(),
                edge.absolute_back().point(),
                surface,
                None,
            );
            let e0 = Edge::try_new(edge.absolute_front(), &mid_v, curve).ok()?;
            let e1 = Edge::try_new(&mid_v, edge.absolute_back(), tail).ok()?;
            let pieces = vec![e0, e1];
            local_splits.insert(edge.id(), pieces.clone());
            hole = if edge.orientation() {
                pieces
            } else {
                pieces.into_iter().rev().map(|e| e.inverse()).collect()
            };
        }
        let (_, hole_vuvs) =
            unwrap_periodic_cycle(&hole, surface, periodic_u, period, Some(outer_p_center))?;
        let (h_lo, _) = hole_vuvs
            .iter()
            .enumerate()
            .min_by(|a, b| other_coord(*a.1).total_cmp(&other_coord(*b.1)))?;
        let (h_hi, _) = hole_vuvs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != h_lo)
            .max_by(|a, b| other_coord(*a.1).total_cmp(&other_coord(*b.1)))?;
        let uv_h_lo = hole_vuvs[h_lo];
        let uv_h_hi = hole_vuvs[h_hi];
        let Some(MeridianCycleHit {
            edge_index: lo_ei,
            split: lo_split,
            uv: uv_o_lo,
        }) = find_or_split_meridian_on_cycle(
            &region.outer,
            &outer_vuvs,
            surface,
            periodic_u,
            period,
            periodic_coord(uv_h_lo),
            other_coord(uv_h_lo),
            false,
        )
        else {
            continue;
        };
        let Some(MeridianCycleHit {
            edge_index: hi_ei,
            split: hi_split,
            uv: uv_o_hi,
        }) = find_or_split_meridian_on_cycle(
            &region.outer,
            &outer_vuvs,
            surface,
            periodic_u,
            period,
            periodic_coord(uv_h_hi),
            other_coord(uv_h_hi),
            true,
        )
        else {
            continue;
        };
        // Reject this hole if either vertical meridian seam intersects any
        // other hole polygon, the outer boundary, or this hole's interior.
        let seam_crosses_cycle = |a: Point2, b: Point2, poly: &[Point2]| -> bool {
            poly.len() >= 2
                && (0..poly.len()).any(|k| {
                    segments_cross_clearance(a, b, poly[k], poly[(k + 1) % poly.len()], TOLERANCE)
                })
        };
        let seam_hits_other_hole = |a: Point2, b: Point2| -> bool {
            hole_unwrapped.iter().enumerate().any(|(idx, (poly, _))| {
                if idx == hole_idx || poly.len() < 3 {
                    return false;
                }
                let hits_edge = (0..poly.len())
                    .any(|k| segments_cross(a, b, poly[k], poly[(k + 1) % poly.len()]));
                let hits_interior = [0.25, 0.5, 0.75]
                    .into_iter()
                    .any(|t| point_in_polygon(poly, a + (b - a) * t));
                hits_edge || hits_interior
            })
        };
        let (hole_poly, _) = &hole_unwrapped[hole_idx];
        // INVARIANT (WHY): Vertical meridian seams must stay strictly inside
        // the region without crossing `outer`, `hole`, or other holes; otherwise
        // splitting produces self-crossing loops and non-closed shells.
        // Guarded by `hybrid_boolean_1a4::tangent_sphere_cylinder_inclusion_exclusion`.
        if seam_hits_other_hole(uv_o_lo, uv_h_lo)
            || seam_hits_other_hole(uv_h_hi, uv_o_hi)
            || seam_crosses_cycle(uv_o_lo, uv_h_lo, &outer_poly)
            || seam_crosses_cycle(uv_h_hi, uv_o_hi, &outer_poly)
            || seam_crosses_cycle(uv_o_lo, uv_h_lo, hole_poly)
            || seam_crosses_cycle(uv_h_hi, uv_o_hi, hole_poly)
            || (hole_poly.len() >= 3
                && [0.25, 0.5, 0.75].into_iter().any(|t| {
                    point_in_polygon(hole_poly, uv_o_lo + (uv_h_lo - uv_o_lo) * t)
                        || point_in_polygon(hole_poly, uv_h_hi + (uv_o_hi - uv_h_hi) * t)
                }))
        {
            continue;
        }
        // Apply any edge splits needed on `outer` (at most two edges).
        let mut pending_by_edge: HashMap<usize, Vec<(f64, Point3)>> = HashMap::default();
        if let Some(split) = lo_split {
            pending_by_edge.entry(lo_ei).or_default().push(split);
        }
        if let Some(split) = hi_split {
            pending_by_edge.entry(hi_ei).or_default().push(split);
        }
        let mut new_outer: Vec<Edge<Point3, C>> = Vec::with_capacity(region.outer.len() + 2);
        let mut split_ok = true;
        for (ei, edge) in region.outer.iter().enumerate() {
            let Some(mut cuts) = pending_by_edge.remove(&ei) else {
                new_outer.push(edge.clone());
                continue;
            };
            cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut rest = edge.curve();
            let mut from = edge.absolute_front().clone();
            let mut pieces: Vec<Edge<Point3, C>> = Vec::with_capacity(cuts.len() + 1);
            for (_, pt) in cuts {
                let Some(t) = rest.search_nearest_parameter(pt, None, 100) else {
                    split_ok = false;
                    break;
                };
                let (rt0, rt1) = rest.range_tuple();
                if t <= rt0 || t >= rt1 {
                    continue;
                }
                let (tail, v) = split_curve_at_surface_point(
                    &mut rest,
                    t,
                    from.point(),
                    edge.absolute_back().point(),
                    surface,
                    None,
                );
                let head = std::mem::replace(&mut rest, tail);
                let Ok(piece) = Edge::try_new(&from, &v, head) else {
                    split_ok = false;
                    break;
                };
                pieces.push(piece);
                from = v;
            }
            if !split_ok {
                break;
            }
            let Ok(last) = Edge::try_new(&from, edge.absolute_back(), rest) else {
                split_ok = false;
                break;
            };
            pieces.push(last);
            if pieces.len() >= 2 {
                local_splits.insert(edge.id(), pieces.clone());
                if edge.orientation() {
                    new_outer.extend(pieces);
                } else {
                    new_outer.extend(pieces.into_iter().rev().map(|e| e.inverse()));
                }
            } else {
                new_outer.push(edge.clone());
            }
        }
        if !split_ok || !valid_cycle(&new_outer) {
            continue;
        }
        let p_o_lo = surface.evaluate(uv_o_lo.x, uv_o_lo.y);
        let p_o_hi = surface.evaluate(uv_o_hi.x, uv_o_hi.y);
        let Some((o_lo, _)) = new_outer.iter().enumerate().min_by(|a, b| {
            a.1.front()
                .point()
                .distance(p_o_lo)
                .total_cmp(&b.1.front().point().distance(p_o_lo))
        }) else {
            continue;
        };
        if new_outer[o_lo].front().point().distance(p_o_lo) > TOLERANCE * 100.0 {
            continue;
        }
        let Some((o_hi, _)) = new_outer
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != o_lo)
            .min_by(|a, b| {
                a.1.front()
                    .point()
                    .distance(p_o_hi)
                    .total_cmp(&b.1.front().point().distance(p_o_hi))
            })
        else {
            continue;
        };
        if new_outer[o_hi].front().point().distance(p_o_hi) > TOLERANCE * 100.0 {
            continue;
        }
        let Some(seam_lo) = surface_seam_edge::<C, S>(
            surface,
            new_outer[o_lo].front(),
            hole[h_lo].front(),
            uv_o_lo,
            uv_h_lo,
            Some((periodic_u, period)),
        ) else {
            continue;
        };
        let Some(seam_hi) = surface_seam_edge::<C, S>(
            surface,
            hole[h_hi].front(),
            new_outer[o_hi].front(),
            uv_h_hi,
            uv_o_hi,
            Some((periodic_u, period)),
        ) else {
            continue;
        };
        let cycle_a: Vec<Edge<Point3, C>> = arc(&new_outer, o_hi, o_lo)
            .into_iter()
            .chain(std::iter::once(seam_lo.clone()))
            .chain(arc(&hole, h_lo, h_hi))
            .chain(std::iter::once(seam_hi.clone()))
            .collect();
        let cycle_b: Vec<Edge<Point3, C>> = arc(&new_outer, o_lo, o_hi)
            .into_iter()
            .chain(std::iter::once(seam_hi.inverse()))
            .chain(arc(&hole, h_hi, h_lo))
            .chain(std::iter::once(seam_lo.inverse()))
            .collect();
        if !valid_cycle(&cycle_a) || !valid_cycle(&cycle_b) {
            continue;
        }
        let Some((poly_a, _)) =
            unwrap_periodic_cycle(&cycle_a, surface, periodic_u, period, Some(outer_p_center))
        else {
            continue;
        };
        let Some((poly_b, _)) =
            unwrap_periodic_cycle(&cycle_b, surface, periodic_u, period, Some(outer_p_center))
        else {
            continue;
        };
        if polygon_signed_area_2d(&poly_a) <= 1.0e-12 || polygon_signed_area_2d(&poly_b) <= 1.0e-12
        {
            continue;
        }
        let mut reg_a = Region {
            outer: cycle_a,
            holes: Vec::new(),
        };
        let mut reg_b = Region {
            outer: cycle_b,
            holes: Vec::new(),
        };
        let mut assigned_all = true;
        for (idx, other_hole) in region.holes.iter().enumerate() {
            if idx == hole_idx {
                continue;
            }
            let (poly, _) = &hole_unwrapped[idx];
            if poly.is_empty() {
                assigned_all = false;
                break;
            }
            let centroid = poly
                .iter()
                .fold(Vector2::new(0.0, 0.0), |sum, p| sum + p.to_vec())
                / poly.len() as f64;
            let pt = Point2::new(centroid.x, centroid.y);
            if point_in_polygon(&poly_a, pt) {
                reg_a.holes.push(other_hole.clone());
            } else if point_in_polygon(&poly_b, pt) {
                reg_b.holes.push(other_hole.clone());
            } else {
                assigned_all = false;
                break;
            }
        }
        if !assigned_all {
            continue;
        }
        let mut child_splits = local_splits;
        let Some(mut out_regions) =
            split_curved_disk_region(reg_a, surface, periodic_u, period, &mut child_splits)
        else {
            continue;
        };
        let Some(out_b) =
            split_curved_disk_region(reg_b, surface, periodic_u, period, &mut child_splits)
        else {
            continue;
        };
        out_regions.extend(out_b);
        edge_splits.extend(child_splits);
        return Some(out_regions);
    }
    None
}

/// Splits a periodic curved disk face (one non-wrapping outer wire plus one or
/// more contractible inner hole wires) into zero-hole single-wire disk faces.
fn split_curved_disk_with_holes<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
    wires: &[Wire<Point3, C>],
    surface: &S,
    edge_splits: &mut HashMap<EdgeId<C>, Vec<Edge<Point3, C>>>,
) -> Option<Vec<Face<Point3, C, S>>> {
    if wires.len() < 2 {
        return None;
    }
    // INVARIANT (WHY): Restrict curved-disk meridian hole splitting to ruled
    // periodic surfaces where a constant-angle meridian is a straight ruling
    // line. Splitting doubly-curved spherical/toroidal patches introduces
    // synthetic `ParameterCurve` seams near tangent contacts and can produce
    // duplicate/irregular edges or empty Boolean partitions. Guarded by
    // `hybrid_boolean_1a4::tangent_sphere_cylinder_inclusion_exclusion`.
    let is_ruled_periodic = matches!(
        surface.try_into_analytic_surface_kind(),
        Some(
            AnalyticSurfaceKind::Cylindrical(_)
                | AnalyticSurfaceKind::Conical(_)
                | AnalyticSurfaceKind::ConicalRevolution(_)
                | AnalyticSurfaceKind::HomogeneousExtrusion(_)
        )
    );
    if !is_ruled_periodic {
        return None;
    }
    let (periodic_u, period) = surface
        .period_u()
        .map(|period| (true, period))
        .or_else(|| surface.period_v().map(|period| (false, period)))?;
    if period <= 0.0 || !period.is_finite() {
        return None;
    }
    for wire in wires {
        if loop_wraps_period::<C, S>(wire, surface, periodic_u, period)? {
            return None;
        }
    }
    let cycles: Vec<Vec<Edge<Point3, C>>> =
        wires.iter().map(|w| w.iter().cloned().collect()).collect();
    if cycles.iter().any(|c| !valid_cycle(c)) {
        return None;
    }
    let mut outer_idx = 0;
    let mut outer_area = 0.0_f64;
    for (idx, cycle) in cycles.iter().enumerate() {
        let (poly, _) = unwrap_periodic_cycle(cycle, surface, periodic_u, period, None)?;
        let area = polygon_signed_area_2d(&poly);
        if area.abs() > outer_area.abs() {
            outer_area = area;
            outer_idx = idx;
        }
    }
    if outer_area <= 0.0 {
        return None;
    }
    let outer = cycles[outer_idx].clone();
    let holes: Vec<Vec<Edge<Point3, C>>> = cycles
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| *idx != outer_idx)
        .map(|(_, c)| c)
        .collect();
    let regions = split_curved_disk_region(
        Region { outer, holes },
        surface,
        periodic_u,
        period,
        edge_splits,
    )?;
    let surf = face.surface();
    Some(
        regions
            .into_iter()
            .map(|r| region_face(r, surf.clone(), face.orientation()))
            .collect(),
    )
}

/// Returns whether `face` is a periodic curved face with either contractible
/// inner holes or a notched 2-ring tube (where one ring has vertices sharing a
/// periodic coordinate at distinct axial levels).
fn needs_periodic_face_split<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
) -> bool {
    let wires = face.absolute_boundaries();
    if wires.len() < 2 {
        return false;
    }
    let surface = face.surface();
    let Some((periodic_u, period)) = surface
        .period_u()
        .map(|period| (true, period))
        .or_else(|| surface.period_v().map(|period| (false, period)))
    else {
        return false;
    };
    if period <= 0.0 || !period.is_finite() {
        return false;
    }
    let mut wraps = 0usize;
    let mut non_wraps = 0usize;
    for wire in wires {
        match loop_wraps_period::<C, S>(wire, &surface, periodic_u, period) {
            Some(true) => wraps += 1,
            Some(false) => non_wraps += 1,
            None => return false,
        }
    }
    if non_wraps >= 2 && wraps == 0 {
        return true;
    }
    if wraps == 2 && non_wraps == 0 {
        // Detect a notched periodic ring where two vertices on the same ring
        // share a periodic coordinate at different axial levels.
        let periodic_coord = |uv: Point2| if periodic_u { uv.x } else { uv.y };
        let other_coord = |uv: Point2| if periodic_u { uv.y } else { uv.x };
        return wires.iter().any(|wire| {
            if wire.len() <= 2 {
                return false;
            }
            let uvs: Vec<Point2> = wire
                .edge_iter()
                .filter_map(|e| point_uv(&surface, e.front().point()))
                .collect();
            uvs.iter().enumerate().any(|(i, &a)| {
                uvs.iter().skip(i + 1).any(|&b| {
                    wrap_period(periodic_coord(a) - periodic_coord(b), period).abs()
                        <= period * 0.01
                        && (other_coord(a) - other_coord(b)).abs() > TOLERANCE * 100.0
                })
            })
        });
    }
    false
}

/// Splits faces with inner boundary wires into disk-like faces.
///
/// Planar faces are divided in an in-plane frame; periodic tube faces and
/// periodic curved disk faces with holes are split along exact surface-parameter
/// meridian seams. The split keeps the exact boundary curves and shared edge
/// identities so topology verification and meshing see ordinary zero-hole disk
/// cells without geometric drift.
pub(super) fn split_faces_with_holes<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell: Shell<Point3, C, S>,
) -> ClassicResult<Shell<Point3, C, S>> {
    let condition = shell.shell_condition();
    if condition != ShellCondition::Closed {
        return Ok(shell);
    }
    let vertices: HashSet<_> = shell.vertex_iter().map(|vertex| vertex.id()).collect();
    let edge_ids: HashSet<_> = shell.edge_iter().map(|edge| edge.id()).collect();
    let faces = shell.face_iter().count();
    let euler = vertices.len() as i128 - edge_ids.len() as i128 + faces as i128;
    let euler_needs_split = !(euler <= 2 && euler.rem_euclid(2) == 0);
    let periodic_needs_split = shell.face_iter().any(needs_periodic_face_split);
    // A closed oriented shell has even `V - E + F <= 2`; a larger count means
    // planar faces with holes still need to be split into disk-like cells.
    if !euler_needs_split && !periodic_needs_split {
        return Ok(shell);
    }
    let mut out = Shell::with_capacity(shell.len());
    let mut edge_surfaces: HashMap<EdgeId<C>, Vec<(FaceId<S>, S)>> = HashMap::default();
    for face in shell.face_iter() {
        let fid = face.id();
        let surf = face.surface();
        for edge in face.edge_iter() {
            let entry = edge_surfaces.entry(edge.id()).or_default();
            if !entry.iter().any(|(known, _)| *known == fid) {
                entry.push((fid, surf.clone()));
            }
        }
    }
    let mut edge_splits: HashMap<EdgeId<C>, Vec<Edge<Point3, C>>> = HashMap::default();
    let apply_splits_to_wires = |wires: Vec<Wire<Point3, C>>,
                                 splits: &HashMap<EdgeId<C>, Vec<Edge<Point3, C>>>|
     -> Vec<Wire<Point3, C>> {
        if splits.is_empty() {
            return wires;
        }
        // INVARIANT (WHY): Recursive curved-disk splits can split an edge that
        // was itself produced by an earlier split; flatten chains recursively so
        // adjacent faces never keep stale intermediate edges (T-junctions /
        // non-closed shells).
        // Guarded by `hybrid_boolean_1a4::tangent_sphere_cylinder_inclusion_exclusion`.
        fn expand_edge<C: Clone>(
            edge: &Edge<Point3, C>,
            splits: &HashMap<EdgeId<C>, Vec<Edge<Point3, C>>>,
            out: &mut Vec<Edge<Point3, C>>,
            depth: usize,
        ) {
            if depth < 16
                && let Some(pieces) = splits.get(&edge.id())
            {
                if edge.orientation() {
                    for piece in pieces {
                        expand_edge(piece, splits, out, depth + 1);
                    }
                } else {
                    for piece in pieces.iter().rev() {
                        expand_edge(&piece.inverse(), splits, out, depth + 1);
                    }
                }
            } else {
                out.push(edge.clone());
            }
        }
        wires
            .into_iter()
            .map(|wire| {
                let mut edges: Vec<Edge<Point3, C>> = Vec::with_capacity(wire.len());
                for edge in wire.iter() {
                    expand_edge(edge, splits, &mut edges, 0);
                }
                Wire::from(edges)
            })
            .collect()
    };
    for face in shell {
        let wires = apply_splits_to_wires(face.absolute_boundaries().clone(), &edge_splits);
        if wires.len() <= 1 {
            let mut synced_face = Face::new_unchecked(wires, face.surface());
            if !face.orientation() {
                synced_face.invert();
            }
            out.push(synced_face);
            continue;
        }
        let face_bounds: BoundingBox<Point3> =
            face.vertex_iter().map(|vertex| vertex.point()).collect();
        let face_scale = if face_bounds.is_empty() {
            1.0
        } else {
            face_bounds.diameter()
        };
        // Scale the collision sampling tolerance with the face size.
        // Large planar holes would otherwise emit thousands of segments.
        let tol = (PLANAR_SPLIT_TOLERANCE * face_scale).max(PLANAR_SPLIT_TOLERANCE);
        let plane = face.with_surface(|surface| match surface.try_into_analytic_surface_kind() {
            Some(AnalyticSurfaceKind::Plane(plane)) => Some(plane),
            _ => None,
        });
        let Some(plane) = plane else {
            let surface = face.surface();
            match split_periodic_tube_face(
                &face,
                &wires,
                &surface,
                &edge_surfaces,
                tol,
                &mut edge_splits,
            )
            .or_else(|| split_curved_disk_with_holes(&face, &wires, &surface, &mut edge_splits))
            {
                Some(faces) => out.extend(faces),
                None => out.push(face),
            }
            continue;
        };
        if !euler_needs_split {
            let mut synced_face = Face::new_unchecked(wires, face.surface());
            if !face.orientation() {
                synced_face.invert();
            }
            out.push(synced_face);
            continue;
        }
        let surface = face.surface();
        let frame = Frame2::from_normal(plane.origin(), plane.normal());
        let cycles: Vec<Vec<Edge<Point3, C>>> = wires
            .iter()
            .map(|wire| wire.iter().cloned().collect())
            .collect();
        if cycles.iter().any(|cycle| !valid_cycle(cycle)) {
            out.push(face);
            continue;
        }
        let mut outer_index = 0;
        let mut outer_area = 0.0_f64;
        for (index, cycle) in cycles.iter().enumerate() {
            let polygon = cycle_polygon(cycle, &frame, tol);
            let n = polygon.len();
            let area = (0..n)
                .map(|i| cross2(polygon[i].to_vec(), polygon[(i + 1) % n].to_vec()))
                .sum::<f64>()
                * 0.5;
            if area.abs() > outer_area.abs() {
                outer_area = area;
                outer_index = index;
            }
        }
        let outer = cycles[outer_index].clone();
        let holes: Vec<Vec<Edge<Point3, C>>> = cycles
            .into_iter()
            .enumerate()
            .filter(|(index, _)| *index != outer_index)
            .map(|(_, cycle)| cycle)
            .collect();
        let region = Region { outer, holes };
        match split_region(region, &surface, &frame, tol) {
            Some(regions) => regions.into_iter().for_each(|region| {
                out.push(region_face(region, surface.clone(), face.orientation()))
            }),
            None => out.push(face),
        }
    }
    if !edge_splits.is_empty() {
        let mut synced = Shell::with_capacity(out.len());
        for face in out {
            let needs_update = face
                .absolute_boundaries()
                .iter()
                .any(|w| w.iter().any(|e| edge_splits.contains_key(&e.id())));
            if !needs_update {
                synced.push(face);
                continue;
            }
            let wires = apply_splits_to_wires(face.absolute_boundaries().clone(), &edge_splits);
            let mut new_face = Face::new_unchecked(wires, face.surface());
            if !face.orientation() {
                new_face.invert();
            }
            synced.push(new_face);
        }
        return Ok(synced);
    }
    Ok(out)
}
