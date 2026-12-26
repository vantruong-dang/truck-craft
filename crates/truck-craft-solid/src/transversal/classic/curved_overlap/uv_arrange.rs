//! Surface-agnostic 2D UV parameter-space arrangement for coincident curved faces.
//!
//! Builds an isotropic 2D chart `(u * scale_u, v * scale_v)` for any curved
//! face (`Cylinder`, `Cone`, `Sphere`, `Torus`, or `BsplineSurface`), detects
//! genuine 2D interior overlaps (rejecting adjacent faces that only share a
//! seam edge), splits shell edges at UV crossings refined in 3D, and arranges
//! the face's half-edges into closed `overlap` and `non_overlap` sub-faces.

use super::super::super::integrate::{ShapeOpsCurve, ShapeOpsSurface};
use super::super::coplanar::Overlap;
use super::super::coplanar::plane2d::{
    crossing, inside, interior_point, on_outline, polygon_area, segment_distance,
};
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use std::iter::once;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::*;

/// Outcome of arranging a curved face against partner boundary edges in 2D UV space.
pub(super) enum ArrangeOutcome<C, S> {
    /// Face was successfully split into closed sub-faces.
    Split(Vec<(Face<Point3, C, S>, Option<Overlap>)>),
    /// No partner cutter edge entered the face interior.
    Unsplit,
    /// A cutter edge entered the face interior, but arrangement failed.
    Failed,
}

/// Isotropic 2D chart mapping `(u, v)` surface parameters to metric-scaled coordinates.
#[derive(Clone, Copy, Debug)]
pub(super) struct UvChart {
    pub(super) scale_u: f64,
    pub(super) scale_v: f64,
    pub(super) period_u: Option<f64>,
    pub(super) period_v: Option<f64>,
}

impl UvChart {
    /// Builds a metric-scaled UV chart for `face`, using boundary sample medians
    /// if the center derivative is degenerate (for example at a sphere pole).
    pub(super) fn for_face<C, S>(face: &Face<Point3, C, S>) -> Option<Self>
    where
        C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
        S: ShapeOpsSurface,
    {
        let surface = face.surface();
        let period_u = surface.period_u();
        let period_v = surface.period_v();
        let mut su_vals = Vec::new();
        let mut sv_vals = Vec::new();
        let mut hint: Option<(f64, f64)> = None;
        for wire in face.absolute_boundaries() {
            for edge in wire.edge_iter() {
                edge.with_curve(|curve| {
                    let (t0, t1) = curve.range_tuple();
                    for frac in [0.25, 0.5, 0.75] {
                        let p = curve.evaluate(t0 + (t1 - t0) * frac);
                        if let Some((u, v)) = surface.search_nearest_parameter(p, hint, 16) {
                            let du = surface.uder(u, v).magnitude();
                            let dv = surface.vder(u, v).magnitude();
                            if du.is_finite() && du > 1.0e-15 {
                                su_vals.push(du);
                            }
                            if dv.is_finite() && dv > 1.0e-15 {
                                sv_vals.push(dv);
                            }
                            hint = Some((u, v));
                        }
                    }
                });
            }
        }
        let median = |vals: &mut Vec<f64>| -> f64 {
            if vals.is_empty() {
                return 1.0;
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            vals[vals.len() / 2].max(1.0e-15)
        };
        Some(Self {
            scale_u: median(&mut su_vals),
            scale_v: median(&mut sv_vals),
            period_u,
            period_v,
        })
    }

    pub(super) fn to_chart(self, u: f64, v: f64) -> Point2 {
        Point2::new(u * self.scale_u, v * self.scale_v)
    }

    pub(super) fn shift_near(&self, mut u: f64, mut v: f64, ref_u: f64, ref_v: f64) -> (f64, f64) {
        if let Some(pu) = self.period_u
            && pu > 0.0
        {
            let k = ((ref_u - u) / pu).round();
            u += k * pu;
        }
        if let Some(pv) = self.period_v
            && pv > 0.0
        {
            let k = ((ref_v - v) / pv).round();
            v += k * pv;
        }
        (u, v)
    }

    pub(super) fn periodic_shifts(&self) -> Vec<(f64, f64)> {
        let us = match self.period_u {
            Some(pu) if pu > 0.0 => vec![-pu, 0.0, pu],
            _ => vec![0.0],
        };
        let vs = match self.period_v {
            Some(pv) if pv > 0.0 => vec![-pv, 0.0, pv],
            _ => vec![0.0],
        };
        let mut out = Vec::with_capacity(us.len() * vs.len());
        for &du in &us {
            for &dv in &vs {
                out.push((du, dv));
            }
        }
        out
    }

    /// Projects a 3D point onto `surface` and verifies the 3D distance is within `surface_tol`.
    pub(super) fn project_point<S: ShapeOpsSurface>(
        &self,
        surface: &S,
        p: Point3,
        hint: Option<(f64, f64)>,
        surface_tol: f64,
    ) -> Option<(f64, f64)> {
        let (u, v) = surface.search_nearest_parameter(p, hint, 32)?;
        let q = surface.evaluate(u, v);
        (p.distance(q) <= surface_tol).then_some((u, v))
    }

    pub(super) fn lift<S: ShapeOpsSurface>(&self, surface: &S, chart_pt: Point2) -> Point3 {
        let u = chart_pt.x / self.scale_u;
        let v = chart_pt.y / self.scale_v;
        surface.evaluate(u, v)
    }
}

fn uv_bbox(polys: &[Vec<Point2>]) -> Option<(Point2, Point2)> {
    let mut iter = polys.iter().flatten();
    let first = *iter.next()?;
    let (mut lo, mut hi) = (first, first);
    for p in iter {
        lo.x = lo.x.min(p.x);
        lo.y = lo.y.min(p.y);
        hi.x = hi.x.max(p.x);
        hi.y = hi.y.max(p.y);
    }
    Some((lo, hi))
}

fn poly_bbox(poly: &[Point2]) -> Option<(Point2, Point2)> {
    let mut iter = poly.iter();
    let first = *iter.next()?;
    let (mut lo, mut hi) = (first, first);
    for p in iter {
        lo.x = lo.x.min(p.x);
        lo.y = lo.y.min(p.y);
        hi.x = hi.x.max(p.x);
        hi.y = hi.y.max(p.y);
    }
    Some((lo, hi))
}

fn bbox_overlaps(a: (Point2, Point2), b: (Point2, Point2), margin: f64) -> bool {
    a.0.x <= b.1.x + margin
        && b.0.x <= a.1.x + margin
        && a.0.y <= b.1.y + margin
        && b.0.y <= a.1.y + margin
}

/// Returns all periodic-shifted copies of `uv` whose 2D bbox overlaps `target_box`.
fn shifted_copies(
    uv: &[Point2],
    chart: &UvChart,
    target_box: (Point2, Point2),
    margin: f64,
) -> Vec<Vec<Point2>> {
    let Some(base_box) = poly_bbox(uv) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (du, dv) in chart.periodic_shifts() {
        let sx = du * chart.scale_u;
        let sy = dv * chart.scale_v;
        let shifted_box = (
            Point2::new(base_box.0.x + sx, base_box.0.y + sy),
            Point2::new(base_box.1.x + sx, base_box.1.y + sy),
        );
        if bbox_overlaps(shifted_box, target_box, margin) {
            out.push(uv.iter().map(|p| Point2::new(p.x + sx, p.y + sy)).collect());
        }
    }
    out
}

/// Samples a curved edge with scale-relative tolerance, falling back to uniform
/// sampling when `parameter_division` returns too few points on micro-scale arcs.
pub(super) fn curved_samples<C>(curve: &C, tol: f64) -> Vec<(f64, Point3)>
where
    C: BoundedCurve<Point = Point3>
        + ParameterDivision1D<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let (t0, t1) = curve.range_tuple();
    let p0 = curve.evaluate(t0);
    let p1 = curve.evaluate(t1);
    let pm = curve.evaluate(0.5 * (t0 + t1));
    let scale = p0.distance(p1).max(p0.distance(pm)).max(1.0e-12);
    let division_tol = tol.max(1.0e-4 * scale).max(TOLERANCE);
    let (params, points) = curve.parameter_division((t0, t1), division_tol);
    if params.len() < 9 {
        (0..=8)
            .map(|i| {
                let t = t0 + (t1 - t0) * (i as f64 / 8.0);
                (t, curve.evaluate(t))
            })
            .collect()
    } else {
        params.into_iter().zip(points).collect()
    }
}

/// Projects contiguous runs of an edge's samples that lie within `surface_tol` of `surface`.
fn edge_uv_runs<C, S>(
    edge: &Edge<Point3, C>,
    surface: &S,
    chart: &UvChart,
    tol: f64,
    surface_tol: f64,
) -> Vec<Vec<Point2>>
where
    C: ShapeOpsCurve<S>,
    S: ShapeOpsSurface,
{
    let abs_edge = edge.absolute_clone();
    let samples = abs_edge.with_curve(|c| curved_samples(c, tol));
    let mut runs = Vec::new();
    let mut current: Vec<Point2> = Vec::new();
    let mut prev_uv: Option<(f64, f64)> = None;
    for (_, p) in samples {
        if let Some((mut u, mut v)) = chart.project_point(surface, p, prev_uv, surface_tol) {
            if let Some((pu, pv)) = prev_uv {
                (u, v) = chart.shift_near(u, v, pu, pv);
            }
            prev_uv = Some((u, v));
            current.push(chart.to_chart(u, v));
        } else {
            if current.len() >= 2 {
                runs.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            prev_uv = None;
        }
    }
    if current.len() >= 2 {
        runs.push(current);
    }
    runs
}

type EdgeUvPolyline = (Vec<Point2>, Vec<Point3>, (f64, f64));
type AppliedSplits<C, S> = (Shell<Point3, C, S>, HashMap<FaceId<S>, FaceId<S>>);

/// Projects an oriented edge into `chart` coordinates with continuous periodic unwrapping.
pub(super) fn edge_uv_polyline<C, S>(
    edge: &Edge<Point3, C>,
    surface: &S,
    chart: &UvChart,
    tol: f64,
    surface_tol: f64,
    hint: Option<(f64, f64)>,
) -> Option<EdgeUvPolyline>
where
    C: ShapeOpsCurve<S>,
    S: ShapeOpsSurface,
{
    let mut samples: Vec<(f64, Point3)> = edge.with_curve(|c| curved_samples(c, tol));
    if !edge.orientation() {
        samples.reverse();
    }
    if samples.len() < 2 {
        return None;
    }
    let mut uv_pts = Vec::with_capacity(samples.len());
    let mut pts_3d = Vec::with_capacity(samples.len());
    let mut prev_uv = hint;
    for (_, p) in samples {
        let (mut u, mut v) = chart.project_point(surface, p, prev_uv, surface_tol)?;
        if let Some((pu, pv)) = prev_uv {
            (u, v) = chart.shift_near(u, v, pu, pv);
        }
        prev_uv = Some((u, v));
        uv_pts.push(chart.to_chart(u, v));
        pts_3d.push(p);
    }
    let last = prev_uv?;
    Some((uv_pts, pts_3d, last))
}

/// Builds the 2D UV outline of `face` from its absolute boundary wires.
pub(super) fn face_uv_outline<C, S>(
    face: &Face<Point3, C, S>,
    chart: &UvChart,
    tol: f64,
    surface_tol: f64,
) -> Option<Vec<Vec<Point2>>>
where
    C: ShapeOpsCurve<S>,
    S: ShapeOpsSurface,
{
    let surface = face.surface();
    let mut outline = Vec::new();
    for wire in face.absolute_boundaries() {
        let mut poly = Vec::new();
        let mut hint: Option<(f64, f64)> = None;
        for edge in wire.edge_iter() {
            let (uv_pts, _, last) =
                edge_uv_polyline(edge, &surface, chart, tol, surface_tol, hint)?;
            hint = Some(last);
            let keep = uv_pts.len().saturating_sub(1);
            poly.extend(uv_pts.into_iter().take(keep));
        }
        if poly.len() >= 3 {
            outline.push(poly);
        }
    }
    (!outline.is_empty()).then_some(outline)
}

/// Checks whether a 2D chart point lies strictly inside `outline` (trying periodic images).
fn inside_periodic(outline: &[Vec<Point2>], chart: &UvChart, p: Point2, uv_tol: f64) -> bool {
    chart.periodic_shifts().into_iter().any(|(du, dv)| {
        let shifted = Point2::new(p.x + du * chart.scale_u, p.y + dv * chart.scale_v);
        inside(outline, shifted) && !on_outline(outline, shifted, uv_tol)
    })
}

/// Precomputed UV chart, outline, and 2D bounding box for a curved face.
pub(super) struct FaceUvData {
    pub(super) chart: UvChart,
    pub(super) outline: Vec<Vec<Point2>>,
    pub(super) bbox: (Point2, Point2),
}

impl FaceUvData {
    pub(super) fn build<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
        face: &Face<Point3, C, S>,
        uv_tol: f64,
        surface_tol: f64,
    ) -> Option<Self> {
        let chart = UvChart::for_face(face)?;
        let outline = face_uv_outline(face, &chart, uv_tol, surface_tol)?;
        let bbox = uv_bbox(&outline)?;
        Some(Self {
            chart,
            outline,
            bbox,
        })
    }
}

/// Checks whether two coincident curved faces have a genuine 2D interior overlap.
///
/// Rejects adjacent arc faces that only share a boundary seam. Returns a
/// strictly interior 3D point and the oriented `same_sense` sign.
pub(super) fn uv_faces_overlap<C, S>(
    f0: &Face<Point3, C, S>,
    f1: &Face<Point3, C, S>,
    surface_tol: f64,
    uv_tol: f64,
) -> Option<(Point3, bool)>
where
    C: ShapeOpsCurve<S>,
    S: ShapeOpsSurface,
{
    let d0 = FaceUvData::build(f0, uv_tol, surface_tol)?;
    let d1 = FaceUvData::build(f1, uv_tol, surface_tol)?;
    uv_faces_overlap_cached(f0, &d0, f1, &d1, surface_tol, uv_tol)
}

/// Cached variant of [`uv_faces_overlap`] reusing precomputed [`FaceUvData`].
pub(super) fn uv_faces_overlap_cached<C, S>(
    f0: &Face<Point3, C, S>,
    d0: &FaceUvData,
    f1: &Face<Point3, C, S>,
    d1: &FaceUvData,
    surface_tol: f64,
    uv_tol: f64,
) -> Option<(Point3, bool)>
where
    C: ShapeOpsCurve<S>,
    S: ShapeOpsSurface,
{
    let s0 = f0.surface();
    let s1 = f1.surface();
    let chart0 = &d0.chart;
    let chart1 = &d1.chart;
    let out0 = &d0.outline;
    let out1 = &d1.outline;

    let check_point = |p3: Point3| -> Option<(Point3, bool)> {
        let (u0, v0) = chart0.project_point(&s0, p3, None, surface_tol)?;
        let (u1, v1) = chart1.project_point(&s1, p3, None, surface_tol)?;
        if !inside_periodic(out0, chart0, chart0.to_chart(u0, v0), uv_tol) {
            return None;
        }
        if !inside_periodic(out1, chart1, chart1.to_chart(u1, v1), uv_tol) {
            return None;
        }
        let mut n0 = s0.normal(u0, v0);
        if !f0.orientation() {
            n0 = -n0;
        }
        let mut n1 = s1.normal(u1, v1);
        if !f1.orientation() {
            n1 = -n1;
        }
        let l0 = n0.magnitude();
        let l1 = n1.magnitude();
        if !l0.is_finite() || !l1.is_finite() || l0 <= 1.0e-18 || l1 <= 1.0e-18 {
            return None;
        }
        Some((p3, (n0 / l0).dot(n1 / l1) > 0.0))
    };

    if let Some(p2) = interior_point(out0, uv_tol)
        && let Some(hit) = check_point(chart0.lift(&s0, p2))
    {
        return Some(hit);
    }
    if let Some(p2) = interior_point(out1, uv_tol)
        && let Some(hit) = check_point(chart1.lift(&s1, p2))
    {
        return Some(hit);
    }
    let (lo, hi) = d0.bbox;
    for grid in [4usize, 6usize] {
        for i in 1..grid {
            for j in 1..grid {
                let pt = Point2::new(
                    lo.x + (hi.x - lo.x) * (i as f64 / grid as f64),
                    lo.y + (hi.y - lo.y) * (j as f64 / grid as f64),
                );
                if inside(out0, pt)
                    && !on_outline(out0, pt, uv_tol)
                    && let Some(hit) = check_point(chart0.lift(&s0, pt))
                {
                    return Some(hit);
                }
            }
        }
    }
    None
}

pub(super) type CurvedSplits = HashMap<usize, Vec<(f64, Point3)>>;

pub(super) fn unique_edges<C, S>(shell: &Shell<Point3, C, S>) -> Vec<Edge<Point3, C>> {
    let mut seen = HashSet::default();
    shell
        .face_iter()
        .flat_map(|face| {
            face.absolute_boundaries()
                .iter()
                .flat_map(|w| w.iter().cloned())
                .collect::<Vec<_>>()
        })
        .filter(|edge| seen.insert(edge.id()))
        .map(|edge| edge.absolute_clone())
        .collect()
}

fn note_split<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    splits: &mut CurvedSplits,
    index: usize,
    edge: &Edge<Point3, C>,
    point: Point3,
    split_tol: f64,
) {
    let curve = edge.curve();
    let (t0, t1) = curve.range_tuple();
    let (front, back) = (edge.absolute_front().point(), edge.absolute_back().point());
    if point.distance(front) <= split_tol || point.distance(back) <= split_tol {
        return;
    }
    let Some(t) = curve.search_nearest_parameter(point, None, 64) else {
        return;
    };
    if t <= t0 || t >= t1 || curve.evaluate(t).distance(point) > split_tol {
        return;
    }
    let list = splits.entry(index).or_default();
    if !list.iter().any(|(_, p)| p.distance(point) <= split_tol) {
        list.push((t, curve.evaluate(t)));
    }
}

/// Refines an approximate 3D crossing between two curves by alternating closest-point projection.
fn refine_curve_crossing<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    c0: &C,
    c1: &C,
    seed: Point3,
    split_tol: f64,
) -> Option<Point3> {
    let mut p = seed;
    let mut t0 = None;
    let mut t1 = None;
    for _ in 0..16 {
        let nt0 = c0.search_nearest_parameter(p, t0, 32)?;
        let q0 = c0.evaluate(nt0);
        let nt1 = c1.search_nearest_parameter(q0, t1, 32)?;
        let q1 = c1.evaluate(nt1);
        t0 = Some(nt0);
        t1 = Some(nt1);
        if q0.distance(q1) <= split_tol {
            return Some(Point3::from_vec((q0.to_vec() + q1.to_vec()) * 0.5));
        }
        p = q1;
    }
    None
}

/// Finds edge split points for all overlapping curved face pairs `(i, j)`.
pub(super) fn split_curved_edges<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    edges0: &[Edge<Point3, C>],
    edges1: &[Edge<Point3, C>],
    pairs: &[(usize, usize)],
    faces0: &[Face<Point3, C, S>],
    faces1: &[Face<Point3, C, S>],
    surface_tol: f64,
    split_tol: f64,
) -> (CurvedSplits, CurvedSplits) {
    let edge_map0: HashMap<EdgeId<C>, usize> = edges0
        .iter()
        .enumerate()
        .map(|(idx, e)| (e.id(), idx))
        .collect();
    let edge_map1: HashMap<EdgeId<C>, usize> = edges1
        .iter()
        .enumerate()
        .map(|(idx, e)| (e.id(), idx))
        .collect();
    let mut splits0 = CurvedSplits::default();
    let mut splits1 = CurvedSplits::default();
    for &(i, j) in pairs {
        let f0 = &faces0[i];
        let f1 = &faces1[j];
        let s0 = f0.surface();
        let s1 = f1.surface();
        let (Some(chart0), Some(chart1)) = (UvChart::for_face(f0), UvChart::for_face(f1)) else {
            continue;
        };
        let (Some(out0), Some(out1)) = (
            face_uv_outline(f0, &chart0, split_tol, surface_tol),
            face_uv_outline(f1, &chart1, split_tol, surface_tol),
        ) else {
            continue;
        };
        let Some(box0) = uv_bbox(&out0) else {
            continue;
        };
        let _ = &out1;
        let a0: Vec<(usize, Vec<Point2>)> = f0
            .edge_iter()
            .filter_map(|edge| {
                let idx = *edge_map0.get(&edge.id())?;
                let (uv, _, _) =
                    edge_uv_polyline(&edges0[idx], &s0, &chart0, split_tol, surface_tol, None)?;
                Some((idx, uv))
            })
            .collect();
        let b0: Vec<(usize, Vec<Vec<Point2>>)> = f1
            .edge_iter()
            .filter_map(|edge| {
                let idx = *edge_map1.get(&edge.id())?;
                let runs = edge_uv_runs(&edges1[idx], &s0, &chart0, split_tol, surface_tol);
                let mut copies = Vec::new();
                for run in runs {
                    copies.extend(shifted_copies(&run, &chart0, box0, split_tol * 4.0));
                }
                (!copies.is_empty()).then_some((idx, copies))
            })
            .collect();
        let b1: Vec<(usize, Vec<Point2>)> = f1
            .edge_iter()
            .filter_map(|edge| {
                let idx = *edge_map1.get(&edge.id())?;
                let (uv, _, _) =
                    edge_uv_polyline(&edges1[idx], &s1, &chart1, split_tol, surface_tol, None)?;
                Some((idx, uv))
            })
            .collect();
        let margin = split_tol * 4.0;
        for (ia, fa) in &a0 {
            let Some(ba) = poly_bbox(fa) else {
                continue;
            };
            for (ib, fb_copies) in &b0 {
                for fb in fb_copies {
                    let Some(bb) = poly_bbox(fb) else {
                        continue;
                    };
                    if !bbox_overlaps(ba, bb, margin) {
                        continue;
                    }
                    for sa in fa.windows(2) {
                        for sb in fb.windows(2) {
                            if let Some((s, _)) = crossing(sa[0], sa[1], sb[0], sb[1]) {
                                let seed = chart0.lift(&s0, sa[0] + (sa[1] - sa[0]) * s);
                                if let Some(at) = refine_curve_crossing(
                                    &edges0[*ia].curve(),
                                    &edges1[*ib].curve(),
                                    seed,
                                    split_tol,
                                ) {
                                    note_split(&mut splits0, *ia, &edges0[*ia], at, split_tol);
                                    note_split(&mut splits1, *ib, &edges1[*ib], at, split_tol);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Check f1 corners on f0.surface() against a0 in chart0.
        for (ib, _) in &b1 {
            for corner in [
                edges1[*ib].absolute_front().point(),
                edges1[*ib].absolute_back().point(),
            ] {
                let Some((u, v)) = chart0.project_point(&s0, corner, None, surface_tol) else {
                    continue;
                };
                let base = chart0.to_chart(u, v);
                for (du, dv) in chart0.periodic_shifts() {
                    let c2 =
                        Point2::new(base.x + du * chart0.scale_u, base.y + dv * chart0.scale_v);
                    for (ia, fa) in &a0 {
                        if fa
                            .windows(2)
                            .any(|s| segment_distance(c2, s[0], s[1]) <= split_tol)
                        {
                            note_split(&mut splits0, *ia, &edges0[*ia], corner, split_tol);
                        }
                    }
                }
            }
        }
        // Symmetrically check f0 corners on f1.surface() against b1 in chart1.
        for (ia, _) in &a0 {
            for corner in [
                edges0[*ia].absolute_front().point(),
                edges0[*ia].absolute_back().point(),
            ] {
                let Some((u, v)) = chart1.project_point(&s1, corner, None, surface_tol) else {
                    continue;
                };
                let base = chart1.to_chart(u, v);
                for (du, dv) in chart1.periodic_shifts() {
                    let c2 =
                        Point2::new(base.x + du * chart1.scale_u, base.y + dv * chart1.scale_v);
                    for (ib, fb) in &b1 {
                        if fb
                            .windows(2)
                            .any(|s| segment_distance(c2, s[0], s[1]) <= split_tol)
                        {
                            note_split(&mut splits1, *ib, &edges1[*ib], corner, split_tol);
                        }
                    }
                }
            }
        }
    }
    (splits0, splits1)
}

/// Applies computed edge splits across the entire shell so adjacent faces stay watertight.
/// Returns the updated shell and a map of old `FaceId` to new `FaceId` for rebuilt faces.
pub(super) fn apply_curved_splits<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell: &Shell<Point3, C, S>,
    edges: &[Edge<Point3, C>],
    splits: &CurvedSplits,
) -> AppliedSplits<C, S> {
    let mut pieces: HashMap<EdgeId<C>, Vec<Edge<Point3, C>>> = HashMap::default();
    for (index, edge) in edges.iter().enumerate() {
        let Some(list) = splits.get(&index) else {
            continue;
        };
        let mut list = list.clone();
        list.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut rest = edge.curve();
        let mut from = edge.absolute_front().clone();
        let mut made = Vec::new();
        for (_, point) in list {
            let Some(t) = rest.search_nearest_parameter(point, None, 64) else {
                continue;
            };
            let (t0, t1) = rest.range_tuple();
            if t <= t0 || t >= t1 {
                continue;
            }
            let cut_pt = rest.evaluate(t);
            let tail = rest.cut(t);
            let vertex = Vertex::new(cut_pt);
            let Ok(piece) = Edge::try_new(&from, &vertex, rest.clone()) else {
                continue;
            };
            made.push(piece);
            rest = tail;
            from = vertex;
        }
        if let Ok(piece) = Edge::try_new(&from, edge.absolute_back(), rest) {
            made.push(piece);
            pieces.insert(edge.id(), made);
        }
    }
    if pieces.is_empty() {
        return (shell.clone(), HashMap::default());
    }
    let mut remap = HashMap::default();
    let rebuilt: Shell<Point3, C, S> = shell
        .face_iter()
        .map(|face| {
            let any_split = face
                .absolute_boundaries()
                .iter()
                .flat_map(|wire| wire.iter())
                .any(|edge| pieces.contains_key(&edge.id()));
            if !any_split {
                return face.clone();
            }
            let wires: Vec<Wire<Point3, C>> = face
                .absolute_boundaries()
                .iter()
                .map(|wire| {
                    wire.iter()
                        .flat_map(|edge| match pieces.get(&edge.id()) {
                            None => vec![edge.clone()],
                            Some(made) if edge.orientation() => made.clone(),
                            Some(made) => made.iter().rev().map(Edge::inverse).collect(),
                        })
                        .collect()
                })
                .collect();
            let mut rebuilt = Face::new_unchecked(wires, face.surface());
            if !face.orientation() {
                rebuilt.invert();
            }
            remap.insert(face.id(), rebuilt.id());
            rebuilt
        })
        .collect();
    (rebuilt, remap)
}

fn same_place_uv(a: &[Point3], b: &[Point3], tol: f64) -> bool {
    if a.len() < 2 || b.len() < 2 {
        return false;
    }
    let (a0, a1) = (a[0], a[a.len() - 1]);
    let (b0, b1) = (b[0], b[b.len() - 1]);
    let ends = (a0.distance(b0) <= tol && a1.distance(b1) <= tol)
        || (a0.distance(b1) <= tol && a1.distance(b0) <= tol);
    ends && a.iter().all(|p| {
        b.windows(2).any(|s| {
            let ab = s[1] - s[0];
            let t = ((*p - s[0]).dot(ab) / ab.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
            (s[0] + ab * t).distance(*p) <= tol * 10.0
        })
    })
}

struct HalfEdge<C> {
    edge: Edge<Point3, C>,
    from: usize,
    to: usize,
    leave: f64,
    arrive: f64,
    uv: Vec<Point2>,
}

/// Arranges a curved face together with partner boundary edges in 2D UV space,
/// returning closed sub-faces tagged with their overlap classification.
pub(super) fn arrange_uv_face<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
    partners: &[&Face<Point3, C, S>],
    surface_tol: f64,
    uv_tol: f64,
) -> ArrangeOutcome<C, S> {
    let surface = face.surface();
    let Some(chart) = UvChart::for_face(face) else {
        return ArrangeOutcome::Unsplit;
    };
    let Some(mut own_outline) = face_uv_outline(face, &chart, uv_tol, surface_tol) else {
        return ArrangeOutcome::Unsplit;
    };
    let raw_area: f64 = own_outline.iter().map(|p| polygon_area(p)).sum();
    if raw_area.abs() <= uv_tol * uv_tol {
        return ArrangeOutcome::Unsplit;
    }
    let flip_y = raw_area < 0.0;
    let norm = |p: Point2| {
        if flip_y { Point2::new(p.x, -p.y) } else { p }
    };
    if flip_y {
        for poly in &mut own_outline {
            for p in poly {
                p.y = -p.y;
            }
        }
    }
    let own_area = raw_area.abs();
    let Some(own_box) = uv_bbox(&own_outline) else {
        return ArrangeOutcome::Unsplit;
    };

    let mut vertices_3d: Vec<Vertex<Point3>> = Vec::new();
    let mut vertices_uv: Vec<Point2> = Vec::new();
    let vertex_of = |vertices_3d: &mut Vec<Vertex<Point3>>,
                     vertices_uv: &mut Vec<Point2>,
                     p3: Point3,
                     p2: Point2,
                     existing: Option<&Vertex<Point3>>|
     -> usize {
        if let Some(found) = vertices_uv.iter().position(|q| q.distance(p2) <= uv_tol) {
            return found;
        }
        // Share the underlying 3D Vertex across periodic UV twins while keeping
        // the 2D UV graph nodes distinct.
        let shared = existing.cloned().or_else(|| {
            vertices_3d
                .iter()
                .find(|v| v.point().distance(p3) <= surface_tol)
                .cloned()
        });
        vertices_3d.push(shared.unwrap_or_else(|| Vertex::new(p3)));
        vertices_uv.push(p2);
        vertices_3d.len() - 1
    };

    let direction = |a: Point2, b: Point2| (b.y - a.y).atan2(b.x - a.x);
    let mut halves: Vec<HalfEdge<C>> = Vec::new();
    let mut boundary_pts: Vec<Vec<Point3>> = Vec::new();
    for wire in face.absolute_boundaries() {
        let mut hint = None;
        for edge in wire.edge_iter() {
            let Some((uv_raw, pts, last)) =
                edge_uv_polyline(edge, &surface, &chart, uv_tol, surface_tol, hint)
            else {
                return ArrangeOutcome::Unsplit;
            };
            hint = Some(last);
            let uv: Vec<Point2> = uv_raw.into_iter().map(norm).collect();
            let n = uv.len();
            if n < 2 {
                continue;
            }
            let from = vertex_of(
                &mut vertices_3d,
                &mut vertices_uv,
                edge.front().point(),
                uv[0],
                Some(edge.front()),
            );
            let to = vertex_of(
                &mut vertices_3d,
                &mut vertices_uv,
                edge.back().point(),
                uv[n - 1],
                Some(edge.back()),
            );
            halves.push(HalfEdge {
                edge: edge.clone(),
                from,
                to,
                leave: direction(uv[0], uv[1]),
                arrive: direction(uv[n - 1], uv[n - 2]),
                uv,
            });
            boundary_pts.push(pts);
        }
    }

    let mut seen_cutters = HashSet::default();
    let mut added_cutter = false;
    for partner in partners {
        for edge in partner.edge_iter() {
            let abs_edge = edge.absolute_clone();
            if !seen_cutters.insert(abs_edge.id()) {
                continue;
            }
            let Some((uv_raw, pts, _)) =
                edge_uv_polyline(&abs_edge, &surface, &chart, uv_tol, surface_tol, None)
            else {
                continue;
            };
            if pts.len() < 2
                || boundary_pts
                    .iter()
                    .any(|b| same_place_uv(b, &pts, surface_tol))
            {
                continue;
            }
            let uv_norm: Vec<Point2> = uv_raw.into_iter().map(norm).collect();
            let copies = shifted_copies(&uv_norm, &chart, own_box, uv_tol * 4.0);
            for uv in copies {
                let n = uv.len();
                let mid = if n > 2 {
                    uv[n / 2]
                } else {
                    uv[0] + (uv[1] - uv[0]) * 0.5
                };
                if !inside(&own_outline, mid) || on_outline(&own_outline, mid, uv_tol) {
                    continue;
                }
                let from = vertex_of(
                    &mut vertices_3d,
                    &mut vertices_uv,
                    abs_edge.front().point(),
                    uv[0],
                    None,
                );
                let to = vertex_of(
                    &mut vertices_3d,
                    &mut vertices_uv,
                    abs_edge.back().point(),
                    uv[n - 1],
                    None,
                );
                let Ok(made) =
                    Edge::try_new(&vertices_3d[from], &vertices_3d[to], abs_edge.curve())
                else {
                    continue;
                };
                added_cutter = true;
                halves.push(HalfEdge {
                    edge: made.clone(),
                    from,
                    to,
                    leave: direction(uv[0], uv[1]),
                    arrive: direction(uv[n - 1], uv[n - 2]),
                    uv: uv.clone(),
                });
                let rev: Vec<Point2> = uv.iter().rev().copied().collect();
                halves.push(HalfEdge {
                    edge: made.inverse(),
                    from: to,
                    to: from,
                    leave: direction(rev[0], rev[1]),
                    arrive: direction(rev[n - 1], rev[n - 2]),
                    uv: rev,
                });
            }
        }
    }

    if !added_cutter {
        return ArrangeOutcome::Unsplit;
    }

    let count = halves.len();
    let mut used = vec![false; count];
    let mut cycles: Vec<Vec<usize>> = Vec::new();
    for start in 0..count {
        if used[start] {
            continue;
        }
        let mut cycle = vec![start];
        used[start] = true;
        let mut here = start;
        loop {
            let back = halves[here].arrive;
            let Some(next) = (0..count)
                .filter(|&k| halves[k].from == halves[here].to)
                .min_by(|&a, &b| {
                    let turn = |k: usize| {
                        if halves[k].edge.id() == halves[here].edge.id() {
                            return std::f64::consts::TAU;
                        }
                        let mut t = back - halves[k].leave;
                        while t <= 1.0e-12 {
                            t += std::f64::consts::TAU;
                        }
                        while t > std::f64::consts::TAU {
                            t -= std::f64::consts::TAU;
                        }
                        t
                    };
                    turn(a).total_cmp(&turn(b))
                })
            else {
                return ArrangeOutcome::Failed;
            };
            if next == start {
                break;
            }
            if used[next] || cycle.len() > count {
                return ArrangeOutcome::Failed;
            }
            used[next] = true;
            cycle.push(next);
            here = next;
        }
        cycles.push(cycle);
    }

    let polygon = |cycle: &[usize]| -> Vec<Point2> {
        cycle
            .iter()
            .flat_map(|&k| {
                let uv = &halves[k].uv;
                uv[..uv.len() - 1].to_vec()
            })
            .collect()
    };
    let shapes: Vec<(Vec<usize>, Vec<Point2>, f64)> = cycles
        .into_iter()
        .map(|cycle| {
            let pts = polygon(&cycle);
            let area = polygon_area(&pts);
            (cycle, pts, area)
        })
        .collect();
    let outers: Vec<usize> = (0..shapes.len())
        .filter(|&k| shapes[k].2 > uv_tol * uv_tol)
        .collect();
    let total_outer: f64 = outers.iter().map(|&k| shapes[k].2).sum();
    let total_hole: f64 = shapes
        .iter()
        .filter(|s| s.2 < -uv_tol * uv_tol)
        .map(|s| s.2)
        .sum();
    let net_area = total_outer + total_hole;
    if (net_area - own_area).abs() > own_area * 0.01 {
        return ArrangeOutcome::Failed;
    }

    let mut holes_of: Vec<Vec<usize>> = vec![Vec::new(); shapes.len()];
    for hole in (0..shapes.len()).filter(|&k| shapes[k].2 < -uv_tol * uv_tol) {
        let hole_pts = &shapes[hole].1;
        let n = hole_pts.len();
        let Some((a, b)) = (0..n)
            .map(|i| (hole_pts[i], hole_pts[(i + 1) % n]))
            .max_by(|x, y| (x.1 - x.0).magnitude().total_cmp(&(y.1 - y.0).magnitude()))
        else {
            continue;
        };
        let along = b - a;
        let left = Vector2::new(-along.y, along.x).normalize();
        let probe = a + along * 0.5 + left * (along.magnitude() * 1.0e-3).max(uv_tol * 4.0);
        let Some(owner) = outers
            .iter()
            .copied()
            .filter(|&o| inside(&[shapes[o].1.clone()], probe))
            .min_by(|&a, &b| shapes[a].2.total_cmp(&shapes[b].2))
        else {
            return ArrangeOutcome::Failed;
        };
        holes_of[owner].push(hole);
    }

    let mut out = Vec::new();
    for &o in &outers {
        let wires: Vec<Wire<Point3, C>> = once(o)
            .chain(holes_of[o].iter().copied())
            .map(|k| {
                let cycle = &shapes[k].0;
                if flip_y {
                    cycle
                        .iter()
                        .rev()
                        .map(|&h| halves[h].edge.inverse())
                        .collect()
                } else {
                    cycle.iter().map(|&h| halves[h].edge.clone()).collect()
                }
            })
            .collect();
        let mut piece = Face::new_unchecked(wires, surface.clone());
        if !face.orientation() {
            piece.invert();
        }
        let mark = partners
            .iter()
            .find_map(|partner| uv_faces_overlap(&piece, partner, surface_tol, uv_tol))
            .map(|(_, same)| {
                if same {
                    Overlap::Same
                } else {
                    Overlap::Opposite
                }
            });
        out.push((piece, mark));
    }
    ArrangeOutcome::Split(out)
}
