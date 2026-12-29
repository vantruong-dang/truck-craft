use derive_more::From;
use truck_craft_geometry::prelude::*;

/// A parametric curve defined by a line in parameter space on a NURBS surface.
pub type ParameterCurveLinear = ParameterCurve<Line<Point2>, NurbsSurface<Vector4>>;

#[allow(clippy::enum_variant_names)]
#[derive(
    Clone,
    Debug,
    ParametricCurve,
    BoundedCurve,
    ParameterDivision1D,
    Cut,
    From,
    Invertible,
    SearchParameterD1,
    SearchNearestParameterD1,
)]
pub(crate) enum Curve {
    NurbsCurve(NurbsCurve<Vector4>),
    ParameterCurve(ParameterCurveLinear),
    IntersectionCurve(
        IntersectionCurve<
            ParameterCurveLinear,
            Box<NurbsSurface<Vector4>>,
            Box<NurbsSurface<Vector4>>,
        >,
    ),
}

truck_craft_topology::prelude!(Point3, Curve, NurbsSurface<Vector4>, pub(super));

fn same_nurbs_surface(lhs: &NurbsSurface<Vector4>, rhs: &NurbsSurface<Vector4>) -> bool {
    let ((lu0, lu1), (lv0, lv1)) = lhs.range_tuple();
    let ((ru0, ru1), (rv0, rv1)) = rhs.range_tuple();
    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)]
        .into_iter()
        .all(|(s, t)| {
            let lp = lhs.evaluate(lu0 + (lu1 - lu0) * s, lv0 + (lv1 - lv0) * t);
            let rp = rhs.evaluate(ru0 + (ru1 - ru0) * s, rv0 + (rv1 - rv0) * t);
            lp.near(&rp)
        })
}

pub(super) fn sampled_nurbs_include<C>(surface: &NurbsSurface<Vector4>, curve: &C) -> bool
where
    C: ParametricCurve<Point = Point3> + BoundedCurve,
{
    let (t0, t1) = curve.range_tuple();
    let mut hint = None;
    (0..=32).all(|index| {
        let t = t0 + (t1 - t0) * (index as f64 / 32.0);
        let point = curve.evaluate(t);
        let Some((u, v)) = surface
            .search_nearest_parameter(point, hint, 64)
            .filter(|&(u, v)| surface.evaluate(u, v).near(&point))
            .or_else(|| surface.search_nearest_parameter(point, None, 64))
        else {
            return false;
        };
        hint = Some((u, v));
        surface.evaluate(u, v).near(&point)
    })
}

/// Snaps the start and/or end homogeneous control points of `curve` to exact
/// target 3D positions while preserving their weights.
pub(super) fn snap_nurbs_curve_endpoints(
    curve: &mut NurbsCurve<Vector4>,
    start: Option<Point3>,
    end: Option<Point3>,
) {
    if let Some(target) = start
        && let Some(first) = curve.control_points_mut().next()
    {
        let w = first.w;
        *first = Vector4::new(target.x * w, target.y * w, target.z * w, w);
    }
    if let Some(target) = end
        && let Some(last) = curve.control_points_mut().last()
    {
        let w = last.w;
        *last = Vector4::new(target.x * w, target.y * w, target.z * w, w);
    }
}

/// Checks full face-wire consistency for the private internal shell types.
///
/// The exact NURBS `IncludeCurve` test can reject curves that external callers
/// restore through their original plane/line carriers; complementing it with a
/// sampled geometric fallback keeps valid restored faces passing while still
/// rejecting detached curves from invalid fillet/chamfer outputs.
pub(super) fn shell_is_geometrically_consistent(shell: &Shell) -> bool {
    shell.iter().all(|face| {
        let surface = face.surface();
        face.edge_iter().all(|edge| {
            edge.is_geometric_consistent()
                && match edge.curve() {
                    Curve::NurbsCurve(curve) => {
                        surface.include(&curve) || sampled_nurbs_include(&surface, &curve)
                    }
                    Curve::ParameterCurve(parameter) => {
                        same_nurbs_surface(parameter.surface(), &surface)
                            || sampled_nurbs_include(&surface, &parameter)
                    }
                    Curve::IntersectionCurve(intersection) => {
                        same_nurbs_surface(intersection.surface0().as_ref(), &surface)
                            || same_nurbs_surface(intersection.surface1().as_ref(), &surface)
                            || sampled_nurbs_include(&surface, intersection.leader())
                    }
                }
        })
    })
}

pub(super) fn squared_distance(a: Point3, b: Point3) -> f64 {
    let d = a - b;
    d.x * d.x + d.y * d.y + d.z * d.z
}

pub(super) fn approximate_edge_length(edge: &Edge, sample_count: usize) -> f64 {
    let curve = edge.curve();
    let (t0, t1) = curve.range_tuple();
    let points: Vec<_> = (0..=sample_count)
        .map(|i| t0 + (t1 - t0) * (i as f64) / (sample_count as f64))
        .map(|t| curve.evaluate(t))
        .collect();
    points
        .windows(2)
        .map(|window| squared_distance(window[0], window[1]).sqrt())
        .sum()
}

/// Trait alias for curves usable in fillet operations.
pub trait FilletCurve: ParametricCurve3D + BoundedCurve + ParameterDivision1D {}
impl<C: ParametricCurve3D + BoundedCurve + ParameterDivision1D> FilletCurve for C {}

/// Builds an edge whose stored curve runs from `front` to `back`.
///
/// `Edge::is_geometric_consistent` compares the un-oriented curve endpoints
/// with the edge's absolute vertices, so a curve supplied in the opposite
/// direction must be inverted before it is bound to the edge.
pub(super) fn consistent_edge(front: &Vertex, back: &Vertex, mut curve: Curve) -> Option<Edge> {
    let curve_front = curve.front();
    let curve_back = curve.back();
    let forward = curve_front.near(&front.point()) && curve_back.near(&back.point());
    let reversed = curve_front.near(&back.point()) && curve_back.near(&front.point());
    if !forward && reversed {
        curve.invert();
    }
    Edge::try_new(front, back, curve).ok()
}

pub(super) trait NotStrictlyCut: Sized {
    fn pre_cut(&self, vertex: &Vertex, curve: Curve, t: f64) -> (Self, Self);
    fn not_strictly_cut(&self, vertex: &Vertex) -> Option<(Self, Self)>;
    fn not_strictly_cut_with_parameter(&self, vertex: &Vertex, t: f64) -> Option<(Self, Self)>;
}

const PARAM_CUT_REL_EPS: f64 = 1.0e-12;
const ENDPOINT_CLEARANCE_REL: f64 = 1.0e-3;

/// Returns `true` when `t` lies strictly inside `curve0`'s parameter range and
/// `vertex` clears both curve endpoints by a scale-covariant geometric margin.
// INVARIANT (WHY): Comparing normalized curve parameter `t in [0, 1]` directly
// against absolute `TOLERANCE` (`1e-6`) falsely rejects micro-chamfer and
// micro-fillet cuts (e.g. `d = 2e-5` on an edge of length `20..100` where
// `t = d / L <= 1e-6`) and breaks `0.01x` scale covariance, while exact
// endpoint overflow cuts (`r == edge_len`) still have zero 3D clearance and
// fail closed. Guarded by
// `stage3a_fillet_acid::chained_fillet_then_micro_chamfer` and
// `phase_c3::single_edge_fillet_overflow_boundary_refuses_without_mutating`.
fn interior_cut_valid(curve0: &Curve, vertex: &Vertex, t: f64) -> bool {
    let (t0, t1) = curve0.range_tuple();
    let span = (t1 - t0).abs();
    if !(t.is_finite() && span.is_finite() && span > 0.0) {
        return false;
    }
    let param_eps = PARAM_CUT_REL_EPS * span;
    if t <= t0 + param_eps || t >= t1 - param_eps {
        return false;
    }
    let p0 = curve0.subs(t0);
    let p1 = curve0.subs(t1);
    let chord = p0.distance(p1);
    let min_clear = (TOLERANCE * ENDPOINT_CLEARANCE_REL * chord)
        .min(TOLERANCE * 0.5)
        .max(PARAM_CUT_REL_EPS * chord.max(1.0));
    let vpt = vertex.point();
    vpt.distance(p0) > min_clear && vpt.distance(p1) > min_clear
}

/// Splits a NURBS curve at parameter `t` without `BsplineCurve::cut` snapping
/// micro-offsets (`t - t0 <= TOLERANCE`) back onto an endpoint.
// INVARIANT (WHY): `BsplineCurve::cut(t)` rejects or snaps knots within
// `TOLERANCE (1e-6)` of the domain endpoints in parameter space. For a micro
// chamfer (e.g. `d = 2e-5` on an edge of length `20..100` where `t = d / L <=
// 1e-6`), raw `cut(t)` leaves the split endpoint `2e-5` away from `vertex`,
// failing `Edge::is_geometric_consistent()`. Scaling the knot vector so the
// smaller parameter gap exceeds `1.0` before Boehm knot insertion, then
// normalizing both halves back to `[0, 1]` and seating the split control point
// on `vertex`, preserves exact geometry at arbitrary micro ratios and scales.
// Guarded by `stage3a_fillet_acid::chained_fillet_then_micro_chamfer`.
pub(super) fn cut_nurbs_exact_at_vertex(
    mut curve0: NurbsCurve<Vector4>,
    t: f64,
    vertex: Point3,
) -> (NurbsCurve<Vector4>, NurbsCurve<Vector4>) {
    let (t0, t1) = curve0.range_tuple();
    let min_gap = (t - t0).min(t1 - t);
    let scale = if min_gap > 0.0 && min_gap < 1.0e-3 {
        (1.0 / min_gap).min(1.0e10)
    } else {
        1.0
    };
    let mut curve1 = if scale > 1.0 {
        let (knots, cps) = BsplineCurve::from(curve0).destruct();
        let scaled_knots: Vec<f64> = knots.iter().map(|&k| (k - t0) * scale).collect();
        let mut scaled = NurbsCurve::new(BsplineCurve::new(KnotVector::from(scaled_knots), cps));
        let mut right = scaled.cut((t - t0) * scale);
        scaled.knot_normalize();
        right.knot_normalize();
        curve0 = scaled;
        right
    } else {
        curve0.cut(t)
    };
    snap_nurbs_curve_endpoints(&mut curve0, None, Some(vertex));
    snap_nurbs_curve_endpoints(&mut curve1, Some(vertex), None);
    (curve0, curve1)
}

impl NotStrictlyCut for Edge {
    fn pre_cut(&self, vertex: &Vertex, curve0: Curve, t: f64) -> (Self, Self) {
        let (c0, c1) = match curve0 {
            Curve::NurbsCurve(nc) => {
                let (left, right) = cut_nurbs_exact_at_vertex(nc, t, vertex.point());
                (Curve::NurbsCurve(left), Curve::NurbsCurve(right))
            }
            mut other => {
                let right = other.cut(t);
                (other, right)
            }
        };
        let mut edge0 = Edge::new(self.absolute_front(), vertex, c0);
        let mut edge1 = Edge::new(vertex, self.absolute_back(), c1);
        match self.orientation() {
            true => (edge0, edge1),
            false => {
                edge0.invert();
                edge1.invert();
                (edge1, edge0)
            }
        }
    }
    fn not_strictly_cut(&self, vertex: &Vertex) -> Option<(Self, Self)> {
        let curve0 = self.curve();
        let t = curve0.search_nearest_parameter(vertex.point(), None, 100)?;
        if !interior_cut_valid(&curve0, vertex, t) {
            return None;
        }
        Some(self.pre_cut(vertex, curve0, t))
    }

    fn not_strictly_cut_with_parameter(&self, vertex: &Vertex, t: f64) -> Option<(Self, Self)> {
        let curve0 = self.curve();
        if !interior_cut_valid(&curve0, vertex, t) {
            return None;
        }
        Some(self.pre_cut(vertex, curve0, t))
    }
}
