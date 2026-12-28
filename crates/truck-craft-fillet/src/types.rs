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

fn sampled_nurbs_include<C>(surface: &NurbsSurface<Vector4>, curve: &C) -> bool
where
    C: ParametricCurve<Point = Point3> + BoundedCurve,
{
    let (t0, t1) = curve.range_tuple();
    let mut hint = None;
    (0..=32).all(|index| {
        let t = t0 + (t1 - t0) * (index as f64 / 32.0);
        let point = curve.evaluate(t);
        let Some((u, v)) = surface.search_nearest_parameter(point, hint, 64) else {
            return false;
        };
        hint = Some((u, v));
        surface.evaluate(u, v).near(&point)
    })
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

impl NotStrictlyCut for Edge {
    fn pre_cut(&self, vertex: &Vertex, mut curve0: Curve, t: f64) -> (Self, Self) {
        let curve1 = curve0.cut(t);
        let mut edge0 = Edge::new(self.absolute_front(), vertex, curve0);
        let mut edge1 = Edge::new(vertex, self.absolute_back(), curve1);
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
        let (t0, t1) = curve0.range_tuple();
        if t < t0 + TOLERANCE || t1 - TOLERANCE < t {
            return None;
        }
        Some(self.pre_cut(vertex, curve0, t))
    }

    fn not_strictly_cut_with_parameter(&self, vertex: &Vertex, t: f64) -> Option<(Self, Self)> {
        let curve0 = self.curve();
        let (t0, t1) = curve0.range_tuple();
        if t < t0 + TOLERANCE || t1 - TOLERANCE < t {
            return None;
        }
        Some(self.pre_cut(vertex, curve0, t))
    }
}
