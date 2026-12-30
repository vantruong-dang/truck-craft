//! Classic (0.3.2) boolean loops store.
//!
//! Ported verbatim from the published 0.3.2 crate's `transversal::loops_store`,
//! adjusted only for the graft: the marching intersection-curve backend now
//! yields a raw [`IntersectionCurve`] leader (the 0.3.2 parameter wrapper was
//! dropped), so the `.into()` that unwrapped the wrapper is gone.

#![allow(clippy::many_single_char_names)]

use super::analytic_curves::ClippedCurve;
use super::intersection_curve;
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use truck_craft_core::cgmath64::*;
use truck_craft_geometry::analytic_ssi::CanonicalSurface;
use truck_craft_geometry::prelude::*;
use truck_craft_geometry::spine::{ComputeBudget, ScratchVec};
use truck_craft_meshing::prelude::*;
use truck_craft_topology::{Vertex, *};

type PolylineCurve = truck_craft_meshing::prelude::PolylineCurve<Point3>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShapesOpStatus {
    Unknown,
    And,
    Or,
}

impl ShapesOpStatus {
    fn not(self) -> Self {
        match self {
            Self::Unknown => Self::Unknown,
            Self::And => Self::Or,
            Self::Or => Self::And,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct BoundaryWire<P, C> {
    wire: Wire<P, C>,
    status: ShapesOpStatus,
}

impl<P, C> BoundaryWire<P, C> {
    #[inline(always)]
    pub(super) fn new(wire: Wire<P, C>, status: ShapesOpStatus) -> Self {
        Self { wire, status }
    }
    #[inline(always)]
    pub(super) fn status(&self) -> ShapesOpStatus {
        self.status
    }
    #[inline(always)]
    pub(super) fn inverse(&self) -> Self {
        Self {
            wire: self.wire.inverse(),
            status: self.status.not(),
        }
    }
    #[inline(always)]
    pub(super) fn clear_status(&mut self) {
        self.status = ShapesOpStatus::Unknown;
    }
}

impl ShapesOpStatus {
    fn from_is_curve<C, S0, S1>(curve: &IntersectionCurve<C, S0, S1>) -> Option<ShapesOpStatus>
    where
        C: ParametricCurve3D + BoundedCurve,
        S0: ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
        S1: ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
    {
        let (t0, t1) = curve.range_tuple();
        let t = (t0 + t1) / 2.0;
        let (_, pt0, pt1) = curve.search_triple(t, 100)?;
        let der = curve.leader().derivative(t);
        let normal0 = curve.surface0().normal(pt0[0], pt0[1]);
        let normal1 = curve.surface1().normal(pt1[0], pt1[1]);
        match normal0.cross(der).dot(normal1) > 0.0 {
            true => Some(ShapesOpStatus::Or),
            false => Some(ShapesOpStatus::And),
        }
    }
}

impl<P, C> std::ops::Deref for BoundaryWire<P, C> {
    type Target = Wire<P, C>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.wire
    }
}

impl<P, C> std::ops::DerefMut for BoundaryWire<P, C> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.wire
    }
}

#[derive(Clone, Debug)]
pub(super) struct Loops<P, C>(Vec<BoundaryWire<P, C>>);
#[derive(Clone, Debug)]
pub(super) struct LoopsStore<P, C>(Vec<Loops<P, C>>);

impl<P, C> std::ops::Deref for Loops<P, C> {
    type Target = Vec<BoundaryWire<P, C>>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<P, C> std::ops::DerefMut for Loops<P, C> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<P, C> std::ops::Deref for LoopsStore<P, C> {
    type Target = Vec<Loops<P, C>>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<P, C> std::ops::DerefMut for LoopsStore<P, C> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<P, C> FromIterator<BoundaryWire<P, C>> for Loops<P, C> {
    #[inline(always)]
    fn from_iter<I: IntoIterator<Item = BoundaryWire<P, C>>>(iter: I) -> Self {
        Self(Vec::from_iter(iter))
    }
}

impl<'a, P, C, S> From<&'a Face<P, C, S>> for Loops<P, C> {
    #[inline(always)]
    fn from(face: &'a Face<P, C, S>) -> Loops<P, C> {
        face.absolute_boundaries()
            .iter()
            .map(|wire| BoundaryWire::new(wire.clone(), ShapesOpStatus::Unknown))
            .collect()
    }
}

impl<'a, P: 'a, C: 'a, S: 'a> FromIterator<&'a Face<P, C, S>> for LoopsStore<P, C> {
    fn from_iter<I: IntoIterator<Item = &'a Face<P, C, S>>>(iter: I) -> Self {
        Self(iter.into_iter().map(Loops::from).collect())
    }
}

impl<'a, P, C> IntoIterator for &'a LoopsStore<P, C> {
    type Item = <&'a Vec<Loops<P, C>> as IntoIterator>::Item;
    type IntoIter = <&'a Vec<Loops<P, C>> as IntoIterator>::IntoIter;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

#[derive(Clone, Debug, Copy, PartialEq)]
enum ParameterKind {
    Front,
    Back,
    Inner(f64),
}

impl ParameterKind {
    // INVARIANT (WHY): Classify boundary attachment endpoints by world-space
    // distance to `curve.subs(t0)` / `curve.subs(t1)` rather than normalized
    // parameter distance `|t - t0| <= TOLERANCE`, because on a long edge
    // (`L >= 50`), a `2e-5` micro-offset has `t = 4e-7 < TOLERANCE` yet is
    // `20 * TOLERANCE` away from the corner in 3D. Guarded by
    // `stage2g_2a_ram_and_transversal::micro_offset_2e5_union_closes_cleanly`.
    fn try_new_world<P: Tolerance, C: BoundedCurve<Point = P>>(
        curve: &C,
        pt: P,
        t: f64,
    ) -> Option<ParameterKind> {
        let (t0, t1) = curve.range_tuple();
        let span = t1 - t0;
        if span.so_small() {
            return None;
        }
        if curve.subs(t0).near(&pt) || (t - t0).abs() <= span * 1.0e-12 {
            Some(ParameterKind::Front)
        } else if curve.subs(t1).near(&pt) || (t1 - t).abs() <= span * 1.0e-12 {
            Some(ParameterKind::Back)
        } else if t0 < t && t < t1 {
            Some(ParameterKind::Inner((t - t0) / span))
        } else {
            None
        }
    }

    fn inner_fraction(t: f64, (t0, t1): (f64, f64)) -> f64 {
        let span = t1 - t0;
        if span.so_small() {
            0.0
        } else {
            (t - t0) / span
        }
    }
}

/// Splits `edge` at parameter `t`, falling back to direct curve cutting when
/// `t` lies strictly inside `(t0, t1)` with world-space distinct endpoints
/// even if `t - t0 < TOLERANCE` in normalized parameter units.
// INVARIANT (WHY): `Edge::cut_with_parameter` rejects `t < t0 + TOLERANCE` in
// normalized parameter space, which breaks `2e-5` micro-offsets on long edges
// (`L >= 50`). Cutting the underlying curve directly preserves exact endpoint
// consistency without collapsing micro-steps. Guarded by
// `stage2g_2a_ram_and_transversal::micro_offset_2e5_union_closes_cleanly`.
fn endpoint_snap_chord_parameter<C>(curve: &C, pt: Point3) -> Option<f64>
where
    C: BoundedCurve<Point = Point3>,
{
    let (t0, t1) = curve.range_tuple();
    let (t_lo, t_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
    let span = t_hi - t_lo;
    if span <= TOLERANCE * 4.0 {
        return None;
    }
    let probes = [
        (t_lo, t_lo + TOLERANCE * 2.0),
        (t_hi - TOLERANCE * 2.0, t_hi),
    ];
    for (ta, tb) in probes {
        let pa = curve.subs(ta);
        let pb = curve.subs(tb);
        let seg = pb - pa;
        let len2 = seg.magnitude2();
        if len2 <= TOLERANCE * TOLERANCE {
            continue;
        }
        let ratio = (pt - pa).dot(seg) / len2;
        if (0.0..=1.0).contains(&ratio) && (pa + seg * ratio).distance(pt) <= TOLERANCE {
            return Some(ta + (tb - ta) * ratio);
        }
    }
    None
}

fn cut_edge_at_parameter_with_surfaces<C, S>(
    edge: &Edge<Point3, C>,
    vertex: &Vertex<Point3>,
    t: f64,
    own_surface: &S,
    other_surface: &S,
) -> Option<(Edge<Point3, C>, Edge<Point3, C>)>
where
    C: Clone
        + BoundedCurve<Point = Point3>
        + Cut<Point = Point3>
        + SnapCurveEndpoints
        + From<
            SurfaceCurve<
                BsplineCurve<Point3>,
                S,
                S,
                ParameterCurve<BoundaryCurve2D, S>,
                ParameterCurve<BoundaryCurve2D, S>,
            >,
        >,
    S: Clone,
{
    if let Some((edge0, edge1)) = cut_edge_at_parameter(edge, vertex, t) {
        // INVARIANT (WHY): Splitting an edge inside `CanonicalFrame`-normalized
        // coordinates at a vertex within `TOLERANCE` (e.g. `2.5e-7` at `100x`
        // scale) leaves a sub-`TOLERANCE` curve/vertex offset that magnifies
        // past `TOLERANCE` (`1e-3`) upon `4000x` unscaling unless both split
        // halves snap their endpoints to `vertex.point()`. Guarded by
        // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
        const SPLIT_SNAP_FLOOR: f64 = 1.0e-12;
        const SPLIT_SNAP_LIMIT: f64 = TOLERANCE * 2.0;
        let snap_piece = |piece: Edge<Point3, C>| -> Edge<Point3, C> {
            let mut curve = piece.curve();
            let fp = piece.absolute_front().point();
            let bp = piece.absolute_back().point();
            let max_d = curve.front().distance(fp).max(curve.back().distance(bp));
            if max_d > SPLIT_SNAP_FLOOR && max_d <= SPLIT_SNAP_LIMIT {
                curve.snap_endpoints(fp, bp);
                if let Ok(rebuilt) =
                    Edge::try_new(piece.absolute_front(), piece.absolute_back(), curve)
                {
                    return rebuilt;
                }
            }
            piece
        };
        return Some((snap_piece(edge0), snap_piece(edge1)));
    }
    // INVARIANT (WHY): When a crossing vertex `V_a` sits inside `BsplineCurve`'s
    // `TOLERANCE` endpoint-snap zone (`|t - t0| <= TOLERANCE` on a long edge,
    // e.g. `9.8e-6` from `V0` in `acid-4`), `BsplineCurve::cut(t)` collapses the
    // short half to `[t0, t0]` while leaving the long half intact. Replace only
    // the collapsed micro-segment with an exact `[0, 1]` linear `SurfaceCurve`
    // and snap the surviving long half's endpoint to `vertex`, preserving exact
    // `Face::is_geometric_consistent` on all adjacent faces. Guarded by
    // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
    let base = edge.curve();
    let (t0, t1) = base.range_tuple();
    let (t_lo, t_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
    let pt = vertex.point();
    let front_pt = edge.absolute_front().point();
    let back_pt = edge.absolute_back().point();
    if pt.distance(front_pt) <= TOLERANCE || pt.distance(back_pt) <= TOLERANCE {
        return None;
    }
    let make_linear = |a: Point3, b: Point3| -> C {
        let leader = BsplineCurve::new(KnotVector::bezier_knot(1), vec![a, b]);
        SurfaceCurve::with_boundaries(
            own_surface.clone(),
            other_surface.clone(),
            leader,
            None,
            None,
        )
        .into()
    };
    if (t - t_lo).abs() <= TOLERANCE * 2.0 {
        let head = make_linear(front_pt, pt);
        let mut tail = base;
        tail.snap_endpoints(pt, back_pt);
        let edge0 = Edge::try_new(edge.absolute_front(), vertex, head).ok()?;
        let edge1 = Edge::try_new(vertex, edge.absolute_back(), tail).ok()?;
        Some((edge0, edge1))
    } else if (t_hi - t).abs() <= TOLERANCE * 2.0 {
        let mut head = base;
        head.snap_endpoints(front_pt, pt);
        let tail = make_linear(pt, back_pt);
        let edge0 = Edge::try_new(edge.absolute_front(), vertex, head).ok()?;
        let edge1 = Edge::try_new(vertex, edge.absolute_back(), tail).ok()?;
        Some((edge0, edge1))
    } else {
        None
    }
}

fn has_positive_parameter_span<C: BoundedCurve>(curve: &C) -> bool {
    let (t0, t1) = curve.range_tuple();
    t0.is_finite() && t1.is_finite() && t1 > t0
}

fn cut_edge_at_parameter<P, C>(
    edge: &Edge<P, C>,
    vertex: &Vertex<P>,
    t: f64,
) -> Option<(Edge<P, C>, Edge<P, C>)>
where
    P: Copy + Tolerance,
    C: Clone + BoundedCurve<Point = P> + Cut<Point = P>,
{
    if let Some((edge0, edge1)) = edge.cut_with_parameter(vertex, t) {
        return (has_positive_parameter_span(&edge0.curve())
            && has_positive_parameter_span(&edge1.curve()))
        .then_some((edge0, edge1));
    }
    let mut head = edge.curve();
    let (t0, t1) = head.range_tuple();
    let span = t1 - t0;
    if !(t > t0 + span * 1.0e-12 && t < t1 - span * 1.0e-12) {
        return None;
    }
    let pt = vertex.point();
    if !head.subs(t).near(&pt) || head.subs(t0).near(&pt) || head.subs(t1).near(&pt) {
        return None;
    }
    let tail = head.cut(t);
    if !has_positive_parameter_span(&head) || !has_positive_parameter_span(&tail) {
        return None;
    }
    let edge0 = Edge::try_new(edge.absolute_front(), vertex, head).ok()?;
    let edge1 = Edge::try_new(vertex, edge.absolute_back(), tail).ok()?;
    Some((edge0, edge1))
}

impl<C: Clone> Loops<Point3, C> {
    fn search_parameter_bounded(
        &self,
        pt: Point3,
        skip_edges: &HashSet<EdgeId<C>>,
    ) -> Option<(usize, usize, ParameterKind)>
    where
        C: BoundedCurve<Point = Point3>
            + TryIntoHomogeneousBsplineCurve
            + SearchParameter<CurveParameter, Point = Point3>
            + SearchNearestParameter<CurveParameter, Point = Point3>,
    {
        self.iter()
            .enumerate()
            .flat_map(move |(wire_index, wire)| {
                wire.iter()
                    .enumerate()
                    .map(move |(edge_index, edge)| (wire_index, edge_index, edge))
            })
            // INVARIANT (WHY): Exclude already-inserted intersection edges from
            // boundary vertex lookup so subsequent intersection curves attach
            // to original carrier boundaries rather than chaining arbitrarily
            // onto sibling cut segments. Guarded by
            // `stage2f_1b_boolean_seam::root_a_acid4_four_oblique_cross_holes`.
            .filter(|(_, _, edge)| !skip_edges.contains(&edge.id()))
            .find_map(|(wire_index, edge_index, edge)| {
                edge.with_curve(|curve| {
                    if let Some(homogeneous) = curve.try_into_homogeneous_bspline_curve() {
                        let mut min = [f64::INFINITY; 3];
                        let mut max = [f64::NEG_INFINITY; 3];
                        let mut valid = true;
                        for point in homogeneous.control_points() {
                            if point.w <= 1.0e-15 {
                                valid = false;
                                break;
                            }
                            let coordinates =
                                [point.x / point.w, point.y / point.w, point.z / point.w];
                            for axis in 0..3 {
                                min[axis] = min[axis].min(coordinates[axis]);
                                max[axis] = max[axis].max(coordinates[axis]);
                            }
                        }
                        if valid {
                            let margin = TOLERANCE * 4.0;
                            let coordinates = [pt.x, pt.y, pt.z];
                            if (0..3).any(|axis| {
                                coordinates[axis] < min[axis] - margin
                                    || coordinates[axis] > max[axis] + margin
                            }) {
                                return None;
                            }
                        }
                    }
                    let t = curve
                        .search_parameter(pt, None, 1)
                        .or_else(|| {
                            let t = curve.search_nearest_parameter(pt, None, 20)?;
                            curve.subs(t).near(&pt).then_some(t)
                        })
                        .or_else(|| {
                            let (t0, t1) = curve.range_tuple();
                            let (t_lo, t_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
                            let (best_d, best_t) = (0..=16)
                                .map(|i| {
                                    let t = t_lo + (t_hi - t_lo) * (i as f64 / 16.0);
                                    (curve.subs(t).distance(pt), t)
                                })
                                .min_by(|a, b| a.0.total_cmp(&b.0))?;
                            if let Some(t) = curve.search_nearest_parameter(pt, Some(best_t), 50)
                                && curve.subs(t).near(&pt)
                            {
                                return Some(t);
                            }
                            let step = (t_hi - t_lo) / 16.0;
                            let mut a = (best_t - step).max(t_lo);
                            let mut b = (best_t + step).min(t_hi);
                            if best_d > (curve.subs(a).distance(curve.subs(b)) + TOLERANCE * 10.0)
                                && best_d > TOLERANCE * 100.0
                            {
                                return None;
                            }
                            // Golden-section fallback for curves whose analytic
                            // `search_nearest_parameter` returns `None`.
                            const PHI: f64 = 0.618_033_988_749_894_9;
                            let mut c = b - PHI * (b - a);
                            let mut d = a + PHI * (b - a);
                            let mut fc = curve.subs(c).distance2(pt);
                            let mut fd = curve.subs(d).distance2(pt);
                            for _ in 0..50 {
                                if fc < fd {
                                    b = d;
                                    d = c;
                                    fd = fc;
                                    c = b - PHI * (b - a);
                                    fc = curve.subs(c).distance2(pt);
                                } else {
                                    a = c;
                                    c = d;
                                    fc = fd;
                                    d = a + PHI * (b - a);
                                    fd = curve.subs(d).distance2(pt);
                                }
                            }
                            let t = 0.5 * (a + b);
                            curve
                                .subs(t)
                                .near(&pt)
                                .then_some(t)
                                .or_else(|| endpoint_snap_chord_parameter(curve, pt))
                        })?;
                    let kind = ParameterKind::try_new_world(curve, pt, t)?;
                    Some((wire_index, edge_index, kind))
                })
            })
    }
    // INVARIANT (WHY): When multiple split wires share both endpoints of
    // `edge0`, select the wire whose unwrapped UV polygon encloses the edge
    // midpoint so multi-hole curved faces never stitch unrelated loops.
    // Guarded by
    // `stage2f_1b_boolean_seam::root_a_acid8_cylinder_24_radial_holes`.
    fn add_edge_on_surface<S>(
        &mut self,
        edge0: Edge<Point3, C>,
        status: ShapesOpStatus,
        allow_free_back: bool,
        surface: &S,
    ) -> [Option<(usize, usize)>; 2]
    where
        C: Clone + BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
        S: ParametricSurface3D<Point = Point3>
            + SearchNearestParameter<SurfaceParameter, Point = Point3>,
    {
        let candidates: Vec<(usize, usize, usize)> = self
            .iter()
            .enumerate()
            .filter_map(|(i, wire)| {
                let a = wire
                    .iter()
                    .enumerate()
                    .find_map(|(j, edge)| (edge.front() == edge0.back()).then_some(j));
                let b = wire
                    .iter()
                    .enumerate()
                    .find_map(|(j, edge)| (edge.front() == edge0.front()).then_some(j));
                a.zip(b).map(|(a, b)| (i, a, b))
            })
            .collect();
        let chosen_same_wire = if candidates.len() > 1 {
            pick_containing_wire(self, &candidates, &edge0, surface)
                .or_else(|| candidates.first().copied())
        } else {
            candidates.first().copied()
        };
        self.add_edge_with_same_wire(edge0, status, allow_free_back, chosen_same_wire)
    }

    fn change_vertex_snapped(
        &mut self,
        old_vertex: &Vertex<Point3>,
        new_vertex: &Vertex<Point3>,
        emap: &mut HashMap<EdgeId<C>, Edge<Point3, C>>,
    ) where
        C: BoundedCurve<Point = Point3> + SnapCurveEndpoints,
    {
        const SNAP_FLOOR: f64 = 1.0e-12;
        const SNAP_LIMIT: f64 = TOLERANCE * 10.0;
        self.iter_mut().for_each(|wire| {
            let mut rebuilt = Wire::with_capacity(wire.len());
            let old_wire = std::mem::take(&mut **wire);
            for edge in old_wire {
                let front_is_old = edge.absolute_front() == old_vertex;
                let back_is_old = edge.absolute_back() == old_vertex;
                if !front_is_old && !back_is_old {
                    rebuilt.push_back(edge);
                    continue;
                }
                let edge_id = edge.id();
                let last_use = edge.count() == 1;
                let mut new_edge = match emap.get(&edge_id) {
                    Some(cached) => cached.clone(),
                    None => {
                        let front = if front_is_old {
                            new_vertex
                        } else {
                            edge.absolute_front()
                        };
                        let back = if back_is_old {
                            new_vertex
                        } else {
                            edge.absolute_back()
                        };
                        let mut curve = edge.curve();
                        let max_d = curve
                            .front()
                            .distance(front.point())
                            .max(curve.back().distance(back.point()));
                        // INVARIANT (WHY): Merging coincident vertices inside
                        // `CanonicalFrame`-normalized coordinates can shift an
                        // edge endpoint by `< TOLERANCE` (`~2.5e-7`), which
                        // magnifies past `TOLERANCE` after `100x` unscaling if
                        // the curve endpoint is not snapped to `1e-12`. Guarded
                        // by `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
                        if max_d > SNAP_FLOOR && max_d <= SNAP_LIMIT {
                            curve.snap_endpoints(front.point(), back.point());
                        }
                        let candidate = Edge::try_new(front, back, curve).ok();
                        let Some(candidate) = candidate else {
                            if last_use {
                                emap.remove(&edge_id);
                            }
                            continue;
                        };
                        emap.insert(edge_id, candidate.clone());
                        candidate
                    }
                };
                if !edge.orientation() {
                    new_edge.invert();
                }
                if last_use {
                    emap.remove(&edge_id);
                }
                rebuilt.push_back(new_edge);
            }
            **wire = rebuilt;
        });
        self.retain(|wire| !wire.is_empty());
    }
}

/// Disambiguates which candidate wire (when multiple wires on one face share
/// both endpoints of `edge0`) actually contains the interior of `edge0` in the
/// face's parameter domain.
fn pick_containing_wire<C, S>(
    loops: &Loops<Point3, C>,
    candidates: &[(usize, usize, usize)],
    edge0: &Edge<Point3, C>,
    surface: &S,
) -> Option<(usize, usize, usize)>
where
    C: Clone + BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
    S: ParametricSurface3D<Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let mid_world = edge0.with_curve(|curve| {
        let (t0, t1) = curve.range_tuple();
        curve.evaluate(0.5 * (t0 + t1))
    });
    let mid_uv: Point2 = surface
        .search_nearest_parameter(mid_world, None, 100)?
        .into();
    let period_u = surface.period_u();
    let period_v = surface.period_v();
    let shift_near = |mut p: Point2, reference: Point2| -> Point2 {
        if let Some(period) = period_u
            && period > 1.0e-12
        {
            p.x += ((reference.x - p.x) / period).round() * period;
        }
        if let Some(period) = period_v
            && period > 1.0e-12
        {
            p.y += ((reference.y - p.y) / period).round() * period;
        }
        p
    };
    let wire_polygon = |wire: &Wire<Point3, C>| -> Option<Vec<Point2>> {
        let mut pts: Vec<Point2> = Vec::new();
        let mut prev: Option<Point2> = None;
        for edge in wire.edge_iter() {
            let (t0, t1) = edge.with_curve(|c| c.range_tuple());
            let (start, end) = if edge.orientation() {
                (t0, t1)
            } else {
                (t1, t0)
            };
            let first_step = usize::from(!pts.is_empty());
            for step in first_step..=8 {
                let t = start + (end - start) * (step as f64 / 8.0);
                let world = edge.with_curve(|c| c.evaluate(t));
                let hint = prev.map(|p| (p.x, p.y));
                let raw: Point2 = surface.search_nearest_parameter(world, hint, 100)?.into();
                let uv = prev.map_or(raw, |r| shift_near(raw, r));
                prev = Some(uv);
                pts.push(uv);
            }
        }
        (pts.len() >= 3).then_some(pts)
    };
    let point_in_poly = |poly: &[Point2], query: Point2| -> bool {
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for &p in poly {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
        let center = Point2::new(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
        let p = shift_near(query, center);
        let mut odd = false;
        let n = poly.len();
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            if (a.y > p.y) != (b.y > p.y) {
                let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
                if x > p.x {
                    odd = !odd;
                }
            }
        }
        odd
    };
    let mut best: Option<(f64, (usize, usize, usize))> = None;
    for &candidate in candidates {
        let Some(poly) = wire_polygon(&loops[candidate.0]) else {
            continue;
        };
        if point_in_poly(&poly, mid_uv) {
            let area: f64 = (0..poly.len())
                .map(|i| {
                    let a = poly[i];
                    let b = poly[(i + 1) % poly.len()];
                    a.x * b.y - a.y * b.x
                })
                .sum::<f64>()
                .abs()
                * 0.5;
            if best.is_none_or(|(best_area, _)| area < best_area) {
                best = Some((area, candidate));
            }
        }
    }
    best.map(|(_, candidate)| candidate)
}

impl<P: Copy, C: Clone> Loops<P, C> {
    fn search_parameter(&self, pt: P) -> Option<(usize, usize, ParameterKind)>
    where
        P: Tolerance,
        C: BoundedCurve<Point = P>
            + SearchParameter<CurveParameter, Point = P>
            + SearchNearestParameter<CurveParameter, Point = P>,
    {
        self.iter()
            .enumerate()
            .flat_map(move |(wire_index, wire)| {
                wire.iter()
                    .enumerate()
                    .map(move |(edge_index, edge)| (wire_index, edge_index, edge))
            })
            .find_map(|(wire_index, edge_index, edge)| {
                edge.with_curve(|curve| {
                    let t = curve.search_parameter(pt, None, 1).or_else(|| {
                        let t = curve.search_nearest_parameter(pt, None, 20)?;
                        curve.subs(t).near(&pt).then_some(t)
                    })?;
                    let kind = ParameterKind::try_new_world(curve, pt, t)?;
                    Some((wire_index, edge_index, kind))
                })
            })
    }

    fn change_vertex(
        &mut self,
        old_vertex: &Vertex<P>,
        new_vertex: &Vertex<P>,
        emap: &mut HashMap<EdgeId<C>, Edge<P, C>>,
    ) {
        self.iter_mut().for_each(|wire| {
            let mut rebuilt = Wire::with_capacity(wire.len());
            let old_wire = std::mem::take(&mut **wire);
            for edge in old_wire {
                let front_is_old = edge.absolute_front() == old_vertex;
                let back_is_old = edge.absolute_back() == old_vertex;
                if !front_is_old && !back_is_old {
                    rebuilt.push_back(edge);
                    continue;
                }
                let edge_id = edge.id();
                let last_use = edge.count() == 1;
                let mut new_edge = match emap.get(&edge_id) {
                    Some(cached) => cached.clone(),
                    None => {
                        let candidate = if front_is_old {
                            Edge::try_new(new_vertex, edge.absolute_back(), edge.curve()).ok()
                        } else {
                            Edge::try_new(edge.absolute_front(), new_vertex, edge.curve()).ok()
                        };
                        let Some(candidate) = candidate else {
                            if last_use {
                                emap.remove(&edge_id);
                            }
                            // A collapsed edge no longer separates two distinct vertices.
                            continue;
                        };
                        emap.insert(edge_id, candidate.clone());
                        candidate
                    }
                };
                if !edge.orientation() {
                    new_edge.invert();
                }
                // Remove the edge from the HashMap when it is no longer there because Id reassignment will occur.
                if last_use {
                    emap.remove(&edge_id);
                }
                rebuilt.push_back(new_edge);
            }
            **wire = rebuilt;
        });
        self.retain(|wire| !wire.is_empty());
    }

    fn swap_edge_into_wire(&mut self, edge_id: EdgeId<C>, new_wire: &Wire<P, C>) {
        self.iter_mut().for_each(|wire| {
            let mut iter = wire.iter().enumerate();
            if let Some((idx, edge)) = iter.find(|(_, edge)| edge.id() == edge_id) {
                if edge.orientation() {
                    wire.swap_edge_into_wire(idx, new_wire.clone());
                } else {
                    wire.swap_edge_into_wire(idx, new_wire.inverse());
                }
            }
        });
    }

    #[inline(always)]
    fn add_independent_loop(&mut self, r#loop: BoundaryWire<P, C>) {
        self.push(r#loop.inverse());
        self.push(r#loop);
    }

    fn add_edge(
        &mut self,
        edge0: Edge<P, C>,
        status: ShapesOpStatus,
    ) -> [Option<(usize, usize)>; 2] {
        self.add_edge_inner(edge0, status, false)
    }

    fn add_edge_inner(
        &mut self,
        edge0: Edge<P, C>,
        status: ShapesOpStatus,
        allow_free_back: bool,
    ) -> [Option<(usize, usize)>; 2] {
        // When a vertex is shared by several wires after an earlier split,
        // prefer the one wire that already contains both endpoints. This
        // splits that region instead of stitching unrelated loops together
        // and keeps every resulting loop simple.
        let same_wire = self.iter().enumerate().find_map(|(i, wire)| {
            let a = wire
                .iter()
                .enumerate()
                .find_map(|(j, edge)| (edge.front() == edge0.back()).then_some(j));
            let b = wire
                .iter()
                .enumerate()
                .find_map(|(j, edge)| (edge.front() == edge0.front()).then_some(j));
            a.zip(b).map(|(a, b)| (i, a, b))
        });
        self.add_edge_with_same_wire(edge0, status, allow_free_back, same_wire)
    }

    fn add_edge_with_same_wire(
        &mut self,
        edge0: Edge<P, C>,
        status: ShapesOpStatus,
        allow_free_back: bool,
        same_wire: Option<(usize, usize, usize)>,
    ) -> [Option<(usize, usize)>; 2] {
        let find = |target: &Vertex<P>| {
            self.iter().enumerate().find_map(|(i, wire)| {
                wire.iter().enumerate().find_map(|(j, edge)| {
                    if edge.front() == target {
                        Some((i, j))
                    } else {
                        None
                    }
                })
            })
        };
        let (a, b) = match same_wire {
            Some((i, a, b)) => (Some((i, a)), Some((i, b))),
            None => (find(edge0.back()), find(edge0.front())),
        };

        if let Some((wire_index0, edge_index0)) = a {
            self[wire_index0].rotate_left(edge_index0);
            self[wire_index0].push_front(edge0.clone());
            self[wire_index0].push_back(edge0.inverse());
        }
        match (a, b) {
            (Some((wire_index0, edge_index0)), Some((wire_index1, edge_index1))) => {
                if wire_index0 == wire_index1 {
                    let len = self[wire_index0].len() - 2;
                    let edge_index1 = (len + edge_index1 - edge_index0) % len + 1;
                    let new_wire = self[wire_index0].split_off(edge_index1);
                    self[wire_index0].status = status;
                    self.push(BoundaryWire::new(new_wire, status.not()));
                } else {
                    let mut new_wire0 = self[wire_index1].clone();
                    let mut new_wire1 = new_wire0.split_off(edge_index1);
                    new_wire0.append(&mut self[wire_index0]);
                    new_wire0.append(&mut new_wire1);
                    self[wire_index0] = new_wire0;
                    self.swap_remove(wire_index1);
                }
            }
            (None, Some((wire_index1, edge_index1))) => {
                self[wire_index1].rotate_left(edge_index1);
                self[wire_index1].push_front(edge0.inverse());
                self[wire_index1].push_back(edge0);
            }
            (None, None) => self.push(BoundaryWire::new(
                vec![edge0.inverse(), edge0].into(),
                ShapesOpStatus::Unknown,
            )),
            (Some(_), None) if allow_free_back => {
                let _ = self.add_edge_inner(edge0.inverse(), status, false);
            }
            (Some(_), None) => {}
        }
        [a, b]
    }
}

impl<P: Copy + Tolerance, C: Clone> LoopsStore<P, C> {
    /// Drops the `and`/`or` hint of every loop so the divided faces fall back
    /// to geometric classification. Used when the status-guided split yields a
    /// shell that is not closed.
    pub(super) fn clear_status(&mut self) {
        self.iter_mut()
            .for_each(|loops| loops.iter_mut().for_each(|wire| wire.clear_status()));
    }

    #[inline(always)]
    fn change_vertex(
        &mut self,
        old_vertex: &Vertex<P>,
        new_vertex: &Vertex<P>,
        emap: &mut HashMap<EdgeId<C>, Edge<P, C>>,
    ) {
        self.iter_mut()
            .for_each(|loops| loops.change_vertex(old_vertex, new_vertex, emap));
    }

    #[inline(always)]
    fn swap_edge_into_wire(&mut self, edge_id: EdgeId<C>, new_wire: &Wire<P, C>) {
        self.iter_mut()
            .for_each(|loops| loops.swap_edge_into_wire(edge_id, new_wire))
    }
}

/// Splits a [`PolylineCurve`] edge at `t` without snapping near-integer
/// parameters onto an existing vertex when `vertex.point()` is strictly
/// distinct from both endpoints in world space (`> TOLERANCE`).
// INVARIANT (WHY): `PolylineCurve::cut(t)` snaps `t` to `n = t as usize` when
// `t.near(&(n as f64))`, which collapses a `2e-5` micro-overlap on a `50`-unit
// edge (`t = 4e-7 < TOLERANCE`) to a zero-span curve and makes
// `cut_edge_at_parameter` reject the split. Returning `None` from
// `add_polygon_vertex` prevents `geom_loops_store` from attaching and cutting
// the corresponding B-rep side face, leaving an open shell. Splitting the
// polyline point list directly preserves both micro-segments and downstream
// exact surface cuts. Guarded by
// `stage2g_2a_ram_and_transversal::micro_offset_2e5_union_closes_cleanly`.
fn cut_polyline_edge_at_parameter(
    edge: &Edge<Point3, PolylineCurve>,
    vertex: &Vertex<Point3>,
    t: f64,
) -> Option<(Edge<Point3, PolylineCurve>, Edge<Point3, PolylineCurve>)> {
    let curve = edge.curve();
    let pts = &curve.0;
    if pts.len() < 2 {
        return None;
    }
    let pt = vertex.point();
    if pt.distance(edge.absolute_front().point()) <= TOLERANCE
        || pt.distance(edge.absolute_back().point()) <= TOLERANCE
    {
        return None;
    }
    let k = (t.floor().max(0.0) as usize).min(pts.len() - 2);
    let head: PolylineCurve = pts[..=k]
        .iter()
        .copied()
        .chain(std::iter::once(pt))
        .collect();
    let tail: PolylineCurve = std::iter::once(pt)
        .chain(pts[(k + 1)..].iter().copied())
        .collect();
    let edge0 = Edge::try_new(edge.absolute_front(), vertex, head).ok()?;
    let edge1 = Edge::try_new(vertex, edge.absolute_back(), tail).ok()?;
    Some((edge0, edge1))
}

impl LoopsStore<Point3, PolylineCurve> {
    fn add_polygon_vertex(
        &mut self,
        loops_index: usize,
        v: &Vertex<Point3>,
        emap: &mut HashMap<EdgeId<PolylineCurve>, Edge<Point3, PolylineCurve>>,
    ) -> Option<(usize, usize, ParameterKind)> {
        let pt = v.point();
        let (wire_index, edge_index, kind) = self[loops_index].search_parameter(pt)?;
        match kind {
            ParameterKind::Front => {
                let old_vertex = self[loops_index][wire_index][edge_index]
                    .absolute_front()
                    .clone();
                self.change_vertex(&old_vertex, v, emap);
            }
            ParameterKind::Back => {
                let old_vertex = self[loops_index][wire_index][edge_index]
                    .absolute_back()
                    .clone();
                self.change_vertex(&old_vertex, v, emap);
            }
            ParameterKind::Inner(fraction) => {
                let edge = self[loops_index][wire_index][edge_index].absolute_clone();
                let edge_id = edge.id();
                let (t0, t1) = edge.curve().range_tuple();
                let t = t0 + (t1 - t0) * fraction;
                let (edge0, edge1) = cut_edge_at_parameter(&edge, v, t)
                    .or_else(|| cut_polyline_edge_at_parameter(&edge, v, t))?;
                let new_wire: Wire<_, _> = vec![edge0, edge1].into();
                self.swap_edge_into_wire(edge_id, &new_wire);
            }
        }
        Some((wire_index, edge_index, kind))
    }
}

impl<C: Clone> LoopsStore<Point3, C> {
    #[inline(always)]
    fn change_vertex_snapped(
        &mut self,
        old_vertex: &Vertex<Point3>,
        new_vertex: &Vertex<Point3>,
        emap: &mut HashMap<EdgeId<C>, Edge<Point3, C>>,
    ) where
        C: BoundedCurve<Point = Point3> + SnapCurveEndpoints,
    {
        self.iter_mut()
            .for_each(|loops| loops.change_vertex_snapped(old_vertex, new_vertex, emap));
    }

    fn locate_geom_boundary_vertex<S>(
        &mut self,
        loops_index: usize,
        v: &Vertex<Point3>,
        own_surface: &S,
        another_surface: &S,
        skip_edges: &HashSet<EdgeId<C>>,
    ) -> Option<Vertex<Point3>>
    where
        C: Clone
            + BoundedCurve<Point = Point3>
            + TryIntoHomogeneousBsplineCurve
            + ParameterDivision1D<Point = Point3>
            + Cut<Point = Point3, Vector = Vector3>
            + SnapCurveEndpoints
            + From<
                SurfaceCurve<
                    BsplineCurve<Point3>,
                    S,
                    S,
                    ParameterCurve<BoundaryCurve2D, S>,
                    ParameterCurve<BoundaryCurve2D, S>,
                >,
            > + SearchParameter<CurveParameter, Point = Point3>
            + SearchNearestParameter<CurveParameter, Point = Point3>,
        S: Clone + ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
    {
        let (wire_index, edge_index, kind) =
            self[loops_index].search_parameter_bounded(v.point(), skip_edges)?;
        self.add_geom_vertex(
            (loops_index, wire_index, edge_index),
            v,
            kind,
            own_surface,
            another_surface,
        )
    }

    fn locate_projected_geom_boundary_vertex<S>(
        &mut self,
        loops_index: usize,
        v: &Vertex<Point3>,
        own_surface: &S,
        another_surface: &S,
        max_distance: f64,
    ) -> Option<Vertex<Point3>>
    where
        C: Clone
            + BoundedCurve<Point = Point3>
            + ParameterDivision1D<Point = Point3>
            + Cut<Point = Point3, Vector = Vector3>
            + SnapCurveEndpoints
            + From<
                SurfaceCurve<
                    BsplineCurve<Point3>,
                    S,
                    S,
                    ParameterCurve<BoundaryCurve2D, S>,
                    ParameterCurve<BoundaryCurve2D, S>,
                >,
            > + SearchParameter<CurveParameter, Point = Point3>
            + SearchNearestParameter<CurveParameter, Point = Point3>,
        S: Clone + ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
    {
        let point = v.point();
        let mut candidates: Vec<(f64, usize, usize, f64)> = Vec::new();
        for (wire_index, wire) in self[loops_index].iter().enumerate() {
            for (edge_index, edge) in wire.iter().enumerate() {
                let curve = edge.curve();
                let (t0, t1) = curve.range_tuple();
                let (distance, t_hint) = (0..=16)
                    .map(|index| {
                        let t = t0 + (t1 - t0) * index as f64 / 16.0;
                        (curve.evaluate(t).distance(point), t)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap_or((f64::INFINITY, t0));
                if distance <= max_distance {
                    candidates.push((distance, wire_index, edge_index, t_hint));
                }
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, wire_index, edge_index, t_hint) in candidates {
            let curve = self[loops_index][wire_index][edge_index].curve().clone();
            let projection =
                curve_surface_projection(&curve, Some(t_hint), another_surface, None, point, 100);
            let Some((projected, t, _)) = projection else {
                continue;
            };
            if projected.distance(point) > max_distance {
                continue;
            }
            v.set_point(projected);
            let edge = self[loops_index][wire_index][edge_index].absolute_clone();
            let front = edge.absolute_front().point();
            let back = edge.absolute_back().point();
            let kind = if projected.distance(front) <= TOLERANCE {
                ParameterKind::Front
            } else if projected.distance(back) <= TOLERANCE {
                ParameterKind::Back
            } else {
                ParameterKind::Inner(ParameterKind::inner_fraction(t, curve.range_tuple()))
            };
            if let Some(canonical) = self.add_geom_vertex(
                (loops_index, wire_index, edge_index),
                v,
                kind,
                own_surface,
                another_surface,
            ) {
                return Some(canonical);
            }
        }
        None
    }

    fn add_geom_vertex<S>(
        &mut self,
        (loops_index, wire_index, edge_index): (usize, usize, usize),
        v: &Vertex<Point3>,
        kind: ParameterKind,
        own_surface: &S,
        another_surface: &S,
    ) -> Option<Vertex<Point3>>
    where
        C: ParametricCurve3D
            + BoundedCurve<Point = Point3>
            + ParameterDivision1D<Point = Point3>
            + Cut<Point = Point3, Vector = Vector3>
            + SnapCurveEndpoints
            + From<
                SurfaceCurve<
                    BsplineCurve<Point3>,
                    S,
                    S,
                    ParameterCurve<BoundaryCurve2D, S>,
                    ParameterCurve<BoundaryCurve2D, S>,
                >,
            > + SearchNearestParameter<CurveParameter, Point = Point3>,
        S: Clone + ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
    {
        let valid = self.get(loops_index).is_some_and(|loops| {
            loops
                .get(wire_index)
                .is_some_and(|wire| edge_index < wire.len())
        });
        if !valid {
            return None;
        }
        match kind {
            ParameterKind::Front => {
                let old_vertex = self[loops_index][wire_index][edge_index]
                    .absolute_front()
                    .clone();
                v.set_point(old_vertex.point());
                Some(old_vertex)
            }
            ParameterKind::Back => {
                let old_vertex = self[loops_index][wire_index][edge_index]
                    .absolute_back()
                    .clone();
                v.set_point(old_vertex.point());
                Some(old_vertex)
            }
            ParameterKind::Inner(fraction) => {
                let curve = self[loops_index][wire_index][edge_index].curve();
                let (curve_t0, curve_t1) = curve.range_tuple();
                let t_hint = curve_t0 + (curve_t1 - curve_t0) * fraction;
                let (pt, t) = if let Some((pt, t, _)) = curve_surface_projection(
                    &curve,
                    Some(t_hint),
                    another_surface,
                    None,
                    v.point(),
                    100,
                ) {
                    (pt, t)
                } else {
                    let raw = v.point();
                    let on_other = another_surface
                        .search_nearest_parameter(raw, None, 100)
                        .is_some_and(|(u, v_p)| {
                            another_surface.evaluate(u, v_p).distance(raw) <= TOLERANCE
                        });
                    let t_chord = endpoint_snap_chord_parameter(&curve, raw)?;
                    if !on_other {
                        return None;
                    }
                    (raw, t_chord)
                };
                let edge = self[loops_index][wire_index][edge_index].absolute_clone();
                let front = edge.absolute_front().point();
                let back = edge.absolute_back().point();
                let front_distance = pt.distance(front);
                let back_distance = pt.distance(back);
                if front_distance.min(back_distance) <= TOLERANCE {
                    let old_vertex = if front_distance <= back_distance {
                        edge.absolute_front().clone()
                    } else {
                        edge.absolute_back().clone()
                    };
                    v.set_point(old_vertex.point());
                    Some(old_vertex)
                } else {
                    v.set_point(pt);
                    let edge_id = edge.id();
                    let (edge0, edge1) = cut_edge_at_parameter_with_surfaces(
                        &edge,
                        v,
                        t,
                        own_surface,
                        another_surface,
                    )?;
                    let new_wire: Wire<_, _> = vec![edge0, edge1].into();
                    self.swap_edge_into_wire(edge_id, &new_wire);
                    Some(v.clone())
                }
            }
        }
    }
}

fn curve_surface_projection<C, S>(
    curve: &C,
    curve_hint: Option<f64>,
    surface: &S,
    surface_hint: Option<(f64, f64)>,
    point: Point3,
    trials: usize,
) -> Option<(Point3, f64, Point2)>
where
    C: ParametricCurve3D + BoundedCurve<Point = Point3> + ParameterDivision1D<Point = Point3>,
    S: ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    if trials == 0 {
        return None;
    }
    let (t0, t1) = curve.range_tuple();
    let (t_lo, t_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
    let mut t = match curve_hint {
        Some(t) if t.is_finite() => t.clamp(t_lo, t_hi),
        _ => (0..=64)
            .map(|index| t_lo + (t_hi - t_lo) * index as f64 / 64.0)
            .min_by(|&a, &b| {
                curve
                    .evaluate(a)
                    .distance(point)
                    .total_cmp(&curve.evaluate(b).distance(point))
            })
            .unwrap_or(t_lo),
    };
    let fd_step = ((t_hi - t_lo) * 1.0e-7).max(1.0e-9);
    let mut param_hint = surface_hint;
    for _ in 0..trials {
        let q = curve.evaluate(t);
        let surface_parameter = surface.search_nearest_parameter(q, param_hint, 20)?;
        let parameter: Point2 = surface_parameter.into();
        let projected = surface.evaluate(parameter.x, parameter.y);
        let normal = surface.normal(parameter.x, parameter.y);
        param_hint = Some((parameter.x, parameter.y));
        let error = (projected - q).dot(normal);
        if error.abs() <= 1.0e-10 * (1.0 + point.to_vec().magnitude())
            && projected.distance(q) <= TOLERANCE.max(1.0e-9)
        {
            return Some((q, t, parameter));
        }
        let raw_tangent = curve.derivative(t);
        let tangent = if raw_tangent.x.is_finite()
            && raw_tangent.y.is_finite()
            && raw_tangent.z.is_finite()
            && raw_tangent.magnitude2() > 0.0
        {
            raw_tangent
        } else {
            let ta = (t - fd_step).max(t_lo);
            let tb = (t + fd_step).min(t_hi);
            if tb - ta <= 1.0e-15 {
                break;
            }
            (curve.evaluate(tb) - curve.evaluate(ta)) / (tb - ta)
        };
        let denominator = tangent.dot(normal);
        if !denominator.is_finite() || denominator.abs() <= 1.0e-14 {
            break;
        }
        let delta = error / denominator;
        if !delta.is_finite() {
            break;
        }
        let next = (t + delta).clamp(t_lo, t_hi);
        if (next - t).abs() <= 1.0e-13 {
            t = next;
            break;
        }
        t = next;
    }
    let q = curve.evaluate(t);
    let surface_parameter = surface.search_nearest_parameter(q, param_hint, 20)?;
    let parameter: Point2 = surface_parameter.into();
    let projected = surface.evaluate(parameter.x, parameter.y);
    (projected.distance(q) <= TOLERANCE.max(1.0e-7)).then_some((q, t, parameter))
}

/// Splits original shell boundary edges in every face using the same cached
/// split vertices introduced on one face by a singular intersection endpoint.
pub(super) fn sync_boundary_splits<C, S>(
    shell: &Shell<Point3, C, S>,
    store: &mut LoopsStore<Point3, C>,
    boundary_tol: f64,
) where
    C: Clone
        + BoundedCurve<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>
        + Cut<Point = Point3, Vector = Vector3>
        + SearchNearestParameter<CurveParameter, Point = Point3>
        + ParameterDivision1D<Point = Point3>
        + TryIntoHomogeneousBsplineCurve,
{
    let mut original_edges: Vec<Edge<Point3, C>> = Vec::new();
    for face in shell.face_iter() {
        for edge in face
            .absolute_boundaries()
            .iter()
            .flat_map(|wire| wire.edge_iter())
        {
            if !original_edges.iter().any(|known| known.id() == edge.id()) {
                original_edges.push(edge.absolute_clone());
            }
        }
    }
    let original_vertices: Vec<Vertex<Point3>> = shell.vertex_iter().collect();
    let mut candidate_points: Vec<Point3> = Vec::new();
    for loops in store.iter() {
        for wire in loops.iter() {
            for edge in wire.edge_iter() {
                for vertex in [edge.front(), edge.back()] {
                    if original_vertices
                        .iter()
                        .any(|original| original.id() == vertex.id())
                    {
                        continue;
                    }
                    let point = vertex.point();
                    if !candidate_points
                        .iter()
                        .any(|known| known.distance(point) <= TOLERANCE * 4.0)
                    {
                        candidate_points.push(point);
                    }
                }
            }
        }
    }
    if candidate_points.is_empty() {
        return;
    }
    let on_edge_tol = (boundary_tol * 0.1).max(TOLERANCE * 10.0).max(1.0e-6);
    let endpoint_skip = TOLERANCE * 8.0;
    let mut split_map: HashMap<EdgeId<C>, Vec<Edge<Point3, C>>> = HashMap::default();
    for edge in &original_edges {
        let base = edge.absolute_clone();
        let curve = base.curve();
        let (t0, t1) = curve.range_tuple();
        let front = base.absolute_front().point();
        let back = base.absolute_back().point();
        let mut bounds_min = [f64::INFINITY; 3];
        let mut bounds_max = [f64::NEG_INFINITY; 3];
        let mut include = |point: Point3| {
            for (axis, coordinate) in [point.x, point.y, point.z].into_iter().enumerate() {
                bounds_min[axis] = bounds_min[axis].min(coordinate);
                bounds_max[axis] = bounds_max[axis].max(coordinate);
            }
        };
        edge.with_curve(|curve| {
            if let Some(homogeneous) = curve.try_into_homogeneous_bspline_curve() {
                let control_points = homogeneous.control_points();
                if !control_points.is_empty()
                    && control_points.iter().all(|point| point.w > 1.0e-15)
                {
                    control_points.iter().for_each(|point| {
                        include(Point3::new(
                            point.x / point.w,
                            point.y / point.w,
                            point.z / point.w,
                        ));
                    });
                    return;
                }
            }
            let (t0, t1) = curve.range_tuple();
            (0..=32).for_each(|index| {
                include(curve.evaluate(t0 + (t1 - t0) * index as f64 / 32.0));
            });
        });
        let bounds_pad = on_edge_tol * 2.0;
        let mut splits: Vec<(f64, Point3)> = Vec::new();
        for &point in &candidate_points {
            if point.distance(front) <= endpoint_skip || point.distance(back) <= endpoint_skip {
                continue;
            }
            if point.x < bounds_min[0] - bounds_pad
                || point.x > bounds_max[0] + bounds_pad
                || point.y < bounds_min[1] - bounds_pad
                || point.y > bounds_max[1] + bounds_pad
                || point.z < bounds_min[2] - bounds_pad
                || point.z > bounds_max[2] + bounds_pad
            {
                continue;
            }
            let Some(t) = curve.search_nearest_parameter(point, None, 100) else {
                continue;
            };
            if t <= t0 || t >= t1 || curve.subs(t).distance(point) > on_edge_tol {
                continue;
            }
            if !splits
                .iter()
                .any(|(known_t, _)| (*known_t - t).abs() <= 1.0e-10)
            {
                splits.push((t, curve.subs(t)));
            }
        }
        if splits.is_empty() {
            continue;
        }
        splits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut rest = curve;
        let mut from = base.absolute_front().clone();
        let mut pieces = Vec::new();
        for (_, point) in splits {
            let Some(t) = rest.search_nearest_parameter(point, None, 100) else {
                continue;
            };
            let (rt0, rt1) = rest.range_tuple();
            if t <= rt0 || t >= rt1 {
                continue;
            }
            // INVARIANT (WHY): `BsplineCurve::cut(t)` collapses a cut within
            // `TOLERANCE` of `rt0`/`rt1` into a zero-span `[rt0, rt0]` curve
            // with endpoints ~`1e-8` apart (e.g. `acid-4` quadruple-bore vertex
            // splits), which fails strict `audit_and_seal`. Require both
            // world-space endpoint separation and strictly positive parameter
            // spans on both split halves before mutating `rest`. Guarded by
            // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
            let split_pt = rest.subs(t);
            if split_pt.distance(from.point()) <= TOLERANCE
                || split_pt.distance(base.absolute_back().point()) <= TOLERANCE
            {
                continue;
            }
            let mut head = rest.clone();
            let tail = head.cut(t);
            if !has_positive_parameter_span(&head) || !has_positive_parameter_span(&tail) {
                continue;
            }
            let vertex = Vertex::new(head.back());
            let Ok(piece) = Edge::try_new(&from, &vertex, head) else {
                continue;
            };
            pieces.push(piece);
            rest = tail;
            from = vertex;
        }
        if let Ok(piece) = Edge::try_new(&from, base.absolute_back(), rest) {
            pieces.push(piece);
            if pieces.len() > 1 {
                split_map.insert(edge.id(), pieces);
            }
        }
    }
    if split_map.is_empty() {
        return;
    }
    store.iter_mut().for_each(|loops| {
        loops.iter_mut().for_each(|wire| {
            let edges: Vec<Edge<Point3, C>> = wire
                .iter()
                .flat_map(|edge| match split_map.get(&edge.id()) {
                    Some(pieces) if edge.orientation() => pieces.clone(),
                    Some(pieces) => pieces.iter().rev().map(Edge::inverse).collect(),
                    None => vec![edge.clone()],
                })
                .collect();
            **wire = Wire::from(edges);
        });
    });
}

/// Strips adjacent backtracking edge-inverse pairs `[e, e.inverse()]` from a
/// cyclic edge sequence, returning the simplified sequence.
fn strip_backtracking_slits<P: Copy, C: Clone>(mut sequence: Vec<Edge<P, C>>) -> Vec<Edge<P, C>> {
    let mut changed = true;
    while changed && sequence.len() >= 2 {
        changed = false;
        let n = sequence.len();
        if let Some(pos) = (0..n).find(|&k| {
            let next = (k + 1) % n;
            sequence[k].id() == sequence[next].id()
                && sequence[k].orientation() != sequence[next].orientation()
        }) {
            let next = (pos + 1) % n;
            if next > pos {
                sequence.remove(next);
                sequence.remove(pos);
            } else {
                sequence.remove(pos);
                sequence.remove(0);
            }
            changed = true;
        }
    }
    sequence
}

/// Splits a closed wire that revisits a vertex into simple directed loops.
///
/// When two intersection branches meet tangentially at a singular point or
/// when a 2-edge curved hole loop touches an existing seam vertex, the
/// edge-stitching pass can produce a figure-8 wire containing the same vertex
/// twice. `divide_face` expects each wire to bound one simple loop, so
/// decompose the cyclic edge sequence at repeated vertices while preserving
/// valid 2-edge curved loops (`e0.id() != e1.id()`) and discarding zero-area
/// backtracking slits (`[e, e.inverse()]`).
// INVARIANT (WHY): Curved B-rep hole loops (e.g. a radial cylinder hole
// tangent to a vertical drum meridian seam in `acid-8`, or curved cross-holes
// in `acid-4`) consist of 2 distinct edges (`e0.id() != e1.id()`); dropping
// any split piece with `len < 3` silently deletes the hole loop and opens the
// shell, while failing to strip `[e, e.inverse()]` backtracking spurs leaves
// non-simple wires that fail face division. Guarded by
// `stage3a_boolean_deep_cuts::radial_hole_drum_then_secondary_cut` and
// `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
fn split_self_touching_wire<P: Copy, C: Clone>(wire: &Wire<P, C>) -> Vec<Wire<P, C>> {
    let edges: Vec<Edge<P, C>> = strip_backtracking_slits(wire.iter().cloned().collect());
    if edges.is_empty() {
        return Vec::new();
    }
    if edges.len() < 3 {
        if edges.len() == 2 && edges[0].id() == edges[1].id() {
            return Vec::new();
        }
        return vec![Wire::from(edges)];
    }
    let mut budget = ComputeBudget::meshing_default();
    let mut pending = vec![edges];
    let mut out = Vec::new();
    while let Some(raw_sequence) = pending.pop() {
        if budget.charge_step().is_err() {
            return vec![wire.clone()];
        }
        let sequence = strip_backtracking_slits(raw_sequence);
        if sequence.is_empty() {
            continue;
        }
        if sequence.len() == 1 {
            if sequence[0].front().id() == sequence[0].back().id() {
                out.push(Wire::from(sequence));
            }
            continue;
        }
        if sequence.len() == 2 {
            if sequence[0].id() != sequence[1].id()
                && sequence[0].back().id() == sequence[1].front().id()
                && sequence[1].back().id() == sequence[0].front().id()
            {
                out.push(Wire::from(sequence));
            }
            continue;
        }
        let n = sequence.len();
        let repeated = (0..n).find_map(|i| {
            (i + 1..n)
                .find(|&j| sequence[i].front().id() == sequence[j].front().id())
                .map(|j| (i, j))
        });
        if let Some((i, j)) = repeated {
            let mut rest = Vec::with_capacity(n - (j - i));
            rest.extend_from_slice(&sequence[j..]);
            rest.extend_from_slice(&sequence[..i]);
            pending.push(rest);
            pending.push(sequence[i..j].to_vec());
        } else {
            out.push(Wire::from(sequence));
        }
    }
    if out.is_empty() {
        vec![wire.clone()]
    } else {
        out
    }
}

pub(super) fn split_self_touching_wires<P: Copy, C: Clone>(store: &mut LoopsStore<P, C>) {
    store.iter_mut().for_each(|loops| {
        let wires: Vec<(Wire<P, C>, ShapesOpStatus)> = loops
            .iter()
            .flat_map(|boundary| {
                split_self_touching_wire(&boundary.wire)
                    .into_iter()
                    .map(move |wire| (wire, boundary.status))
            })
            .collect();
        *loops = Loops::from_iter(
            wires
                .into_iter()
                .map(|(wire, status)| BoundaryWire::new(wire, status)),
        );
    });
}

fn create_independent_geom_loop<C, S>(
    mut curve0: C,
    surface0: &S,
    surface1: &S,
) -> Option<Wire<Point3, C>>
where
    C: Cut<Point = Point3> + SnapCurveEndpoints,
    S: ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let (t0, t1) = curve0.range_tuple();
    let t = (t0 + t1) / 2.0;
    let curve1 = curve0.cut(t);
    let p0 = curve0.front();
    let raw_mid = curve1.front();
    // INVARIANT (WHY): Splitting a closed intersection loop (such as a Ø1000
    // sphere-plane circle normalized down by `CanonicalFrame` to unit scale)
    // at `t = 0.5` can place `raw_mid` ~`4e-8` off the normalized carriers,
    // which scales back up to `4e-5 > TOLERANCE` in world coordinates and fails
    // strict `audit_and_seal`. Converge the 2-surface projection to machine
    // precision (`1e-12`) so both split halves lie exact on `surface0 ∩ surface1`
    // at every uniform scale up to `100x` / Ø1000. Guarded by
    // `stage3a_boolean_deep_cuts::multi_component_sphere_cut_preserves_all_solids`.
    const SPLIT_PROJ_EPS: f64 = 1.0e-12;
    let project_one = |surface: &S, p: Point3| -> Option<(Point3, Vector3)> {
        let (u, v) = surface.search_nearest_parameter(p, None, 100)?;
        Some((surface.evaluate(u, v), surface.normal(u, v)))
    };
    let mut mid = raw_mid;
    for _ in 0..8 {
        let (Some((q0, n0_raw)), Some((q1, n1_raw))) =
            (project_one(surface0, mid), project_one(surface1, mid))
        else {
            break;
        };
        if q0.distance(mid) <= SPLIT_PROJ_EPS && q1.distance(mid) <= SPLIT_PROJ_EPS {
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
            mid = q0.midpoint(q1);
            break;
        }
        let r0 = (q0 - mid).dot(n0);
        let r1 = (q1 - mid).dot(n1);
        let alpha = (r0 - c * r1) / det;
        let beta = (r1 - c * r0) / det;
        let step = n0 * alpha + n1 * beta;
        if !step.x.is_finite() || !step.y.is_finite() || !step.z.is_finite() {
            break;
        }
        mid += step;
    }
    let v0 = Vertex::new(p0);
    if mid.distance(raw_mid) > SPLIT_PROJ_EPS && mid.distance(raw_mid) <= TOLERANCE * 100.0 {
        let mut snapped0 = curve0.clone();
        let mut snapped1 = curve1.clone();
        let (a0, b0) = curve0.range_tuple();
        let (a1, b1) = curve1.range_tuple();
        let orig_m0 = curve0.subs(0.5 * (a0 + b0));
        let orig_m1 = curve1.subs(0.5 * (a1 + b1));
        snapped0.snap_endpoints(p0, mid);
        snapped1.snap_endpoints(mid, p0);
        let snap_ok = snapped0.subs(0.5 * (a0 + b0)).distance(orig_m0) <= TOLERANCE * 100.0
            && snapped1.subs(0.5 * (a1 + b1)).distance(orig_m1) <= TOLERANCE * 100.0;
        if snap_ok {
            let v1 = Vertex::new(mid);
            if let (Ok(edge0), Ok(edge1)) = (
                Edge::try_new(&v0, &v1, snapped0),
                Edge::try_new(&v1, &v0, snapped1),
            ) {
                return Some(wire![edge0, edge1]);
            }
        }
    }
    let v1 = Vertex::new(raw_mid);
    let edge0 = Edge::try_new(&v0, &v1, curve0).ok()?;
    let edge1 = Edge::try_new(&v1, &v0, curve1).ok()?;
    Some(wire![edge0, edge1])
}

fn create_independent_loop<P, C, D>(mut poly_curve0: C) -> Option<Wire<P, D>>
where
    C: Cut<Point = P>,
    D: From<C>,
{
    let (t0, t1) = poly_curve0.range_tuple();
    let t = (t0 + t1) / 2.0;
    let poly_curve1 = poly_curve0.cut(t);
    let v0 = Vertex::new(poly_curve0.front());
    let v1 = Vertex::new(poly_curve1.front());
    let edge0 = Edge::try_new(&v0, &v1, poly_curve0.into()).ok()?;
    let edge1 = Edge::try_new(&v1, &v0, poly_curve1.into()).ok()?;
    Some(wire![edge0, edge1])
}

#[allow(dead_code)]
pub(super) struct LoopsStoreQuadruple<C> {
    pub(super) geom_loops_store0: LoopsStore<Point3, C>,
    pub(super) poly_loops_store0: LoopsStore<Point3, PolylineCurve>,
    pub(super) geom_loops_store1: LoopsStore<Point3, C>,
    pub(super) poly_loops_store1: LoopsStore<Point3, PolylineCurve>,
    pub(super) has_singular: bool,
    /// A single-face boundary curve was kept to cut the other face, leaving
    /// coincident vertices/edges that need the final sew pass.
    pub(super) needs_sew: bool,
}

fn note_unique_curve(
    seen: &mut HashMap<usize, Vec<PolylineCurve>>,
    face_index: usize,
    polyline: &PolylineCurve,
    tolerance: f64,
) -> bool {
    let list = seen.entry(face_index).or_default();
    if list
        .iter()
        .any(|known| same_polyline_geometry(known, polyline, tolerance))
    {
        false
    } else {
        list.push(polyline.clone());
        true
    }
}

fn point_polyline_distance(point: Point3, polyline: &PolylineCurve) -> f64 {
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

fn same_polyline_geometry(left: &PolylineCurve, right: &PolylineCurve, tolerance: f64) -> bool {
    if left.len() < 2 || right.len() < 2 {
        return false;
    }
    let (left_front, left_back, right_front, right_back) = (
        left.first().copied(),
        left.last().copied(),
        right.first().copied(),
        right.last().copied(),
    );
    let (Some(left_front), Some(left_back), Some(right_front), Some(right_back)) =
        (left_front, left_back, right_front, right_back)
    else {
        return false;
    };
    let ends_match = (left_front.distance(right_front) <= tolerance
        && left_back.distance(right_back) <= tolerance)
        || (left_front.distance(right_back) <= tolerance
            && left_back.distance(right_front) <= tolerance);
    if !ends_match {
        return false;
    }
    let sampled = |polyline: &PolylineCurve| -> Vec<Point3> {
        let n = polyline.len();
        if n <= 16 {
            polyline.iter().copied().collect()
        } else {
            (0..=16)
                .map(|index| polyline[index * (n - 1) / 16])
                .collect()
        }
    };
    sampled(left)
        .into_iter()
        .all(|point| point_polyline_distance(point, right) <= tolerance)
        && sampled(right)
            .into_iter()
            .all(|point| point_polyline_distance(point, left) <= tolerance)
}

fn apply_boundary_vertex<C>(
    store0: &mut LoopsStore<Point3, C>,
    store1: &mut LoopsStore<Point3, C>,
    current: &mut Vertex<Point3>,
    attached: &mut bool,
    found: Option<Vertex<Point3>>,
) where
    C: Clone + BoundedCurve<Point = Point3> + SnapCurveEndpoints,
{
    let Some(found) = found else {
        return;
    };
    if !*attached {
        *current = found;
        *attached = true;
    } else if found.id() != current.id() {
        // INVARIANT (WHY): Share one `emap` across `store0` and `store1` so an
        // intersection edge already present in both stores is rewritten to the
        // exact same `EdgeId` when a degree-3+ vertex merges later, instead of
        // forking into two duplicate unwelded edges. Guarded by
        // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
        let mut emap = HashMap::default();
        store0.change_vertex_snapped(&found, current, &mut emap);
        store1.change_vertex_snapped(&found, current, &mut emap);
    }
}

fn geometric_face_bounds<C, S>(face: &Face<Point3, C, S>, tol: f64) -> Option<BoundingBox<Point3>>
where
    C: ParametricCurve<Point = Point3, Vector = Vector3>
        + ParameterDivision1D<Point = Point3>
        + BoundedCurve<Point = Point3>,
    S: Clone + TryIntoAnalyticSurfaceKind + TryIntoHomogeneousBsplineSurface,
{
    let surface = face.surface();
    match surface.try_into_analytic_surface_kind() {
        Some(AnalyticSurfaceKind::Plane(plane)) => {
            let wires = face.absolute_boundaries();
            let mut best_index = None;
            let mut best_span = 0.0_f64;
            for (index, wire) in wires.iter().enumerate() {
                let wire_bounds: BoundingBox<Point3> =
                    wire.vertex_iter().map(|vertex| vertex.point()).collect();
                if wire_bounds.is_empty() {
                    continue;
                }
                let span = wire_bounds.diameter();
                if best_index.is_none() || span > best_span {
                    best_index = Some(index);
                    best_span = span;
                }
            }
            let wire = &wires[best_index?];
            let mut samples = BoundingBox::<Point3>::new();
            for edge in wire.edge_iter() {
                edge.with_curve(|curve| {
                    let (t0, t1) = curve.range_tuple();
                    let (_, points) = curve.parameter_division((t0, t1), tol.max(TOLERANCE));
                    if points.is_empty() {
                        samples.push(curve.evaluate(t0));
                        samples.push(curve.evaluate(t1));
                    } else {
                        points.into_iter().for_each(|point| samples.push(point));
                    }
                });
            }
            if samples.is_empty() {
                return None;
            }
            let (min, max) = (samples.min(), samples.max());
            let margin = 2.0 * tol.max(TOLERANCE);
            let normal = plane.normal();
            let normal_length = normal.magnitude().max(1.0e-30);
            let margin_at = |axis: usize| {
                let cosine = normal[axis] / normal_length;
                margin * (1.0 - cosine * cosine).max(0.0).sqrt()
            };
            let (mx, my, mz) = (margin_at(0), margin_at(1), margin_at(2));
            let mut bounds = BoundingBox::<Point3>::new();
            for index in 0..8 {
                bounds.push(Point3::new(
                    if index & 1 == 0 {
                        min.x - mx
                    } else {
                        max.x + mx
                    },
                    if index & 2 == 0 {
                        min.y - my
                    } else {
                        max.y + my
                    },
                    if index & 4 == 0 {
                        min.z - mz
                    } else {
                        max.z + mz
                    },
                ));
            }
            Some(bounds)
        }
        other => {
            if let Some(other) = other
                && let Some(CanonicalSurface::Cylinder(cyl)) =
                    CanonicalSurface::from_analytic_kind(other)
                && face.edge_iter().next().is_some()
            {
                let origin = cyl.origin();
                let axis = cyl.axis().normalize();
                let radius = cyl.radius();
                let mut h_min = f64::INFINITY;
                let mut h_max = f64::NEG_INFINITY;
                for edge in face.edge_iter() {
                    edge.with_curve(|curve| {
                        let (t0, t1) = curve.range_tuple();
                        let (_, points) = curve.parameter_division((t0, t1), tol.max(TOLERANCE));
                        if points.is_empty() {
                            for pt in [curve.evaluate(t0), curve.evaluate(t1)] {
                                let h = (pt - origin).dot(axis);
                                h_min = h_min.min(h);
                                h_max = h_max.max(h);
                            }
                        } else {
                            for pt in points {
                                let h = (pt - origin).dot(axis);
                                h_min = h_min.min(h);
                                h_max = h_max.max(h);
                            }
                        }
                    });
                }
                if h_min.is_finite() && h_max.is_finite() {
                    let p0 = origin + axis * h_min;
                    let p1 = origin + axis * h_max;
                    let margin = 1.0e-7 * (1.0 + radius + (h_max - h_min).abs());
                    let rx = radius * (1.0 - axis.x * axis.x).max(0.0).sqrt() + margin;
                    let ry = radius * (1.0 - axis.y * axis.y).max(0.0).sqrt() + margin;
                    let rz = radius * (1.0 - axis.z * axis.z).max(0.0).sqrt() + margin;
                    let min = Point3::new(
                        p0.x.min(p1.x) - rx,
                        p0.y.min(p1.y) - ry,
                        p0.z.min(p1.z) - rz,
                    );
                    let max = Point3::new(
                        p0.x.max(p1.x) + rx,
                        p0.y.max(p1.y) + ry,
                        p0.z.max(p1.z) + rz,
                    );
                    return Some(BoundingBox::from_iter([min, max]));
                }
            }
            let homogeneous = surface.try_into_homogeneous_bspline_surface()?;
            let mut samples = BoundingBox::<Point3>::new();
            for row in homogeneous.control_points() {
                for point in row {
                    if point.w <= 1.0e-15 {
                        return None;
                    }
                    samples.push(Point3::new(
                        point.x / point.w,
                        point.y / point.w,
                        point.z / point.w,
                    ));
                }
            }
            if samples.is_empty() {
                return None;
            }
            let margin = 1.0e-9 * (1.0 + samples.diameter());
            let (min, max) = (samples.min(), samples.max());
            let mut bounds = BoundingBox::<Point3>::new();
            for index in 0..8 {
                bounds.push(Point3::new(
                    if index & 1 == 0 {
                        min.x - margin
                    } else {
                        max.x + margin
                    },
                    if index & 2 == 0 {
                        min.y - margin
                    } else {
                        max.y + margin
                    },
                    if index & 4 == 0 {
                        min.z - margin
                    } else {
                        max.z + margin
                    },
                ));
            }
            Some(bounds)
        }
    }
}

fn bounds_touch(a: &BoundingBox<Point3>, b: &BoundingBox<Point3>) -> bool {
    let margin = (a.diameter() + b.diameter()) * 1.0e-6 + TOLERANCE;
    let (a0, a1, b0, b1) = (a.min(), a.max(), b.min(), b.max());
    (0..3).all(|k| a0[k] <= b1[k] + margin && b0[k] <= a1[k] + margin)
}

/// Returns whether the pair can be resolved entirely by the analytic table
/// without polygon meshes; only plane/cylinder faces whose bounding boxes avoid
/// all plane-plane contacts qualify.
pub(super) fn can_skip_polygon_shells<C, S>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    tol: f64,
) -> bool
where
    C: ParametricCurve<Point = Point3, Vector = Vector3>
        + ParameterDivision1D<Point = Point3>
        + BoundedCurve<Point = Point3>,
    S: Clone
        + TryIntoAnalyticSurfaceKind
        + TryIntoHomogeneousBsplineSurface
        + ParametricSurface3D
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let classify = |shell: &Shell<Point3, C, S>| {
        shell
            .face_iter()
            .map(|face| {
                let surface = face.surface();
                if let Some(kind) = surface.try_into_analytic_surface_kind()
                    && let Some(canonical) = CanonicalSurface::from_analytic_kind(kind)
                {
                    return match canonical {
                        CanonicalSurface::Plane(_) => {
                            Some((Some(geometric_face_bounds(face, tol)?), Some(canonical)))
                        }
                        // INVARIANT (WHY): Analytic curved carriers (`Cylinder`,
                        // `Sphere`, `Cone`, `Torus`) are solved directly by
                        // `intersect_canonical` without needing upfront marching
                        // polygon shells, avoiding multi-million-triangle RAM
                        // blowups when callers pass tight tolerances (`1e-4..1e-5`).
                        // Guarded by
                        // `stage2g_2a_ram_and_transversal::se3_rotated_torus_seam_cut_matches_canonical`.
                        CanonicalSurface::Cylinder(_)
                        | CanonicalSurface::Sphere(_)
                        | CanonicalSurface::Cone(_)
                        | CanonicalSurface::Torus(_) => Some((None, Some(canonical))),
                    };
                }
                // INVARIANT (WHY): NURBS/B-spline curved carriers with
                // homogeneous patch support (e.g. helical sweep faces) are
                // solved directly by `clipped_nurbs_curves` without upfront
                // marching polygon meshes; skipping upfront tessellation avoids
                // 500k+ triangle blowups while `create_loops_stores` falls back
                // lazily if any pair ever needs marching. Guarded by
                // `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
                if super::analytic_curves::has_nurbs_patch(&surface) {
                    Some((None, None))
                } else {
                    None
                }
            })
            .collect::<Option<Vec<_>>>()
    };
    let (Some(faces0), Some(faces1)) = (classify(shell0), classify(shell1)) else {
        return false;
    };
    let has_curved = faces0
        .iter()
        .chain(faces1.iter())
        .any(|(_, canonical)| !matches!(canonical, Some(CanonicalSurface::Plane(_))));
    // INVARIANT (WHY): Whenever curved analytic or NURBS faces are present,
    // `analytic_plane_plane` is enabled in `create_loops_stores` so touching
    // plane-plane pairs are clipped analytically without marching polygon
    // shells. Skipping upfront polygon tessellation here eliminates the
    // 387 MiB RAM blowup on multi-hole curved Booleans and multi-turn helical
    // sweeps. Guarded by
    // `stage2g_2a_ram_and_transversal::cross_holes_4_then_boolean_bounded_and_closed`
    // and `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
    if has_curved {
        return true;
    }
    for (bounds0, canonical0) in &faces0 {
        if !matches!(canonical0, Some(CanonicalSurface::Plane(_))) {
            continue;
        }
        let Some(bounds0) = bounds0 else {
            continue;
        };
        for (bounds1, canonical1) in &faces1 {
            if !matches!(canonical1, Some(CanonicalSurface::Plane(_))) {
                continue;
            }
            if bounds1
                .as_ref()
                .is_some_and(|bounds1| bounds_touch(bounds0, bounds1))
            {
                return false;
            }
        }
    }
    true
}

/// Returns whether both shells consist purely of planar faces so coplanar
/// imprinted booleans can resolve all intersections analytically without
/// tessellating either shell upfront.
pub(super) fn all_planar_shells<C, S>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
) -> bool
where
    S: TryIntoAnalyticSurfaceKind,
{
    shell0.face_iter().chain(shell1.face_iter()).all(|face| {
        face.with_surface(|surface| {
            matches!(
                surface.try_into_analytic_surface_kind(),
                Some(AnalyticSurfaceKind::Plane(_))
            )
        })
    })
}

pub(super) struct LoopsStoreRequest<'a, S> {
    pub(super) flat: Option<f64>,
    pub(super) boundary_tol: f64,
    pub(super) skip_pairs: &'a HashSet<(FaceId<S>, FaceId<S>)>,
    pub(super) synchronize_boundary_splits: bool,
}

pub(super) fn create_loops_stores<C, S>(
    geom_shell0: &Shell<Point3, C, S>,
    poly_shell0: Option<&Shell<Point3, PolylineCurve, Option<PolygonMesh>>>,
    geom_shell1: &Shell<Point3, C, S>,
    poly_shell1: Option<&Shell<Point3, PolylineCurve, Option<PolygonMesh>>>,
    request: LoopsStoreRequest<'_, S>,
) -> Option<LoopsStoreQuadruple<C>>
where
    C: SearchNearestParameter<CurveParameter, Point = Point3>
        + SearchParameter<CurveParameter, Point = Point3>
        + Cut<Point = Point3, Vector = Vector3>
        + SnapCurveEndpoints
        + From<
            SurfaceCurve<
                BsplineCurve<Point3>,
                S,
                S,
                ParameterCurve<BoundaryCurve2D, S>,
                ParameterCurve<BoundaryCurve2D, S>,
            >,
        > + Clone
        + BoundedCurve<Point = Point3>
        + ParameterDivision1D<Point = Point3>
        + ParameterBoundary2D<S>
        + TryIntoHomogeneousBsplineCurve
        + ParametricCurve<Point = Point3, Vector = Vector3>
        + Send
        + Sync,
    S: ParametricSurface3D
        + Send
        + Sync
        + Clone
        + TryIntoAnalyticSurfaceKind
        + TryIntoHomogeneousBsplineSurface
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let LoopsStoreRequest {
        flat,
        boundary_tol,
        skip_pairs,
        synchronize_boundary_splits,
    } = request;
    let mut geom_loops_store0: LoopsStore<_, _> = geom_shell0.face_iter().collect();
    let store0_len = geom_loops_store0.len();
    let mut poly_loops_store0: LoopsStore<_, _> = match poly_shell0 {
        Some(poly) => poly.face_iter().collect(),
        None => LoopsStore((0..store0_len).map(|_| Loops(Vec::new())).collect()),
    };
    let mut geom_loops_store1: LoopsStore<_, _> = geom_shell1.face_iter().collect();
    let store1_len = geom_loops_store1.len();
    let mut poly_loops_store1: LoopsStore<_, _> = match poly_shell1 {
        Some(poly) => poly.face_iter().collect(),
        None => LoopsStore((0..store1_len).map(|_| Loops(Vec::new())).collect()),
    };
    let bounds = |shell: &Shell<Point3, PolylineCurve, Option<PolygonMesh>>| -> Vec<Option<BoundingBox<Point3>>> {
        shell
            .face_iter()
            .map(|face| face.surface().map(|mesh| mesh.positions().iter().collect()))
            .collect()
    };
    let (bounds0, bounds1) = match (poly_shell0, poly_shell1) {
        (Some(poly0), Some(poly1)) => (bounds(poly0), bounds(poly1)),
        _ => (
            geom_shell0
                .face_iter()
                .map(|face| geometric_face_bounds(face, boundary_tol))
                .collect(),
            geom_shell1
                .face_iter()
                .map(|face| geometric_face_bounds(face, boundary_tol))
                .collect(),
        ),
    };
    let touching = |a: &BoundingBox<Point3>, b: &BoundingBox<Point3>| {
        let margin = (a.diameter() + b.diameter()) * 1.0e-6 + TOLERANCE;
        let (a0, a1, b0, b1) = (a.min(), a.max(), b.min(), b.max());
        (0..3).all(|k| a0[k] <= b1[k] + margin && b0[k] <= a1[k] + margin)
    };
    let exact_touching = |a: &BoundingBox<Point3>, b: &BoundingBox<Point3>| {
        let (a0, a1, b0, b1) = (a.min(), a.max(), b.min(), b.max());
        (0..3).all(|k| a0[k] <= b1[k] && b0[k] <= a1[k])
    };
    let (planes0, canonical0): (
        Vec<Option<super::coplanar::PlaneOf>>,
        Vec<Option<CanonicalSurface>>,
    ) = geom_shell0
        .face_iter()
        .map(super::coplanar::plane_and_canonical)
        .unzip();
    let (planes1, canonical1): (
        Vec<Option<super::coplanar::PlaneOf>>,
        Vec<Option<CanonicalSurface>>,
    ) = geom_shell1
        .face_iter()
        .map(super::coplanar::plane_and_canonical)
        .unzip();
    let nurbs_capable0: Vec<bool> = canonical0
        .iter()
        .zip(geom_shell0.face_iter())
        .map(|(canonical, face)| {
            canonical.is_some() || face.with_surface(super::analytic_curves::has_nurbs_patch)
        })
        .collect();
    let nurbs_capable1: Vec<bool> = canonical1
        .iter()
        .zip(geom_shell1.face_iter())
        .map(|(canonical, face)| {
            canonical.is_some() || face.with_surface(super::analytic_curves::has_nurbs_patch)
        })
        .collect();
    let max_diameter = bounds0
        .iter()
        .chain(bounds1.iter())
        .filter_map(|bounds| bounds.as_ref().map(|bounds| bounds.diameter()))
        .fold(0.0_f64, f64::max);
    let broad_margin = 2.0 * max_diameter * 1.0e-6 + TOLERANCE;
    let broad0 = super::broad_phase::BroadPhase::from_bounds(&bounds0);
    let broad1 = super::broad_phase::BroadPhase::from_bounds(&bounds1);
    let mut broad_budget = ComputeBudget::meshing_default();
    let mut raw_pairs: ScratchVec<(usize, usize)> = ScratchVec::new();
    broad0
        .overlapping_pairs_into(&broad1, broad_margin, &mut raw_pairs, &mut broad_budget)
        .ok()?;
    let mut pairs: Vec<(usize, usize)> = raw_pairs
        .into_vec()
        .into_iter()
        .filter(|&(i, j)| match (&bounds0[i], &bounds1[j]) {
            (Some(a), Some(b)) => {
                if planes0[i].is_some() && planes1[j].is_some() {
                    exact_touching(a, b)
                } else {
                    touching(a, b)
                }
            }
            _ => true,
        })
        .filter(|&(i, j)| match (flat, planes0[i], planes1[j]) {
            (Some(tol), Some(a), Some(b)) => !super::coplanar::coplanar(a, b, tol),
            _ => true,
        })
        .filter(|&(i, j)| !skip_pairs.contains(&(geom_shell0[i].id(), geom_shell1[j].id())))
        .collect();
    // Deterministic pair order is the input contract for the ordered parallel
    // collect and the bit-exact cross-thread audit.
    pairs.sort_unstable_by_key(|&(i, j)| (i, j));
    // Analytic trimming applies when both carriers are canonical. Plane-plane
    // pairs that are coplanar were already filtered above; non-coplanar
    // plane-plane pairs are clipped from the exact line of intersection once
    // the planar imprint is active.
    // Non-analytic NURBS/B-spline pairs use the same trimming machinery through
    // the exact `nurbs_ssi` backend when both carriers convert to homogeneous
    // patches.
    let flat_imprint = flat.is_some();
    let has_curved_faces = !all_planar_shells(geom_shell0, geom_shell1);
    let plane_plane_pair = |&(i, j): &(usize, usize)| {
        matches!(canonical0[i], Some(CanonicalSurface::Plane(_)))
            && matches!(canonical1[j], Some(CanonicalSurface::Plane(_)))
    };
    // INVARIANT (WHY): Use exact analytic plane-plane intersection clipping
    // whenever curved faces are present so planar caps of curved solids align
    // with analytic curved SSI curves without marching drift. Guarded by
    // `stage2f_1b_boolean_seam::root_a_acid1_acid11_revolve_ring_seam_notch`.
    let analytic_plane_plane = flat_imprint || has_curved_faces;
    let exact_pair = |pair: &(usize, usize)| {
        if plane_plane_pair(pair) && !analytic_plane_plane {
            return false;
        }
        let (i, j) = *pair;
        (canonical0[i].is_some() && canonical1[j].is_some())
            || (nurbs_capable0[i] && nurbs_capable1[j])
    };
    let needed0: HashSet<usize> = pairs
        .iter()
        .filter(|pair| exact_pair(pair))
        .map(|&(i, _)| i)
        .collect();
    let needed1: HashSet<usize> = pairs
        .iter()
        .filter(|pair| exact_pair(pair))
        .map(|&(_, j)| j)
        .collect();
    let trims0: Vec<Option<super::analytic_curves::FaceTrim>> = (0..store0_len)
        .map(|i| {
            needed0.contains(&i).then(|| {
                let face = &geom_shell0[i];
                face.with_surface(|surface| super::analytic_curves::face_trim(face, surface))
            })?
        })
        .collect();
    let trims1: Vec<Option<super::analytic_curves::FaceTrim>> = (0..store1_len)
        .map(|j| {
            needed1.contains(&j).then(|| {
                let face = &geom_shell1[j];
                face.with_surface(|surface| super::analytic_curves::face_trim(face, surface))
            })?
        })
        .collect();
    let along_boundary =
        |face: &Face<Point3, PolylineCurve, Option<PolygonMesh>>, p: Point3, tol: f64| {
            face.edge_iter().any(|edge| {
                let poly = edge.curve();
                poly.windows(2).any(|s| {
                    let ab = s[1] - s[0];
                    let t = ((p - s[0]).dot(ab) / ab.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
                    (s[0] + ab * t).distance(p) < tol
                })
            })
        };
    let curves_of = |scratch: &mut SsiScratch, &(face_index0, face_index1): &(usize, usize)| {
        let surface0 = geom_shell0[face_index0].surface();
        let surface1 = geom_shell1[face_index1].surface();
        let analytic_disabled =
            !analytic_plane_plane && plane_plane_pair(&(face_index0, face_index1));
        let analytic = if analytic_disabled {
            None
        } else {
            match (
                canonical0[face_index0],
                canonical1[face_index1],
                trims0[face_index0].as_ref(),
                trims1[face_index1].as_ref(),
            ) {
                (Some(canonical0), Some(canonical1), Some(trim0), Some(trim1)) => {
                    super::analytic_curves::clipped_analytic_curves(
                        &geom_shell0[face_index0],
                        &geom_shell1[face_index1],
                        trim0,
                        trim1,
                        &surface0,
                        &surface1,
                        canonical0,
                        canonical1,
                    )
                }
                _ => None,
            }
        };
        let (is_analytic, curves, singular_points) = if let Some(ssi) = analytic {
            (true, ssi.curves, ssi.singular_points)
        } else {
            let nurbs = if analytic_disabled {
                None
            } else {
                match (trims0[face_index0].as_ref(), trims1[face_index1].as_ref()) {
                    (Some(trim0), Some(trim1))
                        if nurbs_capable0[face_index0] && nurbs_capable1[face_index1] =>
                    {
                        super::analytic_curves::clipped_nurbs_curves(
                            &geom_shell0[face_index0],
                            &geom_shell1[face_index1],
                            trim0,
                            trim1,
                            &surface0,
                            &surface1,
                            boundary_tol,
                            scratch,
                        )
                    }
                    _ => None,
                }
            };
            match nurbs {
                Some(ssi) => (true, ssi.curves, ssi.singular_points),
                None => {
                    let poly0 = poly_shell0?;
                    let poly1 = poly_shell1?;
                    let polygon0 = poly0[face_index0].surface()?;
                    let polygon1 = poly1[face_index1].surface()?;
                    let marching = intersection_curve::intersection_curves(
                        surface0, &polygon0, surface1, &polygon1,
                    )?
                    .into_iter()
                    .map(|(polyline, curve)| ClippedCurve {
                        polyline,
                        curve,
                        on_face0_boundary: false,
                        on_face1_boundary: false,
                    })
                    .collect::<Vec<_>>();
                    (false, marching, Vec::new())
                }
            }
        };
        let curves = match flat {
            Some(tol) => {
                let geom_tol = (tol * 1.0e5).min(boundary_tol * 1.0e-3).max(tol * 10.0);
                let edge_bounds = |face: &Face<Point3, C, S>| -> Vec<(BoundingBox<Point3>, _)> {
                    face.edge_iter()
                        .map(|edge| {
                            let mut bb = BoundingBox::<Point3>::new();
                            edge.with_curve(|curve| {
                                let (t0, t1) = curve.range_tuple();
                                for k in 0..=4 {
                                    bb.push(curve.evaluate(t0 + (t1 - t0) * (k as f64 / 4.0)));
                                }
                            });
                            let margin = bb.diameter() * 0.25 + geom_tol;
                            bb.push(bb.min() - Vector3::new(margin, margin, margin));
                            bb.push(bb.max() + Vector3::new(margin, margin, margin));
                            (bb, edge)
                        })
                        .collect()
                };
                let eb0 = edge_bounds(&geom_shell0[face_index0]);
                let eb1 = edge_bounds(&geom_shell1[face_index1]);
                let on_geom_boundary = |eb: &[(BoundingBox<Point3>, Edge<Point3, C>)],
                                        p: Point3| {
                    eb.iter().any(|(bb, edge)| {
                        !bb.is_empty()
                            && p.x >= bb.min().x
                            && p.x <= bb.max().x
                            && p.y >= bb.min().y
                            && p.y <= bb.max().y
                            && p.z >= bb.min().z
                            && p.z <= bb.max().z
                            && edge.with_curve(|curve| {
                                curve
                                    .search_nearest_parameter(p, None, 32)
                                    .is_some_and(|t| curve.evaluate(t).distance(p) <= geom_tol)
                            })
                    })
                };
                let probe_order: [usize; 9] = [4, 0, 8, 2, 6, 1, 3, 5, 7];
                curves
                    .into_iter()
                    .filter(|clipped| {
                        let polyline = &clipped.polyline;
                        let icurve = &clipped.curve;
                        if let (Some(poly0), Some(poly1)) = (poly_shell0, poly_shell1) {
                            let poly_on_boundary = polyline.windows(2).all(|pair| {
                                (0..=4).all(|k| {
                                    let p = pair[0] + (pair[1] - pair[0]) * (k as f64 / 4.0);
                                    along_boundary(&poly0[face_index0], p, tol * 10.0)
                                        && along_boundary(&poly1[face_index1], p, tol * 10.0)
                                })
                            });
                            if poly_on_boundary {
                                return false;
                            }
                        }
                        let (t0, t1) = icurve.range_tuple();
                        let exact_on_boundary = probe_order.iter().all(|&k| {
                            let p = icurve.evaluate(t0 + (t1 - t0) * (k as f64 / 8.0));
                            on_geom_boundary(&eb0, p) && on_geom_boundary(&eb1, p)
                        });
                        !exact_on_boundary
                    })
                    .collect()
            }
            None if !is_analytic => {
                // Marching polygon-polygon intersection can report a segment
                // that runs exactly along an edge shared by both faces (for
                // example two cubes touching along one edge). That is not a
                // cutting intersection inside either face; keeping it splits
                // both faces along their boundary and opens the output shell.
                let poly0 = poly_shell0?;
                let poly1 = poly_shell1?;
                let tol = (boundary_tol * 1.0e-2).max(TOLERANCE * 10.0);
                curves
                    .into_iter()
                    .filter(|clipped| {
                        let polyline = &clipped.polyline;
                        !polyline.windows(2).all(|pair| {
                            (0..=4).all(|k| {
                                let p = pair[0] + (pair[1] - pair[0]) * (k as f64 / 4.0);
                                along_boundary(&poly0[face_index0], p, tol)
                                    && along_boundary(&poly1[face_index1], p, tol)
                            })
                        })
                    })
                    .collect()
            }
            None => curves,
        };
        Some((is_analytic, curves, singular_points))
    };
    #[cfg(not(target_arch = "wasm32"))]
    let found: Vec<_> = {
        use rayon::prelude::*;
        pairs
            .par_iter()
            .map_init(SsiScratch::new, |scratch, pair| {
                let mut guard = std::mem::DropGuard::new(scratch, |workspace| workspace.clear());
                curves_of(&mut guard, pair)
            })
            .collect::<Option<Vec<_>>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let found: Vec<_> = {
        let mut scratch = SsiScratch::new();
        pairs
            .iter()
            .map(|pair| {
                let mut guard =
                    std::mem::DropGuard::new(&mut scratch, |workspace| workspace.clear());
                curves_of(&mut guard, pair)
            })
            .collect::<Option<Vec<_>>>()?
    };
    let mut dirty0 = false;
    let mut dirty1 = false;
    let mut needs_sew = false;
    let mut seen_curves0: HashMap<usize, Vec<PolylineCurve>> = HashMap::default();
    let mut seen_curves1: HashMap<usize, Vec<PolylineCurve>> = HashMap::default();
    let mut intersection_edges: HashSet<EdgeId<C>> = HashSet::default();
    let dedup_tolerance = TOLERANCE * 10.0;
    let mut all_singular: Vec<Point3> = Vec::new();
    for (_, _, sp_list) in &found {
        all_singular.extend(sp_list.iter().copied());
    }
    let has_singular = !all_singular.is_empty();
    all_singular.sort_by(|a, b| {
        a.x.total_cmp(&b.x)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.z.total_cmp(&b.z))
    });
    let singular_weld_tol = (boundary_tol * 1.0e-2).max(TOLERANCE * 10.0);
    let mut singular_vertices: Vec<Vertex<Point3>> = Vec::new();
    for pt in all_singular {
        if !singular_vertices
            .iter()
            .any(|v| v.point().distance(pt) <= singular_weld_tol)
        {
            singular_vertices.push(Vertex::new(pt));
        }
    }
    let match_singular = |p: Point3| -> Option<Vertex<Point3>> {
        singular_vertices
            .iter()
            .find(|v| v.point().distance(p) <= singular_weld_tol)
            .cloned()
    };
    for ((face_index0, face_index1), (is_analytic, curves, _)) in pairs.into_iter().zip(found) {
        let ori0 = geom_shell0[face_index0].orientation();
        let ori1 = geom_shell1[face_index1].orientation();
        let surface0 = geom_shell0[face_index0].surface();
        let surface1 = geom_shell1[face_index1].surface();
        for ClippedCurve {
            polyline,
            curve: mut intersection_curve,
            on_face0_boundary,
            on_face1_boundary,
        } in curves
        {
            let add_to_face0 = !on_face0_boundary
                && note_unique_curve(&mut seen_curves0, face_index0, &polyline, dedup_tolerance);
            let add_to_face1 = !on_face1_boundary
                && note_unique_curve(&mut seen_curves1, face_index1, &polyline, dedup_tolerance);
            if !add_to_face0 && !add_to_face1 {
                continue;
            }
            if on_face0_boundary || on_face1_boundary {
                needs_sew = true;
            }
            let status = if is_analytic {
                let (t0, t1) = intersection_curve.range_tuple();
                let t = (t0 + t1) * 0.5;
                let point = intersection_curve.evaluate(t);
                let derivative = intersection_curve.derivative(t);
                let positive = super::analytic_curves::curve_normal_side(
                    point,
                    derivative,
                    trims0[face_index0].as_ref(),
                    &surface0,
                    trims1[face_index1].as_ref(),
                    &surface1,
                )?;
                if positive {
                    ShapesOpStatus::Or
                } else {
                    ShapesOpStatus::And
                }
            } else {
                ShapesOpStatus::from_is_curve(&intersection_curve)?
            };
            let (status0, status1) = match (ori0, ori1) {
                (true, true) => (status, status.not()),
                (true, false) => (status.not(), status.not()),
                (false, true) => (status, status),
                (false, false) => (status.not(), status),
            };
            if polyline.front().near(&polyline.back()) {
                let poly_wire = create_independent_loop(polyline)?;
                if add_to_face0 {
                    poly_loops_store0[face_index0]
                        .add_independent_loop(BoundaryWire::new(poly_wire.clone(), status0));
                }
                if add_to_face1 {
                    poly_loops_store1[face_index1]
                        .add_independent_loop(BoundaryWire::new(poly_wire, status1));
                }
                let geom_curve: C =
                    super::analytic_curves::curve_from_intersection(intersection_curve)?;
                let geom_wire = create_independent_geom_loop(geom_curve, &surface0, &surface1)?;
                if add_to_face0 {
                    geom_loops_store0[face_index0]
                        .add_independent_loop(BoundaryWire::new(geom_wire.clone(), status0));
                }
                if add_to_face1 {
                    geom_loops_store1[face_index1]
                        .add_independent_loop(BoundaryWire::new(geom_wire, status1));
                }
                continue;
            }
            let raw_front = polyline.front();
            let raw_back = polyline.back();
            let mut gv0 = match_singular(raw_front).unwrap_or_else(|| Vertex::new(raw_front));
            let mut gv1 = match_singular(raw_back).unwrap_or_else(|| Vertex::new(raw_back));
            let mut attached0 = false;
            let mut attached1 = false;
            let pv = if is_analytic {
                let found0 = geom_loops_store0.locate_geom_boundary_vertex(
                    face_index0,
                    &gv0,
                    &surface0,
                    &surface1,
                    &intersection_edges,
                );
                apply_boundary_vertex(
                    &mut geom_loops_store0,
                    &mut geom_loops_store1,
                    &mut gv0,
                    &mut attached0,
                    found0,
                );
                if attached0 {
                    dirty0 = true;
                }
                let found1 = geom_loops_store0.locate_geom_boundary_vertex(
                    face_index0,
                    &gv1,
                    &surface0,
                    &surface1,
                    &intersection_edges,
                );
                apply_boundary_vertex(
                    &mut geom_loops_store0,
                    &mut geom_loops_store1,
                    &mut gv1,
                    &mut attached1,
                    found1,
                );
                if attached1 {
                    dirty0 = true;
                }
                let found2 = geom_loops_store1.locate_geom_boundary_vertex(
                    face_index1,
                    &gv0,
                    &surface1,
                    &surface0,
                    &intersection_edges,
                );
                apply_boundary_vertex(
                    &mut geom_loops_store0,
                    &mut geom_loops_store1,
                    &mut gv0,
                    &mut attached0,
                    found2,
                );
                if attached0 {
                    dirty1 = true;
                }
                let found3 = geom_loops_store1.locate_geom_boundary_vertex(
                    face_index1,
                    &gv1,
                    &surface1,
                    &surface0,
                    &intersection_edges,
                );
                apply_boundary_vertex(
                    &mut geom_loops_store0,
                    &mut geom_loops_store1,
                    &mut gv1,
                    &mut attached1,
                    found3,
                );
                if attached1 {
                    dirty1 = true;
                }
                None
            } else {
                let pv0 = Vertex::new(raw_front);
                let pv1 = Vertex::new(raw_back);
                let mut pemap0 = HashMap::default();
                let mut pemap1 = HashMap::default();
                let max_distance = boundary_tol + TOLERANCE;
                let idx00 = poly_loops_store0.add_polygon_vertex(face_index0, &pv0, &mut pemap0);
                if let Some((wire_index, edge_index, kind)) = idx00 {
                    let found = if dirty0 {
                        geom_loops_store0.locate_projected_geom_boundary_vertex(
                            face_index0,
                            &gv0,
                            &surface0,
                            &surface1,
                            max_distance,
                        )
                    } else {
                        geom_loops_store0.add_geom_vertex(
                            (face_index0, wire_index, edge_index),
                            &gv0,
                            kind,
                            &surface0,
                            &surface1,
                        )
                    };
                    apply_boundary_vertex(
                        &mut geom_loops_store0,
                        &mut geom_loops_store1,
                        &mut gv0,
                        &mut attached0,
                        found,
                    );
                }
                let idx01 = poly_loops_store0.add_polygon_vertex(face_index0, &pv1, &mut pemap1);
                if let Some((wire_index, edge_index, kind)) = idx01 {
                    let found = if dirty0 {
                        geom_loops_store0.locate_projected_geom_boundary_vertex(
                            face_index0,
                            &gv1,
                            &surface0,
                            &surface1,
                            max_distance,
                        )
                    } else {
                        geom_loops_store0.add_geom_vertex(
                            (face_index0, wire_index, edge_index),
                            &gv1,
                            kind,
                            &surface0,
                            &surface1,
                        )
                    };
                    apply_boundary_vertex(
                        &mut geom_loops_store0,
                        &mut geom_loops_store1,
                        &mut gv1,
                        &mut attached1,
                        found,
                    );
                }
                let idx10 = poly_loops_store1.add_polygon_vertex(face_index1, &pv0, &mut pemap0);
                if let Some((wire_index, edge_index, kind)) = idx10 {
                    let found = if dirty1 {
                        geom_loops_store1.locate_projected_geom_boundary_vertex(
                            face_index1,
                            &gv0,
                            &surface1,
                            &surface0,
                            max_distance,
                        )
                    } else {
                        geom_loops_store1.add_geom_vertex(
                            (face_index1, wire_index, edge_index),
                            &gv0,
                            kind,
                            &surface1,
                            &surface0,
                        )
                    };
                    apply_boundary_vertex(
                        &mut geom_loops_store0,
                        &mut geom_loops_store1,
                        &mut gv0,
                        &mut attached0,
                        found,
                    );
                }
                let idx11 = poly_loops_store1.add_polygon_vertex(face_index1, &pv1, &mut pemap1);
                if let Some((wire_index, edge_index, kind)) = idx11 {
                    let found = if dirty1 {
                        geom_loops_store1.locate_projected_geom_boundary_vertex(
                            face_index1,
                            &gv1,
                            &surface1,
                            &surface0,
                            max_distance,
                        )
                    } else {
                        geom_loops_store1.add_geom_vertex(
                            (face_index1, wire_index, edge_index),
                            &gv1,
                            kind,
                            &surface1,
                            &surface0,
                        )
                    };
                    apply_boundary_vertex(
                        &mut geom_loops_store0,
                        &mut geom_loops_store1,
                        &mut gv1,
                        &mut attached1,
                        found,
                    );
                }
                Some((pv0, pv1))
            };
            // Weld endpoints that meet an existing intersection vertex on either
            // face (for example when a face was previously split by a seam edge
            // and two adjacent halves contribute consecutive arcs of one closed
            // loop on the other operand).
            let find_existing_vertex =
                |loops: &Loops<Point3, C>, target: &Vertex<Point3>| -> Option<Vertex<Point3>> {
                    let pt = target.point();
                    let weld_tol = (boundary_tol * 1.0e-4).clamp(TOLERANCE, TOLERANCE * 4.0);
                    loops.iter().find_map(|wire| {
                        wire.iter().find_map(|edge| {
                            let v = edge.front();
                            (v.id() != target.id() && v.point().distance(pt) <= weld_tol)
                                .then(|| v.clone())
                        })
                    })
                };
            for (gv, attached) in [(&mut gv0, &mut attached0), (&mut gv1, &mut attached1)] {
                let existing = find_existing_vertex(&geom_loops_store0[face_index0], gv)
                    .or_else(|| find_existing_vertex(&geom_loops_store1[face_index1], gv));
                if let Some(found) = existing {
                    apply_boundary_vertex(
                        &mut geom_loops_store0,
                        &mut geom_loops_store1,
                        gv,
                        attached,
                        Some(found),
                    );
                }
            }
            {
                let leader = intersection_curve.leader_mut();
                *leader.first_mut().unwrap() = gv0.point();
                *leader.last_mut().unwrap() = gv1.point();
            }
            // INVARIANT (WHY): If vertex attachment or welding collapses both
            // endpoints of a tiny open graze segment onto the same vertex,
            // skip it cleanly instead of letting `curve_from_intersection`
            // return `None` after deduplicating coincident points and aborting
            // the whole Boolean operation. Guarded by
            // `stage3a_boolean_deep_cuts::radial_hole_drum_then_secondary_cut`.
            if gv0.id() == gv1.id() {
                continue;
            }
            let geom_curve: C =
                match super::analytic_curves::curve_from_intersection(intersection_curve) {
                    Some(curve) => curve,
                    None if gv0.point().near(&gv1.point()) => continue,
                    None => return None,
                };
            let Ok(mut gedge) = Edge::try_new(&gv0, &gv1, geom_curve) else {
                continue;
            };
            // INVARIANT (WHY): When an analytic intersection run lies on one
            // face's boundary (`add_to_face0 != add_to_face1`), reuse the
            // boundary-owning face's existing `Edge` connecting `(gv0, gv1)`
            // instead of allocating a duplicate `EdgeId`. This preserves exact
            // manifold edge sharing on micro-bridges shorter than `local_tol`
            // (such as the `1.9e-5` quadruple-bore bridge in `acid-4`) without
            // relying on post-hoc `sew`. Guarded by
            // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
            if is_analytic && (add_to_face0 != add_to_face1) {
                let owner_loops = if !add_to_face0 {
                    &geom_loops_store0[face_index0]
                } else {
                    &geom_loops_store1[face_index1]
                };
                let (t0, t1) = gedge.curve().range_tuple();
                let target_mid = gedge.curve().subs(0.5 * (t0 + t1));
                let mid_tol = boundary_tol.max(TOLERANCE * 10.0);
                let reused = owner_loops.iter().find_map(|wire| {
                    wire.iter().find_map(|edge| {
                        let f_id = edge.absolute_front().id();
                        let b_id = edge.absolute_back().id();
                        let (same_dir, aligned) = if f_id == gv0.id() && b_id == gv1.id() {
                            (true, edge.absolute_clone())
                        } else if f_id == gv1.id() && b_id == gv0.id() {
                            (false, edge.absolute_clone().inverse())
                        } else {
                            return None;
                        };
                        let (et0, et1) = aligned.curve().range_tuple();
                        let valid_span = et0.is_finite() && et1.is_finite() && et1 > et0;
                        let emid = aligned.curve().subs(0.5 * (et0 + et1));
                        if !valid_span || emid.distance(target_mid) <= mid_tol {
                            Some((edge.id(), same_dir, valid_span, aligned))
                        } else {
                            None
                        }
                    })
                });
                if let Some((existing_id, same_dir, valid_span, existing)) = reused {
                    if valid_span {
                        gedge = existing;
                    } else {
                        // INVARIANT (WHY): When `BsplineCurve::cut` collapsed a
                        // near-endpoint micro-cut (`|t - t0| < TOLERANCE`) into
                        // a zero-span `[t0, t0]` curve on the boundary face,
                        // replace that degenerate edge across both stores with
                        // the valid `[0, 1]` intersection curve so strict
                        // `audit_and_seal` never sees a zero-span edge. Guarded
                        // by `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
                        let replacement_wire: Wire<_, _> = if same_dir {
                            vec![gedge.clone()].into()
                        } else {
                            vec![gedge.inverse()].into()
                        };
                        geom_loops_store0.swap_edge_into_wire(existing_id, &replacement_wire);
                        geom_loops_store1.swap_edge_into_wire(existing_id, &replacement_wire);
                    }
                }
            }
            intersection_edges.insert(gedge.id());
            if is_analytic {
                let front_singular = singular_vertices
                    .iter()
                    .any(|v| v.point().distance(raw_front) <= singular_weld_tol);
                let back_singular = singular_vertices
                    .iter()
                    .any(|v| v.point().distance(raw_back) <= singular_weld_tol);
                let singular_front = front_singular && !back_singular;
                if add_to_face0 {
                    geom_loops_store0[face_index0].add_edge_on_surface(
                        gedge.clone(),
                        status0,
                        singular_front,
                        &surface0,
                    );
                }
                if add_to_face1 {
                    geom_loops_store1[face_index1].add_edge_on_surface(
                        gedge,
                        status1,
                        singular_front,
                        &surface1,
                    );
                }
            } else {
                let (pv0, pv1) = pv.expect("marching curve stores polygon vertices");
                let Ok(pedge) = Edge::try_new(&pv0, &pv1, polyline) else {
                    continue;
                };
                if add_to_face0 {
                    poly_loops_store0[face_index0].add_edge(pedge.clone(), status0);
                    geom_loops_store0[face_index0].add_edge(gedge.clone(), status0);
                }
                if add_to_face1 {
                    poly_loops_store1[face_index1].add_edge(pedge, status1);
                    geom_loops_store1[face_index1].add_edge(gedge, status1);
                }
            }
        }
    }
    if synchronize_boundary_splits || has_singular || needs_sew {
        sync_boundary_splits(geom_shell0, &mut geom_loops_store0, boundary_tol);
        sync_boundary_splits(geom_shell1, &mut geom_loops_store1, boundary_tol);
    }
    split_self_touching_wires(&mut geom_loops_store0);
    split_self_touching_wires(&mut geom_loops_store1);
    Some(LoopsStoreQuadruple {
        geom_loops_store0,
        poly_loops_store0,
        geom_loops_store1,
        poly_loops_store1,
        has_singular,
        needs_sew,
    })
}
