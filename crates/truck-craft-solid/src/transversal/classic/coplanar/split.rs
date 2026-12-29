//! Splitting edges where the outlines of two coplanar faces cross.

use super::super::super::integrate::{ShapeOpsCurve, ShapeOpsSurface};
use rustc_hash::FxHashMap as HashMap;
use std::collections::HashSet;
use truck_craft_geometry::prelude::*;
use truck_craft_geometry::spine::ComputeBudget;
use truck_craft_topology::*;

use super::plane_of;
use super::plane2d::*;

const GRAZING_SUBDIV_MAX_STEPS: usize = 2_048;
const GRAZING_SUBDIV_MAX_DEPTH: usize = 24;
const GRAZING_SUBDIV_MAX_BYTES: usize = 2 * 1024 * 1024;
const GRAZING_NEAR_MULTIPLIER: f64 = 4.0;
const GRAZING_CURVE_REL_TOL: f64 = 5.0e-5;
const GRAZING_CURVED_SAGITTA_RATIO: f64 = 1.0e-12;
const GRAZING_REFINED_TOL_FLOOR: f64 = 1.0e-9;
const TRANSVERSE_SINE_FLOOR: f64 = 1.0e-6;

/// An edge index, its samples with their parameters, and the samples on the plane.
pub(super) type Sampled = (usize, Vec<(f64, Point3)>, Vec<Point2>);

pub(super) type Splits = HashMap<usize, Vec<(f64, Point3)>>;

pub(super) fn unique_edges<C, S>(shell: &Shell<Point3, C, S>) -> Vec<Edge<Point3, C>> {
    let mut seen = HashSet::new();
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

pub(super) fn note_split<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    splits: &mut Splits,
    index: usize,
    edge: &Edge<Point3, C>,
    point: Point3,
    tol: f64,
) {
    let curve = edge.curve();
    let (t0, t1) = curve.range_tuple();
    let (front, back) = (edge.absolute_front().point(), edge.absolute_back().point());
    if point.distance(front) < tol || point.distance(back) < tol {
        return;
    }
    let Some(t) = curve.search_nearest_parameter(point, None, 100) else {
        return;
    };
    if t <= t0 || t >= t1 || curve.subs(t).distance(point) > tol {
        return;
    }
    let list = splits.entry(index).or_default();
    if !list.iter().any(|(_, p)| p.distance(point) < tol) {
        list.push((t, curve.subs(t)));
    }
}

#[allow(clippy::too_many_arguments)]
fn refine_curve_crossing<C>(
    curve_a: &C,
    curve_b: &C,
    frame: &Frame,
    u_seg: (f64, f64),
    v_seg: (f64, f64),
    mut u: f64,
    mut v: f64,
    raw_at: Point3,
    max_shift: f64,
    tol: f64,
) -> Option<Point3>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let (ua0, ua1) = curve_a.range_tuple();
    let (ub0, ub1) = curve_b.range_tuple();
    let (ua_lo, ua_hi) = if ua0 <= ua1 { (ua0, ua1) } else { (ua1, ua0) };
    let (ub_lo, ub_hi) = if ub0 <= ub1 { (ub0, ub1) } else { (ub1, ub0) };
    // INVARIANT (WHY): Clamp Newton refinement to the local crossing segment,
    // reject non-transverse/tangent crossings, and reject steps far from the
    // polyline crossing `raw_at`. Unclamped or near-tangent refinement can
    // jump to another branch or fabricate spurious splits along shared curved
    // cap arcs (breaking `tangent_sphere_cylinder_inclusion_exclusion`), while
    // skipping transverse refinement leaves coarse circle-circle splits
    // imprecise (breaking `acid-1/11` axial seam notch). Guarded by
    // `hybrid_boolean_1a4::tangent_sphere_cylinder_inclusion_exclusion` and
    // `stage2f_1b_boolean_seam::root_a_acid1_acid11_revolve_ring_seam_notch`.
    let seg_u_lo = u_seg.0.min(u_seg.1).max(ua_lo);
    let seg_u_hi = u_seg.0.max(u_seg.1).min(ua_hi);
    let seg_v_lo = v_seg.0.min(v_seg.1).max(ub_lo);
    let seg_v_hi = v_seg.0.max(v_seg.1).min(ub_hi);
    if seg_u_lo > seg_u_hi || seg_v_lo > seg_v_hi {
        return None;
    }
    u = u.clamp(seg_u_lo, seg_u_hi);
    v = v.clamp(seg_v_lo, seg_v_hi);
    for _ in 0..16 {
        let pa = frame.flat(curve_a.evaluate(u));
        let pb = frame.flat(curve_b.evaluate(v));
        let da = frame.flat_vec(curve_a.derivative(u));
        let db = frame.flat_vec(curve_b.derivative(v));
        let det = db.x * da.y - da.x * db.y;
        // INVARIANT (WHY): Use `TRANSVERSE_SINE_FLOOR = 1e-6` instead of
        // `2e-2` so shallow micro-penetration crossings (e.g. a `R=10` circle
        // dipping `2e-5` into a plane has `sin(theta) = 2e-3`) refine to
        // machine precision while true tangent contacts (`sin(theta) ≈ 0`,
        // `tangent_sphere_cylinder_inclusion_exclusion`) are still rejected.
        // Guarded by `stage3a_boolean_deep_cuts::micro_penetration_union_general`.
        if det.abs() <= TRANSVERSE_SINE_FLOOR * da.magnitude() * db.magnitude() {
            return None;
        }
        let diff = pb - pa;
        if diff.magnitude2() <= 1.0e-28 {
            break;
        }
        let du = (db.x * diff.y - diff.x * db.y) / det;
        let dv = (da.x * diff.y - diff.x * da.y) / det;
        let next_u = (u + du).clamp(seg_u_lo, seg_u_hi);
        let next_v = (v + dv).clamp(seg_v_lo, seg_v_hi);
        let step = (next_u - u).abs().max((next_v - v).abs());
        u = next_u;
        v = next_v;
        if step <= 1.0e-14 {
            break;
        }
    }
    let pa = curve_a.evaluate(u);
    let pb = curve_b.evaluate(v);
    let mid = pa.midpoint(pb);
    (pa.distance(pb) <= tol.max(GRAZING_REFINED_TOL_FLOOR) && mid.distance(raw_at) <= max_shift)
        .then_some(mid)
}

fn segment_to_segment_distance(a0: Point2, a1: Point2, b0: Point2, b1: Point2) -> f64 {
    if crossing(a0, a1, b0, b1).is_some() {
        return 0.0;
    }
    segment_distance(a0, b0, b1)
        .min(segment_distance(a1, b0, b1))
        .min(segment_distance(b0, a0, a1))
        .min(segment_distance(b1, a0, a1))
}

fn chord_sagitta<C>(curve: &C, frame: &Frame, u0: f64, u1: f64) -> (Point2, Point2, Point2, f64)
where
    C: ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let p0 = frame.flat(curve.evaluate(u0));
    let p1 = frame.flat(curve.evaluate(u1));
    let pm = frame.flat(curve.evaluate(0.5 * (u0 + u1)));
    let sagitta = pm.distance(p0 + (p1 - p0) * 0.5);
    (p0, p1, pm, sagitta)
}

/// Adaptively subdivides two near-grazing curve intervals under `ComputeBudget`
/// and a named `BudgetGuard` to locate shallow transverse crossings missed by
/// coarse polyline discretization (for example a `R=10` circle dipping `2e-5`
/// below a planar edge in `acid-10`).
// INVARIANT (WHY): Coarse polyline chords on curved coplanar faces have
// sagitta `~5e-5 * scale` (e.g. `1e-3` on a `R=10` circle), which skips over
// shallow `2e-5` penetrations across a straight edge; adaptive local
// subdivision around chords within the sagitta envelope recovers exact
// crossings down to `coplanar_eps` at every scale without refining distant
// chords. Guarded by
// `stage3a_boolean_deep_cuts::micro_penetration_union_general`.
#[allow(clippy::too_many_arguments)]
fn collect_grazing_crossings<C>(
    curve_a: &C,
    curve_b: &C,
    frame: &Frame,
    u_seg: (f64, f64),
    v_seg: (f64, f64),
    tol: f64,
    budget: &mut ComputeBudget,
    out: &mut Vec<Point3>,
) where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let Ok(mut depth_guard) = budget.enter_depth() else {
        return;
    };
    if depth_guard.charge_step().is_err() {
        return;
    }
    let (a0, a1, _, sag_a) = chord_sagitta(curve_a, frame, u_seg.0, u_seg.1);
    let (b0, b1, _, sag_b) = chord_sagitta(curve_b, frame, v_seg.0, v_seg.1);
    let bound = GRAZING_NEAR_MULTIPLIER * (sag_a + sag_b) + tol;
    let dist = segment_to_segment_distance(a0, a1, b0, b1);
    if dist > bound {
        return;
    }
    if let Some((s, t)) = crossing(a0, a1, b0, b1) {
        let u_guess = u_seg.0 + (u_seg.1 - u_seg.0) * s;
        let v_guess = v_seg.0 + (v_seg.1 - v_seg.0) * t;
        let raw_at = frame.lift(a0 + (a1 - a0) * s);
        let max_shift = a0.distance(a1).max(b0.distance(b1)) + sag_a + sag_b;
        if let Some(refined) = refine_curve_crossing(
            curve_a, curve_b, frame, u_seg, v_seg, u_guess, v_guess, raw_at, max_shift, tol,
        ) {
            if !out
                .iter()
                .any(|known| known.distance(refined) <= tol.max(GRAZING_REFINED_TOL_FLOOR))
            {
                out.push(refined);
            }
            return;
        }
    }
    let min_sag = tol * 0.25;
    let split_a = sag_a > min_sag && sag_a >= sag_b;
    let split_b = !split_a && sag_b > min_sag;
    if split_a {
        let um = 0.5 * (u_seg.0 + u_seg.1);
        collect_grazing_crossings(
            curve_a,
            curve_b,
            frame,
            (u_seg.0, um),
            v_seg,
            tol,
            &mut depth_guard,
            out,
        );
        collect_grazing_crossings(
            curve_a,
            curve_b,
            frame,
            (um, u_seg.1),
            v_seg,
            tol,
            &mut depth_guard,
            out,
        );
    } else if split_b {
        let vm = 0.5 * (v_seg.0 + v_seg.1);
        collect_grazing_crossings(
            curve_a,
            curve_b,
            frame,
            u_seg,
            (v_seg.0, vm),
            tol,
            &mut depth_guard,
            out,
        );
        collect_grazing_crossings(
            curve_a,
            curve_b,
            frame,
            u_seg,
            (vm, v_seg.1),
            tol,
            &mut depth_guard,
            out,
        );
    }
}

fn is_curved_edge<C>(curve: &C, frame: &Frame) -> (bool, f64)
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let (t0, t1) = curve.range_tuple();
    let p0 = frame.flat(curve.evaluate(t0));
    let p1 = frame.flat(curve.evaluate(t1));
    let pm = frame.flat(curve.evaluate(0.5 * (t0 + t1)));
    let pq = frame.flat(curve.evaluate(t0 + 0.25 * (t1 - t0)));
    let scale = p0.distance(p1).max(p0.distance(pm)).max(TOLERANCE);
    let dev = pm
        .distance(p0 + (p1 - p0) * 0.5)
        .max(pq.distance(p0 + (p1 - p0) * 0.25));
    (
        dev > scale * GRAZING_CURVED_SAGITTA_RATIO,
        (GRAZING_CURVE_REL_TOL * scale).max(TOLERANCE),
    )
}

type SampledGrazingEdge<C> = (C, Vec<(f64, Point3)>, Vec<Point2>, bool, f64);

/// Detects shallow curved-edge crossings between two coplanar faces that fall
/// inside the coarse polyline chord sagitta envelope, returning `true` when at
/// least one verified transverse crossing exists.
pub(super) fn has_grazing_crossing<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face_a: &Face<Point3, C, S>,
    face_b: &Face<Point3, C, S>,
    frame: &Frame,
    tol: f64,
) -> bool {
    let edges_a: Vec<SampledGrazingEdge<C>> = face_a
        .edge_iter()
        .map(|edge| {
            let curve = edge.curve();
            let pts = samples(&curve, tol);
            let flat = pts.iter().map(|(_, p)| frame.flat(*p)).collect();
            let (curved, div_tol) = is_curved_edge(&curve, frame);
            (curve, pts, flat, curved, div_tol)
        })
        .collect();
    let edges_b: Vec<SampledGrazingEdge<C>> = face_b
        .edge_iter()
        .map(|edge| {
            let curve = edge.curve();
            let pts = samples(&curve, tol);
            let flat = pts.iter().map(|(_, p)| frame.flat(*p)).collect();
            let (curved, div_tol) = is_curved_edge(&curve, frame);
            (curve, pts, flat, curved, div_tol)
        })
        .collect();
    let mut budget = ComputeBudget::new(
        GRAZING_SUBDIV_MAX_STEPS,
        GRAZING_SUBDIV_MAX_STEPS,
        GRAZING_SUBDIV_MAX_DEPTH,
        GRAZING_SUBDIV_MAX_BYTES,
    );
    let mut found = Vec::new();
    for (curve_a, pa, fa, curved_a, tol_a) in &edges_a {
        for (curve_b, pb, fb, curved_b, tol_b) in &edges_b {
            if !(*curved_a || *curved_b) {
                continue;
            }
            let near_band = GRAZING_NEAR_MULTIPLIER * (tol_a + tol_b) + tol;
            for (ka, sa) in fa.windows(2).enumerate() {
                for (kb, sb) in fb.windows(2).enumerate() {
                    if segment_to_segment_distance(sa[0], sa[1], sb[0], sb[1]) <= near_band {
                        found.clear();
                        collect_grazing_crossings(
                            curve_a,
                            curve_b,
                            frame,
                            (pa[ka].0, pa[ka + 1].0),
                            (pb[kb].0, pb[kb + 1].0),
                            tol,
                            &mut budget,
                            &mut found,
                        );
                        if !found.is_empty() {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

pub(super) fn split_points<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    edges0: &[Edge<Point3, C>],
    edges1: &[Edge<Point3, C>],
    pairs: &[(usize, usize)],
    faces0: &[Face<Point3, C, S>],
    faces1: &[Face<Point3, C, S>],
    tol: f64,
) -> (Splits, Splits) {
    let index_of = |edges: &[Edge<Point3, C>], edge: &Edge<Point3, C>| {
        edges.iter().position(|e| e.id() == edge.id())
    };
    let (mut splits0, mut splits1) = (Splits::default(), Splits::default());
    for &(i, j) in pairs {
        let plane = match plane_of(&faces0[i]) {
            Some(plane) => plane,
            None => continue,
        };
        let frame = Frame::new(plane);
        let own = |face: &Face<Point3, C, S>, edges: &[Edge<Point3, C>]| -> Vec<Sampled> {
            face.edge_iter()
                .filter_map(|edge| {
                    let index = index_of(edges, &edge)?;
                    let absolute = &edges[index];
                    let points = samples(&absolute.curve(), tol);
                    let flat = points.iter().map(|(_, p)| frame.flat(*p)).collect();
                    Some((index, points, flat))
                })
                .collect()
        };
        let a = own(&faces0[i], edges0);
        let b = own(&faces1[j], edges1);
        let mut grazing_budget = ComputeBudget::new(
            GRAZING_SUBDIV_MAX_STEPS,
            GRAZING_SUBDIV_MAX_STEPS,
            GRAZING_SUBDIV_MAX_DEPTH,
            GRAZING_SUBDIV_MAX_BYTES,
        );
        let mut grazing_hits = Vec::new();
        for (ia, pa, fa) in &a {
            let curve_a = edges0[*ia].curve();
            let (curved_a, div_tol_a) = is_curved_edge(&curve_a, &frame);
            for (ib, pb, fb) in &b {
                let curve_b = edges1[*ib].curve();
                let (curved_b, div_tol_b) = is_curved_edge(&curve_b, &frame);
                let near_band = GRAZING_NEAR_MULTIPLIER * (div_tol_a + div_tol_b) + tol;
                for (ka, sa) in fa.windows(2).enumerate() {
                    for (kb, sb) in fb.windows(2).enumerate() {
                        if let Some((s, t)) = crossing(sa[0], sa[1], sb[0], sb[1]) {
                            let u_seg = (pa[ka].0, pa[ka + 1].0);
                            let v_seg = (pb[kb].0, pb[kb + 1].0);
                            let u_guess = u_seg.0 + (u_seg.1 - u_seg.0) * s;
                            let v_guess = v_seg.0 + (v_seg.1 - v_seg.0) * t;
                            let raw_at = frame.lift(sa[0] + (sa[1] - sa[0]) * s);
                            // INVARIANT (WHY): Only widen `split_tol` to `1e-9`
                            // for verified transverse curve crossings. Widening
                            // `split_tol` on rejected coincident/tangent chords
                            // shatters shared curved cap arcs into micro-edges
                            // (breaking `tangent_sphere_cylinder_inclusion_exclusion`),
                            // while keeping `tol` alone drops exact circle-circle
                            // splits (breaking `acid-1/11` axial seam notch).
                            // Guarded by
                            // `hybrid_boolean_1a4::tangent_sphere_cylinder_inclusion_exclusion`
                            // and `stage2f_1b_boolean_seam::root_a_acid1_acid11_revolve_ring_seam_notch`.
                            let max_shift = sa[0].distance(sa[1]).max(sb[0].distance(sb[1]));
                            let (at, split_tol) = match refine_curve_crossing(
                                &curve_a, &curve_b, &frame, u_seg, v_seg, u_guess, v_guess, raw_at,
                                max_shift, tol,
                            ) {
                                Some(refined) => (refined, tol.max(GRAZING_REFINED_TOL_FLOOR)),
                                None => (raw_at, tol),
                            };
                            note_split(&mut splits0, *ia, &edges0[*ia], at, split_tol);
                            note_split(&mut splits1, *ib, &edges1[*ib], at, split_tol);
                        } else if (curved_a || curved_b)
                            && segment_to_segment_distance(sa[0], sa[1], sb[0], sb[1]) <= near_band
                        {
                            grazing_hits.clear();
                            collect_grazing_crossings(
                                &curve_a,
                                &curve_b,
                                &frame,
                                (pa[ka].0, pa[ka + 1].0),
                                (pb[kb].0, pb[kb + 1].0),
                                tol,
                                &mut grazing_budget,
                                &mut grazing_hits,
                            );
                            let split_tol = tol.max(GRAZING_REFINED_TOL_FLOOR);
                            for &at in &grazing_hits {
                                note_split(&mut splits0, *ia, &edges0[*ia], at, split_tol);
                                note_split(&mut splits1, *ib, &edges1[*ib], at, split_tol);
                            }
                        }
                    }
                }
            }
        }
        let corners = |edges: &[Edge<Point3, C>], list: &[Sampled]| -> Vec<Point3> {
            list.iter()
                .flat_map(|(index, _, _)| {
                    [
                        edges[*index].absolute_front().point(),
                        edges[*index].absolute_back().point(),
                    ]
                })
                .collect()
        };
        let corner_tol = (tol * 100.0).max(TOLERANCE * 10.0);
        for corner in corners(edges1, &b) {
            let flat = frame.flat(corner);
            for (ia, _, fa) in &a {
                if fa
                    .windows(2)
                    .any(|s| segment_distance(flat, s[0], s[1]) < corner_tol)
                {
                    note_split(&mut splits0, *ia, &edges0[*ia], corner, corner_tol);
                }
            }
        }
        for corner in corners(edges0, &a) {
            let flat = frame.flat(corner);
            for (ib, _, fb) in &b {
                if fb
                    .windows(2)
                    .any(|s| segment_distance(flat, s[0], s[1]) < corner_tol)
                {
                    note_split(&mut splits1, *ib, &edges1[*ib], corner, corner_tol);
                }
            }
        }
    }
    (splits0, splits1)
}

pub(super) fn apply_splits<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell: &Shell<Point3, C, S>,
    edges: &[Edge<Point3, C>],
    splits: &Splits,
) -> Shell<Point3, C, S> {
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
            let Some(t) = rest.search_nearest_parameter(point, None, 100) else {
                continue;
            };
            let (t0, t1) = rest.range_tuple();
            if t <= t0 || t >= t1 {
                continue;
            }
            let tail = rest.cut(t);
            let vertex = Vertex::new(point);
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
        return shell.clone();
    }
    shell
        .face_iter()
        .map(|face| {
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
            rebuilt
        })
        .collect()
}
