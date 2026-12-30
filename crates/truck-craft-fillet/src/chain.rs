use algo::curve::{presearch_closest_point, search_closest_parameter};
use std::iter::{once, repeat_n};
use truck_craft_geometry::prelude::*;
use truck_craft_geometry::spine::ComputeBudget;

use crate::HashSet;

use super::chamfer::ChamferSpec;
use super::error::FilletError;
use super::topology::*;
use super::types::*;

type Result<T> = std::result::Result<T, FilletError>;

const MITER_SPANS: usize = 32;
const MAX_MITER_SPANS: usize = 512;
// Cosine of ~1.0 deg: treats approximated G1 transitions between old fillet
// arcs and straight edges as smooth instead of falling into singular miters.
const SMOOTH_COSINE: f64 = 0.999_85;
const MEET_TOLERANCE: f64 = 1.0e-4;
const SURFACE_PROJ_STEPS: usize = 4;

fn failed(context: &'static str) -> FilletError {
    FilletError::GeometryFailed { context }
}

fn is_smooth(incoming: &Edge, outgoing: &Edge) -> bool {
    let incoming = incoming.oriented_curve();
    let outgoing = outgoing.oriented_curve();
    let end = incoming.der(incoming.range_tuple().1).normalize();
    let start = outgoing.der(outgoing.range_tuple().0).normalize();
    end.dot(start) > SMOOTH_COSINE
}

/// Returns `true` when the side-face `seam` meets `wire_edge` obliquely rather
/// than orthogonally at `wire_edge.front()`.
// INVARIANT (WHY): On curved shared faces (e.g. a sphere dome meeting vertical
// walls and vertical fillets), the spine meets the vertical G1 seam obliquely,
// so the rolling ball centered in the spine normal plane at `corner` contacts
// the side face offset along the spine rather than on `seam`. Extending the
// adjacent blend surfaces and trimming them where their side contact rails
// actually cross `seam` yields the exact shared rolling-ball arc. Guarded by
// `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
fn is_oblique_seam(wire_edge: &Edge, seam: &Edge) -> bool {
    let corner = wire_edge.front();
    let w_curve = wire_edge.oriented_curve();
    let w_tan = w_curve.der(w_curve.range_tuple().0);
    let w_len = w_tan.magnitude();
    let s_curve = seam.oriented_curve();
    let (s0, s1) = s_curve.range_tuple();
    let s_t = if seam.front() == corner { s0 } else { s1 };
    let s_tan = s_curve.der(s_t);
    let s_len = s_tan.magnitude();
    if !(w_len.is_finite() && s_len.is_finite() && w_len > TOLERANCE && s_len > TOLERANCE) {
        return false;
    }
    (w_tan / w_len).dot(s_tan / s_len).abs() > 1.0e-3
}

struct Junction {
    shared: Vertex,
    side: Vertex,
    edge: Edge,
    incoming: (f64, f64),
    outgoing: (f64, f64),
}

fn closest_within<C0, C1>(curve0: &C0, curve1: &C1, tol: f64) -> Option<(f64, f64)>
where
    C0: ParametricCurve3D + BoundedCurve,
    C1: ParametricCurve3D + BoundedCurve,
{
    let hint = presearch_closest_point(
        curve0,
        curve1,
        (curve0.range_tuple(), curve1.range_tuple()),
        50,
    );
    let (t0, t1) = search_closest_parameter(curve0, curve1, hint, 100)?;
    (curve0.subs(t0).distance(curve1.subs(t1)) < tol).then_some((t0, t1))
}

fn closest<C0, C1>(curve0: &C0, curve1: &C1) -> Option<(f64, f64)>
where
    C0: ParametricCurve3D + BoundedCurve,
    C1: ParametricCurve3D + BoundedCurve,
{
    closest_within(curve0, curve1, MEET_TOLERANCE)
}

fn signed_distance(
    point: Point3,
    surface: &NurbsSurface<Vector4>,
    hint: &mut Option<(f64, f64)>,
) -> Option<f64> {
    let (u, v) = surface.search_nearest_parameter(point, *hint, 100)?;
    *hint = Some((u, v));
    Some((point - surface.subs(u, v)).dot(surface.normal(u, v)))
}

fn meet_along_row(
    surface: &NurbsSurface<Vector4>,
    u: f64,
    guess: f64,
    step_scale: f64,
    other: &NurbsSurface<Vector4>,
    hint: &mut Option<(f64, f64)>,
) -> Option<f64> {
    let (_, (v_low, v_high)) = surface.range_tuple();
    let v_span = (v_high - v_low).abs().max(1.0e-12);
    // INVARIANT (WHY): A fixed `1e-3 * v_span` secant step jumps ~1000x outside
    // a micro-chamfer strip (`d = 2e-5` on `L = 20`), clamping `other`'s nearest
    // point and breaking convergence. Scaling the initial step to `step_scale`
    // (derived from `|a1 - a0|`) keeps the secant bracket inside the chamfer
    // strip at every radius and model scale. Guarded by
    // `stage3a_fillet_acid::chained_fillet_then_micro_chamfer`.
    let dv = step_scale.clamp(1.0e-7 * v_span, 1.0e-3 * v_span);
    let mut f = |v: f64| signed_distance(surface.subs(u, v), other, hint);
    let (mut v0, mut v1) = (guess, guess + dv);
    let (mut f0, mut f1) = (f(v0)?, f(v1)?);
    let mut budget = ComputeBudget::new(1, 64, 1, 0);
    while budget.charge_step().is_ok() {
        if f1.abs() < TOLERANCE * 1.0e-3 {
            return Some(v1);
        }
        let slope = f1 - f0;
        if slope.abs() < f64::MIN_POSITIVE {
            return None;
        }
        let v2 = v1 - f1 * (v1 - v0) / slope;
        (v0, f0, v1) = (v1, f1, v2);
        f1 = f(v1)?;
    }
    (f1.abs() < TOLERANCE).then_some(v1)
}

fn interpolate(points: Vec<Point3>) -> Option<NurbsCurve<Vector4>> {
    let count = points.len();
    let degree = 3.min(count - 1);
    let lengths: Vec<f64> = points.windows(2).map(|w| w[0].distance(w[1])).collect();
    let total: f64 = lengths.iter().sum();
    let parameters: Vec<f64> = once(0.0)
        .chain(lengths.iter().scan(0.0, |run, length| {
            *run += length / total;
            Some(*run)
        }))
        .collect();
    let knots: Vec<f64> = repeat_n(0.0, degree + 1)
        .chain(
            (1..count - degree)
                .map(|j| parameters[j..j + degree].iter().sum::<f64>() / degree as f64),
        )
        .chain(repeat_n(1.0, degree + 1))
        .collect();
    let parameter_points: Vec<(f64, Point3)> = parameters.into_iter().zip(points).collect();
    BsplineCurve::try_interpolate(KnotVector::from(knots), parameter_points)
        .ok()
        .map(NurbsCurve::from)
}

/// Interpolates a junction curve until it is contained in both supporting
/// surfaces within the kernel tolerance, doubling the sample count when the
/// cubic fit leaves the surfaces. Legacy surfaces whose endpoints already miss
/// containment keep their historical single fit; capped refinements also return
/// the last fit rather than introducing a new refusal for those cases.
fn point_on_surface(surface: &NurbsSurface<Vector4>, point: Point3) -> bool {
    surface
        .search_parameter(point, None, 50)
        .is_some_and(|(u, v)| surface.subs(u, v).near(&point))
}

fn fit_junction_curve(
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    shared_point: Point3,
    side_point: Point3,
    mut sample: impl FnMut(f64, &mut Option<(f64, f64)>) -> Option<Point3>,
) -> Option<NurbsCurve<Vector4>> {
    let endpoints_on_surfaces = [
        point_on_surface(surface0, shared_point),
        point_on_surface(surface1, shared_point),
        point_on_surface(surface0, side_point),
        point_on_surface(surface1, side_point),
    ]
    .into_iter()
    .all(|on_surface| on_surface);
    let mut spans = MITER_SPANS;
    let mut budget = ComputeBudget::new(1, 8, 1, 0);
    loop {
        let mut hint = None;
        let mut hint0 = None;
        let mut hint1 = None;
        let interior = (1..spans)
            .map(|j| {
                let mut pt = sample(j as f64 / spans as f64, &mut hint)?;
                for _ in 0..SURFACE_PROJ_STEPS {
                    if let Some((u0, v0)) = surface0.search_nearest_parameter(pt, hint0, 24) {
                        pt = surface0.subs(u0, v0);
                        hint0 = Some((u0, v0));
                    }
                    if let Some((u1, v1)) = surface1.search_nearest_parameter(pt, hint1, 24) {
                        pt = surface1.subs(u1, v1);
                        hint1 = Some((u1, v1));
                    }
                }
                Some(pt)
            })
            .collect::<Option<Vec<_>>>()?;
        let points = once(shared_point)
            .chain(interior)
            .chain(once(side_point))
            .collect();
        let curve = interpolate(points)?;
        // INVARIANT (WHY): A sparse sampled containment check can accept a
        // cubic whose inter-sample deviation exceeds kernel tolerance at large
        // scales. Refining until exact `IncludeCurve` containment (or the cap)
        // keeps every junction edge geometrically consistent on both carriers.
        // Guarded by `tests::profile::ridge_semi_cube`,
        // `stage2g_2b_fillet_chamfer_roots::chained_fillet_consistency_matrix`,
        // and `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
        let conforms = surface0.include(&curve) && surface1.include(&curve);
        if !endpoints_on_surfaces
            || conforms
            || spans >= MAX_MITER_SPANS
            || budget.charge_step().is_err()
        {
            return Some(curve);
        }
        spans *= 2;
    }
}

fn trim(mut curve: NurbsCurve<Vector4>, t0: f64, t1: f64) -> NurbsCurve<Vector4> {
    let (low, high) = curve.range_tuple();
    let span = (high - low).abs().max(1.0e-12);
    let param_eps = 1.0e-12 * span;
    if t1 < high - param_eps {
        let p_end = curve.subs(t1);
        let (left, _) = cut_nurbs_exact_at_vertex(curve, t1, p_end);
        curve = left;
        let (new_low, new_high) = curve.range_tuple();
        let remapped_t0 = new_low + (t0 - low) / (t1 - low).max(param_eps) * (new_high - new_low);
        if remapped_t0 > new_low + 1.0e-12 * (new_high - new_low) {
            let p_start = curve.subs(remapped_t0);
            let (_, right) = cut_nurbs_exact_at_vertex(curve, remapped_t0, p_start);
            curve = right;
        }
    } else if t0 > low + param_eps {
        let p_start = curve.subs(t0);
        let (_, right) = cut_nurbs_exact_at_vertex(curve, t0, p_start);
        curve = right;
    }
    curve
}

fn seam_at(side_face: &Face, wire_edge: &Edge) -> Result<Edge> {
    let corner = wire_edge.front();
    side_face
        .edge_iter()
        .find(|edge| !edge.is_same(wire_edge) && (edge.front() == corner || edge.back() == corner))
        .ok_or(failed("seam edge at chain junction"))
}

fn cut_seam(
    seam: &Edge,
    corner: &Vertex,
    point: Point3,
    replacements: &mut EdgeReplacements,
) -> Result<Vertex> {
    let current = replacements.current(seam);
    let curve = current.oriented_curve();
    let t = curve
        .search_nearest_parameter(point, None, 100)
        .ok_or(failed("project contact point onto seam"))?;
    let vertex = Vertex::new(curve.subs(t));
    let (head, tail) = current
        .not_strictly_cut(&vertex)
        .ok_or(failed("cut seam edge at contact point"))?;
    replacements.insert(
        seam,
        if current.front() == corner {
            tail
        } else {
            head
        },
    );
    Ok(vertex)
}

fn snap_surface_corner(
    surface: &mut NurbsSurface<Vector4>,
    row: usize,
    col: usize,
    target: Point3,
) {
    let cp = surface.control_point_mut(row, col);
    let w = cp.w;
    *cp = Vector4::new(target.x * w, target.y * w, target.z * w, w);
}

fn smooth_junction(
    incoming: &mut NurbsSurface<Vector4>,
    outgoing: &mut NurbsSurface<Vector4>,
    shared_surface: &NurbsSurface<Vector4>,
    seam: &Edge,
    corner: &Vertex,
    replacements: &mut EdgeReplacements,
) -> Result<Junction> {
    let last_row = outgoing.control_points().len() - 1;
    let inc_last_col = incoming.control_points()[0].len() - 1;
    let (_, (_, incoming_end)) = incoming.range_tuple();
    let (_, (outgoing_start, _)) = outgoing.range_tuple();
    let raw_shared_pt = outgoing.curve_v(0).front();
    let shared_pt = shared_surface
        .search_nearest_parameter(raw_shared_pt, None, 50)
        .map(|(u, v)| shared_surface.subs(u, v))
        .filter(|p| p.distance(raw_shared_pt) <= MEET_TOLERANCE)
        .unwrap_or(raw_shared_pt);
    let shared = Vertex::new(shared_pt);
    let raw_side_pt = outgoing.curve_v(last_row).front();
    let side = cut_seam(seam, corner, raw_side_pt, replacements)?;
    // INVARIANT (WHY): At a G1 transition between an old fillet arc and a
    // straight edge, projecting the contact rail onto the seam can shift the
    // side vertex by more than `TOLERANCE`. Welding the shared seam column of
    // both adjacent blend surfaces to the exact cut vertex guarantees
    // `consistent_edge` and `is_geometric_consistent()` hold without gaps.
    // Guarded by `stage3a_fillet_acid::chained_fillet_then_micro_chamfer` and
    // `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
    let seam_len = approximate_edge_length(seam, 4);
    if side.point().distance(raw_side_pt) > MEET_TOLERANCE.max(1.0e-3 * seam_len) {
        return Err(failed("smooth junction contact misses seam"));
    }
    snap_surface_corner(incoming, 0, inc_last_col, shared.point());
    snap_surface_corner(outgoing, 0, 0, shared.point());
    snap_surface_corner(incoming, last_row, inc_last_col, side.point());
    snap_surface_corner(outgoing, last_row, 0, side.point());
    let edge = consistent_edge(&shared, &side, outgoing.curve_u(0).into())
        .ok_or_else(|| failed("smooth junction edge endpoints"))?;
    Ok(Junction {
        shared,
        side,
        edge,
        incoming: (incoming_end, incoming_end),
        outgoing: (outgoing_start, outgoing_start),
    })
}

fn miter_junction(
    incoming: &NurbsSurface<Vector4>,
    outgoing: &NurbsSurface<Vector4>,
    seam: &Edge,
    corner: &Vertex,
    replacements: &mut EdgeReplacements,
) -> Result<Junction> {
    let last_row = incoming.control_points().len() - 1;
    let not_meeting = || failed("fillets do not meet at corner");
    let (a0, b0) = closest(&incoming.curve_v(0), &outgoing.curve_v(0)).ok_or_else(not_meeting)?;
    let seam_curve = seam.oriented_curve();
    let (a1, seam_a) = closest(&incoming.curve_v(last_row), &seam_curve).ok_or_else(not_meeting)?;
    let (b1, seam_b) = closest(&outgoing.curve_v(last_row), &seam_curve).ok_or_else(not_meeting)?;

    let shared_point = incoming
        .curve_v(0)
        .subs(a0)
        .midpoint(outgoing.curve_v(0).subs(b0));
    let side_point = seam_curve.subs(seam_a).midpoint(seam_curve.subs(seam_b));
    let shared = Vertex::new(shared_point);
    let side = cut_seam(seam, corner, side_point, replacements)?;

    let ((u_low, u_high), (v_low, v_high)) = incoming.range_tuple();
    let v_span = (v_high - v_low).abs().max(1.0e-12);
    let strip_len = incoming
        .curve_v(0)
        .front()
        .distance(incoming.curve_v(0).back())
        .max(TOLERANCE);
    let width_ratio = shared_point.distance(side.point()) / strip_len;
    let step_scale = if (a1 - a0).abs() > 1.0e-12 * v_span {
        (a1 - a0).abs() * 0.25
    } else {
        (width_ratio * 0.25).min(1.0e-3) * v_span
    };
    let curve = fit_junction_curve(incoming, outgoing, shared_point, side.point(), |s, hint| {
        let u = u_low + (u_high - u_low) * s;
        let guess = a0 + (a1 - a0) * s;
        meet_along_row(incoming, u, guess, step_scale, outgoing, hint).map(|v| incoming.subs(u, v))
    })
    .ok_or_else(not_meeting)?;
    let edge = consistent_edge(&shared, &side, curve.into())
        .ok_or_else(|| failed("miter junction edge endpoints"))?;
    Ok(Junction {
        shared,
        side,
        edge,
        incoming: (a0, a1),
        outgoing: (b0, b1),
    })
}

fn average_seam(previous: &mut NurbsSurface<Vector4>, next: &mut NurbsSurface<Vector4>) {
    (0..next.control_points().len()).for_each(|j| {
        let len = previous.control_points()[j].len();
        let p = *previous.control_point(j, len - 1);
        let q = *next.control_point(j, 0);
        let c = (p + q) / 2.0;
        *previous.control_point_mut(j, len - 1) = c;
        *next.control_point_mut(j, 0) = c;
    });
}

fn end_junction(
    surface: &NurbsSurface<Vector4>,
    shared_neighbor: &Edge,
    side_neighbor: &Edge,
    corner: &Vertex,
    end_surface: &NurbsSurface<Vector4>,
    cuts: &mut EdgeReplacements,
) -> Result<Junction> {
    let last_row = surface.control_points().len() - 1;
    let not_meeting = || failed("fillet does not reach the end face");
    let (t0, _) =
        closest(&surface.curve_v(0), &shared_neighbor.oriented_curve()).ok_or_else(not_meeting)?;
    let (t1, _) = closest(&surface.curve_v(last_row), &side_neighbor.oriented_curve())
        .ok_or_else(not_meeting)?;
    let shared = cut_seam(shared_neighbor, corner, surface.curve_v(0).subs(t0), cuts)?;
    let side = cut_seam(
        side_neighbor,
        corner,
        surface.curve_v(last_row).subs(t1),
        cuts,
    )?;

    let ((u_low, u_high), (v_low, v_high)) = surface.range_tuple();
    let v_span = (v_high - v_low).abs().max(1.0e-12);
    let strip_len = surface
        .curve_v(0)
        .front()
        .distance(surface.curve_v(0).back())
        .max(TOLERANCE);
    let width_ratio = shared.point().distance(side.point()) / strip_len;
    let step_scale = if (t1 - t0).abs() > 1.0e-12 * v_span {
        (t1 - t0).abs() * 0.25
    } else {
        (width_ratio * 0.25).min(1.0e-3) * v_span
    };
    let curve = fit_junction_curve(
        surface,
        end_surface,
        shared.point(),
        side.point(),
        |s, hint| {
            let u = u_low + (u_high - u_low) * s;
            let guess = t0 + (t1 - t0) * s;
            meet_along_row(surface, u, guess, step_scale, end_surface, hint)
                .map(|v| surface.subs(u, v))
        },
    )
    .ok_or_else(not_meeting)?;
    let edge = consistent_edge(&shared, &side, curve.into())
        .ok_or_else(|| failed("end junction edge endpoints"))?;
    Ok(Junction {
        shared,
        side,
        edge,
        incoming: (t0, t1),
        outgoing: (t0, t1),
    })
}

fn face_index_with_edge(shell: &Shell, edge: &Edge, excluded: usize) -> Option<usize> {
    shell
        .face_iter()
        .enumerate()
        .find(|(index, face)| *index != excluded && face.edge_iter().any(|e| e.is_same(edge)))
        .map(|(index, _)| index)
}

fn free_end_junction(
    surface: &NurbsSurface<Vector4>,
    at_start: bool,
    end: &ChainEnd,
    cuts: &mut EdgeReplacements,
) -> Result<Junction> {
    let ((u_low, u_high), (v_low, v_high)) = surface.range_tuple();
    let v = if at_start { v_low } else { v_high };
    let column = if at_start {
        0
    } else {
        surface.control_points()[0].len() - 1
    };
    let shared = cut_seam(
        &end.shared_neighbor,
        &end.corner,
        surface.subs(u_low, v),
        cuts,
    )?;
    let side = cut_seam(
        &end.side_neighbor,
        &end.corner,
        surface.subs(u_high, v),
        cuts,
    )?;
    let edge = consistent_edge(&shared, &side, surface.curve_u(column).into())
        .ok_or_else(|| failed("free end junction edge endpoints"))?;
    Ok(Junction {
        shared,
        side,
        edge,
        incoming: (v, v),
        outgoing: (v, v),
    })
}

struct ChainEnd {
    corner: Vertex,
    shared_neighbor: Edge,
    side_neighbor: Edge,
    end_face: Option<usize>,
}

fn chain_end(
    shell: &Shell,
    wire_edge: &Edge,
    at_start: bool,
    shared_face: usize,
    side_face: usize,
) -> Result<ChainEnd> {
    let corner = if at_start {
        wire_edge.front()
    } else {
        wire_edge.back()
    }
    .clone();
    let (front, back) = find_adjacent_edge(&shell[shared_face], wire_edge.id())
        .ok_or(failed("neighbor edge on shared face"))?;
    let shared_neighbor = if at_start { front } else { back };
    let side_neighbor = shell[side_face]
        .edge_iter()
        .find(|edge| {
            !edge.is_same(wire_edge) && (edge.front() == &corner || edge.back() == &corner)
        })
        .ok_or(failed("neighbor edge on side face"))?;
    let end_face = face_index_with_edge(shell, &shared_neighbor, shared_face);
    Ok(ChainEnd {
        corner,
        shared_neighbor,
        side_neighbor,
        end_face,
    })
}

fn insert_between(face: &Face, edge: &Edge) -> Option<Face> {
    let (a, b) = (edge.front(), edge.back());
    let mut boundaries = face.absolute_boundaries().clone();
    let inserted = boundaries.iter_mut().any(|boundary| {
        let len = boundary.len();
        (0..len)
            .find_map(|i| {
                let (current, following) = (&boundary[i], &boundary[(i + 1) % len]);
                if current.back() == b && following.front() == a {
                    Some((i + 1, edge.inverse()))
                } else if current.back() == a && following.front() == b {
                    Some((i + 1, edge.clone()))
                } else {
                    None
                }
            })
            .map(|(position, oriented)| boundary.insert(position, oriented))
            .is_some()
    });
    inserted.then(|| {
        let mut new_face = Face::new_unchecked(boundaries, face.surface());
        if !face.orientation() {
            new_face.invert();
        }
        new_face
    })
}

/// Blends every edge of `chain` into `shell`, closing the corners where they meet.
pub(super) fn fillet_chain<R: Fn(f64) -> f64>(
    shell: &mut Shell,
    chain: &Chain<'_, R>,
    closed: bool,
) -> Result<()> {
    let (wire, shared_face_index, adjacent_faces) =
        (chain.wire, chain.shared_face_index, chain.adjacent_faces);
    let n = wire.len();
    let shared_face = shared_face_index.face_index;
    let previous = |k: usize| (k + n - 1) % n;
    let interior = |k: usize| closed || (k > 0 && k < n);
    let smooth: Vec<bool> = (0..=n)
        .map(|k| interior(k) && is_smooth(&wire[previous(k % n)], &wire[k % n]))
        .collect();
    let oblique: Vec<bool> = (0..=n)
        .map(|k| {
            let k_mod = k % n;
            smooth[k]
                && seam_at(&shell[adjacent_faces[k_mod].face_index], &wire[k_mod])
                    .is_ok_and(|seam| is_oblique_seam(&wire[k_mod], &seam))
        })
        .collect();
    let ends: Vec<ChainEnd> = match closed {
        true => Vec::new(),
        false => vec![
            chain_end(
                shell,
                &wire[0],
                true,
                shared_face,
                adjacent_faces[0].face_index,
            )?,
            chain_end(
                shell,
                &wire[n - 1],
                false,
                shared_face,
                adjacent_faces[n - 1].face_index,
            )?,
        ],
    };
    let free_end = |k: usize| match (closed, k) {
        (false, 0) => ends[0].end_face.is_none(),
        (false, k) if k == n => ends[1].end_face.is_none(),
        _ => false,
    };
    let extensions: Vec<(bool, bool)> = (0..n)
        .map(|k| {
            (
                (!smooth[k] || oblique[k]) && !free_end(k),
                (!smooth[k + 1] || oblique[k + 1]) && !free_end(k + 1),
            )
        })
        .collect();
    let surfaces = fillet_surfaces_with_extensions(shell, chain, &extensions)
        .ok_or(FilletError::FilletSurfaceComputationFailed)?;
    apply_chain_surfaces(
        shell,
        wire,
        shared_face_index,
        adjacent_faces,
        surfaces,
        &smooth,
        &oblique,
        &ends,
        closed,
    )
}

/// Chamfers every edge of a contiguous wire `wire` sharing `shared_face_index`
/// using exact ruled chamfer surfaces and smooth/miter corner closures.
pub(super) fn chamfer_wire_chain(
    shell: &mut Shell,
    wire: &Wire,
    spec: ChamferSpec,
    division: usize,
) -> Result<()> {
    if !wire.is_continuous() {
        return Err(FilletError::DiscontinuousWire);
    }
    let closed = wire.is_closed();
    let shared_face_index =
        find_shared_face_with_front_edge(shell, wire).ok_or(FilletError::SharedFaceNotFound)?;
    let adjacent_faces = enumerate_adjacent_faces(shell, wire, shared_face_index)
        .ok_or(FilletError::AdjacentFacesNotFound)?;

    let n = wire.len();
    let shared_face = shared_face_index.face_index;
    let previous = |k: usize| (k + n - 1) % n;
    let interior = |k: usize| closed || (k > 0 && k < n);
    let smooth: Vec<bool> = (0..=n)
        .map(|k| interior(k) && is_smooth(&wire[previous(k % n)], &wire[k % n]))
        .collect();
    let oblique: Vec<bool> = (0..=n)
        .map(|k| {
            let k_mod = k % n;
            smooth[k]
                && seam_at(&shell[adjacent_faces[k_mod].face_index], &wire[k_mod])
                    .is_ok_and(|seam| is_oblique_seam(&wire[k_mod], &seam))
        })
        .collect();
    let ends: Vec<ChainEnd> = match closed {
        true => Vec::new(),
        false => vec![
            chain_end(
                shell,
                &wire[0],
                true,
                shared_face,
                adjacent_faces[0].face_index,
            )?,
            chain_end(
                shell,
                &wire[n - 1],
                false,
                shared_face,
                adjacent_faces[n - 1].face_index,
            )?,
        ],
    };
    let free_end = |k: usize| match (closed, k) {
        (false, 0) => ends[0].end_face.is_none(),
        (false, k) if k == n => ends[1].end_face.is_none(),
        _ => false,
    };
    let extensions: Vec<(bool, bool)> = (0..n)
        .map(|k| {
            (
                (!smooth[k] || oblique[k]) && !free_end(k),
                (!smooth[k + 1] || oblique[k + 1]) && !free_end(k + 1),
            )
        })
        .collect();

    let surfaces = chamfer_surfaces_with_extensions(
        shell,
        wire,
        shared_face_index,
        &adjacent_faces,
        spec,
        division,
        &extensions,
    )
    .ok_or(FilletError::FilletSurfaceComputationFailed)?;
    apply_chain_surfaces(
        shell,
        wire,
        shared_face_index,
        &adjacent_faces,
        surfaces,
        &smooth,
        &oblique,
        &ends,
        closed,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_chain_surfaces(
    shell: &mut Shell,
    wire: &Wire,
    shared_face_index: FaceBoundaryEdgeIndex,
    adjacent_faces: &[FaceBoundaryEdgeIndex],
    mut surfaces: Vec<NurbsSurface<Vector4>>,
    smooth: &[bool],
    oblique: &[bool],
    ends: &[ChainEnd],
    closed: bool,
) -> Result<()> {
    let n = wire.len();
    let shared_face = shared_face_index.face_index;
    let shared_surf = shell[shared_face].oriented_surface();
    let previous = |k: usize| (k + n - 1) % n;
    let interior = |k: usize| closed || (k > 0 && k < n);

    // Trim extended surfaces at oblique G1 seams via exact `cut_v` so both
    // adjacent blend surfaces terminate on the exact shared rolling-ball arc
    // and can be welded identically by `average_seam`.
    // INVARIANT (WHY): Trimming both extended blend surfaces at their seam
    // crossing parameters `(a1, b1)` via `NurbsSurface::cut_v` and welding
    // their shared `u`-column guarantees zero surface-to-surface gap along the
    // junction edge across all scales (`0.01x`..`100x`). Guarded by
    // `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
    let last_row = surfaces[0].control_points().len() - 1;
    let mut v_start_cuts: Vec<Option<f64>> = vec![None; n];
    let mut v_end_cuts: Vec<Option<f64>> = vec![None; n];
    for k in 0..n {
        if !(smooth[k] && oblique[k] && previous(k) != k) {
            continue;
        }
        let p = previous(k);
        let seam = seam_at(&shell[adjacent_faces[k].face_index], &wire[k])?;
        let seam_curve = seam.oriented_curve();
        let seam_len = approximate_edge_length(&seam, 4);
        let tol = MEET_TOLERANCE.max(1.0e-3 * seam_len);
        let not_meeting = || failed("oblique smooth fillets do not meet at seam");
        let (a1, seam_a) = closest_within(&surfaces[p].curve_v(last_row), &seam_curve, tol)
            .ok_or_else(not_meeting)?;
        let (b1, seam_b) = closest_within(&surfaces[k].curve_v(last_row), &seam_curve, tol)
            .ok_or_else(not_meeting)?;
        if seam_curve.subs(seam_a).distance(seam_curve.subs(seam_b)) > tol {
            return Err(not_meeting());
        }
        v_end_cuts[p] = Some(a1);
        v_start_cuts[k] = Some(b1);
    }
    for k in 0..n {
        let (_, (v_low, v_high)) = surfaces[k].range_tuple();
        let span = (v_high - v_low).abs().max(1.0e-12);
        let eps = 1.0e-9 * span;
        let t_start = v_start_cuts[k];
        let t_end = v_end_cuts[k];
        if let (Some(ts), Some(te)) = (t_start, t_end)
            && ts >= te - eps
        {
            return Err(failed("oblique smooth trim parameters inverted"));
        }
        let mut modified = false;
        if let Some(te) = t_end
            && te < v_high - eps
        {
            let _ = surfaces[k].cut_v(te);
            modified = true;
        }
        if let Some(ts) = t_start
            && ts > v_low + eps
        {
            surfaces[k] = surfaces[k].cut_v(ts);
            modified = true;
        }
        if modified {
            surfaces[k].knot_normalize();
        }
    }

    (0..n)
        .filter(|&k| smooth[k] && previous(k) != k)
        .for_each(|k| {
            let p = previous(k);
            let (low, high) = surfaces.split_at_mut(p.max(k));
            match p < k {
                true => average_seam(&mut low[p], &mut high[0]),
                false => average_seam(&mut high[0], &mut low[k]),
            }
        });

    let mut cuts = EdgeReplacements::default();
    let mut end_curves: Vec<(usize, Edge)> = Vec::new();
    let junction_count = if closed { n } else { n + 1 };
    let mut junctions: Vec<Junction> = Vec::with_capacity(junction_count);
    for k in 0..junction_count {
        if !interior(k) {
            let at_start = k == 0;
            let edge_index = if at_start { 0 } else { n - 1 };
            let end = &ends[if at_start { 0 } else { 1 }];
            let surface = &surfaces[edge_index];
            let junction = match end.end_face {
                None => free_end_junction(surface, at_start, end, &mut cuts)?,
                Some(end_face) => {
                    let junction = end_junction(
                        surface,
                        &end.shared_neighbor,
                        &end.side_neighbor,
                        &end.corner,
                        &shell[end_face].oriented_surface(),
                        &mut cuts,
                    )?;
                    end_curves.push((end_face, junction.edge.clone()));
                    junction
                }
            };
            junctions.push(junction);
            continue;
        }
        let k_mod = k % n;
        let seam = seam_at(&shell[adjacent_faces[k_mod].face_index], &wire[k_mod])?;
        let corner = wire[k_mod].front();
        let p = previous(k_mod);
        let junction = if smooth[k_mod] && p != k_mod {
            let (low, high) = surfaces.split_at_mut(p.max(k_mod));
            let (inc, out) = if p < k_mod {
                (&mut low[p], &mut high[0])
            } else {
                (&mut high[0], &mut low[k_mod])
            };
            smooth_junction(inc, out, &shared_surf, &seam, corner, &mut cuts)?
        } else {
            let (incoming, outgoing) = (&surfaces[p], &surfaces[k_mod]);
            miter_junction(incoming, outgoing, &seam, corner, &mut cuts)?
        };
        junctions.push(junction);
    }

    let following = |k: usize| (k + 1) % junction_count;
    // Detect pinched zero-length shared contact edges (e.g. equal-radius convex
    // corner arc where `R_loop == R_vertical` collapses the top contact arc to
    // a single tangency point) and merge their shared endpoints cleanly.
    let mut pinched = vec![false; n];
    if closed {
        for k in 0..n {
            let next_j = following(k);
            let shared_chord = junctions[k]
                .shared
                .point()
                .distance(junctions[next_j].shared.point());
            let side_chord = junctions[k]
                .side
                .point()
                .distance(junctions[next_j].side.point());
            if smooth[k]
                && smooth[next_j % n]
                && side_chord > TOLERANCE
                && shared_chord <= 1.0e-4 * side_chord.max(1.0)
            {
                let merged = Vertex::new(
                    junctions[k]
                        .shared
                        .point()
                        .midpoint(junctions[next_j].shared.point()),
                );
                for j_idx in [k, next_j] {
                    let mut c = match junctions[j_idx].edge.oriented_curve() {
                        Curve::NurbsCurve(nc) => nc,
                        _ => return Err(failed("pinched junction curve")),
                    };
                    snap_nurbs_curve_endpoints(&mut c, Some(merged.point()), None);
                    junctions[j_idx].shared = merged.clone();
                    junctions[j_idx].edge =
                        consistent_edge(&merged, &junctions[j_idx].side, c.into())
                            .ok_or_else(|| failed("pinched junction edge"))?;
                }
                pinched[k] = true;
            }
        }
    }

    let segment = |k: usize, row: usize, pick: fn(&(f64, f64)) -> f64| {
        let (start, end) = (&junctions[k], &junctions[following(k)]);
        trim(
            surfaces[k].curve_v(row),
            pick(&start.outgoing),
            pick(&end.incoming),
        )
    };

    let shared_edges: Vec<Option<Edge>> = (0..n)
        .map(|k| {
            if pinched[k] {
                return Ok(None);
            }
            let mut curve = segment(k, 0, |params| params.0);
            let start_pt = junctions[k].shared.point();
            let end_pt = junctions[following(k)].shared.point();
            let snap_tol = MEET_TOLERANCE.max(1.0e-4 * start_pt.distance(end_pt));
            if curve.front().distance(start_pt) <= snap_tol
                && curve.back().distance(end_pt) <= snap_tol
            {
                snap_nurbs_curve_endpoints(&mut curve, Some(start_pt), Some(end_pt));
            }
            consistent_edge(
                &junctions[k].shared,
                &junctions[following(k)].shared,
                curve.into(),
            )
            .map(Some)
            .ok_or_else(|| failed("shared edge endpoints"))
        })
        .collect::<Result<_>>()?;
    let side_edges: Vec<Edge> = (0..n)
        .map(|k| {
            let mut curve = segment(k, last_row, |params| params.1);
            let start_pt = junctions[k].side.point();
            let end_pt = junctions[following(k)].side.point();
            let snap_tol = MEET_TOLERANCE.max(1.0e-4 * start_pt.distance(end_pt));
            if curve.front().distance(start_pt) <= snap_tol
                && curve.back().distance(end_pt) <= snap_tol
            {
                snap_nurbs_curve_endpoints(&mut curve, Some(start_pt), Some(end_pt));
            }
            consistent_edge(
                &junctions[k].side,
                &junctions[following(k)].side,
                curve.into(),
            )
            .ok_or_else(|| failed("side edge endpoints"))
        })
        .collect::<Result<_>>()?;

    let mut shared_replacements = EdgeReplacements::default();
    let mut dropped_shared: HashSet<EdgeId> = HashSet::default();
    let mut side_replacements = EdgeReplacements::default();
    (0..n).for_each(|k| {
        if let Some(ref shared_edge) = shared_edges[k] {
            shared_replacements.insert(&wire[k], shared_edge.clone());
        } else {
            dropped_shared.insert(wire[k].id());
        }
        side_replacements.insert(&wire[k], side_edges[k].clone());
    });

    let fillet_faces: Vec<Face> = (0..n)
        .map(|k| {
            let mut surf = surfaces[k].clone();
            let ((u0, _u1), (v0, v1)) = surf.range_tuple();
            let vm = 0.5 * (v0 + v1);
            let p_c0 = surf.subs(u0, vm);
            let n_f0 = surf.normal(u0, vm);
            // INVARIANT (WHY): Each chained blend face must share the outward
            // normal orientation of `shared_face` along the `u = 0` contact
            // rail. If the rolling-ball surface was built on the opposite side,
            // swap surface axes and reverse the boundary cycle together so the
            // face normal matches the shared carrier without breaking opposite
            // half-edge parity. Guarded by tests::profile::ridge_semi_cube,
            // `stage2g_2b_fillet_chamfer_roots::chained_fillet_consistency_matrix`,
            // and `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
            let inverted = shared_surf
                .search_nearest_parameter(p_c0, None, 50)
                .is_some_and(|(su, sv)| n_f0.dot(shared_surf.normal(su, sv)) < 0.0);
            if inverted {
                surf.invert();
            }
            let boundary: Wire = match (inverted, shared_edges[k].as_ref()) {
                (false, Some(shared_edge)) => vec![
                    shared_edge.inverse(),
                    junctions[k].edge.clone(),
                    side_edges[k].clone(),
                    junctions[following(k)].edge.inverse(),
                ]
                .into(),
                (false, None) => vec![
                    junctions[k].edge.clone(),
                    side_edges[k].clone(),
                    junctions[following(k)].edge.inverse(),
                ]
                .into(),
                (true, Some(shared_edge)) => vec![
                    shared_edge.clone(),
                    junctions[following(k)].edge.clone(),
                    side_edges[k].inverse(),
                    junctions[k].edge.inverse(),
                ]
                .into(),
                (true, None) => vec![
                    junctions[following(k)].edge.clone(),
                    side_edges[k].inverse(),
                    junctions[k].edge.inverse(),
                ]
                .into(),
            };
            Face::new_unchecked(vec![boundary], surf)
        })
        .collect();

    let side_faces: HashSet<usize> = adjacent_faces
        .iter()
        .map(|index| index.face_index)
        .collect();
    (0..shell.len()).for_each(|face| {
        let mut updated = cuts.apply(&shell[face]);
        if face == shared_face {
            updated = shared_replacements.apply(&updated);
            if !dropped_shared.is_empty() {
                let boundaries: Vec<Wire> = updated
                    .absolute_boundaries()
                    .iter()
                    .map(|boundary| {
                        boundary
                            .iter()
                            .filter(|e| !dropped_shared.contains(&e.id()))
                            .cloned()
                            .collect::<Wire>()
                    })
                    .collect();
                let mut trimmed = Face::new_unchecked(boundaries, updated.surface());
                if !updated.orientation() {
                    trimmed.invert();
                }
                updated = trimmed;
            }
        } else if side_faces.contains(&face) {
            updated = side_replacements.apply(&updated);
        }
        shell[face] = updated;
    });
    end_curves.iter().try_for_each(|(face, edge)| {
        shell[*face] = insert_between(&shell[*face], edge).ok_or(failed("insert end curve"))?;
        Ok::<(), FilletError>(())
    })?;
    shell.extend(fillet_faces);
    Ok(())
}
