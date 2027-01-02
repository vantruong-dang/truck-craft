use algo::curve::search_closest_parameter;
use itertools::Itertools;
use std::collections::HashMap;
use truck_craft_geometry::prelude::*;
use truck_craft_geometry::spine::ComputeBudget;

use super::chamfer::ChamferSpec;
use super::geometry::*;
use super::params::FilletProfile;
use super::types::*;

const MAX_CHAIN_CURVED_DIVISIONS: usize = 64;
const MIN_CHAIN_CURVED_DIVISIONS: usize = 16;
const RAIL_MEET_REL_TOL: f64 = 1.0e-3;

/// Estimates the maximum physical O(h^4) Hermite interpolation error along the
/// rolling-ball rails (`contact0`, `contact1`, `transit`) via 4th finite
/// differences.
// INVARIANT (WHY): On curved carriers, `sampled_nurbs_include` passes even when
// a coarse `division` leaves > `TOLERANCE` tangential/arc error between two
// adjacent G1 blend surfaces (especially at large scales like `100x`). Driving
// refinement from the physical 4th-difference error keeps adjacent blend
// surfaces within `TOLERANCE` across all scales (`0.01x`..`100x`) without
// wasting subdivisions on small scales. Guarded by
// `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
fn max_relay_hermite_error(rs: &[RelaySphere]) -> f64 {
    if rs.len() < 5 {
        return 0.0;
    }
    let fourth_diff = |pts: &[Point3]| -> f64 {
        pts.windows(5)
            .map(|w| {
                let d4 = (w[0].to_vec() - 4.0 * w[1].to_vec() + 6.0 * w[2].to_vec()
                    - 4.0 * w[3].to_vec()
                    + w[4].to_vec())
                .magnitude();
                d4 / 32.0
            })
            .fold(0.0_f64, f64::max)
    };
    let c0: Vec<Point3> = rs.iter().map(|s| s.contact0.0).collect();
    let c1: Vec<Point3> = rs.iter().map(|s| s.contact1.0).collect();
    let tr: Vec<Point3> = rs.iter().map(|s| s.transit).collect();
    fourth_diff(&c0).max(fourth_diff(&c1)).max(fourth_diff(&tr))
}

pub(super) fn find_adjacent_edge(face: &Face, edge_id: EdgeId) -> Option<(Edge, Edge)> {
    face.boundary_iters()
        .into_iter()
        .flat_map(|boundary_iter| boundary_iter.circular_tuple_windows())
        .find(|(_, edge, _)| edge.id() == edge_id)
        .map(|(x, _, y)| (x, y))
}

#[allow(dead_code)]
pub(super) fn take_ori<T>(ori: bool, (a, b): (T, T)) -> T {
    match ori {
        true => a,
        false => b,
    }
}

/// Prints a sub-step failure diagnostic when `MT_FILLET_DEBUG` is set, so a
/// `GeometryFailed("cut face by bezier")` can be localized without a
/// debugger.
fn cut_debug(message: impl FnOnce() -> String) {
    if std::env::var_os("MT_FILLET_DEBUG").is_some() {
        eprintln!("debug cut_face_by_bezier: {}", message());
    }
}

pub(super) fn cut_face_by_bezier(
    face: &Face,
    mut bezier: NurbsCurve<Vector4>,
    filleted_edge_id: EdgeId,
) -> Option<(Face, Edge)> {
    let Some((front_edge, back_edge)) = find_adjacent_edge(face, filleted_edge_id) else {
        cut_debug(|| format!("adjacent edges not found for {filleted_edge_id:?}"));
        return None;
    };

    let snap_bezier_start = |curve: &mut NurbsCurve<Vector4>, target: Point3| {
        if let Some(first) = curve.control_points_mut().next() {
            let w = first.w;
            *first = Vector4::new(target.x * w, target.y * w, target.z * w, w);
        }
    };
    let snap_bezier_end = |curve: &mut NurbsCurve<Vector4>, target: Point3| {
        if let Some(last) = curve.control_points_mut().last() {
            let w = last.w;
            *last = Vector4::new(target.x * w, target.y * w, target.z * w, w);
        }
    };

    let new_front_edge = {
        let curve = front_edge.curve();
        let hint = algo::curve::presearch_closest_point(
            &bezier,
            &curve,
            (bezier.range_tuple(), curve.range_tuple()),
            10,
        );
        let Some((t0, t1)) = search_closest_parameter(&bezier, &curve, hint, 100) else {
            cut_debug(|| format!("front closest-parameter search failed (hint={hint:?})"));
            return None;
        };
        let p_bez = bezier.subs(t0);
        let p_cur = curve.subs(t1);
        let front_meet_tol = RAIL_MEET_REL_TOL * approximate_edge_length(&front_edge, 4).max(1.0);
        // INVARIANT (WHY): `search_closest_parameter` always returns a minimum
        // even when a flipped-side fillet contact curve misses `front_edge` by
        // millimeters. Rejecting gaps above the edge-scaled meeting threshold
        // and seating the vertex on `p_cur` prevents disconnected cuts and
        // inverted chained-fillet faces across all model scales. Guarded by
        // `stage2g_2b_fillet_chamfer_roots::chained_fillet_consistency_matrix`.
        if p_bez.distance(p_cur) > front_meet_tol {
            cut_debug(|| format!("front rail misses edge by {:.3e}", p_bez.distance(p_cur)));
            return None;
        }
        let v0 = Vertex::new(p_cur);
        bezier = bezier.cut(t0);
        if !p_bez.near(&p_cur) {
            snap_bezier_start(&mut bezier, p_cur);
        }
        let Some(cut) = front_edge.not_strictly_cut_with_parameter(&v0, t1) else {
            cut_debug(|| {
                let (b0, b1) = bezier.range_tuple();
                format!(
                    "front edge cut failed at t={t1} (edge range {:?}); \
                     t0={t0} rail=({:?})..({:?}) edge=({:?})..({:?})",
                    curve.range_tuple(),
                    bezier.subs(b0),
                    bezier.subs(b1),
                    front_edge.front().point(),
                    front_edge.back().point(),
                )
            });
            return None;
        };
        cut.0
    };

    let new_back_edge = {
        let curve = back_edge.curve();
        let hint = algo::curve::presearch_closest_point(
            &bezier,
            &curve,
            (bezier.range_tuple(), curve.range_tuple()),
            10,
        );
        let Some((t0, t1)) = search_closest_parameter(&bezier, &curve, hint, 100) else {
            cut_debug(|| {
                let (b0, b1) = bezier.range_tuple();
                format!(
                    "back closest-parameter search failed (hint={hint:?}); \
                     rail=({:?})..({:?}) edge=({:?})..({:?})",
                    bezier.subs(b0),
                    bezier.subs(b1),
                    back_edge.front().point(),
                    back_edge.back().point(),
                )
            });
            return None;
        };
        let p_bez = bezier.subs(t0);
        let p_cur = curve.subs(t1);
        let back_meet_tol = RAIL_MEET_REL_TOL * approximate_edge_length(&back_edge, 4).max(1.0);
        if p_bez.distance(p_cur) > back_meet_tol {
            cut_debug(|| format!("back rail misses edge by {:.3e}", p_bez.distance(p_cur)));
            return None;
        }
        let v1 = Vertex::new(p_cur);
        bezier.cut(t0);
        if !p_bez.near(&p_cur) {
            snap_bezier_end(&mut bezier, p_cur);
        }
        let Some(cut) = back_edge.not_strictly_cut_with_parameter(&v1, t1) else {
            cut_debug(|| {
                format!(
                    "back edge cut failed at t={t1} (edge range {:?})",
                    curve.range_tuple()
                )
            });
            return None;
        };
        cut.1
    };

    let fillet_edge = consistent_edge(new_front_edge.back(), new_back_edge.front(), bezier.into())?;
    let new_boundaries = face
        .absolute_boundaries()
        .iter()
        .cloned()
        .map(|mut boundary| {
            let fillet_pos = boundary.iter().position(|e| e.id() == filleted_edge_id);
            if let Some(fpos) = fillet_pos {
                let front_pos = boundary.iter().position(|e| e.is_same(&front_edge));
                let back_pos = boundary.iter().position(|e| e.is_same(&back_edge));
                if let (Some(fp), Some(bp)) = (front_pos, back_pos) {
                    if face.orientation() {
                        boundary[fp] = new_front_edge.clone();
                        boundary[fpos] = fillet_edge.clone();
                        boundary[bp] = new_back_edge.clone();
                    } else {
                        boundary[fp] = new_front_edge.inverse();
                        boundary[fpos] = fillet_edge.inverse();
                        boundary[bp] = new_back_edge.inverse();
                    }
                }
            }
            boundary
        })
        .collect::<Vec<_>>();
    let mut new_face = match Face::try_new(new_boundaries, face.surface()) {
        Ok(new_face) => new_face,
        Err(error) => {
            cut_debug(|| format!("rebuilt boundary rejected: {error}"));
            return None;
        }
    };
    if !face.orientation() {
        new_face.invert();
    }
    Some((new_face, fillet_edge))
}

pub(super) fn create_pcurve_edge(
    (v0, hint0): (&Vertex, (f64, f64)),
    (v1, hint1): (&Vertex, (f64, f64)),
    fillet_surface: &NurbsSurface<Vector4>,
) -> Option<Edge> {
    let uv0 = fillet_surface.search_parameter(v0.point(), hint0, 100)?;
    let uv1 = fillet_surface.search_parameter(v1.point(), hint1, 100)?;
    let curve = ParameterCurve::new(Line(uv0.into(), uv1.into()), fillet_surface.clone());
    consistent_edge(v0, v1, curve.into())
}

pub(super) fn create_new_side(
    side: &Face,
    fillet_edge: &Edge,
    corner_vertex_id: VertexId,
    left_face_front_edge: &Edge,
    right_face_back_edge: &Edge,
) -> Option<Face> {
    let (boundary_idx, edge_idx) = side.boundary_iters().into_iter().enumerate().find_map(
        |(boundary_idx, boundary_iter)| {
            boundary_iter
                .enumerate()
                .find(|(_, edge)| edge.back().id() == corner_vertex_id)
                .map(move |(edge_idx, _)| (boundary_idx, edge_idx))
        },
    )?;
    let new_boundaries = side
        .absolute_boundaries()
        .iter()
        .enumerate()
        .map(|(idx, boundary)| {
            let mut new_boundary = boundary.clone();
            if idx == boundary_idx {
                let len = new_boundary.len();
                if side.orientation() {
                    new_boundary[edge_idx] = right_face_back_edge.inverse();
                    new_boundary[(edge_idx + 1) % len] = left_face_front_edge.inverse();
                    new_boundary.insert(edge_idx + 1, fillet_edge.inverse());
                } else {
                    new_boundary[len - edge_idx - 1] = right_face_back_edge.clone();
                    new_boundary[(2 * len - edge_idx - 2) % len] = left_face_front_edge.clone();
                    new_boundary.insert(len - edge_idx - 1, fillet_edge.clone());
                }
            }
            new_boundary
        })
        .collect();
    let side_surface = Box::new(side.oriented_surface());
    let Curve::ParameterCurve(fillet_curve) = fillet_edge.curve() else {
        return None;
    };
    let fillet_surface = Box::new(fillet_curve.surface().clone());
    let new_curve = IntersectionCurve::new(side_surface, fillet_surface, fillet_curve);
    fillet_edge.set_curve(new_curve.into());
    let mut new_face = Face::try_new(new_boundaries, side.surface()).ok()?;
    if !side.orientation() {
        new_face.invert();
    }
    Some(new_face)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct FaceBoundaryEdgeIndex {
    pub(super) face_index: usize,
}

impl From<(usize, usize, usize)> for FaceBoundaryEdgeIndex {
    fn from((face_index, _, _): (usize, usize, usize)) -> Self {
        Self { face_index }
    }
}

pub(super) fn find_shared_face_with_front_edge(
    shell: &Shell,
    wire: &Wire,
) -> Option<FaceBoundaryEdgeIndex> {
    shell.iter().enumerate().find_map(|(face_idx, face)| {
        let mut boundary_iter = face.boundary_iters().into_iter().enumerate();
        boundary_iter.find_map(|(boundary_idx, boundary_iter)| {
            let mut edge_iter = boundary_iter.circular_tuple_windows().enumerate();
            edge_iter.find_map(|(edge_idx, (edge0, edge1))| {
                match edge0.is_same(&wire[0]) && edge1.is_same(&wire[1]) {
                    true => Some((face_idx, boundary_idx, edge_idx).into()),
                    false => None,
                }
            })
        })
    })
}

pub(super) fn enumerate_adjacent_faces(
    shell: &Shell,
    wire: &Wire,
    shared_face: FaceBoundaryEdgeIndex,
) -> Option<Vec<FaceBoundaryEdgeIndex>> {
    let iter = wire.edge_iter().map(|edge0| {
        shell.iter().enumerate().find_map(|(face_idx, face)| {
            if face_idx == shared_face.face_index {
                return None;
            }
            let mut boundary_iter = face.boundary_iters().into_iter().enumerate();
            boundary_iter.find_map(|(boundary_idx, boundary_iter)| {
                let mut edge_iter = boundary_iter.enumerate();
                edge_iter.find_map(|(edge_idx, edge)| match edge.is_same(edge0) {
                    true => Some((face_idx, boundary_idx, edge_idx).into()),
                    false => None,
                })
            })
        })
    });
    iter.collect()
}

pub(super) fn wire_edge_starts_and_spans(wire: &Wire) -> Option<(Vec<f64>, Vec<f64>)> {
    let edge_count = wire.len();
    if edge_count == 0 {
        return None;
    }
    let lengths: Vec<_> = wire
        .edge_iter()
        .map(|edge| approximate_edge_length(edge, 10))
        .collect();
    let total_length: f64 = lengths.iter().sum();
    let spans: Vec<f64> = if total_length > TOLERANCE {
        lengths.iter().map(|length| length / total_length).collect()
    } else {
        std::iter::repeat_n(1.0 / edge_count as f64, edge_count).collect()
    };
    let starts = spans
        .iter()
        .scan(0.0, |acc, &span| {
            let start = *acc;
            *acc += span;
            Some(start)
        })
        .collect();
    Some((starts, spans))
}

/// A run of selected edges and how to blend it.
pub(super) struct Chain<'a, R> {
    /// The selected edges, in order.
    pub(super) wire: &'a Wire,
    /// The face every edge of [`Chain::wire`] borders.
    pub(super) shared_face_index: FaceBoundaryEdgeIndex,
    /// The face on the other side of each edge.
    pub(super) adjacent_faces: &'a [FaceBoundaryEdgeIndex],
    /// The radius at a parameter along the whole wire, from 0 to 1.
    pub(super) radius: R,
    /// Relay spheres per edge.
    pub(super) division: usize,
    /// The cross-section of the blend.
    pub(super) profile: &'a FilletProfile,
}

/// Checks that a blend surface's outward normals along `u = u0` and `u = u1`
/// agree with both carrier surfaces.
pub(super) fn surface_matches_carrier_normals(
    blend: &NurbsSurface<Vector4>,
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
) -> bool {
    let ((u0, u1), (v0, v1)) = blend.range_tuple();
    let vm = 0.5 * (v0 + v1);
    let p0 = blend.subs(u0, vm);
    let n0 = blend.normal(u0, vm);
    if let Some((su0, sv0)) = surface0.search_nearest_parameter(p0, None, 50)
        && n0.dot(surface0.normal(su0, sv0)) < 0.0
    {
        return false;
    }
    let p1 = blend.subs(u1, vm);
    let n1 = blend.normal(u1, vm);
    if let Some((su1, sv1)) = surface1.search_nearest_parameter(p1, None, 50)
        && n1.dot(surface1.normal(su1, sv1)) < 0.0
    {
        return false;
    }
    true
}

/// One blend surface per edge of `chain`, extended past the edge's start or end where
/// `extensions` says so.
// INVARIANT (WHY): Hardcoding `flip_side = false` in wire chains produces
// inverted blend strips on reversed/curved/Boolean carriers whose downstream
// wire reversal breaks manifold edge parity. Auto-selecting `flip_side` against
// carrier normals and adaptively refining curved divisions keeps every strip
// outward-oriented and carrier-conforming before junction construction. Guarded
// by `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent` and
// `stage3a_fillet_acid::chained_fillet_then_micro_chamfer`.
pub(super) fn fillet_surfaces_with_extensions<R: Fn(f64) -> f64>(
    shell: &Shell,
    chain: &Chain<'_, R>,
    extensions: &[(bool, bool)],
) -> Option<Vec<NurbsSurface<Vector4>>> {
    let (edge_starts, edge_spans) = wire_edge_starts_and_spans(chain.wire)?;
    let wire_faces_iter = chain.wire.edge_iter().zip(chain.adjacent_faces).enumerate();
    let create_fillet_surface =
        |(edge_index, (edge, face_index)): (usize, (&Edge, &FaceBoundaryEdgeIndex))| {
            let surface0 = &shell[chain.shared_face_index.face_index].oriented_surface();
            let surface1 = &shell[face_index.face_index].oriented_surface();
            let curve = &edge.oriented_curve();
            let start = edge_starts[edge_index];
            let span = edge_spans[edge_index];
            let radius_on_edge = |edge_t: f64| {
                let global_t = (start + span * edge_t).clamp(0.0, 1.0);
                (chain.radius)(global_t)
            };
            let (extend_start, extend_end) = extensions[edge_index];
            let curved = surface_is_curved(surface0) || surface_is_curved(surface1);
            let build_for_side = |flip_side: bool| -> Option<NurbsSurface<Vector4>> {
                let mut div = if curved {
                    chain.division.max(MIN_CHAIN_CURVED_DIVISIONS)
                } else {
                    chain.division
                };
                let mut budget = ComputeBudget::new(1, 6, 1, 0);
                loop {
                    let rs = relay_spheres_with_extensions(
                        surface0,
                        surface1,
                        curve,
                        div,
                        radius_on_edge,
                        extend_start,
                        extend_end,
                        flip_side,
                    )?;
                    let rail_err = max_relay_hermite_error(&rs);
                    let surface = match chain.profile {
                        FilletProfile::Round => expand_fillet(&rs, surface0, surface1)?,
                        FilletProfile::Chamfer => expand_chamfer(&rs, surface0, surface1),
                        FilletProfile::Ridge => expand_ridge(&rs, surface0, surface1),
                        FilletProfile::Custom(profile_curve) => {
                            expand_custom(&rs, surface0, surface1, profile_curve)
                        }
                    };
                    let last_row = surface.control_points().len() - 1;
                    let accurate_enough =
                        !(extend_start || extend_end) || rail_err <= 0.25 * TOLERANCE;
                    if !curved
                        || div >= MAX_CHAIN_CURVED_DIVISIONS
                        || (accurate_enough
                            && sampled_nurbs_include(surface0, &surface.curve_v(0))
                            && sampled_nurbs_include(surface1, &surface.curve_v(last_row)))
                    {
                        return Some(surface);
                    }
                    if budget.charge_step().is_err() {
                        return Some(surface);
                    }
                    div = (div * 2).min(MAX_CHAIN_CURVED_DIVISIONS);
                }
            };
            let natural = build_for_side(false);
            if let Some(ref surface) = natural
                && surface_matches_carrier_normals(surface, surface0, surface1)
            {
                return natural;
            }
            let flipped = build_for_side(true);
            if let Some(ref surface) = flipped
                && surface_matches_carrier_normals(surface, surface0, surface1)
            {
                return flipped;
            }
            natural.or(flipped)
        };
    wire_faces_iter.map(create_fillet_surface).collect()
}

/// Builds one ruled chamfer surface per edge of a wire chain for `spec`,
/// extending past sharp corners where `extensions` requests it and aligning
/// outward normals against both carrier surfaces.
pub(super) fn chamfer_surfaces_with_extensions(
    shell: &Shell,
    wire: &Wire,
    shared_face: FaceBoundaryEdgeIndex,
    adjacent_faces: &[FaceBoundaryEdgeIndex],
    spec: ChamferSpec,
    division: usize,
    extensions: &[(bool, bool)],
) -> Option<Vec<NurbsSurface<Vector4>>> {
    wire.edge_iter()
        .zip(adjacent_faces)
        .enumerate()
        .map(|(edge_index, (edge, face_index))| {
            let surface0 = &shell[shared_face.face_index].oriented_surface();
            let surface1 = &shell[face_index.face_index].oriented_surface();
            let curve = &edge.oriented_curve();
            let (extend_start, extend_end) = extensions[edge_index];
            let extend = extend_start || extend_end;
            let curved = surface_is_curved(surface0) || surface_is_curved(surface1);
            let build_for_side = |flip_side: bool| -> Option<NurbsSurface<Vector4>> {
                let mut div = if curved {
                    division.max(MIN_CHAIN_CURVED_DIVISIONS)
                } else {
                    division
                };
                let mut budget = ComputeBudget::new(1, 4, 1, 0);
                loop {
                    let mut rs = chamfer_relay_pairs(
                        surface0, surface1, curve, div, spec, extend, flip_side,
                    )?;
                    if extend && !extend_end {
                        rs.pop();
                    }
                    if extend && !extend_start {
                        rs.remove(0);
                    }
                    let surface = expand_chamfer(&rs, surface0, surface1);
                    let last_row = surface.control_points().len() - 1;
                    if !curved
                        || div >= MAX_CHAIN_CURVED_DIVISIONS
                        || (sampled_nurbs_include(surface0, &surface.curve_v(0))
                            && sampled_nurbs_include(surface1, &surface.curve_v(last_row)))
                    {
                        return Some(surface);
                    }
                    if budget.charge_step().is_err() {
                        return Some(surface);
                    }
                    div = (div * 2).min(MAX_CHAIN_CURVED_DIVISIONS);
                }
            };
            let natural = build_for_side(false);
            if let Some(ref surface) = natural
                && surface_matches_carrier_normals(surface, surface0, surface1)
            {
                return natural;
            }
            let flipped = build_for_side(true);
            if let Some(ref surface) = flipped
                && surface_matches_carrier_normals(surface, surface0, surface1)
            {
                return flipped;
            }
            natural.or(flipped)
        })
        .collect()
}

#[derive(Default)]
pub(super) struct EdgeReplacements(HashMap<EdgeId, (bool, Edge)>);

impl EdgeReplacements {
    pub(super) fn insert(&mut self, old: &Edge, new: Edge) {
        self.0.insert(old.id(), (old.orientation(), new));
    }

    pub(super) fn current(&self, edge: &Edge) -> Edge {
        match self.0.get(&edge.id()) {
            Some((orientation, new)) if edge.orientation() == *orientation => new.clone(),
            Some((_, new)) => new.inverse(),
            None => edge.clone(),
        }
    }

    pub(super) fn apply(&self, face: &Face) -> Face {
        let boundaries = face
            .absolute_boundaries()
            .iter()
            .map(|boundary| {
                boundary
                    .iter()
                    .map(|edge| self.current(edge))
                    .collect::<Wire>()
            })
            .collect();
        let mut new_face = Face::new_unchecked(boundaries, face.surface());
        if !face.orientation() {
            new_face.invert();
        }
        new_face
    }
}
