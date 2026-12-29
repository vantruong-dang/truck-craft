//! Shared fail-closed post-audit for Boolean and shelling outputs.
//!
//! Signed-volume accumulation uses the deterministic chunked reduction so the
//! result is bit-identical across thread counts. The winding-field audit
//! detects double-covered overlapping shells (`DOUBLE_COVER_OVERLAP`) and
//! inverted interior shells (`INVERTED_SHELL`) on a welded triangle mesh.

use crate::transversal::deterministic::deterministic_sum;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, hash_map::Entry};
use std::result::Result as StdResult;
use thiserror::Error;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::{
    AnalyticSurfaceKind, Curve, Edge, Face, Shell, Solid, Surface, Vertex, Wire,
    face_analytic_carrier,
};
use truck_craft_topology::{EdgeId, Solid as TopologySolid, VertexId, shell::ShellCondition};

/// Verification policy governing [`UnauditedSolid::audit_and_seal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditPolicy {
    /// Whether boundary shells must satisfy watertightness and manifold limits.
    pub check_watertight: bool,
    /// Whether vertex, edge, and surface geometric consistency must hold.
    pub check_geometric_consistent: bool,
    /// Whether deterministic signed volume and outward winding must be positive.
    pub check_volume_positive: bool,
    /// Maximum tolerated open boundary edges when `check_watertight` is enabled.
    pub max_open_edges: usize,
    /// Maximum tolerated non-manifold edges when `check_watertight` is enabled.
    pub max_non_manifold_edges: usize,
}

impl AuditPolicy {
    /// Strict production policy: zero open edges, zero non-manifold edges,
    /// zero T-junctions, geometric consistency, and strictly positive outward
    /// signed volume.
    pub const fn strict() -> Self {
        Self {
            check_watertight: true,
            check_geometric_consistent: true,
            check_volume_positive: true,
            max_open_edges: 0,
            max_non_manifold_edges: 0,
        }
    }
}

impl Default for AuditPolicy {
    fn default() -> Self {
        Self::strict()
    }
}

/// Typed failure returned by [`UnauditedSolid::audit_and_seal`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum AuditFailure {
    /// The solid contains more open boundary edges than allowed by [`AuditPolicy`].
    #[error("solid has {0} open boundary edges.")]
    OpenBoundary(usize),
    /// The solid contains more non-manifold or incompatibly oriented edges than allowed.
    #[error("solid has {0} non-manifold edges.")]
    NonManifold(usize),
    /// The solid contains open-boundary T-junction vertices lying on another open edge.
    #[error("solid has {0} T-junction defects.")]
    TJunction(usize),
    /// One or more vertices, edges, or faces failed geometric consistency checks.
    #[error("solid failed geometric consistency verification.")]
    GeometricInconsistent,
    /// An edge curve deviates from its endpoint vertices or adjacent face carriers.
    #[error(
        "edge-surface conformance failed ({kind}) at edge {edge} sample {sample}: distance {distance:.6e} exceeds tolerance {tolerance:.6e}."
    )]
    EdgeSurfaceDeviation {
        /// Deterministic first-seen edge ordinal.
        edge: usize,
        /// Sample index within the edge (0/1 are curve endpoints).
        sample: usize,
        /// Measured endpoint or edge-face distance.
        distance: f64,
        /// Scale-relative conformance tolerance.
        tolerance: f64,
        /// Short diagnosis of the violated conformance check.
        kind: &'static str,
    },
    /// The solid has non-positive, non-finite, or inverted signed volume.
    #[error("solid has non-positive signed volume ({0}).")]
    NonPositiveVolume(f64),
}

/// Unverified wrapper around a modeling [`Solid`] that must be sealed with
/// [`UnauditedSolid::audit_and_seal`] before consumers may use it.
#[derive(Clone, Debug)]
#[must_use = "an `UnauditedSolid` must be verified with `audit_and_seal` before use"]
pub struct UnauditedSolid(Solid);

struct EdgeIncidence {
    edge: Edge,
    forward: usize,
    backward: usize,
}

// INVARIANT (WHY): Closed 0-vertex carriers (Sphere, Torus, Ellipsoid) and
// trimmed closed periodic analytic faces (such as a large clipped sphere with
// a small flat cap or hole) can have zero vertices or vertices clustered on a
// tiny feature while the kept surface spans the full carrier diameter.
// Sampling boundary edge curves, 0-edge carrier parameter grids, and
// interior-verified UV samples on trimmed closed analytic carriers keeps
// `solid_surface_bounds` accurate across both `post_audit` and `feature`
// without inflating trimmed micro-caps. Guarded by
// `stage2f_1a_draft_void::closed_void_shell_box_sphere_and_overflow` and
// `stage3a_thicken_shell::closed_void_shell_large_curved_solid`.
const BOUNDARY_EDGE_SAMPLES: usize = 4;
const UNTRIMMED_SURFACE_GRID: usize = 4;
const TRIMMED_UV_PROJECTION_TRIALS: usize = 100;
const TRIMMED_UV_MIN_TOLERANCE: f64 = 1.0e-5;
const TRIMMED_UV_TOLERANCE_RATIO: f64 = 1.0e-2;
const TRIMMED_UV_U_FRACS: [f64; 5] = [0.02, 0.25, 0.5, 0.75, 0.98];
const TRIMMED_UV_V_FRACS: [f64; 4] = [0.0, 0.25, 0.5, 0.75];

fn is_finite_point(point: Point3) -> bool {
    point.x.is_finite() && point.y.is_finite() && point.z.is_finite()
}

fn shift_uv_near(
    mut parameter: Point2,
    reference: Point2,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> Point2 {
    if let Some(period) = period_u
        && period > 0.0
    {
        parameter.x += ((reference.x - parameter.x) / period).round() * period;
    }
    if let Some(period) = period_v
        && period > 0.0
    {
        parameter.y += ((reference.y - parameter.y) / period).round() * period;
    }
    parameter
}

fn project_wire_uv_for_bounds(
    surface: &Surface,
    wire: &Wire,
    tol: f64,
) -> Option<PolylineCurve<Point2>> {
    let first_pt = wire.front_vertex()?.point();
    let first: Point2 = surface
        .search_nearest_parameter(first_pt, None, TRIMMED_UV_PROJECTION_TRIALS)?
        .into();
    let period_u = surface.period_u();
    let period_v = surface.period_v();
    let mut vec = vec![first];
    for edge in wire.edge_iter() {
        let &last_uv = vec.last()?;
        let mut prev = last_uv;
        let div = edge.with_curve(|curve| {
            let pts = curve.parameter_division(curve.range_tuple(), tol).1;
            if pts.len() >= 2 {
                pts
            } else {
                let (t0, t1) = curve.range_tuple();
                vec![curve.evaluate(t0), curve.evaluate(t1)]
            }
        });
        let iter: Box<dyn Iterator<Item = Point3>> = if edge.orientation() {
            Box::new(div.into_iter().skip(1))
        } else {
            Box::new(div.into_iter().rev().skip(1))
        };
        for q in iter {
            let raw: Point2 = surface
                .search_nearest_parameter(q, Some(prev.into()), TRIMMED_UV_PROJECTION_TRIALS)
                .or_else(|| {
                    surface.search_nearest_parameter(q, None, TRIMMED_UV_PROJECTION_TRIALS)
                })?
                .into();
            prev = shift_uv_near(raw, prev, period_u, period_v);
            vec.push(prev);
        }
    }
    Some(PolylineCurve(vec))
}

fn include_periodic_uv(
    poly: &PolylineCurve<Point2>,
    point: Point2,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> bool {
    let shifts = |period: Option<f64>| match period {
        Some(period) if period > 0.0 => [-period, 0.0, period],
        _ => [0.0, 0.0, 0.0],
    };
    let u_shifts = shifts(period_u);
    let v_shifts = shifts(period_v);
    for &du in &u_shifts {
        for &dv in &v_shifts {
            if poly.include(Point2::new(point.x + du, point.y + dv)) {
                return true;
            }
        }
    }
    false
}

fn parameter_winding_for_bounds(
    poly: &PolylineCurve<Point2>,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> (i32, i32) {
    let (Some(first), Some(last)) = (poly.first().copied(), poly.last().copied()) else {
        return (0, 0);
    };
    let winding = |delta: f64, period: Option<f64>| match period {
        Some(period) if period > 0.0 => (delta / period).round() as i32,
        _ => 0,
    };
    (
        winding(last.x - first.x, period_u),
        winding(last.y - first.y, period_v),
    )
}

fn below_winding_loop_for_bounds(
    poly: &PolylineCurve<Point2>,
    winding: i32,
    query: Point2,
    winding_axis: usize,
    stacking_axis: usize,
    period: f64,
) -> bool {
    let n = poly.len();
    if n < 2 || winding == 0 || !period.is_finite() || period <= 0.0 {
        return false;
    }
    let first = poly[0];
    let mut closed_last = first;
    closed_last[winding_axis] = first[winding_axis] + f64::from(winding) * period;
    let mut min_w = closed_last[winding_axis];
    let mut max_w = closed_last[winding_axis];
    for &p in poly.iter().take(n - 1) {
        min_w = min_w.min(p[winding_axis]);
        max_w = max_w.max(p[winding_axis]);
    }
    let qw = query[winding_axis];
    let qs = query[stacking_axis];
    let m_min = ((qw - max_w) / period).floor() as i32 - 1;
    let m_max = ((qw - min_w) / period).ceil() as i32 + 1;
    let mut crossings = 0usize;
    for m in m_min..=m_max {
        let shift = f64::from(m) * period;
        for index in 0..n - 1 {
            let a = poly[index];
            let b = if index + 1 == n - 1 {
                closed_last
            } else {
                poly[index + 1]
            };
            let aw = a[winding_axis] + shift;
            let bw = b[winding_axis] + shift;
            if (aw > qw) != (bw > qw) {
                let t = (qw - aw) / (bw - aw);
                let s_cross = a[stacking_axis] + t * (b[stacking_axis] - a[stacking_axis]);
                if s_cross < qs {
                    crossings += 1;
                }
            }
        }
    }
    crossings.is_multiple_of(2)
}

fn extend_trimmed_closed_analytic_bounds(face: &Face, bounds: &mut BoundingBox<Point3>) {
    let surface = face.surface();
    let carrier = face_analytic_carrier(face);
    let is_closed_analytic = matches!(
        carrier,
        Some(
            AnalyticSurfaceKind::Spherical(_)
                | AnalyticSurfaceKind::SphericalRevolution(_)
                | AnalyticSurfaceKind::Toroidal(_)
        )
    );
    if !is_closed_analytic {
        return;
    }
    let (u_range, v_range) = surface.parameter_range();
    let pick = |bound: std::ops::Bound<f64>| match bound {
        std::ops::Bound::Included(value) | std::ops::Bound::Excluded(value) => value,
        std::ops::Bound::Unbounded => 0.0,
    };
    let (u0, u1) = (pick(u_range.0), pick(u_range.1));
    let (v0, v1) = (pick(v_range.0), pick(v_range.1));
    if !(u0.is_finite() && u1.is_finite() && v0.is_finite() && v1.is_finite() && u1 > u0 && v1 > v0)
    {
        return;
    }
    let vertex_bounds: BoundingBox<Point3> = face.vertex_iter().map(|v| v.point()).collect();
    let boundary_tol = if vertex_bounds.is_empty() {
        TRIMMED_UV_MIN_TOLERANCE
    } else {
        (vertex_bounds.diameter() * TRIMMED_UV_TOLERANCE_RATIO).max(TRIMMED_UV_MIN_TOLERANCE)
    };
    let polygons: Vec<(PolylineCurve<Point2>, f64)> = face
        .boundaries()
        .iter()
        .filter_map(|wire| {
            let poly = project_wire_uv_for_bounds(&surface, wire, boundary_tol)?;
            let area = poly.area();
            Some((poly, area))
        })
        .collect();
    if polygons.is_empty() {
        return;
    }
    let period_u = surface.period_u();
    let period_v = surface.period_v();
    let ori_sign = if face.orientation() { 1 } else { -1 };
    let windings: Vec<(i32, i32)> = polygons
        .iter()
        .map(|(poly, _)| {
            let (wu, wv) = parameter_winding_for_bounds(poly, period_u, period_v);
            (wu * ori_sign, wv * ori_sign)
        })
        .collect();
    let any_u = windings.iter().any(|&(wu, _)| wu != 0);
    let any_v = windings.iter().any(|&(_, wv)| wv != 0);
    let winding_mode = (any_u ^ any_v)
        && windings.iter().all(|&(wu, wv)| {
            let w = if any_v { wv } else { wu };
            w.abs() <= 1
        });
    let complement_mode = !winding_mode
        && (period_u.is_some() || period_v.is_some())
        && polygons.iter().all(|(_, area)| *area < 0.0);
    let outer_index = polygons
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.abs().total_cmp(&b.1.1.abs()))
        .map(|(idx, _)| idx);

    let contains_uv = |point: Point2| -> bool {
        if winding_mode {
            let winding_axis = usize::from(any_v);
            let stacking_axis = 1 - winding_axis;
            let winding_period = if winding_axis == 0 {
                period_u
            } else {
                period_v
            };
            let stacking_period = if stacking_axis == 0 {
                period_u
            } else {
                period_v
            };
            if let (Some(period), None) = (winding_period, stacking_period) {
                return polygons
                    .iter()
                    .zip(windings.iter())
                    .all(|((poly, _), &(wu, wv))| {
                        let w = if winding_axis == 0 { wu } else { wv };
                        if w == 0 {
                            !include_periodic_uv(poly, point, period_u, period_v)
                        } else {
                            let below = below_winding_loop_for_bounds(
                                poly,
                                w * ori_sign,
                                point,
                                winding_axis,
                                stacking_axis,
                                period,
                            );
                            let is_lower = (winding_axis == 0) == (w > 0);
                            if is_lower { !below } else { below }
                        }
                    });
            }
        }
        if complement_mode {
            return !polygons
                .iter()
                .any(|(poly, _)| include_periodic_uv(poly, point, period_u, period_v));
        }
        let Some(outer_idx) = outer_index else {
            return false;
        };
        include_periodic_uv(&polygons[outer_idx].0, point, period_u, period_v)
            && polygons.iter().enumerate().all(|(idx, (poly, _))| {
                idx == outer_idx || !include_periodic_uv(poly, point, period_u, period_v)
            })
    };

    for &fu in &TRIMMED_UV_U_FRACS {
        let u = u0 + (u1 - u0) * fu;
        for &fv in &TRIMMED_UV_V_FRACS {
            let v = v0 + (v1 - v0) * fv;
            if contains_uv(Point2::new(u, v)) {
                let pt = surface.evaluate(u, v);
                if is_finite_point(pt) {
                    bounds.push(pt);
                }
            }
        }
    }
    if let Some((center, radius)) = match carrier {
        Some(AnalyticSurfaceKind::Spherical(sphere)) => Some((sphere.center(), sphere.radius())),
        Some(AnalyticSurfaceKind::SphericalRevolution(sphere)) => {
            Some((sphere.center, sphere.radius))
        }
        _ => None,
    } {
        for dir in [
            Vector3::unit_x(),
            -Vector3::unit_x(),
            Vector3::unit_y(),
            -Vector3::unit_y(),
            Vector3::unit_z(),
            -Vector3::unit_z(),
        ] {
            let candidate = center + dir * radius;
            if let Some(uv) = surface.search_nearest_parameter(candidate, None, 16)
                && contains_uv(Point2::new(uv.0, uv.1))
            {
                bounds.push(candidate);
            }
        }
    }
}

/// Visits conservative surface-aware sample points on a [`Face`].
pub(crate) fn visit_face_surface_points(face: &Face, mut visit: impl FnMut(Point3)) {
    let mut has_boundary = false;
    for wire in face.boundaries() {
        for edge in wire.edge_iter() {
            has_boundary = true;
            let p_front = edge.front().point();
            if is_finite_point(p_front) {
                visit(p_front);
            }
            let p_back = edge.back().point();
            if is_finite_point(p_back) {
                visit(p_back);
            }
            let curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            for index in 1..BOUNDARY_EDGE_SAMPLES {
                let t = t0 + (t1 - t0) * (index as f64 / BOUNDARY_EDGE_SAMPLES as f64);
                let point = curve.evaluate(t);
                if is_finite_point(point) {
                    visit(point);
                }
            }
        }
    }
    if !has_boundary {
        let surface = face.oriented_surface();
        let (u_range, v_range) = surface.try_range_tuple();
        let u_range = u_range.unwrap_or((0.0, 1.0));
        let v_range = v_range.unwrap_or((0.0, 1.0));
        for iu in 0..=UNTRIMMED_SURFACE_GRID {
            let u =
                u_range.0 + (u_range.1 - u_range.0) * (iu as f64 / UNTRIMMED_SURFACE_GRID as f64);
            for iv in 0..=UNTRIMMED_SURFACE_GRID {
                let v = v_range.0
                    + (v_range.1 - v_range.0) * (iv as f64 / UNTRIMMED_SURFACE_GRID as f64);
                let point = surface.evaluate(u, v);
                if is_finite_point(point) {
                    visit(point);
                }
            }
        }
    } else {
        let mut trimmed_bounds = BoundingBox::<Point3>::new();
        extend_trimmed_closed_analytic_bounds(face, &mut trimmed_bounds);
        if !trimmed_bounds.is_empty() {
            for point in [
                trimmed_bounds.min(),
                trimmed_bounds.max(),
                Point3::new(
                    trimmed_bounds.min().x,
                    trimmed_bounds.min().y,
                    trimmed_bounds.max().z,
                ),
                Point3::new(
                    trimmed_bounds.min().x,
                    trimmed_bounds.max().y,
                    trimmed_bounds.min().z,
                ),
                Point3::new(
                    trimmed_bounds.max().x,
                    trimmed_bounds.min().y,
                    trimmed_bounds.min().z,
                ),
                Point3::new(
                    trimmed_bounds.max().x,
                    trimmed_bounds.max().y,
                    trimmed_bounds.min().z,
                ),
                Point3::new(
                    trimmed_bounds.max().x,
                    trimmed_bounds.min().y,
                    trimmed_bounds.max().z,
                ),
                Point3::new(
                    trimmed_bounds.min().x,
                    trimmed_bounds.max().y,
                    trimmed_bounds.max().z,
                ),
            ] {
                visit(point);
            }
        }
    }
}

fn extend_face_surface_bounds(face: &Face, bounds: &mut BoundingBox<Point3>) {
    visit_face_surface_points(face, |point| bounds.push(point));
}

/// Computes conservative surface-aware 3D bounds for a single [`Face`].
pub(crate) fn face_surface_bounds(face: &Face) -> BoundingBox<Point3> {
    let mut bounds = BoundingBox::<Point3>::new();
    extend_face_surface_bounds(face, &mut bounds);
    bounds
}

/// Computes conservative surface-aware 3D bounds for a [`Shell`].
pub(crate) fn shell_surface_bounds(shell: &Shell) -> BoundingBox<Point3> {
    let mut bounds = BoundingBox::<Point3>::new();
    for vertex in shell.vertex_iter() {
        let pt = vertex.point();
        if is_finite_point(pt) {
            bounds.push(pt);
        }
    }
    for face in shell.face_iter() {
        extend_face_surface_bounds(face, &mut bounds);
    }
    bounds
}

/// Computes conservative surface-aware 3D bounds for a [`Solid`].
pub(crate) fn solid_surface_bounds(solid: &Solid) -> BoundingBox<Point3> {
    let mut bounds = BoundingBox::<Point3>::new();
    for vertex in solid.vertex_iter() {
        let pt = vertex.point();
        if is_finite_point(pt) {
            bounds.push(pt);
        }
    }
    for shell in solid.boundaries() {
        for face in shell.face_iter() {
            extend_face_surface_bounds(face, &mut bounds);
        }
    }
    bounds
}

fn solid_vertex_extent(solid: &Solid) -> f64 {
    let bounds = solid_surface_bounds(solid);
    if bounds.is_empty() {
        0.0
    } else {
        bounds.diameter()
    }
}

fn count_shell_t_junctions(open_edges: &[Edge], tol: f64) -> usize {
    if open_edges.len() < 2 {
        return 0;
    }
    let mut vertex_indices = FxHashMap::<VertexId<Point3>, usize>::default();
    let mut open_vertices: Vec<Vertex> = Vec::new();
    for edge in open_edges {
        for vertex in [edge.front().clone(), edge.back().clone()] {
            let id = vertex.id();
            if let Entry::Vacant(slot) = vertex_indices.entry(id) {
                slot.insert(open_vertices.len());
                open_vertices.push(vertex);
            }
        }
    }

    let mut t_junctions = 0_usize;
    for edge in open_edges {
        let front = edge.front();
        let back = edge.back();
        let p0 = front.point();
        let p1 = back.point();
        let chord = p0.distance(p1);
        if !chord.is_finite() || chord <= tol * 2.0 {
            continue;
        }
        let curve = edge.curve();
        let (t0, t1) = curve.range_tuple();
        let span = t1 - t0;
        if !span.is_finite() || span <= 0.0 {
            continue;
        }
        let param_eps = span * 1.0e-6;
        for vertex in &open_vertices {
            if vertex.id() == front.id() || vertex.id() == back.id() {
                continue;
            }
            let pt = vertex.point();
            if pt.distance(p0) <= tol || pt.distance(p1) <= tol {
                continue;
            }
            if let Some(t) = curve.search_nearest_parameter(pt, None, 10)
                && t > t0 + param_eps
                && t < t1 - param_eps
                && curve.evaluate(t).distance(pt) <= tol
            {
                t_junctions += 1;
            }
        }
    }
    t_junctions
}

// INVARIANT (WHY): A sealed solid must have every edge curve meet its endpoint
// vertices and remain on both adjacent face carriers within a scale-relative
// tolerance, and every shell edge must have exactly two oppositely oriented
// half-edges; otherwise topology can close while tessellation opens cracks.
// Guarded by
// `stage2g_3_chaining_acid_audit::audit_and_seal_rejects_shifted_edge_surface_seam`
// and `post_audit_seal::audit_and_seal_accepts_valid_closed_solid`.
#[optimize(speed)]
fn audit_edge_surface_conformance(solid: &Solid, extent: f64) -> StdResult<(), AuditFailure> {
    const SAMPLE_COUNT: usize = 5;
    let geom_tol = (extent * 1.0e-5).max(TOLERANCE);
    let mut budget = ComputeBudget::ssi_default();
    let mut _depth_guard = budget
        .enter_depth()
        .map_err(|_| edge_surface_failure(0, 0, 0.0, geom_tol, "budget depth"))?;

    let mut edge_incidences: Vec<(EdgeId<Curve>, usize, usize)> = Vec::new();
    let mut edge_indices: FxHashMap<EdgeId<Curve>, usize> = FxHashMap::default();
    let mut edge_occurrences = 0_usize;
    for shell in solid.boundaries() {
        for face in shell.face_iter() {
            for edge in face.edge_iter() {
                edge_occurrences += 1;
                let id = edge.id();
                let index = match edge_indices.get(&id) {
                    Some(&index) => index,
                    None => {
                        let index = edge_incidences.len();
                        edge_indices.insert(id, index);
                        edge_incidences.push((id, 0, 0));
                        index
                    }
                };
                if edge.orientation() {
                    edge_incidences[index].1 += 1;
                } else {
                    edge_incidences[index].2 += 1;
                }
            }
        }
    }
    for (ordinal, (_, forward, backward)) in edge_incidences.iter().enumerate() {
        if *forward != 1 || *backward != 1 {
            return Err(edge_surface_failure(
                ordinal,
                0,
                (*forward + *backward) as f64,
                2.0,
                "manifold edge incidence",
            ));
        }
    }

    let mut samples: Vec<Point3> = Vec::new();
    samples
        .try_reserve_exact(edge_occurrences.saturating_mul(SAMPLE_COUNT))
        .map_err(|_| edge_surface_failure(0, 0, 0.0, geom_tol, "sample allocation"))?;
    let mut edge_ordinal = 0_usize;
    for shell in solid.boundaries() {
        for face in shell.face_iter() {
            let surface = face.surface();
            for edge in face.edge_iter() {
                _depth_guard.charge_step().map_err(|_| {
                    edge_surface_failure(edge_ordinal, 0, 0.0, geom_tol, "budget steps")
                })?;
                let curve = edge.oriented_curve();
                let (t0, t1) = curve.range_tuple();
                if !(t0.is_finite() && t1.is_finite() && t1 > t0) {
                    return Err(edge_surface_failure(
                        edge_ordinal,
                        0,
                        t1 - t0,
                        geom_tol,
                        "edge curve parameter range",
                    ));
                }
                let front = edge.front().point();
                let back = edge.back().point();
                let p0 = curve.evaluate(t0);
                let p1 = curve.evaluate(t1);
                let measured_endpoint = p0
                    .distance(front)
                    .max(p1.distance(back))
                    .min(p0.distance(back).max(p1.distance(front)));
                if !(measured_endpoint.is_finite() && measured_endpoint <= geom_tol) {
                    return Err(edge_surface_failure(
                        edge_ordinal,
                        0,
                        measured_endpoint,
                        geom_tol,
                        "vertex-curve endpoint",
                    ));
                }
                samples.clear();
                for sample in 0..SAMPLE_COUNT {
                    let ratio = 0.5
                        * (1.0
                            - (std::f64::consts::PI * (sample as f64 + 1.0)
                                / (SAMPLE_COUNT as f64 + 1.0))
                                .cos());
                    let point = curve.evaluate(t0 + (t1 - t0) * ratio);
                    samples.push(point);
                }
                let span_from_start = samples
                    .iter()
                    .map(|point| point.distance(front))
                    .fold(0.0_f64, f64::max)
                    .max(p1.distance(front));
                if !(span_from_start.is_finite() && span_from_start > geom_tol * 1.0e-3) {
                    return Err(edge_surface_failure(
                        edge_ordinal,
                        0,
                        span_from_start,
                        geom_tol * 1.0e-3,
                        "zero-length edge",
                    ));
                }
                let mut hint: Option<(f64, f64)> = None;
                for (sample_index, point) in samples.iter().enumerate() {
                    // INVARIANT (WHY): Hinted Newton projection on high-aspect
                    // curved B-spline ribbons can stop at a distant local
                    // minimum; retry unhinted global projection when the hinted
                    // residual exceeds `geom_tol` without loosening `geom_tol`.
                    // Guarded by
                    // `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
                    let projection = surface
                        .search_nearest_parameter(*point, hint, 32)
                        .filter(|uv| point.distance(surface.evaluate(uv.0, uv.1)) <= geom_tol)
                        .or_else(|| surface.search_nearest_parameter(*point, None, 128));
                    let Some(uv) = projection else {
                        return Err(edge_surface_failure(
                            edge_ordinal,
                            sample_index + 2,
                            f64::INFINITY,
                            geom_tol,
                            "edge-face projection",
                        ));
                    };
                    hint = Some(uv);
                    let distance = point.distance(surface.evaluate(uv.0, uv.1));
                    if !(distance.is_finite() && distance <= geom_tol) {
                        return Err(edge_surface_failure(
                            edge_ordinal,
                            sample_index + 2,
                            distance,
                            geom_tol,
                            "edge-face conformance",
                        ));
                    }
                }
                edge_ordinal += 1;
            }
        }
    }
    Ok(())
}

// INVARIANT (WHY): Constructing conformance failures through one helper keeps
// sample indices, measured distances, tolerance, and diagnosis strings
// consistent across endpoint, range, length, projection, and carrier checks.
// Guarded by
// `stage2g_3_chaining_acid_audit::audit_and_seal_rejects_shifted_edge_surface_seam`.
#[optimize(size)]
fn edge_surface_failure(
    edge: usize,
    sample: usize,
    distance: f64,
    tolerance: f64,
    kind: &'static str,
) -> AuditFailure {
    AuditFailure::EdgeSurfaceDeviation {
        edge,
        sample,
        distance,
        tolerance,
        kind,
    }
}

fn inspect_shell_topology(shell: &Shell, tol: f64) -> (usize, usize, usize, usize) {
    let mut edge_indices = FxHashMap::<EdgeId<Curve>, usize>::default();
    let mut incidences: Vec<EdgeIncidence> = Vec::new();
    for edge in shell.edge_iter() {
        let id = edge.id();
        let index = *edge_indices.entry(id).or_insert_with(|| {
            let next = incidences.len();
            incidences.push(EdgeIncidence {
                edge: edge.clone(),
                forward: 0,
                backward: 0,
            });
            next
        });
        if edge.orientation() {
            incidences[index].forward += 1;
        } else {
            incidences[index].backward += 1;
        }
    }

    let mut open_edges: Vec<Edge> = Vec::new();
    let mut non_manifold_edges = 0_usize;
    for incidence in &incidences {
        let total = incidence.forward + incidence.backward;
        if total == 1 {
            open_edges.push(incidence.edge.clone());
        } else if total > 2 || (total == 2 && (incidence.forward == 0 || incidence.backward == 0)) {
            non_manifold_edges += 1;
        }
    }

    let t_junctions = count_shell_t_junctions(&open_edges, tol);
    let singular_vertices = shell.singular_vertices().len();
    (
        open_edges.len(),
        non_manifold_edges,
        t_junctions,
        singular_vertices,
    )
}

impl UnauditedSolid {
    /// Wraps `solid` in an unverified [`UnauditedSolid`] handle.
    pub fn new(solid: Solid) -> Self {
        Self(solid)
    }

    /// Audits the wrapped solid against `policy` and releases the sealed
    /// [`Solid`] only when every enabled invariant holds.
    ///
    /// # Errors
    ///
    /// Returns an [`AuditFailure`] describing the first violated watertight,
    /// manifold, T-junction, geometric-consistency, or positive-volume check.
    pub fn audit_and_seal(self, policy: &AuditPolicy) -> StdResult<Solid, AuditFailure> {
        // INVARIANT (WHY): Empty solids (zero boundary shells or zero faces)
        // must fail closed rather than silently sealing an empty shell as valid
        // geometry. Guarded by `post_audit_seal::audit_and_seal_rejects_empty_solid`.
        if self.0.boundaries().is_empty()
            || self.0.boundaries().iter().any(|shell| shell.is_empty())
        {
            return Err(AuditFailure::NonPositiveVolume(0.0));
        }

        let extent = solid_vertex_extent(&self.0);
        let t_junction_tol = (extent * 1.0e-5).clamp(TOLERANCE, 1.0e-2);

        if policy.check_watertight {
            let mut total_open = 0_usize;
            let mut total_non_manifold = 0_usize;
            let mut total_t_junctions = 0_usize;
            let mut total_singular = 0_usize;

            for shell in self.0.boundaries() {
                let (open, non_manifold, t_junctions, singular) =
                    inspect_shell_topology(shell, t_junction_tol);
                total_open += open;
                total_non_manifold += non_manifold;
                total_t_junctions += t_junctions;
                total_singular += singular;
            }

            // INVARIANT (WHY): Checking non-manifold edges first, then
            // T-junctions, then singular pinch vertices, then open boundaries
            // guarantees fin edges report `NonManifold`, split seams report
            // `TJunction` instead of masking behind pinch vertices, and simple
            // missing faces report `OpenBoundary`. Guarded by
            // `post_audit_seal::audit_and_seal_rejects_non_manifold_solid` and
            // `post_audit_seal::audit_and_seal_rejects_t_junction_solid`.
            if total_non_manifold > policy.max_non_manifold_edges {
                return Err(AuditFailure::NonManifold(total_non_manifold));
            }
            if total_t_junctions > 0 {
                return Err(AuditFailure::TJunction(total_t_junctions));
            }
            if total_singular > policy.max_non_manifold_edges {
                return Err(AuditFailure::NonManifold(total_singular));
            }
            if total_open > policy.max_open_edges {
                return Err(AuditFailure::OpenBoundary(total_open));
            }
            if policy.max_open_edges == 0 && policy.max_non_manifold_edges == 0 {
                for shell in self.0.boundaries() {
                    if shell.shell_condition() != ShellCondition::Closed {
                        return Err(AuditFailure::OpenBoundary(1));
                    }
                }
            }
        }

        // INVARIANT (WHY): Edge-surface conformance runs before the coarse
        // `is_geometric_consistent` include check so a closed manifold with
        // interior edge drift is rejected with `EdgeSurfaceDeviation` instead
        // of being sealed as a cracked shell. Guarded by
        // `stage2g_3_chaining_acid_audit::audit_and_seal_rejects_shifted_edge_surface_seam`.
        if policy.check_geometric_consistent {
            audit_edge_surface_conformance(&self.0, extent)?;
            if !self.0.is_geometric_consistent() {
                return Err(AuditFailure::GeometricInconsistent);
            }
        }

        if policy.check_volume_positive {
            if !extent.is_finite() || extent <= 0.0 {
                return Err(AuditFailure::NonPositiveVolume(0.0));
            }
            let out_scale = extent.max(1.0e-6);
            let tri_tol = (out_scale * 2.0e-3).clamp(1.0e-5, 0.05);
            let triangulated = self.0.triangulation(tri_tol);
            let volume = signed_volume_from_triangulated(&triangulated);
            let volume_eps = 1.0e-12 * out_scale * out_scale * out_scale;

            // INVARIANT (WHY): Checking both deterministic chunk-64 signed
            // volume and Antipodal GWN winding-field orientation prevents
            // inverted shells and double-covered cavities from sealing as
            // positive solids. Guarded by
            // `post_audit_seal::audit_and_seal_rejects_inverted_normal_solid`.
            if !volume.is_finite() || volume <= volume_eps {
                return Err(AuditFailure::NonPositiveVolume(volume));
            }
            match winding_field_defect_from_triangulated(&triangulated, false, out_scale) {
                Some(WindingFieldDefect::InvertedShell) => {
                    return Err(AuditFailure::NonPositiveVolume(-volume.abs()));
                }
                Some(WindingFieldDefect::DoubleCoverOverlap) => {
                    return Err(AuditFailure::NonManifold(1));
                }
                None => {}
            }
        }

        Ok(self.0)
    }
}

/// Defect reported by the shared Antipodal GWN winding-field audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindingFieldDefect {
    /// Nested or double-covered shells with winding magnitude above one.
    DoubleCoverOverlap,
    /// Flipped interior cavity or locally inverted shell.
    InvertedShell,
}

/// Builds a welded winding mesh from an already-tessellated solid.
pub(crate) fn build_winding_mesh_from_triangulated(
    triangulated: &TopologySolid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
    flipped: bool,
    weld_tol: f64,
    min_area: f64,
    min_edge_limit: f64,
) -> (Vec<Point3>, Vec<[usize; 3]>, WindingMesh, Vec<usize>) {
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup = BTreeMap::<[i64; 3], usize>::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    let mut face_best_tri: Vec<usize> = Vec::new();
    let inv_weld = 1.0 / weld_tol.max(1.0e-12);
    for shell in triangulated.boundaries() {
        for face in shell.face_iter() {
            let Some(mesh) = face.surface() else {
                continue;
            };
            let local: Vec<usize> = mesh
                .positions()
                .iter()
                .map(|point| {
                    let key = [
                        (point.x * inv_weld).round() as i64,
                        (point.y * inv_weld).round() as i64,
                        (point.z * inv_weld).round() as i64,
                    ];
                    *lookup.entry(key).or_insert_with(|| {
                        vertices.push(*point);
                        vertices.len() - 1
                    })
                })
                .collect();
            let flip_tri = !face.orientation() ^ flipped;
            let mut best: Option<(usize, f64)> = None;
            for triangle in mesh.faces().triangle_iter() {
                let [a, b, c] = triangle.map(|vertex| local[vertex.pos]);
                if a == b || b == c || c == a {
                    continue;
                }
                let tri = if flip_tri { [a, c, b] } else { [a, b, c] };
                let idx = triangles.len();
                triangles.push(tri);
                if min_edge_limit > 0.0 || min_area > 0.0 {
                    let pa = vertices[tri[0]];
                    let pb = vertices[tri[1]];
                    let pc = vertices[tri[2]];
                    let len = (pb - pa).cross(pc - pa).magnitude();
                    if len.is_finite() && len > min_area {
                        let min_edge = pa.distance(pb).min(pb.distance(pc)).min(pc.distance(pa));
                        if min_edge >= min_edge_limit
                            && best.is_none_or(|(_, best_len)| len > best_len)
                        {
                            best = Some((idx, len));
                        }
                    }
                }
            }
            if let Some((idx, _)) = best {
                face_best_tri.push(idx);
            }
        }
    }
    let winding = WindingMesh::new(&vertices, &triangles);
    (vertices, triangles, winding, face_best_tri)
}

/// Sums the tessellated shell signed volumes deterministically.
pub(crate) fn signed_volume_from_triangulated(
    triangulated: &TopologySolid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> f64 {
    deterministic_sum(
        triangulated
            .boundaries()
            .iter()
            .map(|shell| shell.to_polygon().volume()),
    )
}

/// Sums the tessellated shell triangle surface areas deterministically.
pub(crate) fn surface_area_from_triangulated(
    triangulated: &TopologySolid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> f64 {
    deterministic_sum(triangulated.boundaries().iter().map(|shell| {
        let poly = shell.to_polygon();
        let positions = poly.positions();
        poly.faces()
            .triangle_iter()
            .map(|tri| {
                let a = positions[tri[0].pos];
                let b = positions[tri[1].pos];
                let c = positions[tri[2].pos];
                0.5 * (b - a).cross(c - a).magnitude()
            })
            .sum::<f64>()
    }))
}

/// Checks the Antipodal GWN field for overlapping or inverted shells.
pub(crate) fn winding_field_defect_from_triangulated(
    triangulated: &TopologySolid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
    flipped: bool,
    out_extent: f64,
) -> Option<WindingFieldDefect> {
    let weld_tol = (out_extent * 1.0e-8).max(1.0e-12);
    let min_area = 1.0e-8 * out_extent * out_extent;
    let min_edge_limit = out_extent * 1.0e-4;
    let (vertices, triangles, winding, face_best_tri) = build_winding_mesh_from_triangulated(
        triangulated,
        flipped,
        weld_tol,
        min_area,
        min_edge_limit,
    );
    if vertices.is_empty() || triangles.is_empty() {
        return None;
    }
    const MAX_PROBES: usize = 64;
    let mut probe_indices: Vec<usize> = if face_best_tri.len() > MAX_PROBES {
        let stride = face_best_tri.len().div_ceil(MAX_PROBES).max(1);
        face_best_tri.into_iter().step_by(stride).collect()
    } else {
        face_best_tri
    };
    if probe_indices.len() < MAX_PROBES {
        let remaining = MAX_PROBES - probe_indices.len();
        let stride = triangles.len().div_ceil(remaining).max(1);
        for idx in (0..triangles.len()).step_by(stride) {
            if !probe_indices.contains(&idx) {
                probe_indices.push(idx);
                if probe_indices.len() >= MAX_PROBES {
                    break;
                }
            }
        }
    }
    let mut outward_ok = 0_usize;
    let mut inward_bad = 0_usize;
    let mut nested_hits = 0_usize;
    let mut flipped_hits = 0_usize;
    let mut nan_hits = 0_usize;
    let mut total_probed = 0_usize;
    for idx in probe_indices {
        let [a, b, c] = triangles[idx].map(|index| vertices[index]);
        let normal = (b - a).cross(c - a);
        let length = normal.magnitude();
        if !length.is_finite() || length <= min_area {
            continue;
        }
        let min_edge = a.distance(b).min(b.distance(c)).min(c.distance(a));
        if min_edge < min_edge_limit {
            continue;
        }
        let normal = normal / length;
        let delta = (min_edge * 0.05).clamp(out_extent * 1.0e-5, out_extent * 5.0e-4);
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        let w_in = winding.winding_number(centroid - normal * delta);
        let w_out = winding.winding_number(centroid + normal * delta);
        total_probed += 1;
        if !w_in.is_finite() || !w_out.is_finite() {
            nan_hits += 1;
            continue;
        }
        let jump = (w_in - w_out).abs();
        // Nested/double-covered region (e.g. steinmetz union returning V1 + V2).
        if (w_in > 1.5 && w_out > 0.5) || (w_in.abs() > 1.5 && jump > 0.5) {
            nested_hits += 1;
        }
        // Flipped interior cavity or locally inverted face (e.g. plate cross bore).
        if (w_in < -0.5 || w_out < -0.5) && jump > 0.5 {
            flipped_hits += 1;
        }
        if nested_hits >= 2 {
            return Some(WindingFieldDefect::DoubleCoverOverlap);
        }
        if flipped_hits >= 2 {
            return Some(WindingFieldDefect::InvertedShell);
        }
        if w_in > 0.5 && w_out < 0.5 {
            outward_ok += 1;
        } else if w_in < 0.5 && w_out > 0.5 {
            inward_bad += 1;
        }
    }
    if total_probed >= 8 && nan_hits > total_probed / 2 {
        return Some(WindingFieldDefect::InvertedShell);
    }
    if nested_hits >= 2 {
        Some(WindingFieldDefect::DoubleCoverOverlap)
    } else if flipped_hits >= 2 || (outward_ok + inward_bad > 0 && inward_bad > outward_ok) {
        Some(WindingFieldDefect::InvertedShell)
    } else {
        None
    }
}
