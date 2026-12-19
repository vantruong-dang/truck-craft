//! Classic (0.3.2) boolean loops store.
//!
//! Ported verbatim from the published 0.3.2 crate's `transversal::loops_store`,
//! adjusted only for the graft: the marching intersection-curve backend now
//! yields a raw [`IntersectionCurve`] leader (the 0.3.2 parameter wrapper was
//! dropped), so the `.into()` that unwrapped the wrapper is gone.

#![allow(clippy::many_single_char_names)]

use super::intersection_curve;
use monstertruck_core::cgmath64::*;
use monstertruck_geometry::analytic_ssi::CanonicalSurface;
use monstertruck_geometry::prelude::*;
use monstertruck_meshing::prelude::*;
use monstertruck_topology::{Vertex, *};
use rustc_hash::FxHashMap as HashMap;

type PolylineCurve = monstertruck_meshing::prelude::PolylineCurve<Point3>;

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
    fn try_new(t: f64, (t0, t1): (f64, f64)) -> Option<ParameterKind> {
        if t0.near(&t) {
            Some(ParameterKind::Front)
        } else if t1.near(&t) {
            Some(ParameterKind::Back)
        } else if t0 < t && t < t1 {
            Some(ParameterKind::Inner(t))
        } else {
            None
        }
    }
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
            .flat_map(move |(i, wire)| wire.iter().enumerate().map(move |(j, edge)| (i, j, edge)))
            .find_map(|(i, j, edge)| {
                let curve = edge.curve();
                let t = curve.search_parameter(pt, None, 1).or_else(|| {
                    let t = curve.search_nearest_parameter(pt, None, 20)?;
                    curve.subs(t).near(&pt).then_some(t)
                })?;
                let kind = ParameterKind::try_new(t, curve.range_tuple())?;
                Some((i, j, kind))
            })
    }

    fn change_vertex(
        &mut self,
        old_vertex: &Vertex<P>,
        new_vertex: &Vertex<P>,
        emap: &mut HashMap<EdgeId<C>, Edge<P, C>>,
    ) {
        self.iter_mut()
            .flat_map(|wire| wire.iter_mut())
            .for_each(|edge| {
                let mut new_edge = if edge.absolute_front() == old_vertex {
                    emap.entry(edge.id()).or_insert_with(|| {
                        Edge::new(new_vertex, edge.absolute_back(), edge.curve())
                    })
                } else if edge.absolute_back() == old_vertex {
                    emap.entry(edge.id()).or_insert_with(|| {
                        Edge::new(edge.absolute_front(), new_vertex, edge.curve())
                    })
                } else {
                    return;
                }
                .clone();
                if !edge.orientation() {
                    new_edge.invert();
                }
                // Remove the edge from the HashMap when it is no longer there because Id reassignment will occur.
                if edge.count() == 1 {
                    emap.remove(&edge.id());
                }
                *edge = new_edge;
            })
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
            _ => {}
        }
        [a, b]
    }
}

impl<P: Copy + Tolerance, C: Clone> LoopsStore<P, C> {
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

    fn add_polygon_vertex(
        &mut self,
        loops_index: usize,
        v: &Vertex<P>,
        emap: &mut HashMap<EdgeId<C>, Edge<P, C>>,
    ) -> Option<(usize, usize, ParameterKind)>
    where
        P: Tolerance,
        C: Clone
            + BoundedCurve<Point = P>
            + Cut<Point = P>
            + SearchParameter<CurveParameter, Point = P>
            + SearchNearestParameter<CurveParameter, Point = P>,
    {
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
            ParameterKind::Inner(t) => {
                let edge = self[loops_index][wire_index][edge_index].absolute_clone();
                let edge_id = edge.id();
                let (edge0, edge1) = edge.cut_with_parameter(v, t)?;
                let new_wire: Wire<_, _> = vec![edge0, edge1].into();
                self.swap_edge_into_wire(edge_id, &new_wire);
            }
        }
        Some((wire_index, edge_index, kind))
    }
}

impl<C: Clone> LoopsStore<Point3, C> {
    fn locate_geom_boundary_vertex<S>(
        &mut self,
        loops_index: usize,
        v: &Vertex<Point3>,
        another_surface: &S,
    ) -> Option<Vertex<Point3>>
    where
        C: Clone
            + BoundedCurve<Point = Point3>
            + ParameterDivision1D<Point = Point3>
            + Cut<Point = Point3, Vector = Vector3>
            + SearchParameter<CurveParameter, Point = Point3>
            + SearchNearestParameter<CurveParameter, Point = Point3>,
        S: ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
    {
        let (wire_index, edge_index, kind) = self[loops_index].search_parameter(v.point())?;
        self.add_geom_vertex(
            (loops_index, wire_index, edge_index),
            v,
            kind,
            another_surface,
        )
    }

    fn locate_projected_geom_boundary_vertex<S>(
        &mut self,
        loops_index: usize,
        v: &Vertex<Point3>,
        another_surface: &S,
        max_distance: f64,
    ) -> Option<Vertex<Point3>>
    where
        C: Clone
            + BoundedCurve<Point = Point3>
            + ParameterDivision1D<Point = Point3>
            + Cut<Point = Point3, Vector = Vector3>
            + SearchParameter<CurveParameter, Point = Point3>
            + SearchNearestParameter<CurveParameter, Point = Point3>,
        S: ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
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
                ParameterKind::Inner(t)
            };
            if let Some(canonical) = self.add_geom_vertex(
                (loops_index, wire_index, edge_index),
                v,
                kind,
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
        another_surface: &S,
    ) -> Option<Vertex<Point3>>
    where
        C: ParametricCurve3D
            + BoundedCurve<Point = Point3>
            + ParameterDivision1D<Point = Point3>
            + Cut<Point = Point3, Vector = Vector3>
            + SearchNearestParameter<CurveParameter, Point = Point3>,
        S: ParametricSurface3D + SearchNearestParameter<SurfaceParameter, Point = Point3>,
    {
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
            ParameterKind::Inner(_) => {
                let curve = self[loops_index][wire_index][edge_index].curve();
                let (pt, t, _) =
                    curve_surface_projection(&curve, None, another_surface, None, v.point(), 100)?;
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
                    let (edge0, edge1) = edge.cut_with_parameter(v, t)?;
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
        let tangent = curve.derivative(t);
        let denominator = tangent.dot(normal);
        if denominator.abs() <= 1.0e-14 {
            break;
        }
        let next = (t + error / denominator).clamp(t_lo, t_hi);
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

fn create_independent_loop<P, C, D>(mut poly_curve0: C) -> Wire<P, D>
where
    C: Cut<Point = P>,
    D: From<C>,
{
    let (t0, t1) = poly_curve0.range_tuple();
    let t = (t0 + t1) / 2.0;
    let poly_curve1 = poly_curve0.cut(t);
    let v0 = Vertex::new(poly_curve0.front());
    let v1 = Vertex::new(poly_curve1.front());
    let edge0 = Edge::new(&v0, &v1, poly_curve0.into());
    let edge1 = Edge::new(&v1, &v0, poly_curve1.into());
    wire![edge0, edge1]
}

#[allow(dead_code)]
pub(super) struct LoopsStoreQuadruple<C> {
    pub(super) geom_loops_store0: LoopsStore<Point3, C>,
    pub(super) poly_loops_store0: LoopsStore<Point3, PolylineCurve>,
    pub(super) geom_loops_store1: LoopsStore<Point3, C>,
    pub(super) poly_loops_store1: LoopsStore<Point3, PolylineCurve>,
}

fn apply_boundary_vertex<C: Clone>(
    store0: &mut LoopsStore<Point3, C>,
    store1: &mut LoopsStore<Point3, C>,
    current: &mut Vertex<Point3>,
    attached: &mut bool,
    found: Option<Vertex<Point3>>,
) {
    let Some(found) = found else {
        return;
    };
    if !*attached {
        *current = found;
        *attached = true;
    } else if found.id() != current.id() {
        let mut emap = HashMap::default();
        store0.change_vertex(&found, current, &mut emap);
        let mut emap = HashMap::default();
        store1.change_vertex(&found, current, &mut emap);
    }
}

pub(super) fn create_loops_stores<C, S>(
    geom_shell0: &Shell<Point3, C, S>,
    poly_shell0: &Shell<Point3, PolylineCurve, Option<PolygonMesh>>,
    geom_shell1: &Shell<Point3, C, S>,
    poly_shell1: &Shell<Point3, PolylineCurve, Option<PolygonMesh>>,
    flat: Option<f64>,
    boundary_tol: f64,
) -> Option<LoopsStoreQuadruple<C>>
where
    C: SearchNearestParameter<CurveParameter, Point = Point3>
        + SearchParameter<CurveParameter, Point = Point3>
        + Cut<Point = Point3, Vector = Vector3>
        + From<IntersectionCurve<PolylineCurve, S, S>>
        + Clone
        + BoundedCurve<Point = Point3>
        + ParameterDivision1D<Point = Point3>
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
    let mut geom_loops_store0: LoopsStore<_, _> = geom_shell0.face_iter().collect();
    let mut poly_loops_store0: LoopsStore<_, _> = poly_shell0.face_iter().collect();
    let mut geom_loops_store1: LoopsStore<_, _> = geom_shell1.face_iter().collect();
    let mut poly_loops_store1: LoopsStore<_, _> = poly_shell1.face_iter().collect();
    let store0_len = geom_loops_store0.len();
    let store1_len = geom_loops_store1.len();
    let bounds = |shell: &Shell<Point3, PolylineCurve, Option<PolygonMesh>>| -> Vec<Option<BoundingBox<Point3>>> {
        shell
            .face_iter()
            .map(|face| face.surface().map(|mesh| mesh.positions().iter().collect()))
            .collect()
    };
    let (bounds0, bounds1) = (bounds(poly_shell0), bounds(poly_shell1));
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
            canonical.is_some() || super::analytic_curves::has_nurbs_patch(&face.surface())
        })
        .collect();
    let nurbs_capable1: Vec<bool> = canonical1
        .iter()
        .zip(geom_shell1.face_iter())
        .map(|(canonical, face)| {
            canonical.is_some() || super::analytic_curves::has_nurbs_patch(&face.surface())
        })
        .collect();
    let pairs: Vec<(usize, usize)> = (0..store0_len)
        .flat_map(|i| (0..store1_len).map(move |j| (i, j)))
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
        .collect();
    // Analytic trimming applies when both carriers are canonical and the pair
    // is not plane-plane; plane-plane stays on the coplanar imprint path.
    // Non-analytic NURBS/B-spline pairs use the same trimming machinery through
    // the exact `nurbs_ssi` backend when both carriers convert to homogeneous
    // patches.
    let plane_plane_pair = |&(i, j): &(usize, usize)| {
        matches!(canonical0[i], Some(CanonicalSurface::Plane(_)))
            && matches!(canonical1[j], Some(CanonicalSurface::Plane(_)))
    };
    let exact_pair = |&(i, j): &(usize, usize)| {
        if plane_plane_pair(&(i, j)) {
            return false;
        }
        (canonical0[i].is_some() && canonical1[j].is_some())
            || (nurbs_capable0[i] && nurbs_capable1[j])
    };
    let needed0: std::collections::HashSet<usize> = pairs
        .iter()
        .filter(|pair| exact_pair(pair))
        .map(|&(i, _)| i)
        .collect();
    let needed1: std::collections::HashSet<usize> = pairs
        .iter()
        .filter(|pair| exact_pair(pair))
        .map(|&(_, j)| j)
        .collect();
    let trims0: Vec<Option<super::analytic_curves::FaceTrim>> = (0..store0_len)
        .map(|i| {
            needed0.contains(&i).then(|| {
                let face = &geom_shell0[i];
                super::analytic_curves::face_trim(face, &face.surface())
            })?
        })
        .collect();
    let trims1: Vec<Option<super::analytic_curves::FaceTrim>> = (0..store1_len)
        .map(|j| {
            needed1.contains(&j).then(|| {
                let face = &geom_shell1[j];
                super::analytic_curves::face_trim(face, &face.surface())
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
    let curves_of = |&(face_index0, face_index1): &(usize, usize)| {
        let polygon0 = poly_shell0[face_index0].surface()?;
        let polygon1 = poly_shell1[face_index1].surface()?;
        let plane_plane = plane_plane_pair(&(face_index0, face_index1));
        let surface0 = geom_shell0[face_index0].surface();
        let surface1 = geom_shell1[face_index1].surface();
        let analytic = if plane_plane {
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
        let (is_analytic, curves) = if let Some(curves) = analytic {
            (true, curves)
        } else {
            let nurbs = if plane_plane {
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
                        )
                    }
                    _ => None,
                }
            };
            match nurbs {
                Some(curves) => (true, curves),
                None => (
                    false,
                    intersection_curve::intersection_curves(
                        surface0, &polygon0, surface1, &polygon1,
                    )?,
                ),
            }
        };
        let curves = match flat {
            Some(tol) => curves
                .into_iter()
                .filter(|(polyline, _)| {
                    !polyline.windows(2).all(|pair| {
                        (0..=4).all(|k| {
                            let p = pair[0] + (pair[1] - pair[0]) * (k as f64 / 4.0);
                            along_boundary(&poly_shell0[face_index0], p, tol * 10.0)
                                && along_boundary(&poly_shell1[face_index1], p, tol * 10.0)
                        })
                    })
                })
                .collect(),
            None => curves,
        };
        Some((is_analytic, curves))
    };
    #[cfg(not(target_arch = "wasm32"))]
    let found: Vec<_> = {
        use rayon::prelude::*;
        pairs
            .par_iter()
            .map(curves_of)
            .collect::<Option<Vec<_>>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let found: Vec<_> = pairs.iter().map(curves_of).collect::<Option<Vec<_>>>()?;
    let mut dirty0 = false;
    let mut dirty1 = false;
    for ((face_index0, face_index1), (is_analytic, curves)) in pairs.into_iter().zip(found) {
        let ori0 = geom_shell0[face_index0].orientation();
        let ori1 = geom_shell1[face_index1].orientation();
        let surface0 = geom_shell0[face_index0].surface();
        let surface1 = geom_shell1[face_index1].surface();
        for (polyline, mut intersection_curve) in curves {
            let status = ShapesOpStatus::from_is_curve(&intersection_curve)?;
            let (status0, status1) = match (ori0, ori1) {
                (true, true) => (status, status.not()),
                (true, false) => (status.not(), status.not()),
                (false, true) => (status, status),
                (false, false) => (status.not(), status),
            };
            if polyline.front().near(&polyline.back()) {
                let poly_wire = create_independent_loop(polyline);
                poly_loops_store0[face_index0]
                    .add_independent_loop(BoundaryWire::new(poly_wire.clone(), status0));
                poly_loops_store1[face_index1]
                    .add_independent_loop(BoundaryWire::new(poly_wire, status1));
                let geom_wire = create_independent_loop(intersection_curve);
                geom_loops_store0[face_index0]
                    .add_independent_loop(BoundaryWire::new(geom_wire.clone(), status0));
                geom_loops_store1[face_index1]
                    .add_independent_loop(BoundaryWire::new(geom_wire, status1));
                continue;
            }
            let raw_front = polyline.front();
            let raw_back = polyline.back();
            let mut gv0 = Vertex::new(raw_front);
            let mut gv1 = Vertex::new(raw_back);
            let mut attached0 = false;
            let mut attached1 = false;
            let pv = if is_analytic {
                let on_boundary = |trim: Option<&super::analytic_curves::FaceTrim>,
                                   surface: &S,
                                   point: Point3| {
                    trim.is_some_and(|trim| {
                        super::analytic_curves::on_trim_boundary(trim, surface, point)
                    })
                };
                let found0 = if on_boundary(trims0[face_index0].as_ref(), &surface0, gv0.point()) {
                    geom_loops_store0.locate_geom_boundary_vertex(face_index0, &gv0, &surface1)
                } else {
                    None
                };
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
                let found1 = if on_boundary(trims0[face_index0].as_ref(), &surface0, gv1.point()) {
                    geom_loops_store0.locate_geom_boundary_vertex(face_index0, &gv1, &surface1)
                } else {
                    None
                };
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
                let found2 = if on_boundary(trims1[face_index1].as_ref(), &surface1, gv0.point()) {
                    geom_loops_store1.locate_geom_boundary_vertex(face_index1, &gv0, &surface0)
                } else {
                    None
                };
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
                let found3 = if on_boundary(trims1[face_index1].as_ref(), &surface1, gv1.point()) {
                    geom_loops_store1.locate_geom_boundary_vertex(face_index1, &gv1, &surface0)
                } else {
                    None
                };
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
                            &surface1,
                            max_distance,
                        )
                    } else {
                        geom_loops_store0.add_geom_vertex(
                            (face_index0, wire_index, edge_index),
                            &gv0,
                            kind,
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
                            &surface1,
                            max_distance,
                        )
                    } else {
                        geom_loops_store0.add_geom_vertex(
                            (face_index0, wire_index, edge_index),
                            &gv1,
                            kind,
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
                            &surface0,
                            max_distance,
                        )
                    } else {
                        geom_loops_store1.add_geom_vertex(
                            (face_index1, wire_index, edge_index),
                            &gv0,
                            kind,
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
                            &surface0,
                            max_distance,
                        )
                    } else {
                        geom_loops_store1.add_geom_vertex(
                            (face_index1, wire_index, edge_index),
                            &gv1,
                            kind,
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
            {
                let leader = intersection_curve.leader_mut();
                *leader.first_mut().unwrap() = gv0.point();
                *leader.last_mut().unwrap() = gv1.point();
            }
            let gedge = Edge::new(&gv0, &gv1, intersection_curve.into());
            if is_analytic {
                geom_loops_store0[face_index0].add_edge(gedge.clone(), status0);
                geom_loops_store1[face_index1].add_edge(gedge, status1);
            } else {
                let (pv0, pv1) = pv.expect("marching curve stores polygon vertices");
                let pedge = Edge::new(&pv0, &pv1, polyline);
                poly_loops_store0[face_index0].add_edge(pedge.clone(), status0);
                geom_loops_store0[face_index0].add_edge(gedge.clone(), status0);
                poly_loops_store1[face_index1].add_edge(pedge, status1);
                geom_loops_store1[face_index1].add_edge(gedge, status1);
            }
        }
    }
    Some(LoopsStoreQuadruple {
        geom_loops_store0,
        poly_loops_store0,
        geom_loops_store1,
        poly_loops_store1,
    })
}
