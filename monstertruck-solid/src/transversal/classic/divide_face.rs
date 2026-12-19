//! Classic (0.3.2) face division.
//!
//! Ported verbatim from the published 0.3.2 crate's `transversal::divide_face`:
//! projects each loop's edges into the face parameter domain, splits the face
//! into positively oriented pre-faces with their contained holes, and tags each
//! with its `and`/`or`/`unknown` status.

#![allow(clippy::many_single_char_names)]

use super::faces_classification::FacesClassification;
use super::loops_store::*;
use monstertruck_meshing::prelude::*;
use monstertruck_topology::*;
use rustc_hash::FxHashMap as HashMap;
use std::ops::Deref;

enum BoundaryPolyline<P> {
    Exact(Vec<Point2>),
    Projected(PolylineCurve<P>),
}

fn shift_parameter_near(
    mut parameter: Point2,
    reference: Point2,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> Point2 {
    if let Some(period) = period_u {
        parameter.x += ((reference.x - parameter.x) / period).round() * period;
    }
    if let Some(period) = period_v {
        parameter.y += ((reference.y - parameter.y) / period).round() * period;
    }
    parameter
}

fn create_parameter_boundary<C, S>(
    surface: &S,
    wire: &Wire<Point3, C>,
    polys: &mut HashMap<EdgeId<C>, BoundaryPolyline<Point3>>,
    tol: f64,
) -> Option<PolylineCurve<Point2>>
where
    C: BoundedCurve<Point = Point3> + ParameterDivision1D<Point = Point3> + ParameterBoundary2D<S>,
    S: Clone + ParametricSurface3D + SearchParameter<SurfaceParameter, Point = Point3>,
{
    let pt = wire.front_vertex().unwrap().point();
    let first: Point2 = surface.search_parameter(pt, None, 100)?.into();
    let period_u = surface.period_u();
    let period_v = surface.period_v();
    let vec = wire.edge_iter().try_fold(vec![first], |mut vec, edge| {
        let boundary = polys.entry(edge.id()).or_insert_with(|| {
            match edge.with_curve(|curve| curve.parameter_boundary_2d(surface, tol)) {
                Some(points) => BoundaryPolyline::Exact(points),
                None => {
                    let div = edge
                        .with_curve(|curve| curve.parameter_division(curve.range_tuple(), tol).1);
                    BoundaryPolyline::Projected(PolylineCurve(div))
                }
            }
        });
        match boundary {
            BoundaryPolyline::Exact(points) => {
                let mut previous = *vec.last().unwrap();
                let oriented: Vec<Point2> = match edge.orientation() {
                    true => points.iter().skip(1).copied().collect(),
                    false => points.iter().rev().skip(1).copied().collect(),
                };
                for point in oriented {
                    let parameter = shift_parameter_near(point, previous, period_u, period_v);
                    previous = parameter;
                    vec.push(parameter);
                }
            }
            BoundaryPolyline::Projected(poly) => {
                let mut p = *vec.last().unwrap();
                let closure = |q: &Point3| -> Option<Point2> {
                    p = surface.search_parameter(*q, Some(p.into()), 100)?.into();
                    Some(p)
                };
                let add: Option<Vec<Point2>> = match edge.orientation() {
                    true => poly.iter().skip(1).map(closure).collect(),
                    false => poly.iter().rev().skip(1).map(closure).collect(),
                };
                vec.append(&mut add?);
            }
        }
        Some(vec)
    })?;
    Some(PolylineCurve(vec))
}

fn beside(poly: &PolylineCurve<Point2>) -> Point2 {
    poly.windows(2)
        .map(|pair| (pair[0], pair[1] - pair[0]))
        .max_by(|a, b| a.1.magnitude2().total_cmp(&b.1.magnitude2()))
        .map_or_else(
            || poly.front(),
            |(start, along)| start + along * 0.5 + Vector2::new(-along.y, along.x) * 1.0e-3,
        )
}

#[derive(Clone, Debug)]
struct WireChunk<'a, C> {
    poly: PolylineCurve<Point2>,
    wire: &'a BoundaryWire<Point3, C>,
}

type FaceWithShapesOpStatus<C, S> = (Face<Point3, C, S>, ShapesOpStatus);
fn divide_one_face<C, S>(
    face: &Face<Point3, C, S>,
    loops: &Loops<Point3, C>,
    tol: f64,
) -> Option<Vec<FaceWithShapesOpStatus<C, S>>>
where
    C: BoundedCurve<Point = Point3> + ParameterDivision1D<Point = Point3> + ParameterBoundary2D<S>,
    S: Clone + SearchParameter<SurfaceParameter, Point = Point3> + ParametricSurface3D,
{
    let (mut pre_faces, mut negative_wires) = (Vec::new(), Vec::new());
    let mut map = HashMap::default();
    let surface = face.surface();
    let surface_ref = &surface;
    let scale = |at: Point2| {
        surface
            .uder(at.x, at.y)
            .cross(surface.vder(at.x, at.y))
            .magnitude()
    };
    let area_tolerance = (tol * 1.0e-3).max(TOLERANCE).powi(2);
    let negligible = |area: f64, at: Point2| (area * scale(at)).abs() < area_tolerance;
    loops.iter().try_for_each(|wire| {
        let poly = create_parameter_boundary(surface_ref, wire, &mut map, tol)?;
        let area = poly.area();
        if negligible(area, poly.front()) {
            return Some(());
        }
        match area > 0.0 {
            true => pre_faces.push(vec![WireChunk { poly, wire }]),
            false => negative_wires.push(WireChunk { poly, wire }),
        }
        Some(())
    })?;
    negative_wires.into_iter().try_for_each(|chunk| {
        let pt = beside(&chunk.poly);
        let chunk_area = chunk.poly.area();
        let containing: Vec<usize> = (0..pre_faces.len())
            .filter(|&i| !pre_faces[i].is_empty() && pre_faces[i][0].poly.include(pt))
            .collect();
        let is_inverse = |i: usize| negligible(pre_faces[i][0].poly.area() + chunk_area, pt);
        let parent = containing
            .iter()
            .copied()
            .filter(|&i| !is_inverse(i))
            .min_by(|&a, &b| {
                pre_faces[a][0]
                    .poly
                    .area()
                    .total_cmp(&pre_faces[b][0].poly.area())
            });
        match (parent, containing.first()) {
            (Some(i), _) => pre_faces[i].push(chunk),
            // If the sum of areas is zero, the face is canceled.
            // This happens when an intersection loop exactly matches the face boundary.
            (None, Some(&i)) => pre_faces[i].clear(),
            (None, None) => {}
        }
        Some(())
    })?;
    let vec: Vec<_> = pre_faces
        .into_iter()
        .filter(|pre_face| !pre_face.is_empty())
        .map(|pre_face| {
            let op = pre_face
                .iter()
                .find(|chunk| chunk.wire.status() != ShapesOpStatus::Unknown);
            let status = match op {
                Some(chunk) => chunk.wire.status(),
                None => ShapesOpStatus::Unknown,
            };
            let wires: Vec<Wire<Point3, C>> = pre_face
                .into_iter()
                .map(|chunk| chunk.wire.deref().clone())
                .collect();
            let mut new_face = Face::debug_new(wires, surface_ref.clone()).ok()?;
            if !face.orientation() {
                new_face.invert();
            }
            Some((new_face, status))
        })
        .collect::<Option<Vec<_>>>()?;
    Some(vec)
}

pub(super) fn divide_faces<C, S>(
    shell: &Shell<Point3, C, S>,
    loops_store: &LoopsStore<Point3, C>,
    tol: f64,
) -> Option<FacesClassification<Point3, C, S>>
where
    C: BoundedCurve<Point = Point3>
        + ParameterDivision1D<Point = Point3>
        + ParameterBoundary2D<S>
        + Send
        + Sync,
    S: Clone
        + SearchParameter<SurfaceParameter, Point = Point3>
        + ParametricSurface3D
        + Send
        + Sync,
{
    let mut res = FacesClassification::<Point3, C, S>::default();
    let divide = |(face, loops): (&Face<Point3, C, S>, &Loops<Point3, C>)| -> Option<Vec<FaceWithShapesOpStatus<C, S>>> {
        if loops
            .iter()
            .all(|wire| wire.status() == ShapesOpStatus::Unknown)
        {
            Some(vec![(face.clone(), ShapesOpStatus::Unknown)])
        } else {
            divide_one_face(face, loops, tol)
        }
    };
    let pairs: Vec<_> = shell.iter().zip(loops_store.iter()).collect();
    #[cfg(not(target_arch = "wasm32"))]
    let divided: Vec<_> = {
        use rayon::prelude::*;
        pairs
            .into_par_iter()
            .map(divide)
            .collect::<Option<Vec<_>>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let divided: Vec<_> = pairs.into_iter().map(divide).collect::<Option<Vec<_>>>()?;
    divided
        .into_iter()
        .flatten()
        .for_each(|(face, status)| res.push(face, status));
    Some(res)
}
