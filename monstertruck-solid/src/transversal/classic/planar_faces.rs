//! Splits planar faces that contain inner boundary wires into disk-like faces.
//!
//! `truck-craft-verify` evaluates the Euler characteristic `V - E + F` on the
//! face list and therefore expects every face to be a topological disk. A
//! Boolean result can legitimately contain a planar face with holes (for
//! example the top face of a plate after stacking a smaller centred block).
//! Those faces are valid B-rep faces, but their non-contractible 2-cells make
//! the raw cell count overstate the Euler characteristic. Splitting each such
//! face along two seam edges per hole produces ordinary disk faces while
//! keeping the exact boundary curves and the shared edge identities.

use super::super::integrate::{ShapeOpsCurve, ShapeOpsError, ShapeOpsSurface};
use monstertruck_geometry::prelude::*;
use monstertruck_topology::shell::ShellCondition;
use monstertruck_topology::*;
use rustc_hash::FxHashSet as HashSet;

type ClassicResult<T> = std::result::Result<T, ShapeOpsError>;

const PLANAR_SPLIT_TOLERANCE: f64 = 1.0e-6;

#[derive(Clone)]
struct Region<C> {
    outer: Vec<Edge<Point3, C>>,
    holes: Vec<Vec<Edge<Point3, C>>>,
}

struct Frame2 {
    origin: Point3,
    u: Vector3,
    v: Vector3,
}

impl Frame2 {
    fn from_normal(origin: Point3, normal: Vector3) -> Self {
        let normal = normal.normalize();
        let helper = if normal.x.abs() < 0.9 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let u = normal.cross(helper).normalize();
        let v = normal.cross(u);
        Self { origin, u, v }
    }

    fn flat(&self, point: Point3) -> Point2 {
        let delta = point - self.origin;
        Point2::new(delta.dot(self.u), delta.dot(self.v))
    }
}

fn cycle_vertices<C: Clone>(cycle: &[Edge<Point3, C>]) -> Vec<Vertex<Point3>> {
    cycle.iter().map(|edge| edge.front().clone()).collect()
}

fn valid_cycle<C>(cycle: &[Edge<Point3, C>]) -> bool {
    if cycle.len() < 2 {
        return false;
    }
    cycle
        .iter()
        .zip(cycle.iter().cycle().skip(1).take(cycle.len()))
        .all(|(a, b)| a.back().id() == b.front().id())
}

fn edge_points<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    edge: &Edge<Point3, C>,
    frame: &Frame2,
    tol: f64,
) -> Vec<Point2> {
    let curve = edge.oriented_curve();
    let (_, points) = curve.parameter_division(curve.range_tuple(), tol);
    points.into_iter().map(|p| frame.flat(p)).collect()
}

fn cycle_polygon<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    cycle: &[Edge<Point3, C>],
    frame: &Frame2,
    tol: f64,
) -> Vec<Point2> {
    cycle
        .iter()
        .flat_map(|edge| {
            let mut points = edge_points(edge, frame, tol);
            points.pop();
            points
        })
        .collect()
}

fn cross2(a: Vector2, b: Vector2) -> f64 {
    a.x * b.y - a.y * b.x
}

fn segment_distance(p: Point2, a: Point2, b: Point2) -> f64 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

/// True when two open segments cross at an interior point (not merely share
/// an endpoint).
fn segments_cross(a0: Point2, a1: Point2, b0: Point2, b1: Point2) -> bool {
    segments_cross_clearance(a0, a1, b0, b1, 0.0)
}

fn segments_cross_clearance(
    a0: Point2,
    a1: Point2,
    b0: Point2,
    b1: Point2,
    clearance: f64,
) -> bool {
    let da = a1 - a0;
    let db = b1 - b0;
    let denom = cross2(da, db);
    let scale = da.magnitude() * db.magnitude();
    if denom.abs() <= 1.0e-12 * scale.max(1.0e-12) {
        return false;
    }
    let w = b0 - a0;
    let s = cross2(w, db) / denom;
    let t = cross2(w, da) / denom;
    if s > 1.0e-9 && s < 1.0 - 1.0e-9 && t > 1.0e-9 && t < 1.0 - 1.0e-9 {
        let point = a0 + da * s;
        point.distance(a0) > clearance
            && point.distance(a1) > clearance
            && point.distance(b0) > clearance
            && point.distance(b1) > clearance
    } else {
        false
    }
}

fn point_in_polygon(polygon: &[Point2], point: Point2) -> bool {
    if polygon.len() < 3 {
        return false;
    }
    let n = polygon.len();
    let mut inside = false;
    (0..n).for_each(|i| {
        let a = polygon[i];
        let b = polygon[(i + 1) % n];
        if (a.y > point.y) != (b.y > point.y) {
            let x = a.x + (point.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if x > point.x {
                inside = !inside;
            }
        }
    });
    inside
}

fn point_on_segments(segments: &[(Point2, Point2)], point: Point2, tol: f64) -> bool {
    segments
        .iter()
        .any(|&(a, b)| segment_distance(point, a, b) <= tol)
}

fn seam_edge<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    front: &Vertex<Point3>,
    back: &Vertex<Point3>,
    surface: &S,
) -> Option<Edge<Point3, C>> {
    let p0 = front.point();
    let p1 = back.point();
    if p0.distance(p1) <= TOLERANCE {
        return None;
    }
    let bspline = BsplineCurve::new(KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]), vec![p0, p1]);
    let curve = SurfaceCurve::with_boundaries(
        surface.clone(),
        surface.clone(),
        bspline,
        None::<ParameterCurve<BoundaryCurve2D, S>>,
        None::<ParameterCurve<BoundaryCurve2D, S>>,
    );
    Edge::try_new(front, back, curve.into()).ok()
}

fn point_uv<S: ShapeOpsSurface>(surface: &S, point: Point3) -> Option<Point2> {
    surface
        .search_parameter(point, None, 100)
        .or_else(|| surface.search_nearest_parameter(point, None, 100))
        .map(Point2::from)
}

fn wrap_period(delta: f64, period: f64) -> f64 {
    let mut value = delta % period;
    if value > period * 0.5 {
        value -= period;
    } else if value < -period * 0.5 {
        value += period;
    }
    value
}

fn loop_wraps_period<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    wire: &Wire<Point3, C>,
    surface: &S,
    periodic_u: bool,
    period: f64,
) -> Option<bool> {
    let mut previous: Option<f64> = None;
    let mut total = 0.0;
    for edge in wire.edge_iter() {
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        for index in 0..=8 {
            let t = t0 + (t1 - t0) * index as f64 / 8.0;
            let uv = point_uv(surface, curve.subs(t))?;
            let value = if periodic_u { uv.x } else { uv.y };
            if let Some(previous) = previous {
                total += wrap_period(value - previous, period);
            }
            previous = Some(value);
        }
    }
    Some((total.abs() - period).abs() <= period * 0.25)
}

fn surface_seam_edge<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    surface: &S,
    from: &Vertex<Point3>,
    to: &Vertex<Point3>,
    uv_from: Point2,
    uv_to: Point2,
    periodic: Option<(bool, f64)>,
) -> Option<Edge<Point3, C>> {
    let mut uv_to = uv_to;
    if let Some((periodic_u, period)) = periodic {
        if periodic_u {
            uv_to.x = uv_from.x + wrap_period(uv_to.x - uv_from.x, period);
        } else {
            uv_to.y = uv_from.y + wrap_period(uv_to.y - uv_from.y, period);
        }
    }
    let curve = C::try_from(ParameterCurve::new(Line(uv_from, uv_to), surface.clone())).ok()?;
    Edge::try_new(from, to, curve).ok()
}

#[derive(Clone, Copy)]
struct TubeSeamPair {
    outer: usize,
    hole: usize,
}

fn split_periodic_tube_face<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
    wires: &[Wire<Point3, C>],
    surface: &S,
    tol: f64,
) -> Option<Vec<Face<Point3, C, S>>> {
    if wires.len() != 2 {
        return None;
    }
    let periodic = surface
        .period_u()
        .map(|period| (true, period))
        .or_else(|| surface.period_v().map(|period| (false, period)))?;
    let (periodic_u, period) = periodic;
    if period <= 0.0 || !period.is_finite() {
        return None;
    }
    let loops: Vec<Vec<Edge<Point3, C>>> = wires
        .iter()
        .map(|wire| wire.iter().cloned().collect())
        .collect();
    if loops
        .iter()
        .any(|edges| edges.len() < 2 || !valid_cycle(edges))
    {
        return None;
    }
    if !loop_wraps_period::<C, S>(&wires[0], surface, periodic_u, period)?
        || !loop_wraps_period::<C, S>(&wires[1], surface, periodic_u, period)?
    {
        return None;
    }
    let uvs: Vec<Vec<Point2>> = loops
        .iter()
        .map(|edges| {
            edges
                .iter()
                .map(|edge| point_uv(surface, edge.front().point()))
                .collect::<Option<Vec<_>>>()
        })
        .collect::<Option<Vec<_>>>()?;
    let periodic_coord = |uv: Point2| if periodic_u { uv.x } else { uv.y };
    let other_coord = |uv: Point2| if periodic_u { uv.y } else { uv.x };
    let uvs_ref = &uvs;
    let candidates: Vec<(usize, usize, f64)> = (0..loops[0].len())
        .flat_map(|i| {
            (0..loops[1].len()).filter_map(move |j| {
                let a = uvs_ref[0][i];
                let b = uvs_ref[1][j];
                let other_delta = (other_coord(a) - other_coord(b)).abs();
                if other_delta <= tol {
                    return None;
                }
                let delta = wrap_period(periodic_coord(a) - periodic_coord(b), period).abs();
                Some((i, j, delta))
            })
        })
        .collect();
    let mut best: Option<(TubeSeamPair, TubeSeamPair, f64)> = None;
    for &(i0, j0, score0) in &candidates {
        for &(i1, j1, score1) in &candidates {
            if i0 == i1 || j0 == j1 {
                continue;
            }
            let sep = wrap_period(
                periodic_coord(uvs[0][i0]) - periodic_coord(uvs[0][i1]),
                period,
            )
            .abs();
            if sep < period * 0.05 {
                continue;
            }
            let score = score0 + score1 - sep;
            if best.is_none_or(|(_, _, known)| score < known) {
                best = Some((
                    TubeSeamPair {
                        outer: i0,
                        hole: j0,
                    },
                    TubeSeamPair {
                        outer: i1,
                        hole: j1,
                    },
                    score,
                ));
            }
        }
    }
    let (
        TubeSeamPair {
            outer: i0,
            hole: j0,
        },
        TubeSeamPair {
            outer: i1,
            hole: j1,
        },
        _,
    ) = best?;
    let seam_a = surface_seam_edge::<C, S>(
        surface,
        loops[0][i0].front(),
        loops[1][j0].front(),
        uvs[0][i0],
        uvs[1][j0],
        Some((periodic_u, period)),
    )?;
    let seam_b = surface_seam_edge::<C, S>(
        surface,
        loops[0][i1].front(),
        loops[1][j1].front(),
        uvs[0][i1],
        uvs[1][j1],
        Some((periodic_u, period)),
    )?;
    let cycle_a = arc(&loops[0], i0, i1)
        .into_iter()
        .chain(std::iter::once(seam_b.clone()))
        .chain(arc(&loops[1], j1, j0))
        .chain(std::iter::once(seam_a.inverse()))
        .collect::<Vec<_>>();
    let cycle_b = arc(&loops[0], i1, i0)
        .into_iter()
        .chain(std::iter::once(seam_a))
        .chain(arc(&loops[1], j0, j1))
        .chain(std::iter::once(seam_b.inverse()))
        .collect::<Vec<_>>();
    if !valid_cycle(&cycle_a) || !valid_cycle(&cycle_b) {
        return None;
    }
    let surface = face.surface();
    Some(vec![
        region_face(
            Region {
                outer: cycle_a,
                holes: Vec::new(),
            },
            surface.clone(),
            face.orientation(),
        ),
        region_face(
            Region {
                outer: cycle_b,
                holes: Vec::new(),
            },
            surface,
            face.orientation(),
        ),
    ])
}

fn arc<C: Clone>(edges: &[Edge<Point3, C>], start: usize, end: usize) -> Vec<Edge<Point3, C>> {
    let n = edges.len();
    let mut result = Vec::new();
    let mut i = start % n;
    while i != end % n {
        result.push(edges[i].clone());
        i = (i + 1) % n;
    }
    result
}

fn choose_seams<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    region: &Region<C>,
    hole_index: usize,
    frame: &Frame2,
    tol: f64,
) -> Option<(usize, usize, usize, usize)> {
    let hole = &region.holes[hole_index];
    let outer_vertices = cycle_vertices(&region.outer);
    let hole_vertices = cycle_vertices(hole);
    if outer_vertices.len() < 2 || hole_vertices.len() < 2 {
        return None;
    }
    let outer_points: Vec<Point2> = outer_vertices
        .iter()
        .map(|v| frame.flat(v.point()))
        .collect();
    let hole_points: Vec<Point2> = hole_vertices
        .iter()
        .map(|v| frame.flat(v.point()))
        .collect();
    let outer_polygon = cycle_polygon(&region.outer, frame, tol);
    let hole_polygons: Vec<Vec<Point2>> = region
        .holes
        .iter()
        .map(|cycle| cycle_polygon(cycle, frame, tol))
        .collect();
    let mut boundary_segments_list: Vec<(Point2, Point2)> = Vec::new();
    for polygon in std::iter::once(&outer_polygon).chain(hole_polygons.iter()) {
        polygon.iter().enumerate().for_each(|(i, &a)| {
            let b = polygon[(i + 1) % polygon.len()];
            boundary_segments_list.push((a, b));
        });
    }
    let in_material = |p: Point2| -> bool {
        point_in_polygon(&outer_polygon, p)
            && !hole_polygons.iter().any(|hole| point_in_polygon(hole, p))
    };
    // The seam must stay inside the face material and must not cross boundary
    // curves. (Checking only straight-segment crossings misses a seam passing
    // exactly through an existing boundary vertex; the material probes catch
    // that case as well.)
    let seam_ok = |s0: Point2, s1: Point2| -> bool {
        if s0.distance(s1) <= tol {
            return false;
        }
        if [0.05, 0.25, 0.5, 0.75, 0.95].iter().any(|&t| {
            let probe = s0 + (s1 - s0) * t;
            if !in_material(probe) {
                return true;
            }
            boundary_segments_list
                .iter()
                .any(|&(a, b)| segment_distance(probe, a, b) <= tol)
        }) {
            return false;
        }
        boundary_segments_list
            .iter()
            .all(|&(a, b)| !segments_cross_clearance(s0, s1, a, b, tol * 4.0))
    };
    for oi in 0..outer_points.len() {
        for oj in 0..outer_points.len() {
            if oi == oj {
                continue;
            }
            for hi in 0..hole_points.len() {
                for hj in 0..hole_points.len() {
                    if hi == hj {
                        continue;
                    }
                    let a0 = outer_points[oi];
                    let a1 = hole_points[hi];
                    let b0 = outer_points[oj];
                    let b1 = hole_points[hj];
                    if seam_ok(a0, a1) && seam_ok(b0, b1) && !segments_cross(a0, a1, b0, b1) {
                        return Some((oi, oj, hi, hj));
                    }
                }
            }
        }
    }
    None
}

fn split_region<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    region: Region<C>,
    surface: &S,
    frame: &Frame2,
    tol: f64,
) -> Option<Vec<Region<C>>> {
    if region.holes.is_empty() {
        return valid_cycle(&region.outer).then_some(vec![region]);
    }
    if !valid_cycle(&region.outer) || region.holes.iter().any(|hole| !valid_cycle(hole)) {
        return None;
    }
    let (hole_index, (oi, oj, hi, hj)) = (0..region.holes.len()).find_map(|hole_index| {
        choose_seams(&region, hole_index, frame, tol).map(|seams| (hole_index, seams))
    })?;
    let hole = &region.holes[hole_index];
    let seam_a = seam_edge::<C, S>(region.outer[oi].front(), hole[hi].front(), surface)?;
    let seam_b = seam_edge::<C, S>(region.outer[oj].front(), hole[hj].front(), surface)?;
    let cycle_a = arc(&region.outer, oi, oj)
        .into_iter()
        .chain(std::iter::once(seam_b.clone()))
        .chain(arc(hole, hj, hi))
        .chain(std::iter::once(seam_a.inverse()))
        .collect::<Vec<_>>();
    let cycle_b = arc(&region.outer, oj, oi)
        .into_iter()
        .chain(std::iter::once(seam_a.clone()))
        .chain(arc(hole, hi, hj))
        .chain(std::iter::once(seam_b.inverse()))
        .collect::<Vec<_>>();
    let polygon_a = cycle_polygon(&cycle_a, frame, tol);
    let polygon_b = cycle_polygon(&cycle_b, frame, tol);
    if polygon_a.len() < 3 || polygon_b.len() < 3 {
        return None;
    }
    let mut a = Region {
        outer: cycle_a,
        holes: Vec::new(),
    };
    let mut b = Region {
        outer: cycle_b,
        holes: Vec::new(),
    };
    for (index, other) in region.holes.iter().enumerate() {
        if index == hole_index {
            continue;
        }
        let polygon = cycle_polygon(other, frame, tol);
        if polygon.len() < 3 {
            return None;
        }
        let centroid = polygon
            .iter()
            .fold(Vector2::new(0.0, 0.0), |sum, p| sum + p.to_vec())
            / polygon.len() as f64;
        let point = Point2::new(centroid.x, centroid.y);
        if point_on_segments(
            &polygon_a
                .iter()
                .zip(polygon_a.iter().cycle().skip(1))
                .map(|(a, b)| (*a, *b))
                .collect::<Vec<_>>(),
            point,
            tol,
        ) || point_on_segments(
            &polygon_b
                .iter()
                .zip(polygon_b.iter().cycle().skip(1))
                .map(|(a, b)| (*a, *b))
                .collect::<Vec<_>>(),
            point,
            tol,
        ) {
            return None;
        }
        if point_in_polygon(&polygon_a, point) {
            a.holes.push(other.clone());
        } else if point_in_polygon(&polygon_b, point) {
            b.holes.push(other.clone());
        } else {
            return None;
        }
    }
    let mut result = split_region(a, surface, frame, tol)?;
    result.extend(split_region(b, surface, frame, tol)?);
    Some(result)
}

fn region_face<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    region: Region<C>,
    surface: S,
    orientation: bool,
) -> Face<Point3, C, S> {
    let wire: Wire<Point3, C> = region.outer.into_iter().collect();
    let mut face = Face::new_unchecked(vec![wire], surface);
    if !orientation {
        face.invert();
    }
    face
}

/// Splits faces with inner boundary wires into disk-like faces.
///
/// Planar faces are divided in an in-plane frame; periodic tube faces are split
/// along two surface-parameter seams. The split keeps the exact boundary curves
/// and shared edge identities so topology verification sees ordinary disk cells
/// without geometric drift.
pub(super) fn split_faces_with_holes<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell: Shell<Point3, C, S>,
) -> ClassicResult<Shell<Point3, C, S>> {
    let condition = shell.shell_condition();
    if condition != ShellCondition::Closed {
        return Ok(shell);
    }
    let vertices: HashSet<_> = shell.vertex_iter().map(|vertex| vertex.id()).collect();
    let edges: HashSet<_> = shell.edge_iter().map(|edge| edge.id()).collect();
    let faces = shell.face_iter().count();
    let euler = vertices.len() as i128 - edges.len() as i128 + faces as i128;
    // A closed oriented shell has even `V - E + F <= 2`; a larger count means
    // planar faces with holes still need to be split into disk-like cells.
    if euler <= 2 && euler.rem_euclid(2) == 0 {
        return Ok(shell);
    }
    let mut out = Shell::with_capacity(shell.len());
    for face in shell {
        let wires = face.absolute_boundaries().clone();
        if wires.len() <= 1 {
            out.push(face);
            continue;
        }
        let face_bounds: BoundingBox<Point3> =
            face.vertex_iter().map(|vertex| vertex.point()).collect();
        let face_scale = if face_bounds.is_empty() {
            1.0
        } else {
            face_bounds.diameter()
        };
        // Scale the collision sampling tolerance with the face size.
        // Large planar holes would otherwise emit thousands of segments.
        let tol = (PLANAR_SPLIT_TOLERANCE * face_scale).max(PLANAR_SPLIT_TOLERANCE);
        let plane = face.with_surface(|surface| match surface.try_into_analytic_surface_kind() {
            Some(AnalyticSurfaceKind::Plane(plane)) => Some(plane),
            _ => None,
        });
        let Some(plane) = plane else {
            let surface = face.surface();
            match split_periodic_tube_face(&face, &wires, &surface, tol) {
                Some(faces) => out.extend(faces),
                None => out.push(face),
            }
            continue;
        };
        let surface = face.surface();
        let frame = Frame2::from_normal(plane.origin(), plane.normal());
        let cycles: Vec<Vec<Edge<Point3, C>>> = wires
            .iter()
            .map(|wire| wire.iter().cloned().collect())
            .collect();
        if cycles.iter().any(|cycle| !valid_cycle(cycle)) {
            out.push(face);
            continue;
        }
        let mut outer_index = 0;
        let mut outer_area = 0.0_f64;
        for (index, cycle) in cycles.iter().enumerate() {
            let polygon = cycle_polygon(cycle, &frame, tol);
            let n = polygon.len();
            let area = (0..n)
                .map(|i| cross2(polygon[i].to_vec(), polygon[(i + 1) % n].to_vec()))
                .sum::<f64>()
                * 0.5;
            if area.abs() > outer_area.abs() {
                outer_area = area;
                outer_index = index;
            }
        }
        let outer = cycles[outer_index].clone();
        let holes: Vec<Vec<Edge<Point3, C>>> = cycles
            .into_iter()
            .enumerate()
            .filter(|(index, _)| *index != outer_index)
            .map(|(_, cycle)| cycle)
            .collect();
        let region = Region { outer, holes };
        match split_region(region, &surface, &frame, tol) {
            Some(regions) => regions.into_iter().for_each(|region| {
                out.push(region_face(region, surface.clone(), face.orientation()))
            }),
            None => out.push(face),
        }
    }
    Ok(out)
}
