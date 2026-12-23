//! Planar rim splitting for shelling open faces.
//!
//! When an open face's mapped inner boundary crosses its outer boundary, the
//! rim on the open carrier is the planar symmetric difference of the two
//! loops. It can split into several simple faces and the crossing edges must
//! be subdivided consistently in every incident face.

use truck_craft_core::tolerance::TOLERANCE;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::*;

type Result<T> = std::result::Result<T, &'static str>;

pub(super) struct SplitRecord<C> {
    representative: Edge<Point3, C>,
    points: Vec<(f64, Point3)>,
}

pub(super) type SplitMap<C> = Vec<(EdgeId<C>, SplitRecord<C>)>;

type SplitEntries<C> = Vec<(EdgeId<C>, Vec<Edge<Point3, C>>)>;

pub(super) struct SplitChains<C> {
    entries: SplitEntries<C>,
}

impl<C> SplitChains<C> {
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn get(&self, id: EdgeId<C>) -> Option<&Vec<Edge<Point3, C>>> {
        self.entries
            .iter()
            .find(|(known, _)| *known == id)
            .map(|(_, chain)| chain)
    }
}

fn edge_fraction<C>(edge: &Edge<Point3, C>, point: Point3) -> Option<(f64, Point3)> {
    let start = edge.absolute_front().point();
    let end = edge.absolute_back().point();
    let direction = end - start;
    let length_squared = direction.magnitude2();
    if !length_squared.is_finite() || length_squared <= f64::MIN_POSITIVE {
        return None;
    }
    let fraction = (point - start).dot(direction) / length_squared;
    fraction
        .is_finite()
        .then(|| (fraction.clamp(0.0, 1.0), point))
}

fn record_split<C>(splits: &mut SplitMap<C>, edge: &Edge<Point3, C>, point: Point3) {
    let Some((fraction, point)) = edge_fraction(edge, point) else {
        return;
    };
    if let Some((_, record)) = splits.iter_mut().find(|(id, _)| *id == edge.id()) {
        record.points.push((fraction, point));
    } else {
        splits.push((
            edge.id(),
            SplitRecord {
                representative: edge.absolute_clone(),
                points: vec![(fraction, point)],
            },
        ));
    }
}

fn straight_segment<C>(edge: &Edge<Point3, C>, scale: f64) -> Option<(Point3, Point3)>
where
    C: ParametricCurve3D<Point = Point3> + BoundedCurve<Point = Point3>,
{
    let start = edge.absolute_front().point();
    let end = edge.absolute_back().point();
    let direction = end - start;
    let length_squared = direction.magnitude2();
    if !length_squared.is_finite() || length_squared <= f64::MIN_POSITIVE {
        return None;
    }
    let curve = edge.curve();
    let (low, high) = curve.range_tuple();
    if !(low.is_finite() && high.is_finite()) || (high - low).abs() <= f64::EPSILON {
        return None;
    }
    let tolerance = 1.0e-8 * scale.max(1.0);
    let straight = (1..4).all(|sample| {
        let parameter = low + (high - low) * sample as f64 / 4.0;
        let point = curve.evaluate(parameter);
        let relative = point - start;
        let projection = relative - direction * (relative.dot(direction) / length_squared);
        projection.magnitude() <= tolerance
    });
    straight.then_some((start, end))
}

enum Intersection {
    None,
    Point {
        point: Point3,
        outer_parameter: f64,
        inner_parameter: f64,
    },
    Unsupported,
}

fn segment_intersection(
    outer: (Point3, Point3),
    inner: (Point3, Point3),
    normal: Vector3,
    scale: f64,
) -> Intersection {
    let (p0, p1) = outer;
    let (q0, q1) = inner;
    let r = p1 - p0;
    let s = q1 - q0;
    let r_length = r.magnitude();
    let s_length = s.magnitude();
    if r_length <= TOLERANCE || s_length <= TOLERANCE {
        return Intersection::None;
    }
    let denominator = normal.dot(r.cross(s));
    let scale_denominator = normal.magnitude() * r_length * s_length;
    if denominator.abs() <= 1.0e-10 * scale_denominator {
        let tolerance = 1.0e-8 * scale.max(1.0);
        let r_unit = r / r_length;
        let distance = |point: Point3| {
            let relative = point - p0;
            (relative - r_unit * relative.dot(r_unit)).magnitude()
        };
        if distance(q0) <= tolerance && distance(q1) <= tolerance {
            let t0 = (q0 - p0).dot(r_unit) / r_length;
            let t1 = (q1 - p0).dot(r_unit) / r_length;
            let overlap = t0.max(t1).min(1.0) - t0.min(t1).max(0.0);
            if overlap > 1.0e-8 {
                return Intersection::Unsupported;
            }
        }
        return Intersection::None;
    }
    let offset = q0 - p0;
    let outer_parameter = normal.dot(offset.cross(s)) / denominator;
    let inner_parameter = normal.dot(offset.cross(r)) / denominator;
    let tolerance = 1.0e-9;
    if outer_parameter < -tolerance
        || outer_parameter > 1.0 + tolerance
        || inner_parameter < -tolerance
        || inner_parameter > 1.0 + tolerance
    {
        return Intersection::None;
    }
    let parameter = outer_parameter.clamp(0.0, 1.0);
    Intersection::Point {
        point: p0 + r * parameter,
        outer_parameter,
        inner_parameter,
    }
}

/// Detects crossings between an open face's outer and mapped inner wires.
///
/// Returns `Some(true)` when a proper crossing needs a planar arrangement,
/// `Some(false)` when the wires do not cross, and `None` when the geometry is
/// unsupported and the caller must keep the single-loop rim path.
pub(super) fn detect_rim_crossing<C>(
    outer_wire: &Wire<Point3, C>,
    inner_wire: &Wire<Point3, C>,
    normal: Vector3,
    scale: f64,
    splits: &mut SplitMap<C>,
) -> Option<bool>
where
    C: ParametricCurve3D<Point = Point3> + BoundedCurve<Point = Point3> + Clone,
{
    let outer_edges: Vec<Edge<Point3, C>> = outer_wire.iter().cloned().collect();
    let inner_edges: Vec<Edge<Point3, C>> = inner_wire.iter().cloned().collect();
    let outer_segments: Vec<(Point3, Point3)> = outer_edges
        .iter()
        .map(|edge| straight_segment(edge, scale))
        .collect::<Option<_>>()?;
    let inner_segments: Vec<(Point3, Point3)> = inner_edges
        .iter()
        .map(|edge| straight_segment(edge, scale))
        .collect::<Option<_>>()?;
    let mut pending: SplitMap<C> = Vec::new();
    let mut crossing = false;
    for (outer_index, &outer_segment) in outer_segments.iter().enumerate() {
        for (inner_index, &inner_segment) in inner_segments.iter().enumerate() {
            match segment_intersection(outer_segment, inner_segment, normal, scale) {
                Intersection::None => {}
                Intersection::Unsupported => return None,
                Intersection::Point {
                    point,
                    outer_parameter,
                    inner_parameter,
                } => {
                    let parameter_tolerance = 1.0e-8;
                    let outer_interior = outer_parameter > parameter_tolerance
                        && outer_parameter < 1.0 - parameter_tolerance;
                    let inner_interior = inner_parameter > parameter_tolerance
                        && inner_parameter < 1.0 - parameter_tolerance;
                    if outer_interior || inner_interior {
                        crossing = true;
                    }
                    if outer_interior {
                        record_split(&mut pending, &outer_edges[outer_index], point);
                    }
                    if inner_interior {
                        record_split(&mut pending, &inner_edges[inner_index], point);
                    }
                }
            }
        }
    }
    if crossing {
        for (id, record) in pending {
            if let Some((_, existing)) = splits.iter_mut().find(|(known, _)| *known == id) {
                existing.points.extend(record.points);
            } else {
                splits.push((id, record));
            }
        }
        Some(true)
    } else {
        Some(false)
    }
}

/// Builds the per-edge split chains shared by every face incident to a split.
pub(super) fn build_split_chains<C>(splits: SplitMap<C>, scale: f64) -> Result<SplitChains<C>>
where
    C: From<Line<Point3>>,
{
    let mut entries = Vec::with_capacity(splits.len());
    let mut welded: Vec<(Point3, Vertex<Point3>)> = Vec::new();
    for (id, record) in splits {
        let representative = record.representative.absolute_clone();
        let start_vertex = representative.absolute_front().clone();
        let end_vertex = representative.absolute_back().clone();
        let start = start_vertex.point();
        let end = end_vertex.point();
        let mut points: Vec<(f64, Point3)> = record
            .points
            .into_iter()
            .filter(|(fraction, _)| *fraction > 1.0e-9 && *fraction < 1.0 - 1.0e-9)
            .collect();
        points.sort_by(|left, right| left.0.total_cmp(&right.0));
        let tolerance = 1.0e-8 * scale.max(1.0);
        let mut deduped: Vec<(f64, Point3)> = Vec::new();
        for (fraction, point) in points {
            let duplicate = deduped.last().is_some_and(|(previous, existing)| {
                (fraction - previous).abs() <= 1.0e-9 || existing.distance(point) <= tolerance
            });
            if !duplicate {
                deduped.push((fraction, point));
            }
        }
        let mut vertices: Vec<Vertex<Point3>> = vec![start_vertex];
        let mut locations: Vec<Point3> = vec![start];
        for (_, point) in deduped {
            let vertex = match welded
                .iter()
                .find(|(existing, _)| existing.distance(point) <= tolerance)
            {
                Some((_, vertex)) => vertex.clone(),
                None => {
                    let vertex = Vertex::new(point);
                    welded.push((point, vertex.clone()));
                    vertex
                }
            };
            vertices.push(vertex);
            locations.push(point);
        }
        vertices.push(end_vertex);
        locations.push(end);
        let segments: Vec<Edge<Point3, C>> = locations
            .windows(2)
            .zip(vertices.windows(2))
            .map(|(points, ends)| {
                Edge::try_new(&ends[0], &ends[1], C::from(Line(points[0], points[1])))
            })
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| "degenerate split edge")?;
        entries.push((id, segments));
    }
    Ok(SplitChains { entries })
}

pub(super) fn expand_wire<C>(
    wire: &Wire<Point3, C>,
    chains: &SplitChains<C>,
) -> Vec<Edge<Point3, C>>
where
    C: Clone,
{
    wire.iter()
        .flat_map(|edge| match chains.get(edge.id()) {
            Some(chain) if edge.orientation() => chain.clone(),
            Some(chain) => chain.iter().rev().map(Edge::inverse).collect::<Vec<_>>(),
            None => vec![edge.clone()],
        })
        .collect()
}

pub(super) fn rebuild_face<C, S>(
    face: &Face<Point3, C, S>,
    chains: &SplitChains<C>,
) -> Result<Face<Point3, C, S>>
where
    C: Clone,
    S: Clone,
{
    let wires: Vec<Wire<Point3, C>> = face
        .absolute_boundaries()
        .iter()
        .map(|wire| expand_wire(wire, chains).into())
        .collect();
    let mut rebuilt = Face::try_new(wires, face.surface()).map_err(|_| "invalid split face")?;
    if !face.orientation() {
        rebuilt.invert();
    }
    Ok(rebuilt)
}

struct PlanarHalfEdge<C> {
    edge: Edge<Point3, C>,
    from: usize,
    to: usize,
    angle: f64,
}

#[derive(Clone, Copy)]
struct Point2 {
    x: f64,
    y: f64,
}

impl Point2 {
    fn subtract(self, other: Self) -> Self {
        Self {
            x: self.x - other.x,
            y: self.y - other.y,
        }
    }

    fn cross(self, other: Self) -> f64 {
        self.x * other.y - self.y * other.x
    }
}

fn weld_vertex(vertices: &mut Vec<Point2>, point: Point2, tolerance: f64) -> usize {
    if let Some(index) = vertices.iter().position(|existing| {
        let delta = existing.subtract(point);
        delta.x * delta.x + delta.y * delta.y <= tolerance * tolerance
    }) {
        index
    } else {
        vertices.push(point);
        vertices.len() - 1
    }
}

fn point_in_polygon(polygon: &[Point2], point: Point2) -> bool {
    let count = polygon.len();
    (0..count)
        .map(|index| {
            let a = polygon[index];
            let b = polygon[(index + 1) % count];
            let crosses = (a.y > point.y) != (b.y > point.y);
            if !crosses {
                return false;
            }
            let x = a.x + (point.y - a.y) * (b.x - a.x) / (b.y - a.y);
            x > point.x
        })
        .filter(|inside| *inside)
        .count()
        % 2
        == 1
}

fn loop_polygon<C>(
    wire: &Wire<Point3, C>,
    chains: &SplitChains<C>,
    frame: (Point3, Vector3, Vector3),
) -> Vec<Point2>
where
    C: Clone,
{
    let (origin, u_axis, v_axis) = frame;
    expand_wire(wire, chains)
        .iter()
        .map(|edge| {
            let relative = edge.front().point() - origin;
            Point2 {
                x: relative.dot(u_axis),
                y: relative.dot(v_axis),
            }
        })
        .collect()
}

fn frame_of(origin: Point3, normal: Vector3) -> (Point3, Vector3, Vector3) {
    let normal = normal.normalize();
    let reference = if normal.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u_axis = normal.cross(reference).normalize();
    let v_axis = normal.cross(u_axis).normalize();
    (origin, u_axis, v_axis)
}

/// Builds the planar rim faces for one open-face boundary wire.
pub(super) fn build_planar_rim_faces<C, S>(
    outer_wire: &Wire<Point3, C>,
    inner_wire: &Wire<Point3, C>,
    surface: S,
    plane_normal: Vector3,
    orientation: bool,
    chains: &SplitChains<C>,
    scale: f64,
) -> Result<Vec<Face<Point3, C, S>>>
where
    C: Clone,
    S: Clone,
{
    let origin = outer_wire
        .iter()
        .next()
        .map(|edge| edge.front().point())
        .ok_or("empty rim wire")?;
    let frame = frame_of(origin, plane_normal);
    let (frame_origin, u_axis, v_axis) = frame;
    let project = |point: Point3| {
        let relative = point - frame_origin;
        Point2 {
            x: relative.dot(u_axis),
            y: relative.dot(v_axis),
        }
    };
    let outer_polygon = loop_polygon(outer_wire, chains, frame);
    let inner_polygon = loop_polygon(inner_wire, chains, frame);
    let tolerance = 1.0e-8 * scale.max(1.0);
    let mut vertices: Vec<Point2> = Vec::new();
    let all_edges: Vec<Edge<Point3, C>> = expand_wire(outer_wire, chains)
        .into_iter()
        .chain(expand_wire(inner_wire, chains))
        .collect();
    let mut halves: Vec<PlanarHalfEdge<C>> = Vec::new();
    for edge in all_edges {
        let a = project(edge.front().point());
        let b = project(edge.back().point());
        if (b.x - a.x).abs() <= tolerance && (b.y - a.y).abs() <= tolerance {
            continue;
        }
        let from = weld_vertex(&mut vertices, a, tolerance);
        let to = weld_vertex(&mut vertices, b, tolerance);
        halves.push(PlanarHalfEdge {
            edge: edge.clone(),
            from,
            to,
            angle: (b.y - a.y).atan2(b.x - a.x),
        });
        halves.push(PlanarHalfEdge {
            edge: edge.inverse(),
            from: to,
            to: from,
            angle: (a.y - b.y).atan2(a.x - b.x),
        });
    }
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); vertices.len()];
    for (index, half) in halves.iter().enumerate() {
        outgoing[half.from].push(index);
    }
    for list in outgoing.iter_mut() {
        list.sort_by(|left, right| {
            halves[*left]
                .angle
                .total_cmp(&halves[*right].angle)
                .then_with(|| left.cmp(right))
        });
    }
    let next: Vec<usize> = halves
        .iter()
        .enumerate()
        .map(|(index, half)| {
            let twin = index ^ 1;
            let at_target = &outgoing[half.to];
            let position = at_target
                .iter()
                .position(|candidate| *candidate == twin)
                .ok_or("rim graph twin missing")?;
            let previous = (position + at_target.len() - 1) % at_target.len();
            Ok(at_target[previous])
        })
        .collect::<Result<_>>()?;
    let mut visited = vec![false; halves.len()];
    let mut faces = Vec::new();
    let area_tolerance = 1.0e-12 * scale * scale;
    for start in 0..halves.len() {
        if visited[start] {
            continue;
        }
        let mut cycle = Vec::new();
        let mut here = start;
        loop {
            if visited[here] && here != start {
                return Err("rim cycle traversal collided");
            }
            visited[here] = true;
            cycle.push(here);
            here = next[here];
            if here == start {
                break;
            }
            if cycle.len() > halves.len() {
                return Err("rim cycle traversal overflowed");
            }
        }
        let signed_area = cycle
            .iter()
            .map(|index| {
                let a = vertices[halves[*index].from];
                let b = vertices[halves[*index].to];
                a.cross(b)
            })
            .sum::<f64>()
            * 0.5;
        if signed_area <= area_tolerance {
            continue;
        }
        let probe_half = &halves[cycle[0]];
        let probe_start = vertices[probe_half.from];
        let probe_end = vertices[probe_half.to];
        let edge_delta = probe_end.subtract(probe_start);
        let edge_length = (edge_delta.x * edge_delta.x + edge_delta.y * edge_delta.y).sqrt();
        let probe_epsilon = (1.0e-6 * scale.max(1.0)).min(edge_length * 1.0e-3);
        let probe = Point2 {
            x: 0.5 * (probe_start.x + probe_end.x) - edge_delta.y / edge_length * probe_epsilon,
            y: 0.5 * (probe_start.y + probe_end.y) + edge_delta.x / edge_length * probe_epsilon,
        };
        let in_outer = point_in_polygon(&outer_polygon, probe);
        let in_inner = point_in_polygon(&inner_polygon, probe);
        if in_outer == in_inner {
            continue;
        }
        let edges: Vec<Edge<Point3, C>> = cycle
            .iter()
            .map(|index| halves[*index].edge.clone())
            .collect();
        let wire: Wire<Point3, C> = edges.into();
        let mut face =
            Face::try_new(vec![wire], surface.clone()).map_err(|_| "invalid planar rim face")?;
        // Outer-only rim cells share the open face's outward side; inner-only
        // cells bound material on the opposite side of the carrier plane.
        let cell_orientation = if in_outer { orientation } else { !orientation };
        if !cell_orientation {
            face.invert();
        }
        faces.push(face);
    }
    if faces.is_empty() {
        return Err("planar rim produced no faces");
    }
    Ok(faces)
}
