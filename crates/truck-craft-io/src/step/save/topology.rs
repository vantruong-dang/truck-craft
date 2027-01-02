use super::{Result, *};
trait StepAssociatedEntity {
    fn fmt(&self, idx: usize, formatter: &mut Formatter<'_>) -> Result;
    fn step_length(&self) -> usize;
}

impl<T> StepAssociatedEntity for T
where
    T: StepFormat + StepLength,
{
    fn fmt(&self, idx: usize, formatter: &mut Formatter<'_>) -> Result {
        StepFormat::fmt(self, idx, formatter)
    }

    fn step_length(&self) -> usize {
        StepLength::step_length(self)
    }
}

enum StepAssociatedGeometry<'a> {
    ExactParameterCurve(&'a dyn StepAssociatedEntity),
    /// Reference to an already-emitted surface entity (the adjacent face's
    /// surface). It emits nothing and claims no entity index; the enclosing
    /// `SURFACE_CURVE` argument list points at the stored index directly,
    /// instead of re-emitting the whole surface once per bounding edge.
    SurfaceRef(usize),
}

impl StepFormat for StepAssociatedGeometry<'_> {
    fn fmt(&self, idx: usize, formatter: &mut Formatter<'_>) -> Result {
        match self {
            Self::ExactParameterCurve(curve) => curve.fmt(idx, formatter),
            Self::SurfaceRef(_) => Ok(()),
        }
    }
}

impl StepLength for StepAssociatedGeometry<'_> {
    fn step_length(&self) -> usize {
        match self {
            Self::ExactParameterCurve(curve) => curve.step_length(),
            Self::SurfaceRef(_) => 0,
        }
    }
}

struct StepFace<'a, S> {
    boundaries: Vec<Vec<CompressedEdgeIndex>>,
    orientation: bool,
    surface: &'a S,
    periodic_loops: Vec<Vec<(usize, bool)>>,
    shared_surface: bool,
}

/// A synthetic closed constant-parameter circle edge written for a split
/// periodic analytic face. `axis` is the circle placement normal and
/// `ref_direction` its zero-angle direction.
struct SyntheticSemicircleEdge {
    start_vertex: usize,
    end_vertex: usize,
    center: Point3,
    axis: Vector3,
    ref_direction: Vector3,
    radius: f64,
}

struct SyntheticCircle {
    first: usize,
    second: usize,
}

struct SyntheticGeometry {
    edges_base: usize,
    edges: Vec<SyntheticSemicircleEdge>,
    vertices: Vec<Point3>,
    circle_indices: Vec<usize>,
}

impl SyntheticCircle {
    fn forward_loop_uses(&self) -> Vec<(usize, bool)> {
        vec![(self.first, true), (self.second, true)]
    }

    fn reverse_loop_uses(&self) -> Vec<(usize, bool)> {
        vec![(self.second, false), (self.first, false)]
    }
}

fn push_synthetic_circle(
    vertices: &mut Vec<Point3>,
    edges: &mut Vec<SyntheticSemicircleEdge>,
    center: Point3,
    axis: Vector3,
    ref_direction: Vector3,
    radius: f64,
) -> SyntheticCircle {
    let first_vertex = vertices.len();
    vertices.push(center + ref_direction * radius);
    let second_vertex = vertices.len();
    vertices.push(center - ref_direction * radius);
    let first = edges.len();
    edges.push(SyntheticSemicircleEdge {
        start_vertex: first_vertex,
        end_vertex: second_vertex,
        center,
        axis,
        ref_direction,
        radius,
    });
    let second = edges.len();
    edges.push(SyntheticSemicircleEdge {
        start_vertex: second_vertex,
        end_vertex: first_vertex,
        center,
        axis,
        ref_direction,
        radius,
    });
    SyntheticCircle { first, second }
}

// INVARIANT (WHY): Closed 0-boundary spherical and toroidal faces must be
// written as two analytic patch faces bounded by shared `EDGE_LOOP` circles,
// never as a degenerate `VERTEX_LOOP`, while preserving the analytic surface
// entity and face orientation across rotations, translations, and uniform
// scales; otherwise ISO-10303 boundary-loop mass integration cannot converge on
// the periodic surface. Guarded by `stage2g_c1c_step_periodic_seam`.
/// Splits a closed 0-boundary analytic sphere or torus at STEP save time into
/// two analytic faces bounded by shared `EDGE_LOOP` circles.
fn expand_periodic_face<'a, S: StepSurface>(
    face: StepFace<'a, S>,
    vertices: &mut Vec<Point3>,
    edges: &mut Vec<SyntheticSemicircleEdge>,
) -> Vec<StepFace<'a, S>> {
    if !face.boundaries.is_empty() {
        return vec![face];
    }
    let Some(periodic) = face.surface.periodic_surface() else {
        return vec![face];
    };
    match periodic {
        StepPeriodicSurface::Sphere {
            center,
            axis,
            ref_direction,
            radius,
        } => {
            let equator =
                push_synthetic_circle(vertices, edges, center, axis, ref_direction, radius);
            vec![
                StepFace {
                    boundaries: Vec::new(),
                    orientation: face.orientation,
                    surface: face.surface,
                    periodic_loops: vec![equator.forward_loop_uses()],
                    shared_surface: false,
                },
                StepFace {
                    boundaries: Vec::new(),
                    orientation: face.orientation,
                    surface: face.surface,
                    periodic_loops: vec![equator.reverse_loop_uses()],
                    shared_surface: true,
                },
            ]
        }
        StepPeriodicSurface::Torus {
            center,
            axis,
            ref_direction,
            major_radius,
            minor_radius,
        } => {
            let horn_tolerance = 1.0e-12 * (major_radius + minor_radius).max(1.0);
            if major_radius <= minor_radius + horn_tolerance {
                let first = push_synthetic_circle(
                    vertices,
                    edges,
                    center + axis * minor_radius,
                    axis,
                    ref_direction,
                    major_radius,
                );
                let second = push_synthetic_circle(
                    vertices,
                    edges,
                    center - axis * minor_radius,
                    axis,
                    ref_direction,
                    major_radius,
                );
                vec![
                    StepFace {
                        boundaries: Vec::new(),
                        orientation: face.orientation,
                        surface: face.surface,
                        periodic_loops: vec![first.forward_loop_uses(), second.reverse_loop_uses()],
                        shared_surface: false,
                    },
                    StepFace {
                        boundaries: Vec::new(),
                        orientation: face.orientation,
                        surface: face.surface,
                        periodic_loops: vec![second.forward_loop_uses(), first.reverse_loop_uses()],
                        shared_surface: true,
                    },
                ]
            } else {
                let meridian_normal = ref_direction.cross(axis).normalize();
                let first = push_synthetic_circle(
                    vertices,
                    edges,
                    center + ref_direction * major_radius,
                    meridian_normal,
                    ref_direction,
                    minor_radius,
                );
                let opposite = -ref_direction;
                let second = push_synthetic_circle(
                    vertices,
                    edges,
                    center + opposite * major_radius,
                    opposite.cross(axis).normalize(),
                    opposite,
                    minor_radius,
                );
                vec![
                    StepFace {
                        boundaries: Vec::new(),
                        orientation: face.orientation,
                        surface: face.surface,
                        periodic_loops: vec![first.reverse_loop_uses(), second.forward_loop_uses()],
                        shared_surface: false,
                    },
                    StepFace {
                        boundaries: Vec::new(),
                        orientation: face.orientation,
                        surface: face.surface,
                        periodic_loops: vec![second.reverse_loop_uses(), first.forward_loop_uses()],
                        shared_surface: true,
                    },
                ]
            }
        }
    }
}

fn loop_points<P, C>(
    vertices: &[P],
    edges: &[CompressedEdge<C>],
    samples: &[Option<Vec<Point3>>],
    wire: &[CompressedEdgeIndex],
) -> Option<Vec<Point3>>
where
    P: StepFormat + Copy,
{
    let mut points: Vec<Point3> = Vec::new();
    let push = |points: &mut Vec<Point3>, point: Point3| {
        if points
            .last()
            .is_none_or(|last| last.distance2(point) > 1.0e-24)
        {
            points.push(point);
        }
    };
    for edge_use in wire {
        let edge = edges.get(edge_use.index)?;
        let (start_index, end_index) = if edge_use.orientation {
            edge.vertices
        } else {
            (edge.vertices.1, edge.vertices.0)
        };
        let start = vertices.get(start_index)?.step_point()?;
        let end = vertices.get(end_index)?.step_point()?;
        match samples.get(edge_use.index).and_then(Option::as_ref) {
            Some(samples) if samples.len() >= 2 => {
                let first = *samples.first()?;
                let last = *samples.last()?;
                let forward = first.distance2(start) + last.distance2(end);
                let reverse = first.distance2(end) + last.distance2(start);
                if reverse < forward {
                    samples
                        .iter()
                        .rev()
                        .for_each(|point| push(&mut points, *point));
                } else {
                    samples.iter().for_each(|point| push(&mut points, *point));
                }
            }
            _ => {
                push(&mut points, start);
                push(&mut points, end);
            }
        }
    }
    if points.len() >= 2
        && points
            .first()
            .zip(points.last())
            .is_some_and(|(first, last)| first.distance2(*last) <= 1.0e-24)
    {
        points.pop();
    }
    (points.len() >= 3).then_some(points)
}

fn signed_volume_of_loops<'a, P, C, I, J>(
    vertices: &[P],
    edges: &[CompressedEdge<C>],
    faces: I,
) -> Option<f64>
where
    P: StepFormat + Copy,
    C: StepCurve,
    I: Iterator<Item = (bool, J)>,
    J: Iterator<Item = &'a [CompressedEdgeIndex]>,
{
    // Shared edges occur in two faces, so sample each boundary curve once.
    let samples = edges
        .iter()
        .map(|edge| edge.curve.step_points())
        .collect::<Vec<_>>();
    // Translate to the vertex centroid: the loop estimate is a sum of tetrahedron
    // volumes, so a distant origin would bury the volume in cancellation noise.
    let (sum, count) = vertices
        .iter()
        .filter_map(|vertex| vertex.step_point())
        .fold((Vector3::zero(), 0usize), |(sum, count), point| {
            (sum + point.to_vec(), count + 1)
        });
    let origin = match count {
        0 => Point3::origin(),
        _ => Point3::from_vec(sum / count as f64),
    };
    let mut total = 0.0;
    let mut absolute = 0.0;
    for (orientation, wires) in faces {
        let sign = if orientation { 1.0 } else { -1.0 };
        for wire in wires {
            let points = loop_points(vertices, edges, &samples, wire)?;
            let p0 = points[0] - origin;
            for index in 1..points.len() - 1 {
                let p1 = points[index] - origin;
                let p2 = points[index + 1] - origin;
                let term = sign * p0.dot(p1.cross(p2)) / 6.0;
                total += term;
                absolute += term.abs();
            }
        }
    }
    let (min, max) = vertices
        .iter()
        .filter_map(|vertex| vertex.step_point())
        .fold(
            (
                Vector3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
                Vector3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
            ),
            |(mut min, mut max), point| {
                let value = point.to_vec();
                min.x = min.x.min(value.x);
                min.y = min.y.min(value.y);
                min.z = min.z.min(value.z);
                max.x = max.x.max(value.x);
                max.y = max.y.max(value.y);
                max.z = max.z.max(value.z);
                (min, max)
            },
        );
    let diagonal = (max - min).magnitude();
    let scale = if diagonal.is_finite() && diagonal > 0.0 {
        diagonal
    } else {
        1.0
    };
    let volume_floor = 1.0e-12 * scale.powi(3);
    // Flat boundary-loop fan triangulation is only valid for all-planar shells.
    // Keep the sign only when both operands are finite, cancellation did not
    // swallow the volume, and the total magnitude clears the scale-relative
    // floor.
    if !total.is_finite()
        || !absolute.is_finite()
        || absolute <= volume_floor
        || total.abs() <= volume_floor
        || total.abs() <= 1.0e-9 * absolute
    {
        None
    } else {
        Some(total)
    }
}

/// An edge-to-geometry association captured before surface entity indices are
/// assigned. [`StepShell::from_parts`] resolves each [`Self::FaceSurface`] to a
/// [`StepAssociatedGeometry::SurfaceRef`] once the face surface indices exist,
/// so a surface is emitted once (as the face geometry) and referenced, not
/// duplicated, per bounding edge.
enum EdgeAssociationSource<'a> {
    ExactParameterCurve(&'a dyn StepAssociatedEntity),
    /// Position of the adjacent face in the shell's face list.
    FaceSurface(usize),
}

struct StepSurfaceCurve<'a, C> {
    leader: &'a C,
    associated_geometry: Vec<StepAssociatedGeometry<'a>>,
}

impl<C> StepFormat for StepSurfaceCurve<'_, C>
where
    C: StepFormat + StepLength,
{
    fn fmt(&self, idx: usize, formatter: &mut Formatter<'_>) -> Result {
        let leader_idx = idx + 1;
        let (associated_indices, _) = self.associated_geometry.iter().fold(
            (
                Vec::<usize>::with_capacity(self.associated_geometry.len()),
                leader_idx + self.leader.step_length(),
            ),
            |(mut indices, cursor), entry| match entry {
                // A referenced surface contributes the referenced index and no
                // cursor advance -- nothing new is emitted for it.
                StepAssociatedGeometry::SurfaceRef(surface_idx) => {
                    indices.push(*surface_idx);
                    (indices, cursor)
                }
                _ => {
                    indices.push(cursor);
                    (indices, cursor + StepLength::step_length(entry))
                }
            },
        );
        formatter.write_fmt(format_args!(
            "#{idx} = SURFACE_CURVE('', #{leader_idx}, {associated_geometry}, .CURVE_3D.);\n",
            associated_geometry = IndexSliceDisplay(associated_indices.iter().copied()),
        ))?;
        StepFormat::fmt(self.leader, leader_idx, formatter)?;
        self.associated_geometry
            .iter()
            .zip(associated_indices)
            .try_for_each(|(entry, entry_idx)| StepFormat::fmt(entry, entry_idx, formatter))
    }
}

impl<C> StepLength for StepSurfaceCurve<'_, C>
where
    C: StepLength,
{
    fn step_length(&self) -> usize {
        1 + self.leader.step_length()
            + self
                .associated_geometry
                .iter()
                .map(StepLength::step_length)
                .sum::<usize>()
    }
}

impl<C> StepCurve for StepSurfaceCurve<'_, C>
where
    C: StepCurve,
{
    fn same_sense(&self) -> bool {
        self.leader.same_sense()
    }

    fn step_points(&self) -> Option<Vec<Point3>> {
        self.leader.step_points()
    }
}

enum StepEdgeGeometry<'a, C> {
    Curve(&'a C),
    SurfaceCurve(StepSurfaceCurve<'a, C>),
}

impl<C> StepFormat for StepEdgeGeometry<'_, C>
where
    C: StepFormat + StepLength,
{
    fn fmt(&self, idx: usize, formatter: &mut Formatter<'_>) -> Result {
        match self {
            Self::Curve(curve) => StepFormat::fmt(curve, idx, formatter),
            Self::SurfaceCurve(curve) => StepFormat::fmt(curve, idx, formatter),
        }
    }
}

impl<C> StepLength for StepEdgeGeometry<'_, C>
where
    C: StepLength,
{
    fn step_length(&self) -> usize {
        match self {
            Self::Curve(curve) => curve.step_length(),
            Self::SurfaceCurve(curve) => curve.step_length(),
        }
    }
}

impl<C> StepCurve for StepEdgeGeometry<'_, C>
where
    C: StepCurve,
{
    fn same_sense(&self) -> bool {
        match self {
            Self::Curve(curve) => curve.same_sense(),
            Self::SurfaceCurve(curve) => curve.same_sense(),
        }
    }

    fn step_points(&self) -> Option<Vec<Point3>> {
        match self {
            Self::Curve(curve) => curve.step_points(),
            Self::SurfaceCurve(curve) => curve.step_points(),
        }
    }
}

pub(super) struct StepShell<'a, P, C, S> {
    vertices: &'a [P],
    edges: &'a [CompressedEdge<C>],
    faces: Vec<StepFace<'a, S>>,
    idx: usize,
    face_indices: Vec<usize>,
    ep_edges: usize,
    synthetic: Box<SyntheticGeometry>,
    ep_vertices: usize,
    surface_indices: Vec<usize>,
    edge_geometries: Vec<StepEdgeGeometry<'a, C>>,
    curve_indices: Vec<usize>,
    ep_points: usize,
    is_open: bool,
}

impl<'a, P, C, S> StepShell<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn new_curve3d_only(shell: &'a CompressedShell<P, C, S>, idx: usize, is_open: bool) -> Self {
        let faces = shell
            .faces
            .iter()
            .map(|face| StepFace {
                boundaries: face.boundaries.clone(),
                orientation: face.orientation,
                surface: &face.surface,
                periodic_loops: Vec::new(),
                shared_surface: false,
            })
            .collect::<Vec<_>>();
        let edge_associations = std::iter::repeat_with(Vec::<EdgeAssociationSource<'a>>::new)
            .take(shell.edges.len())
            .collect::<Vec<_>>();
        Self::from_parts(
            &shell.vertices,
            &shell.edges,
            faces,
            edge_associations,
            idx,
            is_open,
        )
    }

    fn new(shell: &'a CompressedShell<P, C, S>, idx: usize, is_open: bool) -> Self {
        let faces = shell
            .faces
            .iter()
            .map(|face| StepFace {
                boundaries: face.boundaries.clone(),
                orientation: face.orientation,
                surface: &face.surface,
                periodic_loops: Vec::new(),
                shared_surface: false,
            })
            .collect::<Vec<_>>();
        let mut edge_associations = std::iter::repeat_with(Vec::<EdgeAssociationSource<'a>>::new)
            .take(shell.edges.len())
            .collect::<Vec<_>>();
        faces.iter().enumerate().for_each(|(face_pos, face)| {
            face.boundaries.iter().for_each(|wire| {
                wire.iter().for_each(|ce| {
                    if let Some(associations) = edge_associations.get_mut(ce.index) {
                        associations.push(EdgeAssociationSource::FaceSurface(face_pos));
                    }
                });
            });
        });
        Self::from_parts(
            &shell.vertices,
            &shell.edges,
            faces,
            edge_associations,
            idx,
            is_open,
        )
    }
}

impl<'a, P, C, S> StepShell<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn new_trimmed<T>(
        shell: &'a CompressedTrimmedShell<P, C, S, T>,
        idx: usize,
        is_open: bool,
    ) -> Self
    where
        T: StepFormat + StepLength,
    {
        let faces = shell
            .faces
            .iter()
            .map(|face| StepFace {
                boundaries: face
                    .boundaries
                    .iter()
                    .map(|wire| {
                        wire.iter()
                            .map(
                                |CompressedEdgeUse {
                                     index, orientation, ..
                                 }| {
                                    CompressedEdgeIndex {
                                        index: *index,
                                        orientation: *orientation,
                                    }
                                },
                            )
                            .collect()
                    })
                    .collect(),
                orientation: face.orientation,
                surface: &face.surface,
                periodic_loops: Vec::new(),
                shared_surface: false,
            })
            .collect::<Vec<_>>();
        let mut edge_associations = std::iter::repeat_with(Vec::<EdgeAssociationSource<'a>>::new)
            .take(shell.edges.len())
            .collect::<Vec<_>>();
        shell.faces.iter().enumerate().for_each(|(face_pos, face)| {
            face.boundaries.iter().for_each(|wire| {
                wire.iter().for_each(|edge_use| {
                    let association = edge_use
                        .trim_curve
                        .as_ref()
                        .map(|trim_curve| EdgeAssociationSource::ExactParameterCurve(trim_curve))
                        .unwrap_or(EdgeAssociationSource::FaceSurface(face_pos));
                    edge_associations[edge_use.index].push(association);
                });
            });
        });
        Self::from_parts(
            &shell.vertices,
            &shell.edges,
            faces,
            edge_associations,
            idx,
            is_open,
        )
    }

    fn from_parts(
        vertices: &'a [P],
        edges: &'a [CompressedEdge<C>],
        faces: Vec<StepFace<'a, S>>,
        mut edge_associations: Vec<Vec<EdgeAssociationSource<'a>>>,
        idx: usize,
        is_open: bool,
    ) -> Self {
        let mut expanded_faces = Vec::with_capacity(faces.len());
        let mut synthetic_vertices = Vec::new();
        let mut synthetic_edges = Vec::new();
        for face in faces {
            expanded_faces.extend(expand_periodic_face(
                face,
                &mut synthetic_vertices,
                &mut synthetic_edges,
            ));
        }
        let faces = expanded_faces;
        let mut cursor = idx + 1;
        let face_indices = faces
            .iter()
            .map(|face| {
                let res = cursor;
                cursor += if !face.periodic_loops.is_empty() {
                    1 + face
                        .periodic_loops
                        .iter()
                        .map(|loops| 2 + loops.len())
                        .sum::<usize>()
                } else if face.boundaries.is_empty() {
                    // `advanced_face`, `face_bound`, `vertex_loop`,
                    // `vertex_point`, `point_on_surface`.
                    5
                } else {
                    // One `advanced_face` plus, per boundary, a `face_bound`,
                    // an `edge_loop`, and one `oriented_edge` per edge.
                    1 + face
                        .boundaries
                        .iter()
                        .map(|boundary| 2 + boundary.len())
                        .sum::<usize>()
                };
                res
            })
            .collect::<Vec<_>>();
        let ep_edges = cursor;
        let synthetic_edges_base = ep_edges + edges.len();
        cursor = synthetic_edges_base + synthetic_edges.len();
        let ep_vertices = cursor;
        cursor = ep_vertices + vertices.len() + synthetic_vertices.len();
        let mut surface_indices = Vec::with_capacity(faces.len());
        for face in &faces {
            if face.shared_surface {
                let res = match surface_indices.last() {
                    Some(&previous) => previous,
                    None => {
                        let index = cursor;
                        cursor += face.surface.step_length();
                        index
                    }
                };
                surface_indices.push(res);
            } else {
                let index = cursor;
                cursor += face.surface.step_length();
                surface_indices.push(index);
            }
        }
        let edge_geometries = edges
            .iter()
            .enumerate()
            .map(|(i, edge)| {
                let sources = std::mem::take(&mut edge_associations[i]);
                if sources.is_empty() {
                    StepEdgeGeometry::Curve(&edge.curve)
                } else {
                    // Resolve each face-surface association to a reference to
                    // that face's already-counted surface entity.
                    let associated_geometry = sources
                        .into_iter()
                        .map(|source| match source {
                            EdgeAssociationSource::ExactParameterCurve(curve) => {
                                StepAssociatedGeometry::ExactParameterCurve(curve)
                            }
                            EdgeAssociationSource::FaceSurface(face_pos) => {
                                StepAssociatedGeometry::SurfaceRef(surface_indices[face_pos])
                            }
                        })
                        .collect();
                    StepEdgeGeometry::SurfaceCurve(StepSurfaceCurve {
                        leader: &edge.curve,
                        associated_geometry,
                    })
                }
            })
            .collect::<Vec<_>>();
        let curve_indices = edge_geometries
            .iter()
            .map(|geometry| {
                let res = cursor;
                cursor += geometry.step_length();
                res
            })
            .collect::<Vec<_>>();
        let synthetic_circle_indices = synthetic_edges
            .iter()
            .map(|_| {
                let res = cursor;
                cursor += 5;
                res
            })
            .collect::<Vec<_>>();
        let ep_points = cursor;
        StepShell {
            vertices,
            edges,
            faces,
            idx,
            face_indices,
            ep_edges,
            synthetic: Box::new(SyntheticGeometry {
                edges_base: synthetic_edges_base,
                edges: synthetic_edges,
                vertices: synthetic_vertices,
                circle_indices: synthetic_circle_indices,
            }),
            ep_vertices,
            surface_indices,
            edge_geometries,
            curve_indices,
            ep_points,
            is_open,
        }
    }
}

impl<P, C, S> StepShell<'_, P, C, S>
where
    P: StepFormat + Copy,
    C: StepFormat + StepLength + StepCurve,
    S: StepFormat + StepLength + StepSurface,
{
    fn fmt_with_flip(&self, formatter: &mut Formatter<'_>, flip: bool) -> Result {
        let StepShell {
            vertices,
            edges,
            faces,
            idx,
            face_indices,
            ep_edges,
            synthetic,
            ep_vertices,
            surface_indices,
            edge_geometries,
            curve_indices,
            ep_points,
            is_open,
        } = self;
        let SyntheticGeometry {
            edges_base: synthetic_edges_base,
            edges: synthetic_edges,
            vertices: synthetic_vertices,
            circle_indices: synthetic_circle_indices,
        } = synthetic.as_ref();
        let shell_kind = match is_open {
            true => "OPEN_SHELL",
            false => "CLOSED_SHELL",
        };
        formatter.write_fmt(format_args!(
            "#{idx} = {shell_kind}('', {face_indices});\n",
            face_indices = IndexSliceDisplay(self.face_indices.clone()),
        ))?;
        faces.iter().enumerate().try_for_each(|(i, f)| {
            let idx = face_indices[i];
            let mut cursor = idx + 1;
            let face_geometry = surface_indices[i];
            let face_bounds = if !f.periodic_loops.is_empty() {
                let mut bounds = Vec::with_capacity(f.periodic_loops.len());
                for loop_uses in &f.periodic_loops {
                    bounds.push(cursor);
                    cursor += 2 + loop_uses.len();
                }
                bounds
            } else if f.boundaries.is_empty() {
                vec![cursor]
            } else {
                let closure = |b: &Vec<CompressedEdgeIndex>| {
                    let res = cursor;
                    cursor += 2 + b.len();
                    res
                };
                f.boundaries.iter().map(closure).collect()
            };
            // `advanced_face` is the AP203/AP214/AP242 canonical shell face: a
            // `face_surface` subtype placed directly into the shell instead of
            // an `oriented_face`/`face_surface` pair. The former pair's face
            // orientation is folded into `same_sense` as `orientation ==
            // surface same_sense`, so a reload rebuilds the same
            // `CompressedFace` orientation.
            formatter.write_fmt(format_args!(
                "#{idx} = ADVANCED_FACE('', {face_bound}, #{face_geometry}, {same_sense});\n",
                same_sense = BooleanDisplay((f.orientation != flip) == f.surface.same_sense()),
                face_bound = IndexSliceDisplay(face_bounds.clone()),
            ))?;
            cursor = idx + 1;
            if !f.periodic_loops.is_empty() {
                let loop_orientation = BooleanDisplay(f.orientation != flip);
                for loop_uses in &f.periodic_loops {
                    let face_bound_idx = cursor;
                    let edge_loop_idx = cursor + 1;
                    let ep_oriented_edges = cursor + 2;
                    cursor += 2 + loop_uses.len();
                    formatter.write_fmt(format_args!(
                        "#{face_bound_idx} = FACE_BOUND('', #{edge_loop_idx}, {loop_orientation});
#{edge_loop_idx} = EDGE_LOOP('', {oriented_edge_indices});\n",
                        oriented_edge_indices = IndexSliceDisplay(
                            ep_oriented_edges..ep_oriented_edges + loop_uses.len()
                        ),
                    ))?;
                    loop_uses
                        .iter()
                        .enumerate()
                        .try_for_each(|(j, &(edge, forward))| {
                            formatter.write_fmt(format_args!(
                            "#{idx} = ORIENTED_EDGE('', *, *, #{edge_element}, {orientation});\n",
                            idx = ep_oriented_edges + j,
                            edge_element = synthetic_edges_base + edge,
                            orientation = BooleanDisplay(forward),
                        ))
                        })?;
                }
            } else if f.boundaries.is_empty() {
                let face_bound_idx = cursor;
                let vertex_loop_idx = cursor + 1;
                let vertex_idx = cursor + 2;
                let vertex_geometry = cursor + 3;
                formatter.write_fmt(format_args!(
                    "#{face_bound_idx} = FACE_BOUND('', #{vertex_loop_idx}, .T.);
#{vertex_loop_idx} = VERTEX_LOOP('', #{vertex_idx});
#{vertex_idx} = VERTEX_POINT('', #{vertex_geometry});
#{vertex_geometry} = POINT_ON_SURFACE('', #{face_geometry}, 0.0, 0.0);\n"
                ))?;
            }
            f.boundaries.iter().try_for_each(|b| {
                let face_bound_idx = cursor;
                let edge_loop_idx = cursor + 1;
                let ep_oriented_edges = cursor + 2;
                cursor += 2 + b.len();
                formatter.write_fmt(format_args!(
                    "#{face_bound_idx} = FACE_BOUND('', #{edge_loop_idx}, {orientation});
#{edge_loop_idx} = EDGE_LOOP('', {oriented_edge_indices});\n",
                    // `CompressedFace::boundaries` are ABSOLUTE -- oriented
                    // about the surface's own normal -- while ISO 10303-42
                    // orients a face's loops about the FACE normal, which is
                    // the reverse when `orientation` is false. `FACE_BOUND`'s
                    // own flag is exactly the standard's way to say "reverse
                    // this loop", so emitting `f.orientation` here writes a
                    // conforming file AND round-trips through
                    // `Table::absolute_bound_orientation`, which composes the
                    // same two flags on the way back in (ledger C15).
                    //
                    // This used to be an unconditional `.T.`, which round-tripped
                    // only because the LOADER dropped the same composition.
                    orientation = BooleanDisplay(f.orientation != flip),
                    oriented_edge_indices =
                        IndexSliceDisplay(ep_oriented_edges..ep_oriented_edges + b.len()),
                ))?;
                b.iter().enumerate().try_for_each(|(j, ce)| {
                    formatter.write_fmt(format_args!(
                        "#{idx} = ORIENTED_EDGE('', *, *, #{edge_element}, {orientation});\n",
                        idx = ep_oriented_edges + j,
                        edge_element = ep_edges + ce.index,
                        orientation = if ce.orientation { ".T." } else { ".F." },
                    ))
                })
            })
        })?;
        edge_geometries
            .iter()
            .enumerate()
            .try_for_each(|(i, geometry)| {
                let same_sense = if geometry.same_sense() { ".T." } else { ".F." };
                formatter.write_fmt(format_args!(
                    "#{idx} = EDGE_CURVE('', #{edge_start}, #{edge_end}, #{edge_geometry}, {same_sense});\n",
                    idx = ep_edges + i,
                    edge_start = ep_vertices + edges[i].vertices.0,
                    edge_end = ep_vertices + edges[i].vertices.1,
                    edge_geometry = curve_indices[i],
                ))
            })?;
        synthetic_edges
            .iter()
            .enumerate()
            .try_for_each(|(i, edge)| {
                let edge_idx = synthetic_edges_base + i;
                let start_idx = ep_vertices + vertices.len() + edge.start_vertex;
                let end_idx = ep_vertices + vertices.len() + edge.end_vertex;
                let circle_idx = synthetic_circle_indices[i];
                formatter.write_fmt(format_args!(
                    "#{edge_idx} = EDGE_CURVE('', #{start_idx}, #{end_idx}, #{circle_idx}, .T.);\n"
                ))
            })?;
        (0..vertices.len() + synthetic_vertices.len()).try_for_each(|i| {
            formatter.write_fmt(format_args!(
                "#{idx} = VERTEX_POINT('', #{vertex_geometry});\n",
                idx = ep_vertices + i,
                vertex_geometry = ep_points + i,
            ))
        })?;
        faces.iter().zip(surface_indices).try_for_each(|(f, idx)| {
            if f.shared_surface {
                Ok(())
            } else {
                Display::fmt(&StepDisplay::new(&f.surface, *idx), formatter)
            }
        })?;
        edge_geometries
            .iter()
            .zip(curve_indices)
            .try_for_each(|(geometry, idx)| StepFormat::fmt(geometry, *idx, formatter))?;
        synthetic_edges
            .iter()
            .zip(synthetic_circle_indices)
            .try_for_each(|(edge, &base)| {
                let placement_idx = base + 1;
                let location_idx = base + 2;
                let axis_idx = base + 3;
                let ref_direction_idx = base + 4;
                formatter.write_fmt(format_args!(
                    "#{base} = CIRCLE('', #{placement_idx}, {radius});
#{placement_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});\n",
                    radius = FloatDisplay(edge.radius),
                ))?;
                Display::fmt(&StepDisplay::new(edge.center, location_idx), formatter)?;
                Display::fmt(
                    &StepDisplay::new(VectorAsDirection(edge.axis), axis_idx),
                    formatter,
                )?;
                Display::fmt(
                    &StepDisplay::new(VectorAsDirection(edge.ref_direction), ref_direction_idx),
                    formatter,
                )
            })?;
        vertices
            .iter()
            .enumerate()
            .try_for_each(|(i, v)| Display::fmt(&StepDisplay::new(*v, ep_points + i), formatter))?;
        synthetic_vertices
            .iter()
            .enumerate()
            .try_for_each(|(i, point)| {
                Display::fmt(
                    &StepDisplay::new(*point, ep_points + vertices.len() + i),
                    formatter,
                )
            })
    }
}

impl<P, C, S> Display for StepShell<'_, P, C, S>
where
    P: StepFormat + Copy,
    C: StepFormat + StepLength + StepCurve,
    S: StepFormat + StepLength + StepSurface,
{
    fn fmt(&self, formatter: &mut Formatter<'_>) -> Result {
        self.fmt_with_flip(formatter, false)
    }
}

impl<P, C, S> StepLength for StepShell<'_, P, C, S> {
    fn step_length(&self) -> usize {
        1 + self.ep_points + self.vertices.len() + self.synthetic.vertices.len()
            - self.face_indices[0]
    }
}

pub(super) struct StepSolid<'a, P, C, S> {
    idx: usize,
    boundaries: Vec<StepShell<'a, P, C, S>>,
}

impl<'a, P, C, S> StepSolid<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn new_curve3d_only(solid: &'a CompressedSolid<P, C, S>, idx: usize) -> Self {
        let mut cursor = idx + 1;
        let boundaries = solid
            .boundaries
            .iter()
            .map(|shell| {
                let res = StepShell::new_curve3d_only(shell, cursor, false);
                cursor += 1 + res.step_length();
                res
            })
            .collect::<Vec<_>>();
        StepSolid { idx, boundaries }
    }

    fn new(solid: &'a CompressedSolid<P, C, S>, idx: usize) -> Self {
        let mut cursor = idx + 1;
        let boundaries = solid
            .boundaries
            .iter()
            .map(|shell| {
                let res = StepShell::new(shell, cursor, false);
                cursor += 1 + res.step_length();
                res
            })
            .collect::<Vec<_>>();
        StepSolid { idx, boundaries }
    }
}

impl<'a, P, C, S> StepSolid<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn new_trimmed<T>(solid: &'a CompressedTrimmedSolid<P, C, S, T>, idx: usize) -> Self
    where
        T: StepFormat + StepLength,
    {
        let mut cursor = idx + 1;
        let boundaries = solid
            .boundaries
            .iter()
            .map(|shell| {
                let res = StepShell::new_trimmed(shell, cursor, false);
                cursor += 1 + res.step_length();
                res
            })
            .collect::<Vec<_>>();
        StepSolid { idx, boundaries }
    }
}

impl<P, C, S> Display for StepSolid<'_, P, C, S>
where
    P: StepFormat + Copy,
    C: StepFormat + StepLength + StepCurve,
    S: StepFormat + StepLength + StepSurface,
{
    // INVARIANT (WHY): Flat boundary-loop fan triangulation is invalid for
    // closed periodic analytic faces (sphere/torus, e.g. `offset-hole-sphere`)
    // and for non-planar faces with 0 or >= 2 boundary loops, because omitted
    // surface curvature and non-planar intersection loops leave residuals that
    // depend on loop starting vertex and can falsely invert every
    // `ADVANCED_FACE` and `FACE_BOUND` in the exported STEP solid. Preserve the
    // centroid-shifted, scale-floored `signed_volume_of_loops` check only for
    // all-planar shells and single-loop non-periodic patches (such as
    // `inward_revolved_solids_still_export_positive_signed_volume`).
    // Guarded by step_curved_solid_orientation_generalized_3axis and
    // inward_revolved_solids_still_export_positive_signed_volume.
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        let StepSolid { idx, boundaries } = self;
        let mut total = 0.0;
        let mut orientation_known = true;
        for shell in boundaries {
            let has_unsafe_curved_face = shell.faces.iter().any(|face| {
                face.surface.is_closed_periodic()
                    || face.surface.is_freeform()
                    || (!face.surface.is_planar()
                        && (face.boundaries.is_empty() || face.boundaries.len() >= 2))
            });
            if has_unsafe_curved_face {
                orientation_known = false;
                break;
            }
            let faces = shell
                .faces
                .iter()
                .map(|face| (face.orientation, face.boundaries.iter().map(Vec::as_slice)));
            if let Some(volume) = signed_volume_of_loops(shell.vertices, shell.edges, faces) {
                total += volume;
            } else {
                orientation_known = false;
                break;
            }
        }
        let flip = orientation_known && total < 0.0;
        match boundaries.len() {
            0 => {
                f.pad("empty solid!")?;
                Err(std::fmt::Error)
            }
            1 => {
                let shell_idx = idx + 1;
                let step_shell = &boundaries[0];
                f.write_fmt(format_args!(
                    "#{idx} = MANIFOLD_SOLID_BREP('', #{shell_idx});\n"
                ))?;
                step_shell.fmt_with_flip(f, flip)
            }
            _ => {
                let first_shell_idx = boundaries[0].face_indices[0] - 1;
                f.write_fmt(format_args!(
                    "#{idx} = BREP_WITH_VOIDS('', #{first_shell_idx}, {other_shells});\n",
                    other_shells = IndexSliceDisplay(
                        boundaries[1..]
                            .iter()
                            .map(|step_shell| step_shell.face_indices[0] - 2)
                    ),
                ))?;
                boundaries[0].fmt_with_flip(f, flip)?;
                boundaries[1..].iter().try_for_each(|step_shell| {
                    let oriented_shell_idx = step_shell.face_indices[0] - 2;
                    let shell_idx = step_shell.face_indices[0] - 1;
                    f.write_fmt(format_args!(
                    "#{oriented_shell_idx} = ORIENTED_CLOSED_SHELL('', *, #{shell_idx}, .T.);\n",
                ))?;
                    step_shell.fmt_with_flip(f, flip)
                })
            }
        }
    }
}

impl<P, C, S> StepLength for StepSolid<'_, P, C, S> {
    fn step_length(&self) -> usize {
        let b = &self.boundaries;
        match b.len() {
            0 => 0,
            1 => 1 + b[0].step_length(),
            _ => b.len() + b.iter().map(StepLength::step_length).sum::<usize>(),
        }
    }
}

pub(super) enum PreStepModel<'a, P, C, S> {
    /// shell based surface model
    Shell(StepShell<'a, P, C, S>),
    /// solid model
    Solid(StepSolid<'a, P, C, S>),
}

impl<'a, P, C, S> From<&'a CompressedShell<P, C, S>> for PreStepModel<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn from(shell: &'a CompressedShell<P, C, S>) -> Self {
        Self::Shell(StepShell::new(shell, 17, true))
    }
}

impl<'a, P, C, S> From<&'a CompressedSolid<P, C, S>> for PreStepModel<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn from(solid: &'a CompressedSolid<P, C, S>) -> Self {
        Self::Solid(StepSolid::new(solid, 16))
    }
}

impl<'a, P, C, S, T> From<&'a CompressedTrimmedShell<P, C, S, T>> for PreStepModel<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
    T: StepFormat + StepLength,
{
    fn from(shell: &'a CompressedTrimmedShell<P, C, S, T>) -> Self {
        Self::Shell(StepShell::new_trimmed(shell, 17, true))
    }
}

impl<'a, P, C, S, T> From<&'a CompressedTrimmedSolid<P, C, S, T>> for PreStepModel<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
    T: StepFormat + StepLength,
{
    fn from(solid: &'a CompressedTrimmedSolid<P, C, S, T>) -> Self {
        Self::Solid(StepSolid::new_trimmed(solid, 16))
    }
}

impl<P, C, S> Display for PreStepModel<'_, P, C, S>
where
    P: StepFormat + Copy,
    C: StepFormat + StepLength + StepCurve,
    S: StepFormat + StepLength + StepSurface,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        match self {
            Self::Shell(x) => {
                f.write_fmt(format_args!(
                    "#{idx} = SHELL_BASED_SURFACE_MODEL('', (#{shell_idx}));\n",
                    idx = x.idx - 1,
                    shell_idx = x.idx
                ))?;
                Display::fmt(&x, f)
            }
            Self::Solid(x) => Display::fmt(x, f),
        }
    }
}

impl<P, C, S> StepLength for PreStepModel<'_, P, C, S> {
    fn step_length(&self) -> usize {
        match self {
            Self::Shell(x) => 1 + x.step_length(),
            Self::Solid(x) => x.step_length(),
        }
    }
}

impl<'a, P, C, S> From<&'a CompressedShell<P, C, S>> for StepModel<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn from(shell: &'a CompressedShell<P, C, S>) -> Self {
        Self(shell.into(), StepMeasurementContext::default())
    }
}

impl<'a, P, C, S> From<&'a CompressedSolid<P, C, S>> for StepModel<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn from(solid: &'a CompressedSolid<P, C, S>) -> Self {
        Self(solid.into(), StepMeasurementContext::default())
    }
}

impl<'a, P, C, S> StepModel<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    /// Creates a STEP model that exports only shared 3-dimensional edge curves.
    pub fn from_curve3d_only_shell(shell: &'a CompressedShell<P, C, S>) -> Self {
        Self(
            PreStepModel::Shell(StepShell::new_curve3d_only(shell, 17, true)),
            StepMeasurementContext::default(),
        )
    }

    /// Creates a STEP model that exports only shared 3-dimensional edge curves.
    pub fn from_curve3d_only_solid(solid: &'a CompressedSolid<P, C, S>) -> Self {
        Self(
            PreStepModel::Solid(StepSolid::new_curve3d_only(solid, 16)),
            StepMeasurementContext::default(),
        )
    }

    /// Overrides the length unit and distance accuracy written into the
    /// representation-context preamble. The default preserves millimetre
    /// lengths and a `1.0E-6` `distance_accuracy_value`.
    pub fn with_measurement_context(mut self, context: StepMeasurementContext) -> Self {
        self.1 = context;
        self
    }

    /// Returns the length unit and distance accuracy written into the preamble.
    pub fn measurement_context(&self) -> StepMeasurementContext {
        self.1
    }
}

impl<'a, P, C, S, T> From<&'a CompressedTrimmedShell<P, C, S, T>> for StepModel<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
    T: StepFormat + StepLength,
{
    fn from(shell: &'a CompressedTrimmedShell<P, C, S, T>) -> Self {
        Self(shell.into(), StepMeasurementContext::default())
    }
}

impl<'a, P, C, S, T> From<&'a CompressedTrimmedSolid<P, C, S, T>> for StepModel<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
    T: StepFormat + StepLength,
{
    fn from(solid: &'a CompressedTrimmedSolid<P, C, S, T>) -> Self {
        Self(solid.into(), StepMeasurementContext::default())
    }
}

impl<P, C, S> Display for StepModel<'_, P, C, S>
where
    P: StepFormat + Copy,
    C: StepFormat + StepLength + StepCurve,
    S: StepFormat + StepLength + StepSurface,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        let length_prefix = self.1.length_prefix;
        let accuracy = self.1.accuracy();
        f.write_fmt(format_args!(
"#1 = APPLICATION_PROTOCOL_DEFINITION('international standard', 'automotive_design', 2000, #2);
#2 = APPLICATION_CONTEXT('core data for automotive mechanical design processes');
#3 = SHAPE_DEFINITION_REPRESENTATION(#4, #10);
#4 = PRODUCT_DEFINITION_SHAPE('','', #5);
#5 = PRODUCT_DEFINITION('design','', #6, #9);
#6 = PRODUCT_DEFINITION_FORMATION('','', #7);
#7 = PRODUCT('','','', (#8));
#8 = PRODUCT_CONTEXT('', #2, 'mechanical');
#9 = PRODUCT_DEFINITION_CONTEXT('part definition', #2, 'design');
#10 = SHAPE_REPRESENTATION('', (#16), #11);
#11 = (
    GEOMETRIC_REPRESENTATION_CONTEXT(3)
    GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#15))
    GLOBAL_UNIT_ASSIGNED_CONTEXT((#12, #13, #14))
    REPRESENTATION_CONTEXT('Context #1', '3D Context with UNIT and UNCERTAINTY')
);
#12 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT({length_prefix},.METRE.) );
#13 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) );
#14 = ( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() );
#15 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({accuracy}), #12, 'distance_accuracy_value','confusion accuracy');\n"
        ))?;
        Display::fmt(&self.0, f)
    }
}

impl<P, C, S> Default for StepModels<'_, P, C, S> {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            next_idx: 16,
            measurement_context: StepMeasurementContext::default(),
        }
    }
}

impl<'a, P, C, S> StepModels<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    /// The next available entity index after all pushed models.
    pub fn next_idx(&self) -> usize {
        self.next_idx
    }

    /// Overrides the length unit and distance accuracy written into the
    /// representation-context preamble. The default preserves millimetre
    /// lengths and a `1.0E-6` `distance_accuracy_value`.
    pub fn with_measurement_context(mut self, context: StepMeasurementContext) -> Self {
        self.measurement_context = context;
        self
    }

    /// Returns the length unit and distance accuracy written into the preamble.
    pub fn measurement_context(&self) -> StepMeasurementContext {
        self.measurement_context
    }
    /// push a shell to step models
    pub fn push_shell(&mut self, shell: &'a CompressedShell<P, C, S>) {
        let model = PreStepModel::Shell(StepShell::new(shell, self.next_idx + 1, true));
        self.next_idx += model.step_length();
        self.models.push(model)
    }
    /// push a solid to step models
    pub fn push_solid(&mut self, solid: &'a CompressedSolid<P, C, S>) {
        let model = PreStepModel::Solid(StepSolid::new(solid, self.next_idx));
        self.next_idx += model.step_length();
        self.models.push(model)
    }

    /// Pushes a shell while exporting only shared 3-dimensional edge curves.
    pub fn push_curve3d_only_shell(&mut self, shell: &'a CompressedShell<P, C, S>) {
        let model =
            PreStepModel::Shell(StepShell::new_curve3d_only(shell, self.next_idx + 1, true));
        self.next_idx += model.step_length();
        self.models.push(model)
    }

    /// Pushes a solid while exporting only shared 3-dimensional edge curves.
    pub fn push_curve3d_only_solid(&mut self, solid: &'a CompressedSolid<P, C, S>) {
        let model = PreStepModel::Solid(StepSolid::new_curve3d_only(solid, self.next_idx));
        self.next_idx += model.step_length();
        self.models.push(model)
    }
}

impl<'a, P, C, S> StepModels<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    /// Pushes a trimmed shell to step models.
    pub fn push_trimmed_shell<T>(&mut self, shell: &'a CompressedTrimmedShell<P, C, S, T>)
    where
        T: StepFormat + StepLength,
    {
        let model = PreStepModel::Shell(StepShell::new_trimmed(shell, self.next_idx + 1, true));
        self.next_idx += model.step_length();
        self.models.push(model)
    }

    /// Pushes a trimmed solid to step models.
    pub fn push_trimmed_solid<T>(&mut self, solid: &'a CompressedTrimmedSolid<P, C, S, T>)
    where
        T: StepFormat + StepLength,
    {
        let model = PreStepModel::Solid(StepSolid::new_trimmed(solid, self.next_idx));
        self.next_idx += model.step_length();
        self.models.push(model)
    }
}

impl<'a, P, C, S> FromIterator<&'a CompressedShell<P, C, S>> for StepModels<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn from_iter<T: IntoIterator<Item = &'a CompressedShell<P, C, S>>>(iter: T) -> Self {
        let mut next_idx = 16;
        let models = iter
            .into_iter()
            .map(|shell| {
                let model = PreStepModel::Shell(StepShell::new(shell, next_idx + 1, true));
                next_idx += model.step_length();
                model
            })
            .collect();
        Self {
            models,
            next_idx,
            measurement_context: StepMeasurementContext::default(),
        }
    }
}

impl<'a, P, C, S> FromIterator<&'a CompressedSolid<P, C, S>> for StepModels<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
{
    fn from_iter<T: IntoIterator<Item = &'a CompressedSolid<P, C, S>>>(iter: T) -> Self {
        let mut next_idx = 16;
        let models = iter
            .into_iter()
            .map(|solid| {
                let model = PreStepModel::Solid(StepSolid::new(solid, next_idx));
                next_idx += model.step_length();
                model
            })
            .collect();
        Self {
            models,
            next_idx,
            measurement_context: StepMeasurementContext::default(),
        }
    }
}

impl<'a, P, C, S, U> FromIterator<&'a CompressedTrimmedShell<P, C, S, U>>
    for StepModels<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
    U: StepFormat + StepLength,
{
    fn from_iter<T: IntoIterator<Item = &'a CompressedTrimmedShell<P, C, S, U>>>(iter: T) -> Self {
        let mut next_idx = 16;
        let models = iter
            .into_iter()
            .map(|shell| {
                let model = PreStepModel::Shell(StepShell::new_trimmed(shell, next_idx + 1, true));
                next_idx += model.step_length();
                model
            })
            .collect();
        Self {
            models,
            next_idx,
            measurement_context: StepMeasurementContext::default(),
        }
    }
}

impl<'a, P, C, S, U> FromIterator<&'a CompressedTrimmedSolid<P, C, S, U>>
    for StepModels<'a, P, C, S>
where
    P: Copy,
    C: StepLength,
    S: StepLength + StepSurface,
    U: StepFormat + StepLength,
{
    fn from_iter<T: IntoIterator<Item = &'a CompressedTrimmedSolid<P, C, S, U>>>(iter: T) -> Self {
        let mut next_idx = 16;
        let models = iter
            .into_iter()
            .map(|solid| {
                let model = PreStepModel::Solid(StepSolid::new_trimmed(solid, next_idx));
                next_idx += model.step_length();
                model
            })
            .collect();
        Self {
            models,
            next_idx,
            measurement_context: StepMeasurementContext::default(),
        }
    }
}

impl<P, C, S> Display for StepModels<'_, P, C, S>
where
    P: StepFormat + Copy,
    C: StepFormat + StepLength + StepCurve,
    S: StepFormat + StepLength + StepSurface,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        f.pad(
"#1 = APPLICATION_PROTOCOL_DEFINITION('international standard', 'automotive_design', 2000, #2);
#2 = APPLICATION_CONTEXT('core data for automotive mechanical design processes');
#3 = SHAPE_DEFINITION_REPRESENTATION(#4, #10);
#4 = PRODUCT_DEFINITION_SHAPE('','', #5);
#5 = PRODUCT_DEFINITION('design','', #6, #9);
#6 = PRODUCT_DEFINITION_FORMATION('','', #7);
#7 = PRODUCT('','','', (#8));
#8 = PRODUCT_CONTEXT('', #2, 'mechanical');
#9 = PRODUCT_DEFINITION_CONTEXT('part definition', #2, 'design');\n")?;
        let models_slice = IndexSliceDisplay(self.models.iter().map(|model| match model {
            PreStepModel::Shell(x) => x.idx - 1,
            PreStepModel::Solid(x) => x.idx,
        }));
        f.write_fmt(format_args!(
            "#10 = ADVANCED_BREP_SHAPE_REPRESENTATION('', {models_slice}, #11);\n"
        ))?;
        let length_prefix = self.measurement_context.length_prefix;
        let accuracy = self.measurement_context.accuracy();
        f.write_fmt(format_args!("#11 = (
    GEOMETRIC_REPRESENTATION_CONTEXT(3) 
    GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#15))
    GLOBAL_UNIT_ASSIGNED_CONTEXT((#12, #13, #14))
    REPRESENTATION_CONTEXT('Context #1', '3D Context with UNIT and UNCERTAINTY')
);
#12 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT({length_prefix},.METRE.) );
#13 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) );
#14 = ( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() );
#15 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({accuracy}), #12, 'distance_accuracy_value','confusion accuracy');\n"
        ))?;
        self.models
            .iter()
            .try_for_each(|model| Display::fmt(model, f))
    }
}
