//! Global shell orientation repair driven by generalized winding numbers.
//!
//! [`normalize_shell_orientation`](crate::normalize_shell_orientation) makes
//! neighbouring faces agree with each other, but it cannot decide which side is
//! the outside: a shell whose faces are all flipped is just as consistent. This
//! pass settles that question with the Antipodal generalized winding number:
//! for an outward oriented component a point just inside a face has winding
//! `+1` and a point just outside has `0`; for an inward oriented component the
//! two swap sign.
//!
//! The decision is made per connected component, by a majority vote over clean
//! probe points sampled well inside each face (away from the face boundary),
//! and then applied to every face of that component at once. Flipping faces
//! individually from their own probes would tear a component apart at the
//! first noisy probe; a component is the smallest unit that can be reoriented
//! without changing its topology.

use super::*;
use std::collections::{BTreeMap, VecDeque};
use truck_craft_geometry::prelude::WindingMesh;
use truck_craft_meshing::tessellation::{
    MeshableShape, MeshableSurface, PolylineableCurve, TessellationOptions,
};

/// Report from [`orient_shell_gwn`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct WindingOrientation {
    /// Whether at least one face orientation was flipped.
    pub flipped: bool,
    /// Median winding number just inside the shell before repair.
    pub inside_winding: f64,
    /// Median winding number just outside the shell before repair.
    pub outside_winding: f64,
    /// Number of faces that contributed a probe pair.
    pub probes: usize,
}

impl WindingOrientation {
    fn unchanged() -> Self {
        Self {
            flipped: false,
            inside_winding: f64::NAN,
            outside_winding: f64::NAN,
            probes: 0,
        }
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    match values.len() {
        0 => f64::NAN,
        length if length % 2 == 1 => values[length / 2],
        length => 0.5 * (values[length / 2 - 1] + values[length / 2]),
    }
}

fn point_segment_distance(point: Point3, start: Point3, end: Point3) -> f64 {
    let direction = end - start;
    let length2 = direction.magnitude2();
    if length2 <= 0.0 {
        return point.distance(start);
    }
    let t = ((point - start).dot(direction) / length2).clamp(0.0, 1.0);
    point.distance(start + direction * t)
}

/// Picks one clean probe frame for a triangulated face: the triangle with the
/// largest clearance from the face's own boundary edges. Sampling far from the
/// boundary keeps the `delta` offsets clear of the face edges and of the
/// neighbouring faces' boundary integrals.
fn clean_face_frame(mesh: &PolygonMesh, flip: bool) -> Option<(Point3, Vector3)> {
    let positions = mesh.positions();
    if positions.is_empty() {
        return None;
    }
    let triangles: Vec<[usize; 3]> = mesh
        .faces()
        .triangle_iter()
        .map(|triangle| triangle.map(|vertex| vertex.pos))
        .collect();
    if triangles.is_empty() {
        return None;
    }
    // Boundary edges of the face mesh: undirected edges occurring once.
    let mut edge_counts = BTreeMap::<(usize, usize), usize>::new();
    for triangle in &triangles {
        for k in 0..3 {
            let a = triangle[k];
            let b = triangle[(k + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_default() += 1;
        }
    }
    let boundary_edges: Vec<(Point3, Point3)> = edge_counts
        .iter()
        .filter(|(_, count)| **count == 1)
        .map(|(&(a, b), _)| (positions[a], positions[b]))
        .collect();
    let mut best: Option<(f64, f64, Point3, Vector3)> = None;
    for triangle in triangles {
        let [ia, ib, ic] = if flip {
            [triangle[0], triangle[2], triangle[1]]
        } else {
            triangle
        };
        let (a, b, c) = (positions[ia], positions[ib], positions[ic]);
        let normal = (b - a).cross(c - a);
        let length = normal.magnitude();
        if !(length.is_finite() && length > 0.0) {
            continue;
        }
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        let clearance = boundary_edges
            .iter()
            .map(|&(start, end)| point_segment_distance(centroid, start, end))
            .fold(f64::INFINITY, f64::min);
        let clearance = if boundary_edges.is_empty() {
            length
        } else {
            clearance
        };
        let replace = match best {
            None => true,
            Some((best_clearance, best_area, _, _)) => {
                clearance > best_clearance || (clearance == best_clearance && length > best_area)
            }
        };
        if replace {
            best = Some((clearance, length, centroid, normal / length));
        }
    }
    best.map(|(_, _, centroid, normal)| (centroid, normal))
}

/// Connected components of the compressed shell's faces over shared edges.
fn face_components<C, S>(shell: &CompressedShell<Point3, C, S>) -> Vec<Vec<usize>> {
    let mut edge_faces: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (face_index, face) in shell.faces.iter().enumerate() {
        for wire in &face.boundaries {
            for edge in wire {
                edge_faces.entry(edge.index).or_default().push(face_index);
            }
        }
    }
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); shell.faces.len()];
    for faces in edge_faces.values() {
        for &a in faces {
            for &b in faces {
                if a != b {
                    adjacency[a].push(b);
                }
            }
        }
    }
    for neighbours in &mut adjacency {
        neighbours.sort_unstable();
        neighbours.dedup();
    }
    let mut visited = vec![false; shell.faces.len()];
    let mut components = Vec::new();
    for seed in 0..shell.faces.len() {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        let mut queue = VecDeque::from([seed]);
        let mut component = Vec::new();
        while let Some(face) = queue.pop_front() {
            component.push(face);
            for &other in &adjacency[face] {
                if !visited[other] {
                    visited[other] = true;
                    queue.push_back(other);
                }
            }
        }
        component.sort_unstable();
        components.push(component);
    }
    components
}

fn shell_flips<C, S>(
    shell: &CompressedShell<Point3, C, S>,
    tolerance: f64,
) -> (Vec<bool>, WindingOrientation)
where
    C: PolylineableCurve + ParameterBoundary2D<S>,
    S: MeshableSurface,
{
    let unchanged = || {
        (
            vec![false; shell.faces.len()],
            WindingOrientation::unchanged(),
        )
    };
    if !tolerance.is_finite() || tolerance <= 0.0 || shell.faces.is_empty() {
        return unchanged();
    }
    let meshed = shell.triangulation_with_options(TessellationOptions {
        tolerance,
        repair_collapsed_poles: false,
        ..Default::default()
    });
    let mut vertices: Vec<Point3> = Vec::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    let mut frames: Vec<Option<(Point3, Vector3)>> = Vec::with_capacity(shell.faces.len());
    for face in &meshed.faces {
        let Some(mesh) = &face.surface else {
            frames.push(None);
            continue;
        };
        let base = vertices.len();
        vertices.extend_from_slice(mesh.positions());
        let flip = !face.orientation;
        for triangle in mesh.faces().triangle_iter() {
            let [a, b, c] = triangle.map(|vertex| base + vertex.pos);
            triangles.push(if flip { [a, c, b] } else { [a, b, c] });
        }
        frames.push(clean_face_frame(mesh, flip));
    }
    if triangles.is_empty() || frames.iter().all(Option::is_none) {
        return unchanged();
    }
    let mesh = WindingMesh::new(&vertices, &triangles);
    let bounds: BoundingBox<Point3> = vertices.iter().copied().collect();
    let span = bounds.diameter();
    let delta = (span * 1.0e-4).max(tolerance).max(1.0e-9);
    let mut face_probes: Vec<Option<(f64, f64)>> = Vec::with_capacity(frames.len());
    for frame in &frames {
        let Some((centroid, normal)) = frame else {
            face_probes.push(None);
            continue;
        };
        let behind = mesh.winding_number(*centroid - *normal * delta);
        let ahead = mesh.winding_number(*centroid + *normal * delta);
        if !behind.is_finite() || !ahead.is_finite() {
            face_probes.push(None);
            continue;
        }
        // The face normal follows the face orientation, so it can point into
        // the shell: the inside probe is the side with the larger |winding|.
        face_probes.push(Some(if behind.abs() >= ahead.abs() {
            (behind, ahead)
        } else {
            (ahead, behind)
        }));
    }
    let components = face_components(shell);
    let mut flips = vec![false; shell.faces.len()];
    let mut all_inside: Vec<f64> = Vec::new();
    let mut all_outside: Vec<f64> = Vec::new();
    let mut probe_count = 0usize;
    for component in components {
        let mut inside = Vec::new();
        let mut outside = Vec::new();
        for &face_index in &component {
            if let Some((in_value, out_value)) = face_probes[face_index] {
                inside.push(in_value);
                outside.push(out_value);
            }
        }
        if inside.is_empty() {
            continue;
        }
        probe_count += inside.len();
        all_inside.extend_from_slice(&inside);
        all_outside.extend_from_slice(&outside);
        // Majority vote over the whole connected component, never per face.
        if median(&mut inside) < -0.5 {
            for &face_index in &component {
                flips[face_index] = true;
            }
        }
    }
    if probe_count == 0 {
        return unchanged();
    }
    let inside_winding = median(&mut all_inside);
    let outside_winding = median(&mut all_outside);
    let flipped = flips.iter().any(|flip| *flip);
    (
        flips,
        WindingOrientation {
            flipped,
            inside_winding,
            outside_winding,
            probes: probe_count,
        },
    )
}

/// Restores the global outward orientation of `shell` using the generalized
/// winding number, and reports the evidence it used.
///
/// The shell is tessellated once at `tolerance`; every face contributes one
/// clean probe pair from a triangle interior far from the face boundary. Faces
/// are grouped into connected components (shared edges), each component is
/// classified by the median winding vote of its probes, and a component whose
/// median inside winding is below `-0.5` is flipped as a whole.
///
/// Unlike a pure edge-direction pass this tolerates open shells, since the
/// winding number is fractional rather than undefined at a gap. It does not
/// weld or otherwise change topology, and it does not reorder faces.
pub fn orient_shell_gwn<C, S>(
    shell: &mut CompressedShell<Point3, C, S>,
    tolerance: f64,
) -> WindingOrientation
where
    C: PolylineableCurve + ParameterBoundary2D<S>,
    S: MeshableSurface,
{
    let (flips, report) = shell_flips(shell, tolerance);
    shell.faces.iter_mut().zip(flips).for_each(|(face, flip)| {
        if flip {
            face.orientation = !face.orientation;
        }
    });
    report
}

/// Trimmed-shell variant of [`orient_shell_gwn`]. Face-level trims travel
/// with their face when a whole connected component is flipped.
pub fn orient_trimmed_shell_gwn<C, S, T>(
    shell: TrimmedShell<Point3, C, S, T>,
    tolerance: f64,
) -> (TrimmedShell<Point3, C, S, T>, WindingOrientation)
where
    C: PolylineableCurve + ParameterBoundary2D<S> + Clone,
    S: MeshableSurface + Clone,
    T: Clone,
{
    let plain: truck_craft_topology::Shell<Point3, C, S> = shell
        .faces()
        .iter()
        .map(|trimmed_face| trimmed_face.face().clone())
        .collect();
    let original: Vec<bool> = plain.iter().map(|face| face.orientation()).collect();
    let mut compressed = plain.compress();
    let report = orient_shell_gwn(&mut compressed, tolerance);
    if !report.flipped {
        return (shell, report);
    }
    let flips: Vec<bool> = original
        .iter()
        .zip(compressed.faces.iter())
        .map(|(before, after)| *before != after.orientation)
        .collect();
    let rebuilt = shell
        .faces()
        .iter()
        .zip(flips)
        .map(|(trimmed_face, flip)| {
            if flip {
                let mut face = trimmed_face.face().clone();
                face.invert();
                truck_craft_topology::trimmed::TrimmedFace::new(face, trimmed_face.trims().clone())
            } else {
                trimmed_face.clone()
            }
        })
        .collect();
    (rebuilt, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use truck_craft_modeling::*;
    use truck_craft_topology::compress::CompressedShell as TopologyShell;

    fn unit_cube_shell() -> TopologyShell<Point3, Curve, Surface> {
        let vertex = builder::vertex(Point3::origin());
        let edge = builder::extrude(&vertex, Vector3::unit_x());
        let face = builder::extrude(&edge, Vector3::unit_y());
        let cube: Solid = builder::extrude(&face, Vector3::unit_z());
        cube.boundaries()[0].compress()
    }

    #[test]
    fn outward_cube_is_left_alone() {
        let mut shell = unit_cube_shell();
        let report = orient_shell_gwn(&mut shell, 1.0e-2);
        assert!(report.probes >= 6, "{report:?}");
        assert!(!report.flipped, "{report:?}");
        assert!(report.inside_winding > report.outside_winding, "{report:?}");
    }

    #[test]
    fn inverted_cube_is_flipped_back() {
        let mut shell = unit_cube_shell();
        shell
            .faces
            .iter_mut()
            .for_each(|face| face.orientation = !face.orientation);
        let report = orient_shell_gwn(&mut shell, 1.0e-2);
        assert!(report.flipped, "{report:?}");
        assert!(report.inside_winding < report.outside_winding, "{report:?}");
        let second = orient_shell_gwn(&mut shell, 1.0e-2);
        assert!(
            !second.flipped,
            "second pass must see an outward shell: {second:?}"
        );
    }

    #[test]
    fn two_components_are_oriented_independently() {
        let cube_shell = |min: f64| -> TopologyShell<Point3, Curve, Surface> {
            let bounds: BoundingBox<Point3> =
                [Point3::new(min, 0.0, 0.0), Point3::new(min + 1.0, 1.0, 1.0)]
                    .into_iter()
                    .collect();
            primitive::cuboid(bounds).boundaries()[0].compress()
        };
        let left = cube_shell(0.0);
        let right = cube_shell(3.0);
        let mut shell = left.clone();
        let vertex_offset = shell.vertices.len();
        let edge_offset = shell.edges.len();
        shell.vertices.extend(right.vertices.iter().copied());
        shell.edges.extend(right.edges.iter().map(|edge| {
            let mut edge = edge.clone();
            edge.vertices.0 += vertex_offset;
            edge.vertices.1 += vertex_offset;
            edge
        }));
        let mut right_faces = right.faces.clone();
        for face in &mut right_faces {
            for wire in &mut face.boundaries {
                for edge in wire {
                    edge.index += edge_offset;
                }
            }
        }
        let left_face_count = shell.faces.len();
        shell.faces.extend(right_faces);
        let expected: Vec<bool> = shell.faces.iter().map(|face| face.orientation).collect();
        shell
            .faces
            .iter_mut()
            .skip(left_face_count)
            .for_each(|face| face.orientation = !face.orientation);
        let report = orient_shell_gwn(&mut shell, 1.0e-2);
        assert!(report.flipped, "{report:?}");
        for (index, face) in shell.faces.iter().enumerate() {
            assert_eq!(face.orientation, expected[index], "face {index}");
        }
    }
}
