//! Global shell orientation repair driven by generalized winding numbers.
//!
//! [`normalize_shell_orientation`](crate::normalize_shell_orientation) makes
//! neighbouring faces agree with each other, but it cannot decide which side is
//! the outside: a shell whose faces are all flipped is just as consistent. This
//! pass settles that global question with the Antipodal generalized winding
//! number: for an outward oriented shell a point just inside a face has winding
//! `+1` and a point just outside has `0`; for an inward oriented shell the two
//! swap sign. The winding number stays meaningful when the shell is open by a
//! microscopic gap, where an integer ray parity test would flip, which is
//! exactly the state a dirty STEP import leaves behind.

use super::*;
use monstertruck_geometry::prelude::WindingMesh;
use monstertruck_meshing::tessellation::{MeshableShape, MeshableSurface, PolylineableCurve};

/// Report from [`orient_shell_gwn`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct WindingOrientation {
    /// Whether every face orientation was flipped.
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

/// Restores the global outward orientation of `shell` using the generalized
/// winding number, and reports the evidence it used.
///
/// The shell is tessellated once at `tolerance`; for every face the largest
/// mesh triangle gives a centroid and a normal, and the winding number is
/// sampled `delta` on either side of it, where `delta` is a ten-thousandth of
/// the bounding-box diagonal (at least `tolerance`). The side with the larger
/// `|winding|` is the inside; when the median inside value is below `-0.5` the
/// whole shell is inverted. Every face orientation flag is flipped, or none
/// is.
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
    if !tolerance.is_finite() || tolerance <= 0.0 || shell.faces.is_empty() {
        return WindingOrientation::unchanged();
    }
    let meshed = shell.triangulation(tolerance);
    let mut vertices: Vec<Point3> = Vec::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    let mut frames: Vec<(Point3, Vector3)> = Vec::new();
    for face in &meshed.faces {
        let Some(mesh) = &face.surface else {
            continue;
        };
        let base = vertices.len();
        vertices.extend_from_slice(mesh.positions());
        let flip = !face.orientation;
        let mut largest: Option<(f64, [usize; 3])> = None;
        for triangle in mesh.faces().triangle_iter() {
            let [a, b, c] = triangle.map(|vertex| base + vertex.pos);
            let indexed = if flip { [a, c, b] } else { [a, b, c] };
            triangles.push(indexed);
            let [p, q, r] = indexed.map(|index| vertices[index]);
            let area = (q - p).cross(r - p).magnitude();
            if largest.is_none_or(|(known, _)| area > known) {
                largest = Some((area, indexed));
            }
        }
        if let Some((area, [p, q, r])) = largest {
            let (p, q, r) = (vertices[p], vertices[q], vertices[r]);
            let normal = (q - p).cross(r - p);
            let length = normal.magnitude();
            if area > 0.0 && length > 0.0 {
                frames.push((
                    Point3::from_vec((p.to_vec() + q.to_vec() + r.to_vec()) / 3.0),
                    normal / length,
                ));
            }
        }
    }
    if frames.is_empty() || triangles.is_empty() {
        return WindingOrientation::unchanged();
    }
    let mesh = WindingMesh::new(&vertices, &triangles);
    let bounds: BoundingBox<Point3> = vertices.iter().copied().collect();
    let span = bounds.diameter();
    let delta = (span * 1.0e-4).max(tolerance).max(1.0e-9);
    let mut inside: Vec<f64> = Vec::new();
    let mut outside: Vec<f64> = Vec::new();
    for (centroid, normal) in frames {
        let behind = mesh.winding_number(centroid - normal * delta);
        let ahead = mesh.winding_number(centroid + normal * delta);
        if !behind.is_finite() || !ahead.is_finite() {
            continue;
        }
        // The face normal follows the face orientation, so it can point into
        // the shell: the inside probe is the side with the larger |winding|.
        if behind.abs() >= ahead.abs() {
            inside.push(behind);
            outside.push(ahead);
        } else {
            inside.push(ahead);
            outside.push(behind);
        }
    }
    if inside.is_empty() {
        return WindingOrientation::unchanged();
    }
    let inside_winding = median(&mut inside);
    let outside_winding = median(&mut outside);
    let flipped = inside_winding < -0.5;
    if flipped {
        shell
            .faces
            .iter_mut()
            .for_each(|face| face.orientation = !face.orientation);
    }
    WindingOrientation {
        flipped,
        inside_winding,
        outside_winding,
        probes: inside.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monstertruck_modeling::*;
    use monstertruck_topology::compress::CompressedShell as TopologyShell;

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
}
