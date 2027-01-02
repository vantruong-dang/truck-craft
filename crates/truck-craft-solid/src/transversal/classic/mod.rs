//! Classic (0.3.2) boolean pipeline -- the self-contained default backend.
//!
//! This subtree grafts the proven upstream boolean assembly from the published
//! 0.3.2 crate. It is compiled only when the marching SSI is the active backend
//! (default features); a build with an external SSI backend never touches it
//! and runs the current `integrate` pipeline unchanged. The public entry points in
//! `transversal::integrate` cfg-dispatch `and`/`or`/`difference`/
//! `symmetric_difference` here.
//!
//! Graft-boundary adaptations vs. the 0.3.2 source (all documented inline):
//! - The Alternative intersection-curve arm is a raw
//!   `IntersectionCurve<PolylineCurve<Point3>, S, S>` (0.3.2 wrapped it with
//!   parameter polylines the pipeline never consumed).
//! - `altshell_to_shell` converts that arm back to `C` via
//!   `SurfaceCurve::with_boundaries(..).into()` (the conversion the current
//!   `ShapeOpsCurve` bound provides), not `IntersectionCurve::new(..).into()`.
//! - Failures map onto the current `ShapeOpsError` (`EmptyOutputShell` for a
//!   `None` pipeline result, `InvalidOutputShell` for a rejected solid), since
//!   the current error enum has no single `Internal` variant.

mod analytic_curves;
mod audit;
mod broad_phase;
mod coplanar;
mod curved_overlap;
mod divide_face;
mod faces_classification;
mod intersection_curve;
mod loops_store;
mod planar_faces;

pub(super) use divide_face::{
    extend_trimmed_analytic_bounds, faces_conservative_outer_bounds, faces_geometric_bounds,
};

use super::integrate::{ShapeOpsCurve, ShapeOpsError, ShapeOpsSurface};
use rustc_hash::FxHashMap as HashMap;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_topology::*;

type ClassicResult<T> = std::result::Result<T, ShapeOpsError>;

fn shell_mesh_bounds(
    shell: &Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> Option<BoundingBox<Point3>> {
    let bounds: BoundingBox<Point3> = shell
        .face_iter()
        .filter_map(|face| face.surface())
        .flat_map(|mesh| mesh.positions().to_vec())
        .collect();
    (!bounds.is_empty()).then_some(bounds)
}

fn face_mesh_bounds<C, S>(
    shell: &Shell<Point3, C, S>,
    poly: &Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> HashMap<FaceId<S>, BoundingBox<Point3>> {
    shell
        .face_iter()
        .zip(poly.face_iter())
        .filter_map(|(face, poly)| {
            let mesh = poly.surface()?;
            let bounds: BoundingBox<Point3> = mesh.positions().iter().copied().collect();
            (!bounds.is_empty()).then_some((face.id(), bounds))
        })
        .collect()
}

fn bounds_disjoint(a: &BoundingBox<Point3>, b: &BoundingBox<Point3>, margin: f64) -> bool {
    (0..3).any(|axis| {
        a.max()[axis] + margin < b.min()[axis] || b.max()[axis] + margin < a.min()[axis]
    })
}

/// Builds a winding-number mesh from a polygonal shell, welding vertices that
/// are bit-identical so shared edges cancel in the boundary integral.
fn winding_mesh_of(
    shell: &Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> Option<WindingMesh> {
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup = std::collections::BTreeMap::<[u64; 3], usize>::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    for face in shell.face_iter() {
        let mesh = face.surface()?;
        let local: Vec<usize> = mesh
            .positions()
            .iter()
            .map(|point| {
                let key = [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()];
                *lookup.entry(key).or_insert_with(|| {
                    vertices.push(*point);
                    vertices.len() - 1
                })
            })
            .collect();
        let flip = !face.orientation();
        for triangle in mesh.faces().triangle_iter() {
            let [a, b, c] = triangle.map(|vertex| local[vertex.pos]);
            triangles.push(if flip { [a, c, b] } else { [a, b, c] });
        }
    }
    Some(WindingMesh::new(&vertices, &triangles))
}

fn collect_probe_candidates(
    positions: &[Point3],
    triangles: impl IntoIterator<Item = [usize; 3]>,
    flip_normal: bool,
    out: &mut Vec<(Point3, Vector3)>,
) {
    let mut scored: Vec<(f64, Point3, Vector3)> = Vec::with_capacity(4);
    for triangle in triangles {
        let [Some(a), Some(b), Some(c)] = triangle.map(|index| positions.get(index).copied())
        else {
            continue;
        };
        let cross = (b - a).cross(c - a);
        let area = cross.magnitude();
        if !area.is_finite() || area <= f64::MIN_POSITIVE {
            continue;
        }
        let normal = cross / area;
        let normal = if flip_normal { -normal } else { normal };
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        if scored.len() < 4 {
            scored.push((area, centroid, normal));
        } else if let Some((index, _)) = scored
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
            && let Some(slot) = scored.get_mut(index)
            && area > slot.0
        {
            *slot = (area, centroid, normal);
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    out.extend(scored.into_iter().map(|(_, p, n)| (p, n)));
}

/// Interior probe points and outward normals of a face, preferring the
/// triangulation spans of that face.
fn face_probe_candidates<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
    tolerance: f64,
    existing_mesh: Option<&PolygonMesh>,
) -> Vec<(Point3, Vector3)> {
    let mut probes = Vec::new();
    if let Some(mesh) = existing_mesh {
        let positions = mesh.positions();
        collect_probe_candidates(
            positions,
            mesh.faces()
                .triangle_iter()
                .map(|triangle| triangle.map(|vertex| vertex.pos)),
            !face.orientation(),
            &mut probes,
        );
        if !probes.is_empty() {
            return probes;
        }
    }
    // Divided sub-faces have fresh ids and no cached mesh. A parameter-domain
    // interior point is much cheaper than re-tessellating every sub-face and
    // still gives a deterministic winding probe away from the trim boundary.
    let interior_probe = |point: Point3| -> (Point3, Vector3) {
        let normal = face
            .with_surface(|surface| {
                let uv = surface
                    .search_nearest_parameter(point, None, 64)
                    .or_else(|| surface.search_parameter(point, None, 64))?;
                Some(surface.normal(uv.0, uv.1))
            })
            .unwrap_or_else(Vector3::zero);
        (point, normal)
    };
    if let Some(point) = divide_face::face_interior_point(face, tolerance) {
        probes.push(interior_probe(point));
        if let Some(point) = coplanar::inner_point(face, tolerance)
            && probes[0].0.distance(point) > TOLERANCE * 4.0
        {
            probes.push(interior_probe(point));
        }
        return probes;
    }
    let shell: Shell<Point3, C, S> = std::iter::once(face.clone()).collect();
    let triangulated = triangulate_with_spans_with_options(
        &shell,
        TessellationOptions {
            tolerance: tolerance.max(TOLERANCE),
            repair_collapsed_poles: false,
            ..Default::default()
        },
    );
    let merged = triangulated.shell.to_polygon();
    let positions = merged.positions();
    let all_triangles: Vec<[usize; 3]> = merged
        .faces()
        .triangle_iter()
        .map(|triangle| triangle.map(|vertex| vertex.pos))
        .collect();
    triangulated.spans.face_triangles.iter().for_each(|span| {
        let end = span.tri_range.end.min(all_triangles.len());
        let start = span.tri_range.start.min(end);
        collect_probe_candidates(
            positions,
            all_triangles[start..end].iter().copied(),
            !face.orientation(),
            &mut probes,
        );
    });
    if probes.is_empty()
        && let Some(point) = divide_face::face_interior_point(face, tolerance)
    {
        probes.push((point, Vector3::zero()));
    }
    probes
}

/// Batch-triangulates divided sub-faces once and extracts their interior
/// triangle-centroid probes from `FaceTriangleSpan` ranges.
fn batch_probe_clouds<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    faces: &[Face<Point3, C, S>],
    tolerance: f64,
) -> HashMap<FaceId<S>, Vec<(Point3, Vector3)>> {
    let mut probes = HashMap::default();
    if faces.is_empty() {
        return probes;
    }
    let shell: Shell<Point3, C, S> = faces.iter().cloned().collect();
    let triangulated = triangulate_with_spans_with_options(
        &shell,
        TessellationOptions {
            tolerance: tolerance.max(TOLERANCE),
            repair_collapsed_poles: false,
            ..Default::default()
        },
    );
    let merged = triangulated.shell.to_polygon();
    let positions = merged.positions();
    let all_triangles: Vec<[usize; 3]> = merged
        .faces()
        .triangle_iter()
        .map(|triangle| triangle.map(|vertex| vertex.pos))
        .collect();
    let flip_by_id: HashMap<FaceId<S>, bool> = faces
        .iter()
        .map(|face| (face.id(), !face.orientation()))
        .collect();
    for span in &triangulated.spans.face_triangles {
        let end = span.tri_range.end.min(all_triangles.len());
        let start = span.tri_range.start.min(end);
        let mut local = Vec::new();
        collect_probe_candidates(
            positions,
            all_triangles[start..end].iter().copied(),
            flip_by_id.get(&span.face_id).copied().unwrap_or(false),
            &mut local,
        );
        if !local.is_empty() {
            probes.insert(span.face_id, local);
        }
    }
    probes
}

/// Squared Euclidean distance from `p` to the closed triangle `(a, b, c)`.
fn point_triangle_distance2(p: Point3, a: Point3, b: Point3, c: Point3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.magnitude2();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.magnitude2();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).magnitude2();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.magnitude2();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).magnitude2();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).magnitude2();
    }
    let denom = va + vb + vc;
    if denom.abs() <= 1.0e-30 {
        return ap.magnitude2().min(bp.magnitude2()).min(cp.magnitude2());
    }
    let v = vb / denom;
    let w = vc / denom;
    (p - (a + ab * v + ac * w)).magnitude2()
}

/// Exact curved-surface inside/outside classifier for probes within the
/// tessellation chord sagitta of a curved face on `other_shell`.
// INVARIANT (WHY): Coarse classification tessellation (`poly_tol ~ 2e-4 *
// extent`) inscribes curved faces by up to `poly_tol`, which can invert the
// polygon winding-number verdict on micro-sliver faces (such as the `2e-5`
// quadruple-bore corner triangle in `acid-4`) that lie strictly inside a curved
// cylinder, sphere, cone, torus, or NURBS face within `poly_tol`. Projecting
// the probe onto the closest trimmed face of `other_shell` and testing
// `(point - q) . outward_normal` when the closest face is curved restores exact
// B-rep side classification across all SE(3) frames and scales. Guarded by
// `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
fn classify_near_curved_surface<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
    point: Point3,
    other_shell: &Shell<Point3, C, S>,
    other_face_bounds: &HashMap<FaceId<S>, BoundingBox<Point3>>,
    other_meshes: Option<&HashMap<FaceId<S>, PolygonMesh>>,
    poly_tol: f64,
) -> Option<bool> {
    const CURVED_PROXIMITY_FACTOR: f64 = 2.0;
    const CURVED_TRIM_MARGIN_FACTOR: f64 = 3.0;
    const CURVED_NORMAL_ALIGNMENT_MIN: f64 = 0.5;
    const CURVED_SURFACE_DIST_FLOOR: f64 = TOLERANCE * 1.0e-2;
    const CURVED_TIE_TOLERANCE: f64 = TOLERANCE * 10.0;
    const NORMAL_LENGTH_FLOOR: f64 = 1.0e-12;
    let other_meshes = other_meshes?;
    let near_tol = (poly_tol * CURVED_PROXIMITY_FACTOR).max(TOLERANCE * 10.0);
    let face_bb: BoundingBox<Point3> = face.vertex_iter().map(|v| v.point()).collect();
    if face_bb.is_empty() || face_bb.diameter() > near_tol * 2.0 {
        return None;
    }
    let trim_tol = (poly_tol * CURVED_TRIM_MARGIN_FACTOR).max(TOLERANCE * 20.0);
    let trim_tol2 = trim_tol * trim_tol;
    let mut best: Option<(f64, bool, bool)> = None;
    let mut ambiguous = false;
    for other_face in other_shell.face_iter() {
        let Some(mesh) = other_meshes.get(&other_face.id()) else {
            continue;
        };
        if let Some(bb) = other_face_bounds.get(&other_face.id()) {
            let (min, max) = (bb.min(), bb.max());
            if point.x < min.x - near_tol
                || point.x > max.x + near_tol
                || point.y < min.y - near_tol
                || point.y > max.y + near_tol
                || point.z < min.z - near_tol
                || point.z > max.z + near_tol
            {
                continue;
            }
        }
        let surface = other_face.surface();
        let is_curved = !matches!(
            surface.try_into_analytic_surface_kind(),
            Some(AnalyticSurfaceKind::Plane(_))
        );
        let Some((u, v)) = surface.search_nearest_parameter(point, None, 100) else {
            continue;
        };
        let q = surface.evaluate(u, v);
        let dist = point.distance(q);
        if !dist.is_finite() || dist > near_tol || dist <= CURVED_SURFACE_DIST_FLOOR {
            continue;
        }
        let positions = mesh.positions();
        let on_trimmed_face = mesh.faces().triangle_iter().any(|tri| {
            let [a, b, c] = tri.map(|vertex| positions[vertex.pos]);
            point_triangle_distance2(q, a, b, c) <= trim_tol2
        });
        if !on_trimmed_face {
            continue;
        }
        let raw_normal = surface.normal(u, v);
        let normal_len = raw_normal.magnitude();
        if !normal_len.is_finite() || normal_len <= NORMAL_LENGTH_FLOOR {
            continue;
        }
        let outward = if other_face.orientation() {
            raw_normal / normal_len
        } else {
            -(raw_normal / normal_len)
        };
        let signed = (point - q).dot(outward);
        if signed.abs() < dist * CURVED_NORMAL_ALIGNMENT_MIN {
            continue;
        }
        let inside = signed < 0.0;
        match best {
            Some((known_dist, _, known_inside)) => {
                if dist + CURVED_TIE_TOLERANCE < known_dist {
                    best = Some((dist, is_curved, inside));
                    ambiguous = false;
                } else if (dist - known_dist).abs() <= CURVED_TIE_TOLERANCE
                    && inside != known_inside
                {
                    ambiguous = true;
                }
            }
            None => {
                best = Some((dist, is_curved, inside));
            }
        }
    }
    if ambiguous {
        return None;
    }
    best.and_then(|(_, is_curved, inside)| is_curved.then_some(inside))
}

/// Majority vote of generalized winding numbers at interior probe points,
/// with a small normal-offset pair probe for coincident faces.
fn classify_probe_cloud(
    winding: &WindingMesh,
    shift: isize,
    probes: &[(Point3, Vector3)],
    extent: f64,
) -> Option<bool> {
    let offset = (extent * 1.0e-5).max(TOLERANCE * 10.0);
    let integer_like = |value: f64| value.is_finite() && (value - value.round()).abs() <= 0.25;
    let mut inside_votes = 0usize;
    let mut outside_votes = 0usize;
    for &(point, normal) in probes {
        let value = winding.winding_number(point) + shift as f64;
        if integer_like(value) {
            if value >= 0.5 {
                inside_votes += 1;
            } else {
                outside_votes += 1;
            }
            continue;
        }
        if normal.magnitude2() <= 0.0 {
            continue;
        }
        let unit = normal.normalize();
        let body = winding.winding_number(point - unit * offset) + shift as f64;
        let outer = winding.winding_number(point + unit * offset) + shift as f64;
        if !integer_like(body) || !integer_like(outer) {
            continue;
        }
        if body >= 0.5 {
            inside_votes += 1;
        } else {
            outside_votes += 1;
        }
        if outer >= 0.5 {
            inside_votes += 1;
        } else {
            outside_votes += 1;
        }
    }
    (inside_votes + outside_votes > 0 && inside_votes != outside_votes)
        .then_some(inside_votes > outside_votes)
}

/// Signed volume of a solid measured from its own tessellation.
pub(super) fn solid_signed_volume<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
    tol: f64,
) -> f64 {
    super::deterministic::deterministic_sum(solid.boundaries().iter().map(|shell| {
        shell
            .triangulation_with_options(TessellationOptions {
                // INVARIANT (WHY): Orientation measurement must use the same
                // extent-relative tessellation floor as Boolean mesh
                // classification so a tight micro-feature retry cannot
                // tessellate a freeform operand into millions of triangles.
                // Guarded by
                // `stage2g_3_chaining_acid_audit::chaining_memory_stays_bounded`
                // and
                // `stage2f_1b_boolean_seam::root_b_acid10_micro_penetration_2e5_union`.
                tolerance: shell_classification_tolerance(shell, tol),
                repair_collapsed_poles: false,
                ..Default::default()
            })
            .to_polygon()
            .volume()
    }))
}

fn shell_classification_tolerance<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell: &Shell<Point3, C, S>,
    tol: f64,
) -> f64 {
    let mut bounds = faces_geometric_bounds(shell.face_iter());
    if bounds.is_empty() {
        for face in shell.face_iter() {
            face.with_surface(|surface| {
                let (u_range, v_range) = surface.try_range_tuple();
                let u_range = u_range.unwrap_or((0.0, 1.0));
                let v_range = v_range.unwrap_or((0.0, 1.0));
                for iu in 0..5 {
                    let u = u_range.0 + (u_range.1 - u_range.0) * (iu as f64 / 4.0);
                    for iv in 0..5 {
                        let v = v_range.0 + (v_range.1 - v_range.0) * (iv as f64 / 4.0);
                        let pt = surface.evaluate(u, v);
                        if pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite() {
                            bounds.push(pt);
                        }
                    }
                }
            });
        }
    }
    // INVARIANT (WHY): Classification-only polygon shells (`!unknown.is_empty()`)
    // never perform marching SSI; bounding their chord tolerance relative to
    // the true trimmed shell extent (including trimmed large-radius spheres and
    // tori) prevents multi-million-triangle RAM and timeout blowups when callers
    // supply `1e-4..1e-5` Boolean tolerances on large curved carriers. Guarded
    // by `stage2g_2a_ram_and_transversal::se3_rotated_torus_seam_cut_matches_canonical`
    // and `stage2g_4a_acid3_acid6_timeouts::large_sphere_high_ratio_cut_3axis_matrix`.
    let extent = if bounds.is_empty() {
        0.0
    } else {
        bounds.diameter()
    };
    tol.max(extent * 2.0e-4).max(TOLERANCE)
}

/// Divides and classifies faces from an already-computed pair of `LoopsStore`s,
/// allowing the `geometric_only = true` retry to reuse SSI curves without
/// recomputing coplanar, curved-overlap, or NURBS intersection passes.
#[allow(clippy::too_many_arguments)]
fn assemble_from_loops<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    imprinted: &Option<coplanar::Imprinted<C, S>>,
    curved: &curved_overlap::CurvedImprinted<C, S>,
    layers: coplanar::ToleranceLayers,
    tol: f64,
    poly_tol0: f64,
    poly_tol1: f64,
    poly_shell0: &mut Option<Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>>,
    poly_shell1: &mut Option<Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>>,
    loops_store0: &loops_store::LoopsStore<Point3, C>,
    loops_store1: &loops_store::LoopsStore<Point3, C>,
    has_singular: bool,
    loops_need_sew: bool,
    flat: bool,
    all_planar: bool,
    keep_and: bool,
    geometric_only: bool,
) -> Option<Shell<Point3, C, S>> {
    let has_curved_overlap = !curved.skip_pairs.is_empty();
    let cls0 = divide_face::divide_faces(shell0, loops_store0, tol, geometric_only);
    let mut cls0 = cls0?;
    let cls1 = divide_face::divide_faces(shell1, loops_store1, tol, geometric_only);
    let mut cls1 = cls1?;
    let (mut taken0, mut taken1) = match &imprinted {
        Some(found) => {
            if curved.changed {
                let r0: HashMap<FaceId<S>, _> = found
                    .overlap0
                    .iter()
                    .map(|(&id, &m)| (*curved.remap0.get(&id).unwrap_or(&id), m))
                    .collect();
                let r1: HashMap<FaceId<S>, _> = found
                    .overlap1
                    .iter()
                    .map(|(&id, &m)| (*curved.remap1.get(&id).unwrap_or(&id), m))
                    .collect();
                (cls0.take(&r0), cls1.take(&r1))
            } else {
                (cls0.take(&found.overlap0), cls1.take(&found.overlap1))
            }
        }
        None => (Vec::new(), Vec::new()),
    };
    if has_curved_overlap {
        taken0.extend(cls0.take(&curved.overlap0));
        taken1.extend(cls1.take(&curved.overlap1));
    }
    if !geometric_only {
        cls0.integrate_by_component();
        cls1.integrate_by_component();
    }
    let [mut and0, mut or0, unknown0] = cls0.and_or_unknown();
    let [mut and1, mut or1, unknown1] = cls1.and_or_unknown();
    if !unknown0.is_empty() || !unknown1.is_empty() {
        let need_shell0_poly = !unknown1.is_empty();
        let need_shell1_poly = !unknown0.is_empty();
        if need_shell0_poly && poly_shell0.is_none() {
            let class_tol0 = shell_classification_tolerance(shell0, tol);
            *poly_shell0 = Some(
                triangulate_with_spans_with_options(
                    shell0,
                    TessellationOptions {
                        tolerance: class_tol0,
                        repair_collapsed_poles: false,
                        ..Default::default()
                    },
                )
                .shell,
            );
        }
        if need_shell1_poly && poly_shell1.is_none() {
            let class_tol1 = shell_classification_tolerance(shell1, tol);
            *poly_shell1 = Some(
                triangulate_with_spans_with_options(
                    shell1,
                    TessellationOptions {
                        tolerance: class_tol1,
                        repair_collapsed_poles: false,
                        ..Default::default()
                    },
                )
                .shell,
            );
        }
        let bounds0 = poly_shell0
            .as_ref()
            .and_then(shell_mesh_bounds)
            .or_else(|| {
                let bb = faces_geometric_bounds(shell0.face_iter());
                (!bb.is_empty()).then_some(bb)
            });
        let bounds1 = poly_shell1
            .as_ref()
            .and_then(shell_mesh_bounds)
            .or_else(|| {
                let bb = faces_geometric_bounds(shell1.face_iter());
                (!bb.is_empty()).then_some(bb)
            });
        let face_bounds0 = match poly_shell0.as_ref() {
            Some(poly) => face_mesh_bounds(shell0, poly),
            None if all_planar => shell0
                .face_iter()
                .filter_map(|face| {
                    let bb: BoundingBox<Point3> = face.vertex_iter().map(|v| v.point()).collect();
                    (!bb.is_empty()).then_some((face.id(), bb))
                })
                .collect(),
            None => HashMap::default(),
        };
        let face_bounds1 = match poly_shell1.as_ref() {
            Some(poly) => face_mesh_bounds(shell1, poly),
            None if all_planar => shell1
                .face_iter()
                .filter_map(|face| {
                    let bb: BoundingBox<Point3> = face.vertex_iter().map(|v| v.point()).collect();
                    (!bb.is_empty()).then_some((face.id(), bb))
                })
                .collect(),
            None => HashMap::default(),
        };
        // Hybrid classification is on-demand: use the winding-number oracle
        // for coplanar/curved overlaps, singular wires, geometric retries and
        // cases that will need sewing, and keep the fast classic ray path for
        // ordinary Boolean cases.
        let use_hybrid =
            geometric_only || flat || has_curved_overlap || has_singular || loops_need_sew;
        let meshes0: Option<HashMap<FaceId<S>, PolygonMesh>> = use_hybrid
            .then_some(poly_shell0.as_ref())
            .flatten()
            .map(|poly0| {
                shell0
                    .face_iter()
                    .zip(poly0.face_iter())
                    .filter_map(|(face, poly)| Some((face.id(), poly.surface()?)))
                    .collect()
            });
        let meshes1: Option<HashMap<FaceId<S>, PolygonMesh>> = use_hybrid
            .then_some(poly_shell1.as_ref())
            .flatten()
            .map(|poly1| {
                shell1
                    .face_iter()
                    .zip(poly1.face_iter())
                    .filter_map(|(face, poly)| Some((face.id(), poly.surface()?)))
                    .collect()
            });
        let probe = |face: &Face<Point3, C, S>| -> Point3 {
            let from_mesh = || {
                let mesh = meshes0
                    .as_ref()
                    .and_then(|meshes| meshes.get(&face.id()))
                    .or_else(|| meshes1.as_ref().and_then(|meshes| meshes.get(&face.id())))?;
                let positions = mesh.positions();
                mesh.faces()
                    .triangle_iter()
                    .map(|t| t.map(|v| positions[v.pos]))
                    .max_by(|a, b| {
                        let area = |t: &[Point3; 3]| (t[1] - t[0]).cross(t[2] - t[0]).magnitude();
                        area(a).total_cmp(&area(b))
                    })
                    .map(|[a, b, c]| Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0))
            };
            // Probe the face interior, never a boundary vertex: a vertex sits
            // on the shared surface where ray/winding classification is
            // ambiguous and can put two faces of one closed component on
            // opposite sides of the other solid.
            coplanar::inner_point(face, tol)
                .or_else(|| divide_face::face_interior_point(face, tol))
                .or_else(from_mesh)
                .unwrap_or_else(|| {
                    if let Some(point) = face
                        .boundaries()
                        .first()
                        .and_then(|wire| wire.vertex_iter().next())
                        .map(|vertex| vertex.point())
                    {
                        return point;
                    }
                    face.with_surface(|surface| {
                        let (u_range, v_range) = surface.parameter_range();
                        let pick = |bound: std::ops::Bound<f64>| match bound {
                            std::ops::Bound::Included(value) | std::ops::Bound::Excluded(value) => {
                                value
                            }
                            std::ops::Bound::Unbounded => 0.0,
                        };
                        let u = 0.5 * (pick(u_range.0) + pick(u_range.1));
                        let v = 0.5 * (pick(v_range.0) + pick(v_range.1));
                        surface.evaluate(u, v)
                    })
                })
        };
        // An inverted operand has negative signed volume even when not flat.
        // Its winding count must be shifted for the inside test.
        let inverted = |poly: &Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>| -> isize {
            isize::from(poly.to_polygon().volume() < 0.0)
        };
        let shift0 = poly_shell0.as_ref().map_or(0, inverted);
        let shift1 = poly_shell1.as_ref().map_or(0, inverted);
        let (winding0, winding1) = match (poly_shell0.as_ref(), poly_shell1.as_ref()) {
            (Some(poly_shell0), Some(poly_shell1)) => (
                use_hybrid.then(|| winding_mesh_of(poly_shell0)).flatten(),
                use_hybrid.then(|| winding_mesh_of(poly_shell1)).flatten(),
            ),
            (Some(poly_shell0), None) => (
                use_hybrid.then(|| winding_mesh_of(poly_shell0)).flatten(),
                None,
            ),
            (None, Some(poly_shell1)) => (
                None,
                use_hybrid.then(|| winding_mesh_of(poly_shell1)).flatten(),
            ),
            (None, None) => (None, None),
        };
        let classifier_extent = bounds0
            .as_ref()
            .map(|bounds| bounds.diameter())
            .unwrap_or(0.0_f64)
            .max(
                bounds1
                    .as_ref()
                    .map(|bounds| bounds.diameter())
                    .unwrap_or(0.0_f64),
            )
            .max(1.0e-9);
        let unknown0_faces: Vec<_> = unknown0.into_iter().collect();
        let unknown1_faces: Vec<_> = unknown1.into_iter().collect();
        let (batch_probes0, batch_probes1) = if use_hybrid {
            let need_probes0: Vec<_> = unknown0_faces
                .iter()
                .filter(|face| {
                    let disjoint = face_bounds0
                        .get(&face.id())
                        .zip(bounds1.as_ref())
                        .is_some_and(|(fb, ob)| bounds_disjoint(fb, ob, tol));
                    !disjoint
                        && meshes0
                            .as_ref()
                            .is_none_or(|meshes| !meshes.contains_key(&face.id()))
                })
                .cloned()
                .collect();
            let need_probes1: Vec<_> = unknown1_faces
                .iter()
                .filter(|face| {
                    let disjoint = face_bounds1
                        .get(&face.id())
                        .zip(bounds0.as_ref())
                        .is_some_and(|(fb, ob)| bounds_disjoint(fb, ob, tol));
                    !disjoint
                        && meshes1
                            .as_ref()
                            .is_none_or(|meshes| !meshes.contains_key(&face.id()))
                })
                .cloned()
                .collect();
            (
                batch_probe_clouds(&need_probes0, poly_tol0),
                batch_probe_clouds(&need_probes1, poly_tol1),
            )
        } else {
            (HashMap::default(), HashMap::default())
        };
        unknown0_faces.into_iter().try_for_each(|face| {
            // Far-feature fast path: an untouched face whose mesh bounds are
            // disjoint from the other operand cannot lie inside it, so it has the
            // same winding count (zero) as a ray test without paying for the scan.
            if let (Some(face_bounds), Some(other_bounds)) =
                (face_bounds0.get(&face.id()), bounds1.as_ref())
                && bounds_disjoint(face_bounds, other_bounds, tol)
            {
                if shift1 >= 1 {
                    and0.push(face);
                } else {
                    or0.push(face);
                }
                return Some(());
            }
            let probes = if use_hybrid {
                let mesh = meshes0.as_ref().and_then(|meshes| meshes.get(&face.id()));
                batch_probes0
                    .get(&face.id())
                    .cloned()
                    .unwrap_or_else(|| face_probe_candidates(&face, poly_tol0, mesh))
            } else {
                Vec::new()
            };
            let pt = probes
                .first()
                .map_or_else(|| probe(&face), |(point, _)| *point);
            let inside = classify_near_curved_surface(
                &face,
                pt,
                shell1,
                &face_bounds1,
                meshes1.as_ref(),
                poly_tol1,
            )
            .or_else(|| {
                winding1.as_ref().and_then(|winding| {
                    classify_probe_cloud(winding, shift1, &probes, classifier_extent)
                })
            })
            .unwrap_or_else(|| {
                let rays = if flat { 5 } else { 1 };
                let mut inside = 0;
                for k in 0..rays {
                    let dir = hash::take_one_unit(
                        pt + Vector3::new(k as f64 * 0.37, k as f64 * 0.11, k as f64 * 0.23),
                    );
                    let count = poly_shell1
                        .as_ref()
                        .and_then(|poly1| {
                            poly1.iter().try_fold(0, |count, face| {
                                let poly = face.surface()?;
                                let crossed = poly.signed_crossing_faces(pt, dir);
                                Some(
                                    count
                                        + if face.orientation() {
                                            crossed
                                        } else {
                                            -crossed
                                        },
                                )
                            })
                        })
                        .unwrap_or(0);
                    if count + shift1 >= 1 {
                        inside += 1;
                    }
                }
                inside * 2 > rays
            });
            if inside {
                and0.push(face);
            } else {
                or0.push(face);
            }
            Some(())
        })?;
        unknown1_faces.into_iter().try_for_each(|face| {
            if let (Some(face_bounds), Some(other_bounds)) =
                (face_bounds1.get(&face.id()), bounds0.as_ref())
                && bounds_disjoint(face_bounds, other_bounds, tol)
            {
                if shift0 >= 1 {
                    and1.push(face);
                } else {
                    or1.push(face);
                }
                return Some(());
            }
            let probes = if use_hybrid {
                let mesh = meshes1.as_ref().and_then(|meshes| meshes.get(&face.id()));
                batch_probes1
                    .get(&face.id())
                    .cloned()
                    .unwrap_or_else(|| face_probe_candidates(&face, poly_tol1, mesh))
            } else {
                Vec::new()
            };
            let pt = probes
                .first()
                .map_or_else(|| probe(&face), |(point, _)| *point);
            let inside = classify_near_curved_surface(
                &face,
                pt,
                shell0,
                &face_bounds0,
                meshes0.as_ref(),
                poly_tol0,
            )
            .or_else(|| {
                winding0.as_ref().and_then(|winding| {
                    classify_probe_cloud(winding, shift0, &probes, classifier_extent)
                })
            })
            .unwrap_or_else(|| {
                let rays = if flat { 5 } else { 1 };
                let mut inside = 0;
                for k in 0..rays {
                    let dir = hash::take_one_unit(
                        pt + Vector3::new(k as f64 * 0.37, k as f64 * 0.11, k as f64 * 0.23),
                    );
                    let count = poly_shell0
                        .as_ref()
                        .and_then(|poly0| {
                            poly0.iter().try_fold(0, |count, face| {
                                let poly = face.surface()?;
                                let crossed = poly.signed_crossing_faces(pt, dir);
                                Some(
                                    count
                                        + if face.orientation() {
                                            crossed
                                        } else {
                                            -crossed
                                        },
                                )
                            })
                        })
                        .unwrap_or(0);
                    if count + shift0 >= 1 {
                        inside += 1;
                    }
                }
                inside * 2 > rays
            });
            if inside {
                and1.push(face);
            } else {
                or1.push(face);
            }
            Some(())
        })?;
    }
    for (face, mark) in taken0 {
        if mark == coplanar::Overlap::Same {
            or0.push(face);
        }
    }
    for (face, mark) in taken1 {
        if mark == coplanar::Overlap::Same {
            and1.push(face);
        }
    }
    and0.append(&mut and1);
    or0.append(&mut or1);
    let shell = if keep_and {
        let mut shell = Shell::with_capacity(and0.len());
        shell.append(&mut and0);
        shell
    } else {
        let mut shell = Shell::with_capacity(or0.len());
        shell.append(&mut or0);
        shell
    };
    let already_closed = shell.shell_condition() == ShellCondition::Closed;
    let needs_sew = flat || has_curved_overlap || has_singular || loops_need_sew || !already_closed;
    // INVARIANT (WHY): When a shell is already topologically `Closed` (e.g. a
    // multi-ring radial-hole drum whose singular meridian vertices were split
    // in a previous step), `coplanar::sew` can return `None` if re-welding
    // collapses a split vertex pair back into a non-simple wire. Never discard
    // an already-closed shell when sewing returns `None`. Guarded by
    // `stage3a_boolean_deep_cuts::radial_hole_drum_then_secondary_cut`.
    match needs_sew {
        true => coplanar::sew(&shell, layers.local_tol).or_else(|| already_closed.then_some(shell)),
        false => Some(shell),
    }
}

/// Splits a vertex whose incident edges form multiple manifold link cycles
/// into one coincident vertex per cycle.
///
/// At a tangential contact point (for example a sphere-minus-cylinder pinched
/// at the tangency), the boundary can touch itself at one geometric point while
/// being a valid closed shell once each local manifold fan owns its own vertex.
fn split_singular_vertices<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell: &Shell<Point3, C, S>,
) -> Option<Shell<Point3, C, S>> {
    type EdgeAdjacency<C> = HashMap<EdgeId<C>, Vec<EdgeId<C>>>;
    let mut unique_vertices: Vec<Vertex<Point3>> = Vec::new();
    let mut edge_order: Vec<EdgeId<C>> = Vec::new();
    let mut edge_reps: HashMap<EdgeId<C>, Edge<Point3, C>> = HashMap::default();
    let mut adjacency: HashMap<Vertex<Point3>, EdgeAdjacency<C>> = HashMap::default();
    for face in shell.face_iter() {
        for wire in face.absolute_boundaries() {
            if wire.is_empty() {
                continue;
            }
            let first = &wire[0];
            for (index, edge) in wire.iter().enumerate() {
                edge_reps.entry(edge.id()).or_insert_with(|| {
                    edge_order.push(edge.id());
                    edge.clone()
                });
                let next_edge = wire.get((index + 1) % wire.len()).unwrap_or(first);
                let shared = edge.back().clone();
                if !unique_vertices.iter().any(|v| v.id() == shared.id()) {
                    unique_vertices.push(shared.clone());
                }
                let map = adjacency.entry(shared).or_default();
                map.entry(edge.id()).or_default().push(next_edge.id());
                map.entry(next_edge.id()).or_default().push(edge.id());
            }
        }
    }
    let mut splits: HashMap<Vertex<Point3>, HashMap<EdgeId<C>, Vertex<Point3>>> =
        HashMap::default();
    for vertex in &unique_vertices {
        let Some(links) = adjacency.get(vertex) else {
            continue;
        };
        let mut remaining: Vec<EdgeId<C>> = links.keys().copied().collect();
        let mut components: Vec<Vec<EdgeId<C>>> = Vec::new();
        while let Some(seed) = remaining.pop() {
            let mut component = Vec::new();
            let mut stack = vec![seed];
            while let Some(edge_id) = stack.pop() {
                component.push(edge_id);
                if let Some(neighbors) = links.get(&edge_id) {
                    for neighbor in neighbors {
                        if let Some(position) = remaining
                            .iter()
                            .position(|candidate| *candidate == *neighbor)
                        {
                            remaining.swap_remove(position);
                            stack.push(*neighbor);
                        }
                    }
                }
            }
            components.push(component);
        }
        if components.len() <= 1 {
            continue;
        }
        // Keep the vertex assignment deterministic by ordering components by
        // the first incident edge in face traversal order.
        let mut assignment = HashMap::default();
        let mut ordered_components: Vec<Vec<EdgeId<C>>> = Vec::new();
        for edge_id in &edge_order {
            let Some(edge) = edge_reps.get(edge_id) else {
                continue;
            };
            if edge.front().id() != vertex.id() && edge.back().id() != vertex.id() {
                continue;
            }
            if let Some(component) = components
                .iter()
                .find(|component| component.contains(edge_id))
                && !ordered_components.iter().any(|known| known == component)
            {
                ordered_components.push(component.clone());
            }
        }
        for component in &components {
            if !ordered_components.iter().any(|known| known == component) {
                ordered_components.push(component.clone());
            }
        }
        for component in ordered_components {
            let new_vertex = Vertex::new(vertex.point());
            for edge_id in component {
                assignment.insert(edge_id, new_vertex.clone());
            }
        }
        splits.insert(vertex.clone(), assignment);
    }
    if splits.is_empty() {
        return Some(shell.clone());
    }
    let mut rebuilt_edges: HashMap<EdgeId<C>, Edge<Point3, C>> = HashMap::default();
    let mut edge_orientations: HashMap<EdgeId<C>, bool> = HashMap::default();
    for edge_id in &edge_order {
        let Some(edge) = edge_reps.get(edge_id) else {
            continue;
        };
        let map_endpoint = |vertex: &Vertex<Point3>| -> Vertex<Point3> {
            splits
                .get(vertex)
                .and_then(|assignment| assignment.get(edge_id))
                .cloned()
                .unwrap_or_else(|| vertex.clone())
        };
        let front = map_endpoint(edge.absolute_front());
        let back = map_endpoint(edge.absolute_back());
        let mut rebuilt = Edge::try_new(&front, &back, edge.curve()).ok()?;
        if !edge.orientation() {
            rebuilt.invert();
        }
        edge_orientations.insert(*edge_id, edge.orientation());
        rebuilt_edges.insert(*edge_id, rebuilt);
    }
    let faces: Vec<Face<Point3, C, S>> = shell
        .face_iter()
        .map(|face| {
            let wires: Vec<Wire<Point3, C>> = face
                .absolute_boundaries()
                .iter()
                .map(|wire| {
                    let edges: Vec<Edge<Point3, C>> = wire
                        .iter()
                        .filter_map(|edge| {
                            let rebuilt = rebuilt_edges.get(&edge.id())?;
                            let orientation = *edge_orientations.get(&edge.id())?;
                            Some(if edge.orientation() == orientation {
                                rebuilt.clone()
                            } else {
                                rebuilt.inverse()
                            })
                        })
                        .collect();
                    Wire::from(edges)
                })
                .collect();
            let mut new_face = Face::new_unchecked(wires, face.surface());
            if !face.orientation() {
                new_face.invert();
            }
            new_face
        })
        .collect();
    Some(Shell::from(faces))
}

/// Whether every connected component of `shell` is a valid solid boundary.
fn shell_components_are_valid<C, S>(shell: &Shell<Point3, C, S>) -> bool {
    let components = shell.connected_components();
    !components.is_empty()
        && components
            .iter()
            .all(|component| component.check_solid_boundary().is_ok())
}

/// [`process_one_pair_of_shells`] with a geometric-retry fallback that reuses
/// the already-computed SSI `LoopsStore` instead of re-running coplanar,
/// curved-overlap, and NURBS SSI passes from scratch.
// INVARIANT (WHY): When the status-guided split does not close, retrying with
// `geometric_only = true` only clears loop status hints and synchronizes
// boundary splits; reusing the computed `LoopsStoreQuadruple` eliminates a
// full duplicate SSI pass on complex multi-turn sweeps while preserving exact
// retry semantics. Guarded by
// `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
fn process_one_pair_with_retry<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    tol: f64,
    keep_and: bool,
    operation: &'static str,
) -> ClassicResult<Shell<Point3, C, S>> {
    if tol <= 0.0 {
        return Err(ShapeOpsError::EmptyOutputShell { operation });
    }
    let layers = coplanar::tolerance_layers(shell0, shell1, tol);
    let tol = layers.marching_tol;
    let imprinted = coplanar::imprint(shell0, shell1, layers.coplanar_eps);
    let (shell0, shell1) = match &imprinted {
        Some(found) => (&found.shell0, &found.shell1),
        None => (shell0, shell1),
    };
    let Some(curved) =
        curved_overlap::imprint(shell0, shell1, layers.coplanar_eps, layers.local_tol, tol)
    else {
        return Err(ShapeOpsError::EmptyOutputShell { operation });
    };
    let (shell0, shell1) = match (
        curved.changed,
        curved.shell0.as_ref(),
        curved.shell1.as_ref(),
    ) {
        (true, Some(s0), Some(s1)) => (s0, s1),
        _ => (shell0, shell1),
    };
    let has_curved_overlap = !curved.skip_pairs.is_empty();
    let flat = imprinted.is_some() || has_curved_overlap;
    let all_planar = loops_store::all_planar_shells(shell0, shell1);
    let skip_polygon_shells = !has_curved_overlap
        && ((flat && all_planar) || loops_store::can_skip_polygon_shells(shell0, shell1, tol));
    let poly_tol0 = shell_classification_tolerance(shell0, tol);
    let poly_tol1 = shell_classification_tolerance(shell1, tol);
    let mut poly_shell0 = (!skip_polygon_shells).then(|| {
        triangulate_with_spans_with_options(
            shell0,
            TessellationOptions {
                tolerance: poly_tol0,
                repair_collapsed_poles: false,
                ..Default::default()
            },
        )
        .shell
    });
    let mut poly_shell1 = (!skip_polygon_shells).then(|| {
        triangulate_with_spans_with_options(
            shell1,
            TessellationOptions {
                tolerance: poly_tol1,
                repair_collapsed_poles: false,
                ..Default::default()
            },
        )
        .shell
    });
    let make_loops_stores =
        |p0: Option<&Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>>,
         p1: Option<&Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>>| {
            loops_store::create_loops_stores(
                shell0,
                p0,
                shell1,
                p1,
                loops_store::LoopsStoreRequest {
                    flat: flat.then_some(layers.coplanar_eps),
                    boundary_tol: tol,
                    skip_pairs: &curved.skip_pairs,
                    synchronize_boundary_splits: flat,
                },
            )
        };
    let loops_quad = match make_loops_stores(poly_shell0.as_ref(), poly_shell1.as_ref()) {
        Some(quad) => quad,
        None if skip_polygon_shells => {
            poly_shell0.get_or_insert_with(|| {
                triangulate_with_spans_with_options(
                    shell0,
                    TessellationOptions {
                        tolerance: poly_tol0,
                        repair_collapsed_poles: false,
                        ..Default::default()
                    },
                )
                .shell
            });
            poly_shell1.get_or_insert_with(|| {
                triangulate_with_spans_with_options(
                    shell1,
                    TessellationOptions {
                        tolerance: poly_tol1,
                        repair_collapsed_poles: false,
                        ..Default::default()
                    },
                )
                .shell
            });
            match make_loops_stores(poly_shell0.as_ref(), poly_shell1.as_ref()) {
                Some(quad) => quad,
                None => return Err(ShapeOpsError::EmptyOutputShell { operation }),
            }
        }
        None => return Err(ShapeOpsError::EmptyOutputShell { operation }),
    };

    let assemble =
        |mut loops_store0: loops_store::LoopsStore<Point3, C>,
         mut loops_store1: loops_store::LoopsStore<Point3, C>,
         poly_shell0: &mut Option<Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>>,
         poly_shell1: &mut Option<Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>>,
         geometric_only: bool|
         -> Option<Shell<Point3, C, S>> {
            if geometric_only {
                if !(flat || loops_quad.has_singular || loops_quad.needs_sew) {
                    loops_store::sync_boundary_splits(shell0, &mut loops_store0, tol);
                    loops_store::sync_boundary_splits(shell1, &mut loops_store1, tol);
                    loops_store::split_self_touching_wires(&mut loops_store0);
                    loops_store::split_self_touching_wires(&mut loops_store1);
                }
                loops_store0.clear_status();
                loops_store1.clear_status();
            }
            assemble_from_loops(
                shell0,
                shell1,
                &imprinted,
                &curved,
                layers,
                tol,
                poly_tol0,
                poly_tol1,
                poly_shell0,
                poly_shell1,
                &loops_store0,
                &loops_store1,
                loops_quad.has_singular,
                loops_quad.needs_sew,
                flat,
                all_planar,
                keep_and,
                geometric_only,
            )
        };

    let part = assemble(
        loops_quad.geom_loops_store0.clone(),
        loops_quad.geom_loops_store1.clone(),
        &mut poly_shell0,
        &mut poly_shell1,
        false,
    )
    .map(|shell| split_singular_vertices(&shell).unwrap_or(shell));
    if let Some(part) = part {
        if shell_components_are_valid(&part) {
            return Ok(part);
        }
        let retry = assemble(
            loops_quad.geom_loops_store0,
            loops_quad.geom_loops_store1,
            &mut poly_shell0,
            &mut poly_shell1,
            true,
        )
        .map(|shell| split_singular_vertices(&shell).unwrap_or(shell));
        return Ok(match retry {
            Some(retry) if shell_components_are_valid(&retry) => retry,
            _ => part,
        });
    }
    let retry = assemble(
        loops_quad.geom_loops_store0,
        loops_quad.geom_loops_store1,
        &mut poly_shell0,
        &mut poly_shell1,
        true,
    )
    .map(|shell| split_singular_vertices(&shell).unwrap_or(shell));
    match retry {
        Some(retry) if shell_components_are_valid(&retry) => Ok(retry),
        _ => Err(ShapeOpsError::EmptyOutputShell { operation }),
    }
}

fn finalize<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    operation: &'static str,
    shell: Shell<Point3, C, S>,
) -> ClassicResult<Solid<Point3, C, S>> {
    // Fail closed: an empty face list, split result or component set returns
    // a typed error instead of an empty `Solid`.
    if shell.face_iter().next().is_none() {
        return Err(ShapeOpsError::EmptyOutputShell { operation });
    }
    let shell = planar_faces::split_faces_with_holes(shell)?;
    if shell.face_iter().next().is_none() {
        return Err(ShapeOpsError::EmptyOutputShell { operation });
    }
    let shell = split_singular_vertices(&shell).unwrap_or(shell);
    if shell.check_solid_boundary().is_ok() {
        Ok(Solid::new_unchecked(vec![shell]))
    } else {
        let boundaries = shell.connected_components();
        if boundaries.is_empty() {
            return Err(ShapeOpsError::EmptyOutputShell { operation });
        }
        Solid::try_new(boundaries)
            .map_err(|source| ShapeOpsError::InvalidOutputShell { operation, source })
    }
}

fn and_inner<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
    operation: &'static str,
) -> ClassicResult<Solid<Point3, C, S>> {
    let boundaries0 = solid0.boundaries();
    let boundaries1 = solid1.boundaries();
    if boundaries0.len() > 1 || boundaries1.len() > 1 {
        const BOUNDS_MARGIN_FACTOR: f64 = 1.0e-6;
        // INVARIANT (WHY): Multi-component Boolean intersection and difference
        // must compute surface-aware bounds via `faces_geometric_bounds` (so
        // vertex-less or trimmed closed analytic shells are never dropped),
        // apply complement shells sequentially rather than duplicating `shell0`
        // once per tool component, and preserve surviving components when a cut
        // completely consumes one disconnected piece. Guarded by
        // `stage3a_boolean_deep_cuts::multi_component_sphere_cut_preserves_all_solids`.
        let operand1_is_complement = solid_signed_volume(solid1, tol) < 0.0;
        let mut combined = Vec::new();
        for shell0 in boundaries0.iter() {
            if operand1_is_complement {
                let mut current = vec![shell0.clone()];
                for shell1 in boundaries1.iter() {
                    let bounds1 = faces_geometric_bounds(shell1.face_iter());
                    let mut next = Vec::new();
                    for piece in current {
                        let bounds0 = faces_geometric_bounds(piece.face_iter());
                        let margin =
                            (bounds0.diameter() + bounds1.diameter()) * BOUNDS_MARGIN_FACTOR + tol;
                        if bounds_disjoint(&bounds0, &bounds1, margin) {
                            next.push(piece);
                            continue;
                        }
                        match process_one_pair_with_retry(&piece, shell1, tol, true, operation) {
                            Ok(part) if part.face_iter().next().is_some() => {
                                let solid = finalize(operation, part)?;
                                next.extend(solid.into_boundaries());
                            }
                            Ok(_) | Err(ShapeOpsError::EmptyOutputShell { .. }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    current = next;
                    if current.is_empty() {
                        break;
                    }
                }
                combined.extend(current);
            } else {
                let bounds0 = faces_geometric_bounds(shell0.face_iter());
                for shell1 in boundaries1.iter() {
                    let bounds1 = faces_geometric_bounds(shell1.face_iter());
                    let margin =
                        (bounds0.diameter() + bounds1.diameter()) * BOUNDS_MARGIN_FACTOR + tol;
                    if bounds_disjoint(&bounds0, &bounds1, margin) {
                        continue;
                    }
                    match process_one_pair_with_retry(shell0, shell1, tol, true, operation) {
                        Ok(part) if part.face_iter().next().is_some() => {
                            let solid = finalize(operation, part)?;
                            combined.extend(solid.into_boundaries());
                        }
                        Ok(_) | Err(ShapeOpsError::EmptyOutputShell { .. }) => {}
                        Err(err) => return Err(err),
                    }
                }
            }
        }
        if combined.is_empty() {
            return Err(ShapeOpsError::EmptyOutputShell { operation });
        }
        return Solid::try_new(combined)
            .map_err(|source| ShapeOpsError::InvalidOutputShell { operation, source });
    }
    let pair = |a: &Shell<Point3, C, S>, b: &Shell<Point3, C, S>| {
        process_one_pair_with_retry(a, b, tol, true, operation)
    };
    let mut iter0 = boundaries0.iter();
    let mut iter1 = boundaries1.iter();
    // SAFETY: `Solid::try_new` rejects solids with no boundary shells.
    let shell0 = iter0.next().unwrap();
    // SAFETY: `Solid::try_new` rejects solids with no boundary shells.
    let shell1 = iter1.next().unwrap();
    let mut and_shell = pair(shell0, shell1)?;
    for shell in iter0 {
        and_shell = pair(&and_shell, shell)?;
    }
    for shell in iter1 {
        and_shell = pair(&and_shell, shell)?;
    }
    finalize(operation, and_shell)
}

/// AND operation between two solids (classic backend).
pub(crate) fn and<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> ClassicResult<Solid<Point3, C, S>> {
    let result = and_inner(solid0, solid1, tol, "and")?;
    audit::audit_boolean_output(audit::BooleanOp::And, solid0, solid1, result, tol)
}

/// OR operation between two solids (classic backend).
pub(crate) fn or<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> ClassicResult<Solid<Point3, C, S>> {
    let operation = "or";
    let pair = |a: &Shell<Point3, C, S>, b: &Shell<Point3, C, S>| {
        process_one_pair_with_retry(a, b, tol, false, operation)
    };
    let mut iter0 = solid0.boundaries().iter();
    let mut iter1 = solid1.boundaries().iter();
    // SAFETY: `Solid::try_new` rejects solids with no boundary shells.
    let shell0 = iter0.next().unwrap();
    // SAFETY: `Solid::try_new` rejects solids with no boundary shells.
    let shell1 = iter1.next().unwrap();
    let mut or_shell = pair(shell0, shell1)?;
    for shell in iter0 {
        or_shell = pair(&or_shell, shell)?;
    }
    for shell in iter1 {
        or_shell = pair(&or_shell, shell)?;
    }
    let result = finalize(operation, or_shell)?;
    audit::audit_boolean_output(audit::BooleanOp::Or, solid0, solid1, result, tol)
}

/// Difference: the region inside `solid0` but outside `solid1` (classic backend).
pub(crate) fn difference<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> ClassicResult<Solid<Point3, C, S>> {
    let mut neg = solid1.clone();
    // An inverted operand already carries the reversed shell orientation of a
    // geometric solid's complement. Keep it as the negative operand instead of
    // flipping it back into a positive intersection tool.
    if solid_signed_volume(solid1, tol) >= 0.0 {
        neg.not();
    }
    let result = and_inner(solid0, &neg, tol, "difference")?;
    audit::audit_boolean_output(audit::BooleanOp::Difference, solid0, solid1, result, tol)
}

/// Symmetric difference (XOR): the region inside exactly one solid (classic backend).
pub(crate) fn symmetric_difference<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> ClassicResult<Solid<Point3, C, S>> {
    let d0 = difference(solid0, solid1, tol)?;
    let d1 = difference(solid1, solid0, tol)?;
    or(&d0, &d1, tol)
}
