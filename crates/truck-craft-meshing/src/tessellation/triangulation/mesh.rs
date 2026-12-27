pub(super) mod adaptive;
mod structured;

use std::iter;

use super::*;
use boundary::{PolyBoundary, boundary_segment_parameter};

const MAX_SURFACE_SPAN_INTERVALS: usize = 32;
const SURFACE_SPAN_TOLERANCE_FACTOR: f64 = 8.0;

/// Ensures the mesh winding direction globally matches the stored vertex normals.
///
/// Sums the area-weighted dot product of each face's geometric normal against its
/// vertex normals. If the total is negative the entire mesh is inverted, keeping
/// all faces consistently wound.
///
/// # Why the weight is the raw cross-product sum and not `FaceNormal`
///
/// Ledger class C15, measured 2026-08-01. `FaceNormal::new` NORMALIZES, so a
/// face of zero area answers `0/0 = NaN`. A sphere's parameter grid ends in a
/// row of such faces at each pole, and one NaN term makes the whole `vote`
/// NaN -- at which point `vote < 0.0` is FALSE and the mesh is never corrected.
///
/// `occt-sphere.step` measured **-523.253857** on a `+523.5988` ball for
/// exactly this reason: 158 of its 24,964 mesh faces (one pole strip) voted
/// NaN, the raw grid winding is `-Su x Sv`, and the correction that exists to
/// catch that never ran. The torus next to it in the same fixture set has no
/// degenerate row, voted finite, and was right all along.
///
/// The raw sum is also what the doc line above always CLAIMED -- it is
/// area-weighted, so a degenerate face contributes exactly zero instead of
/// poisoning the sum, and a large face outvotes a sliver.
fn ensure_winding_matches_normals(mesh: &mut PolygonMesh) {
    let positions = mesh.positions();
    let normals = mesh.normals();
    let mut vote = 0.0f64;
    for face in mesh.faces().face_iter() {
        let center = face
            .iter()
            .fold(Vector3::zero(), |sum, v| sum + positions[v.pos].to_vec())
            / face.len() as f64;
        // Twice the area-weighted normal of the (possibly non-planar) polygon.
        // Deliberately NOT normalized: see the note above.
        let geo = face
            .windows(2)
            .chain(iter::once([face[face.len() - 1], face[0]].as_ref()))
            .fold(Vector3::zero(), |sum, v| {
                let vec0 = positions[v[0].pos].to_vec() - center;
                let vec1 = positions[v[1].pos].to_vec() - center;
                sum + vec0.cross(vec1)
            });
        let vtx: Vector3 = face.iter().fold(Vector3::zero(), |sum, v| {
            sum + v.nor.map(|i| normals[i]).unwrap_or(Vector3::zero())
        });
        let term = geo.dot(vtx);
        if term.is_finite() {
            vote += term;
        }
    }
    if vote < 0.0 {
        mesh.invert();
    }
}

pub(super) fn spade_round(x: f64) -> f64 {
    match f64::abs(x) < MIN_ALLOWED_VALUE {
        true => 0.0,
        false => x,
    }
}

#[derive(Clone, Copy)]
struct SplitVertex {
    handle: FixedVertexHandle,
    point: Point2,
}

const SPLIT_BBOX_MARGIN: f64 = 1.0e-8;

fn add_constraint_through_existing_vertices(
    triangulation: &mut Cdt,
    split_x: &[SplitVertex],
    split_y: &[SplitVertex],
    chain: &mut Vec<(f64, FixedVertexHandle)>,
    front: (FixedVertexHandle, Point2),
    back: (FixedVertexHandle, Point2),
) {
    if front.0 == back.0 {
        return;
    }
    let (ax, ay) = (front.1.x, front.1.y);
    let (bx, by) = (back.1.x, back.1.y);
    let use_y = (ax - bx).abs() < (ay - by).abs();
    let min = if use_y { ay.min(by) } else { ax.min(bx) };
    let max = if use_y { ay.max(by) } else { ax.max(bx) };
    let (min_x, max_x) = (
        ax.min(bx) - SPLIT_BBOX_MARGIN,
        ax.max(bx) + SPLIT_BBOX_MARGIN,
    );
    let (min_y, max_y) = (
        ay.min(by) - SPLIT_BBOX_MARGIN,
        ay.max(by) + SPLIT_BBOX_MARGIN,
    );
    let sorted = if use_y { split_y } else { split_x };
    let range_start = sorted.partition_point(|vertex| {
        let coord = if use_y {
            vertex.point.y
        } else {
            vertex.point.x
        };
        coord < min - SPLIT_BBOX_MARGIN
    });
    let range_end = sorted.partition_point(|vertex| {
        let coord = if use_y {
            vertex.point.y
        } else {
            vertex.point.x
        };
        coord <= max + SPLIT_BBOX_MARGIN
    });
    chain.clear();
    sorted[range_start..range_end].iter().for_each(|vertex| {
        let point = vertex.point;
        if point.x < min_x || point.x > max_x || point.y < min_y || point.y > max_y {
            return;
        }
        if vertex.handle == front.0 || vertex.handle == back.0 {
            return;
        }
        if let Some(parameter) = boundary_segment_parameter(point, front.1, back.1) {
            chain.push((parameter, vertex.handle));
        }
    });
    chain.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
    let mut previous = front.0;
    for &(_, handle) in chain.iter() {
        if previous != handle && triangulation.can_add_constraint(previous, handle) {
            triangulation.add_constraint(previous, handle);
        }
        previous = handle;
    }
    if previous != back.0 && triangulation.can_add_constraint(previous, back.0) {
        triangulation.add_constraint(previous, back.0);
    }
}

fn canonical_coord_bits(value: f64) -> u64 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn add_direct_boundary_constraint(
    triangulation: &mut Cdt,
    front: FixedVertexHandle,
    back: FixedVertexHandle,
    counts: &mut (usize, usize),
) -> bool {
    if front == back || !triangulation.can_add_constraint(front, back) {
        counts.1 += 1;
        false
    } else {
        let constraints = triangulation.add_constraint_and_split(front, back, |point| point);
        if constraints.is_empty() {
            counts.1 += 1;
            false
        } else {
            counts.0 += constraints.len();
            true
        }
    }
}

fn add_boundary_constraint_through_existing_vertices(
    triangulation: &mut Cdt,
    split_x: &[SplitVertex],
    split_y: &[SplitVertex],
    chain: &mut Vec<(f64, FixedVertexHandle)>,
    front: FixedVertexHandle,
    back: FixedVertexHandle,
    counts: &mut (usize, usize),
) -> bool {
    if front == back {
        return false;
    }
    let front_position = triangulation.vertex(front).position();
    let back_position = triangulation.vertex(back).position();
    let front_point = Point2::new(front_position.x, front_position.y);
    let back_point = Point2::new(back_position.x, back_position.y);
    let (ax, ay) = (front_point.x, front_point.y);
    let (bx, by) = (back_point.x, back_point.y);
    let use_y = (ax - bx).abs() < (ay - by).abs();
    let min = if use_y { ay.min(by) } else { ax.min(bx) };
    let max = if use_y { ay.max(by) } else { ax.max(bx) };
    let (min_x, max_x) = (
        ax.min(bx) - SPLIT_BBOX_MARGIN,
        ax.max(bx) + SPLIT_BBOX_MARGIN,
    );
    let (min_y, max_y) = (
        ay.min(by) - SPLIT_BBOX_MARGIN,
        ay.max(by) + SPLIT_BBOX_MARGIN,
    );
    let sorted = if use_y { split_y } else { split_x };
    let range_start = sorted.partition_point(|vertex| {
        let coord = if use_y {
            vertex.point.y
        } else {
            vertex.point.x
        };
        coord < min - SPLIT_BBOX_MARGIN
    });
    let range_end = sorted.partition_point(|vertex| {
        let coord = if use_y {
            vertex.point.y
        } else {
            vertex.point.x
        };
        coord <= max + SPLIT_BBOX_MARGIN
    });
    chain.clear();
    sorted[range_start..range_end].iter().for_each(|vertex| {
        let point = vertex.point;
        if point.x < min_x || point.x > max_x || point.y < min_y || point.y > max_y {
            return;
        }
        if vertex.handle == front || vertex.handle == back {
            return;
        }
        if let Some(parameter) = boundary_segment_parameter(point, front_point, back_point) {
            chain.push((parameter, vertex.handle));
        }
    });
    chain.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
    let mut previous = front;
    for &(_, handle) in chain.iter() {
        if previous != handle {
            add_direct_boundary_constraint(triangulation, previous, handle, counts);
        }
        previous = handle;
    }
    if previous != back {
        add_direct_boundary_constraint(triangulation, previous, back, counts);
    }
    true
}

fn surface_is_nearly_planar(surface: &impl PreMeshableSurface, boundary: &PolyBoundary) -> bool {
    if surface.supports_periodic_complement_boundary()
        && (surface.period_u().is_some() || surface.period_v().is_some())
    {
        // A closed periodic analytic carrier is never planar, and the
        // five-point corner check aliases full-period domains (a full torus
        // samples only identical normals at symmetric parameter corners).
        return false;
    }
    let u0 = boundary.uv_min.x;
    let u1 = boundary.uv_max.x;
    let v0 = boundary.uv_min.y;
    let v1 = boundary.uv_max.y;
    if ![u0, u1, v0, v1].into_iter().all(f64::is_finite) {
        false
    } else {
        let center = ((u0 + u1) * 0.5, (v0 + v1) * 0.5);
        let normal = surface.normal(center.0, center.1);
        [(u0, v0), (u1, v0), (u0, v1), (u1, v1), center]
            .into_iter()
            .all(|(u, v)| normal.dot(surface.normal(u, v)) > 1.0 - 1.0e-6)
    }
}

/// Tessellates a bounded surface without any trimming.
///
/// Generates a structured grid from parameter division, then triangulates
/// each quad cell into two triangles. Skips CDT and inclusion tests entirely.
pub(super) fn untrimmed_tessellation<S>(
    surface: &S,
    range: ((f64, f64), (f64, f64)),
    tolerance: f64,
    primitive_mode: TessellationPrimitiveMode,
) -> PolygonMesh
where
    S: PreMeshableSurface,
{
    let (udiv, vdiv) = surface.parameter_division(range, tolerance);
    let nu = udiv.len();
    let nv = vdiv.len();
    let mut positions = Vec::with_capacity(nu * nv);
    let mut uv_coords = Vec::with_capacity(nu * nv);
    let mut normals = Vec::with_capacity(nu * nv);
    for u in &udiv {
        for v in &vdiv {
            positions.push(surface.subs(*u, *v));
            uv_coords.push(Vector2::new(*u, *v));
            normals.push(surface.normal(*u, *v));
        }
    }
    let idx = |i: usize, j: usize| -> usize { i * nv + j };
    let sv = |k: usize| -> StandardVertex { [k, k, k].into() };
    let (tri_faces, quad_faces) = if primitive_mode == TessellationPrimitiveMode::Triangles {
        let tri_faces: Vec<[StandardVertex; 3]> = (0..nu - 1)
            .flat_map(|i| {
                (0..nv - 1).flat_map(move |j| {
                    let a = idx(i, j);
                    let b = idx(i, j + 1);
                    let c = idx(i + 1, j + 1);
                    let d = idx(i + 1, j);
                    [[sv(a), sv(b), sv(c)], [sv(a), sv(c), sv(d)]]
                })
            })
            .collect();
        (tri_faces, Vec::new())
    } else {
        let quad_faces: Vec<[StandardVertex; 4]> = (0..nu - 1)
            .flat_map(|i| {
                (0..nv - 1).map(move |j| {
                    let a = idx(i, j);
                    let b = idx(i, j + 1);
                    let c = idx(i + 1, j + 1);
                    let d = idx(i + 1, j);
                    [sv(a), sv(b), sv(c), sv(d)]
                })
            })
            .collect();
        (Vec::new(), quad_faces)
    };
    let mut mesh = PolygonMesh::debug_new(
        StandardAttributes {
            positions,
            uv_coords,
            normals,
        },
        Faces::from_tri_and_quad_faces(tri_faces, quad_faces),
    );
    ensure_winding_matches_normals(&mut mesh);
    mesh
}

fn canonical_domain_uv<S: PreMeshableSurface>(surface: &S, uv: Point2) -> Point2 {
    let (u_range, v_range) = surface.try_range_tuple();
    let (Some((u0, u1)), Some((v0, v1))) = (u_range, v_range) else {
        return uv;
    };
    let snap_periodic = |value: f64, base: f64, period: f64| -> f64 {
        let wrapped = (value - base).rem_euclid(period);
        let snapped = if wrapped >= period - 1.0e-9 * period.max(1.0) {
            0.0
        } else {
            wrapped
        };
        base + snapped
    };
    let periodic_u = surface.period_u().is_some();
    let periodic_v = surface.period_v().is_some();
    let (mut u, mut v) = (uv.x, uv.y);
    if let Some(period) = surface.period_u() {
        u = snap_periodic(u, u0, period);
    }
    if let Some(period) = surface.period_v() {
        v = snap_periodic(v, v0, period);
    }
    let mid_u = 0.5 * (u0 + u1);
    let mid_v = 0.5 * (v0 + v1);
    if !periodic_u && periodic_v {
        let tolerance = 1.0e-7 * (u1 - u0).abs().max(1.0e-12);
        if (u - u0).abs() <= tolerance || (u - u1).abs() <= tolerance {
            let pole_radius = surface.derivative_v(u, mid_v).magnitude();
            let typical_radius = surface.derivative_v(mid_u, mid_v).magnitude();
            if pole_radius <= 1.0e-8 * typical_radius.max(1.0e-12) {
                u = if (u - u0).abs() <= tolerance { u0 } else { u1 };
                v = v0;
            }
        }
    } else if periodic_u && !periodic_v {
        let tolerance = 1.0e-7 * (v1 - v0).abs().max(1.0e-12);
        if (v - v0).abs() <= tolerance || (v - v1).abs() <= tolerance {
            let pole_radius = surface.derivative_u(mid_u, v).magnitude();
            let typical_radius = surface.derivative_u(mid_u, mid_v).magnitude();
            if pole_radius <= 1.0e-8 * typical_radius.max(1.0e-12) {
                v = if (v - v0).abs() <= tolerance { v0 } else { v1 };
                u = u0;
            }
        }
    }
    Point2::new(u, v)
}

/// Welds the periodic seams and collapsed poles of a fundamental-domain mesh.
///
/// The CDT works in the unwrapped parameter rectangle, so the seam rows and
/// pole rows arrive as separate vertices with slightly different coordinates.
/// Re-keying each vertex by its canonical parameter position and re-evaluating
/// it on the carrier merges those twins, and dropping degenerate triangles
/// leaves a closed, consistently wound mesh in 3D.
fn weld_periodic_domain_mesh<S: PreMeshableSurface>(surface: &S, mesh: &mut PolygonMesh) {
    let (u_range, v_range) = surface.try_range_tuple();
    let (Some((u0, u1)), Some((v0, v1))) = (u_range, v_range) else {
        return;
    };
    let quantum_u = 1.0e-8 * (u1 - u0).abs().max(1.0);
    let quantum_v = 1.0e-8 * (v1 - v0).abs().max(1.0);
    let old_uv = mesh.uv_coords().to_vec();
    let old_faces: Vec<Vec<StandardVertex>> =
        mesh.faces().face_iter().map(|face| face.to_vec()).collect();
    if old_faces.is_empty() || old_uv.is_empty() {
        return;
    }
    let mut face_indices: Vec<Vec<usize>> = Vec::with_capacity(old_faces.len());
    let mut unique_uvs: Vec<Point2> = Vec::new();
    let mut key_to_index: std::collections::HashMap<(i64, i64), usize> =
        std::collections::HashMap::new();
    for face in &old_faces {
        let mut indices = Vec::with_capacity(face.len());
        for vertex in face {
            let Some(uv_index) = vertex.uv else {
                return;
            };
            let Some(uv) = old_uv.get(uv_index) else {
                return;
            };
            let canonical = canonical_domain_uv(surface, Point2::new(uv.x, uv.y));
            let key = (
                ((canonical.x - u0) / quantum_u).round() as i64,
                ((canonical.y - v0) / quantum_v).round() as i64,
            );
            let index = match key_to_index.get(&key).copied() {
                Some(existing) => existing,
                None => {
                    let index = unique_uvs.len();
                    key_to_index.insert(key, index);
                    unique_uvs.push(canonical);
                    index
                }
            };
            indices.push(index);
        }
        face_indices.push(indices);
    }
    let positions: Vec<Point3> = unique_uvs
        .iter()
        .map(|uv| surface.evaluate(uv.x, uv.y))
        .collect();
    let uv_coords: Vec<Vector2> = unique_uvs
        .iter()
        .map(|uv| Vector2::new(uv.x, uv.y))
        .collect();
    let normals: Vec<Vector3> = unique_uvs
        .iter()
        .map(|uv| surface.normal(uv.x, uv.y))
        .collect();
    let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for point in &positions {
        min.x = min.x.min(point.x);
        min.y = min.y.min(point.y);
        min.z = min.z.min(point.z);
        max.x = max.x.max(point.x);
        max.y = max.y.max(point.y);
        max.z = max.z.max(point.z);
    }
    let extent = (max - min).magnitude().max(1.0e-12);
    let area_epsilon = 1.0e-12 * extent * extent;
    let mut tri_faces: Vec<[StandardVertex; 3]> = Vec::new();
    for indices in &face_indices {
        if indices.len() < 3 {
            continue;
        }
        for corner in 1..indices.len() - 1 {
            let (a, b, c) = (indices[0], indices[corner], indices[corner + 1]);
            if a == b || b == c || c == a {
                continue;
            }
            let area = (positions[b] - positions[a])
                .cross(positions[c] - positions[a])
                .magnitude();
            if !area.is_finite() || area <= area_epsilon {
                continue;
            }
            let vertex = |index: usize| StandardVertex {
                pos: index,
                uv: Some(index),
                nor: Some(index),
            };
            tri_faces.push([vertex(a), vertex(b), vertex(c)]);
        }
    }
    *mesh = PolygonMesh::debug_new(
        StandardAttributes {
            positions,
            uv_coords,
            normals,
        },
        Faces::from_tri_and_quad_faces(tri_faces, Vec::new()),
    );
}

/// Tessellates one surface trimmed by polyline.
pub(super) fn trimming_tessellation<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    primitive_config: TessellationPrimitiveOptions,
    face_idx: usize,
) -> PolygonMesh
where
    S: PreMeshableSurface,
{
    trimming_tessellation_with_curvature(
        surface,
        polyboundary,
        tolerance,
        primitive_config,
        face_idx,
        false,
        false,
    )
}

fn forced_tolerance(tolerance: f64) -> f64 {
    // Start from a coarse structured grid and let local conforming edge
    // bisection refine only the triangles that exceed the fidelity budget.
    tolerance * 64.0
}

fn tessellate_forced_curvature<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    face_idx: usize,
    repair_collapsed_poles: bool,
) -> PolygonMesh
where
    S: PreMeshableSurface,
{
    let mut mesh = cdt_trimming_tessellation_with_mode(
        surface,
        polyboundary,
        forced_tolerance(tolerance),
        face_idx,
        true,
        repair_collapsed_poles,
    );
    ensure_winding_matches_normals(&mut mesh);
    adaptive::refine_face_for_fidelity(surface, &mut mesh, tolerance * 3.0, polyboundary);
    mesh
}

pub(super) fn trimming_tessellation_with_curvature<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    primitive_config: TessellationPrimitiveOptions,
    face_idx: usize,
    force_curvature: bool,
    repair_collapsed_poles: bool,
) -> PolygonMesh
where
    S: PreMeshableSurface,
{
    let mut mesh = build_trimming_tessellation_with_curvature(
        surface,
        polyboundary,
        tolerance,
        primitive_config,
        face_idx,
        force_curvature,
        repair_collapsed_poles,
    );
    if uses_fundamental_periodic_domain(surface, polyboundary) {
        weld_periodic_domain_mesh(surface, &mut mesh);
    }
    mesh
}

fn uses_fundamental_periodic_domain<S: PreMeshableSurface>(
    surface: &S,
    boundary: &PolyBoundary,
) -> bool {
    if !surface.supports_periodic_complement_boundary()
        || (surface.period_u().is_none() && surface.period_v().is_none())
    {
        return false;
    }
    if ![
        boundary.uv_min.x,
        boundary.uv_min.y,
        boundary.uv_max.x,
        boundary.uv_max.y,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return false;
    }
    let (u_range, v_range) = surface.try_range_tuple();
    let spans = |period: Option<f64>, range: Option<(f64, f64)>, min: f64, max: f64| {
        let span = max - min;
        match period {
            Some(period) if period > 0.0 => span >= period * (1.0 - 1.0e-6),
            _ => range.is_some_and(|(low, high)| {
                let expected = (high - low).abs();
                span >= expected * (1.0 - 1.0e-6)
            }),
        }
    };
    spans(
        surface.period_u(),
        u_range,
        boundary.uv_min.x,
        boundary.uv_max.x,
    ) && spans(
        surface.period_v(),
        v_range,
        boundary.uv_min.y,
        boundary.uv_max.y,
    )
}

fn build_trimming_tessellation_with_curvature<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    primitive_config: TessellationPrimitiveOptions,
    face_idx: usize,
    force_curvature: bool,
    repair_collapsed_poles: bool,
) -> PolygonMesh
where
    S: PreMeshableSurface,
{
    if primitive_config.mode == TessellationPrimitiveMode::IsoQuads {
        if let Some(mut mesh) =
            iso_quad_trimmed_tessellation(surface, polyboundary, tolerance, face_idx)
        {
            ensure_winding_matches_normals(&mut mesh);
            if force_curvature {
                retessellate_with_curvature(
                    surface,
                    polyboundary,
                    tolerance,
                    face_idx,
                    &mut mesh,
                    repair_collapsed_poles,
                );
            } else {
                force_curvature_if_coarse(
                    surface,
                    polyboundary,
                    tolerance,
                    face_idx,
                    &mut mesh,
                    repair_collapsed_poles,
                );
            }
            mesh
        } else {
            let mut mesh = if force_curvature {
                tessellate_forced_curvature(
                    surface,
                    polyboundary,
                    tolerance,
                    face_idx,
                    repair_collapsed_poles,
                )
            } else {
                cdt_trimming_tessellation_with_mode(
                    surface,
                    polyboundary,
                    tolerance,
                    face_idx,
                    false,
                    repair_collapsed_poles,
                )
            };
            ensure_winding_matches_normals(&mut mesh);
            if !force_curvature {
                force_curvature_if_coarse(
                    surface,
                    polyboundary,
                    tolerance,
                    face_idx,
                    &mut mesh,
                    repair_collapsed_poles,
                );
            }
            mesh
        }
    } else {
        let forced_first = force_curvature;
        let mut mesh = if forced_first {
            tessellate_forced_curvature(
                surface,
                polyboundary,
                tolerance,
                face_idx,
                repair_collapsed_poles,
            )
        } else {
            cdt_trimming_tessellation_with_mode(
                surface,
                polyboundary,
                tolerance,
                face_idx,
                false,
                repair_collapsed_poles,
            )
        };
        ensure_winding_matches_normals(&mut mesh);
        if !forced_first && adaptive::coarse_face_needs_curvature(surface, &mesh, tolerance) {
            retessellate_with_curvature(
                surface,
                polyboundary,
                tolerance,
                face_idx,
                &mut mesh,
                repair_collapsed_poles,
            );
        }
        apply_primitive_mode(&mut mesh, primitive_config);
        mesh
    }
}

fn retessellate_with_curvature<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    face_idx: usize,
    mesh: &mut PolygonMesh,
    repair_collapsed_poles: bool,
) where
    S: PreMeshableSurface,
{
    *mesh = tessellate_forced_curvature(
        surface,
        polyboundary,
        tolerance,
        face_idx,
        repair_collapsed_poles,
    );
}

fn force_curvature_if_coarse<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    face_idx: usize,
    mesh: &mut PolygonMesh,
    repair_collapsed_poles: bool,
) where
    S: PreMeshableSurface,
{
    if adaptive::coarse_face_needs_curvature(surface, mesh, tolerance) {
        retessellate_with_curvature(
            surface,
            polyboundary,
            tolerance,
            face_idx,
            mesh,
            repair_collapsed_poles,
        );
    }
}

fn cdt_trimming_tessellation<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    face_idx: usize,
) -> PolygonMesh
where
    S: PreMeshableSurface,
{
    cdt_trimming_tessellation_with_mode(surface, polyboundary, tolerance, face_idx, false, false)
}

#[optimize(speed)]
fn cdt_trimming_tessellation_with_mode<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    face_idx: usize,
    force_curvature: bool,
    repair_collapsed_poles: bool,
) -> PolygonMesh
where
    S: PreMeshableSurface,
{
    structured::try_structured_tessellation(
        surface,
        polyboundary,
        tolerance,
        face_idx,
        force_curvature,
        repair_collapsed_poles,
    )
    .unwrap_or_else(|| {
        cdt_trimming_tessellation_incremental(
            surface,
            polyboundary,
            tolerance,
            face_idx,
            force_curvature,
        )
    })
}

#[optimize(speed)]
fn cdt_trimming_tessellation_incremental<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    face_idx: usize,
    force_curvature: bool,
) -> PolygonMesh
where
    S: PreMeshableSurface,
{
    let mut triangulation = Cdt::new();
    let mut boundary_map = HashMap::<FixedVertexHandle, Point3>::default();
    let insert_boundary_start = Instant::now();
    let (boundary_vertices, added_constraints, skipped_constraints) =
        polyboundary.insert_to(&mut triangulation, &mut boundary_map);
    log_mesh_trace(
        face_idx,
        "cdt_boundary",
        format!(
            "loops={} boundary_vertices={} constraints={} skipped_constraints={}",
            polyboundary.loops.len(),
            boundary_vertices,
            added_constraints,
            skipped_constraints,
        ),
        insert_boundary_start,
    );
    let insert_surface_start = Instant::now();
    insert_surface(
        &mut triangulation,
        surface,
        polyboundary,
        tolerance,
        face_idx,
        force_curvature,
    );
    log_mesh_trace(
        face_idx,
        "cdt_surface",
        format!("vertices={}", triangulation.num_vertices()),
        insert_surface_start,
    );
    triangulation_into_polymesh(
        triangulation.vertices(),
        triangulation.inner_faces(),
        triangulation.num_vertices(),
        surface,
        polyboundary,
        &boundary_map,
    )
}

fn iso_quad_trimmed_tessellation<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    face_idx: usize,
) -> Option<PolygonMesh>
where
    S: PreMeshableSurface,
{
    let range = (
        (polyboundary.uv_min.x, polyboundary.uv_max.x),
        (polyboundary.uv_min.y, polyboundary.uv_max.y),
    );
    let division_start = Instant::now();
    let (udiv, vdiv) = densify_surface_divisions(
        &surface,
        range,
        surface.parameter_division(range, tolerance),
        tolerance,
    );
    log_mesh_trace(
        face_idx,
        "iso_division",
        format!("udiv={} vdiv={}", udiv.len(), vdiv.len()),
        division_start,
    );
    let (nu, nv) = (udiv.len(), vdiv.len());
    if nu < 2 || nv < 2 {
        return None;
    }
    let idx = |i: usize, j: usize| -> usize { i * nv + j };
    let sv = |k: usize| -> StandardVertex { [k, k, k].into() };
    let positions = udiv
        .iter()
        .flat_map(|u| vdiv.iter().map(move |v| surface.subs(*u, *v)))
        .collect::<Vec<_>>();
    let uv_coords = udiv
        .iter()
        .flat_map(|u| vdiv.iter().map(move |v| Vector2::new(*u, *v)))
        .collect::<Vec<_>>();
    let normals = udiv
        .iter()
        .flat_map(|u| vdiv.iter().map(move |v| surface.normal(*u, *v)))
        .collect::<Vec<_>>();
    let inside = udiv
        .iter()
        .flat_map(|u| {
            vdiv.iter()
                .map(move |v| polyboundary.include(Point2::new(*u, *v)))
        })
        .collect::<Vec<_>>();
    let nv_cells = nv - 1;
    let (udiv_ref, vdiv_ref, inside_ref) = (&udiv, &vdiv, &inside);
    let full_cells = (0..nu - 1)
        .flat_map(|i| {
            (0..nv - 1).map(move |j| {
                let corner_indices = [idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)];
                let corners_inside = corner_indices.into_iter().all(|k| inside_ref[k]);
                if !corners_inside {
                    false
                } else {
                    let (u0, u1) = (udiv_ref[i], udiv_ref[i + 1]);
                    let (v0, v1) = (vdiv_ref[j], vdiv_ref[j + 1]);
                    let center = Point2::new((u0 + u1) * 0.5, (v0 + v1) * 0.5);
                    let edge_midpoints = [
                        Point2::new((u0 + u1) * 0.5, v0),
                        Point2::new(u1, (v0 + v1) * 0.5),
                        Point2::new((u0 + u1) * 0.5, v1),
                        Point2::new(u0, (v0 + v1) * 0.5),
                    ];
                    polyboundary.include(center)
                        && edge_midpoints
                            .into_iter()
                            .all(|midpoint| polyboundary.include(midpoint))
                }
            })
        })
        .collect::<Vec<_>>();
    let interior_quads = full_cells
        .iter()
        .enumerate()
        .filter_map(|(cell_index, is_full)| {
            if *is_full {
                let i = cell_index / nv_cells;
                let j = cell_index % nv_cells;
                let a = idx(i, j);
                let b = idx(i, j + 1);
                let c = idx(i + 1, j + 1);
                let d = idx(i + 1, j);
                Some([sv(a), sv(b), sv(c), sv(d)])
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    if interior_quads.is_empty() {
        None
    } else {
        let mut interior_mesh = PolygonMesh::debug_new(
            StandardAttributes {
                positions,
                uv_coords,
                normals,
            },
            Faces::from_tri_and_quad_faces(Vec::new(), interior_quads),
        );
        let mut boundary_mesh =
            cdt_trimming_tessellation(surface, polyboundary, tolerance, face_idx);
        let boundary_triangles = boundary_mesh
            .tri_faces()
            .iter()
            .copied()
            .filter(|triangle| {
                !triangle_is_in_full_cell(
                    *triangle,
                    boundary_mesh.uv_coords(),
                    &udiv,
                    &vdiv,
                    &full_cells,
                )
            })
            .collect::<Vec<_>>();
        let boundary_quads = boundary_mesh
            .quad_faces()
            .iter()
            .copied()
            .filter(|quad| {
                !quad_is_in_full_cell(*quad, boundary_mesh.uv_coords(), &udiv, &vdiv, &full_cells)
            })
            .collect::<Vec<_>>();
        {
            let editor = boundary_mesh.debug_editor();
            *editor.faces = Faces::from_tri_and_quad_faces(boundary_triangles, boundary_quads);
        }
        interior_mesh.merge(boundary_mesh);
        Some(interior_mesh)
    }
}

fn triangle_is_in_full_cell(
    triangle: [StandardVertex; 3],
    uv_coords: &[Vector2],
    udiv: &[f64],
    vdiv: &[f64],
    full_cells: &[bool],
) -> bool {
    triangle_center_uv(triangle, uv_coords)
        .is_some_and(|uv| uv_is_in_full_cell(uv, udiv, vdiv, full_cells))
}

fn quad_is_in_full_cell(
    quad: [StandardVertex; 4],
    uv_coords: &[Vector2],
    udiv: &[f64],
    vdiv: &[f64],
    full_cells: &[bool],
) -> bool {
    quad_center_uv(quad, uv_coords).is_some_and(|uv| uv_is_in_full_cell(uv, udiv, vdiv, full_cells))
}

fn triangle_center_uv(triangle: [StandardVertex; 3], uv_coords: &[Vector2]) -> Option<Vector2> {
    let uv0 = uv_coords[*triangle[0].uv.as_ref()?];
    let uv1 = uv_coords[*triangle[1].uv.as_ref()?];
    let uv2 = uv_coords[*triangle[2].uv.as_ref()?];
    Some((uv0 + uv1 + uv2) / 3.0)
}

fn quad_center_uv(quad: [StandardVertex; 4], uv_coords: &[Vector2]) -> Option<Vector2> {
    let uv0 = uv_coords[*quad[0].uv.as_ref()?];
    let uv1 = uv_coords[*quad[1].uv.as_ref()?];
    let uv2 = uv_coords[*quad[2].uv.as_ref()?];
    let uv3 = uv_coords[*quad[3].uv.as_ref()?];
    Some((uv0 + uv1 + uv2 + uv3) / 4.0)
}

fn uv_is_in_full_cell(uv: Vector2, udiv: &[f64], vdiv: &[f64], full_cells: &[bool]) -> bool {
    if vdiv.len() < 2 {
        false
    } else {
        let nv_cells = vdiv.len() - 1;
        if let (Some(i), Some(j)) = (
            parameter_cell_index(udiv, uv.x),
            parameter_cell_index(vdiv, uv.y),
        ) {
            full_cells.get(i * nv_cells + j).copied().unwrap_or(false)
        } else {
            false
        }
    }
}

fn parameter_cell_index(parameters: &[f64], value: f64) -> Option<usize> {
    if parameters.len() < 2 || value < parameters[0] || value > parameters[parameters.len() - 1] {
        None
    } else {
        let upper = parameters.partition_point(|sample| *sample <= value);
        if upper == 0 {
            None
        } else if upper >= parameters.len() {
            Some(parameters.len() - 2)
        } else {
            Some(upper - 1)
        }
    }
}

fn apply_primitive_mode(mesh: &mut PolygonMesh, primitive_config: TessellationPrimitiveOptions) {
    if primitive_config.mode != TessellationPrimitiveMode::Triangles {
        mesh.quadrangulate(
            primitive_config.plane_tolerance,
            primitive_config.score_tolerance,
        );
        if primitive_config.mode == TessellationPrimitiveMode::AllQuads {
            force_all_triangles_to_quads(mesh, primitive_config);
        }
    }
}

fn force_all_triangles_to_quads(
    mesh: &mut PolygonMesh,
    primitive_config: TessellationPrimitiveOptions,
) {
    if mesh.tri_faces().is_empty() {
        return;
    }
    let normal_blend_angle = primitive_config.normal_blend_angle;
    let triangles = mesh.tri_faces().clone();
    let mut quadrangles = mesh.quad_faces().clone();
    let mut midpoint_cache = HashMap::<(VertexKey, VertexKey), StandardVertex>::default();
    triangles.into_iter().for_each(|triangle| {
        let [vertex0, vertex1, vertex2] = triangle;
        let point0 = mesh.positions()[vertex0.pos];
        let point1 = mesh.positions()[vertex1.pos];
        let point2 = mesh.positions()[vertex2.pos];
        let point01 = point0.midpoint(point1);
        let point12 = point1.midpoint(point2);
        let point20 = point2.midpoint(point0);
        let center_point =
            Point3::from_vec((point0.to_vec() + point1.to_vec() + point2.to_vec()) / 3.0);
        let split_quads = [
            [point0, point01, center_point, point20],
            [point1, point12, center_point, point01],
            [point2, point20, center_point, point12],
        ];
        let quality_ok = split_quads
            .into_iter()
            .all(|quad| quad_passes_quality_gates(quad, primitive_config));
        if quality_ok {
            let midpoint01 = midpoint_for_edge(
                mesh,
                &mut midpoint_cache,
                vertex0,
                vertex1,
                normal_blend_angle,
            );
            let midpoint12 = midpoint_for_edge(
                mesh,
                &mut midpoint_cache,
                vertex1,
                vertex2,
                normal_blend_angle,
            );
            let midpoint20 = midpoint_for_edge(
                mesh,
                &mut midpoint_cache,
                vertex2,
                vertex0,
                normal_blend_angle,
            );
            let center = create_centroid_vertex(mesh, triangle, normal_blend_angle);
            quadrangles.extend([
                [vertex0, midpoint01, center, midpoint20],
                [vertex1, midpoint12, center, midpoint01],
                [vertex2, midpoint20, center, midpoint12],
            ]);
        } else {
            quadrangles.push([vertex0, vertex1, vertex2, vertex2]);
        }
    });
    {
        let editor = mesh.debug_editor();
        *editor.faces = Faces::from_tri_and_quad_faces(Vec::new(), quadrangles);
    }
    ensure_winding_matches_normals(mesh);
}

type VertexKey = (usize, Option<usize>, Option<usize>);

fn midpoint_for_edge(
    mesh: &mut PolygonMesh,
    midpoint_cache: &mut HashMap<(VertexKey, VertexKey), StandardVertex>,
    vertex0: StandardVertex,
    vertex1: StandardVertex,
    normal_blend_angle: f64,
) -> StandardVertex {
    let key = edge_key(vertex0, vertex1);
    if let Some(vertex) = midpoint_cache.get(&key) {
        *vertex
    } else {
        let midpoint = create_midpoint_vertex(mesh, vertex0, vertex1, normal_blend_angle);
        midpoint_cache.insert(key, midpoint);
        midpoint
    }
}

fn edge_key(vertex0: StandardVertex, vertex1: StandardVertex) -> (VertexKey, VertexKey) {
    let key0 = (vertex0.pos, vertex0.uv, vertex0.nor);
    let key1 = (vertex1.pos, vertex1.uv, vertex1.nor);
    if key0 <= key1 {
        (key0, key1)
    } else {
        (key1, key0)
    }
}

fn quad_passes_quality_gates(
    quad: [Point3; 4],
    primitive_config: TessellationPrimitiveOptions,
) -> bool {
    let area = quad_area(quad);
    let convex = is_convex_quad(quad);
    let corner_angles_ok = quad.iter().enumerate().all(|(index, _)| {
        corner_angle(quad, index)
            .is_some_and(|angle| angle <= primitive_config.maximum_corner_angle)
    });
    area >= primitive_config.minimum_area && convex && corner_angles_ok
}

fn quad_area(quad: [Point3; 4]) -> f64 {
    triangle_area(quad[0], quad[1], quad[2]) + triangle_area(quad[0], quad[2], quad[3])
}

fn triangle_area(point0: Point3, point1: Point3, point2: Point3) -> f64 {
    let vector0 = point1.to_vec() - point0.to_vec();
    let vector1 = point2.to_vec() - point0.to_vec();
    vector0.cross(vector1).magnitude() * 0.5
}

fn is_convex_quad(quad: [Point3; 4]) -> bool {
    let diagonal0 = quad[1].to_vec() - quad[0].to_vec();
    let diagonal1 = quad[2].to_vec() - quad[0].to_vec();
    let normal = diagonal0.cross(diagonal1);
    if normal.so_small() {
        false
    } else {
        let (has_positive, has_negative, has_nonzero) = quad
            .iter()
            .enumerate()
            .map(|(index, _)| corner_turn(quad, index, normal))
            .fold(
                (false, false, false),
                |(positive, negative, nonzero), turn| {
                    (
                        positive || turn > TOLERANCE,
                        negative || turn < -TOLERANCE,
                        nonzero || f64::abs(turn) > TOLERANCE,
                    )
                },
            );
        has_nonzero && !(has_positive && has_negative)
    }
}

fn corner_turn(quad: [Point3; 4], index: usize, normal: Vector3) -> f64 {
    let previous = quad[(index + 3) % 4];
    let current = quad[index];
    let next = quad[(index + 1) % 4];
    let edge0 = current.to_vec() - previous.to_vec();
    let edge1 = next.to_vec() - current.to_vec();
    edge0.cross(edge1).dot(normal)
}

fn corner_angle(quad: [Point3; 4], index: usize) -> Option<f64> {
    let previous = quad[(index + 3) % 4];
    let current = quad[index];
    let next = quad[(index + 1) % 4];
    let vector0 = previous.to_vec() - current.to_vec();
    let vector1 = next.to_vec() - current.to_vec();
    let length0 = vector0.magnitude();
    let length1 = vector1.magnitude();
    if length0.so_small() || length1.so_small() {
        None
    } else {
        let cosine = (vector0.dot(vector1) / (length0 * length1)).clamp(-1.0, 1.0);
        Some(cosine.acos())
    }
}

fn create_midpoint_vertex(
    mesh: &mut PolygonMesh,
    vertex0: StandardVertex,
    vertex1: StandardVertex,
    normal_blend_angle: f64,
) -> StandardVertex {
    let point0 = mesh.positions()[vertex0.pos];
    let point1 = mesh.positions()[vertex1.pos];
    let position = point0.midpoint(point1);
    let position_index = mesh.positions().len();
    mesh.push_position(position);

    let uv_coord = match (vertex0.uv, vertex1.uv) {
        (Some(index0), Some(index1)) => {
            Some((mesh.uv_coords()[index0] + mesh.uv_coords()[index1]) / 2.0)
        }
        _ => None,
    };
    let uv_index = uv_coord.map(|uv_coord| {
        let index = mesh.uv_coords().len();
        mesh.push_uv_coord(uv_coord);
        index
    });

    let normal = match (vertex0.nor, vertex1.nor) {
        (Some(index0), Some(index1)) => Some(blend_normals(
            mesh.normals()[index0],
            mesh.normals()[index1],
            normal_blend_angle,
        )),
        _ => None,
    };
    let normal_index = normal.map(|normal| {
        let index = mesh.normals().len();
        mesh.extend_normals([normal]);
        index
    });

    StandardVertex {
        pos: position_index,
        uv: uv_index,
        nor: normal_index,
    }
}

fn create_centroid_vertex(
    mesh: &mut PolygonMesh,
    triangle: [StandardVertex; 3],
    normal_blend_angle: f64,
) -> StandardVertex {
    let [vertex0, vertex1, vertex2] = triangle;
    let point0 = mesh.positions()[vertex0.pos];
    let point1 = mesh.positions()[vertex1.pos];
    let point2 = mesh.positions()[vertex2.pos];
    let position = Point3::from_vec((point0.to_vec() + point1.to_vec() + point2.to_vec()) / 3.0);
    let position_index = mesh.positions().len();
    mesh.push_position(position);

    let uv_coord = match (vertex0.uv, vertex1.uv, vertex2.uv) {
        (Some(index0), Some(index1), Some(index2)) => Some(
            (mesh.uv_coords()[index0] + mesh.uv_coords()[index1] + mesh.uv_coords()[index2]) / 3.0,
        ),
        _ => None,
    };
    let uv_index = uv_coord.map(|uv_coord| {
        let index = mesh.uv_coords().len();
        mesh.push_uv_coord(uv_coord);
        index
    });

    let normal = match (vertex0.nor, vertex1.nor, vertex2.nor) {
        (Some(index0), Some(index1), Some(index2)) => {
            let normal01 = blend_normals(
                mesh.normals()[index0],
                mesh.normals()[index1],
                normal_blend_angle,
            );
            Some(blend_normals(
                normal01,
                mesh.normals()[index2],
                normal_blend_angle,
            ))
        }
        _ => None,
    };
    let normal_index = normal.map(|normal| {
        let index = mesh.normals().len();
        mesh.extend_normals([normal]);
        index
    });

    StandardVertex {
        pos: position_index,
        uv: uv_index,
        nor: normal_index,
    }
}

fn blend_normals(normal0: Vector3, normal1: Vector3, normal_blend_angle: f64) -> Vector3 {
    let cosine = normal0.dot(normal1);
    let min_cosine = f64::cos(normal_blend_angle);
    let blended = if cosine < min_cosine {
        normal0
    } else {
        normal0 + normal1
    };
    let magnitude = blended.magnitude();
    if magnitude.so_small() {
        normal0
    } else {
        blended / magnitude
    }
}

fn surface_axis_point<S: ParametricSurface3D>(
    surface: &S,
    axis: usize,
    axis_value: f64,
    other_value: f64,
) -> Point3 {
    if axis == 0 {
        surface.subs(axis_value, other_value)
    } else {
        surface.subs(other_value, axis_value)
    }
}

fn division_axis_length<S: ParametricSurface3D>(
    surface: &S,
    divisions: &[f64],
    axis: usize,
    other_value: f64,
) -> f64 {
    divisions
        .windows(2)
        .map(|window| {
            surface_axis_point(surface, axis, window[0], other_value).distance(surface_axis_point(
                surface,
                axis,
                window[1],
                other_value,
            ))
        })
        .sum()
}

fn desired_span_intervals(length: f64, tolerance: f64) -> usize {
    let max_segment_length = f64::max(tolerance * SURFACE_SPAN_TOLERANCE_FACTOR, TOLERANCE);
    if length.is_finite() && max_segment_length.is_finite() && max_segment_length > 0.0 {
        f64::ceil(length / max_segment_length - 1.0e-9)
            .max(1.0)
            .min(MAX_SURFACE_SPAN_INTERVALS as f64) as usize
    } else {
        1
    }
}

fn densify_divisions(
    mut divisions: Vec<f64>,
    range: (f64, f64),
    desired_intervals: usize,
) -> Vec<f64> {
    if divisions.len() < 2 {
        divisions = vec![range.0, range.1];
    }
    if let (Some(start), Some(end)) = (divisions.first().copied(), divisions.last().copied())
        && desired_intervals > divisions.len().saturating_sub(1)
        && start.is_finite()
        && end.is_finite()
        && !(end - start).so_small()
    {
        divisions = (0..=desired_intervals)
            .map(|index| start + (end - start) * index as f64 / desired_intervals as f64)
            .collect();
    }
    divisions
}

fn densify_surface_divisions<S: ParametricSurface3D>(
    surface: &S,
    range: ((f64, f64), (f64, f64)),
    divisions: (Vec<f64>, Vec<f64>),
    tolerance: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (udiv, vdiv) = divisions;
    let vmid = (range.1.0 + range.1.1) * 0.5;
    let umid = (range.0.0 + range.0.1) * 0.5;
    let u_length = division_axis_length(surface, &udiv, 0, vmid);
    let v_length = division_axis_length(surface, &vdiv, 1, umid);
    (
        densify_divisions(udiv, range.0, desired_span_intervals(u_length, tolerance)),
        densify_divisions(vdiv, range.1, desired_span_intervals(v_length, tolerance)),
    )
}

/// Inserts parameter divisions into triangulation.
fn insert_surface(
    triangulation: &mut Cdt,
    surface: impl PreMeshableSurface,
    polyline: &PolyBoundary,
    tolerance: f64,
    face_idx: usize,
    force_curvature: bool,
) {
    let range = (
        (polyline.uv_min.x, polyline.uv_max.x),
        (polyline.uv_min.y, polyline.uv_max.y),
    );
    if !force_curvature && surface_is_nearly_planar(&surface, polyline) {
        log_mesh_trace(
            face_idx,
            "parameter_division",
            format!(
                "range=({:.6},{:.6})x({:.6},{:.6}) planar_skip=true",
                range.0.0, range.0.1, range.1.0, range.1.1,
            ),
            Instant::now(),
        );
        log_mesh_trace(
            face_idx,
            "insert_surface",
            "inserted_points=0",
            Instant::now(),
        );
        return;
    }
    let division_start = Instant::now();
    let initial_divisions = if force_curvature {
        algo::surface::parameter_division_rigid_invariant(&surface, range, tolerance)
    } else {
        surface.parameter_division(range, tolerance)
    };
    let (udiv, vdiv) = densify_surface_divisions(&surface, range, initial_divisions, tolerance);
    log_mesh_trace(
        face_idx,
        "parameter_division",
        format!(
            "range=({:.6},{:.6})x({:.6},{:.6}) udiv={} vdiv={}",
            range.0.0,
            range.0.1,
            range.1.0,
            range.1.1,
            udiv.len(),
            vdiv.len(),
        ),
        division_start,
    );
    let insert_start = Instant::now();
    let mut split_x = triangulation
        .vertices()
        .map(|vertex| {
            let point = *vertex.as_ref();
            SplitVertex {
                handle: vertex.fix(),
                point: Point2::new(point.x, point.y),
            }
        })
        .collect::<Vec<_>>();
    let mut split_y = split_x.clone();
    split_x.sort_by(|lhs, rhs| lhs.point.x.total_cmp(&rhs.point.x));
    split_y.sort_by(|lhs, rhs| lhs.point.y.total_cmp(&rhs.point.y));
    let mut chain = Vec::<(f64, FixedVertexHandle)>::new();
    let vcount = vdiv.len();
    let insert_res: Vec<Vec<Option<(FixedVertexHandle, Point2)>>> = udiv
        .into_iter()
        .enumerate()
        .map(|(u_index, u)| {
            let mut row = vec![None; vcount];
            let reversed = u_index % 2 == 1;
            (0..vcount).for_each(|step| {
                let v_index = match reversed {
                    true => vcount - 1 - step,
                    false => step,
                };
                let v = vdiv[v_index];
                let uv = Point2::new(u, v);
                if polyline.include(uv) {
                    row[v_index] = triangulation
                        .insert(SPoint2::new(u, v))
                        .ok()
                        .map(|handle| (handle, uv));
                }
            });
            row
        })
        .collect();
    insert_res.windows(2).for_each(|vec| {
        vec[0].windows(2).zip(&vec[1]).for_each(|(a, z)| {
            if let Some(x) = a[0] {
                if let Some(y) = a[1] {
                    add_constraint_through_existing_vertices(
                        triangulation,
                        &split_x,
                        &split_y,
                        &mut chain,
                        x,
                        y,
                    );
                }
                if let Some(z) = z {
                    add_constraint_through_existing_vertices(
                        triangulation,
                        &split_x,
                        &split_y,
                        &mut chain,
                        x,
                        *z,
                    );
                }
            }
        });
        let idx = vec[0].len() - 1;
        if let (Some(x), Some(y)) = (vec[0][idx], vec[1][idx]) {
            add_constraint_through_existing_vertices(
                triangulation,
                &split_x,
                &split_y,
                &mut chain,
                x,
                y,
            );
        }
    });
    let inserted_points = insert_res
        .iter()
        .flatten()
        .filter(|vertex| vertex.is_some())
        .count();
    log_mesh_trace(
        face_idx,
        "insert_surface",
        format!("inserted_points={inserted_points}"),
        insert_start,
    );
}

/// Converts triangulation into `PolygonMesh`.
fn triangulation_into_polymesh<'a>(
    vertices: VertexIterator<'a, SPoint2, (), CdtEdge<()>, ()>,
    triangles: InnerFaceIterator<'a, SPoint2, (), CdtEdge<()>, ()>,
    num_vertices: usize,
    surface: &impl ParametricSurface3D,
    polyline: &PolyBoundary,
    boundary_map: &HashMap<FixedVertexHandle, Point3>,
) -> PolygonMesh {
    let mut positions = Vec::<Point3>::with_capacity(num_vertices);
    let mut uv_coords = Vec::<Vector2>::with_capacity(num_vertices);
    let mut normals = Vec::<Vector3>::with_capacity(num_vertices);
    let mut boundary_points = vec![None::<Point3>; num_vertices];
    for (&handle, &point) in boundary_map {
        boundary_points[handle.index()] = Some(point);
    }
    let mut vmap = vec![
        StandardVertex {
            pos: 0,
            uv: None,
            nor: None,
        };
        num_vertices
    ];
    for (index, vertex) in vertices.enumerate() {
        let p = *vertex.as_ref();
        let handle = vertex.fix();
        let (evaluated, normal) = surface.evaluate_with_normal(p.x, p.y);
        let point = boundary_points[handle.index()].unwrap_or(evaluated);
        positions.push(point);
        uv_coords.push(Vector2::new(p.x, p.y));
        normals.push(normal);
        vmap[handle.index()] = StandardVertex {
            pos: index,
            uv: Some(index),
            nor: Some(index),
        };
    }
    let filtered: Vec<_> = triangles
        .map(|tri| tri.vertices())
        .filter(|tri| {
            fn sp2cg(p: SPoint2) -> Point2 {
                Point2::new(p.x, p.y)
            }
            let tri = array![i => sp2cg(*tri[i].as_ref()); 3];
            let (a, b) = (tri[1] - tri[0], tri[2] - tri[0]);
            let c = tri[0] + (a + b) / 3.0;
            let area = a.x * b.y - a.y * b.x;
            polyline.include(c) && !area.so_small2()
        })
        .collect();
    let tri_faces: Vec<[StandardVertex; 3]> = filtered
        .into_iter()
        .map(|tri| array![i => vmap[tri[i].fix().index()]; 3])
        .collect();
    let tri_faces = drop_near_coincident_triangles(tri_faces, &positions);
    PolygonMesh::debug_new(
        StandardAttributes {
            positions,
            uv_coords,
            normals,
        },
        Faces::from_tri_and_quad_faces(tri_faces, Vec::new()),
    )
}

/// Drops zero-area triangles whose three vertices are distinct and collinear.
///
/// Collapsed-pole cells with two coincident corners are kept because their
/// repeated vertex carries no oriented area; only the distinct-vertex sliver
/// strip that a periodic seam can leave along a generator (a sharp cone apex)
/// is removed, and triangle winding is left untouched.
pub(super) fn drop_collinear_sliver_triangles(
    triangles: Vec<[StandardVertex; 3]>,
    positions: &[Point3],
) -> Vec<[StandardVertex; 3]> {
    triangles
        .into_iter()
        .filter(|triangle| {
            let p0 = positions[triangle[0].pos];
            let p1 = positions[triangle[1].pos];
            let p2 = positions[triangle[2].pos];
            let edge01 = (p1 - p0).magnitude2();
            let edge12 = (p2 - p1).magnitude2();
            let edge20 = (p0 - p2).magnitude2();
            let longest_edge2 = edge01.max(edge12).max(edge20);
            let shortest_edge2 = edge01.min(edge12).min(edge20);
            if shortest_edge2 == 0.0 {
                return true;
            }
            if shortest_edge2 <= longest_edge2 * 1.0e-18 {
                return false;
            }
            let magnitude = (p1 - p0).cross(p2 - p0).magnitude();
            magnitude.is_finite()
                && longest_edge2.is_finite()
                && longest_edge2 > 0.0
                && magnitude > 1.0e-24
                && magnitude > longest_edge2 * 1.0e-12
        })
        .collect()
}

/// Drops triangles with two numerically distinct but coincident vertices.
///
/// Exact coincident-vertex pole cells are preserved; only cells whose two
/// vertices differ by floating-point noise are removed so they cannot feed a
/// meaningless normal to winding probes.
pub(super) fn drop_near_coincident_triangles(
    triangles: Vec<[StandardVertex; 3]>,
    positions: &[Point3],
) -> Vec<[StandardVertex; 3]> {
    triangles
        .into_iter()
        .filter(|triangle| {
            let p0 = positions[triangle[0].pos];
            let p1 = positions[triangle[1].pos];
            let p2 = positions[triangle[2].pos];
            let edge01 = (p1 - p0).magnitude2();
            let edge12 = (p2 - p1).magnitude2();
            let edge20 = (p0 - p2).magnitude2();
            let longest_edge2 = edge01.max(edge12).max(edge20);
            let shortest_edge2 = edge01.min(edge12).min(edge20);
            !(shortest_edge2 > 0.0
                && longest_edge2.is_finite()
                && longest_edge2 > 0.0
                && shortest_edge2 <= longest_edge2 * 1.0e-18)
        })
        .collect()
}
/// Drops triangles whose 3D image collapses to zero area (collapsed carrier
/// boundaries such as revolve poles) and restores winding of any child folded
/// against the carrier normal.
pub(super) fn sanitize_surface_triangles(
    triangles: Vec<[StandardVertex; 3]>,
    positions: &[Point3],
    normals: &[Vector3],
) -> Vec<[StandardVertex; 3]> {
    triangles
        .into_iter()
        .filter_map(|mut triangle| {
            let p0 = positions[triangle[0].pos];
            let p1 = positions[triangle[1].pos];
            let p2 = positions[triangle[2].pos];
            let geometric = (p1 - p0).cross(p2 - p0);
            let magnitude = geometric.magnitude();
            let longest_edge2 = (p1 - p0)
                .magnitude2()
                .max((p2 - p1).magnitude2())
                .max((p0 - p2).magnitude2());
            if !magnitude.is_finite()
                || !longest_edge2.is_finite()
                || longest_edge2 <= 0.0
                || magnitude <= 1.0e-24
                || magnitude <= longest_edge2 * 1.0e-12
            {
                return None;
            }
            let normal_sum = [triangle[0].nor, triangle[1].nor, triangle[2].nor]
                .into_iter()
                .flatten()
                .map(|index| normals[index])
                .sum::<Vector3>();
            if geometric.dot(normal_sum) < 0.0 {
                triangle.swap(1, 2);
            }
            Some(triangle)
        })
        .collect()
}
